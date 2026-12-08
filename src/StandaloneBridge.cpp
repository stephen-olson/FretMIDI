#include "StandaloneBridge.h"
#include <JuceHeader.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>
#include <algorithm>
#include <atomic>

namespace {

std::atomic<bool> gInitialInputUnmuted{false};
juce::String gLastConfiguredDevice;

juce::AudioIODevice* currentDevice(juce::StandalonePluginHolder** outHolder = nullptr) {
    auto* holder = juce::StandalonePluginHolder::getInstance();
    if (outHolder) *outHolder = holder;
    return holder ? holder->deviceManager.getCurrentAudioDevice() : nullptr;
}

bool configureStandaloneLowLatency(int preferredBufferSize) {
    juce::StandalonePluginHolder* holder = nullptr;
    auto* device = currentDevice(&holder);
    if (!holder) return false;
    if (!gInitialInputUnmuted.exchange(true, std::memory_order_acq_rel) && static_cast<bool>(holder->getMuteInputValue().getValue()))
        holder->getMuteInputValue().setValue(false);
    if (!device) return false;

    const int curSize = device->getCurrentBufferSizeSamples();
    gLastConfiguredDevice = device->getName();
    if (curSize > 0 && curSize <= 128) return true;

    const auto sizes = device->getAvailableBufferSizes();
    auto tryBufferSize = [&](int target) -> bool {
        if (target <= 0 || target == curSize) return false;
        auto setup = holder->deviceManager.getAudioDeviceSetup();
        setup.bufferSize = target;
        return holder->deviceManager.setAudioDeviceSetup(setup, true).isEmpty();
    };
    if (sizes.contains(preferredBufferSize) && tryBufferSize(preferredBufferSize)) return true;
    int smallest = 999999;
    for (int s : sizes) {
        if (s > preferredBufferSize && s <= 128 && tryBufferSize(s)) return true;
        if (s >= 32 && s < smallest) smallest = s;
    }
    return smallest < 999999 && tryBufferSize(smallest);
}

void openStandaloneAudioSettings() {
    if (auto* holder = juce::StandalonePluginHolder::getInstance()) holder->showAudioSettingsDialog();
}
int getStandaloneBufferSize() { auto* d = currentDevice(); if (!d) return 0; return d->getCurrentBufferSizeSamples(); }
double getStandaloneSampleRate() { auto* d = currentDevice(); if (!d) return 0.0; return d->getCurrentSampleRate(); }

}  // namespace

extern "C" void fretmidi_register_standalone_bridge();
extern "C"
#if defined(__GNUC__) || defined(__clang__)
__attribute__((used, constructor))
#endif
void fretmidi_register_standalone_bridge() {
    auto& h = fretmidi::standalone::getHooks();
    h.configureLowLatency = &configureStandaloneLowLatency;
    h.openAudioSettings = &openStandaloneAudioSettings;
    h.getCurrentBufferSize = &getStandaloneBufferSize;
    h.getCurrentSampleRate = &getStandaloneSampleRate;
}
