#include "StandaloneBridge.h"

#include <JuceHeader.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>

#include <algorithm>
#include <atomic>

namespace {

std::atomic<bool> gInitialInputUnmuted{false};
juce::String gLastConfiguredDevice;

bool configureStandaloneLowLatency(int preferredBufferSize) {
    auto* holder = juce::StandalonePluginHolder::getInstance();
    if (holder == nullptr) return false;

    // Felt mutes dry mic thru by default and includes Speaker-Safe anti-feedback,
    // so automatically unmute JUCE Standalone's default input mute ONCE on initial boot
    // without overriding an explicit user mute toggle later!
    if (!gInitialInputUnmuted.exchange(true, std::memory_order_acq_rel)) {
        if (static_cast<bool>(holder->getMuteInputValue().getValue())) {
            holder->getMuteInputValue().setValue(false);
        }
    }

    auto* device = holder->deviceManager.getCurrentAudioDevice();
    if (device == nullptr) return false;

    const juce::String devName = device->getName();
    const int curSize = device->getCurrentBufferSizeSamples();
    if (devName == gLastConfiguredDevice && curSize > 0 && curSize <= 128) {
        return true;
    }
    gLastConfiguredDevice = devName;
    if (curSize > 0 && curSize <= 128) {
        return true;
    }

    const auto sizes = device->getAvailableBufferSizes();
    if (sizes.isEmpty()) return false;

    // Try exact preferred (64), then 128, then smallest in [preferred, 128], then smallest >= 32
    auto tryBufferSize = [&](int target) -> bool {
        if (target <= 0 || target == curSize) return false;
        auto setup = holder->deviceManager.getAudioDeviceSetup();
        setup.bufferSize = target;
        return holder->deviceManager.setAudioDeviceSetup(setup, true).isEmpty();
    };

    if (sizes.contains(preferredBufferSize) && tryBufferSize(preferredBufferSize)) {
        return true;
    }
    for (int s : sizes) {
        if (s > preferredBufferSize && s <= 128 && tryBufferSize(s)) {
            return true;
        }
    }
    int smallest = 999999;
    for (int s : sizes) {
        if (s >= 32 && s < smallest) smallest = s;
    }
    if (smallest < 999999 && tryBufferSize(smallest)) {
        return true;
    }
    return false;
}

void openStandaloneAudioSettings() {
    if (auto* holder = juce::StandalonePluginHolder::getInstance()) {
        holder->showAudioSettingsDialog();
    }
}

int getStandaloneBufferSize() {
    auto* holder = juce::StandalonePluginHolder::getInstance();
    if (holder == nullptr) return 0;
    auto* device = holder->deviceManager.getCurrentAudioDevice();
    return device ? device->getCurrentBufferSizeSamples() : 0;
}

double getStandaloneSampleRate() {
    auto* holder = juce::StandalonePluginHolder::getInstance();
    if (holder == nullptr) return 0.0;
    auto* device = holder->deviceManager.getCurrentAudioDevice();
    return device ? device->getCurrentSampleRate() : 0.0;
}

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
