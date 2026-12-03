#include "StandaloneBridge.h"

#include <JuceHeader.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>

#include <algorithm>
#include <atomic>

namespace {

std::atomic<bool> gLowLatencyConfigured{false};

bool configureStandaloneLowLatency(int preferredBufferSize) {
    auto* holder = juce::StandalonePluginHolder::getInstance();
    if (holder == nullptr) return false;

    // Felt mutes dry mic thru by default and includes Speaker-Safe anti-feedback,
    // so automatically unmute JUCE Standalone's default input mute so mics & interfaces work immediately!
    if (static_cast<bool>(holder->getMuteInputValue().getValue())) {
        holder->getMuteInputValue().setValue(false);
    }

    auto* device = holder->deviceManager.getCurrentAudioDevice();
    if (device == nullptr) return false;

    const int curSize = device->getCurrentBufferSizeSamples();
    if (gLowLatencyConfigured.exchange(true, std::memory_order_acq_rel)) {
        return true;
    }
    if (curSize > 0 && curSize <= 128) {
        return true;
    }

    const auto sizes = device->getAvailableBufferSizes();
    if (sizes.isEmpty()) return false;

    int chosen = -1;
    // Prefer exact preferred (64), else smallest size in [64, 128], else preferred >= target, else smallest available
    for (int s : sizes) {
        if (s == preferredBufferSize) {
            chosen = s;
            break;
        }
    }
    if (chosen < 0) {
        int bestInWindow = 999999;
        for (int s : sizes) {
            if (s >= preferredBufferSize && s <= 128 && s < bestInWindow) {
                bestInWindow = s;
            }
        }
        if (bestInWindow < 999999) chosen = bestInWindow;
    }
    if (chosen < 0) {
        int smallest = 999999;
        for (int s : sizes) {
            if (s >= 32 && s < smallest) smallest = s;
        }
        if (smallest < 999999) chosen = smallest;
    }
    if (chosen <= 0 || chosen == curSize) return false;

    auto setup = holder->deviceManager.getAudioDeviceSetup();
    setup.bufferSize = chosen;
    const juce::String err = holder->deviceManager.setAudioDeviceSetup(setup, true);
    return err.isEmpty();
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
