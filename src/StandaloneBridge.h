#pragma once

namespace fretmidi::standalone {

struct BridgeHooks {
    bool (*configureLowLatency)(int preferredBufferSize) = nullptr;
    void (*openAudioSettings)() = nullptr;
    int (*getCurrentBufferSize)() = nullptr;
    double (*getCurrentSampleRate)() = nullptr;
};

inline BridgeHooks& getHooks() {
    static BridgeHooks hooks{};
    return hooks;
}

inline bool isAvailable() {
    return getHooks().getCurrentBufferSize != nullptr;
}

inline bool configureLowLatency(int preferredBufferSize = 64) {
    auto fn = getHooks().configureLowLatency;
    return fn ? fn(preferredBufferSize) : false;
}

inline void openAudioSettings() {
    if (auto fn = getHooks().openAudioSettings) fn();
}

inline int getCurrentBufferSize() {
    auto fn = getHooks().getCurrentBufferSize;
    return fn ? fn() : 0;
}

inline double getCurrentSampleRate() {
    auto fn = getHooks().getCurrentSampleRate;
    return fn ? fn() : 0.0;
}

}  // namespace fretmidi::standalone
