#pragma once

#include <algorithm>
#include <cmath>

namespace fretmidi {

class CausalAutoLeveler {
public:
    static constexpr float kTargetRms = 0.090f, kGateRms = 0.0075f, kRelaxRms = 0.0055f, kMinGain = 0.35f, kMaxGain = 4.00f;

    void reset() { env = kTargetRms; prevRawRms = 0.0f; monotonicDecayHops = 0; gain = 1.0f; sustaining = false; }
    float getCurrentGain() const { return gain; }
    void setSustaining(bool activeVoicesSustaining) { sustaining = activeVoicesSustaining; }

    void processHop128(const float* in128, float* out128, float& rawRmsOut) {
        double sumSq = 0.0;
        for (int i = 0; i < 128; ++i) { const double v = static_cast<double>(in128[i]); sumSq += v * v; }
        const float rawRms = static_cast<float>(std::sqrt(sumSq / 128.0 + 1e-12));
        rawRmsOut = rawRms;

        if (rawRms > kGateRms) {
            monotonicDecayHops = static_cast<int>(!(rawRms > prevRawRms * 1.03f + 8.0e-5f)) * std::min(10000, monotonicDecayHops + 1);
            prevRawRms = rawRms;
            const bool inRingout = sustaining && (monotonicDecayHops > 45);
            if (rawRms > env) env = 0.940f * env + 0.060f * rawRms;
            else if (gain < 0.95f) env = 0.974f * env + 0.026f * rawRms;
            else if (!inRingout) env = 0.9930f * env + 0.0070f * rawRms;
            const float caps[2] = {kMaxGain, std::max(1.15f, gain)};
            gain = 0.94f * gain + 0.06f * std::clamp(kTargetRms / std::max(env, 1e-4f), kMinGain, caps[static_cast<size_t>(inRingout)]);
        } else {
            prevRawRms = rawRms;
            monotonicDecayHops = 0;
            const float relaxRate = 0.35f + 0.65f * static_cast<float>(rawRms < kRelaxRms);
            const bool hiRelax = (gain > 1.8f && !sustaining), loRelax = (!hiRelax && gain < 0.98f);
            if (hiRelax || loRelax) {
                const float a = (0.008f - 0.004f * static_cast<float>(hiRelax)) * relaxRate;
                gain = (1.0f - a) * gain + a * (1.0f + 0.8f * static_cast<float>(hiRelax));
                env = (1.0f - a) * env + a * (kTargetRms / std::max(gain, 1e-3f));
            }
        }

        const float g = gain;
        for (int i = 0; i < 128; ++i) {
            const float x = in128[i] * g, ax = std::abs(x);
            if (ax <= 0.85f) out128[i] = x;
            else out128[i] = std::copysign(0.85f + 0.13f * std::tanh((ax - 0.85f) * (1.0f / 0.13f)), x);
        }
    }

private:
    float env{kTargetRms}, prevRawRms{0.0f}, gain{1.0f};
    int monotonicDecayHops{0};
    bool sustaining{false};
};

}  // namespace fretmidi
