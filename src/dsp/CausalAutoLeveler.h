#pragma once

#include <algorithm>
#include <cmath>

namespace fretmidi {

/**
 * FretMIDI v11 — Zero-Calibration, Strictly Causal Automatic Input Leveler.
 *
 * Solves the 25 dB volume spread across real guitars (whisper-quiet passive single-coils
 * at -37 dBFS vs. hot humbuckers at -14 dBFS) with ZERO user calibration and 0 future samples:
 *   - Only adapts its slow rig-level envelope when raw hop RMS > 0.0075 (-42.5 dBFS),
 *     strictly ABOVE loud -46 dBFS single-coil hum (0.0050) -> gain stays 1.000x on hum/silence!
 *   - Smoothly adapts within ~1 second of normal playing to bring any guitar into the neural
 *     sweet spot (target active RMS = 0.090 ~ -20.9 dBFS, bounded 0.35x .. 4.00x).
 *   - Preserves natural pick dynamics within every phrase (~120 ms gain slew, ~1.5 s rig envelope)
 *     and returns raw (unboosted) RMS so the Noise Gate stays physically calibrated!
 */
class CausalAutoLeveler {
public:
    static constexpr float kTargetRms = 0.090f;   // -20.9 dBFS neural sweet spot (dead-center of real guitars!)
    static constexpr float kGateRms   = 0.0075f;  // -42.5 dBFS (strictly above -46 dBFS single-coil hum!)
    static constexpr float kRelaxRms  = 0.0055f;  // -45.2 dBFS (long hum pause relaxation threshold)
    static constexpr float kMinGain   = 0.35f;    // -9.1 dB pad for super-hot active pickups / loud strums
    static constexpr float kMaxGain   = 4.00f;    // +12.0 dB clean lift for quiet passive single-coils

    void reset() {
        env = kTargetRms;
        prevRawRms = 0.0f;
        monotonicDecayHops = 0;
        gain = 1.0f;
        sustaining = false;
    }

    float getCurrentGain() const { return gain; }
    void setSustaining(bool activeVoicesSustaining) { sustaining = activeVoicesSustaining; }

    /**
     * Process one 128-sample 22.05 kHz hop strictly causally (0 future samples, 0 allocations).
     * Peak-Hold Rig-Level Tracker (fast 96ms attack, 220ms attenuation recovery, 830ms boost hold,
     * monotonic-ringout guard so >260ms single-chord decays NEVER ride gain up +19 dB into tanh
     * while active quiet phrases after loud strums still lift all the way to 4.00x).
     * Writes leveled audio to `out128` and raw unboosted hop RMS to `rawRmsOut`.
     */
    void processHop128(const float* in128, float* out128, float& rawRmsOut) {
        double sumSq = 0.0;
        for (int i = 0; i < 128; ++i) {
            const double v = static_cast<double>(in128[i]);
            sumSq += v * v;
        }
        const float rawRms = static_cast<float>(std::sqrt(sumSq / 128.0 + 1e-12));
        rawRmsOut = rawRms;

        if (rawRms > kGateRms) {
            if (rawRms > prevRawRms * 1.03f + 8.0e-5f) {
                monotonicDecayHops = 0;
            } else if (monotonicDecayHops < 10000) {
                ++monotonicDecayHops;
            }
            prevRawRms = rawRms;

            const bool inMonotonicRingout = sustaining && (monotonicDecayHops > 45);
            if (rawRms > env) {
                env = 0.940f * env + 0.060f * rawRms;
            } else if (gain < 0.95f) {
                env = 0.974f * env + 0.026f * rawRms;
            } else if (!inMonotonicRingout) {
                env = 0.9930f * env + 0.0070f * rawRms;
            }
            const float capG = inMonotonicRingout ? std::max(1.15f, gain) : kMaxGain;
            const float tgtGain = std::clamp(kTargetRms / std::max(env, 1e-4f), kMinGain, capG);
            gain = 0.94f * gain + 0.06f * tgtGain;
        } else {
            prevRawRms = rawRms;
            monotonicDecayHops = 0;
            // Unified sub-gate relaxation (eliminates [0.0055..0.0075] dead-zone!)
            const float relaxRate = (rawRms < kRelaxRms) ? 1.0f : 0.35f;
            if (gain > 1.8f && !sustaining) {
                const float a = 0.004f * relaxRate;
                gain = (1.0f - a) * gain + a * 1.8f;
                const float targetEnv = kTargetRms / std::max(gain, 1e-3f);
                env = (1.0f - a) * env + a * targetEnv;
            } else if (gain < 0.98f) {
                const float a = 0.008f * relaxRate;
                gain = (1.0f - a) * gain + a * 1.0f;
                const float targetEnv = kTargetRms / std::max(gain, 1e-3f);
                env = (1.0f - a) * env + a * targetEnv;
            }
        }

        // Smooth C2 soft-knee ceiling above 0.85 -> prevents hard square-wave clipping on sudden loud strums!
        const float g = gain;
        constexpr float kKnee = 0.85f;
        constexpr float kWidth = 0.13f;
        constexpr float kInvWidth = 1.0f / kWidth;
        for (int i = 0; i < 128; ++i) {
            const float x = in128[i] * g;
            const float ax = std::abs(x);
            if (ax <= kKnee) {
                out128[i] = x;
            } else {
                const float y = kKnee + kWidth * std::tanh((ax - kKnee) * kInvWidth);
                out128[i] = (x >= 0.0f) ? y : -y;
            }
        }
    }

private:
    float env{kTargetRms};
    float prevRawRms{0.0f};
    int monotonicDecayHops{0};
    float gain{1.0f};
    bool sustaining{false};
};

}  // namespace fretmidi
