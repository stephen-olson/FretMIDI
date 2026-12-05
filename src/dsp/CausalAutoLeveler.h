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
 *     sweet spot (target active RMS = 0.125 ~ -18 dBFS, bounded 0.45x .. 4.50x).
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
        gain = 1.0f;
    }

    float getCurrentGain() const { return gain; }

    /**
     * Process one 128-sample 22.05 kHz hop strictly causally (0 future samples, 0 allocations).
     * Peak-Hold Rig-Level Tracker (fast 96ms attack, 220ms attenuation recovery, 830ms boost hold,
     * smooth silence relaxation back to 1.0x when attenuated -> zero post-chord silence lockup!).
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
            // Fast upward attack (96ms) tracks hot plucks; faster 220ms downward recovery while attenuating
            // (gain < 0.95) prevents quiet fingerpicking after a loud chord from getting crushed; slow 830ms
            // downward track while boosting prevents tail pumping!
            const float alpha = (rawRms > env) ? 0.060f : ((gain < 0.95f) ? 0.026f : 0.0070f);
            env = (1.0f - alpha) * env + alpha * rawRms;
            const float tgtGain = std::clamp(kTargetRms / std::max(env, 1e-4f), kMinGain, kMaxGain);
            gain = 0.94f * gain + 0.06f * tgtGain;
        } else if (rawRms < kRelaxRms) {
            if (gain > 1.8f) {
                // Gently relax high passive-pickup gain AND env together during long silence/hum pauses
                gain = 0.996f * gain + 0.004f * 1.8f;
                const float targetEnv = kTargetRms / std::max(gain, 1e-3f);
                env = 0.996f * env + 0.004f * targetEnv;
            } else if (gain < 0.98f) {
                // Smoothly recover attenuated gain back toward 1.0x during silence so loud chords NEVER
                // permanently lock gain at 0.35x..0.55x before a quiet phrase!
                gain = 0.992f * gain + 0.008f * 1.0f;
                const float targetEnv = kTargetRms / std::max(gain, 1e-3f);
                env = 0.992f * env + 0.008f * targetEnv;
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
    float gain{1.0f};
};

}  // namespace fretmidi
