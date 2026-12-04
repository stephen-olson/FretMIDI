#pragma once

#include <cmath>
#include <cstddef>

namespace fretmidi {

/**
 * Ultra-low-latency causal resampler from any DAW sample rate (44.1, 48, 88.2, 96 kHz)
 * to our fixed internal rate (22,050 Hz).
 *
 * - For exact 44.1 kHz (2:1): uses a 3-tap causal binomial anti-alias filter [0.25, 0.5, 0.25]
 *   (latency = 1 sample = 0.02 ms!) matching dataset_guitarset.py.
 * - For 48 kHz / 96 kHz / arbitrary rates: 2-pole causal Butterworth LPF at 9.8 kHz
 *   (group delay ~0.04 ms) + linear interpolation.
 * - Zero heap allocations, zero locks.
 */
class CausalResampler {
public:
    static constexpr double TARGET_SR = 22050.0;

    void prepare(double inputSampleRate) {
        inputSR = (inputSampleRate > 1000.0) ? inputSampleRate : 44100.0;
        ratio = inputSR / TARGET_SR;
        isExact44k1 = std::abs(inputSR - 44100.0) < 1.0;
        // Only apply anti-aliasing LPF when downsampling (inputSR > TARGET_SR + 1).
        // When upsampling (e.g. 16 kHz / 8 kHz Bluetooth HFP mics), bypass LPF so poles never leave unit circle!
        useLpf = (inputSR > TARGET_SR + 1.0);

        if (useLpf) {
            // 2nd-order causal Butterworth low-pass strictly clamped below Nyquist (< 0.44 * inputSR)
            const double fc = std::min(9800.0, 0.44 * inputSR);
            const double w0 = 2.0 * M_PI * fc / inputSR;
            const double cosw = std::cos(w0);
            const double sinw = std::sin(w0);
            const double alpha = sinw / std::sqrt(2.0);
            const double a0 = 1.0 + alpha;
            b0 = static_cast<float>(((1.0 - cosw) * 0.5) / a0);
            b1 = static_cast<float>((1.0 - cosw) / a0);
            b2 = b0;
            a1 = static_cast<float>((-2.0 * cosw) / a0);
            a2 = static_cast<float>((1.0 - alpha) / a0);
        } else {
            b0 = 1.0f; b1 = 0.0f; b2 = 0.0f; a1 = 0.0f; a2 = 0.0f;
        }

        reset();
    }

    int maxOutputSamples(int numIn) const {
        if (numIn <= 0) return 16;
        const double invR = (ratio > 0.05) ? (1.0 / ratio) : 1.0;
        return static_cast<int>(std::ceil(static_cast<double>(numIn) * invR)) + 16;
    }

    void reset() {
        z1 = z2 = 0.0f;
        prevRaw0 = prevRaw1 = 0.0f;
        prevFilt = 0.0f;
        fracPos = 0.0;
        decimToggle = 0;
    }

    /**
     * Feed `numIn` mono input samples at `inputSR`.
     * Writes resampled 22,050 Hz samples to `outBuf` (must hold at least ceil(numIn / ratio) + 4)
     * and returns exact number of output samples written.
     */
    int process(const float* inBuf, int numIn, float* outBuf, int maxOut) {
        int outCount = 0;

        if (isExact44k1) {
            for (int i = 0; i < numIn && outCount < maxOut; ++i) {
                float x = inBuf[i];
                // Causal 3-tap [0.25, 0.5, 0.25] anti-alias filter
                float y = 0.25f * prevRaw1 + 0.50f * prevRaw0 + 0.25f * x;
                prevRaw1 = prevRaw0;
                prevRaw0 = x;
                if ((decimToggle++ & 1) == 0) {
                    outBuf[outCount++] = y;
                }
            }
            return outCount;
        }

        if (std::abs(inputSR - TARGET_SR) < 1.0) {
            int n = (numIn < maxOut) ? numIn : maxOut;
            for (int i = 0; i < n; ++i) outBuf[i] = inBuf[i];
            return n;
        }

        // General sample rate (48 kHz, 88.2 kHz, 96 kHz, 16 kHz, 8 kHz, etc.)
        for (int i = 0; i < numIn && outCount < maxOut; ++i) {
            float x = inBuf[i];
            float y = x;
            if (useLpf) {
                // Direct Form II Transposed biquad LPF (guaranteed stable for inputSR > 22,050 Hz)
                y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                if (std::abs(z1) < 1e-18f) z1 = 0.0f;
                if (std::abs(z2) < 1e-18f) z2 = 0.0f;
            }

            // Emit interpolated output sample whenever fracPos falls within [0, 1)
            while (fracPos < 1.0 && outCount < maxOut) {
                float t = static_cast<float>(fracPos);
                outBuf[outCount++] = prevFilt + t * (y - prevFilt);
                fracPos += ratio;
            }
            fracPos -= 1.0;
            prevFilt = y;
        }
        return outCount;
    }

private:
    double inputSR{44100.0};
    double ratio{2.0};
    bool isExact44k1{true};
    bool useLpf{true};

    // Biquad LPF state
    float b0{1.0f}, b1{0.0f}, b2{0.0f}, a1{0.0f}, a2{0.0f};
    float z1{0.0f}, z2{0.0f};

    // 44.1kHz fast 2:1 path
    float prevRaw0{0.0f}, prevRaw1{0.0f};
    int decimToggle{0};

    // General linear interpolation state
    float prevFilt{0.0f};
    double fracPos{0.0};
};

}  // namespace fretmidi
