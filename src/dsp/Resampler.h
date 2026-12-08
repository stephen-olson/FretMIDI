#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace fretmidi {

class CausalResampler {
public:
    static constexpr double TARGET_SR = 22050.0;

    void prepare(double inputSampleRate) {
        const double srs[2] = {44100.0, inputSampleRate};
        inputSR = srs[static_cast<size_t>(inputSampleRate > 1000.0)];
        ratio = inputSR / TARGET_SR;
        isExact44k1 = std::abs(inputSR - 44100.0) < 1.0;
        useLpf = (inputSR > TARGET_SR + 1.0);
        if (useLpf) {
            const double w0 = 2.0 * M_PI * std::min(9800.0, 0.44 * inputSR) / inputSR;
            const double cosw = std::cos(w0), alpha = std::sin(w0) / std::sqrt(2.0), a0 = 1.0 + alpha;
            b0 = b2 = static_cast<float>(((1.0 - cosw) * 0.5) / a0);
            b1 = static_cast<float>((1.0 - cosw) / a0);
            a1 = static_cast<float>((-2.0 * cosw) / a0);
            a2 = static_cast<float>((1.0 - alpha) / a0);
        } else {
            b0 = 1.0f; b1 = b2 = a1 = a2 = 0.0f;
        }
        reset();
    }

    int maxOutputSamples(int numIn) const {
        if (numIn <= 0) return 16;
        const double invRs[2] = {1.0, 1.0 / std::max(0.05, ratio)};
        return static_cast<int>(std::ceil(static_cast<double>(numIn) * invRs[static_cast<size_t>(ratio > 0.05)])) + 16;
    }

    void reset() { z1 = z2 = prevRaw0 = prevRaw1 = prevFilt = 0.0f; fracPos = 0.0; decimToggle = 0; }

    int process(const float* inBuf, int numIn, float* outBuf, int maxOut) {
        if (std::abs(inputSR - TARGET_SR) < 1.0) {
            const int n = std::max(0, std::min(numIn, maxOut));
            std::copy_n(inBuf, n, outBuf);
            return n;
        }
        int outCount = 0;
        if (isExact44k1) {
            for (int i = 0; i < numIn && outCount < maxOut; ++i) {
                const float x = inBuf[i], y = 0.25f * prevRaw1 + 0.50f * prevRaw0 + 0.25f * x;
                prevRaw1 = prevRaw0; prevRaw0 = x;
                if ((decimToggle++ & 1) == 0) outBuf[outCount++] = y;
            }
            return outCount;
        }
        for (int i = 0; i < numIn && outCount < maxOut; ++i) {
            const float x = inBuf[i];
            float y = x;
            if (useLpf) {
                y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2; z1 *= static_cast<float>(std::abs(z1) >= 1e-18f);
                z2 = b2 * x - a2 * y;      z2 *= static_cast<float>(std::abs(z2) >= 1e-18f);
            }
            while (fracPos < 1.0 && outCount < maxOut) {
                outBuf[outCount++] = prevFilt + static_cast<float>(fracPos) * (y - prevFilt);
                fracPos += ratio;
            }
            fracPos -= 1.0;
            prevFilt = y;
        }
        return outCount;
    }

private:
    double inputSR{44100.0}, ratio{2.0}, fracPos{0.0};
    bool isExact44k1{true}, useLpf{true};
    float b0{1.0f}, b1{0.0f}, b2{0.0f}, a1{0.0f}, a2{0.0f}, z1{0.0f}, z2{0.0f}, prevRaw0{0.0f}, prevRaw1{0.0f}, prevFilt{0.0f};
    int decimToggle{0};
};

}  // namespace fretmidi
