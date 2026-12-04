#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace fretmidi {

/**
 * 5-Second "Learn My Guitar" 6-String Fingerprint Profile (Zero-Allocation C++20).
 *
 * Captures each physical string's (0=Low E2 .. 5=High E4) real measured:
 *   1. Relative loudness (stringRms[0..5] -> bounded low-string gain compensation so quiet
 *      passive single-coil Low E2 / A2 pickup poles never get drowned out in 6-note chords!)
 *   2. Physical stiffness & overtone-brightness fingerprint (CausalFrontendV6 Ch 56..59:
 *      inharm_h2, inharm_h3, timbre_mid_lo, timbre_hi_mid mean + inverse variance per string),
 *      used as a bounded log-likelihood prior inside Virtual Hexaphonic 6-string assignment!
 */
struct GuitarProfile {
    static constexpr int N_STRINGS = 6;
    static constexpr int N_TIMBRE = 4;  // CausalFrontendV6 Ch 56..59

    bool calibrated{false};
    std::array<bool, N_STRINGS> stringValid{false, false, false, false, false, false};
    std::array<float, N_STRINGS> stringRms{0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
    std::array<float, N_STRINGS> stringOnsetBoost{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::array<std::array<float, N_TIMBRE>, N_STRINGS> timbreMean{};
    std::array<std::array<float, N_TIMBRE>, N_STRINGS> timbreInvVar{};

    void resetToGeneric() {
        calibrated = false;
        stringValid.fill(false);
        stringRms.fill(0.10f);
        stringOnsetBoost.fill(0.0f);
        for (int s = 0; s < N_STRINGS; ++s) {
            timbreMean[static_cast<size_t>(s)].fill(0.0f);
            timbreInvVar[static_cast<size_t>(s)].fill(1.0f);
        }
    }

    /**
     * Recompute bounded per-string onset compensation once >= 2 strings are measured.
     * If a player's Low E2 / A2 pickup pole is weaker than their middle strings, gives a smooth,
     * safe bounded onset boost (up to +0.08 prob) without ever triggering on silence/hum.
     */
    void finalizeCalibration() {
        int nValid = 0;
        float sumRms = 0.0f;
        for (int s = 0; s < N_STRINGS; ++s) {
            if (stringValid[static_cast<size_t>(s)] && stringRms[static_cast<size_t>(s)] > 1e-4f) {
                sumRms += stringRms[static_cast<size_t>(s)];
                nValid++;
            }
        }
        calibrated = (nValid >= 2);
        if (!calibrated) {
            stringOnsetBoost.fill(0.0f);
            return;
        }
        const float meanRms = sumRms / static_cast<float>(nValid);
        for (int s = 0; s < N_STRINGS; ++s) {
            if (!stringValid[static_cast<size_t>(s)]) {
                stringOnsetBoost[static_cast<size_t>(s)] = 0.0f;
                continue;
            }
            const float ratioDb = 20.0f * std::log10(std::max(1e-4f, meanRms) / std::max(1e-4f, stringRms[static_cast<size_t>(s)]));
            // Positive ratioDb means this string is quieter than average -> gentle bounded boost!
            stringOnsetBoost[static_cast<size_t>(s)] = std::clamp(ratioDb * 0.012f, -0.02f, 0.08f);
        }
    }

    /**
     * Bounded normalized log-likelihood bonus for assigning a live note (with raw Ch 56..59
     * stiffness/timbre features at fret `fret`) to physical string `sIdx` (0..5).
     * Returns value in [-0.45, +0.45] so it sharpens ambiguous pitches without overriding strong neural cues.
     */
    float computeStringLogBonus(int sIdx, int fret, const float* rawTimbre4) const {
        if (!calibrated || rawTimbre4 == nullptr || sIdx < 0 || sIdx >= N_STRINGS) return 0.0f;
        if (!stringValid[static_cast<size_t>(sIdx)]) return 0.0f;

        // Physical steel-string inharmonicity scales gently as vibrating length shortens up the neck:
        // B_fret ~ B_open * 2^(fret / 6), while log-spectral tilt shifts slightly brighter on higher frets.
        const float fretNorm = std::clamp(static_cast<float>(fret) / 12.0f, 0.0f, 1.5f);
        const float expectedShift[N_TIMBRE] = {0.06f * fretNorm, 0.08f * fretNorm, 0.04f * fretNorm, 0.03f * fretNorm};

        // Compare distance to string sIdx against mean distance across all calibrated strings
        float distTarget = 0.0f;
        float distSum = 0.0f;
        int nVal = 0;
        for (int k = 0; k < N_STRINGS; ++k) {
            if (!stringValid[static_cast<size_t>(k)]) continue;
            float d2 = 0.0f;
            for (int f = 0; f < N_TIMBRE; ++f) {
                const float mu = timbreMean[static_cast<size_t>(k)][static_cast<size_t>(f)] + expectedShift[f];
                const float diff = rawTimbre4[f] - mu;
                d2 += diff * diff * timbreInvVar[static_cast<size_t>(k)][static_cast<size_t>(f)];
            }
            d2 = std::min(d2 * 0.25f, 6.0f);
            if (k == sIdx) distTarget = d2;
            distSum += d2;
            nVal++;
        }
        if (nVal < 2) return 0.0f;
        const float meanDist = distSum / static_cast<float>(nVal);
        // Closer than average -> positive log-prob bonus; farther -> negative penalty
        return std::clamp((meanDist - distTarget) * 0.22f, -0.45f, 0.45f);
    }
};

/**
 * Lock-Free 6-String Guided "Learn My Guitar" Fingerprint Wizard.
 * Runs cleanly on the audio thread (zero allocations) while UI polls atomics at 30 Hz.
 */
class GuitarFingerprintWizard {
public:
    static constexpr int N_STRINGS = 6;
    static constexpr int N_TIMBRE = 4;
    static constexpr int kSkipAttackHops = 5;     // Skip noisy 29ms pick transient
    static constexpr int kTargetCaptureHops = 26; // ~150ms clean ringing body per string
    static constexpr int kCooldownHops = 10;      // Brief settle between strings
    static constexpr int kOpenMidi[N_STRINGS] = {40, 45, 50, 55, 59, 64};

    enum class State : int { Idle = 0, Listening = 1, Capturing = 2, NextCooldown = 3, Complete = 4 };

    struct Snapshot {
        State state{State::Idle};
        int currentString{0};   // 0..5 (E2..E4)
        float progress{0.0f};   // 0..1 for current string
        int capturedMask{0};    // bitmask of strings captured (bits 0..5)
        bool hasDetectedPitch{false};
        int detectedMidi{0};
    };

    void requestStart() {
        cancelRequested.store(false, std::memory_order_release);
        startRequested.store(true, std::memory_order_release);
    }

    void requestCancel() {
        startRequested.store(false, std::memory_order_release);
        cancelRequested.store(true, std::memory_order_release);
        uiState.store(static_cast<int>(State::Idle), std::memory_order_release);
        uiProgress.store(0.0f, std::memory_order_release);
        uiHasPitch.store(false, std::memory_order_release);
    }

    void requestSkipString() {
        skipRequested.store(true, std::memory_order_release);
    }

    bool isActive() const {
        if (cancelRequested.load(std::memory_order_acquire)) return false;
        if (startRequested.load(std::memory_order_acquire)) return true;
        int st = uiState.load(std::memory_order_acquire);
        return st == static_cast<int>(State::Listening) ||
               st == static_cast<int>(State::Capturing) ||
               st == static_cast<int>(State::NextCooldown);
    }

    Snapshot getSnapshot() const {
        Snapshot s;
        s.state = static_cast<State>(uiState.load(std::memory_order_acquire));
        s.currentString = uiString.load(std::memory_order_relaxed);
        s.progress = uiProgress.load(std::memory_order_relaxed);
        s.capturedMask = uiCapturedMask.load(std::memory_order_relaxed);
        s.hasDetectedPitch = uiHasPitch.load(std::memory_order_relaxed);
        s.detectedMidi = uiDetectedMidi.load(std::memory_order_relaxed);
        return s;
    }

    bool consumeCompletedProfile(GuitarProfile& outProfile) {
        if (!profileReadyToConsume.exchange(false, std::memory_order_acq_rel)) return false;
        outProfile = completedProfile;
        return true;
    }

    /**
     * Feed ONE 5.8ms hop on the audio thread during Learn Guitar mode.
     * `rawTimbre4ForPitch` is the 4-element Ch 56..59 stiffness/timbre vector at the detected semitone.
     */
    void processHop(int bestSemitone, float bestFrameProb, float hopRms, float gateRms,
                    const float* rawTimbre4AtTarget,
                    const int* tuningOpenMidi6 = nullptr) {
        if (cancelRequested.exchange(false, std::memory_order_acq_rel)) {
            state = State::Idle;
            publishUi(false, 0);
            return;
        }
        if (startRequested.exchange(false, std::memory_order_acq_rel)) {
            workingProfile.resetToGeneric();
            curString = 0;
            capturedMask = 0;
            resetStringAccum();
            state = State::Listening;
            publishUi(false, 0);
        }
        if (state == State::Idle || state == State::Complete) return;

        if (skipRequested.exchange(false, std::memory_order_acq_rel)) {
            advanceString();
            publishUi(false, 0);
            return;
        }

        const int* openTbl = (tuningOpenMidi6 != nullptr) ? tuningOpenMidi6 : kOpenMidi;
        const int detectedMidi = 36 + bestSemitone;
        const bool loudEnough = (hopRms >= std::max(0.0020f, gateRms * 1.8f)) && (bestFrameProb >= 0.42f);
        const int targetMidi = openTbl[curString];
        // Allow +-2 semitones tolerance around the active tuning (handles Standard, Drop D, Eb, Drop C!)
        const bool matchesTarget = loudEnough && (std::abs(detectedMidi - targetMidi) <= 2);

        if (state == State::NextCooldown) {
            cooldownCounter++;
            // Move to Listening once cooldown elapses and previous string pitch is no longer dominating
            const int prevMidi = (curString > 0) ? openTbl[curString - 1] : -99;
            if (cooldownCounter >= kCooldownHops && (!loudEnough || std::abs(detectedMidi - prevMidi) >= 2)) {
                state = State::Listening;
                resetStringAccum();
            }
            publishUi(loudEnough, detectedMidi);
            return;
        }

        if (matchesTarget && rawTimbre4AtTarget != nullptr) {
            state = State::Capturing;
            attackSkipCount++;
            if (attackSkipCount > kSkipAttackHops) {
                rmsSum += hopRms;
                for (int f = 0; f < N_TIMBRE; ++f) {
                    const float v = rawTimbre4AtTarget[f];
                    tSum[static_cast<size_t>(f)] += v;
                    tSumSq[static_cast<size_t>(f)] += v * v;
                }
                captureCount++;
                if (captureCount >= kTargetCaptureHops) {
                    const float invN = 1.0f / static_cast<float>(captureCount);
                    workingProfile.stringValid[static_cast<size_t>(curString)] = true;
                    workingProfile.stringRms[static_cast<size_t>(curString)] = rmsSum * invN;
                    for (int f = 0; f < N_TIMBRE; ++f) {
                        const float mu = tSum[static_cast<size_t>(f)] * invN;
                        const float var = std::max(0.04f, tSumSq[static_cast<size_t>(f)] * invN - mu * mu);
                        workingProfile.timbreMean[static_cast<size_t>(curString)][static_cast<size_t>(f)] = mu;
                        workingProfile.timbreInvVar[static_cast<size_t>(curString)][static_cast<size_t>(f)] = 1.0f / var;
                    }
                    capturedMask |= (1 << curString);
                    advanceString();
                }
            }
        } else if (state == State::Capturing && captureCount < 6) {
            // Brief transient loss before real sustain -> restart capture cleanly
            resetStringAccum();
            state = State::Listening;
        }

        publishUi(loudEnough, detectedMidi);
    }

private:
    void resetStringAccum() {
        attackSkipCount = 0;
        captureCount = 0;
        rmsSum = 0.0f;
        tSum.fill(0.0f);
        tSumSq.fill(0.0f);
    }

    void advanceString() {
        resetStringAccum();
        curString++;
        if (curString >= N_STRINGS) {
            workingProfile.finalizeCalibration();
            completedProfile = workingProfile;
            profileReadyToConsume.store(true, std::memory_order_release);
            state = State::Complete;
        } else {
            cooldownCounter = 0;
            state = State::NextCooldown;
        }
    }

    void publishUi(bool hasPitch, int midi) {
        uiState.store(static_cast<int>(state), std::memory_order_release);
        uiString.store(std::clamp(curString, 0, N_STRINGS - 1), std::memory_order_relaxed);
        uiProgress.store(std::clamp(static_cast<float>(captureCount) / static_cast<float>(kTargetCaptureHops), 0.0f, 1.0f),
                         std::memory_order_relaxed);
        uiCapturedMask.store(capturedMask, std::memory_order_relaxed);
        uiHasPitch.store(hasPitch, std::memory_order_relaxed);
        uiDetectedMidi.store(midi, std::memory_order_relaxed);
    }

    State state{State::Idle};
    int curString{0};
    int capturedMask{0};
    int attackSkipCount{0};
    int captureCount{0};
    int cooldownCounter{0};
    float rmsSum{0.0f};
    std::array<float, N_TIMBRE> tSum{};
    std::array<float, N_TIMBRE> tSumSq{};
    GuitarProfile workingProfile;
    GuitarProfile completedProfile;

    std::atomic<bool> startRequested{false};
    std::atomic<bool> cancelRequested{false};
    std::atomic<bool> skipRequested{false};
    std::atomic<bool> profileReadyToConsume{false};

    std::atomic<int> uiState{0};
    std::atomic<int> uiString{0};
    std::atomic<float> uiProgress{0.0f};
    std::atomic<int> uiCapturedMask{0};
    std::atomic<bool> uiHasPitch{false};
    std::atomic<int> uiDetectedMidi{0};
};

}  // namespace fretmidi
