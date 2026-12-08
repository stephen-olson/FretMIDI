#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include "FeltTypes.h"

namespace fretmidi {

struct GuitarProfile {
    static constexpr int N_STRINGS = 6, N_TIMBRE = 4;
    bool calibrated{false};
    std::array<bool, N_STRINGS> stringValid{};
    std::array<float, N_STRINGS> stringRms{0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f}, stringOnsetBoost{};
    std::array<std::array<float, N_TIMBRE>, N_STRINGS> timbreMean{}, timbreInvVar{};

    void resetToGeneric() {
        calibrated = false; stringValid.fill(false); stringRms.fill(0.10f); stringOnsetBoost.fill(0.0f);
        timbreMean = {};
        for (auto& r : timbreInvVar) r.fill(1.0f);
    }

    void finalizeCalibration() {
        int nValid = 0;
        float sumRms = 0.0f;
        for (size_t s = 0; s < N_STRINGS; ++s) if (stringValid[s] && stringRms[s] > 1e-4f) { sumRms += stringRms[s]; ++nValid; }
        calibrated = (nValid >= 2);
        stringOnsetBoost.fill(0.0f);
        if (!calibrated) return;
        const float meanRms = sumRms / static_cast<float>(nValid);
        for (size_t s = 0; s < N_STRINGS; ++s) if (stringValid[s])
            stringOnsetBoost[s] = std::clamp(20.0f * std::log10(std::max(1e-4f, meanRms) / std::max(1e-4f, stringRms[s])) * 0.012f, -0.02f, 0.08f);
    }

    float computeStringLogBonus(int sIdx, int fret, const float* rawTimbre4) const {
        if (!calibrated || !rawTimbre4 || static_cast<unsigned>(sIdx) >= static_cast<unsigned>(N_STRINGS) || !stringValid[static_cast<size_t>(sIdx)]) return 0.0f;
        const float fn = std::clamp(static_cast<float>(fret) / 12.0f, 0.0f, 1.5f);
        const float shift[N_TIMBRE] = {0.06f * fn, 0.08f * fn, 0.04f * fn, 0.03f * fn};
        float distTarget = 0.0f, distSum = 0.0f;
        int nVal = 0;
        for (int k = 0; k < N_STRINGS; ++k) {
            if (!stringValid[static_cast<size_t>(k)]) continue;
            float d2 = 0.0f;
            for (int f = 0; f < N_TIMBRE; ++f) {
                const float diff = rawTimbre4[f] - (timbreMean[static_cast<size_t>(k)][static_cast<size_t>(f)] + shift[f]);
                d2 += diff * diff * timbreInvVar[static_cast<size_t>(k)][static_cast<size_t>(f)];
            }
            d2 = std::min(d2 * 0.25f, 6.0f);
            const float dts[2] = {distTarget, d2};
            distTarget = dts[static_cast<size_t>(k == sIdx)];
            distSum += d2; ++nVal;
        }
        return static_cast<float>(nVal >= 2) * std::clamp((distSum / static_cast<float>(std::max(1, nVal)) - distTarget) * 0.22f, -0.45f, 0.45f);
    }
};

class GuitarFingerprintWizard {
public:
    static constexpr int N_STRINGS = 6, N_TIMBRE = 4, kSkipAttackHops = 5, kTargetCaptureHops = 26, kCooldownHops = 10;
    static constexpr int kOpenMidi[N_STRINGS] = {40, 45, 50, 55, 59, 64};

    enum class State : int { Idle = 0, Listening = 1, Capturing = 2, NextCooldown = 3, Complete = 4 };
    struct Snapshot { State state{State::Idle}; int currentString{0}; float progress{0.0f}; int capturedMask{0}; bool hasDetectedPitch{false}; int detectedMidi{0}; };

    void requestStart() { cancelRequested.store(false, std::memory_order_release); startRequested.store(true, std::memory_order_release); }
    void requestCancel() {
        startRequested.store(false, std::memory_order_release); cancelRequested.store(true, std::memory_order_release);
        uiState.store(static_cast<int>(State::Idle), std::memory_order_release);
    }
    void requestSkipString() { skipRequested.store(true, std::memory_order_release); }

    bool isActive() const {
        return !cancelRequested.load(std::memory_order_acquire) &&
               (startRequested.load(std::memory_order_acquire) || static_cast<unsigned>(uiState.load(std::memory_order_acquire) - 1) <= 2u);
    }

    Snapshot getSnapshot() const {
        Snapshot s = uiSeq.read();
        s.state = static_cast<State>(uiState.load(std::memory_order_acquire));
        const bool act = (s.state != State::Idle);
        s.progress *= static_cast<float>(act);
        s.hasDetectedPitch = s.hasDetectedPitch && act;
        return s;
    }

    bool consumeCompletedProfile(GuitarProfile& outProfile) {
        if (!profileReadyToConsume.exchange(false, std::memory_order_acq_rel)) return false;
        outProfile = completedProfile;
        return true;
    }

    void processHop(int bestSemitone, float bestFrameProb, float hopRms, float gateRms,
                    const float* rawTimbre4AtTarget, const int* tuningOpenMidi6 = nullptr) {
        if (cancelRequested.exchange(false, std::memory_order_acq_rel)) { state = State::Idle; publishUi(false, 0); return; }
        if (startRequested.exchange(false, std::memory_order_acq_rel)) {
            workingProfile.resetToGeneric(); curString = capturedMask = 0; resetStringAccum();
            state = State::Listening; publishUi(false, 0);
        }
        if (state == State::Idle || state == State::Complete) return;
        if (skipRequested.exchange(false, std::memory_order_acq_rel)) { advanceString(); publishUi(false, 0); return; }

        const int* tbls[2] = {kOpenMidi, tuningOpenMidi6};
        const int* openTbl = tbls[static_cast<size_t>(tuningOpenMidi6 != nullptr)];
        const int detectedMidi = 36 + bestSemitone;
        const bool loudEnough = (hopRms >= std::max(0.0020f, gateRms * 1.8f)) && (bestFrameProb >= 0.42f);

        if (state == State::NextCooldown) {
            const int prevM[2] = {-99, openTbl[std::max(0, curString - 1)]};
            if (++cooldownCounter >= kCooldownHops && (!loudEnough || std::abs(detectedMidi - prevM[static_cast<size_t>(curString > 0)]) >= 2)) {
                state = State::Listening; resetStringAccum();
            }
            publishUi(loudEnough, detectedMidi);
            return;
        }

        if (loudEnough && std::abs(detectedMidi - openTbl[curString]) <= 2 && rawTimbre4AtTarget != nullptr) {
            state = State::Capturing;
            if (++attackSkipCount > kSkipAttackHops) {
                rmsSum += hopRms;
                for (size_t f = 0; f < N_TIMBRE; ++f) { const float v = rawTimbre4AtTarget[f]; tSum[f] += v; tSumSq[f] += v * v; }
                if (++captureCount >= kTargetCaptureHops) {
                    const float invN = 1.0f / static_cast<float>(captureCount);
                    const size_t su = static_cast<size_t>(curString);
                    workingProfile.stringValid[su] = true;
                    workingProfile.stringRms[su] = rmsSum * invN;
                    for (size_t f = 0; f < N_TIMBRE; ++f) {
                        const float mu = tSum[f] * invN;
                        workingProfile.timbreMean[su][f] = mu;
                        workingProfile.timbreInvVar[su][f] = 1.0f / std::max(0.04f, tSumSq[f] * invN - mu * mu);
                    }
                    capturedMask |= (1 << curString);
                    advanceString();
                }
            }
        } else if (state == State::Capturing && captureCount < 6) {
            resetStringAccum(); state = State::Listening;
        }
        publishUi(loudEnough, detectedMidi);
    }

private:
    void resetStringAccum() { attackSkipCount = captureCount = 0; rmsSum = 0.0f; tSum.fill(0.0f); tSumSq.fill(0.0f); }
    void advanceString() {
        resetStringAccum();
        if (++curString >= N_STRINGS) {
            workingProfile.finalizeCalibration(); completedProfile = workingProfile;
            profileReadyToConsume.store(true, std::memory_order_release); state = State::Complete;
        } else { cooldownCounter = 0; state = State::NextCooldown; }
    }
    void publishUi(bool hasPitch, int midi) {
        uiSeq.publish({state, std::clamp(curString, 0, N_STRINGS - 1),
                       std::clamp(static_cast<float>(captureCount) / static_cast<float>(kTargetCaptureHops), 0.0f, 1.0f),
                       capturedMask, hasPitch, midi});
        uiState.store(static_cast<int>(state), std::memory_order_release);
    }

    State state{State::Idle};
    int curString{0}, capturedMask{0}, attackSkipCount{0}, captureCount{0}, cooldownCounter{0};
    float rmsSum{0.0f};
    std::array<float, N_TIMBRE> tSum{}, tSumSq{};
    GuitarProfile workingProfile{}, completedProfile{};
    std::atomic<bool> startRequested{false}, cancelRequested{false}, skipRequested{false}, profileReadyToConsume{false};
    std::atomic<int> uiState{0};
    SeqLock<Snapshot> uiSeq{};
};

}  // namespace fretmidi
