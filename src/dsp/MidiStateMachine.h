#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include "CausalFrontend.h"
#include "GuitarProfile.h"

namespace fretmidi {

class MidiStateMachine {
public:
    static constexpr int MAX_VOICES = 6, MAX_ONSET_RING = 16, MIDI_MIN = CausalFrontend::MIDI_MIN;
    static constexpr int N_SEMITONES = CausalFrontend::N_SEMITONES, N_BINS = CausalFrontend::N_BINS;
    static constexpr int BINS_PER_SEMI = CausalFrontend::BINS_PER_SEMITONE, MAX_EVENTS_PER_HOP = 96;
    static constexpr double HOP_SEC = static_cast<double>(CausalFrontend::HOP) / static_cast<double>(CausalFrontend::SR);

    enum class EventType : uint8_t { NoteOn, NoteOff, PitchBend, ChannelPressure, TimbreCC74 };
    struct MidiEvent { EventType type{EventType::NoteOff}; int channel{1}, note{60}, value{0}, stringIndex{-1}; float pullbackSec{0.0f}; };

    enum class BendMode : int { Off = 0, Standard = 1, MPE = 2 };
    enum class VelocityMode : int { Natural = 0, Expressive = 1, Punchy = 2, Fixed = 3 };
    enum class PressureMode : int { Off = 0, Dynamics = 1, BowSwell = 2 };
    enum class ScaleType : int { Off = 0, Major = 1, Minor = 2, PentMaj = 3, PentMin = 4, Blues = 5, Dorian = 6, Mixolydian = 7 };
    enum class StringMode : int { Normal = 0, SubOct = 1, UpOct = 2, Mute = 3 };

    struct Config {
        bool monoMode{false};
        int maxVoices{6};
        float noiseGateRms{0.0012f}, releaseGateRms{0.0006f}, onsetThresh{0.20f}, frameOnThresh{0.71f}, lowBassFrameDrop{0.08f};
        int confirmFrames{1}, lowOnsetHoldFrames{7}, highOnsetHoldFrames{5}, lowPitchCutoffMidi{55};
        float fastOnsetThresh{0.52f}, legatoFrameThresh{0.90f};
        int legatoConfirmFrames{3}, legatoHopoConfirmFrames{2}, legatoHopoWindowFrames{6}, legatoHopoMaxInterval{5};
        float legatoHopoFrameThresh{0.64f}, legatoHopoOnsetThresh{0.10f};
        float frameOffThresh{0.48f}, offsetThresh{0.54f}, offsetFrameCap{0.55f};
        int offsetHoldFrames{2}, offHoldFrames{2}, silenceOffFrames{2};
        float reattackThresh{0.48f}, reattackValleyDelta{0.0f}, reattackArmThresh{0.16f}, reattackArmRatio{0.0f};
        float crossStrReattackBoost{0.04f}, chordChangeReattackDrop{0.0f};
        int reattackMinAgeFrames{7}, reopenCooldownFrames{5}, minNoteFrames{3};
        BendMode bendMode{BendMode::MPE};
        int pitchBendRange{48}, baseChannel{1};
        float maxBendSemitones{3.2f}, bendSmoothAlpha{0.45f}, bendDeadzoneCents{0.0f}, pitchQuantize{0.0f};
        bool suppressAdjacentOnset{true};
        float harmonicGhostMargin{0.46f}, harmonicGhostOpCap{0.52f};
        int octaveConfirmFrames{1}, swapStealMinAge{8};
        float octaveConfirmOpBypass{0.56f}, subOctOpBypass{0.78f}, swapStealMargin{0.02f};
        float softRiseFrameThresh{0.70f}, softRisePrevCap{0.28f}, softRiseOnsetMin{0.22f};
        int softRiseConfirmFrames{2};
        bool hexMode{true};
        float hexStealProb{0.55f}, hexForceStealProb{0.75f}, hexAltFreeProb{0.35f}, hexHandPrior{0.22f}, hexChordSpanPen{0.0f};
        int hexForceStealMinAge{8}, attackHoldFrames{0};
        float fastFrameOnThresh{1.10f}, fastJointSum{1.12f}, attackFrameOffThresh{0.34f}, openHighPenMult{0.85f};
        bool adaptiveHand{false}, hmmHand{false};
        float rapidRiseFrameThresh{0.72f}, rapidRiseDelta{0.48f}, rapidRiseOnsetMin{0.08f};
        int rapidRiseConfirmFrames{2};
        float velNeuralBlend{0.85f};
        int minMidiNote{36}, maxMidiNote{88}, octaveShift{0}, scaleRoot{0}, stepBendHoldFrames{2};
        bool emitPressure{false}, emitTimbreCC74{false}, sustainHold{false}, bassOctave{false}, hexStringMpe{false};
        bool studioMode{false}, stepSettledBend{false}, vocalMode{false};
        PressureMode pressureMode{PressureMode::Off};
        VelocityMode velocityMode{VelocityMode::Natural};
        ScaleType scaleType{ScaleType::Off};
        std::array<int, 6> tuningOpenMidi{40, 45, 50, 55, 59, 64};
        float articLegatoBoost{0.08f}, articMuteReleaseBoost{0.06f}, chordStrumFrameDrop{0.04f};
        float reattackProbThresh{0.38f}, reattackProbCrossBoost{0.12f}, ageScale{1.10f}, studioConfirmVetoFp{0.34f};
        std::array<StringMode, 6> stringMode{StringMode::Normal, StringMode::Normal, StringMode::Normal, StringMode::Normal, StringMode::Normal, StringMode::Normal};
        bool operator==(const Config&) const = default;
    };

    struct ActiveVoiceSnapshot {
        bool active{false};
        int midiNote{0}, emittedMidiNote{0};
        float continuousMidi{0.0f}, bendSemitones{0.0f}, velocity{0.0f};
        int channel{1};
        bool latched{false};
        int stringIndex{-1};
        uint8_t articulation{0};
    };
    struct BassOctaveSnapshot { bool active{false}; int emittedMidiNote{0}, channel{8}; };

    MidiStateMachine() {
        for (int zp = 0; zp < N_HAND_ZONES; ++zp) {
            double s = 0.0;
            for (int z = 0; z < N_HAND_ZONES; ++z) {
                const double v = std::exp(-std::abs(static_cast<double>(z - zp)) / 1.8);
                handTransK[static_cast<size_t>(z)][static_cast<size_t>(zp)] = v; s += v;
            }
            for (int z = 0; z < N_HAND_ZONES; ++z) handTransK[static_cast<size_t>(z)][static_cast<size_t>(zp)] /= s;
        }
        reset();
    }

    void setConfig(const Config& c) { cfg = c; }
    const Config& getConfig() const { return cfg; }
    void setDynamicGateFloor(float noiseFloorRms, float releaseFloorRms) noexcept { dynNoiseFloorRms = std::max(0.0f, noiseFloorRms); dynReleaseFloorRms = std::max(0.0f, releaseFloorRms); }
    void setGuitarProfile(const GuitarProfile& p) { guitarProfile = p; }
    const GuitarProfile& getGuitarProfile() const { return guitarProfile; }

    void reset() {
        voices.fill(Voice{}); bassVoice = BassVoice{};
        clearStreaksAndOnsetHist();
        fpHist3 = {}; fpHist6 = {}; pitchHarmHist3 = {};
        hasPitchHarmData = false; harmTopDb = -10.0f;
        prevOnset.fill(0.0f); prevReatt.fill(0.0f); prevFrame.fill(0.0f);
        lastClosedFrame.fill(-1000); lastDropFrame.fill(-1000); strumWindowPickedFrame.fill(-1000);
        lastClosedSec.fill(0.0); lastPickedStrumFrame = -1000; prevRms = 0.0f; rmsHist6.fill(0.0f);
        frameCounter = silentHandFrames = 0; handFret = 3.0f; handConf = static_cast<float>(!cfg.adaptiveHand);
        handBelief.fill(1.0 / static_cast<double>(N_HAND_ZONES));
    }

    int allNotesOff(MidiEvent* outEvents, int maxEvents) {
        int n = 0;
        for (auto& v : voices) if (v.active) closeVoice(v, outEvents, n, maxEvents);
        if (bassVoice.active) closeBassVoice(outEvents, n, maxEvents);
        clearStreaksAndOnsetHist(); strumWindowPickedFrame.fill(-1000);
        return n;
    }

    bool hasActiveUnlatchedVoices() const {
        for (const auto& v : voices) if (v.active && !v.latched) return true;
        return false;
    }

    int processFrame(const float* frameProb, const float* onsetProb, const float* fineProb, float curRms,
                     MidiEvent* outEvents, int maxEvents, const float* offsetProb = nullptr,
                     float brightnessNorm = 0.5f, const float* stringProbs = nullptr,
                     const float* velPred = nullptr, const float* articProbs = nullptr,
                     const float* rawTimbre53x4 = nullptr, const float* reattackProb = nullptr,
                     const float* ageProb = nullptr, const float* reattackProbNext = nullptr,
                     float expressionRms = -1.0f, const float* pitchHarm53 = nullptr) {
        int evCount = 0;
        hasPitchHarmData = (pitchHarm53 != nullptr);
        if (pitchHarm53 != nullptr) {
            const size_t hSlot = static_cast<size_t>(frameCounter % 3);
            float maxH = 0.0f;
            for (int s = 0; s < N_SEMITONES; ++s) { pitchHarmHist3[hSlot][static_cast<size_t>(s)] = pitchHarm53[s]; maxH = std::max(maxH, pitchHarm53[s]); }
            if (maxH > 0.0005f) {
                const float curMaxDb = 20.0f * std::log10(maxH + 1e-7f);
                harmTopDb = selF(curMaxDb > harmTopDb, std::min(-5.0f, 0.75f * harmTopDb + 0.25f * (curMaxDb + 2.5f)), std::max(-14.0f, 0.9992f * harmTopDb - 0.008f));
            }
        }
        const float expRms = selF(expressionRms >= 0.0f, expressionRms, curRms);
        const float effNoiseGate = std::max(cfg.noiseGateRms, dynNoiseFloorRms), effReleaseGate = std::max(cfg.releaseGateRms, dynReleaseFloorRms);
        const float prevMinRms6 = std::min({rmsHist6[0], rmsHist6[1], rmsHist6[2], rmsHist6[3], rmsHist6[4], rmsHist6[5]});
        const int maxVTbl[2] = {std::clamp(cfg.maxVoices, 1, MAX_VOICES), 1};
        const int maxV = maxVTbl[static_cast<size_t>(cfg.monoMode || cfg.vocalMode)];
        const bool bendEnabled = (cfg.bendMode != BendMode::Off), mpeEnabled = (cfg.bendMode == BendMode::MPE);

        const int holdTbl[2] = {std::clamp(cfg.highOnsetHoldFrames, 1, MAX_ONSET_RING), std::clamp(cfg.lowOnsetHoldFrames, 1, MAX_ONSET_RING)};
        const int ringLen = std::max(holdTbl[0], holdTbl[1]), curSlot = frameCounter % ringLen;
        for (int s = 0; s < N_SEMITONES; ++s) onsetHist[static_cast<size_t>(curSlot)][static_cast<size_t>(s)] = onsetProb[s];

        const int lowEnd = std::clamp(cfg.lowPitchCutoffMidi - MIDI_MIN + 1, 0, N_SEMITONES);
        std::array<float, N_SEMITONES> oMem{}, prevFpMin3{}, prevFpMin6{};
        for (int s = 0; s < N_SEMITONES; ++s) {
            const size_t su = static_cast<size_t>(s);
            const int span = holdTbl[static_cast<size_t>(s < lowEnd)];
            float mx = 0.0f;
            for (int k = 0; k < span; ++k) mx = std::max(mx, onsetHist[static_cast<size_t>((curSlot - k + ringLen) % ringLen)][su]);
            oMem[su] = mx;
            prevFpMin3[su] = std::min({fpHist3[0][su], fpHist3[1][su], fpHist3[2][su]});
            prevFpMin6[su] = std::min({fpHist6[0][su], fpHist6[1][su], fpHist6[2][su], fpHist6[3][su], fpHist6[4][su], fpHist6[5][su]});
        }

        if (!cfg.sustainHold) {
            for (auto& v : voices) if (v.active && v.latched) closeVoice(v, outEvents, evCount, maxEvents);
            strumWindowPickedFrame.fill(-1000);
        }

        std::array<bool, N_SEMITONES> activeOnsetMask{}, exactClaimed{}, bendClaimed{};
        bool anyActive = false;
        for (const auto& v : voices) if (v.active) {
            const size_t su = static_cast<size_t>(std::clamp(v.midiOnset - MIDI_MIN, 0, N_SEMITONES - 1));
            exactClaimed[su] = true;
            if (!v.latched) { activeOnsetMask[su] = true; anyActive = true; }
        }
        int nOtherAttacks = 0;
        if (curRms >= effNoiseGate && anyActive)
            for (int s = 0; s < N_SEMITONES; ++s)
                nOtherAttacks += static_cast<int>(!activeOnsetMask[static_cast<size_t>(s)] && onsetProb[s] >= cfg.onsetThresh && frameProb[s] >= cfg.frameOnThresh * 0.8f);

        int stdBendOwnerIdx = -1;
        if (bendEnabled && !mpeEnabled) {
            int newestFrame = -1;
            for (int vi = 0; vi < MAX_VOICES; ++vi) {
                const auto& vv = voices[static_cast<size_t>(vi)];
                if (vv.active && !vv.latched && vv.onsetFrame >= newestFrame) { newestFrame = vv.onsetFrame; stdBendOwnerIdx = vi; }
            }
        }

        const int cc74Target = std::clamp(static_cast<int>(std::lround(brightnessNorm * 127.0f)), 0, 127);
        const auto pMode = effectivePressureMode();
        const size_t vm = static_cast<size_t>(cfg.vocalMode), hasRa = static_cast<size_t>(reattackProb != nullptr);
        static constexpr float kStepOff[2] = {0.35f, 0.25f}, kStepOn[2] = {0.44f, 0.72f};
        const float* raRows[2] = {onsetProb, reattackProb};
        const float* raRow = raRows[hasRa];
        const std::array<float, N_SEMITONES>* prevRaRows[2] = {&prevOnset, &prevReatt};
        const auto& prevRaRow = *prevRaRows[hasRa];

        for (int vi = 0; vi < MAX_VOICES; ++vi) {
            auto& v = voices[static_cast<size_t>(vi)];
            if (!v.active) continue;
            if (!cfg.vocalMode && static_cast<unsigned>(v.assignedString) < 6u && cfg.stringMode[static_cast<size_t>(v.assignedString)] == StringMode::Mute) {
                closeVoice(v, outEvents, evCount, maxEvents); continue;
            }
            if (v.latched) continue;

            const int age = frameCounter - v.onsetFrame;
            v.peakRms = std::max(v.peakRms, curRms);
            const int sOnset = std::clamp(v.midiOnset - MIDI_MIN, 0, N_SEMITONES - 1);
            float curSupport = frameProb[sOnset];
            int sCur = sOnset;

            const bool stepBendsActive = cfg.stepSettledBend || (!bendEnabled && !cfg.vocalMode);
            if (bendEnabled || stepBendsActive) {
                float fineVal = 0.0f;
                const float estMidi = refineFinePitch(fineProb, v.curMidi, selF(stepBendsActive, 1.35f, 0.85f), fineVal);
                if (fineVal >= cfg.frameOffThresh * 0.85f && std::abs(estMidi - static_cast<float>(v.midiOnset)) <= selF(bendEnabled, cfg.maxBendSemitones, 2.5f))
                    v.curMidi += selF(age == 0, 1.0f, cfg.bendSmoothAlpha) * (estMidi - v.curMidi);
                sCur = std::clamp(static_cast<int>(std::lround(v.curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1);
                curSupport = std::max({frameProb[sOnset], frameProb[sCur], fineVal});

                if (stepBendsActive && sCur != sOnset && std::abs(v.curMidi - static_cast<float>(v.midiOnset)) >= 0.72f &&
                    std::abs(v.curMidi - static_cast<float>(MIDI_MIN + sCur)) <= 0.36f && frameProb[sOnset] < kStepOff[vm] && frameProb[sCur] >= kStepOn[vm]) {
                    if (++v.bendStepCount >= cfg.stepBendHoldFrames) {
                        const int newMidi = std::clamp(MIDI_MIN + sCur, cfg.minMidiNote, cfg.maxMidiNote), newS = newMidi - MIDI_MIN;
                        const int newEmitted = computeEmittedMidi(newMidi, v.assignedString);
                        if (newMidi != v.midiOnset && newEmitted != v.emittedMidiNote && !exactClaimed[static_cast<size_t>(newS)]) {
                            emitNoteOff(v, outEvents, evCount, maxEvents);
                            exactClaimed[static_cast<size_t>(sOnset)] = false;
                            lastClosedFrame[static_cast<size_t>(sOnset)] = lastDropFrame[static_cast<size_t>(sOnset)] = frameCounter;
                            v.midiOnset = newMidi; v.curMidi = std::clamp(v.curMidi, static_cast<float>(newMidi) - 0.35f, static_cast<float>(newMidi) + 0.35f);
                            v.onsetFrame = frameCounter; v.onsetSec = static_cast<double>(frameCounter + 1) * HOP_SEC;
                            v.offCount = v.offsetHeadCount = v.silentCount = v.bendStepCount = 0; v.bendUnlocked = v.onsetArmed = false;
                            v.peakOnset = v.minOnsetSincePeak = raRow[newS]; v.lastPitchWheel = 8192;
                            emitNoteOn(v, cc74Target, outEvents, evCount, maxEvents);
                            exactClaimed[static_cast<size_t>(newS)] = true;
                            continue;
                        }
                    }
                } else v.bendStepCount = 0;
            }

            const float curOn = onsetProb[sOnset], curRa = raRow[sOnset], prevRa = prevRaRow[static_cast<size_t>(sOnset)];
            if (!v.onsetArmed && curRa > v.peakOnset) v.peakOnset = v.minOnsetSincePeak = curRa;
            else v.minOnsetSincePeak = std::min(v.minOnsetSincePeak, curRa);

            const bool hitRelValley = (curRa <= std::max(cfg.reattackArmThresh, 0.32f)) &&
                ((cfg.reattackValleyDelta > 0.0f && (v.peakOnset - v.minOnsetSincePeak) >= cfg.reattackValleyDelta) ||
                 (cfg.reattackArmRatio > 0.0f && curRa <= v.peakOnset * cfg.reattackArmRatio));
            if (curRa < cfg.reattackArmThresh || hitRelValley) v.onsetArmed = true;

            bool isReattack = false;
            if (v.onsetArmed && age >= cfg.reattackMinAgeFrames && curRms >= effNoiseGate) {
                const float hasOther = static_cast<float>(nOtherAttacks >= 1);
                if (reattackProb != nullptr) {
                    const float* nextRas[2] = {&prevRa, reattackProbNext + (reattackProbNext != nullptr) * sOnset};
                    const float cmpRa = *nextRas[static_cast<size_t>(reattackProbNext != nullptr)];
                    const bool chordStrum = (nOtherAttacks >= 3) && (frameProb[sOnset] >= cfg.frameOffThresh) &&
                        (std::max({curRa, prevRa * 0.85f, oMem[static_cast<size_t>(sOnset)] * 0.85f}) >= std::max(0.24f, cfg.reattackProbThresh - cfg.chordChangeReattackDrop));
                    const bool stdRa = (curRa >= cfg.reattackProbThresh + hasOther * cfg.reattackProbCrossBoost) && (curRa >= cmpRa) &&
                        (curRa - v.minOnsetSincePeak) >= cfg.reattackValleyDelta * 0.80f && (frameProb[sOnset] >= cfg.frameOnThresh * 0.72f);
                    const float rmsRatio6 = selF(prevMinRms6 > 1e-4f, curRms / std::max(1e-4f, prevMinRms6), 1.0f);
                    const bool bodyRescue = (frameProb[sOnset] >= 0.74f) && (curOn >= 0.42f) &&
                        (curRa >= 0.29f + hasOther * cfg.reattackProbCrossBoost * 0.5f) && (curRa >= prevRa) && (rmsRatio6 >= 1.35f);
                    isReattack = chordStrum || stdRa || bodyRescue;
                } else if (nOtherAttacks >= 3) {
                    isReattack = oMem[static_cast<size_t>(sOnset)] >= std::max(0.24f, cfg.reattackThresh - cfg.chordChangeReattackDrop) && frameProb[sOnset] >= cfg.frameOffThresh;
                } else {
                    isReattack = (curOn >= cfg.reattackThresh + hasOther * cfg.crossStrReattackBoost) && (curOn >= prevOnset[static_cast<size_t>(sOnset)]) &&
                                 (curOn - v.minOnsetSincePeak) >= cfg.reattackValleyDelta * 0.80f && (frameProb[sOnset] >= cfg.frameOnThresh * 0.72f);
                }
            }

            if (isReattack) {
                const double baseEnd = static_cast<double>(frameCounter + 1) * HOP_SEC;
                double onSecR = baseEnd;
                float pullbackR = 0.0f;
                if (ageProb != nullptr || reattackProb != nullptr) {
                    const double prevOns[2] = {static_cast<double>(v.onsetFrame + 1) * HOP_SEC, v.onsetSec};
                    onSecR = std::max(prevOns[static_cast<size_t>(v.onsetSec > 0.0)] + 0.012, computeSubhopOnsetSec(frameCounter, sOnset, ageProb));
                    pullbackR = static_cast<float>(std::max(0.0, baseEnd - onSecR));
                }
                emitNoteOff(v, outEvents, evCount, maxEvents, pullbackR);
                lastClosedFrame[static_cast<size_t>(sOnset)] = lastDropFrame[static_cast<size_t>(sOnset)] = frameCounter;
                lastClosedSec[static_cast<size_t>(sOnset)] = onSecR;
                float fv = 0.0f;
                const float estM = refineFinePitch(fineProb, static_cast<float>(v.midiOnset), 0.5f, fv);
                v.curMidi = selF(bendEnabled && std::abs(estM - static_cast<float>(v.midiOnset)) < 0.5f, estM, static_cast<float>(v.midiOnset));
                v.onsetFrame = frameCounter; v.onsetSec = onSecR;
                v.velocity = computeVelocityWithNeural(sOnset, curRms, false, 0.15f, velPred);
                v.offCount = v.offsetHeadCount = v.silentCount = 0; v.onsetArmed = v.bendUnlocked = v.latched = false;
                v.peakOnset = v.minOnsetSincePeak = curRa; v.peakRms = curRms;
                emitNoteOn(v, cc74Target, outEvents, evCount, maxEvents, pullbackR);
                exactClaimed[static_cast<size_t>(sOnset)] = true;
                clearOnsetCol(static_cast<size_t>(sOnset), ringLen);
                continue;
            }

            const float effFrOff = selF(cfg.attackHoldFrames > 0 && age < cfg.attackHoldFrames, std::min(cfg.frameOffThresh, cfg.attackFrameOffThresh), cfg.frameOffThresh);
            if (curRms < effReleaseGate || (curRms < effReleaseGate * 1.25f && v.silentCount > 0)) { v.silentCount++; v.offCount++; v.offsetHeadCount = 0; }
            else if (curSupport < effFrOff) { v.silentCount = 0; v.offCount++; v.offsetHeadCount = 0; }
            else {
                v.silentCount = v.offCount = 0;
                if (offsetProb != nullptr && cfg.offsetThresh > 0.0f) {
                    const float muteB = static_cast<float>(articProbs != nullptr && articProbs[static_cast<size_t>(sOnset * 4 + 3)] >= 0.48f) * std::max(0.0f, cfg.articMuteReleaseBoost);
                    v.offsetHeadCount = (v.offsetHeadCount + 1) * static_cast<int>((std::max(offsetProb[sOnset], offsetProb[sCur]) + muteB) >= cfg.offsetThresh && frameProb[sOnset] < cfg.offsetFrameCap);
                }
            }

            if ((v.offCount >= cfg.offHoldFrames && age >= cfg.minNoteFrames) || (v.offsetHeadCount >= cfg.offsetHoldFrames && age >= cfg.minNoteFrames) || (v.silentCount >= cfg.silenceOffFrames)) {
                if (cfg.sustainHold) v.latched = true;
                else { closeVoice(v, outEvents, evCount, maxEvents); exactClaimed[static_cast<size_t>(sOnset)] = false; }
            } else {
                if (bendEnabled && (mpeEnabled || vi == stdBendOwnerIdx)) {
                    const int pbVal = semitonesToPitchWheel(evalEffectiveBend(v));
                    emitDelta(outEvents, evCount, maxEvents, EventType::PitchBend, v.channel, pbVal, 0, v.lastPitchWheel, pbVal, 2);
                }
                if (mpeEnabled && pMode != PressureMode::Off) {
                    const float r = std::clamp(static_cast<float>(age) / 31.0f, 0.0f, 1.0f);
                    const float presNorm = selF(pMode == PressureMode::BowSwell, (r * r * (3.0f - 2.0f * r)) * std::clamp(std::pow(expRms / 0.22f, 0.45f), 0.18f, 1.0f), std::pow(expRms / 0.25f, 0.55f));
                    const int pVal = std::clamp(static_cast<int>(std::lround(presNorm * 127.0f)), 0, 127);
                    emitDelta(outEvents, evCount, maxEvents, EventType::ChannelPressure, v.channel, 0, pVal, v.lastPressure, pVal, 3);
                }
                if (mpeEnabled && cfg.emitTimbreCC74)
                    emitDelta(outEvents, evCount, maxEvents, EventType::TimbreCC74, v.channel, 74, cc74Target, v.lastTimbre, cc74Target, 3);
                if (std::abs(v.curMidi - static_cast<float>(v.midiOnset)) < 0.35f &&
                    ((prevFrame[static_cast<size_t>(sOnset)] - frameProb[sOnset] >= 0.25f) || (offsetProb != nullptr && offsetProb[sOnset] >= 0.35f)))
                    lastDropFrame[static_cast<size_t>(sOnset)] = frameCounter;
                exactClaimed[static_cast<size_t>(sOnset)] = true;
                if (bendEnabled) {
                    const int rad = static_cast<int>(std::abs(v.curMidi - static_cast<float>(v.midiOnset)) > 0.45f);
                    for (int ds = -rad; ds <= rad; ++ds) {
                        const int idx = sCur + ds;
                        if (static_cast<unsigned>(idx) < static_cast<unsigned>(N_SEMITONES) && idx != sOnset) bendClaimed[static_cast<size_t>(idx)] = true;
                    }
                }
            }
        }

        while (countActiveVoices() > maxV) {
            const int wIdx = findWeakestVoice(frameProb);
            if (wIdx < 0) break;
            closeVoice(voices[static_cast<size_t>(wIdx)], outEvents, evCount, maxEvents);
        }

        if (curRms >= effNoiseGate) {
            struct Cand { float score; int semi; bool isLegato; float onsetPeak; };
            std::array<Cand, N_SEMITONES> cands{};
            int nCands = 0;

            const int sLo = std::clamp(cfg.minMidiNote - MIDI_MIN, 0, N_SEMITONES - 1), sHi = std::clamp(cfg.maxMidiNote - MIDI_MIN, 0, N_SEMITONES - 1);
            const bool recentStrum = (lastPickedStrumFrame >= 0 && (frameCounter - lastPickedStrumFrame) <= 5);
            int nStrumAnchors = 0, firstStrumAnchorS = -1;
            if (cfg.chordStrumFrameDrop > 0.0f && maxV > 1 && !recentStrum)
                for (int sChk = sLo; sChk <= sHi; ++sChk)
                    if (!exactClaimed[static_cast<size_t>(sChk)] && oMem[static_cast<size_t>(sChk)] >= cfg.onsetThresh && frameProb[sChk] >= cfg.frameOnThresh) {
                        if (firstStrumAnchorS < 0) firstStrumAnchorS = sChk;
                        if (++nStrumAnchors >= 2) break;
                    }

            for (int s = sLo; s <= sHi; ++s) {
                const size_t su = static_cast<size_t>(s);
                if (exactClaimed[su]) { frameStreak[su] = legatoStreak[su] = hopoStreak[su] = rapidStreak[su] = 0; continue; }
                const float fVal = frameProb[s];
                float profBoost = 0.0f;
                if (guitarProfile.calibrated && stringProbs != nullptr) {
                    for (size_t k = 0; k < 6; ++k) profBoost += stringProbs[su * 6u + k] * guitarProfile.stringOnsetBoost[k];
                    profBoost = std::clamp(profBoost, -0.02f, 0.08f);
                }
                float artBoost = 0.0f;
                if (articProbs != nullptr && cfg.articLegatoBoost > 0.0f) {
                    const float pHS = articProbs[su * 4u + 1u] + articProbs[su * 4u + 2u];
                    artBoost = static_cast<float>(pHS >= 0.42f) * cfg.articLegatoBoost * std::clamp((pHS - 0.35f) * 1.6f, 0.0f, 1.0f);
                }
                const float oVal = std::clamp(oMem[su] + profBoost + artBoost, 0.0f, 1.0f);
                const int candMidi = MIDI_MIN + s;
                const float effFrameOn = std::max(0.45f, cfg.frameOnThresh - std::max(0.0f, cfg.lowBassFrameDrop) * std::clamp(static_cast<float>(46 - candMidi) * 0.25f, 0.0f, 1.0f));

                frameStreak[su]  = (frameStreak[su] + 1)  * static_cast<int>(fVal >= effFrameOn);
                legatoStreak[su] = (legatoStreak[su] + 1) * static_cast<int>(fVal >= cfg.legatoFrameThresh);
                hopoStreak[su]   = (hopoStreak[su] + 1)   * static_cast<int>(fVal >= cfg.legatoHopoFrameThresh);
                rapidStreak[su]  = (rapidStreak[su] + 1)  * static_cast<int>(fVal >= cfg.rapidRiseFrameThresh);

                if (cfg.suppressAdjacentOnset &&
                    ((s > 0 && (frameProb[s - 1] + 0.5f * oMem[su - 1u]) > (fVal + 0.5f * oVal) + 0.12f) ||
                     (s < N_SEMITONES - 1 && (frameProb[s + 1] + 0.5f * oMem[su + 1u]) > (fVal + 0.5f * oVal) + 0.12f))) continue;

                const bool recentlyClosed = (frameCounter - lastClosedFrame[su]) < cfg.reopenCooldownFrames;
                const bool softRiseReady = (cfg.softRiseFrameThresh <= 1.0f) && (fVal >= cfg.softRiseFrameThresh) &&
                    (selF(s <= 6, prevFpMin6[su], prevFpMin3[su]) <= cfg.softRisePrevCap) && (oVal >= cfg.softRiseOnsetMin) &&
                    (frameStreak[su] >= cfg.softRiseConfirmFrames) && !recentlyClosed;

                const float curOp = onsetProb[s];
                const bool fastJointOk = (cfg.fastFrameOnThresh <= 1.0f) && (curOp >= cfg.fastOnsetThresh) &&
                    (fVal >= cfg.fastFrameOnThresh) && ((curOp + fVal) >= cfg.fastJointSum) && (fVal >= prevFrame[su] - 0.02f);
                const bool inStrumForS = (cfg.chordStrumFrameDrop > 0.0f && maxV > 1) && (recentStrum || nStrumAnchors >= 2 || (nStrumAnchors == 1 && firstStrumAnchorS != s));
                const bool strumAssistOk = inStrumForS && (oVal >= cfg.onsetThresh + 0.04f) && (fVal >= effFrameOn - cfg.chordStrumFrameDrop) && (fVal >= prevFrame[su] - 0.02f);

                const bool pickedReady =
                    ((oVal >= cfg.onsetThresh) && (!bendClaimed[su] || oVal >= 0.38f) &&
                     (frameStreak[su] >= cfg.confirmFrames || fastJointOk || strumAssistOk ||
                      (frameStreak[su] >= 1 && oVal >= cfg.fastOnsetThresh && fVal >= effFrameOn + 0.04f) || (oVal >= 0.88f && fVal >= 0.82f)) &&
                     (!recentlyClosed || curOp >= cfg.reattackThresh)) ||
                    (softRiseReady && !bendClaimed[su]);

                bool nearbyHopoSrc = false;
                if (cfg.legatoHopoFrameThresh <= 1.0f && hopoStreak[su] >= cfg.legatoHopoConfirmFrames) {
                    bool nearActiveBend = false;
                    for (const auto& av : voices)
                        if (av.active && !av.latched && std::abs(av.curMidi - static_cast<float>(av.midiOnset)) > 0.35f && std::abs(static_cast<float>(candMidi) - av.curMidi) <= 2.5f) {
                            nearActiveBend = true; break;
                        }
                    if (!nearActiveBend)
                        for (int sn = std::max(0, s - cfg.legatoHopoMaxInterval); sn <= std::min(N_SEMITONES - 1, s + cfg.legatoHopoMaxInterval); ++sn)
                            if (sn != s && (frameCounter - lastDropFrame[static_cast<size_t>(sn)]) <= cfg.legatoHopoWindowFrames) { nearbyHopoSrc = true; break; }
                }

                const bool rapidRiseReady = (cfg.rapidRiseFrameThresh <= 1.0f) && !bendClaimed[su] && !recentlyClosed &&
                    (fVal >= cfg.rapidRiseFrameThresh) && ((fVal - prevFpMin3[su]) >= cfg.rapidRiseDelta) &&
                    (oVal >= cfg.rapidRiseOnsetMin) && (rapidStreak[su] >= cfg.rapidRiseConfirmFrames);
                const bool legatoReady = !bendClaimed[su] && !recentlyClosed &&
                    (legatoStreak[su] >= cfg.legatoConfirmFrames || (nearbyHopoSrc && oVal >= cfg.legatoHopoOnsetThresh) || rapidRiseReady);

                if (pickedReady) cands[static_cast<size_t>(nCands++)] = {0.55f * oVal + 0.45f * fVal, s, false, oVal};
                else if (legatoReady) cands[static_cast<size_t>(nCands++)] = {fVal * 0.85f, s, true, oVal};
            }

            std::sort(cands.begin(), cands.begin() + nCands, [](const Cand& a, const Cand& b) { return a.score > b.score; });

            if (cfg.sustainHold) {
                bool hasOldLatched = false;
                for (const auto& v : voices) if (v.active && v.latched && (frameCounter - v.onsetFrame) > 8) { hasOldLatched = true; break; }
                if (hasOldLatched) {
                    for (int ci = 0; ci < nCands; ++ci) if (!cands[static_cast<size_t>(ci)].isLegato) strumWindowPickedFrame[static_cast<size_t>(cands[static_cast<size_t>(ci)].semi)] = frameCounter;
                    int distinctStrumNotes = 0;
                    for (int s = 0; s < N_SEMITONES; ++s) distinctStrumNotes += static_cast<int>((frameCounter - strumWindowPickedFrame[static_cast<size_t>(s)]) <= 7);
                    if (distinctStrumNotes >= 3) {
                        for (auto& v : voices) if (v.active && v.latched && (frameCounter - v.onsetFrame) > 8) closeVoice(v, outEvents, evCount, maxEvents);
                        strumWindowPickedFrame.fill(-1000);
                    }
                } else strumWindowPickedFrame.fill(-1000);
            }

            std::array<bool, N_SEMITONES> picked{}, activeOrPicked{};
            std::array<int, N_SEMITONES> activeOnsetFrame{};
            activeOnsetFrame.fill(-1);
            int activeOrPickedCount = 0;
            for (const auto& v : voices) if (v.active && !v.latched) {
                const size_t su = static_cast<size_t>(std::clamp(v.midiOnset - MIDI_MIN, 0, N_SEMITONES - 1));
                if (!activeOrPicked[su]) { activeOrPicked[su] = true; activeOrPickedCount++; }
                activeOnsetFrame[su] = v.onsetFrame;
            }

            auto releaseActiveMask = [&](int onsetMidi) {
                const int stolenS = onsetMidi - MIDI_MIN;
                if (static_cast<unsigned>(stolenS) < static_cast<unsigned>(N_SEMITONES)) {
                    const size_t su = static_cast<size_t>(stolenS);
                    if (activeOrPicked[su]) { activeOrPicked[su] = false; activeOrPickedCount = std::max(0, activeOrPickedCount - 1); }
                    activeOnsetFrame[su] = -1;
                }
            };

            const bool useHexNeural = (cfg.hexMode && stringProbs != nullptr && maxV > 1);
            std::array<Cand, MAX_VOICES> acceptedBatch{};
            int nAccepted = 0;

            for (int ci = 0; ci < nCands; ++ci) {
                const auto& c = cands[static_cast<size_t>(ci)];
                const size_t csu = static_cast<size_t>(c.semi);
                if (cfg.suppressAdjacentOnset) {
                    const bool adjPicked = (c.semi > 0 && picked[csu - 1u]) || (c.semi + 1 < N_SEMITONES && picked[csu + 1u]);
                    const bool adjStrong = (!c.isLegato) && (c.onsetPeak >= cfg.onsetThresh) && (frameProb[c.semi] >= cfg.frameOnThresh + 0.08f);
                    if (adjPicked && c.score < 0.72f && !adjStrong) continue;
                }

                if (cfg.octaveConfirmFrames > 1) {
                    const bool isSubOct = (c.semi + 12 < N_SEMITONES) && activeOrPicked[csu + 12u];
                    const bool isUpOct = ((c.semi >= 12) && activeOrPicked[csu - 12u]) || ((c.semi >= 19) && activeOrPicked[csu - 19u]);
                    if (isSubOct && frameStreak[csu] < cfg.octaveConfirmFrames && onsetProb[c.semi] < selF(c.semi <= 14 && activeOrPickedCount >= 3, 0.36f, cfg.subOctOpBypass)) continue;
                    if (isUpOct && activeOrPickedCount <= 2 && frameStreak[csu] < cfg.octaveConfirmFrames && onsetProb[c.semi] < cfg.octaveConfirmOpBypass) continue;
                }

                if (!cfg.vocalMode && cfg.harmonicGhostMargin > 0.0f) {
                    bool isWeakGhost = false;
                    for (int harmIv : {12, 19}) {
                        const int fund = c.semi - harmIv;
                        if (fund >= 0 && activeOrPicked[static_cast<size_t>(fund)]) {
                            const float pFloor = selF(harmIv == 12, 0.80f, 0.84f), oFloor = selF(harmIv == 12, 0.30f, 0.34f);
                            if (!c.isLegato && frameProb[c.semi] >= pFloor && c.onsetPeak >= oFloor) continue;
                            if (!c.isLegato && activeOnsetFrame[static_cast<size_t>(fund)] >= 0 &&
                                frameCounter >= activeOnsetFrame[static_cast<size_t>(fund)] + 2 && oMem[csu] >= cfg.onsetThresh * 0.75f) continue;
                            if (c.score < std::max(frameProb[fund], onsetProb[fund]) - cfg.harmonicGhostMargin &&
                                (c.isLegato || c.onsetPeak < selF(activeOrPickedCount >= 3, 0.22f, cfg.harmonicGhostOpCap))) { isWeakGhost = true; break; }
                        }
                    }
                    if (isWeakGhost) continue;
                }

                const int midiNote = MIDI_MIN + c.semi;
                int topStr = -1;
                if (useHexNeural) topStr = argmaxN(stringProbs + csu * 6u, 6);
                else topStr = choosePhysicalString(midiNote, c.semi, stringProbs);
                if (static_cast<unsigned>(topStr) < 6u && cfg.stringMode[static_cast<size_t>(topStr)] == StringMode::Mute) continue;

                if (useHexNeural && !c.isLegato) {
                    const float* pStr = stringProbs + csu * 6u;
                    if (pStr[topStr] >= cfg.hexStealProb) {
                        std::array<bool, 6> usedStr{};
                        for (const auto& vv : voices) if (vv.active && !vv.latched && static_cast<unsigned>(vv.assignedString) < 6u) usedStr[static_cast<size_t>(vv.assignedString)] = true;
                        bool hasAltFree = false;
                        for (int k = 0; k < 6; ++k) if (!usedStr[static_cast<size_t>(k)] && pStr[k] >= cfg.hexAltFreeProb) { hasAltFree = true; break; }
                        if (usedStr[static_cast<size_t>(topStr)] && !hasAltFree) {
                            for (auto& vv : voices) if (vv.active && !vv.latched && vv.assignedString == topStr) {
                                const int vAge = frameCounter - vv.onsetFrame, vs = std::clamp(static_cast<int>(std::lround(vv.curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1);
                                const bool vDecaying = (vv.offCount > 0 || vv.offsetHeadCount > 0 || frameProb[vs] < prevFrame[static_cast<size_t>(vs)] - 0.03f || (offsetProb != nullptr && offsetProb[vs] >= 0.30f));
                                const bool vGlitch = (vAge < 3) && (pStr[topStr] >= 0.75f) && (vDecaying || frameProb[vs] < frameProb[c.semi] - 0.10f);
                                if (vGlitch || (vAge >= 3 && (vDecaying || (pStr[topStr] >= cfg.hexForceStealProb && vAge >= cfg.hexForceStealMinAge)))) {
                                    releaseActiveMask(vv.midiOnset); closeVoice(vv, outEvents, evCount, maxEvents);
                                }
                                break;
                            }
                        }
                    }
                }

                for (auto& vv : voices) if (vv.active && vv.latched && vv.midiOnset == midiNote) { closeVoice(vv, outEvents, evCount, maxEvents); break; }

                if (countActiveVoices() + nAccepted >= maxV) {
                    int wIdx = findOldestLatchedVoice();
                    float stealMargin = 0.16f;
                    if (wIdx < 0 && maxV > 1 && !c.isLegato) {
                        float minDecProb = 2.0f;
                        for (int vi = 0; vi < MAX_VOICES; ++vi) {
                            const auto& vv = voices[static_cast<size_t>(vi)];
                            if (!vv.active) continue;
                            const int vs = std::clamp(static_cast<int>(std::lround(vv.curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1), vAge = frameCounter - vv.onsetFrame;
                            const bool isDecaying = (vv.offCount > 0 || vv.offsetHeadCount > 0 || frameProb[vs] < cfg.frameOffThresh ||
                                (vAge >= cfg.swapStealMinAge && (frameProb[vs] < prevFrame[static_cast<size_t>(vs)] - 0.04f || (offsetProb != nullptr && offsetProb[vs] >= 0.35f))));
                            if (isDecaying && frameProb[vs] < minDecProb) { minDecProb = frameProb[vs]; wIdx = vi; }
                        }
                        if (wIdx >= 0) stealMargin = cfg.swapStealMargin;
                    }
                    if (wIdx < 0) wIdx = findWeakestVoice(frameProb);
                    if (wIdx < 0) break;

                    auto& wv = voices[static_cast<size_t>(wIdx)];
                    const int ws = std::clamp(static_cast<int>(std::lround(wv.curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1), wAge = frameCounter - wv.onsetFrame;
                    bool monoCanSteal = false;
                    if (cfg.vocalMode) monoCanSteal = (!c.isLegato || c.score > frameProb[ws] + 0.10f);
                    else if (wAge < 4) monoCanSteal = (frameProb[ws] < cfg.frameOffThresh) || (!c.isLegato && c.score > frameProb[ws] + 0.08f && c.onsetPeak >= 0.48f);
                    else monoCanSteal = (!c.isLegato && (c.score > frameProb[ws] || wv.offCount > 0 || c.onsetPeak >= 0.52f || frameProb[ws] < cfg.frameOnThresh)) || (c.isLegato && c.score > frameProb[ws] + 0.10f);

                    const bool canSteal = (maxV == 1 && monoCanSteal) || (maxV != 1 && c.score > frameProb[ws] + stealMargin);
                    if (!(wv.latched || canSteal)) continue;
                    releaseActiveMask(wv.midiOnset); closeVoice(wv, outEvents, evCount, maxEvents);
                }

                if (nAccepted < MAX_VOICES) {
                    acceptedBatch[static_cast<size_t>(nAccepted++)] = c;
                    picked[csu] = true;
                    if (!c.isLegato) lastPickedStrumFrame = frameCounter;
                    if (!activeOrPicked[csu]) { activeOrPicked[csu] = true; activeOrPickedCount++; }
                }
            }

            silentHandFrames = 0;
            if (nAccepted > 0) {
                const float effHandPrior = cfg.hexHandPrior * selF(!cfg.hmmHand && cfg.adaptiveHand, handConf, 1.0f);
                const double* beliefs[2] = {nullptr, handBelief.data()};
                const double* activeBelief = beliefs[static_cast<size_t>(cfg.hmmHand)];
                const GuitarProfile* profs[2] = {nullptr, &guitarProfile};
                const GuitarProfile* profPtr = profs[static_cast<size_t>(guitarProfile.calibrated)];
                std::array<int, MAX_VOICES> assignedStrings{-1, -1, -1, -1, -1, -1};
                if (stringProbs != nullptr) {
                    std::array<bool, 6> usedStr{};
                    int activeMinFret = 99, activeMaxFret = -1;
                    if (useHexNeural)
                        for (const auto& vv : voices) if (vv.active && static_cast<unsigned>(vv.assignedString) < 6u) {
                            usedStr[static_cast<size_t>(vv.assignedString)] = true;
                            const int fr = vv.midiOnset - cfg.tuningOpenMidi[static_cast<size_t>(vv.assignedString)];
                            if (fr > 0) { activeMinFret = std::min(activeMinFret, fr); activeMaxFret = std::max(activeMaxFret, fr); }
                        }
                    std::array<int, 6> availStr{};
                    int nAvail = 0;
                    for (int k = 0; k < 6; ++k) if (!usedStr[static_cast<size_t>(k)] && cfg.stringMode[static_cast<size_t>(k)] != StringMode::Mute) availStr[static_cast<size_t>(nAvail++)] = k;
                    if (useHexNeural)
                        optimalHexAssign(acceptedBatch.data(), nAccepted, stringProbs, availStr.data(), nAvail, cfg.tuningOpenMidi.data(), handFret,
                                         effHandPrior, cfg.hexChordSpanPen, activeMinFret, activeMaxFret, cfg.openHighPenMult, activeBelief, profPtr, rawTimbre53x4, assignedStrings.data());
                    else
                        for (int ai = 0; ai < nAccepted; ++ai)
                            optimalHexAssign(&acceptedBatch[static_cast<size_t>(ai)], 1, stringProbs, availStr.data(), nAvail, cfg.tuningOpenMidi.data(), handFret,
                                             effHandPrior, 0.0f, 99, -1, cfg.openHighPenMult, activeBelief, profPtr, rawTimbre53x4, &assignedStrings[static_cast<size_t>(ai)]);
                }

                for (int ai = 0; ai < nAccepted; ++ai) {
                    const auto& c = acceptedBatch[static_cast<size_t>(ai)];
                    const size_t csu = static_cast<size_t>(c.semi);
                    const int midiNote = MIDI_MIN + c.semi;
                    int physStr = assignedStrings[static_cast<size_t>(ai)];
                    if (physStr < 0) physStr = choosePhysicalString(midiNote, c.semi, stringProbs);
                    if (static_cast<unsigned>(physStr) < 6u && cfg.stringMode[static_cast<size_t>(physStr)] == StringMode::Mute) continue;

                    if (static_cast<unsigned>(physStr) < 6u) {
                        const int fr = midiNote - cfg.tuningOpenMidi[static_cast<size_t>(physStr)];
                        float pConf = 0.5f;
                        if (stringProbs != nullptr) pConf = stringProbs[csu * 6u + static_cast<size_t>(physStr)];
                        if (cfg.hmmHand) {
                            if (fr >= 0 && fr <= 24) updateHandBelief(fr, pConf);
                        } else if (cfg.adaptiveHand) {
                            if (fr > 0) {
                                if (handConf < 0.25f) { handFret = static_cast<float>(fr); handConf = 0.55f + 0.35f * pConf; }
                                else { handFret += (0.22f + 0.35f * pConf) * (static_cast<float>(fr) - handFret); handConf = std::min(1.0f, handConf + 0.20f); }
                            } else if (fr == 0 && handConf < 0.25f) { handFret = 2.0f; handConf = 0.35f; }
                        } else if (fr > 0) handFret = 0.72f * handFret + 0.28f * static_cast<float>(fr);
                    }

                    const bool hexCh = cfg.hexStringMpe && mpeEnabled && physStr >= 0;
                    int slot = -1;
                    if (hexCh) {
                        const int targetCh = 2 + physStr;
                        for (int vi = 0; vi < MAX_VOICES; ++vi)
                            if (voices[static_cast<size_t>(vi)].active && (voices[static_cast<size_t>(vi)].assignedString == physStr || voices[static_cast<size_t>(vi)].channel == targetCh)) {
                                closeVoice(voices[static_cast<size_t>(vi)], outEvents, evCount, maxEvents);
                                if (slot < 0) slot = vi;
                            }
                    }
                    if (slot < 0) slot = findFreeVoiceSlot();
                    if (slot < 0) continue;

                    frameStreak[csu] = legatoStreak[csu] = hopoStreak[csu] = rapidStreak[csu] = 0;
                    if (!c.isLegato) clearOnsetCol(csu, ringLen);

                    float fv = 0.0f;
                    const float estM = refineFinePitch(fineProb, static_cast<float>(midiNote), 0.5f, fv);
                    const double baseEnd = static_cast<double>(frameCounter + 1) * HOP_SEC;
                    double onSecN = baseEnd;
                    if (ageProb != nullptr) onSecN = computeSubhopOnsetSec(frameCounter, c.semi, ageProb);
                    const float pullbackN = static_cast<float>(std::max(0.0, baseEnd - onSecN));

                    auto& v = voices[static_cast<size_t>(slot)];
                    v = Voice{};
                    v.active = true; v.midiOnset = midiNote;
                    v.curMidi = selF(bendEnabled && std::abs(estM - static_cast<float>(midiNote)) < 0.45f, estM, static_cast<float>(midiNote));
                    v.onsetFrame = frameCounter; v.onsetSec = onSecN;
                    v.velocity = computeVelocityWithNeural(c.semi, std::max(curRms, prevRms), c.isLegato, 0.12f, velPred);
                    v.assignedString = physStr;
                    if (articProbs != nullptr) {
                        const float* ap = articProbs + csu * 4u;
                        const int bestA = argmaxN(ap, 4);
                        if (bestA > 0 && ap[bestA] >= 0.42f) v.articulation = static_cast<uint8_t>(bestA);
                    }
                    if (hexCh) v.channel = 2 + physStr; else v.channel = allocChannel();
                    v.peakRms = curRms; v.peakOnset = v.minOnsetSincePeak = raRow[c.semi];
                    emitNoteOn(v, cc74Target, outEvents, evCount, maxEvents, pullbackN);
                }
            }
        } else {
            lastPickedStrumFrame = -1000;
            clearStreaksAndOnsetHist();
            if (countActiveVoices() == 0) {
                if (++silentHandFrames > 250) {
                    if (cfg.hmmHand) { constexpr double kUnif = 0.008 / static_cast<double>(N_HAND_ZONES); for (double& b : handBelief) b = 0.992 * b + kUnif; }
                    else if (cfg.adaptiveHand) handConf = std::max(0.0f, handConf * 0.992f);
                    else handFret = 0.99f * handFret + 0.03f;
                }
            } else silentHandFrames = 0;
        }

        updateBassOctaveVoice(cc74Target, outEvents, evCount, maxEvents);

        for (int s = 0; s < N_SEMITONES; ++s) {
            const size_t su = static_cast<size_t>(s);
            fpHist3[static_cast<size_t>(frameCounter % 3)][su] = fpHist6[static_cast<size_t>(frameCounter % 6)][su] = prevFrame[su] = frameProb[s];
            prevOnset[su] = onsetProb[s];
            if (reattackProb != nullptr) prevReatt[su] = reattackProb[s];
        }
        prevRms = curRms; rmsHist6[static_cast<size_t>(frameCounter % 6)] = curRms; frameCounter++;

        float suffixMaxPullback = 0.0f;
        for (int e = evCount - 1; e >= 0; --e) { suffixMaxPullback = std::max(suffixMaxPullback, outEvents[e].pullbackSec); outEvents[e].pullbackSec = suffixMaxPullback; }
        return evCount;
    }

    std::array<ActiveVoiceSnapshot, MAX_VOICES> getActiveSnapshot() const {
        std::array<ActiveVoiceSnapshot, MAX_VOICES> out{};
        for (size_t i = 0; i < MAX_VOICES; ++i) {
            const auto& v = voices[i];
            const float rawB = v.curMidi - static_cast<float>(v.midiOnset);
            const float bend = selF(cfg.pitchQuantize > 0.001f, applyPitchQuantize(static_cast<float>(v.midiOnset), rawB), rawB);
            out[i] = {v.active, v.midiOnset, v.emittedMidiNote, static_cast<float>(v.midiOnset) + bend, bend, v.velocity, v.channel, v.latched, v.assignedString, v.articulation};
        }
        return out;
    }

    BassOctaveSnapshot getBassOctaveSnapshot() const { return {bassVoice.active, bassVoice.emittedMidiNote, bassVoice.channel}; }

    static float refineFinePitch(const float* fineRow, float centerMidi, float searchSemi, float& peakValOut) {
        const float cBin = (centerMidi - static_cast<float>(MIDI_MIN)) * static_cast<float>(BINS_PER_SEMI) + 1.0f;
        const int rBins = static_cast<int>(std::lround(searchSemi * static_cast<float>(BINS_PER_SEMI)));
        const int lo = std::max(0, static_cast<int>(std::floor(cBin)) - rBins), hi = std::min(N_BINS - 1, static_cast<int>(std::ceil(cBin)) + rBins);
        if (lo > hi) { peakValOut = 0.0f; return centerMidi; }
        const int bestB = lo + argmaxN(fineRow + lo, hi - lo + 1);
        peakValOut = fineRow[bestB];
        float delta = 0.0f;
        if (bestB > 0 && bestB < N_BINS - 1) {
            const float y0 = fineRow[bestB - 1], y1 = fineRow[bestB], y2 = fineRow[bestB + 1], denom = y0 - 2.0f * y1 + y2;
            if (std::abs(denom) > 1e-7f && y1 >= y0 && y1 >= y2) delta = std::clamp(0.5f * (y0 - y2) / denom, -0.5f, 0.5f);
        }
        return static_cast<float>(MIDI_MIN) + (static_cast<float>(bestB) + delta - 1.0f) / static_cast<float>(BINS_PER_SEMI);
    }

private:
    struct Voice {
        bool active{false}, onsetArmed{false}, bendUnlocked{false}, latched{false};
        int midiOnset{60}, emittedMidiNote{60}, onsetFrame{0}, channel{2}, assignedString{-1};
        int offCount{0}, offsetHeadCount{0}, silentCount{0}, lastPitchWheel{8192}, lastPressure{0}, lastTimbre{64}, bendStepCount{0};
        float curMidi{60.0f}, velocity{0.8f}, peakOnset{0.0f}, minOnsetSincePeak{1.0f}, peakRms{0.0f};
        double onsetSec{0.0};
        uint8_t articulation{0};
    };

    struct BassVoice {
        bool active{false};
        int sourceVoiceSlot{-1}, sourceOnsetFrame{-1}, emittedMidiNote{0}, channel{8}, lastPitchWheel{8192}, lastPressure{0}, lastTimbre{64};
    };

    static inline float selF(bool c, float t, float f) noexcept { return f + static_cast<float>(c) * (t - f); }
    static int argmaxN(const float* p, int n) noexcept { int b = 0; for (int k = 1; k < n; ++k) if (p[k] > p[b]) b = k; return b; }

    void clearStreaksAndOnsetHist() {
        frameStreak.fill(0); legatoStreak.fill(0); hopoStreak.fill(0); rapidStreak.fill(0);
        onsetHist = {};
    }
    void clearOnsetCol(size_t su, int ringLen) {
        for (int r = 0; r < ringLen; ++r) onsetHist[static_cast<size_t>(r)][su] = 0.0f;
    }

    PressureMode effectivePressureMode() const {
        const PressureMode tbl[2] = {static_cast<PressureMode>(static_cast<int>(cfg.emitPressure)), cfg.pressureMode};
        return tbl[static_cast<size_t>(cfg.pressureMode != PressureMode::Off)];
    }

    float evalEffectiveBend(Voice& v) const {
        const float rawBend = v.curMidi - static_cast<float>(v.midiOnset);
        if (cfg.pitchQuantize > 0.001f) return applyPitchQuantize(static_cast<float>(v.midiOnset), rawBend);
        return applyBendDeadzone(rawBend, v.bendUnlocked);
    }

    int quantizeMidiToScale(int rawMidi) const {
        static constexpr uint16_t kMasks[8] = {0x0FFF, 0x0AB5, 0x05AD, 0x0295, 0x04A9, 0x04E9, 0x06AD, 0x06B5};
        const uint16_t mask = kMasks[std::clamp(static_cast<int>(cfg.scaleType), 0, 7)];
        const int root = ((cfg.scaleRoot % 12) + 12) % 12, pc = (((rawMidi - root) % 12) + 12) % 12;
        if ((mask >> pc) & 1u) return std::clamp(rawMidi, 0, 127);
        for (int d = 1; d <= 6; ++d) {
            if ((mask >> ((pc - d + 12) % 12)) & 1u) return std::clamp(rawMidi - d, 0, 127);
            if ((mask >> ((pc + d) % 12)) & 1u) return std::clamp(rawMidi + d, 0, 127);
        }
        return std::clamp(rawMidi, 0, 127);
    }

    int choosePhysicalString(int midiNote, int semiIdx, const float* stringProbs) const {
        std::array<bool, 6> occupied{};
        for (const auto& v : voices) if (v.active && !v.latched && static_cast<unsigned>(v.assignedString) < 6u) occupied[static_cast<size_t>(v.assignedString)] = true;

        if (stringProbs != nullptr && static_cast<unsigned>(semiIdx) < static_cast<unsigned>(N_SEMITONES)) {
            const float* probs = stringProbs + semiIdx * 6;
            int bestFree = -1, bestAny = -1;
            float bestFreeP = -1.0f, bestAnyP = -1.0f;
            for (int s = 0; s < 6; ++s) {
                const int fret = midiNote - cfg.tuningOpenMidi[static_cast<size_t>(s)];
                if (fret > 24 || ((s == 0 && midiNote < 36) || (s != 0 && fret < 0))) continue;
                if (probs[s] > bestAnyP) { bestAnyP = probs[s]; bestAny = s; }
                if (!occupied[static_cast<size_t>(s)] && probs[s] > bestFreeP) { bestFreeP = probs[s]; bestFree = s; }
            }
            if (bestFree >= 0 && (bestFreeP >= 0.22f || bestAnyP < 0.72f)) return bestFree;
            if (bestAny >= 0) return bestAny;
        }

        int bestFree = -1, bestFreeCost = 100000, bestAny = -1, bestAnyCost = 100000;
        for (int s = 0; s < 6; ++s) {
            const int fret = midiNote - cfg.tuningOpenMidi[static_cast<size_t>(s)];
            if (fret < 0 || fret > 24) continue;
            const int cost = fret + 6 * static_cast<int>(fret > 12);
            if (cost < bestAnyCost) { bestAnyCost = cost; bestAny = s; }
            if (!occupied[static_cast<size_t>(s)] && cost < bestFreeCost) { bestFreeCost = cost; bestFree = s; }
        }
        const int fall[3] = {5 * static_cast<int>(midiNote >= cfg.tuningOpenMidi[1]), bestAny, bestFree};
        return fall[static_cast<size_t>(bestFree >= 0) * 2u + static_cast<size_t>(bestFree < 0 && bestAny >= 0)];
    }

    static constexpr int N_HAND_ZONES = 15;

    static float hmmHandScore(int fret, const double* belief, float openHighPenMult) {
        double pMarg = 0.0;
        for (int z = 0; z < N_HAND_ZONES; ++z) {
            const double dFret = std::max(0.0, std::abs(static_cast<double>(fret) - (static_cast<double>(z) + 1.5)) - 1.5);
            const double dOpen = std::max(0.0, static_cast<double>(z) - 4.0) * static_cast<double>(openHighPenMult);
            pMarg += belief[z] * std::exp(-(static_cast<double>(fret > 0) * dFret + static_cast<double>(fret <= 0) * dOpen) / 2.2);
        }
        return static_cast<float>(std::log(pMarg + 1e-6));
    }

    void updateHandBelief(int fret, float pConf) {
        std::array<double, N_HAND_ZONES> pred{};
        constexpr double kJump = 0.08 / static_cast<double>(N_HAND_ZONES);
        for (size_t z = 0; z < N_HAND_ZONES; ++z) {
            double acc = 0.0;
            for (size_t zp = 0; zp < N_HAND_ZONES; ++zp) acc += handTransK[z][zp] * handBelief[zp];
            pred[z] = 0.92 * acc + kJump;
        }
        const double sharp = 0.35 + 0.65 * static_cast<double>(std::clamp(pConf, 0.0f, 1.0f));
        double sum = 0.0;
        for (int z = 0; z < N_HAND_ZONES; ++z) {
            const double eFret = -sharp * std::max(0.0, std::abs(static_cast<double>(fret) - (static_cast<double>(z) + 1.5)) - 1.5) / 1.5;
            const double eOpen = -0.35 * sharp * std::max(0.0, static_cast<double>(z - 4));
            handBelief[static_cast<size_t>(z)] = pred[static_cast<size_t>(z)] * std::exp(static_cast<double>(fret > 0) * eFret + static_cast<double>(fret <= 0) * eOpen);
            sum += handBelief[static_cast<size_t>(z)];
        }
        if (sum > 1e-12) for (double& b : handBelief) b /= sum;
        else handBelief.fill(1.0 / static_cast<double>(N_HAND_ZONES));
    }

    template <typename CandT>
    static void optimalHexAssign(const CandT* cands, int nC, const float* stringProbs, const int* freeStr, int nF, const int* openMidi,
                                 float handFretPos, float handPrior, float chordSpanPen, int baseMinFret, int baseMaxFret, float openHighPenMult,
                                 const double* handBeliefPtr, const GuitarProfile* profilePtr, const float* rawTimbre53x4, int* outAssign) {
        std::fill_n(outAssign, std::max(0, nC), -1);
        if (nC <= 0 || nF <= 0 || stringProbs == nullptr) return;

        auto noteScore = [&](int ci, int st, int& fretOut) -> float {
            const float* p = stringProbs + static_cast<size_t>(cands[ci].semi * 6);
            float sc = std::log(std::max(p[st], 0.0f) + 1e-4f);
            fretOut = (MIDI_MIN + cands[ci].semi) - openMidi[st];
            if (st == 0 && fretOut >= -4 && fretOut < 0) fretOut = 0;
            if (fretOut < 0 || fretOut > 24) return sc - 100.0f;
            if (handPrior > 0.0f) {
                if (handBeliefPtr != nullptr) sc += handPrior * hmmHandScore(fretOut, handBeliefPtr, openHighPenMult);
                else if (fretOut > 0) sc -= handPrior * std::abs(static_cast<float>(fretOut) - handFretPos);
                else if (openHighPenMult > 0.0f && handFretPos > 5.0f) sc -= handPrior * openHighPenMult * (handFretPos - 5.0f);
            }
            if (profilePtr != nullptr && rawTimbre53x4 != nullptr)
                sc += profilePtr->computeStringLogBonus(st, fretOut, rawTimbre53x4 + static_cast<size_t>(cands[ci].semi * 4));
            return sc;
        };
        auto spanPen = [&](int fMin, int fMax) -> float {
            return static_cast<float>(chordSpanPen > 0.0f && fMax >= fMin && (fMax - fMin) > 4) * chordSpanPen * static_cast<float>(std::max(0, fMax - fMin - 4));
        };

        if (nC == 1) {
            int bestS = freeStr[0];
            float bestVal = -1e18f;
            for (int j = 0; j < nF; ++j) {
                int fr = 0;
                float sc = noteScore(0, freeStr[j], fr);
                if (fr > 0) sc -= spanPen(std::min(baseMinFret, fr), std::max(baseMaxFret, fr));
                if (sc > bestVal) { bestVal = sc; bestS = freeStr[j]; }
            }
            outAssign[0] = bestS;
            return;
        }

        std::array<std::array<float, 6>, MAX_VOICES> uniSc{};
        std::array<std::array<int, 6>, MAX_VOICES> uniFr{};
        std::array<int, MAX_VOICES> order{}, validCnt{};
        for (int i = 0; i < nC; ++i) {
            const size_t iu = static_cast<size_t>(i);
            for (int k = 0; k < 6; ++k) uniSc[iu][static_cast<size_t>(k)] = noteScore(i, k, uniFr[iu][static_cast<size_t>(k)]);
            order[iu] = i;
            const float* pa = stringProbs + static_cast<size_t>(cands[i].semi * 6);
            int ca = 0;
            for (int j = 0; j < nF; ++j) ca += static_cast<int>(pa[freeStr[j]] >= 0.05f && uniSc[iu][static_cast<size_t>(freeStr[j])] > -1e5f);
            validCnt[iu] = ca;
        }
        std::sort(order.begin(), order.begin() + nC, [&](int a, int b) {
            const int ca = validCnt[static_cast<size_t>(a)], cb = validCnt[static_cast<size_t>(b)];
            if ((ca == 0) != (cb == 0)) return ca != 0;
            if (ca != cb) return ca < cb;
            return cands[a].score > cands[b].score;
        });

        constexpr float kSkipPen = -4.2f;
        const bool allowSkip = (nC > nF);
        const int searchLen = nC;
        std::array<float, MAX_VOICES + 1> suffixUb{};
        for (int pos = searchLen - 1; pos >= 0; --pos) {
            const size_t ciu = static_cast<size_t>(order[static_cast<size_t>(pos)]);
            float mx = selF(allowSkip, kSkipPen, -1e18f);
            for (int j = 0; j < nF; ++j) mx = std::max(mx, uniSc[ciu][static_cast<size_t>(freeStr[j])]);
            suffixUb[static_cast<size_t>(pos)] = suffixUb[static_cast<size_t>(pos + 1)] + mx;
        }
        float bestScore = -1e18f;
        std::array<int, MAX_VOICES> curAssign{-1, -1, -1, -1, -1, -1};
        std::array<bool, 6> used{};
        auto dfs = [&](auto&& self, int pos, int assignedCount, float acc, int fMin, int fMax) -> void {
            const float sp = spanPen(fMin, fMax);
            if (pos == searchLen || assignedCount == nF) {
                const float tot = acc - sp + static_cast<float>(allowSkip) * static_cast<float>(searchLen - pos) * kSkipPen;
                if (tot > bestScore) { bestScore = tot; std::copy_n(curAssign.data(), nC, outAssign); }
                return;
            }
            if (acc - sp + suffixUb[static_cast<size_t>(pos)] <= bestScore) return;
            const size_t ciu = static_cast<size_t>(order[static_cast<size_t>(pos)]);
            std::array<int, 6> ranked{};
            int nR = 0;
            for (int j = 0; j < nF; ++j) {
                const int st = freeStr[j];
                if (!used[static_cast<size_t>(st)] && (!allowSkip || uniSc[ciu][static_cast<size_t>(st)] > kSkipPen)) ranked[static_cast<size_t>(nR++)] = st;
            }
            std::sort(ranked.begin(), ranked.begin() + nR, [&](int s1, int s2) { return uniSc[ciu][static_cast<size_t>(s1)] > uniSc[ciu][static_cast<size_t>(s2)]; });
            for (int r = 0; r < nR; ++r) {
                const int st = ranked[static_cast<size_t>(r)], fr = uniFr[ciu][static_cast<size_t>(st)];
                const int nxtMin[2] = {fMin, std::min(fMin, fr)}, nxtMax[2] = {fMax, std::max(fMax, fr)};
                used[static_cast<size_t>(st)] = true; curAssign[ciu] = st;
                self(self, pos + 1, assignedCount + 1, acc + uniSc[ciu][static_cast<size_t>(st)], nxtMin[static_cast<size_t>(fr > 0)], nxtMax[static_cast<size_t>(fr > 0)]);
                used[static_cast<size_t>(st)] = false;
            }
            curAssign[ciu] = -1;
            if (allowSkip) self(self, pos + 1, assignedCount, acc + kSkipPen, fMin, fMax);
        };
        dfs(dfs, 0, 0, 0.0f, baseMinFret, baseMaxFret);
    }

    struct VelCurve { float base, span, gamma, rmsRef, rmsGamma, minLo; };
    static constexpr VelCurve kVelCurves[4] = {
        {0.0f, 1.0f, 1.00f, 0.25f, 0.55f, -1.0f}, {0.0f, 1.0f, 1.35f, 0.30f, 0.85f, 0.08f},
        {0.45f, 0.55f, 0.70f, 0.18f, 0.40f, 0.45f}, {100.0f / 127.0f, 0.0f, 1.00f, 1.00f, 1.00f, 100.0f / 127.0f}};

    float computeVelocityWithNeural(int semiIdx, float attackRms, bool isLegato, float minNatural, const float* velPred) const {
        const float velScale = 1.0f - 0.25f * static_cast<float>(isLegato);
        const auto& vc = kVelCurves[std::clamp(static_cast<int>(cfg.velocityMode), 0, 3)];
        const float loFloor = selF(vc.minLo < 0.0f, minNatural, vc.minLo);
        const float rmsVel = std::clamp(vc.base + vc.span * std::pow(std::max(0.0f, attackRms) / vc.rmsRef, vc.rmsGamma) * velScale, loFloor, 1.0f);
        if (cfg.vocalMode || static_cast<unsigned>(semiIdx) >= static_cast<unsigned>(N_SEMITONES)) return rmsVel;
        const bool hasNeural = (velPred != nullptr && cfg.velNeuralBlend > 0.0f);
        if (hasPitchHarmData) {
            const size_t su = static_cast<size_t>(semiIdx);
            const float pkHarm = std::max({pitchHarmHist3[0][su], pitchHarmHist3[1][su], pitchHarmHist3[2][su]});
            float rawV = std::clamp(0.10f + 0.86f * ((20.0f * std::log10(pkHarm + 1e-7f) - (harmTopDb - 36.0f)) / 36.0f), 0.08f, 0.98f);
            if (hasNeural) rawV = std::clamp(0.72f * rawV + 0.28f * std::clamp(velPred[semiIdx], 0.05f, 1.0f), 0.08f, 0.99f);
            return std::clamp(vc.base + vc.span * std::pow(std::clamp(rawV * velScale, 0.0f, 1.0f), vc.gamma), loFloor, 1.0f);
        }
        if (hasNeural) {
            const float b = std::clamp(cfg.velNeuralBlend, 0.0f, 1.0f), rawLin = std::clamp(std::pow(attackRms / 0.25f, 0.55f), 0.05f, 1.0f);
            const float rawV = std::clamp(b * std::clamp(velPred[semiIdx], 0.05f, 1.0f) + (1.0f - b) * rawLin, 0.08f, 1.0f);
            return std::clamp(vc.base + vc.span * std::pow(std::clamp(rawV * velScale, 0.0f, 1.0f), vc.gamma), loFloor, 1.0f);
        }
        return rmsVel;
    }

    float applyPitchQuantize(float midiOnsetF, float rawSemis) const {
        const float q = std::clamp(cfg.pitchQuantize, 0.0f, 1.0f);
        if (q <= 0.001f) return rawSemis;
        const float p = midiOnsetF + rawSemis, nearest = std::round(p);
        if (q >= 0.995f) return nearest - midiOnsetF;
        const float delta = p - nearest, magDelta = std::copysign(0.5f * std::pow(std::clamp(std::abs(delta) * 2.0f, 0.0f, 1.0f), 2.8f), delta);
        const float u = std::clamp(q / 0.78f, 0.0f, 1.0f);
        return (nearest + (1.0f - u) * delta + u * magDelta) - midiOnsetF;
    }

    float applyBendDeadzone(float rawSemis, bool& unlocked) const {
        const float effDeadzone = selF(cfg.vocalMode, std::min(cfg.bendDeadzoneCents, 4.0f), cfg.bendDeadzoneCents);
        if (effDeadzone <= 0.5f) return rawSemis;
        const float dzSemi = effDeadzone * 0.01f, absS = std::abs(rawSemis);
        if (!unlocked) { if (absS <= dzSemi) return 0.0f; unlocked = true; }
        else if (absS <= dzSemi * 0.45f) { unlocked = false; return 0.0f; }
        const float effFloor = dzSemi * 0.45f, fullLock = std::max(0.48f, dzSemi * 2.8f);
        if (absS >= fullLock) return rawSemis;
        const float u = std::clamp((absS - effFloor) / (fullLock - effFloor), 0.0f, 1.0f);
        return rawSemis * (u * u * (3.0f - 2.0f * u));
    }

    double computeSubhopOnsetSec(int tIdx, int sIdx, const float* ageProb) const {
        const double baseEnd = static_cast<double>(tIdx + 1) * HOP_SEC;
        if (static_cast<unsigned>(sIdx) >= static_cast<unsigned>(N_SEMITONES)) return baseEnd;
        double onT = baseEnd;
        if (ageProb != nullptr && cfg.ageScale > 0.0f)
            onT = baseEnd - static_cast<double>(cfg.ageScale) * static_cast<double>(std::clamp(ageProb[sIdx], 0.0f, 1.0f)) * 2.0 * HOP_SEC;
        return std::max(lastClosedSec[static_cast<size_t>(sIdx)], std::min(baseEnd, onT));
    }

    void closeVoice(Voice& v, MidiEvent* out, int& count, int maxEvents, float pullbackSec = 0.0f) {
        const int s = v.midiOnset - MIDI_MIN;
        double offT = static_cast<double>(frameCounter + 1) * HOP_SEC - static_cast<double>(std::max(0.0f, pullbackSec));
        if (v.onsetSec > 0.0 && offT <= v.onsetSec) offT = v.onsetSec + 1e-4;
        if (static_cast<unsigned>(s) < static_cast<unsigned>(N_SEMITONES)) {
            const size_t su = static_cast<size_t>(s);
            lastClosedFrame[su] = lastDropFrame[su] = frameCounter; lastClosedSec[su] = offT;
        }
        emitNoteOff(v, out, count, maxEvents, pullbackSec);
        v.active = v.latched = false; v.assignedString = -1;
    }

    void closeBassVoice(MidiEvent* out, int& count, int maxEvents) {
        if (!bassVoice.active) return;
        pushEvent(out, count, maxEvents, {EventType::NoteOff, bassVoice.channel, bassVoice.emittedMidiNote, 0});
        if (cfg.bendMode == BendMode::MPE && bassVoice.lastPitchWheel != 8192) pushEvent(out, count, maxEvents, {EventType::PitchBend, bassVoice.channel, 8192, 0});
        bassVoice = BassVoice{};
    }

    void updateBassOctaveVoice(int cc74Target, MidiEvent* out, int& count, int maxEvents) {
        if (!cfg.bassOctave) { closeBassVoice(out, count, maxEvents); return; }
        int lowestSlot = -1;
        for (int i = 0; i < MAX_VOICES; ++i) {
            const auto& v = voices[static_cast<size_t>(i)];
            if (!v.active) continue;
            if (lowestSlot < 0 || v.emittedMidiNote < voices[static_cast<size_t>(lowestSlot)].emittedMidiNote ||
                (v.emittedMidiNote == voices[static_cast<size_t>(lowestSlot)].emittedMidiNote && !v.latched && voices[static_cast<size_t>(lowestSlot)].latched)) lowestSlot = i;
        }
        if (lowestSlot < 0) { closeBassVoice(out, count, maxEvents); return; }

        const auto& lv = voices[static_cast<size_t>(lowestSlot)];
        const int targetBass = std::clamp(lv.emittedMidiNote - 12, 12, 115);
        const bool mpe = (cfg.bendMode == BendMode::MPE);
        const int chTbl[2] = {std::clamp(cfg.baseChannel, 1, 16), 8}, targetCh = chTbl[static_cast<size_t>(mpe)];

        if (!mpe)
            for (const auto& v : voices) if (v.active && v.channel == targetCh && v.emittedMidiNote == targetBass) { closeBassVoice(out, count, maxEvents); return; }

        if (!bassVoice.active || bassVoice.emittedMidiNote != targetBass || bassVoice.channel != targetCh ||
            (bassVoice.sourceVoiceSlot == lowestSlot && bassVoice.sourceOnsetFrame != lv.onsetFrame)) {
            closeBassVoice(out, count, maxEvents);
            bassVoice = {true, lowestSlot, lv.onsetFrame, targetBass, targetCh, 8192, 0, cc74Target};
            if (mpe) {
                pushEvent(out, count, maxEvents, {EventType::PitchBend, targetCh, lv.lastPitchWheel, 0});
                bassVoice.lastPitchWheel = lv.lastPitchWheel;
                if (cfg.emitTimbreCC74) pushEvent(out, count, maxEvents, {EventType::TimbreCC74, targetCh, 74, cc74Target});
                if (effectivePressureMode() == PressureMode::BowSwell) pushEvent(out, count, maxEvents, {EventType::ChannelPressure, targetCh, 0, 0});
            }
            pushEvent(out, count, maxEvents, {EventType::NoteOn, targetCh, targetBass, std::clamp(static_cast<int>(std::lround(lv.velocity * 0.92f * 127.0f)), 1, 127)});
        } else {
            bassVoice.sourceVoiceSlot = lowestSlot; bassVoice.sourceOnsetFrame = lv.onsetFrame;
            if (mpe) {
                emitDelta(out, count, maxEvents, EventType::PitchBend, bassVoice.channel, lv.lastPitchWheel, 0, bassVoice.lastPitchWheel, lv.lastPitchWheel, 8);
                if (effectivePressureMode() != PressureMode::Off)
                    emitDelta(out, count, maxEvents, EventType::ChannelPressure, bassVoice.channel, 0, lv.lastPressure, bassVoice.lastPressure, lv.lastPressure, 3);
                if (cfg.emitTimbreCC74)
                    emitDelta(out, count, maxEvents, EventType::TimbreCC74, bassVoice.channel, 74, cc74Target, bassVoice.lastTimbre, cc74Target, 3);
            }
        }
    }

    int semitonesToPitchWheel(float semis) const {
        return std::clamp(8192 + static_cast<int>(std::lround(std::clamp(semis / static_cast<float>(std::max(1, cfg.pitchBendRange)), -1.0f, 1.0f) * 8191.0f)), 0, 16383);
    }

    static inline void pushEvent(MidiEvent* out, int& count, int maxEvents, const MidiEvent& ev) { if (count < maxEvents) out[count++] = ev; }
    static inline void emitDelta(MidiEvent* out, int& count, int maxEvents, EventType t, int ch, int d1, int d2, int& last, int cur, int tol) {
        if (std::abs(cur - last) >= tol) { pushEvent(out, count, maxEvents, {t, ch, d1, d2}); last = cur; }
    }

    int computeEmittedMidi(int midiOnset, int assignedString) const {
        static constexpr int kStrOct[4] = {0, -1, 1, 0};
        int strOct = 0;
        if (static_cast<unsigned>(assignedString) < 6u) strOct = kStrOct[std::clamp(static_cast<int>(cfg.stringMode[static_cast<size_t>(assignedString)]), 0, 3)];
        return std::clamp(quantizeMidiToScale(midiOnset) + std::clamp(cfg.octaveShift + strOct, -3, 3) * 12, 0, 127);
    }

    void emitNoteOn(Voice& v, int cc74Init, MidiEvent* out, int& count, int maxEvents, float pullbackSec = 0.0f) {
        v.emittedMidiNote = computeEmittedMidi(v.midiOnset, v.assignedString);
        if (cfg.bendMode != BendMode::MPE) {
            for (auto& other : voices) if (&other != &v && other.active && other.channel == v.channel && other.emittedMidiNote == v.emittedMidiNote) closeVoice(other, out, count, maxEvents);
            if (bassVoice.active && bassVoice.channel == v.channel && bassVoice.emittedMidiNote == v.emittedMidiNote) closeBassVoice(out, count, maxEvents);
        }
        if (cfg.bendMode != BendMode::Off) {
            v.lastPitchWheel = semitonesToPitchWheel(evalEffectiveBend(v));
            pushEvent(out, count, maxEvents, {EventType::PitchBend, v.channel, v.lastPitchWheel, 0, -1, pullbackSec});
        }
        if (cfg.bendMode == BendMode::MPE && cfg.emitTimbreCC74) { pushEvent(out, count, maxEvents, {EventType::TimbreCC74, v.channel, 74, cc74Init, -1, pullbackSec}); v.lastTimbre = cc74Init; }
        if (cfg.bendMode == BendMode::MPE && effectivePressureMode() == PressureMode::BowSwell) { pushEvent(out, count, maxEvents, {EventType::ChannelPressure, v.channel, 0, 0, -1, pullbackSec}); v.lastPressure = 0; }
        pushEvent(out, count, maxEvents, {EventType::NoteOn, v.channel, v.emittedMidiNote, std::clamp(static_cast<int>(std::lround(v.velocity * 127.0f)), 1, 127), v.assignedString, pullbackSec});
    }

    void emitNoteOff(Voice& v, MidiEvent* out, int& count, int maxEvents, float pullbackSec = 0.0f) {
        pushEvent(out, count, maxEvents, {EventType::NoteOff, v.channel, v.emittedMidiNote, 0, -1, pullbackSec});
        if (cfg.bendMode != BendMode::Off && v.lastPitchWheel != 8192) {
            bool otherOnCh = false;
            if (cfg.bendMode == BendMode::Standard)
                for (const auto& o : voices) if (&o != &v && o.active && o.channel == v.channel) { otherOnCh = true; break; }
            if (!otherOnCh) pushEvent(out, count, maxEvents, {EventType::PitchBend, v.channel, 8192, 0, -1, pullbackSec});
            v.lastPitchWheel = 8192;
        }
    }

    int countActiveVoices() const { int n = 0; for (const auto& v : voices) n += static_cast<int>(v.active); return n; }
    int findFreeVoiceSlot() const { for (int i = 0; i < MAX_VOICES; ++i) if (!voices[static_cast<size_t>(i)].active) return i; return -1; }

    int findOldestLatchedVoice() const {
        int oldestIdx = -1, oldestFrame = 2147483647;
        for (int i = 0; i < MAX_VOICES; ++i) {
            const auto& v = voices[static_cast<size_t>(i)];
            if (v.active && v.latched && v.onsetFrame < oldestFrame) { oldestFrame = v.onsetFrame; oldestIdx = i; }
        }
        return oldestIdx;
    }

    int findWeakestVoice(const float* frameProb) const {
        const int latched = findOldestLatchedVoice();
        if (latched >= 0) return latched;
        int bestIdx = -1;
        float minProb = 2.0f;
        for (int i = 0; i < MAX_VOICES; ++i) {
            if (!voices[static_cast<size_t>(i)].active) continue;
            const int s = std::clamp(static_cast<int>(std::lround(voices[static_cast<size_t>(i)].curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1);
            if (frameProb[s] < minProb) { minProb = frameProb[s]; bestIdx = i; }
        }
        return bestIdx;
    }

    int allocChannel() const {
        if (cfg.bendMode != BendMode::MPE) return std::clamp(cfg.baseChannel, 1, 16);
        std::array<bool, 17> used{};
        for (const auto& v : voices) if (v.active && static_cast<unsigned>(v.channel - 1) < 16u) used[static_cast<size_t>(v.channel)] = true;
        for (int ch = 2; ch <= 7; ++ch) if (!used[static_cast<size_t>(ch)]) return ch;
        return 2;
    }

    Config cfg;
    float dynNoiseFloorRms{0.0f}, dynReleaseFloorRms{0.0f}, harmTopDb{-10.0f}, prevRms{0.0f}, handFret{3.0f}, handConf{1.0f};
    bool hasPitchHarmData{false};
    GuitarProfile guitarProfile{};
    std::array<Voice, MAX_VOICES> voices{};
    BassVoice bassVoice{};
    std::array<int, N_SEMITONES> frameStreak{}, legatoStreak{}, hopoStreak{}, rapidStreak{}, lastClosedFrame{}, lastDropFrame{}, strumWindowPickedFrame{};
    std::array<double, N_SEMITONES> lastClosedSec{};
    std::array<std::array<float, N_SEMITONES>, MAX_ONSET_RING> onsetHist{};
    std::array<std::array<float, N_SEMITONES>, 3> fpHist3{}, pitchHarmHist3{};
    std::array<std::array<float, N_SEMITONES>, 6> fpHist6{};
    std::array<float, N_SEMITONES> prevOnset{}, prevReatt{}, prevFrame{};
    std::array<float, 6> rmsHist6{};
    int lastPickedStrumFrame{-1000}, frameCounter{0}, silentHandFrames{0};
    std::array<double, N_HAND_ZONES> handBelief{};
    std::array<std::array<double, N_HAND_ZONES>, N_HAND_ZONES> handTransK{};
};

}  // namespace fretmidi
