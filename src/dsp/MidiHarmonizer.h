#pragma once

#include "MidiStateMachine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

class MidiHarmonizer {
public:
    static constexpr int MAX_SRC_VOICES       = 12;
    static constexpr int MAX_HARMONY_PER_NOTE = 8;
    static constexpr int MAX_REPORTED_NOTES   = 12;

    enum class Mode : int {
        Off = 0, DiatonicThird = 1, DiatonicFifth = 2, OctaveHalo = 3, PowerFifth = 4, ShimmerTriad = 5,
        SigurOpen = 6, MkgeeDream = 7, Custom = 8, ChoirBelow = 9, CloseChoir = 10,
    };
    enum class Scale : int { Major = 0, Minor = 1, Lydian = 2, Dorian = 3, Mixolydian = 4, PentatonicMaj = 5, PentatonicMin = 6 };

    static constexpr uint16_t IntervalNone    = 0u;
    static constexpr uint16_t IntervalSubOct  = 1u << 0;
    static constexpr uint16_t IntervalSub5th  = 1u << 1;
    static constexpr uint16_t IntervalSub4th  = 1u << 2;
    static constexpr uint16_t IntervalThird   = 1u << 3;
    static constexpr uint16_t IntervalFourth  = 1u << 4;
    static constexpr uint16_t IntervalFifth   = 1u << 5;
    static constexpr uint16_t IntervalOctUp   = 1u << 6;
    static constexpr uint16_t IntervalNinth   = 1u << 7;
    static constexpr uint16_t IntervalSub3rd  = 1u << 8;
    static constexpr uint16_t IntervalSub6th  = 1u << 9;
    static constexpr uint16_t IntervalAllMask = 0x03FFu;

private:
    struct RecipeStep { int8_t chrom, deg7; float pent; bool diatonic; };
    struct PresetRecipe { uint16_t uiMask; uint8_t count; RecipeStep steps[3]; };

    static constexpr PresetRecipe kRecipes[11] = {
        {IntervalNone, 0, {}},
        {IntervalThird, 1, {{3, 2, 3.5f, true}}},
        {IntervalFifth, 1, {{7, 4, 7.0f, true}}},
        {IntervalOctUp, 1, {{12, 0, 0.0f, false}}},
        {IntervalFifth | IntervalOctUp, 2, {{7, 0, 0.0f, false}, {12, 0, 0.0f, false}}},
        {IntervalThird | IntervalFifth, 2, {{3, 2, 3.5f, true}, {7, 4, 7.0f, true}}},
        {IntervalSubOct | IntervalFifth | IntervalOctUp, 3, {{-12, 0, 0.0f, false}, {7, 0, 0.0f, false}, {12, 0, 0.0f, false}}},
        {IntervalFifth | IntervalNinth, 2, {{7, 4, 7.0f, true}, {14, 8, 14.0f, true}}},
        {IntervalNone, 0, {}},
        {IntervalSubOct | IntervalSub4th | IntervalSub3rd, 3, {{-3, -2, -3.5f, true}, {-5, -3, -5.0f, true}, {-12, 0, 0.0f, false}}},
        {IntervalSub6th | IntervalSub3rd | IntervalThird, 3, {{-3, -2, -3.5f, true}, {-9, -5, -8.5f, true}, {3, 2, 3.5f, true}}},
    };

    struct CustomStep { uint16_t bit; int8_t chrom, deg7; float pent; bool canSnap; };
    static constexpr CustomStep kCustomSteps[10] = {
        {IntervalSubOct, -12, 0, 0.0f, false}, {IntervalSub6th, -9, -5, -8.5f, true}, {IntervalSub5th, -7, -4, -7.0f, true},
        {IntervalSub4th, -5, -3, -5.0f, true}, {IntervalSub3rd, -3, -2, -3.5f, true}, {IntervalThird,   3,  2,  3.5f, true},
        {IntervalFourth,  5,  3,  5.0f, true}, {IntervalFifth,   7,  4,  7.0f, true}, {IntervalOctUp,  12,  0,  0.0f, false},
        {IntervalNinth,  14,  8, 14.0f, true},
    };

    struct ScaleDef { int len; int pcs[7]; };
    static constexpr ScaleDef kScales[7] = {
        {7, {0, 2, 4, 5, 7, 9, 11}}, {7, {0, 2, 3, 5, 7, 8, 10}}, {7, {0, 2, 4, 6, 7, 9, 11}},
        {7, {0, 2, 3, 5, 7, 9, 10}}, {7, {0, 2, 4, 5, 7, 9, 10}}, {5, {0, 2, 4, 7, 9, 0, 0}}, {5, {0, 3, 5, 7, 10, 0, 0}},
    };

public:
    static constexpr uint16_t presetToIntervals(Mode m) {
        const unsigned idx = static_cast<unsigned>(m);
        const uint16_t res[2] = {IntervalNone, kRecipes[std::min(idx, 10u)].uiMask};
        return res[static_cast<size_t>(idx < 11u)];
    }

    MidiHarmonizer() { reset(); }

    void reset() {
        srcVoices.fill(SrcVoice{});
        srcRef = {}; harmRef = {};
        chLastPitchWheel.fill(8192);
        chLastPressure.fill(0);
        chLastTimbre.fill(64);
        lastVocalOctShift = 0;
        birthCounter = 0;
        reconcilePending = false;
    }

    void setPitchBendRange(int semitones) { bendRangeSemis = static_cast<float>(std::clamp(semitones, 1, 96)); }
    void setMode(Mode m)  { if (m != mode) { mode = m; reconcilePending = true; } }
    void setScale(Scale s){ if (s != scale) { scale = s; reconcilePending = reconcilePending || (mode != Mode::Off); } }
    void setKey(int root0to11) {
        const int r = ((root0to11 % 12) + 12) % 12;
        if (r != keyRoot) { keyRoot = r; reconcilePending = reconcilePending || (mode != Mode::Off); }
    }
    void setCustomIntervals(uint16_t bitmask) {
        const uint16_t masked = static_cast<uint16_t>(bitmask & IntervalAllMask);
        if (masked != customIntervals) { customIntervals = masked; reconcilePending = reconcilePending || (mode == Mode::Custom); }
    }
    void setSnapToScale(bool snap) {
        if (snap != snapToScale) { snapToScale = snap; reconcilePending = reconcilePending || (mode == Mode::Custom); }
    }
    void setHarmonyMix(float mix01) { harmonyVelScale = std::clamp(mix01, 0.0f, 1.0f); }
    void setBassSplitSkipLowStrings(bool enable) {
        if (enable != bassSplitSkipLow) { bassSplitSkipLow = enable; reconcilePending = reconcilePending || (mode != Mode::Off); }
    }
    void setVocalRangeClamp(bool enabled) {
        if (enabled != vocalRangeClamp) { vocalRangeClamp = enabled; reconcilePending = reconcilePending || (mode != Mode::Off); }
    }

    template <typename TimestampedEv>
    int processEvents(const TimestampedEv* inEvents, int inCount, TimestampedEv* outEvents, int maxOut) {
        if (!outEvents || maxOut <= 0) return 0;
        int outCount = 0;
        auto emit = [&](const MidiStateMachine::MidiEvent& ev, int sampleOffset) -> bool {
            if (outCount >= maxOut) return false;
            outEvents[outCount++] = {sampleOffset, ev};
            return true;
        };
        if (reconcilePending) {
            const TimestampedEv zeroEv{};
            const TimestampedEv* first[2] = {&zeroEv, inEvents};
            reconcileActiveHarmonies(emit, first[static_cast<size_t>(inEvents && inCount > 0)]->sampleOffset);
            reconcilePending = false;
        }
        for (int i = 0; inEvents && i < inCount; ++i) processSingleEvent(inEvents[i].ev, inEvents[i].sampleOffset, emit);
        return outCount;
    }

    template <typename TimestampedEv>
    int panic(TimestampedEv* outEvents, int maxOut, int sampleOffset = 0) {
        if (!outEvents || maxOut <= 0) { reset(); return 0; }
        int outCount = 0;
        auto emit = [&](const MidiStateMachine::MidiEvent& ev, int off) -> bool {
            if (outCount >= maxOut) return false;
            outEvents[outCount++] = {off, ev};
            return true;
        };
        for (auto& v : srcVoices) if (v.active) closeSrcVoice(v, 0.0f, sampleOffset, emit);
        for (int ch = 1; ch <= 16; ++ch) {
            const size_t cu = static_cast<size_t>(ch);
            for (int note = 0; note < 128; ++note) {
                const size_t nu = static_cast<size_t>(note);
                if (srcRef[cu][nu] | harmRef[cu][nu]) {
                    srcRef[cu][nu] = harmRef[cu][nu] = 0u;
                    emit({MidiStateMachine::EventType::NoteOff, ch, note, 0, -1, 0.0f}, sampleOffset);
                }
            }
        }
        reconcilePending = false;
        return outCount;
    }

    int getActiveHarmonyNotes(int* outNotes, int maxN) const {
        if (!outNotes || maxN <= 0) return 0;
        const int cap = std::min(maxN, MAX_REPORTED_NOTES);
        int count = 0;
        for (int note = 0; note < 128 && count < cap; ++note)
            for (size_t ch = 1; ch <= 16; ++ch)
                if (harmRef[ch][static_cast<size_t>(note)] > 0u) { outNotes[count++] = note; break; }
        return count;
    }

private:
    struct HarmSpec { int note{60}, stepDeg7{0}, octWrapOffset{0}; };

    static constexpr const ScaleDef& getScaleDef(Scale s) { return kScales[std::clamp(static_cast<int>(s), 0, 6)]; }

    int specsForVoice(int srcMidiNote, int stringIdx, HarmSpec* outSpecs) const {
        if (mode == Mode::Off || (bassSplitSkipLow && static_cast<unsigned>(stringIdx) <= 1u)) return 0;
        RecipeStep steps[10];
        int nSteps = 0;
        if (mode == Mode::Custom) {
            for (const auto& st : kCustomSteps) if (customIntervals & st.bit) steps[nSteps++] = {st.chrom, st.deg7, st.pent, st.canSnap && snapToScale};
        } else {
            const auto& rec = kRecipes[std::clamp(static_cast<int>(mode), 0, 10)];
            for (uint8_t i = 0; i < rec.count; ++i) steps[nSteps++] = rec.steps[i];
        }

        const bool is7 = (getScaleDef(scale).len == 7);
        int n = 0;
        for (int i = 0; i < nSteps && n < MAX_HARMONY_PER_NOTE; ++i) {
            const auto& st = steps[i];
            int candidate = srcMidiNote + st.chrom, octOff = 0;
            if (st.diatonic) candidate = diatonicInterval(srcMidiNote, st.deg7, st.pent);
            if (vocalRangeClamp) {
                int wrapped = candidate + lastVocalOctShift;
                while (wrapped > 83) { wrapped -= 12; lastVocalOctShift -= 12; }
                while (wrapped < 38) { wrapped += 12; lastVocalOctShift += 12; }
                if (lastVocalOctShift < 0 && candidate <= 78) { wrapped += 12; lastVocalOctShift += 12; }
                else if (lastVocalOctShift > 0 && candidate >= 43) { wrapped -= 12; lastVocalOctShift -= 12; }
                octOff = wrapped - candidate;
                candidate = wrapped;
            }
            if (candidate < 24 || candidate > 115 || candidate == srcMidiNote) continue;
            bool dup = false;
            for (int k = 0; k < n; ++k) dup = dup || (outSpecs[k].note == candidate);
            if (!dup) outSpecs[n++] = {candidate, st.deg7 * static_cast<int>(st.diatonic && is7), octOff};
        }
        return n;
    }

    int diatonicInterval(int midiNote, int stepDeg7, float targetSemisPent) const {
        const ScaleDef& sd = getScaleDef(scale);
        const int pc = (((midiNote - keyRoot) % 12) + 12) % 12, baseOct = midiNote - pc;
        if (sd.len == 7) {
            int bestDeg = 0, bestDist = 99;
            for (int k = 0; k < 7; ++k) {
                const int rawD = std::abs(pc - sd.pcs[k]), d = std::min(rawD, 12 - rawD);
                if (d < bestDist) { bestDist = d; bestDeg = k; }
            }
            const int targetDeg = bestDeg + stepDeg7;
            const int q = static_cast<int>(std::floor(static_cast<float>(targetDeg) / 7.0f));
            const int octShift = static_cast<int>(bestDeg == 0 && pc == 11 && sd.pcs[6] < 11) + q;
            return baseOct + octShift * 12 + sd.pcs[targetDeg - q * 7];
        }
        const float ideal = static_cast<float>(midiNote) + targetSemisPent;
        const int centerOct = baseOct + static_cast<int>(std::floor(targetSemisPent / 12.0f)) * 12;
        int bestPitch = midiNote + static_cast<int>(std::lround(targetSemisPent));
        float bestErr = 1e9f;
        for (int oct = -1; oct <= 2; ++oct) {
            for (int k = 0; k < sd.len; ++k) {
                const int cand = centerOct + oct * 12 + sd.pcs[k];
                if (cand == midiNote || ((cand - midiNote) * targetSemisPent <= 0.0f)) continue;
                const float err = std::abs(static_cast<float>(cand) - ideal);
                const bool wider = (std::abs(err - bestErr) < 1e-4f) && (std::abs(cand - midiNote) > std::abs(bestPitch - midiNote));
                if (err < bestErr - 1e-4f || wider) { bestErr = err; bestPitch = cand; }
            }
        }
        return bestPitch;
    }

    struct SrcVoice {
        bool active{false};
        int channel{1}, srcNote{60}, srcVel{96}, stringIndex{-1}, numHarm{0};
        std::array<int, MAX_HARMONY_PER_NOTE> harmNotes{}, harmChs{};
        std::array<HarmSpec, MAX_HARMONY_PER_NOTE> harmSpecs{};
        uint64_t birthOrder{0};
    };

    int totalActiveOnChannel(int ch) const {
        const size_t cu = static_cast<size_t>(std::clamp(ch, 1, 16));
        int tot = 0;
        for (size_t n = 0; n < 128; ++n) tot += static_cast<int>(srcRef[cu][n]) + static_cast<int>(harmRef[cu][n]);
        return tot;
    }

    int allocateHarmonyMpeChannel(int srcCh, int stepDeg7, const int* batchUsed, int nBatchUsed) const {
        if (srcCh < 2 || srcCh > 8 || stepDeg7 == 0) return srcCh;
        int bestC = 9, minLoad = 999999;
        for (int c = 9; c <= 16; ++c) {
            bool inBatch = false;
            for (int b = 0; b < nBatchUsed; ++b) inBatch = inBatch || (batchUsed[b] == c);
            const int ld = totalActiveOnChannel(c);
            if (!inBatch && ld == 0) return c;
            if (ld < minLoad) { minLoad = ld; bestC = c; }
        }
        return bestC;
    }

    int computeMappedHarmonyPitchWheel(int srcNote, int srcPitchWheel, const HarmSpec& sp) const {
        const ScaleDef& sd = getScaleDef(scale);
        if (sp.stepDeg7 == 0 || sd.len != 7) return srcPitchWheel;
        const double denomIn = 8192.0 - static_cast<double>(srcPitchWheel >= 8192);
        const double contSrc = static_cast<double>(srcNote) + ((srcPitchWheel - 8192) / denomIn) * static_cast<double>(bendRangeSemis);

        std::array<double, 84> ladder{};
        int nL = 0;
        for (int oct = -1; oct <= 10; ++oct)
            for (int d = 0; d < 7; ++d) ladder[static_cast<size_t>(nL++)] = static_cast<double>(oct * 12 + keyRoot + sd.pcs[d]);

        const int idx1 = std::clamp(static_cast<int>(std::upper_bound(ladder.begin(), ladder.begin() + nL, contSrc) - ladder.begin()), 1, nL - 1);
        const int idx0 = idx1 - 1, h0 = std::clamp(idx0 + sp.stepDeg7, 0, nL - 1), h1 = std::clamp(idx1 + sp.stepDeg7, 0, nL - 1);
        const double frac = std::clamp((contSrc - ladder[static_cast<size_t>(idx0)]) / std::max(1e-6, ladder[static_cast<size_t>(idx1)] - ladder[static_cast<size_t>(idx0)]), 0.0, 1.0);
        const double contHarm = ladder[static_cast<size_t>(h0)] + frac * (ladder[static_cast<size_t>(h1)] - ladder[static_cast<size_t>(h0)]) + static_cast<double>(sp.octWrapOffset);
        const double norm = std::clamp((contHarm - static_cast<double>(sp.note)) / std::max(1.0, static_cast<double>(bendRangeSemis)), -1.0, 1.0);
        return std::clamp(static_cast<int>(std::lround(8192.0 + norm * (8192.0 - static_cast<double>(norm >= 0.0)))), 0, 16383);
    }

    int harmonyVelocity(int srcVel) const { return std::clamp(static_cast<int>(std::lround(static_cast<float>(srcVel) * harmonyVelScale)), 1, 127); }

    template <typename EmitFn>
    void acquireNote(int ch, int note, int vel, int stringIdx, float pullbackSec, int sampleOffset, bool isSource, EmitFn&& emit) {
        const size_t cu = static_cast<size_t>(std::clamp(ch, 1, 16)), nu = static_cast<size_t>(std::clamp(note, 0, 127));
        const int prevTotal = static_cast<int>(srcRef[cu][nu]) + static_cast<int>(harmRef[cu][nu]);
        if (isSource) {
            if (prevTotal > 0) emit({MidiStateMachine::EventType::NoteOff, static_cast<int>(cu), static_cast<int>(nu), 0, stringIdx, pullbackSec}, sampleOffset);
            if (emit({MidiStateMachine::EventType::NoteOn, static_cast<int>(cu), static_cast<int>(nu), std::clamp(vel, 1, 127), stringIdx, pullbackSec}, sampleOffset) && srcRef[cu][nu] < 255u) ++srcRef[cu][nu];
        } else if ((prevTotal > 0 || emit({MidiStateMachine::EventType::NoteOn, static_cast<int>(cu), static_cast<int>(nu), std::clamp(vel, 1, 127), -1, pullbackSec}, sampleOffset)) && harmRef[cu][nu] < 255u) {
            ++harmRef[cu][nu];
        }
    }

    template <typename EmitFn>
    void releaseNote(int ch, int note, int stringIdx, float pullbackSec, int sampleOffset, bool isSource, EmitFn&& emit) {
        const size_t cu = static_cast<size_t>(std::clamp(ch, 1, 16)), nu = static_cast<size_t>(std::clamp(note, 0, 127));
        uint8_t* refs[2] = {&harmRef[cu][nu], &srcRef[cu][nu]};
        uint8_t& ref = *refs[static_cast<size_t>(isSource)];
        if (ref == 0u) return;
        --ref;
        const int sIdx[2] = {-1, stringIdx};
        if ((srcRef[cu][nu] | harmRef[cu][nu]) == 0u)
            emit({MidiStateMachine::EventType::NoteOff, static_cast<int>(cu), static_cast<int>(nu), 0, sIdx[static_cast<size_t>(isSource)], pullbackSec}, sampleOffset);
    }

    template <typename EmitFn>
    void resetChannelBendIfIdle(int hCh, int srcCh, float pullbackSec, int sampleOffset, EmitFn&& emit) {
        if (hCh != srcCh && totalActiveOnChannel(hCh) == 0 && chLastPitchWheel[static_cast<size_t>(hCh)] != 8192) {
            chLastPitchWheel[static_cast<size_t>(hCh)] = 8192;
            emit({MidiStateMachine::EventType::PitchBend, hCh, 8192, 0, -1, pullbackSec}, sampleOffset);
        }
    }

    template <typename EmitFn>
    void initHarmonyChannelExpr(int srcCh, int hCh, int srcNote, const HarmSpec& sp, float pullbackSec, int sampleOffset, bool syncTimbrePres, EmitFn&& emit) {
        if (hCh == srcCh) return;
        const int pbInit = computeMappedHarmonyPitchWheel(srcNote, chLastPitchWheel[static_cast<size_t>(srcCh)], sp);
        chLastPitchWheel[static_cast<size_t>(hCh)] = pbInit;
        emit({MidiStateMachine::EventType::PitchBend, hCh, pbInit, 0, -1, pullbackSec}, sampleOffset);
        if (!syncTimbrePres) return;
        const int timb = chLastTimbre[static_cast<size_t>(srcCh)], pres = chLastPressure[static_cast<size_t>(srcCh)];
        if (chLastTimbre[static_cast<size_t>(hCh)] != timb) { chLastTimbre[static_cast<size_t>(hCh)] = timb; emit({MidiStateMachine::EventType::TimbreCC74, hCh, 74, timb, -1, pullbackSec}, sampleOffset); }
        if (chLastPressure[static_cast<size_t>(hCh)] != pres) { chLastPressure[static_cast<size_t>(hCh)] = pres; emit({MidiStateMachine::EventType::ChannelPressure, hCh, 0, pres, -1, pullbackSec}, sampleOffset); }
    }

    template <typename EmitFn>
    void closeSrcVoice(SrcVoice& v, float pullbackSec, int sampleOffset, EmitFn&& emit) {
        for (int k = 0; k < v.numHarm; ++k) {
            const int hCh = std::max(1, v.harmChs[static_cast<size_t>(k)]);
            releaseNote(hCh, v.harmNotes[static_cast<size_t>(k)], -1, pullbackSec, sampleOffset, false, emit);
            resetChannelBendIfIdle(hCh, v.channel, pullbackSec, sampleOffset, emit);
        }
        releaseNote(v.channel, v.srcNote, v.stringIndex, pullbackSec, sampleOffset, true, emit);
        v = SrcVoice{};
    }

    template <typename EmitFn>
    void reconcileActiveHarmonies(EmitFn&& emit, int sampleOffset) {
        for (auto& v : srcVoices) {
            if (!v.active) continue;
            std::array<HarmSpec, MAX_HARMONY_PER_NOTE> nextSpecs{};
            const int nextN = specsForVoice(v.srcNote, v.stringIndex, nextSpecs.data());
            for (int k = 0; k < v.numHarm; ++k) {
                const int oldP = v.harmNotes[static_cast<size_t>(k)], oldCh = std::max(1, v.harmChs[static_cast<size_t>(k)]);
                bool keep = false;
                for (int j = 0; j < nextN; ++j)
                    keep = keep || (nextSpecs[static_cast<size_t>(j)].note == oldP && nextSpecs[static_cast<size_t>(j)].stepDeg7 == v.harmSpecs[static_cast<size_t>(k)].stepDeg7);
                if (!keep) { releaseNote(oldCh, oldP, -1, 0.0f, sampleOffset, false, emit); resetChannelBendIfIdle(oldCh, v.channel, 0.0f, sampleOffset, emit); }
            }
            const int hVel = harmonyVelocity(v.srcVel);
            std::array<int, MAX_HARMONY_PER_NOTE> nextNotes{}, nextChs{};
            for (int j = 0; j < nextN; ++j) {
                const auto& sp = nextSpecs[static_cast<size_t>(j)];
                nextNotes[static_cast<size_t>(j)] = sp.note;
                int existingCh = -1;
                for (int k = 0; k < v.numHarm; ++k)
                    if (v.harmNotes[static_cast<size_t>(k)] == sp.note && v.harmSpecs[static_cast<size_t>(k)].stepDeg7 == sp.stepDeg7) { existingCh = v.harmChs[static_cast<size_t>(k)]; break; }
                if (existingCh >= 1) nextChs[static_cast<size_t>(j)] = existingCh;
                else {
                    const int hCh = allocateHarmonyMpeChannel(v.channel, sp.stepDeg7, nextChs.data(), j);
                    nextChs[static_cast<size_t>(j)] = hCh;
                    initHarmonyChannelExpr(v.channel, hCh, v.srcNote, sp, 0.0f, sampleOffset, false, emit);
                    acquireNote(hCh, sp.note, hVel, -1, 0.0f, sampleOffset, false, emit);
                }
            }
            v.numHarm = nextN; v.harmNotes = nextNotes; v.harmChs = nextChs; v.harmSpecs = nextSpecs;
        }
    }

    int findSlotForNoteOn() const {
        int oldestIdx = 0;
        uint64_t oldestBirth = UINT64_MAX;
        for (int i = 0; i < MAX_SRC_VOICES; ++i) {
            if (!srcVoices[static_cast<size_t>(i)].active) return i;
            if (srcVoices[static_cast<size_t>(i)].birthOrder < oldestBirth) { oldestBirth = srcVoices[static_cast<size_t>(i)].birthOrder; oldestIdx = i; }
        }
        return oldestIdx;
    }

    template <typename EmitFn>
    void forwardChannelExpr(int ch, MidiStateMachine::EventType type, int noteField, int val, float pullbackSec, int sampleOffset, std::array<int, 17>& cache, EmitFn&& emit) {
        cache[static_cast<size_t>(ch)] = val;
        for (const auto& v : srcVoices) {
            if (!v.active || v.channel != ch) continue;
            for (int k = 0; k < v.numHarm; ++k) {
                const int hCh = v.harmChs[static_cast<size_t>(k)];
                if (hCh >= 1 && hCh != ch && cache[static_cast<size_t>(hCh)] != val) {
                    cache[static_cast<size_t>(hCh)] = val;
                    emit({type, hCh, noteField, val, -1, pullbackSec}, sampleOffset);
                }
            }
        }
    }

    template <typename EmitFn>
    void processSingleEvent(const MidiStateMachine::MidiEvent& ev, int sampleOffset, EmitFn&& emit) {
        const int ch = std::clamp(ev.channel, 1, 16), note = std::clamp(ev.note, 0, 127);
        const MidiStateMachine::EventType types[2] = {ev.type, MidiStateMachine::EventType::NoteOff};
        switch (types[static_cast<size_t>(ev.type == MidiStateMachine::EventType::NoteOn && ev.value <= 0)]) {
            case MidiStateMachine::EventType::NoteOn: {
                for (auto& v : srcVoices) if (v.active && v.channel == ch && v.srcNote == note) closeSrcVoice(v, ev.pullbackSec, sampleOffset, emit);
                auto& dst = srcVoices[static_cast<size_t>(findSlotForNoteOn())];
                if (dst.active) closeSrcVoice(dst, ev.pullbackSec, sampleOffset, emit);
                dst.active = true; dst.channel = ch; dst.srcNote = note;
                dst.srcVel = std::clamp(ev.value, 1, 127); dst.stringIndex = ev.stringIndex; dst.birthOrder = ++birthCounter;
                acquireNote(ch, note, dst.srcVel, ev.stringIndex, ev.pullbackSec, sampleOffset, true, emit);
                dst.numHarm = specsForVoice(note, ev.stringIndex, dst.harmSpecs.data());
                const int hVel = harmonyVelocity(dst.srcVel);
                for (int k = 0; k < dst.numHarm; ++k) {
                    const auto& sp = dst.harmSpecs[static_cast<size_t>(k)];
                    const int hCh = allocateHarmonyMpeChannel(ch, sp.stepDeg7, dst.harmChs.data(), k);
                    dst.harmNotes[static_cast<size_t>(k)] = sp.note; dst.harmChs[static_cast<size_t>(k)] = hCh;
                    initHarmonyChannelExpr(ch, hCh, note, sp, ev.pullbackSec, sampleOffset, true, emit);
                    acquireNote(hCh, sp.note, hVel, -1, ev.pullbackSec, sampleOffset, false, emit);
                }
                break;
            }
            case MidiStateMachine::EventType::NoteOff: {
                bool found = false;
                for (auto& v : srcVoices) if (v.active && v.channel == ch && v.srcNote == note) { closeSrcVoice(v, ev.pullbackSec, sampleOffset, emit); found = true; }
                if (!found && (srcRef[static_cast<size_t>(ch)][static_cast<size_t>(note)] | harmRef[static_cast<size_t>(ch)][static_cast<size_t>(note)]) == 0u) emit(ev, sampleOffset);
                break;
            }
            case MidiStateMachine::EventType::PitchBend: {
                const int pb = std::clamp(ev.note, 0, 16383);
                chLastPitchWheel[static_cast<size_t>(ch)] = pb;
                emit(ev, sampleOffset);
                for (const auto& v : srcVoices) {
                    if (!v.active || v.channel != ch) continue;
                    for (int k = 0; k < v.numHarm; ++k) {
                        const int hCh = v.harmChs[static_cast<size_t>(k)];
                        if (hCh >= 1 && hCh != ch) {
                            const int pbHarm = computeMappedHarmonyPitchWheel(v.srcNote, pb, v.harmSpecs[static_cast<size_t>(k)]);
                            if (pbHarm != chLastPitchWheel[static_cast<size_t>(hCh)]) {
                                chLastPitchWheel[static_cast<size_t>(hCh)] = pbHarm;
                                emit({MidiStateMachine::EventType::PitchBend, hCh, pbHarm, 0, -1, ev.pullbackSec}, sampleOffset);
                            }
                        }
                    }
                }
                break;
            }
            case MidiStateMachine::EventType::ChannelPressure:
                emit(ev, sampleOffset);
                forwardChannelExpr(ch, MidiStateMachine::EventType::ChannelPressure, 0, std::clamp(ev.value, 0, 127), ev.pullbackSec, sampleOffset, chLastPressure, emit);
                break;
            case MidiStateMachine::EventType::TimbreCC74:
                emit(ev, sampleOffset);
                forwardChannelExpr(ch, MidiStateMachine::EventType::TimbreCC74, 74, std::clamp(ev.value, 0, 127), ev.pullbackSec, sampleOffset, chLastTimbre, emit);
                break;
        }
    }

    Mode mode{Mode::Off};
    Scale scale{Scale::Major};
    int keyRoot{0};
    uint16_t customIntervals{IntervalNone};
    bool snapToScale{true}, vocalRangeClamp{false}, bassSplitSkipLow{false}, reconcilePending{false};
    float harmonyVelScale{0.76f}, bendRangeSemis{48.0f};
    mutable int lastVocalOctShift{0};
    uint64_t birthCounter{0};
    std::array<SrcVoice, MAX_SRC_VOICES> srcVoices{};
    std::array<std::array<uint8_t, 128>, 17> srcRef{}, harmRef{};
    std::array<int, 17> chLastPitchWheel{}, chLastPressure{}, chLastTimbre{};
};

}  // namespace fretmidi
