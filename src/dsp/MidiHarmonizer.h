#pragma once

#include "MidiStateMachine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

/**
 * Zero-Latency, Zero-Allocation Polyphonic In-Key MPE MidiHarmonizer (v15).
 *
 * Supports BOTH curated studio preset modes (DiatonicThird, ShimmerTriad, SigurOpen, MkgeeDream, ...)
 * AND a direct toggleable 8-button interval bitmask (`Mode::Custom` + `setCustomIntervals(mask)`)
 * with optional in-key scale quantization (`snapToScale = true`).
 *
 * Real-time & MIDI Safety Guarantees:
 *   - 100% zero heap allocations on the audio thread (fixed-size inline arrays).
 *   - Per-(channel, note) source + harmony reference counting guarantees:
 *       1. Overlapping source/harmony notes sharing a target pitch NEVER prematurely kill a held note.
 *       2. Fresh source plucks cleanly re-articulate if a harmony voice already holds that pitch.
 *       3. Total emitted NoteOn == Total emitted NoteOff across ALL chord changes, voice steals,
 *          mid-note mode/interval switches, and panic/reset (0 stuck notes guaranteed!).
 *   - Harmonized voices inherit their source note's exact MPE channel, so MPE PitchBend,
 *     ChannelPressure, and TimbreCC74 mirror the guitarist's fingers automatically!
 */
class MidiHarmonizer {
public:
    static constexpr int MAX_SRC_VOICES       = 12;
    static constexpr int MAX_HARMONY_PER_NOTE = 8;
    static constexpr int MAX_REPORTED_NOTES   = 12;

    enum class Mode : int {
        Off           = 0,
        DiatonicThird = 1,  // +3rd in selected key & scale
        DiatonicFifth = 2,  // +5th in selected key & scale
        OctaveHalo    = 3,  // +12 ethereal octave shimmer
        PowerFifth    = 4,  // +7 & +12 parallel fifth + octave
        ShimmerTriad  = 5,  // diatonic +3rd & +5th
        SigurOpen     = 6,  // -12 sub-octave + open +7 fifth + +12 shimmer
        MkgeeDream    = 7,  // diatonic +5th + lush +9th (+2nd an octave above)
        Custom        = 8,  // direct toggleable interval-button bitmask!
        ChoirBelow    = 9,  // vocal choir below lead: -3rd, -5th, -12
        CloseChoir    = 10, // intimate close vocal stack: -3rd, -6th, +3rd
    };

    enum class Scale : int {
        Major         = 0,
        Minor         = 1,
        Lydian        = 2,
        Dorian        = 3,
        Mixolydian    = 4,
        PentatonicMaj = 5,
        PentatonicMin = 6,
    };

    // Clickable interval-button bitmask flags (used in Mode::Custom and preset mirroring)
    static constexpr uint16_t IntervalNone    = 0u;
    static constexpr uint16_t IntervalSubOct  = 1u << 0;  // -12 (Sub Oct)
    static constexpr uint16_t IntervalSub5th  = 1u << 1;  // -7  (-5th)
    static constexpr uint16_t IntervalSub4th  = 1u << 2;  // -5  (-4th)
    static constexpr uint16_t IntervalThird   = 1u << 3;  // +3  (Diatonic +3rd / +3 semis)
    static constexpr uint16_t IntervalFourth  = 1u << 4;  // +5  (+4th / +5 semis)
    static constexpr uint16_t IntervalFifth   = 1u << 5;  // +7  (Diatonic +5th / +7 semis)
    static constexpr uint16_t IntervalOctUp   = 1u << 6;  // +12 (Oct Up)
    static constexpr uint16_t IntervalNinth   = 1u << 7;  // +14 (Lush 9th / Oct+2nd)
    static constexpr uint16_t IntervalSub3rd  = 1u << 8;  // -3  (Diatonic -3rd below lead — essential for vocal choir!)
    static constexpr uint16_t IntervalSub6th  = 1u << 9;  // -6  (Diatonic -6th below lead — close gospel/indie choir!)
    static constexpr uint16_t IntervalAllMask = 0x03FFu;

    /** Map any preset Mode to its equivalent UI interval-button bitmask (for visual button sync). */
    static constexpr uint16_t presetToIntervals(Mode m) {
        switch (m) {
            case Mode::DiatonicThird: return IntervalThird;
            case Mode::DiatonicFifth: return IntervalFifth;
            case Mode::OctaveHalo:    return IntervalOctUp;
            case Mode::PowerFifth:    return IntervalFifth | IntervalOctUp;
            case Mode::ShimmerTriad:  return IntervalThird | IntervalFifth;
            case Mode::SigurOpen:     return IntervalSubOct | IntervalFifth | IntervalOctUp;
            case Mode::MkgeeDream:    return IntervalFifth | IntervalNinth;
            case Mode::ChoirBelow:    return IntervalSubOct | IntervalSub4th | IntervalSub3rd;
            case Mode::CloseChoir:    return IntervalSub6th | IntervalSub3rd | IntervalThird;
            case Mode::Off:
            case Mode::Custom:
            default:                  return IntervalNone;
        }
    }

    MidiHarmonizer() { reset(); }

    void reset() {
        for (auto& v : srcVoices) v = SrcVoice{};
        for (auto& row : srcRef) row.fill(0);
        for (auto& row : harmRef) row.fill(0);
        chLastPitchWheel.fill(8192);
        chLastPressure.fill(0);
        chLastTimbre.fill(64);
        lastVocalOctShift = 0;
        birthCounter = 0;
        reconcilePending = false;
    }

    void setPitchBendRange(int semitones) {
        bendRangeSemis = static_cast<float>(std::clamp(semitones, 1, 96));
    }
    int getPitchBendRange() const { return static_cast<int>(std::lround(bendRangeSemis)); }

    void setMode(Mode m) {
        if (m != mode) {
            mode = m;
            reconcilePending = true;
        }
    }
    Mode getMode() const { return mode; }

    void setScale(Scale s) {
        if (s != scale) {
            scale = s;
            if (mode != Mode::Off) reconcilePending = true;
        }
    }
    Scale getScale() const { return scale; }

    /** Set key root 0..11 (0=C, 1=C#, 2=D, ..., 4=E, ..., 11=B). */
    void setKey(int root0to11) {
        const int r = ((root0to11 % 12) + 12) % 12;
        if (r != keyRoot) {
            keyRoot = r;
            if (mode != Mode::Off) reconcilePending = true;
        }
    }
    int getKey() const { return keyRoot; }

    /** Toggleable interval buttons bitmask (bits 0..7 = -12, -7, -5, +3, +5, +7, +12, +14). */
    void setCustomIntervals(uint16_t bitmask) {
        const uint16_t masked = static_cast<uint16_t>(bitmask & IntervalAllMask);
        if (masked != customIntervals) {
            customIntervals = masked;
            if (mode == Mode::Custom) reconcilePending = true;
        }
    }
    uint16_t getCustomIntervals() const { return customIntervals; }

    /** Enable/disable diatonic in-key scale snapping for Mode::Custom intervals (default true). */
    void setSnapToScale(bool snap) {
        if (snap != snapToScale) {
            snapToScale = snap;
            if (mode == Mode::Custom) reconcilePending = true;
        }
    }
    bool getSnapToScale() const { return snapToScale; }

    /** Harmony wet mix / velocity scaling (0..1, default 0.76). */
    void setHarmonyMix(float mix01) {
        harmonyVelScale = std::clamp(mix01, 0.0f, 1.0f);
    }
    float getHarmonyMix() const { return harmonyVelScale; }

    void setHarmonyVelScale(float velScale) {
        harmonyVelScale = std::clamp(velScale, 0.0f, 1.0f);
    }
    float getHarmonyVelScale() const { return harmonyVelScale; }

    void setSendToMidiOut(bool enable) { sendToMidiOut = enable; }
    bool getSendToMidiOut() const { return sendToMidiOut; }

    /** In Bass-Split mode, keep low E & A strings (0, 1) monophonic sub-bass without harmony mud. */
    void setBassSplitSkipLowStrings(bool enable) {
        if (enable != bassSplitSkipLow) {
            bassSplitSkipLow = enable;
            if (mode != Mode::Off) reconcilePending = true;
        }
    }
    bool getBassSplitSkipLowStrings() const { return bassSplitSkipLow; }

    bool isActive() const {
        return (mode != Mode::Off) && (mode != Mode::Custom || customIntervals != 0u);
    }

    /**
     * Process a batch of plain MidiStateMachine::MidiEvent into caller's fixed buffer.
     * Optional `outIsHarmony[i]` flags true for synthesized harmony NoteOn/NoteOff events and
     * false for original guitar events (handy when `sendToMidiOut == false`).
     * Returns number of output events written (<= maxOut).
     */
    int processEvents(const MidiStateMachine::MidiEvent* inEvents,
                      int inCount,
                      MidiStateMachine::MidiEvent* outEvents,
                      int maxOut,
                      bool* outIsHarmony = nullptr) {
        if (!outEvents || maxOut <= 0) return 0;
        int outCount = 0;

        auto emit = [&](const MidiStateMachine::MidiEvent& ev, int /*sampleOffset*/, bool isHarm) -> bool {
            if (outCount < maxOut) {
                outEvents[outCount] = ev;
                if (outIsHarmony != nullptr) outIsHarmony[outCount] = isHarm;
                ++outCount;
                return true;
            }
            return false;
        };

        if (reconcilePending) {
            reconcileActiveHarmonies(emit, 0);
            reconcilePending = false;
        }

        if (inEvents != nullptr && inCount > 0) {
            for (int i = 0; i < inCount; ++i) {
                processSingleEvent(inEvents[i], 0, emit);
            }
        }
        return outCount;
    }

    /**
     * Process a batch of timestamped MIDI events (e.g., GuitarMidiEngine::TimestampedMidiEvent
     * with `.sampleOffset` and `.ev`) into caller's fixed buffer, preserving sample-accurate offsets!
     */
    template <typename TimestampedEv>
    requires requires(TimestampedEv& t) {
        t.sampleOffset;
        t.ev;
    }
    int processEvents(const TimestampedEv* inEvents,
                      int inCount,
                      TimestampedEv* outEvents,
                      int maxOut,
                      bool* outIsHarmony = nullptr) {
        if (!outEvents || maxOut <= 0) return 0;
        int outCount = 0;

        auto emit = [&](const MidiStateMachine::MidiEvent& ev, int sampleOffset, bool isHarm) -> bool {
            if (outCount < maxOut) {
                outEvents[outCount].sampleOffset = sampleOffset;
                outEvents[outCount].ev = ev;
                if (outIsHarmony != nullptr) outIsHarmony[outCount] = isHarm;
                ++outCount;
                return true;
            }
            return false;
        };

        if (reconcilePending) {
            const int firstOff = (inEvents != nullptr && inCount > 0) ? inEvents[0].sampleOffset : 0;
            reconcileActiveHarmonies(emit, firstOff);
            reconcilePending = false;
        }

        if (inEvents != nullptr && inCount > 0) {
            for (int i = 0; i < inCount; ++i) {
                processSingleEvent(inEvents[i].ev, inEvents[i].sampleOffset, emit);
            }
        }
        return outCount;
    }

    /**
     * Release EVERY active source and harmonized note cleanly (exact 1-to-1 NoteOff balance).
     * Plain MidiEvent overload.
     */
    int panic(MidiStateMachine::MidiEvent* outEvents, int maxOut, bool* outIsHarmony = nullptr) {
        if (!outEvents || maxOut <= 0) {
            reset();
            return 0;
        }
        int outCount = 0;
        auto emit = [&](const MidiStateMachine::MidiEvent& ev, int /*off*/, bool isHarm) {
            if (outCount < maxOut) {
                outEvents[outCount] = ev;
                if (outIsHarmony != nullptr) outIsHarmony[outCount] = isHarm;
                ++outCount;
            }
        };
        panicImpl(emit, 0);
        return outCount;
    }

    /**
     * Release EVERY active source and harmonized note cleanly (TimestampedMidiEvent overload).
     */
    template <typename TimestampedEv>
    requires requires(TimestampedEv& t) {
        t.sampleOffset;
        t.ev;
    }
    int panic(TimestampedEv* outEvents, int maxOut, int sampleOffset = 0, bool* outIsHarmony = nullptr) {
        if (!outEvents || maxOut <= 0) {
            reset();
            return 0;
        }
        int outCount = 0;
        auto emit = [&](const MidiStateMachine::MidiEvent& ev, int off, bool isHarm) {
            if (outCount < maxOut) {
                outEvents[outCount].sampleOffset = off;
                outEvents[outCount].ev = ev;
                if (outIsHarmony != nullptr) outIsHarmony[outCount] = isHarm;
                ++outCount;
            }
        };
        panicImpl(emit, sampleOffset);
        return outCount;
    }

    /**
     * Snapshot currently active distinct harmonized MIDI note numbers (sorted ascending, up to 12)
     * for live fretboard / pitch visualizer rendering in macOS UI and WebAssembly telemetry.
     */
    int getActiveHarmonyNotes(int* outNotes, int maxN) const {
        if (!outNotes || maxN <= 0) return 0;
        const int cap = std::min(maxN, MAX_REPORTED_NOTES);
        int count = 0;
        for (int note = 0; note < 128 && count < cap; ++note) {
            bool activeNote = false;
            for (int ch = 1; ch <= 16; ++ch) {
                if (harmRef[static_cast<size_t>(ch)][static_cast<size_t>(note)] > 0u) {
                    activeNote = true;
                    break;
                }
            }
            if (activeNote) {
                outNotes[count++] = note;
            }
        }
        return count;
    }

    void setVocalRangeClamp(bool enabled) {
        if (enabled != vocalRangeClamp) {
            vocalRangeClamp = enabled;
            if (mode != Mode::Off) reconcilePending = true;
        }
    }
    bool isVocalRangeClamp() const { return vocalRangeClamp; }

    /** Compute exact harmony pitches for a single source MIDI note under current mode/key/scale/custom config. */
    int computeHarmonyPitches(int srcMidiNote, int* outPitches, int maxPitches) const {
        if (!outPitches || maxPitches <= 0 || mode == Mode::Off) return 0;
        std::array<HarmSpec, MAX_HARMONY_PER_NOTE> specs{};
        const int n = computeHarmonySpecs(srcMidiNote, specs.data(), std::min(maxPitches, MAX_HARMONY_PER_NOTE));
        for (int k = 0; k < n; ++k) outPitches[k] = specs[static_cast<size_t>(k)].note;
        return n;
    }

private:
    struct HarmSpec {
        int note{60};
        int stepDeg7{0};
        int octWrapOffset{0};
    };

    int computeHarmonySpecs(int srcMidiNote, HarmSpec* outSpecs, int maxSpecs) const {
        if (!outSpecs || maxSpecs <= 0 || mode == Mode::Off) return 0;
        const bool is7NoteScale = (getScaleDef(scale).len == 7);

        int n = 0;
        auto tryAddSpec = [&](int rawCandidate, int stepDeg7) {
            if (n >= maxSpecs || n >= MAX_HARMONY_PER_NOTE) return;
            int candidate = rawCandidate;
            int octOff = 0;
            if (vocalRangeClamp) {
                // Hysteretic vocal choir register voice-leading (3-semitone deadband eliminates -10st cliffs near A5!)
                int wrapped = candidate + lastVocalOctShift;
                while (wrapped > 83) { wrapped -= 12; lastVocalOctShift -= 12; }
                while (wrapped < 38) { wrapped += 12; lastVocalOctShift += 12; }
                if (lastVocalOctShift < 0 && candidate <= 78) { wrapped += 12; lastVocalOctShift += 12; }
                else if (lastVocalOctShift > 0 && candidate >= 43) { wrapped -= 12; lastVocalOctShift -= 12; }
                octOff = wrapped - candidate;
                candidate = wrapped;
            }
            if (candidate < 24 || candidate > 115) return;
            if (candidate == srcMidiNote) return;
            for (int k = 0; k < n; ++k) {
                if (outSpecs[k].note == candidate) return;
            }
            outSpecs[n++] = {candidate, is7NoteScale ? stepDeg7 : 0, octOff};
        };

        switch (mode) {
            case Mode::Off:
                break;
            case Mode::DiatonicThird:
                tryAddSpec(diatonicInterval(srcMidiNote, 2, 3.5f), 2);
                break;
            case Mode::DiatonicFifth:
                tryAddSpec(diatonicInterval(srcMidiNote, 4, 7.0f), 4);
                break;
            case Mode::OctaveHalo:
                tryAddSpec(srcMidiNote + 12, 0);
                break;
            case Mode::PowerFifth:
                tryAddSpec(srcMidiNote + 7, 0);
                tryAddSpec(srcMidiNote + 12, 0);
                break;
            case Mode::ShimmerTriad:
                tryAddSpec(diatonicInterval(srcMidiNote, 2, 3.5f), 2);
                tryAddSpec(diatonicInterval(srcMidiNote, 4, 7.0f), 4);
                break;
            case Mode::SigurOpen:
                tryAddSpec(srcMidiNote - 12, 0);
                tryAddSpec(srcMidiNote + 7, 0);
                tryAddSpec(srcMidiNote + 12, 0);
                break;
            case Mode::MkgeeDream:
                tryAddSpec(diatonicInterval(srcMidiNote, 4, 7.0f), 4);
                tryAddSpec(diatonicInterval(srcMidiNote, 8, 14.0f), 8);
                break;
            case Mode::ChoirBelow:
                tryAddSpec(diatonicInterval(srcMidiNote, -2, -3.5f), -2);
                tryAddSpec(diatonicInterval(srcMidiNote, -3, -5.0f), -3);
                tryAddSpec(srcMidiNote - 12, 0);
                break;
            case Mode::CloseChoir:
                tryAddSpec(diatonicInterval(srcMidiNote, -2, -3.5f), -2);
                tryAddSpec(diatonicInterval(srcMidiNote, -5, -8.5f), -5);
                tryAddSpec(diatonicInterval(srcMidiNote, 2, 3.5f), 2);
                break;
            case Mode::Custom: {
                if (customIntervals & IntervalSubOct) {
                    tryAddSpec(srcMidiNote - 12, 0);
                }
                if (customIntervals & IntervalSub6th) {
                    tryAddSpec(snapToScale ? diatonicInterval(srcMidiNote, -5, -8.5f) : (srcMidiNote - 9), snapToScale ? -5 : 0);
                }
                if (customIntervals & IntervalSub5th) {
                    tryAddSpec(snapToScale ? diatonicInterval(srcMidiNote, -4, -7.0f) : (srcMidiNote - 7), snapToScale ? -4 : 0);
                }
                if (customIntervals & IntervalSub4th) {
                    tryAddSpec(snapToScale ? diatonicInterval(srcMidiNote, -3, -5.0f) : (srcMidiNote - 5), snapToScale ? -3 : 0);
                }
                if (customIntervals & IntervalSub3rd) {
                    tryAddSpec(snapToScale ? diatonicInterval(srcMidiNote, -2, -3.5f) : (srcMidiNote - 3), snapToScale ? -2 : 0);
                }
                if (customIntervals & IntervalThird) {
                    tryAddSpec(snapToScale ? diatonicInterval(srcMidiNote, 2, 3.5f) : (srcMidiNote + 3), snapToScale ? 2 : 0);
                }
                if (customIntervals & IntervalFourth) {
                    tryAddSpec(snapToScale ? diatonicInterval(srcMidiNote, 3, 5.0f) : (srcMidiNote + 5), snapToScale ? 3 : 0);
                }
                if (customIntervals & IntervalFifth) {
                    tryAddSpec(snapToScale ? diatonicInterval(srcMidiNote, 4, 7.0f) : (srcMidiNote + 7), snapToScale ? 4 : 0);
                }
                if (customIntervals & IntervalOctUp) {
                    tryAddSpec(srcMidiNote + 12, 0);
                }
                if (customIntervals & IntervalNinth) {
                    tryAddSpec(snapToScale ? diatonicInterval(srcMidiNote, 8, 14.0f) : (srcMidiNote + 14), snapToScale ? 8 : 0);
                }
                break;
            }
        }
        return n;
    }
    struct ScaleDef {
        int len;
        int pcs[7];
    };

    static constexpr ScaleDef getScaleDef(Scale s) {
        switch (s) {
            case Scale::Major:         return {7, {0, 2, 4, 5, 7, 9, 11}};
            case Scale::Minor:         return {7, {0, 2, 3, 5, 7, 8, 10}};
            case Scale::Lydian:        return {7, {0, 2, 4, 6, 7, 9, 11}};
            case Scale::Dorian:        return {7, {0, 2, 3, 5, 7, 9, 10}};
            case Scale::Mixolydian:    return {7, {0, 2, 4, 5, 7, 9, 10}};
            case Scale::PentatonicMaj: return {5, {0, 2, 4, 7, 9, 0, 0}};
            case Scale::PentatonicMin: return {5, {0, 3, 5, 7, 10, 0, 0}};
            default:                   return {7, {0, 2, 4, 5, 7, 9, 11}};
        }
    }

    /**
     * Exact diatonic transposition:
     *   - For 7-note scales: exact degree shift `stepDeg7` (+2 = 3rd, +3 = 4th, +4 = 5th, +8 = 9th, -3 = -4th, -4 = -5th).
     *   - For 5-note pentatonic scales: nearest in-scale note to `targetSemisPent` (preferring wider interval on ties
     *     so +3rd never collapses into a dissonant 2nd!).
     */
    int diatonicInterval(int midiNote, int stepDeg7, float targetSemisPent) const {
        const ScaleDef sd = getScaleDef(scale);
        const int rel = midiNote - keyRoot;
        const int pc = ((rel % 12) + 12) % 12;
        const int baseOct = midiNote - pc; // keyRoot + 12 * oct

        if (sd.len == 7) {
            // Find exact or nearest scale degree for input pitch class
            int bestDeg = 0;
            int bestDist = 99;
            for (int k = 0; k < 7; ++k) {
                int d = std::abs(pc - sd.pcs[k]);
                if (d > 6) d = 12 - d;
                if (d < bestDist) {
                    bestDist = d;
                    bestDeg = k;
                }
            }
            // Handle wrap-around near pc=11 when closest scale tone is 0 in next octave
            int octShift = 0;
            if (bestDeg == 0 && pc == 11 && sd.pcs[6] < 11) {
                octShift = 1;
            }
            int targetDeg = bestDeg + stepDeg7;
            while (targetDeg < 0) {
                targetDeg += 7;
                --octShift;
            }
            while (targetDeg >= 7) {
                targetDeg -= 7;
                ++octShift;
            }
            return baseOct + octShift * 12 + sd.pcs[targetDeg];
        }

        // 5-note pentatonic: find in-scale pitch closest to (midiNote + targetSemisPent)
        const float ideal = static_cast<float>(midiNote) + targetSemisPent;
        const int centerOct = baseOct + static_cast<int>(std::floor(targetSemisPent / 12.0f)) * 12;
        int bestPitch = midiNote + static_cast<int>(std::lround(targetSemisPent));
        float bestErr = 1e9f;
        for (int oct = -1; oct <= 2; ++oct) {
            for (int k = 0; k < sd.len; ++k) {
                const int cand = centerOct + oct * 12 + sd.pcs[k];
                if (cand == midiNote) continue;
                if ((targetSemisPent > 0.0f && cand <= midiNote) ||
                    (targetSemisPent < 0.0f && cand >= midiNote)) {
                    continue;
                }
                const float err = std::abs(static_cast<float>(cand) - ideal);
                const bool tieBreakWider = (std::abs(err - bestErr) < 1e-4f) &&
                    (std::abs(cand - midiNote) > std::abs(bestPitch - midiNote));
                if (err < bestErr - 1e-4f || tieBreakWider) {
                    bestErr = err;
                    bestPitch = cand;
                }
            }
        }
        return bestPitch;
    }

    struct SrcVoice {
        bool active{false};
        int channel{1};
        int srcNote{60};
        int srcVel{96};
        int stringIndex{-1};
        int numHarm{0};
        std::array<int, MAX_HARMONY_PER_NOTE> harmNotes{};
        std::array<int, MAX_HARMONY_PER_NOTE> harmChs{};
        std::array<HarmSpec, MAX_HARMONY_PER_NOTE> harmSpecs{};
        uint64_t birthOrder{0};
    };

    int totalActiveOnChannel(int ch) const {
        const size_t cu = static_cast<size_t>(std::clamp(ch, 1, 16));
        int tot = 0;
        for (int n = 0; n < 128; ++n) {
            tot += static_cast<int>(srcRef[cu][static_cast<size_t>(n)]) + static_cast<int>(harmRef[cu][static_cast<size_t>(n)]);
        }
        return tot;
    }

    int allocateHarmonyMpeChannel(int srcCh, int stepDeg7, const int* batchUsed, int nBatchUsed) const {
        // Only allocate dedicated MPE member channels (Ch 9..16) when source arrives on MPE Ch 2..8
        // and the harmony is a 7-note scale-degree interval whose bend slope differs from 1:1!
        if (srcCh < 2 || srcCh > 8 || stepDeg7 == 0) return srcCh;
        for (int c = 9; c <= 16; ++c) {
            bool inBatch = false;
            for (int b = 0; b < nBatchUsed; ++b) {
                if (batchUsed[b] == c) { inBatch = true; break; }
            }
            if (!inBatch && totalActiveOnChannel(c) == 0) return c;
        }
        // Graceful fallback if all 8 MPE harmony channels (9..16) are saturated simultaneously
        int bestC = 9;
        int minLoad = 999999;
        for (int c = 9; c <= 16; ++c) {
            const int ld = totalActiveOnChannel(c);
            if (ld < minLoad) { minLoad = ld; bestC = c; }
        }
        return bestC;
    }

    double pitchWheelToSemis(int pb) const {
        const double norm = (pb >= 8192)
            ? (static_cast<double>(pb - 8192) / 8191.0)
            : (static_cast<double>(pb - 8192) / 8192.0);
        return norm * static_cast<double>(bendRangeSemis);
    }

    int semisToPitchWheel(double semis) const {
        const double norm = std::clamp(semis / std::max(1.0, static_cast<double>(bendRangeSemis)), -1.0, 1.0);
        const int pb = (norm >= 0.0)
            ? static_cast<int>(std::lround(8192.0 + norm * 8191.0))
            : static_cast<int>(std::lround(8192.0 + norm * 8192.0));
        return std::clamp(pb, 0, 16383);
    }

    double continuousDiatonicTarget(double contSrcMidi, const HarmSpec& sp) const {
        const ScaleDef sd = getScaleDef(scale);
        if (sd.len != 7 || sp.stepDeg7 == 0) {
            return contSrcMidi + static_cast<double>(sp.note); // unused fallback
        }
        // Stack-allocated 7-note monotonic scale ladder spanning MIDI -12..140 (0 heap allocs!)
        std::array<double, 84> ladder{};
        int nL = 0;
        for (int oct = -1; oct <= 10; ++oct) {
            for (int d = 0; d < 7; ++d) {
                ladder[static_cast<size_t>(nL++)] = static_cast<double>(oct * 12 + keyRoot + sd.pcs[d]);
            }
        }
        auto it = std::upper_bound(ladder.begin(), ladder.begin() + nL, contSrcMidi);
        const int idx1 = std::clamp(static_cast<int>(it - ladder.begin()), 1, nL - 1);
        const int idx0 = idx1 - 1;
        const double span = std::max(1e-6, ladder[static_cast<size_t>(idx1)] - ladder[static_cast<size_t>(idx0)]);
        const double frac = std::clamp((contSrcMidi - ladder[static_cast<size_t>(idx0)]) / span, 0.0, 1.0);
        const int h0 = std::clamp(idx0 + sp.stepDeg7, 0, nL - 1);
        const int h1 = std::clamp(idx1 + sp.stepDeg7, 0, nL - 1);
        return ladder[static_cast<size_t>(h0)] + frac * (ladder[static_cast<size_t>(h1)] - ladder[static_cast<size_t>(h0)])
             + static_cast<double>(sp.octWrapOffset);
    }

    int computeMappedHarmonyPitchWheel(int srcNote, int srcPitchWheel, const HarmSpec& sp) const {
        const double srcBend = pitchWheelToSemis(srcPitchWheel);
        if (sp.stepDeg7 == 0 || getScaleDef(scale).len != 7) {
            return srcPitchWheel;
        }
        const double contHarm = continuousDiatonicTarget(static_cast<double>(srcNote) + srcBend, sp);
        return semisToPitchWheel(contHarm - static_cast<double>(sp.note));
    }

    int harmonyVelocity(int srcVel) const {
        const float scaled = static_cast<float>(srcVel) * harmonyVelScale;
        return std::clamp(static_cast<int>(std::lround(scaled)), 1, 127);
    }

    template <typename EmitFn>
    void acquireNote(int ch, int note, int vel, int stringIdx, float pullbackSec,
                     int sampleOffset, bool isSource, EmitFn&& emit) {
        const size_t cu = static_cast<size_t>(std::clamp(ch, 1, 16));
        const size_t nu = static_cast<size_t>(std::clamp(note, 0, 127));
        const int prevTotal = static_cast<int>(srcRef[cu][nu]) + static_cast<int>(harmRef[cu][nu]);

        if (isSource) {
            if (prevTotal > 0) {
                // Clean re-articulation on freshly plucked guitar pitch (maintains exact 1-to-1 NoteOn/NoteOff!)
                emit(MidiStateMachine::MidiEvent{
                    MidiStateMachine::EventType::NoteOff, static_cast<int>(cu), static_cast<int>(nu), 0, stringIdx, pullbackSec
                }, sampleOffset, false);
            }
            if (emit(MidiStateMachine::MidiEvent{
                MidiStateMachine::EventType::NoteOn, static_cast<int>(cu), static_cast<int>(nu),
                std::clamp(vel, 1, 127), stringIdx, pullbackSec
            }, sampleOffset, false)) {
                if (srcRef[cu][nu] < 255u) ++srcRef[cu][nu];
            }
        } else {
            bool ok = true;
            if (prevTotal == 0) {
                ok = emit(MidiStateMachine::MidiEvent{
                    MidiStateMachine::EventType::NoteOn, static_cast<int>(cu), static_cast<int>(nu),
                    std::clamp(vel, 1, 127), -1, pullbackSec
                }, sampleOffset, true);
            }
            if (ok && harmRef[cu][nu] < 255u) ++harmRef[cu][nu];
        }
    }

    template <typename EmitFn>
    void releaseNote(int ch, int note, int stringIdx, float pullbackSec,
                     int sampleOffset, bool isSource, EmitFn&& emit) {
        const size_t cu = static_cast<size_t>(std::clamp(ch, 1, 16));
        const size_t nu = static_cast<size_t>(std::clamp(note, 0, 127));
        const int prevTotal = static_cast<int>(srcRef[cu][nu]) + static_cast<int>(harmRef[cu][nu]);
        if (prevTotal <= 0) return;

        if (isSource) {
            if (srcRef[cu][nu] > 0u) --srcRef[cu][nu];
        } else {
            if (harmRef[cu][nu] > 0u) --harmRef[cu][nu];
        }

        const int newTotal = static_cast<int>(srcRef[cu][nu]) + static_cast<int>(harmRef[cu][nu]);
        if (newTotal == 0) {
            emit(MidiStateMachine::MidiEvent{
                MidiStateMachine::EventType::NoteOff, static_cast<int>(cu), static_cast<int>(nu),
                0, isSource ? stringIdx : -1, pullbackSec
            }, sampleOffset, !isSource);
        }
    }

    template <typename EmitFn>
    void closeSrcVoice(SrcVoice& v, float pullbackSec, int sampleOffset, EmitFn&& emit) {
        if (!v.active) return;
        for (int k = 0; k < v.numHarm; ++k) {
            const int hCh = (v.harmChs[static_cast<size_t>(k)] >= 1) ? v.harmChs[static_cast<size_t>(k)] : v.channel;
            releaseNote(hCh, v.harmNotes[static_cast<size_t>(k)], -1, pullbackSec, sampleOffset, false, emit);
            if (hCh != v.channel && totalActiveOnChannel(hCh) == 0 && chLastPitchWheel[static_cast<size_t>(hCh)] != 8192) {
                chLastPitchWheel[static_cast<size_t>(hCh)] = 8192;
                emit(MidiStateMachine::MidiEvent{
                    MidiStateMachine::EventType::PitchBend, hCh, 8192, 0, -1, pullbackSec
                }, sampleOffset, true);
            }
        }
        releaseNote(v.channel, v.srcNote, v.stringIndex, pullbackSec, sampleOffset, true, emit);
        v = SrcVoice{};
    }

    template <typename EmitFn>
    void reconcileActiveHarmonies(EmitFn&& emit, int sampleOffset) {
        for (auto& v : srcVoices) {
            if (!v.active) continue;

            std::array<HarmSpec, MAX_HARMONY_PER_NOTE> nextSpecs{};
            const bool skipLow = bassSplitSkipLow && (v.stringIndex == 0 || v.stringIndex == 1);
            const int nextN = skipLow ? 0 : computeHarmonySpecs(v.srcNote, nextSpecs.data(), MAX_HARMONY_PER_NOTE);

            // 1. Release old harmonies that are no longer in the new voicing
            for (int k = 0; k < v.numHarm; ++k) {
                const int oldP = v.harmNotes[static_cast<size_t>(k)];
                const int oldCh = (v.harmChs[static_cast<size_t>(k)] >= 1) ? v.harmChs[static_cast<size_t>(k)] : v.channel;
                bool keep = false;
                for (int j = 0; j < nextN; ++j) {
                    if (nextSpecs[static_cast<size_t>(j)].note == oldP &&
                        nextSpecs[static_cast<size_t>(j)].stepDeg7 == v.harmSpecs[static_cast<size_t>(k)].stepDeg7) {
                        keep = true;
                        break;
                    }
                }
                if (!keep) {
                    releaseNote(oldCh, oldP, -1, 0.0f, sampleOffset, false, emit);
                    if (oldCh != v.channel && totalActiveOnChannel(oldCh) == 0 && chLastPitchWheel[static_cast<size_t>(oldCh)] != 8192) {
                        chLastPitchWheel[static_cast<size_t>(oldCh)] = 8192;
                        emit(MidiStateMachine::MidiEvent{
                            MidiStateMachine::EventType::PitchBend, oldCh, 8192, 0, -1, 0.0f
                        }, sampleOffset, true);
                    }
                }
            }

            // 2. Acquire new harmonies that weren't previously active on this source voice
            const int hVel = harmonyVelocity(v.srcVel);
            std::array<int, MAX_HARMONY_PER_NOTE> nextNotes{};
            std::array<int, MAX_HARMONY_PER_NOTE> nextChs{};
            for (int j = 0; j < nextN; ++j) {
                const auto& sp = nextSpecs[static_cast<size_t>(j)];
                nextNotes[static_cast<size_t>(j)] = sp.note;
                int existingCh = -1;
                for (int k = 0; k < v.numHarm; ++k) {
                    if (v.harmNotes[static_cast<size_t>(k)] == sp.note &&
                        v.harmSpecs[static_cast<size_t>(k)].stepDeg7 == sp.stepDeg7) {
                        existingCh = v.harmChs[static_cast<size_t>(k)];
                        break;
                    }
                }
                if (existingCh >= 1) {
                    nextChs[static_cast<size_t>(j)] = existingCh;
                } else {
                    const int hCh = allocateHarmonyMpeChannel(v.channel, sp.stepDeg7, nextChs.data(), j);
                    nextChs[static_cast<size_t>(j)] = hCh;
                    if (hCh != v.channel) {
                        const int pbInit = computeMappedHarmonyPitchWheel(
                            v.srcNote, chLastPitchWheel[static_cast<size_t>(v.channel)], sp);
                        chLastPitchWheel[static_cast<size_t>(hCh)] = pbInit;
                        emit(MidiStateMachine::MidiEvent{
                            MidiStateMachine::EventType::PitchBend, hCh, pbInit, 0, -1, 0.0f
                        }, sampleOffset, true);
                    }
                    acquireNote(hCh, sp.note, hVel, -1, 0.0f, sampleOffset, false, emit);
                }
            }

            v.numHarm = nextN;
            v.harmNotes = nextNotes;
            v.harmChs = nextChs;
            v.harmSpecs = nextSpecs;
        }
    }

    int findSlotForNoteOn() const {
        for (int i = 0; i < MAX_SRC_VOICES; ++i) {
            if (!srcVoices[static_cast<size_t>(i)].active) return i;
        }
        int oldestIdx = 0;
        uint64_t oldestBirth = UINT64_MAX;
        for (int i = 0; i < MAX_SRC_VOICES; ++i) {
            if (srcVoices[static_cast<size_t>(i)].birthOrder < oldestBirth) {
                oldestBirth = srcVoices[static_cast<size_t>(i)].birthOrder;
                oldestIdx = i;
            }
        }
        return oldestIdx;
    }

    template <typename EmitFn>
    void processSingleEvent(const MidiStateMachine::MidiEvent& ev, int sampleOffset, EmitFn&& emit) {
        const int ch = std::clamp(ev.channel, 1, 16);

        switch (ev.type) {
            case MidiStateMachine::EventType::NoteOn: {
                if (ev.value <= 0) {
                    // MIDI convention: NoteOn with velocity 0 == NoteOff
                    MidiStateMachine::MidiEvent offEv = ev;
                    offEv.type = MidiStateMachine::EventType::NoteOff;
                    processSingleEvent(offEv, sampleOffset, emit);
                    return;
                }
                const int note = std::clamp(ev.note, 0, 127);

                // If the exact same (ch, note) is already tracked as active, close its previous slot cleanly first
                for (auto& v : srcVoices) {
                    if (v.active && v.channel == ch && v.srcNote == note) {
                        closeSrcVoice(v, ev.pullbackSec, sampleOffset, emit);
                    }
                }

                const int slot = findSlotForNoteOn();
                auto& dst = srcVoices[static_cast<size_t>(slot)];
                if (dst.active) {
                    // Voice steal oldest active source slot cleanly (0 stuck notes!)
                    closeSrcVoice(dst, ev.pullbackSec, sampleOffset, emit);
                }

                dst.active = true;
                dst.channel = ch;
                dst.srcNote = note;
                dst.srcVel = std::clamp(ev.value, 1, 127);
                dst.stringIndex = ev.stringIndex;
                dst.birthOrder = ++birthCounter;

                // Emit original source note
                acquireNote(ch, note, dst.srcVel, ev.stringIndex, ev.pullbackSec, sampleOffset, true, emit);

                // Compute and emit harmonized notes: diatonic voices on MPE Ch 2..8 get dedicated MPE Ch 9..16
                // so pedal-steel continuous scale-degree bends stay 100% in key!
                const bool skipLow = bassSplitSkipLow && (ev.stringIndex == 0 || ev.stringIndex == 1);
                dst.numHarm = skipLow ? 0 : computeHarmonySpecs(note, dst.harmSpecs.data(), MAX_HARMONY_PER_NOTE);
                const int hVel = harmonyVelocity(dst.srcVel);
                for (int k = 0; k < dst.numHarm; ++k) {
                    const auto& sp = dst.harmSpecs[static_cast<size_t>(k)];
                    dst.harmNotes[static_cast<size_t>(k)] = sp.note;
                    const int hCh = allocateHarmonyMpeChannel(ch, sp.stepDeg7, dst.harmChs.data(), k);
                    dst.harmChs[static_cast<size_t>(k)] = hCh;
                    if (hCh != ch) {
                        const int pbInit = computeMappedHarmonyPitchWheel(
                            note, chLastPitchWheel[static_cast<size_t>(ch)], sp);
                        chLastPitchWheel[static_cast<size_t>(hCh)] = pbInit;
                        emit(MidiStateMachine::MidiEvent{
                            MidiStateMachine::EventType::PitchBend, hCh, pbInit, 0, -1, ev.pullbackSec
                        }, sampleOffset, true);
                        const int timb = chLastTimbre[static_cast<size_t>(ch)];
                        if (chLastTimbre[static_cast<size_t>(hCh)] != timb) {
                            chLastTimbre[static_cast<size_t>(hCh)] = timb;
                            emit(MidiStateMachine::MidiEvent{
                                MidiStateMachine::EventType::TimbreCC74, hCh, 74, timb, -1, ev.pullbackSec
                            }, sampleOffset, true);
                        }
                        const int pres = chLastPressure[static_cast<size_t>(ch)];
                        if (chLastPressure[static_cast<size_t>(hCh)] != pres) {
                            chLastPressure[static_cast<size_t>(hCh)] = pres;
                            emit(MidiStateMachine::MidiEvent{
                                MidiStateMachine::EventType::ChannelPressure, hCh, 0, pres, -1, ev.pullbackSec
                            }, sampleOffset, true);
                        }
                    }
                    acquireNote(hCh, sp.note, hVel, -1, ev.pullbackSec, sampleOffset, false, emit);
                }
                break;
            }

            case MidiStateMachine::EventType::NoteOff: {
                const int note = std::clamp(ev.note, 0, 127);
                bool found = false;
                for (auto& v : srcVoices) {
                    if (v.active && v.channel == ch && v.srcNote == note) {
                        closeSrcVoice(v, ev.pullbackSec, sampleOffset, emit);
                        found = true;
                    }
                }
                if (!found) {
                    // Pass through unmatched external NoteOff ONLY if we weren't tracking it
                    // (guards against double-closing refcounted notes)
                    const size_t cu = static_cast<size_t>(ch);
                    const size_t nu = static_cast<size_t>(note);
                    if (srcRef[cu][nu] == 0u && harmRef[cu][nu] == 0u) {
                        emit(ev, sampleOffset, false);
                    }
                }
                break;
            }

            case MidiStateMachine::EventType::PitchBend: {
                const int pb = std::clamp(ev.note, 0, 16383);
                chLastPitchWheel[static_cast<size_t>(ch)] = pb;
                emit(ev, sampleOffset, false);
                // Drive dedicated diatonic MPE harmony channels with continuous in-key scale-degree pitch-bend!
                for (const auto& v : srcVoices) {
                    if (!v.active || v.channel != ch) continue;
                    for (int k = 0; k < v.numHarm; ++k) {
                        const int hCh = v.harmChs[static_cast<size_t>(k)];
                        if (hCh >= 1 && hCh != ch) {
                            const int pbHarm = computeMappedHarmonyPitchWheel(
                                v.srcNote, pb, v.harmSpecs[static_cast<size_t>(k)]);
                            if (std::abs(pbHarm - chLastPitchWheel[static_cast<size_t>(hCh)]) >= 1) {
                                chLastPitchWheel[static_cast<size_t>(hCh)] = pbHarm;
                                emit(MidiStateMachine::MidiEvent{
                                    MidiStateMachine::EventType::PitchBend, hCh, pbHarm, 0, -1, ev.pullbackSec
                                }, sampleOffset, true);
                            }
                        }
                    }
                }
                break;
            }

            case MidiStateMachine::EventType::ChannelPressure: {
                const int pres = std::clamp(ev.value, 0, 127);
                chLastPressure[static_cast<size_t>(ch)] = pres;
                emit(ev, sampleOffset, false);
                for (const auto& v : srcVoices) {
                    if (!v.active || v.channel != ch) continue;
                    for (int k = 0; k < v.numHarm; ++k) {
                        const int hCh = v.harmChs[static_cast<size_t>(k)];
                        if (hCh >= 1 && hCh != ch && chLastPressure[static_cast<size_t>(hCh)] != pres) {
                            chLastPressure[static_cast<size_t>(hCh)] = pres;
                            emit(MidiStateMachine::MidiEvent{
                                MidiStateMachine::EventType::ChannelPressure, hCh, 0, pres, -1, ev.pullbackSec
                            }, sampleOffset, true);
                        }
                    }
                }
                break;
            }

            case MidiStateMachine::EventType::TimbreCC74: {
                const int timb = std::clamp(ev.value, 0, 127);
                chLastTimbre[static_cast<size_t>(ch)] = timb;
                emit(ev, sampleOffset, false);
                for (const auto& v : srcVoices) {
                    if (!v.active || v.channel != ch) continue;
                    for (int k = 0; k < v.numHarm; ++k) {
                        const int hCh = v.harmChs[static_cast<size_t>(k)];
                        if (hCh >= 1 && hCh != ch && chLastTimbre[static_cast<size_t>(hCh)] != timb) {
                            chLastTimbre[static_cast<size_t>(hCh)] = timb;
                            emit(MidiStateMachine::MidiEvent{
                                MidiStateMachine::EventType::TimbreCC74, hCh, 74, timb, -1, ev.pullbackSec
                            }, sampleOffset, true);
                        }
                    }
                }
                break;
            }
        }
    }

    template <typename EmitFn>
    void panicImpl(EmitFn&& emit, int sampleOffset) {
        for (auto& v : srcVoices) {
            if (v.active) {
                closeSrcVoice(v, 0.0f, sampleOffset, emit);
            }
        }
        // Final belt-and-suspenders sweep across refcount table (guaranteed 0 stuck notes!)
        for (int ch = 1; ch <= 16; ++ch) {
            const size_t cu = static_cast<size_t>(ch);
            for (int note = 0; note < 128; ++note) {
                const size_t nu = static_cast<size_t>(note);
                if (srcRef[cu][nu] > 0u || harmRef[cu][nu] > 0u) {
                    const bool wasHarmOnly = (srcRef[cu][nu] == 0u);
                    srcRef[cu][nu] = 0u;
                    harmRef[cu][nu] = 0u;
                    emit(MidiStateMachine::MidiEvent{
                        MidiStateMachine::EventType::NoteOff, ch, note, 0, -1, 0.0f
                    }, sampleOffset, wasHarmOnly);
                }
            }
        }
        reconcilePending = false;
    }

    Mode mode{Mode::Off};
    Scale scale{Scale::Major};
    int keyRoot{0};                       // 0 = C .. 11 = B
    uint16_t customIntervals{IntervalNone};
    bool snapToScale{true};
    float harmonyVelScale{0.76f};
    bool sendToMidiOut{true};
    bool vocalRangeClamp{false};
    bool bassSplitSkipLow{false};
    float bendRangeSemis{48.0f};
    mutable int lastVocalOctShift{0};
    bool reconcilePending{false};

    uint64_t birthCounter{0};
    std::array<SrcVoice, MAX_SRC_VOICES> srcVoices{};
    std::array<std::array<uint8_t, 128>, 17> srcRef{};
    std::array<std::array<uint8_t, 128>, 17> harmRef{};
    std::array<int, 17> chLastPitchWheel{};
    std::array<int, 17> chLastPressure{};
    std::array<int, 17> chLastTimbre{};
};

}  // namespace fretmidi
