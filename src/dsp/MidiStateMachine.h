#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "CausalFrontend.h"
#include "GuitarProfile.h"

namespace fretmidi {

/**
 * Zero-allocation Guitar-Physics <= 6-Voice MIDI / MPE State Machine (v4).
 *
 * 1:1 C++ port of ml/decoder.py (Decoder v4) + Ableton Live MPE musicality features:
 *   1. Split exactClaimed vs bendClaimed: bending a voice ONLY suppresses non-picked legato
 *      on adjacent semitones, NEVER a fresh picked onset on another string or fast scale!
 *   2. True Causal Peak-Hold Onset Ring (6 frames = 35ms for low strings MIDI<=50, 4 frames = 23ms
 *      above), cleared per-pitch on note acceptance.
 *   3. Cross-String Strum Re-Attack Guard (+0.14 re-attack boost during other-string strums).
 *   4. Dedicated Causal Offset Head crisp release (palm mutes & staccato).
 *   5. Smart Pitch-Bend Deadzone (configurable +/- cents hysteresis -> rock-solid straight chords,
 *      zero "whale song" tuning wobble, silky bends & vibrato!).
 *   6. Live MPE Timbre / Slide (CC74) mapped from real-time spectral brightness -> native Ableton
 *      Wavetable, Drift, Meld, Sampler & Tension expression!
 */
class MidiStateMachine {
public:
    static constexpr int MAX_VOICES = 6;
    static constexpr int MAX_ONSET_RING = 16;  // Accommodates v7 Decoder v6 lowOnsetHoldFrames=9+ with headroom
    static constexpr int MIDI_MIN = CausalFrontend::MIDI_MIN;               // 36
    static constexpr int N_SEMITONES = CausalFrontend::N_SEMITONES;         // 53
    static constexpr int N_BINS = CausalFrontend::N_BINS;                   // 159
    static constexpr int BINS_PER_SEMI = CausalFrontend::BINS_PER_SEMITONE; // 3
    static constexpr int MAX_EVENTS_PER_HOP = 96;  // Headroom for simultaneous 6-string chord swaps + MPE PB/CC74/Pressure

    static constexpr double HOP_SEC = static_cast<double>(CausalFrontend::HOP) / static_cast<double>(CausalFrontend::SR);

    enum class EventType : uint8_t { NoteOn, NoteOff, PitchBend, ChannelPressure, TimbreCC74 };

    struct MidiEvent {
        EventType type{EventType::NoteOff};
        int channel{1};      // 1..16 (MPE uses 2..7; BASS OCT uses 8)
        int note{60};        // 0..127 (or 14-bit pitch wheel 0..16383 for PitchBend)
        int value{0};        // velocity 1..127, pressure 0..127, or CC74 0..127
        int stringIndex{-1}; // Physical guitar string 0..5 (E2..E4) on NoteOn, or -1
        float pullbackSec{0.0f}; // v14 Sub-Hop Onset Age pullback in seconds (>= 0)
    };

    enum class BendMode : int { Off = 0, Standard = 1, MPE = 2 };
    enum class VelocityMode : int { Natural = 0, Expressive = 1, Punchy = 2, Fixed = 3 };
    enum class PressureMode : int { Off = 0, Dynamics = 1, BowSwell = 2 };
    enum class ScaleType : int {
        Off = 0, Major = 1, Minor = 2, PentMaj = 3, PentMin = 4, Blues = 5, Dorian = 6, Mixolydian = 7
    };
    enum class StringMode : int { Normal = 0, SubOct = 1, UpOct = 2, Mute = 3 };

    struct Config {
        bool monoMode{false};
        int maxVoices{6};
        float noiseGateRms{0.0012f};    // ~ -58.4 dBFS (v8..v14 Val-tuned: 0 SilFP + 0 -46dBFS Hum!)
        float releaseGateRms{0.0006f};  // ~ -64.4 dBFS
        float onsetThresh{0.20f};       // v18 Zero-Leakage Val-tuned (V16-L1)
        float frameOnThresh{0.71f};     // v18 Zero-Leakage Val-tuned
        float lowBassFrameDrop{0.08f};  // v18 N_BASS=4096 settle compensation for MIDI 36..42 (ramps to 0 at MIDI 46)
        int confirmFrames{1};           // 1-frame crisp confirm once peak-hold onset + fp agree!
        float fastOnsetThresh{0.52f};   // crisp strong pick onset (~3-5ms real-guitar median latency!)
        int lowOnsetHoldFrames{7};      // 41ms causal peak-hold for low/body strings (MIDI <= 55)
        int highOnsetHoldFrames{5};     // 29ms causal peak-hold above MIDI 55
        int lowPitchCutoffMidi{55};     // G3 and below (4 wound/chord-body strings)
        float legatoFrameThresh{0.90f}; // v8..v18 Val-tuned
        int legatoConfirmFrames{3};
        // Decoder v5/v6/v18: Same-string Hammer-On / Pull-Off fast-path (Val-validated ON!)
        float legatoHopoFrameThresh{0.64f};
        float legatoHopoOnsetThresh{0.10f};
        int legatoHopoConfirmFrames{2};
        int legatoHopoWindowFrames{6};       // ~35 ms causal transition window
        int legatoHopoMaxInterval{5};        // max 5 semitones H/O & P/O span
        float frameOffThresh{0.48f};    // v18 Zero-Leakage Val-tuned
        float offsetThresh{0.54f};      // Dedicated Offset Head crisp damping release
        float offsetFrameCap{0.55f};
        int offsetHoldFrames{2};
        int offHoldFrames{2};           // v18 crisp release with zero decay chatter
        int silenceOffFrames{2};
        float reattackThresh{0.48f};    // Legacy fallback reattack threshold (when reattackProb == nullptr)
        float reattackValleyDelta{0.0f}; // Optional valley drop from recent peak that arms reattack
        float reattackArmThresh{0.16f};  // Absolute threshold that arms reattack
        float reattackArmRatio{0.0f};    // Optional relative fraction of peak that arms reattack
        float crossStrReattackBoost{0.04f};  // Extra legacy re-attack margin when 1..2 other strings fire
        float chordChangeReattackDrop{0.0f}; // v14 Val-tuned common-tone reattack drop on >=3 other strings
        int reattackMinAgeFrames{7};    // ~41ms -> tracks fast 16th-note fingerpicking & tremolo cleanly!
        int reopenCooldownFrames{5};    // ~29ms after close
        int minNoteFrames{3};
        BendMode bendMode{BendMode::MPE};
        int pitchBendRange{48};         // Ableton Live MPE default = +-48 semitones
        int baseChannel{1};             // 1..16 for Standard mode
        float maxBendSemitones{3.2f};
        float bendSmoothAlpha{0.45f};
        float bendDeadzoneCents{0.0f};  // 0 = raw (eval), 18.0 = Smart Ableton Deadzone!
        float pitchQuantize{0.0f};      // 0 = natural MPE, 0.78 = Soft magnetic note pull, 1.0 = Hard semitone lock
        bool suppressAdjacentOnset{true};
        float harmonicGhostMargin{0.46f};    // v9 Decoder v8 Val-tuned harmonic ghost suppression
        float harmonicGhostOpCap{0.52f};     // v8 Cycle-2 Val-tuned chord-octave protection
        // Decoder v7.1 (v8 Moonshot): Octave-confirm guard + 0ms-gap swap steal + Soft-Rise + Virtual Hex!
        int octaveConfirmFrames{1};          // v8 Cycle-2 Val-tuned
        float octaveConfirmOpBypass{0.56f};
        float subOctOpBypass{0.78f};         // Global -12 sub-octave confirm bypass bar
        int swapStealMinAge{8};              // Allow stealing actively decaying older voice on 0ms chord swap
        float swapStealMargin{0.02f};        // Crisp 0ms chord-swap steal margin
        float softRiseFrameThresh{0.70f};    // Val-validated causal Soft-Rise confirm!
        float softRisePrevCap{0.28f};
        float softRiseOnsetMin{0.22f};
        int softRiseConfirmFrames{2};
        bool hexMode{true};                  // Virtual Hexaphonic <=6! optimal bipartite string assignment when stringProbs != nullptr
        float hexStealProb{0.55f};           // Safe same-string auto-steal threshold when old voice is decaying
        float hexForceStealProb{0.75f};      // Same-string auto-steal even before decay
        float hexAltFreeProb{0.35f};         // v9 Decoder v8 Val-tuned: never auto-steal if another free string has >= this prob
        float hexHandPrior{0.22f};           // v9 Decoder v8: causal left-hand fretboard position EMA prior
        float hexChordSpanPen{0.0f};         // v9 Decoder v8 Val-tuned
        // Decoder v7.2/v8/v15: Safe anti-self-kill + impossible-fret guard + early-transient glitch replacement
        int hexForceStealMinAge{8};          // v15 Val-tuned: faster same-string steals for bluegrass/classical runs!
        float fastFrameOnThresh{1.10f};      // >1.0 disables; <=1.0 enables instantaneous-op strong-attack trigger!
        float fastJointSum{1.12f};           // op[s] + fp[s] joint threshold for instantaneous strong-attack trigger
        int attackHoldFrames{0};             // >0 applies soft frame_off floor during first N attack hops!
        float attackFrameOffThresh{0.34f};
        bool adaptiveHand{false};            // Neck-agnostic causal hand confidence tracker (fixes electric high-fret!)
        bool hmmHand{false};                 // Decoder v8: Strictly causal 15-zone left-hand position belief filter (frets 0..14!)
        float openHighPenMult{0.85f};        // Open-string penalty multiplier when handFret > 5.0 (v9 Decoder v8 Val-tuned)
        // Decoder v8: Causal Rapid-Rise Electric Legato / Fast-Picking Catcher (Val-tuned ON!)
        float rapidRiseFrameThresh{0.72f};
        float rapidRiseDelta{0.48f};
        float rapidRiseOnsetMin{0.08f};
        int rapidRiseConfirmFrames{2};
        float velNeuralBlend{0.85f};         // Blend of per-pitch neural velPred vs RMS velocity when velPred != nullptr
        int minMidiNote{36};
        int maxMidiNote{88};
        bool emitPressure{false};            // Legacy bool (maps to PressureMode::Dynamics if pressureMode==Off)
        PressureMode pressureMode{PressureMode::Off};  // Off / Dynamics / Bow Swell (180ms orchestral swell!)
        bool emitTimbreCC74{false};     // Ableton MPE Slide (CC74) from spectral brightness!
        // Pro Musical Performance Controls (defaults = 100% bit-identical to v5..v7 eval!)
        int octaveShift{0};             // -2, -1, 0, +1, +2 octaves on emitted MIDI notes
        VelocityMode velocityMode{VelocityMode::Natural};
        bool sustainHold{false};        // Smart Sustain / Hold latch (UI button OR CC64 pedal)
        // FretMIDI v8 Virtual Hexaphonic & Studio Performance Controls (all default neutral/off!)
        bool bassOctave{false};         // Piano-hand sub-octave doubler on lowest active voice (MPE Ch 8)
        ScaleType scaleType{ScaleType::Off};
        int scaleRoot{0};               // 0=C .. 11=B
        bool hexStringMpe{false};       // Virtual Hexaphonic 1-note-per-string MPE (Ch 2=E2 .. Ch 7=E4); enabled by default in Mac/Web hosts
        std::array<int, 6> tuningOpenMidi{40, 45, 50, 55, 59, 64};
        // FretMIDI v10: Dual-Mode Live (0 ms) vs Studio (+11.6 ms / 2-hop lookahead) & Articulation-Aware Tracking!
        bool studioMode{false};              // false = strict 0.000e+00 Live Mode; true = +11.6ms 2-hop Studio Quality Mode!
        float articLegatoBoost{0.08f};       // Onset/frame assist when ArticHead detects Hammer-On/Pull-Off or Slide
        float articMuteReleaseBoost{0.06f};  // Crisp offset-head assist when ArticHead detects Palm-Mute
        // FretMIDI v13/v14: Val-tuned Co-Strum Chord Completeness & Kalman Dual-Head Params
        float chordStrumFrameDrop{0.04f};
        float reattackProbThresh{0.38f};     // v18 Zero-Leakage Val-tuned (probability-fused Kalman reattack head)
        float reattackProbCrossBoost{0.12f}; // v15/v18 cross-string bleed margin when 1..2 other strings fire
        float ageScale{1.10f};               // v18 sub-hop onset age pullback scale (Live 1.10 / Studio 0.88)
        float studioConfirmVetoFp{0.34f};    // v14 Studio 2-hop blip veto threshold (Native Studio 0.24 / Web Studio 0.40)
        // Live melodic/vocal/slide pitch-step transition & YIN hybrid assist (default false = bit-exact benchmark parity)
        bool stepSettledBend{false};
        int stepBendHoldFrames{2};
        bool vocalMelodicAssist{false};
        bool vocalMode{false};          // Dedicated Studio Vocal Mode (1-voice, vibrato-safe, vocal RMS dynamics, guitar-hex bypassed)
        std::array<StringMode, 6> stringMode{
            StringMode::Normal, StringMode::Normal, StringMode::Normal,
            StringMode::Normal, StringMode::Normal, StringMode::Normal
        };

        bool operator==(const Config&) const = default;
    };

    struct ActiveVoiceSnapshot {
        bool active{false};
        int midiNote{0};                // Guitar fret pitch (for accurate fretboard display)
        int emittedMidiNote{0};         // Actual transposed/quantized MIDI note sent to synth
        float continuousMidi{0.0f};
        float bendSemitones{0.0f};
        float velocity{0.0f};
        int channel{1};
        bool latched{false};            // True while held by Sustain / Hold
        int stringIndex{-1};            // Physical guitar string 0..5 (E2..E4), or -1 if unset
        uint8_t articulation{0};        // 0=Normal, 1=HO/PO, 2=Slide, 3=Palm-Mute
    };

    struct BassOctaveSnapshot {
        bool active{false};
        int emittedMidiNote{0};
        int channel{8};
    };

    MidiStateMachine() {
        for (int zp = 0; zp < N_HAND_ZONES; ++zp) {
            double s = 0.0;
            for (int z = 0; z < N_HAND_ZONES; ++z) {
                const double v = std::exp(-std::abs(static_cast<double>(z - zp)) / 1.8);
                handTransK[static_cast<size_t>(z)][static_cast<size_t>(zp)] = v;
                s += v;
            }
            for (int z = 0; z < N_HAND_ZONES; ++z) {
                handTransK[static_cast<size_t>(z)][static_cast<size_t>(zp)] /= s;
            }
        }
        reset();
    }

    void setConfig(const Config& c) { cfg = c; }
    const Config& getConfig() const { return cfg; }
    void setDynamicGateFloor(float noiseFloorRms, float releaseFloorRms) noexcept {
        dynNoiseFloorRms = std::max(0.0f, noiseFloorRms);
        dynReleaseFloorRms = std::max(0.0f, releaseFloorRms);
    }
    void setGuitarProfile(const GuitarProfile& p) { guitarProfile = p; }
    const GuitarProfile& getGuitarProfile() const { return guitarProfile; }

    void reset() {
        for (auto& v : voices) v = Voice{};
        bassVoice = BassVoice{};
        frameStreak.fill(0);
        legatoStreak.fill(0);
        hopoStreak.fill(0);
        rapidStreak.fill(0);
        for (auto& row : onsetHist) row.fill(0.0f);
        for (auto& row : fpHist3) row.fill(0.0f);
        for (auto& row : fpHist6) row.fill(0.0f);
        for (auto& row : pitchHarmHist3) row.fill(0.0f);
        hasPitchHarmData = false;
        harmTopDb = -10.0f;
        prevOnset.fill(0.0f);
        prevReatt.fill(0.0f);
        prevFrame.fill(0.0f);
        lastClosedFrame.fill(-1000);
        lastClosedSec.fill(0.0);
        lastDropFrame.fill(-1000);
        strumWindowPickedFrame.fill(-1000);
        lastPickedStrumFrame = -1000;
        prevRms = 0.0f;
        rmsHist6.fill(0.0f);
        frameCounter = 0;
        handFret = 3.0f;
        handConf = cfg.adaptiveHand ? 0.0f : 1.0f;
        handBelief.fill(1.0 / static_cast<double>(N_HAND_ZONES));
        silentHandFrames = 0;
    }

    /** Emit Note-Off + centered pitch bend for every currently active voice (Panic / Transport Stop / Tuner Mute). */
    int allNotesOff(MidiEvent* outEvents, int maxEvents) {
        int n = 0;
        for (auto& v : voices) {
            if (v.active) {
                closeVoice(v, outEvents, n, maxEvents);
            }
        }
        if (bassVoice.active) {
            closeBassVoice(outEvents, n, maxEvents);
        }
        frameStreak.fill(0);
        legatoStreak.fill(0);
        hopoStreak.fill(0);
        rapidStreak.fill(0);
        for (auto& row : onsetHist) row.fill(0.0f);
        strumWindowPickedFrame.fill(-1000);
        return n;
    }

    bool hasActiveUnlatchedVoices() const {
        for (const auto& v : voices) {
            if (v.active && !v.latched) return true;
        }
        return false;
    }

    /**
     * Process one 5.8ms hop of probabilities and append MIDI events into outEvents.
     * offsetProb, stringProbs ([53*6]), velPred ([53]), and pitchHarm53 ([53] un-leveled harmonic amplitude) are optional.
     * brightnessNorm in [0..1] drives MPE CC74 (Timbre/Slide) when enabled.
     */
    int processFrame(const float* frameProb,
                     const float* onsetProb,
                     const float* fineProb,
                     float curRms,
                     MidiEvent* outEvents,
                     int maxEvents,
                     const float* offsetProb = nullptr,
                     float brightnessNorm = 0.5f,
                     const float* stringProbs = nullptr,
                     const float* velPred = nullptr,
                     const float* articProbs = nullptr,
                     const float* rawTimbre53x4 = nullptr,
                     const float* reattackProb = nullptr,
                     const float* ageProb = nullptr,
                     const float* reattackProbNext = nullptr,
                     float expressionRms = -1.0f,
                     const float* pitchHarm53 = nullptr) {
        int evCount = 0;
        hasPitchHarmData = (pitchHarm53 != nullptr);
        if (pitchHarm53 != nullptr) {
            const int hSlot = frameCounter % 3;
            float maxH = 0.0f;
            for (int s = 0; s < N_SEMITONES; ++s) {
                const float hv = pitchHarm53[s];
                pitchHarmHist3[static_cast<size_t>(hSlot)][static_cast<size_t>(s)] = hv;
                if (hv > maxH) maxH = hv;
            }
            if (maxH > 0.0005f) {
                const float curMaxDb = 20.0f * std::log10(maxH + 1e-7f);
                if (curMaxDb > harmTopDb) {
                    harmTopDb = std::min(-5.0f, 0.75f * harmTopDb + 0.25f * (curMaxDb + 2.5f));
                } else {
                    harmTopDb = std::max(-14.0f, 0.9992f * harmTopDb + 0.0008f * -10.0f);
                }
            }
        }
        const float expRms = (expressionRms >= 0.0f) ? expressionRms : curRms;
        const float effNoiseGate = std::max(cfg.noiseGateRms, dynNoiseFloorRms);
        const float effReleaseGate = std::max(cfg.releaseGateRms, dynReleaseFloorRms);
        float prevMinRms6 = rmsHist6[0];
        for (int k = 1; k < 6; ++k) prevMinRms6 = std::min(prevMinRms6, rmsHist6[static_cast<size_t>(k)]);
        const int maxV = (cfg.monoMode || cfg.vocalMode) ? 1 : std::clamp(cfg.maxVoices, 1, MAX_VOICES);
        const bool bendEnabled = (cfg.bendMode != BendMode::Off);
        const bool mpeEnabled = (cfg.bendMode == BendMode::MPE);

        // True causal peak-hold onset ring (6 frames for MIDI<=50, 4 frames above)
        const int lowHold = std::clamp(cfg.lowOnsetHoldFrames, 1, MAX_ONSET_RING);
        const int highHold = std::clamp(cfg.highOnsetHoldFrames, 1, MAX_ONSET_RING);
        const int ringLen = std::max(lowHold, highHold);
        const int curSlot = frameCounter % ringLen;
        for (int s = 0; s < N_SEMITONES; ++s) onsetHist[curSlot][s] = onsetProb[s];

        const int lowEnd = std::clamp(cfg.lowPitchCutoffMidi - MIDI_MIN + 1, 0, N_SEMITONES);
        std::array<float, N_SEMITONES> oMem{};
        for (int s = 0; s < N_SEMITONES; ++s) {
            const int span = (s < lowEnd) ? lowHold : highHold;
            float mx = 0.0f;
            for (int k = 0; k < span; ++k) {
                int idx = (curSlot - k + ringLen) % ringLen;
                mx = std::max(mx, onsetHist[idx][s]);
            }
            oMem[s] = mx;
        }

        std::array<float, N_SEMITONES> prevFpMin3{};
        std::array<float, N_SEMITONES> prevFpMin6{};
        for (int s = 0; s < N_SEMITONES; ++s) {
            const size_t su = static_cast<size_t>(s);
            prevFpMin3[su] = std::min({fpHist3[0][su], fpHist3[1][su], fpHist3[2][su]});
            float m6 = fpHist6[0][su];
            for (int k = 1; k < 6; ++k) m6 = std::min(m6, fpHist6[static_cast<size_t>(k)][su]);
            prevFpMin6[su] = m6;
        }

        // Release any previously latched voices immediately if Sustain / Hold turned off!
        if (!cfg.sustainHold) {
            for (auto& v : voices) {
                if (v.active && v.latched) {
                    closeVoice(v, outEvents, evCount, maxEvents);
                }
            }
            strumWindowPickedFrame.fill(-1000);
        }

        // Decoder v7: Count inactive pitches firing fresh pick attacks this frame!
        // 1..2 other strings -> mild cross-string bleed guard (+boost)
        // >=3 other strings  -> FULL CHORD CHANGE! LOWER re-attack threshold (-drop) for common tones!
        std::array<bool, N_SEMITONES> activeOnsetMask{};
        activeOnsetMask.fill(false);
        bool anyActive = false;
        for (const auto& v : voices) {
            if (v.active && !v.latched) {
                int s = std::clamp(v.midiOnset - MIDI_MIN, 0, N_SEMITONES - 1);
                activeOnsetMask[s] = true;
                anyActive = true;
            }
        }
        int nOtherAttacks = 0;
        if (curRms >= effNoiseGate && anyActive) {
            for (int s = 0; s < N_SEMITONES; ++s) {
                if (!activeOnsetMask[s] && onsetProb[s] >= cfg.onsetThresh && frameProb[s] >= cfg.frameOnThresh * 0.8f) {
                    nOtherAttacks++;
                }
            }
        }

        // Forensic Fix #1: Separate exactClaimed vs bendClaimed!
        // Pre-seed all active voice onset pitches so stepSettledBend can NEVER step onto a pitch held by a higher-index voice!
        std::array<bool, N_SEMITONES> exactClaimed{};
        std::array<bool, N_SEMITONES> bendClaimed{};
        exactClaimed.fill(false);
        bendClaimed.fill(false);
        for (int vi = 0; vi < MAX_VOICES; ++vi) {
            if (voices[vi].active) {
                const int sInit = std::clamp(voices[vi].midiOnset - MIDI_MIN, 0, N_SEMITONES - 1);
                exactClaimed[static_cast<size_t>(sInit)] = true;
            }
        }

        // In Standard MIDI (non-MPE single-channel) bend mode, elect ONE lead pitch-bend owner (newest unlatched
        // active voice) so polyphonic chords never zipper-fight on the shared PitchBend wheel!
        int stdBendOwnerIdx = -1;
        if (bendEnabled && !mpeEnabled) {
            int newestFrame = -1;
            for (int vi = 0; vi < MAX_VOICES; ++vi) {
                if (voices[vi].active && !voices[vi].latched && voices[vi].onsetFrame >= newestFrame) {
                    newestFrame = voices[vi].onsetFrame;
                    stdBendOwnerIdx = vi;
                }
            }
        }

        const int cc74Target = std::clamp(static_cast<int>(std::lround(brightnessNorm * 127.0f)), 0, 127);

        // ------------------------------------------------------------------
        // 1. Update & release active voices
        // ------------------------------------------------------------------
        const auto pMode = effectivePressureMode();
        for (int vi = 0; vi < MAX_VOICES; ++vi) {
            auto& v = voices[vi];
            if (!v.active) continue;

            // If user muted this voice's physical string mid-note, close cleanly right away (guitar mode only)!
            if (!cfg.vocalMode && v.assignedString >= 0 && v.assignedString < 6 &&
                cfg.stringMode[static_cast<size_t>(v.assignedString)] == StringMode::Mute) {
                closeVoice(v, outEvents, evCount, maxEvents);
                continue;
            }

            // Latched voices stay sustained without jittery pitch-bend updates until Hold releases or re-triggered
            if (v.latched) continue;

            const int age = frameCounter - v.onsetFrame;
            v.peakRms = std::max(v.peakRms, curRms);
            const int sOnset = std::clamp(v.midiOnset - MIDI_MIN, 0, N_SEMITONES - 1);

            float curSupport = frameProb[sOnset];
            int sCur = sOnset;

            const bool stepBendsActive = cfg.stepSettledBend || (!bendEnabled && !cfg.vocalMode);
            if (bendEnabled || stepBendsActive) {
                float fineVal = 0.0f;
                const float fineRadius = stepBendsActive ? 1.35f : 0.85f;
                const float maxExcur = bendEnabled ? cfg.maxBendSemitones : 2.5f;
                float estMidi = refineFinePitch(fineProb, v.curMidi, fineRadius, fineVal);
                if (fineVal >= cfg.frameOffThresh * 0.85f &&
                    std::abs(estMidi - static_cast<float>(v.midiOnset)) <= maxExcur) {
                    if (age == 0) v.curMidi = estMidi;
                    else v.curMidi += cfg.bendSmoothAlpha * (estMidi - v.curMidi);
                }
                sCur = std::clamp(static_cast<int>(std::lround(v.curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1);
                curSupport = std::max({frameProb[sOnset], frameProb[sCur], fineVal});

                // Smooth melodic/vocal/fret-slide pitch-step transition (also active when BendMode::Off for Piano/Organ!):
                const float distToNewCenter = std::abs(v.curMidi - static_cast<float>(MIDI_MIN + sCur));
                const float oldFadeCap = cfg.vocalMode ? 0.25f : 0.35f;
                const float newLockMin = cfg.vocalMode ? 0.72f : 0.44f;
                if (stepBendsActive && sCur != sOnset &&
                    std::abs(v.curMidi - static_cast<float>(v.midiOnset)) >= 0.72f &&
                    distToNewCenter <= 0.36f &&
                    frameProb[sOnset] < oldFadeCap && frameProb[sCur] >= newLockMin) {
                    if (++v.bendStepCount >= cfg.stepBendHoldFrames) {
                        const int newMidi = std::clamp(MIDI_MIN + sCur, cfg.minMidiNote, cfg.maxMidiNote);
                        const int newS = newMidi - MIDI_MIN;
                        const int newEmitted = computeEmittedMidi(newMidi, v.assignedString);
                        if (newMidi != v.midiOnset && newEmitted != v.emittedMidiNote &&
                            !exactClaimed[static_cast<size_t>(newS)]) {
                            emitNoteOff(v, outEvents, evCount, maxEvents);
                            exactClaimed[static_cast<size_t>(sOnset)] = false;
                            lastClosedFrame[sOnset] = frameCounter;
                            lastDropFrame[static_cast<size_t>(sOnset)] = frameCounter;
                            v.midiOnset = newMidi;
                            v.curMidi = std::clamp(v.curMidi, static_cast<float>(newMidi) - 0.35f,
                                                   static_cast<float>(newMidi) + 0.35f);
                            v.onsetFrame = frameCounter;
                            v.onsetSec = static_cast<double>(frameCounter + 1) * HOP_SEC;
                            v.offCount = 0;
                            v.offsetHeadCount = 0;
                            v.silentCount = 0;
                            v.bendStepCount = 0;
                            v.bendUnlocked = false;
                            v.onsetArmed = false;
                            const float initRaStep = (reattackProb != nullptr) ? reattackProb[static_cast<size_t>(newS)]
                                                                               : onsetProb[static_cast<size_t>(newS)];
                            v.peakOnset = initRaStep;
                            v.minOnsetSincePeak = initRaStep;
                            v.lastPitchWheel = 8192;
                            emitNoteOn(v, cc74Target, outEvents, evCount, maxEvents);
                            exactClaimed[static_cast<size_t>(newS)] = true;
                            continue;
                        }
                    }
                } else {
                    v.bendStepCount = 0;
                }
            }

            const float curOn = onsetProb[sOnset];
            const float curRa = (reattackProb != nullptr) ? reattackProb[sOnset] : curOn;
            const float prevRa = (reattackProb != nullptr) ? prevReatt[static_cast<size_t>(sOnset)] : prevOnset[sOnset];
            if (!v.onsetArmed && curRa > v.peakOnset) {
                v.peakOnset = curRa;
                v.minOnsetSincePeak = curRa;
            } else {
                v.minOnsetSincePeak = std::min(v.minOnsetSincePeak, curRa);
            }
            const float valleyArmCeil = std::max(cfg.reattackArmThresh, 0.32f);
            const bool hitDeepValley = (curRa < cfg.reattackArmThresh);
            const bool hitRelValley = (curRa <= valleyArmCeil) && (
                (cfg.reattackValleyDelta > 0.0f && (v.peakOnset - v.minOnsetSincePeak) >= cfg.reattackValleyDelta) ||
                (cfg.reattackArmRatio > 0.0f && curRa <= v.peakOnset * cfg.reattackArmRatio));
            if (hitDeepValley || hitRelValley) {
                v.onsetArmed = true;
            }

            // Same-note re-attack detection: Dedicated Kalman Re-Attack Head (chord-strum oMem + polyphonic repick rescue)
            bool isReattack = false;
            if (reattackProb != nullptr) {
                const bool peakOk = (reattackProbNext != nullptr)
                                        ? (curRa >= reattackProbNext[sOnset])
                                        : (curRa >= prevRa);
                const bool chordStrumReattack =
                    (nOtherAttacks >= 3) &&
                    (std::max({curRa, prevRa * 0.85f, oMem[sOnset] * 0.85f}) >=
                     std::max(0.24f, cfg.reattackProbThresh - cfg.chordChangeReattackDrop)) &&
                    (frameProb[sOnset] >= cfg.frameOffThresh);
                const float effRp = cfg.reattackProbThresh + (nOtherAttacks >= 1 ? cfg.reattackProbCrossBoost : 0.0f);
                const bool stdReattack =
                    (curRa >= effRp) &&
                    peakOk &&
                    (curRa - v.minOnsetSincePeak) >= cfg.reattackValleyDelta * 0.80f &&
                    (frameProb[sOnset] >= cfg.frameOnThresh * 0.72f);
                const float rmsRatio6 = (prevMinRms6 > 1e-4f) ? (curRms / prevMinRms6) : 1.0f;
                const bool bodyRepickRescue =
                    (frameProb[sOnset] >= 0.74f) &&
                    (curOn >= 0.42f) &&
                    (curRa >= 0.29f + (nOtherAttacks >= 1 ? cfg.reattackProbCrossBoost * 0.5f : 0.0f)) &&
                    (curRa >= prevRa) &&
                    (rmsRatio6 >= 1.35f);
                isReattack =
                    v.onsetArmed &&
                    age >= cfg.reattackMinAgeFrames &&
                    curRms >= effNoiseGate &&
                    (chordStrumReattack || stdReattack || bodyRepickRescue);
            } else if (nOtherAttacks >= 3) {
                const float effReatt = std::max(0.24f, cfg.reattackThresh - cfg.chordChangeReattackDrop);
                // Full chord change (0ms-gap common tones): allow peak-hold oMem & frameOff support!
                isReattack =
                    v.onsetArmed &&
                    age >= cfg.reattackMinAgeFrames &&
                    curRms >= effNoiseGate &&
                    oMem[sOnset] >= effReatt &&
                    frameProb[sOnset] >= cfg.frameOffThresh;
            } else {
                const float effReatt = cfg.reattackThresh + (nOtherAttacks >= 1 ? cfg.crossStrReattackBoost : 0.0f);
                isReattack =
                    v.onsetArmed &&
                    age >= cfg.reattackMinAgeFrames &&
                    curRms >= effNoiseGate &&
                    curOn >= effReatt &&
                    curOn >= prevOnset[sOnset] &&
                    (curOn - v.minOnsetSincePeak) >= cfg.reattackValleyDelta * 0.80f &&
                    frameProb[sOnset] >= cfg.frameOnThresh * 0.72f;
            }

            if (isReattack) {
                const double baseEnd = static_cast<double>(frameCounter + 1) * HOP_SEC;
                double onSecR = baseEnd;
                float pullbackR = 0.0f;
                if (ageProb != nullptr || reattackProb != nullptr) {
                    const double prevOnS = (v.onsetSec > 0.0) ? v.onsetSec : (static_cast<double>(v.onsetFrame + 1) * HOP_SEC);
                    onSecR = std::max(prevOnS + 0.012, computeSubhopOnsetSec(frameCounter, sOnset, ageProb));
                    pullbackR = static_cast<float>(std::max(0.0, baseEnd - onSecR));
                }
                emitNoteOff(v, outEvents, evCount, maxEvents, pullbackR);
                lastClosedFrame[sOnset] = frameCounter;
                lastDropFrame[static_cast<size_t>(sOnset)] = frameCounter;
                lastClosedSec[static_cast<size_t>(sOnset)] = onSecR;
                float vel = computeVelocityWithNeural(sOnset, curRms, false, 0.15f, velPred);
                float fv = 0.0f;
                float estM = refineFinePitch(fineProb, static_cast<float>(v.midiOnset), 0.5f, fv);
                v.curMidi = (bendEnabled && std::abs(estM - static_cast<float>(v.midiOnset)) < 0.5f)
                                ? estM
                                : static_cast<float>(v.midiOnset);
                v.onsetFrame = frameCounter;
                v.onsetSec = onSecR;
                v.velocity = vel;
                v.offCount = 0;
                v.offsetHeadCount = 0;
                v.silentCount = 0;
                v.onsetArmed = false;
                v.peakOnset = curRa;
                v.minOnsetSincePeak = curRa;
                v.bendUnlocked = false;
                v.latched = false;
                v.peakRms = curRms;
                emitNoteOn(v, cc74Target, outEvents, evCount, maxEvents, pullbackR);
                exactClaimed[sOnset] = true;
                for (int r = 0; r < ringLen; ++r) onsetHist[r][sOnset] = 0.0f;
                continue;
            }

            const float effFrOff = (cfg.attackHoldFrames > 0 && age < cfg.attackHoldFrames)
                                       ? std::min(cfg.frameOffThresh, cfg.attackFrameOffThresh)
                                       : cfg.frameOffThresh;

            if (curRms < effReleaseGate) {
                v.silentCount++;
                v.offCount++;
                v.offsetHeadCount = 0;
            } else if (curRms < effReleaseGate * 1.25f && v.silentCount > 0) {
                v.silentCount++;
                v.offCount++;
                v.offsetHeadCount = 0;
            } else if (curSupport < effFrOff) {
                v.silentCount = 0;
                v.offCount++;
                v.offsetHeadCount = 0;
            } else {
                v.silentCount = 0;
                v.offCount = 0;
                // Dedicated v5/v10 Offset Head crisp damping/palm-mute release
                if (offsetProb != nullptr && cfg.offsetThresh > 0.0f) {
                    float offVal = std::max(offsetProb[sOnset], offsetProb[sCur]);
                    if (articProbs != nullptr && cfg.articMuteReleaseBoost > 0.0f &&
                        articProbs[static_cast<size_t>(sOnset * 4 + 3)] >= 0.48f) {
                        offVal += cfg.articMuteReleaseBoost;
                    }
                    if (offVal >= cfg.offsetThresh && frameProb[sOnset] < cfg.offsetFrameCap) {
                        v.offsetHeadCount++;
                    } else {
                        v.offsetHeadCount = 0;
                    }
                }
            }

            const bool shouldClose =
                (v.offCount >= cfg.offHoldFrames && age >= cfg.minNoteFrames) ||
                (v.offsetHeadCount >= cfg.offsetHoldFrames && age >= cfg.minNoteFrames) ||
                (v.silentCount >= cfg.silenceOffFrames);

            if (shouldClose) {
                if (cfg.sustainHold) {
                    v.latched = true;
                } else {
                    closeVoice(v, outEvents, evCount, maxEvents);
                    exactClaimed[static_cast<size_t>(sOnset)] = false;
                }
            } else {
                if (bendEnabled && (mpeEnabled || vi == stdBendOwnerIdx)) {
                    float rawBend = v.curMidi - static_cast<float>(v.midiOnset);
                    float effBend = (cfg.pitchQuantize > 0.001f)
                                        ? applyPitchQuantize(static_cast<float>(v.midiOnset), rawBend)
                                        : applyBendDeadzone(rawBend, v.bendUnlocked);
                    int pbVal = semitonesToPitchWheel(effBend);
                    if (std::abs(pbVal - v.lastPitchWheel) >= 2) {
                        pushEvent(outEvents, evCount, maxEvents,
                                  {EventType::PitchBend, v.channel, pbVal, 0});
                        v.lastPitchWheel = pbVal;
                    }
                }
                if (mpeEnabled && pMode != PressureMode::Off) {
                    int pres = 0;
                    if (pMode == PressureMode::BowSwell) {
                        // 180 ms smooth orchestral bow swell (31 hops @ 5.8 ms) scaled by sustaining RMS
                        float ramp = std::clamp(static_cast<float>(age) / 31.0f, 0.0f, 1.0f);
                        ramp = ramp * ramp * (3.0f - 2.0f * ramp);
                        float env = std::clamp(std::pow(expRms / 0.22f, 0.45f), 0.18f, 1.0f);
                        pres = std::clamp(static_cast<int>(std::lround(ramp * env * 127.0f)), 0, 127);
                    } else {
                        pres = std::clamp(static_cast<int>(std::lround(std::pow(expRms / 0.25f, 0.55f) * 127.0f)), 0, 127);
                    }
                    if (std::abs(pres - v.lastPressure) >= 3) {
                        pushEvent(outEvents, evCount, maxEvents,
                                  {EventType::ChannelPressure, v.channel, 0, pres});
                        v.lastPressure = pres;
                    }
                }
                if (mpeEnabled && cfg.emitTimbreCC74) {
                    if (std::abs(cc74Target - v.lastTimbre) >= 3) {
                        pushEvent(outEvents, evCount, maxEvents,
                                  {EventType::TimbreCC74, v.channel, 74, cc74Target});
                        v.lastTimbre = cc74Target;
                    }
                }

                // Record sharp active pitch drop/offset signal as a potential H/O or P/O source
                // (ONLY when the voice is NOT actively bending/sliding — prevents slide stepping!)
                if (std::abs(v.curMidi - static_cast<float>(v.midiOnset)) < 0.35f &&
                    ((prevFrame[static_cast<size_t>(sOnset)] - frameProb[sOnset] >= 0.25f) ||
                     (offsetProb != nullptr && offsetProb[sOnset] >= 0.35f))) {
                    lastDropFrame[static_cast<size_t>(sOnset)] = frameCounter;
                }

                exactClaimed[sOnset] = true;
                if (bendEnabled) {
                    if (sCur != sOnset) bendClaimed[sCur] = true;
                    if (std::abs(v.curMidi - static_cast<float>(v.midiOnset)) > 0.45f) {
                        for (int ds = -1; ds <= 1; ++ds) {
                            int idx = sCur + ds;
                            if (idx >= 0 && idx < N_SEMITONES && idx != sOnset) bendClaimed[idx] = true;
                        }
                    }
                }
            }
        }

        while (countActiveVoices() > maxV) {
            int wIdx = findWeakestVoice(frameProb);
            if (wIdx < 0) break;
            closeVoice(voices[wIdx], outEvents, evCount, maxEvents);
        }

        // ------------------------------------------------------------------
        // 2. Detect confirmed new note onsets (strictly noise-gated!)
        // ------------------------------------------------------------------
        if (curRms >= effNoiseGate) {
            struct Cand { float score; int semi; bool isLegato; float onsetPeak; };
            std::array<Cand, N_SEMITONES> cands{};
            int nCands = 0;

            const int sLo = std::clamp(cfg.minMidiNote - MIDI_MIN, 0, N_SEMITONES - 1);
            const int sHi = std::clamp(cfg.maxMidiNote - MIDI_MIN, 0, N_SEMITONES - 1);

            const bool recentStrum = (lastPickedStrumFrame >= 0 && (frameCounter - lastPickedStrumFrame) <= 5);
            int nStrumAnchors = 0;
            int firstStrumAnchorS = -1;
            if (cfg.chordStrumFrameDrop > 0.0f && maxV > 1 && !recentStrum) {
                for (int sChk = sLo; sChk <= sHi; ++sChk) {
                    if (!exactClaimed[sChk] && oMem[sChk] >= cfg.onsetThresh && frameProb[sChk] >= cfg.frameOnThresh) {
                        if (firstStrumAnchorS < 0) firstStrumAnchorS = sChk;
                        nStrumAnchors++;
                        if (nStrumAnchors >= 2) break;
                    }
                }
            }

            for (int s = sLo; s <= sHi; ++s) {
                if (exactClaimed[s]) {
                    frameStreak[s] = 0;
                    legatoStreak[s] = 0;
                    hopoStreak[static_cast<size_t>(s)] = 0;
                    rapidStreak[static_cast<size_t>(s)] = 0;
                    continue;
                }

                const float fVal = frameProb[s];
                // v10 "Learn My Guitar" quiet-string gain compensation (bounded, strictly above noise gate!)
                float profBoost = 0.0f;
                if (guitarProfile.calibrated && stringProbs != nullptr) {
                    const float* pStr = stringProbs + static_cast<size_t>(s * 6);
                    for (int k = 0; k < 6; ++k) {
                        profBoost += pStr[k] * guitarProfile.stringOnsetBoost[static_cast<size_t>(k)];
                    }
                    profBoost = std::clamp(profBoost, -0.02f, 0.08f);
                }
                // v10 Articulation-Aware Legato/Slide boost (catches fast electric HO/PO & slides cleanly!)
                float artBoost = 0.0f;
                if (articProbs != nullptr && cfg.articLegatoBoost > 0.0f) {
                    const float pHopoSlide = articProbs[static_cast<size_t>(s * 4 + 1)] +
                                             articProbs[static_cast<size_t>(s * 4 + 2)];
                    if (pHopoSlide >= 0.42f) {
                        artBoost = cfg.articLegatoBoost * std::clamp((pHopoSlide - 0.35f) * 1.6f, 0.0f, 1.0f);
                    }
                }
                const float oVal = std::clamp(oMem[s] + profBoost + artBoost, 0.0f, 1.0f);

                // v18 Low-bass N_BASS=4096 settle compensation (MIDI 36..42 -> -lowBassFrameDrop, ramps to 0 at MIDI 46)
                const int candMidi = MIDI_MIN + s;
                float lowDrop = 0.0f;
                if (cfg.lowBassFrameDrop > 0.0f && candMidi < 46) {
                    lowDrop = (candMidi <= 42)
                                  ? cfg.lowBassFrameDrop
                                  : (cfg.lowBassFrameDrop * static_cast<float>(46 - candMidi) * 0.25f);
                }
                const float effFrameOn = std::max(0.45f, cfg.frameOnThresh - lowDrop);

                if (fVal >= effFrameOn) frameStreak[s]++;
                else frameStreak[s] = 0;

                if (fVal >= cfg.legatoFrameThresh) legatoStreak[s]++;
                else legatoStreak[s] = 0;

                if (fVal >= cfg.legatoHopoFrameThresh) hopoStreak[static_cast<size_t>(s)]++;
                else hopoStreak[static_cast<size_t>(s)] = 0;

                if (fVal >= cfg.rapidRiseFrameThresh) rapidStreak[static_cast<size_t>(s)]++;
                else rapidStreak[static_cast<size_t>(s)] = 0;

                bool isLocalPeak = true;
                if (cfg.suppressAdjacentOnset) {
                    if (s > 0 && (frameProb[s - 1] + 0.5f * oMem[s - 1]) > (fVal + 0.5f * oVal) + 0.12f)
                        isLocalPeak = false;
                    if (s < N_SEMITONES - 1 && (frameProb[s + 1] + 0.5f * oMem[s + 1]) > (fVal + 0.5f * oVal) + 0.12f)
                        isLocalPeak = false;
                }
                if (!isLocalPeak) continue;

                const bool recentlyClosed = (frameCounter - lastClosedFrame[s]) < cfg.reopenCooldownFrames;

                // Low-bass Drop C/D (s <= 6, MIDI 36..42): N_BASS=4096 settles over ~35ms, so use 6-frame min lookback!
                const float softPrevMin = (s <= 6) ? prevFpMin6[static_cast<size_t>(s)] : prevFpMin3[static_cast<size_t>(s)];
                const bool softRiseReady =
                    (cfg.softRiseFrameThresh <= 1.0f) &&
                    (fVal >= cfg.softRiseFrameThresh) &&
                    (softPrevMin <= cfg.softRisePrevCap) &&
                    (oVal >= cfg.softRiseOnsetMin) &&
                    (frameStreak[s] >= cfg.softRiseConfirmFrames) &&
                    !recentlyClosed;

                const float curOp = onsetProb[s];
                const bool fastJointOk =
                    (cfg.fastFrameOnThresh <= 1.0f) &&
                    (curOp >= cfg.fastOnsetThresh) &&
                    (fVal >= cfg.fastFrameOnThresh) &&
                    ((curOp + fVal) >= cfg.fastJointSum) &&
                    (fVal >= prevFrame[static_cast<size_t>(s)] - 0.02f);

                const bool inStrumForS =
                    (cfg.chordStrumFrameDrop > 0.0f && maxV > 1) &&
                    (recentStrum || nStrumAnchors >= 2 || (nStrumAnchors == 1 && firstStrumAnchorS != s));
                const bool strumAssistOk =
                    inStrumForS &&
                    (oVal >= cfg.onsetThresh + 0.04f) &&
                    (fVal >= effFrameOn - cfg.chordStrumFrameDrop) &&
                    (fVal >= prevFrame[static_cast<size_t>(s)] - 0.02f);

                const bool pickedReady =
                    ((oVal >= cfg.onsetThresh) &&
                     (!bendClaimed[s] || oVal >= 0.38f) &&
                     (frameStreak[s] >= cfg.confirmFrames ||
                      fastJointOk ||
                      strumAssistOk ||
                      (frameStreak[s] >= 1 && oVal >= cfg.fastOnsetThresh && fVal >= effFrameOn + 0.04f) ||
                      (oVal >= 0.88f && fVal >= 0.82f)) &&
                     (!recentlyClosed || onsetProb[s] >= cfg.reattackThresh)) ||
                    (softRiseReady && !bendClaimed[s]);

                // Decoder v5: Same-string H/O & P/O fast-path (blocked near active bends/slides!)
                bool nearbyHopoSrc = false;
                if (cfg.legatoHopoFrameThresh <= 1.0f &&
                    hopoStreak[static_cast<size_t>(s)] >= cfg.legatoHopoConfirmFrames) {
                    bool nearActiveBend = false;
                    for (const auto& av : voices) {
                        if (av.active && !av.latched &&
                            std::abs(av.curMidi - static_cast<float>(av.midiOnset)) > 0.35f &&
                            std::abs(static_cast<float>(MIDI_MIN + s) - av.curMidi) <= 2.5f) {
                            nearActiveBend = true;
                            break;
                        }
                    }
                    if (!nearActiveBend) {
                        const int loN = std::max(0, s - cfg.legatoHopoMaxInterval);
                        const int hiN = std::min(N_SEMITONES - 1, s + cfg.legatoHopoMaxInterval);
                        for (int sn = loN; sn <= hiN; ++sn) {
                            if (sn != s && (frameCounter - lastDropFrame[static_cast<size_t>(sn)]) <= cfg.legatoHopoWindowFrames) {
                                nearbyHopoSrc = true;
                                break;
                            }
                        }
                    }
                }

                const bool rapidRiseReady =
                    (cfg.rapidRiseFrameThresh <= 1.0f) &&
                    !bendClaimed[s] &&
                    !recentlyClosed &&
                    (fVal >= cfg.rapidRiseFrameThresh) &&
                    ((fVal - prevFpMin3[static_cast<size_t>(s)]) >= cfg.rapidRiseDelta) &&
                    (oVal >= cfg.rapidRiseOnsetMin) &&
                    (rapidStreak[static_cast<size_t>(s)] >= cfg.rapidRiseConfirmFrames);

                // Bend-claimed pitches ONLY suppress unpicked legato, NEVER fresh picked onsets!
                const bool legatoReady =
                    !bendClaimed[s] && !recentlyClosed &&
                    (legatoStreak[s] >= cfg.legatoConfirmFrames ||
                     (nearbyHopoSrc && oVal >= cfg.legatoHopoOnsetThresh) ||
                     rapidRiseReady);

                if (pickedReady) {
                    cands[nCands++] = {0.55f * oVal + 0.45f * fVal, s, false, oVal};
                } else if (legatoReady) {
                    cands[nCands++] = {fVal * 0.85f, s, true, oVal};
                }
            }

            std::sort(cands.begin(), cands.begin() + nCands,
                      [](const Cand& a, const Cand& b) { return a.score > b.score; });

            // Smart Chord Auto-Latch (40ms / 7-hop rolling human strum window):
            // Accumulates distinct fresh picked notes across a natural guitar strum while old latched
            // chord voices exist; once >=3 distinct picked notes land within 7 hops, cleanly swaps out
            // previously latched voices (age > 8 hops) so chord progressions never turn into mud!
            if (cfg.sustainHold) {
                bool hasOldLatched = false;
                for (const auto& v : voices) {
                    if (v.active && v.latched && (frameCounter - v.onsetFrame) > 8) {
                        hasOldLatched = true;
                        break;
                    }
                }
                if (hasOldLatched) {
                    for (int ci = 0; ci < nCands; ++ci) {
                        if (!cands[ci].isLegato) {
                            strumWindowPickedFrame[static_cast<size_t>(cands[ci].semi)] = frameCounter;
                        }
                    }
                    int distinctStrumNotes = 0;
                    for (int s = 0; s < N_SEMITONES; ++s) {
                        if ((frameCounter - strumWindowPickedFrame[static_cast<size_t>(s)]) <= 7) {
                            distinctStrumNotes++;
                        }
                    }
                    if (distinctStrumNotes >= 3) {
                        for (auto& v : voices) {
                            if (v.active && v.latched && (frameCounter - v.onsetFrame) > 8) {
                                closeVoice(v, outEvents, evCount, maxEvents);
                            }
                        }
                        strumWindowPickedFrame.fill(-1000);
                    }
                } else {
                    strumWindowPickedFrame.fill(-1000);
                }
            }

            std::array<bool, N_SEMITONES> picked{};
            picked.fill(false);
            std::array<bool, N_SEMITONES> activeOrPicked{};
            activeOrPicked.fill(false);
            std::array<int, N_SEMITONES> activeOnsetFrame{};
            activeOnsetFrame.fill(-1);
            int activeOrPickedCount = 0;
            for (const auto& v : voices) {
                if (v.active && !v.latched) {
                    int s = std::clamp(v.midiOnset - MIDI_MIN, 0, N_SEMITONES - 1);
                    if (!activeOrPicked[s]) {
                        activeOrPicked[s] = true;
                        activeOrPickedCount++;
                    }
                    activeOnsetFrame[static_cast<size_t>(s)] = v.onsetFrame;
                }
            }

            const bool useHexNeural = (cfg.hexMode && stringProbs != nullptr && maxV > 1);
            std::array<Cand, MAX_VOICES> acceptedBatch{};
            int nAccepted = 0;

            for (int ci = 0; ci < nCands; ++ci) {
                const auto& c = cands[ci];
                // Decoder v6: Exempt fresh picked adjacent chord voicings (jazz minor-2nds) when strong
                if (cfg.suppressAdjacentOnset) {
                    bool adjPicked = (c.semi > 0 && picked[c.semi - 1]) ||
                                     (c.semi + 1 < N_SEMITONES && picked[c.semi + 1]);
                    bool adjStrongChord = (!c.isLegato) && (c.onsetPeak >= cfg.onsetThresh) &&
                                          (frameProb[c.semi] >= cfg.frameOnThresh + 0.08f);
                    if (adjPicked && c.score < 0.72f && !adjStrongChord) continue;
                }

                // Decoder v7.1: Global -12 sub-octave confirm guard (with low-bass chord exemption!) + solo/dyad +12/+19 guard
                if (cfg.octaveConfirmFrames > 1) {
                    const bool isSubOct = (c.semi + 12 < N_SEMITONES) && activeOrPicked[static_cast<size_t>(c.semi + 12)];
                    const bool isUpOct = ((c.semi - 12 >= 0) && activeOrPicked[static_cast<size_t>(c.semi - 12)]) ||
                                         ((c.semi - 19 >= 0) && activeOrPicked[static_cast<size_t>(c.semi - 19)]);
                    // Do NOT delay genuine picked low bass strings (MIDI 36..50, s<=14) on 6-note chords when op>=0.36!
                    const float effSubBypass = (c.semi <= 14 && activeOrPickedCount >= 3) ? 0.36f : cfg.subOctOpBypass;
                    if (isSubOct && frameStreak[c.semi] < cfg.octaveConfirmFrames && onsetProb[c.semi] < effSubBypass) {
                        continue;
                    }
                    if (isUpOct && activeOrPickedCount <= 2 && frameStreak[c.semi] < cfg.octaveConfirmFrames &&
                        onsetProb[c.semi] < cfg.octaveConfirmOpBypass) {
                        continue;
                    }
                }

                // Decoder v6/v7: 6-String Chord-Safe Harmonic Ghost Filter + Causal Strum-Delay & True Octave-Dyad Exemption
                if (!cfg.vocalMode && cfg.harmonicGhostMargin > 0.0f) {
                    bool isWeakGhost = false;
                    static constexpr int kHarmIvs[2] = {12, 19};
                    for (int harmIv : kHarmIvs) {
                        int fund = c.semi - harmIv;
                        if (fund >= 0 && activeOrPicked[fund]) {
                            // Exempt genuine simultaneously-plucked octave [p, p+12] & twelfth [p, p+19] dyads with strong independent neural frame+onset!
                            if (!c.isLegato &&
                                ((harmIv == 12 && frameProb[c.semi] >= 0.80f && c.onsetPeak >= 0.30f) ||
                                 (harmIv == 19 && frameProb[c.semi] >= 0.84f && c.onsetPeak >= 0.34f))) {
                                continue;
                            }
                            if (!c.isLegato && activeOnsetFrame[static_cast<size_t>(fund)] >= 0 &&
                                frameCounter >= activeOnsetFrame[static_cast<size_t>(fund)] + 2 &&
                                oMem[c.semi] >= cfg.onsetThresh * 0.75f) {
                                continue;
                            }
                            const float effOpCap = (activeOrPickedCount >= 3) ? 0.22f : cfg.harmonicGhostOpCap;
                            float fundStr = std::max(frameProb[fund], onsetProb[fund]);
                            if (c.score < fundStr - cfg.harmonicGhostMargin &&
                                (c.isLegato || c.onsetPeak < effOpCap)) {
                                isWeakGhost = true;
                                break;
                            }
                        }
                    }
                    if (isWeakGhost) continue;
                }

                // Virtual Hexaphonic Safe Same-String Auto-Steal (matches ml/decoder.py Decoder v7!)
                if (useHexNeural && !c.isLegato) {
                    const float* pStr = stringProbs + static_cast<size_t>(c.semi * 6);
                    int topK = 0;
                    float topP = pStr[0];
                    for (int k = 1; k < 6; ++k) {
                        if (pStr[k] > topP) { topP = pStr[k]; topK = k; }
                    }
                    if (topP >= cfg.hexStealProb) {
                        std::array<bool, 6> usedStr{};
                        for (const auto& vv : voices) {
                            if (vv.active && !vv.latched && vv.assignedString >= 0 && vv.assignedString < 6) {
                                usedStr[static_cast<size_t>(vv.assignedString)] = true;
                            }
                        }
                        bool hasAltFree = false;
                        for (int k = 0; k < 6; ++k) {
                            if (!usedStr[static_cast<size_t>(k)] && pStr[k] >= cfg.hexAltFreeProb) {
                                hasAltFree = true;
                                break;
                            }
                        }
                        if (usedStr[static_cast<size_t>(topK)] && !hasAltFree) {
                            for (int vi = 0; vi < MAX_VOICES; ++vi) {
                                auto& vv = voices[static_cast<size_t>(vi)];
                                if (vv.active && !vv.latched && vv.assignedString == topK) {
                                    const int vAge = frameCounter - vv.onsetFrame;
                                    int vs = std::clamp(static_cast<int>(std::lround(vv.curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1);
                                    bool vDecaying =
                                        (vv.offCount > 0 || vv.offsetHeadCount > 0 ||
                                         frameProb[vs] < prevFrame[static_cast<size_t>(vs)] - 0.03f ||
                                         (offsetProb != nullptr && offsetProb[vs] >= 0.30f));
                                    bool vGlitch =
                                        (vAge < 3) && (topP >= 0.75f) &&
                                        (vDecaying || frameProb[vs] < frameProb[c.semi] - 0.10f);
                                    if (vGlitch || (vAge >= 3 && (vDecaying || (topP >= cfg.hexForceStealProb && vAge >= cfg.hexForceStealMinAge)))) {
                                        int stolenS = vv.midiOnset - MIDI_MIN;
                                        if (stolenS >= 0 && stolenS < N_SEMITONES) {
                                            if (activeOrPicked[static_cast<size_t>(stolenS)]) {
                                                activeOrPicked[static_cast<size_t>(stolenS)] = false;
                                                activeOrPickedCount = std::max(0, activeOrPickedCount - 1);
                                            }
                                            activeOnsetFrame[static_cast<size_t>(stolenS)] = -1;
                                        }
                                        closeVoice(vv, outEvents, evCount, maxEvents);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }

                const int midiNote = MIDI_MIN + c.semi;
                // Check user string-mute BEFORE stealing any active voice (both non-hex and neural-hex paths!)
                if (useHexNeural) {
                    const float* pStr = stringProbs + static_cast<size_t>(c.semi * 6);
                    int topK = 0;
                    for (int k = 1; k < 6; ++k) if (pStr[k] > pStr[topK]) topK = k;
                    if (cfg.stringMode[static_cast<size_t>(topK)] == StringMode::Mute) {
                        continue;
                    }
                } else {
                    const int preStr = choosePhysicalString(midiNote, c.semi, stringProbs);
                    if (preStr >= 0 && preStr < 6 && cfg.stringMode[static_cast<size_t>(preStr)] == StringMode::Mute) {
                        continue;
                    }
                }

                // Close any latched voice holding this exact pitch before capacity check
                for (int vi = 0; vi < MAX_VOICES; ++vi) {
                    if (voices[vi].active && voices[vi].latched && voices[vi].midiOnset == midiNote) {
                        closeVoice(voices[vi], outEvents, evCount, maxEvents);
                        break;
                    }
                }

                if (countActiveVoices() + nAccepted >= maxV) {
                    // Decoder v7: Enhanced 0ms-Gap Back-to-Back Chord Swap Voice-Stealing!
                    int wIdx = -1;
                    float stealMargin = 0.16f;
                    int oldestLatchedIdx = -1;
                    int oldestLatchedFrame = 2147483647;
                    for (int vi = 0; vi < MAX_VOICES; ++vi) {
                        if (voices[vi].active && voices[vi].latched && voices[vi].onsetFrame < oldestLatchedFrame) {
                            oldestLatchedFrame = voices[vi].onsetFrame;
                            oldestLatchedIdx = vi;
                        }
                    }
                    if (oldestLatchedIdx >= 0) {
                        wIdx = oldestLatchedIdx;
                    } else if (maxV > 1 && !c.isLegato) {
                        float minDecProb = 2.0f;
                        for (int vi = 0; vi < MAX_VOICES; ++vi) {
                            if (!voices[vi].active) continue;
                            int vs = std::clamp(static_cast<int>(std::lround(voices[vi].curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1);
                            const int vAge = frameCounter - voices[vi].onsetFrame;
                            const bool isDecaying =
                                (voices[vi].offCount > 0 || voices[vi].offsetHeadCount > 0 ||
                                 frameProb[vs] < cfg.frameOffThresh ||
                                 (vAge >= cfg.swapStealMinAge &&
                                  (frameProb[vs] < prevFrame[static_cast<size_t>(vs)] - 0.04f ||
                                   (offsetProb != nullptr && offsetProb[vs] >= 0.35f))));
                            if (isDecaying && frameProb[vs] < minDecProb) {
                                minDecProb = frameProb[vs];
                                wIdx = vi;
                            }
                        }
                        if (wIdx >= 0) {
                            stealMargin = cfg.swapStealMargin;
                        } else {
                            wIdx = findWeakestVoice(frameProb);
                        }
                    } else {
                        wIdx = findWeakestVoice(frameProb);
                    }
                    if (wIdx < 0) break;
                    int ws = std::clamp(static_cast<int>(std::lround(voices[wIdx].curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1);
                    const int wAge = frameCounter - voices[wIdx].onsetFrame;
                    bool monoCanSteal = false;
                    if (cfg.vocalMode) {
                        monoCanSteal = (!c.isLegato || c.score > frameProb[ws] + 0.10f);
                    } else if (wAge < 4) {
                        // Prevent 1-hop (5.8ms) ping-pong chatter between adjacent frets in Mono Lead mode!
                        monoCanSteal = (frameProb[ws] < cfg.frameOffThresh) ||
                                       (!c.isLegato && c.score > frameProb[ws] + 0.08f && c.onsetPeak >= 0.48f);
                    } else {
                        monoCanSteal = !c.isLegato
                                           ? (c.score > frameProb[ws] || voices[wIdx].offCount > 0 || c.onsetPeak >= 0.52f || frameProb[ws] < cfg.frameOnThresh)
                                           : (c.score > frameProb[ws] + 0.10f);
                    }
                    bool canSteal = voices[wIdx].latched ||
                                    ((maxV == 1)
                                         ? monoCanSteal
                                         : (c.score > frameProb[ws] + stealMargin));
                    if (!canSteal) continue;

                    int stolenS = voices[wIdx].midiOnset - MIDI_MIN;
                    if (stolenS >= 0 && stolenS < N_SEMITONES) {
                        if (activeOrPicked[static_cast<size_t>(stolenS)]) {
                            activeOrPicked[static_cast<size_t>(stolenS)] = false;
                            activeOrPickedCount = std::max(0, activeOrPickedCount - 1);
                        }
                        activeOnsetFrame[static_cast<size_t>(stolenS)] = -1;
                    }
                    closeVoice(voices[wIdx], outEvents, evCount, maxEvents);
                }

                if (nAccepted < MAX_VOICES) {
                    acceptedBatch[static_cast<size_t>(nAccepted++)] = c;
                    picked[c.semi] = true;
                    if (!c.isLegato) lastPickedStrumFrame = frameCounter;
                    if (!activeOrPicked[c.semi]) {
                        activeOrPicked[c.semi] = true;
                        activeOrPickedCount++;
                    }
                }
            }

            // Optimal 1-Note-Per-Physical-String Bipartite Assignment + Causal Hand-Position & Chord-Span Prior!
            silentHandFrames = 0;
            if (nAccepted > 0) {
                const float effHandPrior = cfg.hexHandPrior * (cfg.hmmHand ? 1.0f : (cfg.adaptiveHand ? handConf : 1.0f));
                const double* activeBelief = cfg.hmmHand ? handBelief.data() : nullptr;
                std::array<int, MAX_VOICES> assignedStrings{-1, -1, -1, -1, -1, -1};
                if (useHexNeural) {
                    std::array<bool, 6> usedStr{};
                    int activeMinFret = 99;
                    int activeMaxFret = -1;
                    for (const auto& vv : voices) {
                        if (vv.active && vv.assignedString >= 0 && vv.assignedString < 6) {
                            usedStr[static_cast<size_t>(vv.assignedString)] = true;
                            const int fr = vv.midiOnset - cfg.tuningOpenMidi[static_cast<size_t>(vv.assignedString)];
                            if (fr > 0) {
                                activeMinFret = std::min(activeMinFret, fr);
                                activeMaxFret = std::max(activeMaxFret, fr);
                            }
                        }
                    }
                    std::array<int, 6> freeStr{};
                    int nFree = 0;
                    for (int k = 0; k < 6; ++k) {
                        if (!usedStr[static_cast<size_t>(k)] &&
                            cfg.stringMode[static_cast<size_t>(k)] != StringMode::Mute) {
                            freeStr[static_cast<size_t>(nFree++)] = k;
                        }
                    }
                    optimalHexAssign(acceptedBatch.data(), nAccepted, stringProbs, freeStr.data(), nFree,
                                     cfg.tuningOpenMidi.data(), handFret, effHandPrior, cfg.hexChordSpanPen,
                                     activeMinFret, activeMaxFret, cfg.openHighPenMult, activeBelief,
                                     guitarProfile.calibrated ? &guitarProfile : nullptr, rawTimbre53x4,
                                     assignedStrings.data());
                } else if (stringProbs != nullptr) {
                    std::array<int, 6> unmutedStr{};
                    int nUnmuted = 0;
                    for (int k = 0; k < 6; ++k) {
                        if (cfg.stringMode[static_cast<size_t>(k)] != StringMode::Mute) {
                            unmutedStr[static_cast<size_t>(nUnmuted++)] = k;
                        }
                    }
                    for (int ai = 0; ai < nAccepted; ++ai) {
                        int oneAssign = -1;
                        optimalHexAssign(&acceptedBatch[static_cast<size_t>(ai)], 1, stringProbs,
                                         unmutedStr.data(), nUnmuted, cfg.tuningOpenMidi.data(),
                                         handFret, effHandPrior, 0.0f, 99, -1, cfg.openHighPenMult, activeBelief,
                                         guitarProfile.calibrated ? &guitarProfile : nullptr, rawTimbre53x4,
                                         &oneAssign);
                        assignedStrings[static_cast<size_t>(ai)] = oneAssign;
                    }
                }

                for (int ai = 0; ai < nAccepted; ++ai) {
                    const auto& c = acceptedBatch[static_cast<size_t>(ai)];
                    const int midiNote = MIDI_MIN + c.semi;
                    int physStr = assignedStrings[static_cast<size_t>(ai)];
                    if (physStr < 0) {
                        physStr = choosePhysicalString(midiNote, c.semi, stringProbs);
                    }
                    if (physStr >= 0 && physStr < 6 &&
                        cfg.stringMode[static_cast<size_t>(physStr)] == StringMode::Mute) {
                        continue;
                    }
                    if (physStr >= 0 && physStr < 6) {
                        const int fr = midiNote - cfg.tuningOpenMidi[static_cast<size_t>(physStr)];
                        if (cfg.hmmHand) {
                            if (fr >= 0 && fr <= 24) {
                                const float pConf = (stringProbs != nullptr)
                                    ? stringProbs[static_cast<size_t>(c.semi * 6 + physStr)] : 0.5f;
                                updateHandBelief(fr, pConf);
                            }
                        } else if (cfg.adaptiveHand) {
                            if (fr > 0) {
                                const float pConf = (stringProbs != nullptr)
                                    ? stringProbs[static_cast<size_t>(c.semi * 6 + physStr)] : 0.5f;
                                if (handConf < 0.25f) {
                                    handFret = static_cast<float>(fr);
                                    handConf = 0.55f + 0.35f * pConf;
                                } else {
                                    const float alpha = 0.22f + 0.35f * pConf;
                                    handFret = (1.0f - alpha) * handFret + alpha * static_cast<float>(fr);
                                    handConf = std::min(1.0f, handConf + 0.20f);
                                }
                            } else if (fr == 0 && handConf < 0.25f) {
                                handFret = 2.0f;
                                handConf = 0.35f;
                            }
                        } else if (fr > 0) {
                            handFret = 0.72f * handFret + 0.28f * static_cast<float>(fr);
                        }
                    }

                    int slot = -1;
                    // In explicit Hex MPE mode (or neural hex mode), enforce 1 voice per physical string AND
                    // prevent MPE channel collisions if hexStringMpe was toggled ON mid-chord!
                    if (cfg.hexStringMpe && mpeEnabled && physStr >= 0) {
                        const int targetCh = 2 + physStr;
                        for (int vi = 0; vi < MAX_VOICES; ++vi) {
                            if (voices[vi].active &&
                                (voices[vi].assignedString == physStr || voices[vi].channel == targetCh)) {
                                closeVoice(voices[vi], outEvents, evCount, maxEvents);
                                if (slot < 0) slot = vi;
                            }
                        }
                    }
                    if (slot < 0) slot = findFreeVoiceSlot();
                    if (slot < 0) continue;

                    frameStreak[c.semi] = 0;
                    legatoStreak[c.semi] = 0;
                    hopoStreak[static_cast<size_t>(c.semi)] = 0;
                    rapidStreak[static_cast<size_t>(c.semi)] = 0;
                    if (!c.isLegato) {
                        for (int r = 0; r < ringLen; ++r) onsetHist[r][c.semi] = 0.0f;
                    }

                    const float attackRms = std::max(curRms, prevRms);
                    const float vel = computeVelocityWithNeural(c.semi, attackRms, c.isLegato, 0.12f, velPred);
                    float fv = 0.0f;
                    float estM = refineFinePitch(fineProb, static_cast<float>(midiNote), 0.5f, fv);
                    float initM = (bendEnabled && std::abs(estM - static_cast<float>(midiNote)) < 0.45f)
                                      ? estM
                                      : static_cast<float>(midiNote);

                    const double baseEnd = static_cast<double>(frameCounter + 1) * HOP_SEC;
                    const double onSecN = (ageProb != nullptr) ? computeSubhopOnsetSec(frameCounter, c.semi, ageProb) : baseEnd;
                    const float pullbackN = static_cast<float>(std::max(0.0, baseEnd - onSecN));
                    const float initRa = (reattackProb != nullptr) ? reattackProb[c.semi] : onsetProb[c.semi];

                    auto& v = voices[static_cast<size_t>(slot)];
                    v = Voice{};
                    v.active = true;
                    v.midiOnset = midiNote;
                    v.curMidi = initM;
                    v.onsetFrame = frameCounter;
                    v.onsetSec = onSecN;
                    v.velocity = vel;
                    v.assignedString = physStr;
                    v.articulation = 0;
                    if (articProbs != nullptr) {
                        const float* ap = articProbs + static_cast<size_t>(c.semi * 4);
                        int bestA = 0;
                        float bestP = ap[0];
                        for (int k = 1; k < 4; ++k) {
                            if (ap[k] > bestP) { bestP = ap[k]; bestA = k; }
                        }
                        if (bestA > 0 && bestP >= 0.42f) v.articulation = static_cast<uint8_t>(bestA);
                    }
                    v.channel = (cfg.hexStringMpe && mpeEnabled && physStr >= 0)
                                    ? (2 + physStr)
                                    : allocChannel();
                    v.peakRms = curRms;
                    v.peakOnset = initRa;
                    v.minOnsetSincePeak = initRa;
                    emitNoteOn(v, cc74Target, outEvents, evCount, maxEvents, pullbackN);
                }
            }
        } else {
            lastPickedStrumFrame = -1000;
            frameStreak.fill(0);
            legatoStreak.fill(0);
            hopoStreak.fill(0);
            rapidStreak.fill(0);
            for (auto& row : onsetHist) row.fill(0.0f);
            if (countActiveVoices() == 0) {
                silentHandFrames++;
                if (cfg.hmmHand) {
                    if (silentHandFrames > 250) {
                        constexpr double kUnif = 0.008 / static_cast<double>(N_HAND_ZONES);
                        for (int z = 0; z < N_HAND_ZONES; ++z) {
                            handBelief[static_cast<size_t>(z)] = 0.992 * handBelief[static_cast<size_t>(z)] + kUnif;
                        }
                    }
                } else if (cfg.adaptiveHand) {
                    if (silentHandFrames > 250) {
                        handConf = std::max(0.0f, handConf * 0.992f);
                    }
                } else if (silentHandFrames > 250) {
                    handFret = 0.99f * handFret + 0.01f * 3.0f;
                }
            } else {
                silentHandFrames = 0;
            }
        }

        // Piano-Hand BASS OCT Sub-Octave Anchor (tracks lowest active voice -12 st on MPE Ch 8)
        updateBassOctaveVoice(cc74Target, outEvents, evCount, maxEvents);

        for (int s = 0; s < N_SEMITONES; ++s) {
            fpHist3[static_cast<size_t>(frameCounter % 3)][static_cast<size_t>(s)] = frameProb[s];
            fpHist6[static_cast<size_t>(frameCounter % 6)][static_cast<size_t>(s)] = frameProb[s];
            prevOnset[s] = onsetProb[s];
            if (reattackProb != nullptr) prevReatt[static_cast<size_t>(s)] = reattackProb[s];
            prevFrame[static_cast<size_t>(s)] = frameProb[s];
        }
        prevRms = curRms;
        rmsHist6[static_cast<size_t>(frameCounter % 6)] = curRms;
        frameCounter++;

        // Guarantee monotonic non-decreasing sub-hop timestamps across ALL events emitted in this hop:
        // walking backwards ensures any NoteOff / PitchBend(8192) emitted BEFORE a pulled-back NoteOn
        // inherits pullbackSec >= the NoteOn's pullbackSec (0 timestamp inversions, MaxPoly <= 6 strict!).
        float suffixMaxPullback = 0.0f;
        for (int e = evCount - 1; e >= 0; --e) {
            auto& ev = outEvents[e];
            if (ev.pullbackSec > suffixMaxPullback) {
                suffixMaxPullback = ev.pullbackSec;
            } else if (ev.pullbackSec < suffixMaxPullback) {
                ev.pullbackSec = suffixMaxPullback;
            }
        }
        return evCount;
    }

    /** Thread-safe snapshot helper for UI display. */
    std::array<ActiveVoiceSnapshot, MAX_VOICES> getActiveSnapshot() const {
        std::array<ActiveVoiceSnapshot, MAX_VOICES> out{};
        for (int i = 0; i < MAX_VOICES; ++i) {
            const auto& v = voices[i];
            out[i].active = v.active;
            out[i].midiNote = v.midiOnset;
            out[i].emittedMidiNote = v.emittedMidiNote;
            const float rawB = v.curMidi - static_cast<float>(v.midiOnset);
            out[i].bendSemitones = (cfg.pitchQuantize > 0.001f)
                                       ? applyPitchQuantize(static_cast<float>(v.midiOnset), rawB)
                                       : rawB;
            out[i].continuousMidi = static_cast<float>(v.midiOnset) + out[i].bendSemitones;
            out[i].velocity = v.velocity;
            out[i].channel = v.channel;
            out[i].latched = v.latched;
            out[i].stringIndex = v.assignedString;
            out[i].articulation = v.articulation;
        }
        return out;
    }

    BassOctaveSnapshot getBassOctaveSnapshot() const {
        return {bassVoice.active, bassVoice.emittedMidiNote, bassVoice.channel};
    }

    static float refineFinePitch(const float* fineRow, float centerMidi, float searchSemi, float& peakValOut) {
        const float cBin = (centerMidi - static_cast<float>(MIDI_MIN)) * static_cast<float>(BINS_PER_SEMI) + 1.0f;
        const int rBins = static_cast<int>(std::lround(searchSemi * static_cast<float>(BINS_PER_SEMI)));
        const int lo = std::max(0, static_cast<int>(std::floor(cBin)) - rBins);
        const int hi = std::min(N_BINS - 1, static_cast<int>(std::ceil(cBin)) + rBins);
        if (lo > hi) {
            peakValOut = 0.0f;
            return centerMidi;
        }

        int bestB = lo;
        float bestV = fineRow[lo];
        for (int b = lo + 1; b <= hi; ++b) {
            if (fineRow[b] > bestV) {
                bestV = fineRow[b];
                bestB = b;
            }
        }
        peakValOut = bestV;

        float delta = 0.0f;
        if (bestB > 0 && bestB < N_BINS - 1) {
            float y0 = fineRow[bestB - 1];
            float y1 = fineRow[bestB];
            float y2 = fineRow[bestB + 1];
            float denom = y0 - 2.0f * y1 + y2;
            if (std::abs(denom) > 1e-7f && y1 >= y0 && y1 >= y2) {
                delta = std::clamp(0.5f * (y0 - y2) / denom, -0.5f, 0.5f);
            }
        }
        return static_cast<float>(MIDI_MIN) + (static_cast<float>(bestB) + delta - 1.0f) / static_cast<float>(BINS_PER_SEMI);
    }

private:
    struct Voice {
        bool active{false};
        int midiOnset{60};
        int emittedMidiNote{60};
        float curMidi{60.0f};
        int onsetFrame{0};
        double onsetSec{0.0};
        float velocity{0.8f};
        int channel{2};
        int assignedString{-1};
        int offCount{0};
        int offsetHeadCount{0};
        int silentCount{0};
        bool onsetArmed{false};
        float peakOnset{0.0f};
        float minOnsetSincePeak{1.0f};
        bool bendUnlocked{false};
        bool latched{false};
        float peakRms{0.0f};
        int lastPitchWheel{8192};
        int lastPressure{0};
        int lastTimbre{64};
        int bendStepCount{0};
        uint8_t articulation{0};
    };

    struct BassVoice {
        bool active{false};
        int sourceVoiceSlot{-1};
        int sourceOnsetFrame{-1};
        int emittedMidiNote{0};
        int channel{8};
        int lastPitchWheel{8192};
        int lastPressure{0};
        int lastTimbre{64};
        int bendStepCount{0};
        uint8_t articulation{0};
    };

    PressureMode effectivePressureMode() const {
        if (cfg.pressureMode != PressureMode::Off) return cfg.pressureMode;
        return cfg.emitPressure ? PressureMode::Dynamics : PressureMode::Off;
    }

    int quantizeMidiToScale(int rawMidi) const {
        if (cfg.scaleType == ScaleType::Off) return std::clamp(rawMidi, 0, 127);
        // 12-bit pitch class masks relative to scaleRoot (bit p = pitch class p active)
        static constexpr uint16_t kMasks[8] = {
            0x0FFF,  // Off (Chromatic)
            0x0AB5,  // Major:      0,2,4,5,7,9,11
            0x05AD,  // Minor:      0,2,3,5,7,8,10
            0x0295,  // PentMaj:    0,2,4,7,9
            0x04A9,  // PentMin:    0,3,5,7,10
            0x04E9,  // Blues:      0,3,5,6,7,10
            0x06AD,  // Dorian:     0,2,3,5,7,9,10
            0x06B5,  // Mixolydian: 0,2,4,5,7,9,10
        };
        const int st = std::clamp(static_cast<int>(cfg.scaleType), 0, 7);
        const uint16_t mask = kMasks[st];
        const int root = ((cfg.scaleRoot % 12) + 12) % 12;
        const int pc = (((rawMidi - root) % 12) + 12) % 12;
        if ((mask >> pc) & 1u) return std::clamp(rawMidi, 0, 127);
        // Nearest in-scale semitone (prefer downward resolution on equal distance)
        for (int d = 1; d <= 6; ++d) {
            int pcDn = (pc - d + 12) % 12;
            if ((mask >> pcDn) & 1u) return std::clamp(rawMidi - d, 0, 127);
            int pcUp = (pc + d) % 12;
            if ((mask >> pcUp) & 1u) return std::clamp(rawMidi + d, 0, 127);
        }
        return std::clamp(rawMidi, 0, 127);
    }

    int choosePhysicalString(int midiNote, int semiIdx, const float* stringProbs) const {
        std::array<bool, 6> occupied{};
        occupied.fill(false);
        for (const auto& v : voices) {
            if (v.active && !v.latched && v.assignedString >= 0 && v.assignedString < 6) {
                occupied[static_cast<size_t>(v.assignedString)] = true;
            }
        }

        if (stringProbs != nullptr && semiIdx >= 0 && semiIdx < N_SEMITONES) {
            const float* probs = stringProbs + semiIdx * 6;
            int bestFree = -1;
            float bestFreeP = -1.0f;
            int bestAny = -1;
            float bestAnyP = -1.0f;
            for (int s = 0; s < 6; ++s) {
                const int fret = midiNote - cfg.tuningOpenMidi[static_cast<size_t>(s)];
                const bool reachable = (s == 0) ? (midiNote >= 36 && fret <= 24) : (fret >= 0 && fret <= 24);
                if (!reachable) continue;
                const float p = probs[s];
                if (p > bestAnyP) { bestAnyP = p; bestAny = s; }
                if (!occupied[static_cast<size_t>(s)] && p > bestFreeP) { bestFreeP = p; bestFree = s; }
            }
            // Safe 6-chord protection (#148): only steal an occupied string if neural P >= 0.72 AND no free string >= 0.22!
            if (bestFree >= 0 && (bestFreeP >= 0.22f || bestAnyP < 0.72f)) return bestFree;
            if (bestAny >= 0) return bestAny;
        }

        // Ergonomic guitar-physics fallback (prefers unoccupied valid strings with lowest comfortable fret)
        int bestFree = -1, bestFreeCost = 100000;
        int bestAny = -1, bestAnyCost = 100000;
        for (int s = 0; s < 6; ++s) {
            const int fret = midiNote - cfg.tuningOpenMidi[static_cast<size_t>(s)];
            if (fret < 0 || fret > 24) continue;
            const int cost = (fret == 0) ? 0 : (fret + (fret > 12 ? 6 : 0));
            if (cost < bestAnyCost) { bestAnyCost = cost; bestAny = s; }
            if (!occupied[static_cast<size_t>(s)] && cost < bestFreeCost) {
                bestFreeCost = cost;
                bestFree = s;
            }
        }
        if (bestFree >= 0) return bestFree;
        if (bestAny >= 0) return bestAny;
        return (midiNote < cfg.tuningOpenMidi[1]) ? 0 : 5;
    }

    static constexpr int N_HAND_ZONES = 15;

    static float hmmHandScore(int fret, const double* belief, float openHighPenMult) {
        double pMarg = 0.0;
        if (fret > 0) {
            const double ff = static_cast<double>(fret);
            for (int z = 0; z < N_HAND_ZONES; ++z) {
                const double d = std::max(0.0, std::abs(ff - (static_cast<double>(z) + 1.5)) - 1.5);
                pMarg += belief[z] * std::exp(-d / 2.2);
            }
        } else {
            const double mult = static_cast<double>(openHighPenMult);
            for (int z = 0; z < N_HAND_ZONES; ++z) {
                const double dOpen = std::max(0.0, static_cast<double>(z) - 4.0) * mult;
                pMarg += belief[z] * std::exp(-dOpen / 2.2);
            }
        }
        return static_cast<float>(std::log(pMarg + 1e-6));
    }

    void updateHandBelief(int fret, float pConf) {
        std::array<double, N_HAND_ZONES> pred{};
        constexpr double kJump = 0.08 / static_cast<double>(N_HAND_ZONES);
        for (int z = 0; z < N_HAND_ZONES; ++z) {
            double acc = 0.0;
            for (int zp = 0; zp < N_HAND_ZONES; ++zp) {
                acc += handTransK[static_cast<size_t>(z)][static_cast<size_t>(zp)] * handBelief[static_cast<size_t>(zp)];
            }
            pred[static_cast<size_t>(z)] = 0.92 * acc + kJump;
        }
        const double sharp = 0.35 + 0.65 * static_cast<double>(std::clamp(pConf, 0.0f, 1.0f));
        double sum = 0.0;
        if (fret > 0) {
            const double ff = static_cast<double>(fret);
            for (int z = 0; z < N_HAND_ZONES; ++z) {
                const double d = std::max(0.0, std::abs(ff - (static_cast<double>(z) + 1.5)) - 1.5);
                const double v = pred[static_cast<size_t>(z)] * std::exp(-sharp * d / 1.5);
                handBelief[static_cast<size_t>(z)] = v;
                sum += v;
            }
        } else {
            for (int z = 0; z < N_HAND_ZONES; ++z) {
                const double lik = (z <= 4) ? 1.0 : std::exp(-0.35 * sharp * static_cast<double>(z - 4));
                const double v = pred[static_cast<size_t>(z)] * lik;
                handBelief[static_cast<size_t>(z)] = v;
                sum += v;
            }
        }
        if (sum > 1e-12) {
            const double inv = 1.0 / sum;
            for (int z = 0; z < N_HAND_ZONES; ++z) handBelief[static_cast<size_t>(z)] *= inv;
        } else {
            handBelief.fill(1.0 / static_cast<double>(N_HAND_ZONES));
        }
    }

    // Exact zero-allocation <=6! branch-and-bound maximum-likelihood bipartite physical string assignment
    // combining neural log-likelihood + causal left-hand fretboard prior (EMA or 15-zone HMM) + <=4-fret chord span physics!
    template <typename CandT>
    static void optimalHexAssign(const CandT* cands, int nC, const float* stringProbs,
                                 const int* freeStr, int nF, const int* openMidi,
                                 float handFretPos, float handPrior, float chordSpanPen,
                                 int baseMinFret, int baseMaxFret, float openHighPenMult,
                                 const double* handBeliefPtr,
                                 const GuitarProfile* profilePtr, const float* rawTimbre53x4,
                                 int* outAssign) {
        for (int i = 0; i < nC; ++i) outAssign[i] = -1;
        if (nC <= 0 || nF <= 0 || stringProbs == nullptr) return;

        auto noteScore = [&](int ci, int st, int& fretOut) -> float {
            const float* p = stringProbs + static_cast<size_t>(cands[ci].semi * 6);
            float sc = std::log(std::max(p[st], 0.0f) + 1e-4f);
            fretOut = (MIDI_MIN + cands[ci].semi) - openMidi[st];
            // Drop C / Drop D exemption on Low E string (st == 0 down to MIDI 36 C2): never apply -100 unreachable penalty!
            if (st == 0 && fretOut >= -4 && fretOut < 0) {
                fretOut = 0;
            }
            if (fretOut < 0 || fretOut > 24) {
                sc -= 100.0f;
            } else {
                if (handPrior > 0.0f) {
                    if (handBeliefPtr != nullptr) {
                        sc += handPrior * hmmHandScore(fretOut, handBeliefPtr, openHighPenMult);
                    } else if (fretOut > 0) {
                        sc -= handPrior * std::abs(static_cast<float>(fretOut) - handFretPos);
                    } else if (fretOut == 0 && openHighPenMult > 0.0f && handFretPos > 5.0f) {
                        sc -= handPrior * openHighPenMult * (handFretPos - 5.0f);
                    }
                }
                if (profilePtr != nullptr && rawTimbre53x4 != nullptr) {
                    sc += profilePtr->computeStringLogBonus(
                        st, fretOut, rawTimbre53x4 + static_cast<size_t>(cands[ci].semi * 4));
                }
            }
            return sc;
        };

        if (nC == 1) {
            int bestS = freeStr[0];
            float bestVal = -1e18f;
            for (int j = 0; j < nF; ++j) {
                const int st = freeStr[j];
                int fr = 0;
                float sc = noteScore(0, st, fr);
                if (chordSpanPen > 0.0f && fr > 0 && baseMaxFret >= baseMinFret) {
                    const int loF = std::min(baseMinFret, fr);
                    const int hiF = std::max(baseMaxFret, fr);
                    if (hiF - loF > 4) sc -= chordSpanPen * static_cast<float>(hiF - loF - 4);
                }
                if (sc > bestVal) { bestVal = sc; bestS = st; }
            }
            outAssign[0] = bestS;
            return;
        }

        std::array<std::array<float, 6>, MAX_VOICES> uniSc{};
        std::array<std::array<int, 6>, MAX_VOICES> uniFr{};
        for (int i = 0; i < nC; ++i) {
            for (int k = 0; k < 6; ++k) {
                int fr = 0;
                uniSc[static_cast<size_t>(i)][static_cast<size_t>(k)] = noteScore(i, k, fr);
                uniFr[static_cast<size_t>(i)][static_cast<size_t>(k)] = fr;
            }
        }
        std::array<int, MAX_VOICES> order{};
        std::array<int, MAX_VOICES> validCnt{};
        for (int i = 0; i < nC; ++i) {
            order[static_cast<size_t>(i)] = i;
            int ca = 0;
            const float* pa = stringProbs + static_cast<size_t>(cands[i].semi * 6);
            for (int j = 0; j < nF; ++j) {
                if (pa[freeStr[j]] >= 0.05f && uniSc[static_cast<size_t>(i)][static_cast<size_t>(freeStr[j])] > -1e5f) ca++;
            }
            validCnt[static_cast<size_t>(i)] = ca;
        }
        // Place genuinely constrained playable notes (ca >= 1) first, and push unplayable/occupied-string
        // candidates (ca == 0) to the END so they NEVER steal free strings ahead of real chord tones!
        std::sort(order.begin(), order.begin() + nC, [&](int a, int b) {
            const int ca = validCnt[static_cast<size_t>(a)];
            const int cb = validCnt[static_cast<size_t>(b)];
            const bool za = (ca == 0), zb = (cb == 0);
            if (za != zb) return !za;
            if (ca != cb) return ca < cb;
            return cands[a].score > cands[b].score;
        });

        constexpr float kSkipUnassignedPen = -4.2f;
        const bool allowSkip = (nC > nF);
        const int searchLen = allowSkip ? nC : std::min(nC, nF);
        std::array<float, MAX_VOICES + 1> suffixUb{};
        suffixUb[static_cast<size_t>(searchLen)] = 0.0f;
        for (int pos = searchLen - 1; pos >= 0; --pos) {
            const int ci = order[static_cast<size_t>(pos)];
            float mx = allowSkip ? kSkipUnassignedPen : -1e18f;
            for (int j = 0; j < nF; ++j) {
                mx = std::max(mx, uniSc[static_cast<size_t>(ci)][static_cast<size_t>(freeStr[j])]);
            }
            suffixUb[static_cast<size_t>(pos)] = suffixUb[static_cast<size_t>(pos + 1)] + mx;
        }
        float bestScore = -1e18f;
        std::array<int, MAX_VOICES> curAssign{-1, -1, -1, -1, -1, -1};
        std::array<bool, 6> used{};
        auto dfs = [&](auto&& self, int pos, int assignedCount, float acc, int fMin, int fMax) -> void {
            if (pos == searchLen || assignedCount == nF) {
                float tot = acc + (allowSkip ? static_cast<float>(searchLen - pos) * kSkipUnassignedPen : 0.0f);
                if (chordSpanPen > 0.0f && fMax >= fMin && (fMax - fMin) > 4) {
                    tot -= chordSpanPen * static_cast<float>(fMax - fMin - 4);
                }
                if (tot > bestScore) {
                    bestScore = tot;
                    for (int i = 0; i < nC; ++i) outAssign[i] = curAssign[static_cast<size_t>(i)];
                }
                return;
            }
            const float curPen = (chordSpanPen > 0.0f && fMax >= fMin && (fMax - fMin) > 4)
                                     ? (chordSpanPen * static_cast<float>(fMax - fMin - 4))
                                     : 0.0f;
            if (acc - curPen + suffixUb[static_cast<size_t>(pos)] <= bestScore) return;
            const int ci = order[static_cast<size_t>(pos)];
            std::array<int, 6> ranked{};
            int nR = 0;
            for (int j = 0; j < nF; ++j) {
                int st = freeStr[j];
                if (!used[static_cast<size_t>(st)] &&
                    (!allowSkip || uniSc[static_cast<size_t>(ci)][static_cast<size_t>(st)] > kSkipUnassignedPen)) {
                    ranked[static_cast<size_t>(nR++)] = st;
                }
            }
            std::sort(ranked.begin(), ranked.begin() + nR, [&](int s1, int s2) {
                return uniSc[static_cast<size_t>(ci)][static_cast<size_t>(s1)] >
                       uniSc[static_cast<size_t>(ci)][static_cast<size_t>(s2)];
            });
            for (int r = 0; r < nR; ++r) {
                int st = ranked[static_cast<size_t>(r)];
                used[static_cast<size_t>(st)] = true;
                curAssign[static_cast<size_t>(ci)] = st;
                const int fr = uniFr[static_cast<size_t>(ci)][static_cast<size_t>(st)];
                const int nfMin = (fr > 0) ? std::min(fMin, fr) : fMin;
                const int nfMax = (fr > 0) ? std::max(fMax, fr) : fMax;
                self(self, pos + 1, assignedCount + 1, acc + uniSc[static_cast<size_t>(ci)][static_cast<size_t>(st)], nfMin, nfMax);
                used[static_cast<size_t>(st)] = false;
            }
            curAssign[static_cast<size_t>(ci)] = -1;
            if (allowSkip && (searchLen - pos - 1) >= 0) {
                self(self, pos + 1, assignedCount, acc + kSkipUnassignedPen, fMin, fMax);
            }
        };
        dfs(dfs, 0, 0, 0.0f, baseMinFret, baseMaxFret);
    }

    float computeVelocityWithNeural(int semiIdx, float attackRms, bool isLegato,
                                    float minNatural, const float* velPred) const {
        const float velScale = isLegato ? 0.75f : 1.0f;
        if (cfg.vocalMode) {
            return computeVelocity(attackRms, velScale, minNatural);
        }
        // Raw linear [0..1] amplitude estimate BEFORE velocity curve (fixes duplicate applyVelocityCurve bug!)
        float rawLinearVel = std::clamp(std::pow(attackRms / 0.25f, 0.55f), 0.05f, 1.0f);
        if (hasPitchHarmData && semiIdx >= 0 && semiIdx < N_SEMITONES) {
            const size_t su = static_cast<size_t>(semiIdx);
            const float pkHarm = std::max({pitchHarmHist3[0][su], pitchHarmHist3[1][su], pitchHarmHist3[2][su]});
            const float dbHarm = 20.0f * std::log10(pkHarm + 1e-7f);
            // 36 dB physical playing range below adaptive rig ceiling -> [0.10 .. 0.96] per-string touch dynamics!
            const float botDb = harmTopDb - 36.0f;
            const float physHarmVel = std::clamp(0.10f + 0.86f * ((dbHarm - botDb) * (1.0f / 36.0f)), 0.08f, 0.98f);
            if (velPred != nullptr && cfg.velNeuralBlend > 0.0f) {
                const float nv = std::clamp(velPred[semiIdx], 0.05f, 1.0f);
                // 72% true un-leveled per-pitch harmonic energy + 28% timbral pick-hardness neural head!
                rawLinearVel = std::clamp(0.72f * physHarmVel + 0.28f * nv, 0.08f, 0.99f);
            } else {
                rawLinearVel = physHarmVel;
            }
            return applyVelocityCurve(rawLinearVel, velScale, minNatural);
        }
        if (velPred != nullptr && cfg.velNeuralBlend > 0.0f && semiIdx >= 0 && semiIdx < N_SEMITONES) {
            const float nv = std::clamp(velPred[semiIdx], 0.05f, 1.0f);
            const float b = std::clamp(cfg.velNeuralBlend, 0.0f, 1.0f);
            const float blended = std::clamp(b * nv + (1.0f - b) * rawLinearVel, 0.08f, 1.0f);
            return applyVelocityCurve(blended, velScale, minNatural);
        }
        return computeVelocity(attackRms, velScale, minNatural);
    }

    float applyVelocityCurve(float rawVel01, float velScale, float minNatural) const {
        const float v = std::clamp(rawVel01 * velScale, 0.0f, 1.0f);
        switch (cfg.velocityMode) {
            case VelocityMode::Expressive:
                return std::clamp(std::pow(v, 1.35f), 0.08f, 1.0f);
            case VelocityMode::Punchy:
                return std::clamp(0.45f + 0.55f * std::pow(v, 0.70f), 0.45f, 1.0f);
            case VelocityMode::Fixed:
                return 100.0f / 127.0f;
            case VelocityMode::Natural:
            default:
                return std::clamp(v, minNatural, 1.0f);
        }
    }

    float computeVelocity(float attackRms, float velScale, float minNatural) const {
        switch (cfg.velocityMode) {
            case VelocityMode::Expressive:
                return std::clamp(std::pow(attackRms / 0.30f, 0.85f) * velScale, 0.08f, 1.0f);
            case VelocityMode::Punchy:
                return std::clamp(0.45f + 0.55f * std::pow(attackRms / 0.18f, 0.40f) * velScale, 0.45f, 1.0f);
            case VelocityMode::Fixed:
                return 100.0f / 127.0f;
            case VelocityMode::Natural:
            default:
                return std::clamp(std::pow(attackRms / 0.25f, 0.55f) * velScale, minNatural, 1.0f);
        }
    }

    float applyPitchQuantize(float midiOnsetF, float rawSemis) const {
        const float q = std::clamp(cfg.pitchQuantize, 0.0f, 1.0f);
        if (q <= 0.001f) return rawSemis;
        const float p = midiOnsetF + rawSemis;
        const float nearest = std::round(p);
        if (q >= 0.995f) {
            return nearest - midiOnsetF;
        }
        const float delta = p - nearest; // [-0.5, +0.5]
        const float abs2 = std::clamp(std::abs(delta) * 2.0f, 0.0f, 1.0f);
        // Smooth C1 magnetic semitone well: ~88% pull near note center, seamless continuous glide across bends
        const float magDelta = std::copysign(0.5f * std::pow(abs2, 2.8f), delta);
        const float u = std::clamp(q / 0.78f, 0.0f, 1.0f);
        const float outDelta = (1.0f - u) * delta + u * magDelta;
        return (nearest + outDelta) - midiOnsetF;
    }

    float applyBendDeadzone(float rawSemis, bool& unlocked) const {
        const float effDeadzone = cfg.vocalMode ? std::min(cfg.bendDeadzoneCents, 4.0f) : cfg.bendDeadzoneCents;
        if (effDeadzone <= 0.5f) return rawSemis;
        const float dzSemi = effDeadzone * 0.01f;
        const float absS = std::abs(rawSemis);
        if (!unlocked) {
            if (absS <= dzSemi) return 0.0f;
            unlocked = true;
        } else {
            if (absS <= dzSemi * 0.45f) {
                unlocked = false;
                return 0.0f;
            }
        }
        // Zero-bias C1 Hermite cubic ramp: smooth 0-jump takeoff outside deadzone AND exact 0.0-cent error >= 48ct!
        const float sign = (rawSemis >= 0.0f) ? 1.0f : -1.0f;
        const float effFloor = dzSemi * 0.45f;
        const float fullLock = std::max(0.48f, dzSemi * 2.8f);
        if (absS >= fullLock) return rawSemis;
        const float u = std::clamp((absS - effFloor) / (fullLock - effFloor), 0.0f, 1.0f);
        const float sCurve = u * u * (3.0f - 2.0f * u);
        return sign * (absS * sCurve);
    }

    double computeSubhopOnsetSec(int tIdx, int sIdx, const float* ageProb) const {
        const double baseEnd = static_cast<double>(tIdx + 1) * HOP_SEC;
        double onT = baseEnd;
        if (ageProb != nullptr && cfg.ageScale > 0.0f && sIdx >= 0 && sIdx < N_SEMITONES) {
            const double ag = static_cast<double>(std::clamp(ageProb[sIdx], 0.0f, 1.0f));
            onT = baseEnd - static_cast<double>(cfg.ageScale) * ag * 2.0 * HOP_SEC;
        }
        const double lo = (sIdx >= 0 && sIdx < N_SEMITONES) ? lastClosedSec[static_cast<size_t>(sIdx)] : 0.0;
        return std::max(lo, std::min(baseEnd, onT));
    }

    void closeVoice(Voice& v, MidiEvent* out, int& count, int maxEvents, float pullbackSec = 0.0f) {
        const int s = v.midiOnset - MIDI_MIN;
        const double baseEnd = static_cast<double>(frameCounter + 1) * HOP_SEC;
        double offT = baseEnd - static_cast<double>(std::max(0.0f, pullbackSec));
        if (v.onsetSec > 0.0 && offT <= v.onsetSec) offT = v.onsetSec + 1e-4;
        if (s >= 0 && s < N_SEMITONES) {
            lastClosedFrame[s] = frameCounter;
            lastDropFrame[static_cast<size_t>(s)] = frameCounter;
            lastClosedSec[static_cast<size_t>(s)] = offT;
        }
        emitNoteOff(v, out, count, maxEvents, pullbackSec);
        v.active = false;
        v.latched = false;
        v.assignedString = -1;
    }

    void closeBassVoice(MidiEvent* out, int& count, int maxEvents) {
        if (!bassVoice.active) return;
        pushEvent(out, count, maxEvents, {EventType::NoteOff, bassVoice.channel, bassVoice.emittedMidiNote, 0});
        if (cfg.bendMode == BendMode::MPE && bassVoice.lastPitchWheel != 8192) {
            pushEvent(out, count, maxEvents, {EventType::PitchBend, bassVoice.channel, 8192, 0});
        }
        bassVoice = BassVoice{};
    }

    void updateBassOctaveVoice(int cc74Target, MidiEvent* out, int& count, int maxEvents) {
        if (!cfg.bassOctave) {
            closeBassVoice(out, count, maxEvents);
            return;
        }
        int lowestSlot = -1;
        for (int i = 0; i < MAX_VOICES; ++i) {
            const auto& v = voices[static_cast<size_t>(i)];
            if (!v.active) continue;
            if (lowestSlot < 0) {
                lowestSlot = i;
            } else {
                const auto& cur = voices[static_cast<size_t>(lowestSlot)];
                if (v.emittedMidiNote < cur.emittedMidiNote ||
                    (v.emittedMidiNote == cur.emittedMidiNote && !v.latched && cur.latched)) {
                    lowestSlot = i;
                }
            }
        }
        if (lowestSlot < 0) {
            closeBassVoice(out, count, maxEvents);
            return;
        }

        const auto& lv = voices[static_cast<size_t>(lowestSlot)];
        const int targetBass = std::clamp(lv.emittedMidiNote - 12, 12, 115);
        const bool mpe = (cfg.bendMode == BendMode::MPE);
        const int targetCh = mpe ? 8 : std::clamp(cfg.baseChannel, 1, 16);

        // In Standard single-channel MIDI mode, never collide with an active guitar note on the same pitch
        if (!mpe) {
            for (const auto& v : voices) {
                if (v.active && v.channel == targetCh && v.emittedMidiNote == targetBass) {
                    closeBassVoice(out, count, maxEvents);
                    return;
                }
            }
        }

        const bool needTrigger =
            !bassVoice.active ||
            bassVoice.emittedMidiNote != targetBass ||
            bassVoice.channel != targetCh ||
            (bassVoice.sourceVoiceSlot == lowestSlot && bassVoice.sourceOnsetFrame != lv.onsetFrame);

        if (needTrigger) {
            closeBassVoice(out, count, maxEvents);
            bassVoice.active = true;
            bassVoice.sourceVoiceSlot = lowestSlot;
            bassVoice.sourceOnsetFrame = lv.onsetFrame;
            bassVoice.emittedMidiNote = targetBass;
            bassVoice.channel = targetCh;
            bassVoice.lastPitchWheel = 8192;
            bassVoice.lastPressure = 0;
            bassVoice.lastTimbre = cc74Target;

            if (mpe) {
                pushEvent(out, count, maxEvents, {EventType::PitchBend, targetCh, lv.lastPitchWheel, 0});
                bassVoice.lastPitchWheel = lv.lastPitchWheel;
                if (cfg.emitTimbreCC74) {
                    pushEvent(out, count, maxEvents, {EventType::TimbreCC74, targetCh, 74, cc74Target});
                }
                if (effectivePressureMode() == PressureMode::BowSwell) {
                    pushEvent(out, count, maxEvents, {EventType::ChannelPressure, targetCh, 0, 0});
                }
            }
            const int bassVel = std::clamp(static_cast<int>(std::lround(lv.velocity * 0.92f * 127.0f)), 1, 127);
            pushEvent(out, count, maxEvents, {EventType::NoteOn, targetCh, targetBass, bassVel});
        } else {
            bassVoice.sourceVoiceSlot = lowestSlot;
            bassVoice.sourceOnsetFrame = lv.onsetFrame;
            if (mpe) {
                if (std::abs(lv.lastPitchWheel - bassVoice.lastPitchWheel) >= 8) {
                    pushEvent(out, count, maxEvents, {EventType::PitchBend, bassVoice.channel, lv.lastPitchWheel, 0});
                    bassVoice.lastPitchWheel = lv.lastPitchWheel;
                }
                if (effectivePressureMode() != PressureMode::Off &&
                    std::abs(lv.lastPressure - bassVoice.lastPressure) >= 3) {
                    pushEvent(out, count, maxEvents, {EventType::ChannelPressure, bassVoice.channel, 0, lv.lastPressure});
                    bassVoice.lastPressure = lv.lastPressure;
                }
                if (cfg.emitTimbreCC74 && std::abs(cc74Target - bassVoice.lastTimbre) >= 3) {
                    pushEvent(out, count, maxEvents, {EventType::TimbreCC74, bassVoice.channel, 74, cc74Target});
                    bassVoice.lastTimbre = cc74Target;
                }
            }
        }
    }

    int semitonesToPitchWheel(float semis) const {
        float range = static_cast<float>(std::max(1, cfg.pitchBendRange));
        float norm = std::clamp(semis / range, -1.0f, 1.0f);
        return std::clamp(8192 + static_cast<int>(std::lround(norm * 8191.0f)), 0, 16383);
    }

    static inline void pushEvent(MidiEvent* out, int& count, int maxEvents, const MidiEvent& ev) {
        if (count < maxEvents) out[count++] = ev;
    }

    int computeEmittedMidi(int midiOnset, int assignedString) const {
        int strOct = 0;
        if (assignedString >= 0 && assignedString < 6) {
            const auto sm = cfg.stringMode[static_cast<size_t>(assignedString)];
            if (sm == StringMode::SubOct) strOct = -1;
            else if (sm == StringMode::UpOct) strOct = 1;
        }
        const int snapped = quantizeMidiToScale(midiOnset);
        return std::clamp(snapped + std::clamp(cfg.octaveShift + strOct, -3, 3) * 12, 0, 127);
    }

    void emitNoteOn(Voice& v, int cc74Init, MidiEvent* out, int& count, int maxEvents, float pullbackSec = 0.0f) {
        v.emittedMidiNote = computeEmittedMidi(v.midiOnset, v.assignedString);

        // Collision guard: in Standard single-channel MIDI mode (or if two voices share a channel & snapped pitch),
        // close any colliding guitar OR BASS OCT voice cleanly BEFORE emitting NoteOn so synths never suffer
        // note-kill or stuck notes!
        if (cfg.bendMode != BendMode::MPE) {
            for (auto& other : voices) {
                if (&other != &v && other.active && other.channel == v.channel &&
                    other.emittedMidiNote == v.emittedMidiNote) {
                    closeVoice(other, out, count, maxEvents);
                }
            }
            if (bassVoice.active && bassVoice.channel == v.channel &&
                bassVoice.emittedMidiNote == v.emittedMidiNote) {
                closeBassVoice(out, count, maxEvents);
            }
        }

        if (cfg.bendMode != BendMode::Off) {
            float rawBend = v.curMidi - static_cast<float>(v.midiOnset);
            float effBend = (cfg.pitchQuantize > 0.001f)
                                ? applyPitchQuantize(static_cast<float>(v.midiOnset), rawBend)
                                : applyBendDeadzone(rawBend, v.bendUnlocked);
            int pb = semitonesToPitchWheel(effBend);
            pushEvent(out, count, maxEvents, {EventType::PitchBend, v.channel, pb, 0, -1, pullbackSec});
            v.lastPitchWheel = pb;
        }
        if (cfg.bendMode == BendMode::MPE && cfg.emitTimbreCC74) {
            pushEvent(out, count, maxEvents, {EventType::TimbreCC74, v.channel, 74, cc74Init, -1, pullbackSec});
            v.lastTimbre = cc74Init;
        }
        if (cfg.bendMode == BendMode::MPE && effectivePressureMode() == PressureMode::BowSwell) {
            pushEvent(out, count, maxEvents, {EventType::ChannelPressure, v.channel, 0, 0, -1, pullbackSec});
            v.lastPressure = 0;
        }
        int vel7 = std::clamp(static_cast<int>(std::lround(v.velocity * 127.0f)), 1, 127);
        pushEvent(out, count, maxEvents, {EventType::NoteOn, v.channel, v.emittedMidiNote, vel7, v.assignedString, pullbackSec});
    }

    void emitNoteOff(Voice& v, MidiEvent* out, int& count, int maxEvents, float pullbackSec = 0.0f) {
        pushEvent(out, count, maxEvents, {EventType::NoteOff, v.channel, v.emittedMidiNote, 0, -1, pullbackSec});
        if (cfg.bendMode != BendMode::Off && v.lastPitchWheel != 8192) {
            bool otherOnChannel = false;
            if (cfg.bendMode == BendMode::Standard) {
                for (const auto& o : voices) {
                    if (&o != &v && o.active && o.channel == v.channel) {
                        otherOnChannel = true;
                        break;
                    }
                }
            }
            if (!otherOnChannel) {
                pushEvent(out, count, maxEvents, {EventType::PitchBend, v.channel, 8192, 0, -1, pullbackSec});
            }
            v.lastPitchWheel = 8192;
        }
    }

    int countActiveVoices() const {
        int n = 0;
        for (const auto& v : voices) if (v.active) n++;
        return n;
    }

    int findFreeVoiceSlot() const {
        for (int i = 0; i < MAX_VOICES; ++i) if (!voices[i].active) return i;
        return -1;
    }

    int findWeakestVoice(const float* frameProb) const {
        // Prefer stealing the oldest latched voice before stealing an actively played string
        int oldestLatchedIdx = -1;
        int oldestLatchedFrame = 2147483647;
        for (int i = 0; i < MAX_VOICES; ++i) {
            if (voices[i].active && voices[i].latched) {
                if (voices[i].onsetFrame < oldestLatchedFrame) {
                    oldestLatchedFrame = voices[i].onsetFrame;
                    oldestLatchedIdx = i;
                }
            }
        }
        if (oldestLatchedIdx >= 0) return oldestLatchedIdx;

        int bestIdx = -1;
        float minProb = 2.0f;
        for (int i = 0; i < MAX_VOICES; ++i) {
            if (!voices[i].active) continue;
            int s = std::clamp(static_cast<int>(std::lround(voices[i].curMidi)) - MIDI_MIN, 0, N_SEMITONES - 1);
            if (frameProb[s] < minProb) {
                minProb = frameProb[s];
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    int allocChannel() const {
        if (cfg.bendMode != BendMode::MPE) {
            return std::clamp(cfg.baseChannel, 1, 16);
        }
        std::array<bool, 17> used{};
        used.fill(false);
        for (const auto& v : voices) {
            if (v.active && v.channel >= 1 && v.channel <= 16) used[v.channel] = true;
        }
        for (int ch = 2; ch <= 7; ++ch) {
            if (!used[ch]) return ch;
        }
        return 2;
    }

    Config cfg;
    float dynNoiseFloorRms{0.0f};
    float dynReleaseFloorRms{0.0f};
    GuitarProfile guitarProfile{};
    std::array<Voice, MAX_VOICES> voices{};
    BassVoice bassVoice{};
    std::array<int, N_SEMITONES> frameStreak{};
    std::array<int, N_SEMITONES> legatoStreak{};
    std::array<int, N_SEMITONES> hopoStreak{};
    std::array<int, N_SEMITONES> rapidStreak{};
    std::array<std::array<float, N_SEMITONES>, MAX_ONSET_RING> onsetHist{};
    std::array<std::array<float, N_SEMITONES>, 3> fpHist3{};
    std::array<std::array<float, N_SEMITONES>, 6> fpHist6{};
    std::array<std::array<float, N_SEMITONES>, 3> pitchHarmHist3{};
    bool hasPitchHarmData{false};
    float harmTopDb{-10.0f};
    std::array<float, N_SEMITONES> prevOnset{};
    std::array<float, N_SEMITONES> prevReatt{};
    std::array<float, N_SEMITONES> prevFrame{};
    std::array<int, N_SEMITONES> lastClosedFrame{};
    std::array<double, N_SEMITONES> lastClosedSec{};
    std::array<int, N_SEMITONES> lastDropFrame{};
    std::array<int, N_SEMITONES> strumWindowPickedFrame{};
    int lastPickedStrumFrame{-1000};
    float prevRms{0.0f};
    std::array<float, 6> rmsHist6{};
    int frameCounter{0};
    float handFret{3.0f};
    float handConf{1.0f};
    std::array<double, N_HAND_ZONES> handBelief{};
    std::array<std::array<double, N_HAND_ZONES>, N_HAND_ZONES> handTransK{};
    int silentHandFrames{0};
};

}  // namespace fretmidi
