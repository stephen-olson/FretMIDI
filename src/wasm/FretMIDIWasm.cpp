/**
 * FretMIDI v15 Live WebAssembly Bridge (Zero-Alloc AudioWorklet Engine).
 *
 * Wraps the exact C++ DSP pipeline behind a minimal C ABI for real-time mobile & desktop
 * browser AudioWorklet + Web MIDI execution:
 *   Mic/Guitar -> SynthBleedCanceller (Speaker-Safe NLMS, optional)
 *              -> GuitarMidiEngine (CausalAutoLeveler + CausalFrontend + StreamingNet + MidiStateMachine)
 *              -> MidiHarmonizer (Zero-Latency Polyphonic In-Key MPE Harmonizer)
 *              -> PreviewSynth (5 Stackable Studio Voices: Tape, Bowed, Organ, Brass, Glass)
 *              -> C2 Soft Master Limiter (+/-0.98 ceiling) -> Stereo Out (+ Speaker Reference Loop)
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "dsp/GuitarMidiEngine.h"
#include "dsp/MidiHarmonizer.h"
#include "dsp/PreviewSynth.h"
#include "dsp/SynthBleedCanceller.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define FM_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define FM_EXPORT extern "C"
#endif

namespace {

// Compact fixed-size telemetry layout shared via linear memory with JS AudioWorklet!
// Float32 layout (60 floats = 240 bytes; [0..55] strictly backwards-compatible):
//   [0]      rawRms
//   [1]      autoLevelGain
//   [2]      brightness
//   [3]      activeCount
//   [4..9]   voice[0..5].active (0 or 1)
//   [10..15] voice[0..5].midiNote (guitar fret pitch, or -1)
//   [16..21] voice[0..5].stringIndex (0..5, or -1)
//   [22..27] voice[0..5].bendSemitones
//   [28..33] voice[0..5].velocity (0..1)
//   [34..39] voice[0..5].articulation (0=Norm, 1=HO/PO, 2=Slide, 3=Mute)
//   [40]     bleedCanceller.getLastEchoReductionDb() (ERLE dB)
//   [41]     bleedCanceller.isDelayLocked() (0 or 1)
//   [42]     harmCount (0..12)
//   [43..54] active harmonized MIDI notes (-1 if unused)
//   [55]     synth.getActiveVoiceCount()
//   [56]     tuner.detected (0 or 1)
//   [57]     tuner.freqHz
//   [58]     tuner.midiNote
//   [59]     tuner.cents (-50..+50)
constexpr int kTelemetryFloats = 60;

// Compact packed MIDI event buffer for Web MIDI API output & sample-accurate SMF recording (5 ints per event):
//   [5*k + 0] = type (0=NoteOn, 1=NoteOff, 2=PitchBend, 3=ChannelPressure, 4=TimbreCC74)
//   [5*k + 1] = channel (1..16)
//   [5*k + 2] = note (or 14-bit pitch bend 0..16383)
//   [5*k + 3] = value (velocity / pressure / CC74)
//   [5*k + 4] = offsetMicros (signed sub-hop onset-age-corrected offset from block start in microseconds)
constexpr int kMaxMidiEvents = fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS;
constexpr int kMidiEventStride = 5;

// Smooth C2-continuous soft master limiter:
//   - Strict unity linear gain for |x| <= 0.85
//   - C0, C1, and C2 continuous knee into smooth asymptotic +/-0.98 ceiling
inline float softLimitMaster(float x) {
    constexpr float kKnee = 0.85f;
    constexpr float kWidth = 0.13f;  // 0.85 + 0.13 = 0.98 ceiling
    constexpr float kInvWidth = 1.0f / kWidth;
    const float ax = std::abs(x);
    if (ax <= kKnee) return x;
    const float y = kKnee + kWidth * std::tanh((ax - kKnee) * kInvWidth);
    return (x >= 0.0f) ? y : -y;
}

struct WasmState {
    fretmidi::GuitarMidiEngine engine;
    fretmidi::MidiHarmonizer harmonizer;
    fretmidi::PreviewSynth synth;
    fretmidi::SynthBleedCanceller bleedCanceller;
    std::array<fretmidi::GuitarMidiEngine::TimestampedMidiEvent, kMaxMidiEvents> rawEvBuf{};
    std::array<fretmidi::GuitarMidiEngine::TimestampedMidiEvent, kMaxMidiEvents> evBuf{};
    std::array<int32_t, kMaxMidiEvents * kMidiEventStride> packedMidi{};
    std::array<float, kTelemetryFloats> telemetry{};
    double sampleRate{48000.0};
    int lastMidiCount{0};
    bool dryThru{false};
    float dryGain{0.0f};
    float smoothDryGain{0.0f};
    float inputGain{1.0f};
    float smoothInputGain{1.0f};
    float gainSmoothCoeff{0.004f};
    float baseGateRms{0.0012f}; // -58.4 dBFS default (matches Native Mac v18 zero-hum floor!)
    bool studioMode{false};
    bool acousticProfile{false};
    bool speakerSafe{false};
    bool vocalMode{false};
    bool monoMode{false};
    bool bassSplit{false};
    bool sustainHold{false};
    bool freezeActive{false};
    bool tunerMode{false};
    float bpm{132.0f};
    float sensitivity{0.5f};
    float pitchQuantize{0.0f};
    std::array<int, 6> openStrings{40, 45, 50, 55, 59, 64};
    fretmidi::GuitarMidiEngine::TunerReading lastTuner{};
    bool initialized{false};
};

WasmState& getState() {
    static WasmState s;
    return s;
}

void applyWebV17ModeConfig(fretmidi::MidiStateMachine::Config& cfg,
                           bool studio,
                           bool acousticProfile,
                           bool vocalMode,
                           bool monoMode,
                           float sensitivity,
                           bool sustainHold) {
    cfg.vocalMode = vocalMode;
    cfg.monoMode = monoMode || vocalMode;
    cfg.sustainHold = sustainHold;
    cfg.studioMode = studio;
    const float sensOff = (0.5f - std::clamp(sensitivity, 0.0f, 1.0f)) * 0.24f;
    cfg.onsetThresh = std::clamp((studio ? 0.22f : 0.20f) + sensOff * 0.55f, 0.10f, 0.48f);
    cfg.frameOnThresh = std::clamp((cfg.monoMode ? 0.60f : 0.71f) + sensOff, 0.34f, 0.85f);
    cfg.lowBassFrameDrop = 0.08f;
    cfg.fastOnsetThresh = std::clamp(0.52f + sensOff * 0.65f, 0.26f, 0.76f);
    cfg.softRiseFrameThresh = 0.70f;
    cfg.frameOffThresh = std::clamp(0.48f + sensOff * 0.35f, 0.24f, 0.66f);
    cfg.offsetThresh = 0.54f;
    cfg.offHoldFrames = 2;
    cfg.reopenCooldownFrames = 5;
    cfg.chordStrumFrameDrop = studio ? 0.04f : 0.06f;
    cfg.chordChangeReattackDrop = 0.0f;
    cfg.reattackThresh = 0.48f;
    cfg.reattackMinAgeFrames = 7;
    cfg.reattackProbThresh = 0.38f;
    cfg.reattackProbCrossBoost = acousticProfile ? 0.16f : 0.12f;
    cfg.hexForceStealMinAge = 8;
    cfg.ageScale = studio ? 0.88f : 1.10f;
    cfg.studioConfirmVetoFp = studio ? 0.36f : 0.34f;
    cfg.legatoFrameThresh = 0.90f;
    cfg.legatoConfirmFrames = 3;
    cfg.legatoHopoFrameThresh = 0.64f;
    cfg.legatoHopoOnsetThresh = 0.10f;
    cfg.legatoHopoConfirmFrames = 2;
    cfg.legatoHopoWindowFrames = 6;
    cfg.stepSettledBend = false;
    cfg.stepBendHoldFrames = 3;
    cfg.vocalMelodicAssist = false;
    cfg.releaseGateRms = cfg.noiseGateRms * 0.50f;
}

void pushEngineConfig(WasmState& s) {
    auto cfg = s.engine.getConfig();
    applyWebV17ModeConfig(cfg, s.studioMode, s.acousticProfile, s.vocalMode,
                          s.monoMode, s.sensitivity, s.sustainHold);
    cfg.pitchQuantize = s.pitchQuantize;
    cfg.tuningOpenMidi = s.openStrings;
    int minOpen = 40;
    for (int m : s.openStrings) minOpen = std::min(minOpen, m);
    cfg.minMidiNote = s.vocalMode ? 36 : std::clamp(minOpen, 36, 40);
    cfg.maxMidiNote = 88;
    cfg.noiseGateRms = s.baseGateRms;
    cfg.releaseGateRms = s.baseGateRms * 0.50f;
    if (!s.speakerSafe) {
        s.engine.setDynamicBleedGateFloorRms(0.0f);
    }
    s.engine.setConfig(cfg);
}

void applyDefaultLiveConfig(WasmState& s) {
    auto cfg = s.engine.getConfig();
    cfg.bendMode = fretmidi::MidiStateMachine::BendMode::MPE;
    cfg.bendDeadzoneCents = 18.0f;
    cfg.emitTimbreCC74 = true;
    cfg.pressureMode = fretmidi::MidiStateMachine::PressureMode::Dynamics;
    cfg.hexMode = true;
    cfg.hexStringMpe = true;
    cfg.tuningOpenMidi = s.openStrings;
    int minOpen = 40;
    for (int m : s.openStrings) minOpen = std::min(minOpen, m);
    cfg.minMidiNote = s.vocalMode ? 36 : std::clamp(minOpen, 36, 40);
    cfg.maxMidiNote = 88;
    cfg.noiseGateRms = s.baseGateRms;
    cfg.releaseGateRms = s.baseGateRms * 0.50f;
    applyWebV17ModeConfig(cfg, s.studioMode, s.acousticProfile, s.vocalMode,
                          s.monoMode, s.sensitivity, s.sustainHold);
    s.engine.setDynamicBleedGateFloorRms(0.0f);
    s.harmonizer.setPitchBendRange(cfg.pitchBendRange);
    s.synth.setPitchBendRange(cfg.pitchBendRange);
    s.engine.setConfig(cfg);
}

void clearTelemetrySnapshot(WasmState& s) {
    s.telemetry.fill(0.0f);
    for (int k = 0; k < 6; ++k) {
        s.telemetry[10 + k] = -1.0f;
        s.telemetry[16 + k] = -1.0f;
    }
    for (int k = 0; k < 12; ++k) {
        s.telemetry[43 + k] = -1.0f;
    }
}

void refreshTelemetrySnapshot(WasmState& s) {
    s.telemetry[0] = s.engine.getLastHopRms();
    s.telemetry[1] = s.engine.getAutoLevelGain();
    s.telemetry[2] = s.engine.getLastBrightness();
    const auto voices = s.engine.getActiveVoices();
    int activeCnt = 0;
    for (int k = 0; k < 6; ++k) {
        const auto& v = voices[static_cast<size_t>(k)];
        const int shownMidi = (v.emittedMidiNote > 0) ? v.emittedMidiNote : v.midiNote;
        s.telemetry[4 + k] = v.active ? 1.0f : 0.0f;
        s.telemetry[10 + k] = v.active ? static_cast<float>(shownMidi) : -1.0f;
        s.telemetry[16 + k] = v.active ? static_cast<float>(v.stringIndex) : -1.0f;
        s.telemetry[22 + k] = v.active ? v.bendSemitones : 0.0f;
        s.telemetry[28 + k] = v.active ? v.velocity : 0.0f;
        s.telemetry[34 + k] = v.active ? static_cast<float>(v.articulation) : 0.0f;
        if (v.active) activeCnt++;
    }
    s.telemetry[3] = static_cast<float>(activeCnt);

    // v15 Extended Telemetry [40..55]
    s.telemetry[40] = s.bleedCanceller.getLastEchoReductionDb();
    s.telemetry[41] = s.bleedCanceller.isDelayLocked() ? 1.0f : 0.0f;

    int harmNotes[12]{};
    const int harmCount = s.harmonizer.getActiveHarmonyNotes(harmNotes, 12);
    s.telemetry[42] = static_cast<float>(harmCount);
    for (int k = 0; k < 12; ++k) {
        s.telemetry[43 + k] = (k < harmCount) ? static_cast<float>(harmNotes[k]) : -1.0f;
    }
    s.telemetry[55] = static_cast<float>(s.synth.getActiveVoiceCount());
    s.telemetry[56] = s.lastTuner.detected ? 1.0f : 0.0f;
    s.telemetry[57] = s.lastTuner.freqHz;
    s.telemetry[58] = static_cast<float>(s.lastTuner.midiNote);
    s.telemetry[59] = s.lastTuner.cents;
}

}  // namespace

FM_EXPORT void* fm_alloc(int nBytes) {
    return std::malloc(static_cast<size_t>(std::max(1, nBytes)));
}

FM_EXPORT void fm_free(void* ptr) {
    std::free(ptr);
}

FM_EXPORT int fm_init(double sampleRate, int maxBlockSize) {
    auto& s = getState();
    const double sr = (sampleRate > 8000.0) ? sampleRate : 48000.0;
    const int bs = std::clamp(maxBlockSize, 64, 4096);
    s.sampleRate = sr;
    s.studioMode = false;
    s.acousticProfile = false;
    s.speakerSafe = false;
    s.vocalMode = false;
    s.monoMode = false;
    s.bassSplit = false;
    s.sustainHold = false;
    s.freezeActive = false;
    s.tunerMode = false;
    s.bpm = 132.0f;
    s.sensitivity = 0.5f;
    s.lastTuner = {};
    s.dryThru = false;
    s.dryGain = 0.0f;
    s.smoothDryGain = 0.0f;
    s.inputGain = 1.0f;
    s.smoothInputGain = 1.0f;
    s.gainSmoothCoeff = 1.0f - std::exp(-1.0f / static_cast<float>(std::max(1.0, 0.015 * sr)));

    s.engine.prepare(sr, bs);
    applyDefaultLiveConfig(s);

    s.harmonizer.reset();
    s.harmonizer.setVocalRangeClamp(false);
    s.harmonizer.setBassSplitSkipLowStrings(false);

    s.synth.prepare(sr);
    s.synth.setPatch(fretmidi::PreviewSynth::Patch::MkgeeTape);
    s.synth.setPitchBendRange(48);
    s.synth.setBpm(132.0f);
    s.synth.setBassSplit(false);
    s.synth.setFreeze(false);

    s.bleedCanceller.prepare(sr);
    s.bleedCanceller.setEnabled(false);
    s.bleedCanceller.setVocalMode(false);
    s.bleedCanceller.setAggressiveness(0.92f);

    clearTelemetrySnapshot(s);
    s.lastMidiCount = 0;
    s.initialized = true;
    return 1;
}

FM_EXPORT int fm_load_weights(const uint8_t* ptr, int nBytes) {
    auto& s = getState();
    if (!ptr || nBytes <= 0) return 0;
    const bool ok = s.engine.loadWeights(ptr, static_cast<size_t>(nBytes));
    if (ok) {
        s.engine.reset();
        s.harmonizer.reset();
        s.synth.reset();
        s.bleedCanceller.reset();
        clearTelemetrySnapshot(s);
        s.lastMidiCount = 0;
    }
    return ok ? 1 : 0;
}

FM_EXPORT int fm_get_arch_version() {
    return getState().engine.getArchVersion();
}

FM_EXPORT void fm_reset() {
    auto& s = getState();
    s.engine.reset();
    s.harmonizer.reset();
    s.synth.reset();
    s.bleedCanceller.reset();
    clearTelemetrySnapshot(s);
    s.lastMidiCount = 0;
}

FM_EXPORT void fm_set_patch(int patchIdx) {
    auto& s = getState();
    const int p = std::clamp(patchIdx, 0, 5);
    s.synth.setPatch(static_cast<fretmidi::PreviewSynth::Patch>(p));
}

FM_EXPORT void fm_set_patch_mask(int mask) {
    getState().synth.setPatchMask(static_cast<uint32_t>(std::max(0, mask)));
}

FM_EXPORT void fm_set_synth_macros(float space, float shimmer, float tone, float drive, float mix) {
    auto& s = getState();
    s.synth.setSpaceAmount(space);
    s.synth.setShimmerAmount(shimmer);
    s.synth.setToneCutoff(tone);
    s.synth.setDriveAmount(drive);
    s.synth.setMasterMix(mix);
}

FM_EXPORT void fm_set_synth_fx(float warp, float delay) {
    auto& s = getState();
    s.synth.setWarpAmount(warp);
    s.synth.setDelayAmount(delay);
}

FM_EXPORT void fm_set_synth_res(float res) {
    getState().synth.setToneResonance(res);
}

FM_EXPORT void fm_set_synth_xy2(float warpRate, float res, float shimmerColor,
                                float driveBias, float delayTime, float reverbTone) {
    auto& s = getState();
    s.synth.setWarpRate(warpRate);
    s.synth.setToneResonance(res);
    s.synth.setShimmerColor(shimmerColor);
    s.synth.setDriveBias(driveBias);
    s.synth.setDelayTime(delayTime);
    s.synth.setReverbTone(reverbTone);
}

FM_EXPORT void fm_set_synth_splicer(float amount, int mode) {
    auto& s = getState();
    s.synth.setSplicerAmount(amount);
    s.synth.setSplicerMode(mode);
}

FM_EXPORT void fm_set_synth_artic(float swell, float glide) {
    auto& s = getState();
    s.synth.setSwellAmount(swell);
    s.synth.setGlideAmount(glide);
}

FM_EXPORT void fm_set_bpm(float bpm) {
    auto& s = getState();
    s.bpm = std::clamp(bpm, 60.0f, 180.0f);
    s.synth.setBpm(s.bpm);
}

FM_EXPORT void fm_set_bass_split(int enable) {
    auto& s = getState();
    s.bassSplit = (enable != 0);
    const bool effSplit = s.bassSplit && !s.vocalMode;
    s.synth.setBassSplit(effSplit);
    s.harmonizer.setBassSplitSkipLowStrings(effSplit);
}

FM_EXPORT void fm_set_freeze(int enable) {
    auto& s = getState();
    s.freezeActive = (enable != 0);
    s.synth.setFreeze(s.freezeActive);
}

FM_EXPORT void fm_set_harmonizer(int mode, int key, int scale, int customMask, int snapToScale, float mix) {
    auto& s = getState();
    const int m = std::clamp(mode, 0, 10);
    const int k = ((key % 12) + 12) % 12;
    const int sc = std::clamp(scale, 0, 6);
    const uint16_t mask = static_cast<uint16_t>(std::clamp(customMask, 0, 1023));
    s.harmonizer.setMode(static_cast<fretmidi::MidiHarmonizer::Mode>(m));
    s.harmonizer.setKey(k);
    s.harmonizer.setScale(static_cast<fretmidi::MidiHarmonizer::Scale>(sc));
    s.harmonizer.setCustomIntervals(mask);
    s.harmonizer.setSnapToScale(snapToScale != 0);
    s.harmonizer.setHarmonyMix(mix);
}

FM_EXPORT void fm_set_vocal_mode(int enable) {
    auto& s = getState();
    const bool want = (enable != 0);
    if (want == s.vocalMode) return;
    s.vocalMode = want;
    s.freezeActive = false;
    s.bleedCanceller.setVocalMode(want);
    s.harmonizer.setVocalRangeClamp(want);
    const bool effSplit = s.bassSplit && !s.vocalMode;
    s.synth.setBassSplit(effSplit);
    s.harmonizer.setBassSplitSkipLowStrings(effSplit);
    // Clean voice release when crossing between Guitar (6-string) and Vocal (monophonic C2..C6)
    s.engine.reset();
    s.harmonizer.reset();
    s.synth.allNotesOff();
    pushEngineConfig(s);
}

FM_EXPORT void fm_set_mono_mode(int enable) {
    auto& s = getState();
    s.monoMode = (enable != 0);
    pushEngineConfig(s);
}

FM_EXPORT void fm_set_hold(int enable) {
    auto& s = getState();
    s.sustainHold = (enable != 0);
    pushEngineConfig(s);
}

FM_EXPORT void fm_set_sensitivity(float sens) {
    auto& s = getState();
    s.sensitivity = std::clamp(sens, 0.0f, 1.0f);
    pushEngineConfig(s);
}

FM_EXPORT void fm_set_tuner_mode(int enable) {
    auto& s = getState();
    const bool want = (enable != 0);
    if (want == s.tunerMode) return;
    s.tunerMode = want;
    s.lastTuner = {};
    s.engine.resetTunerState();
    if (want) {
        s.freezeActive = false;
        s.engine.reset();
        s.harmonizer.reset();
        s.synth.allNotesOff();
    }
}

FM_EXPORT void fm_set_vel_press_mode(int velCurve, int pressMode) {
    auto& s = getState();
    auto cfg = s.engine.getConfig();
    cfg.velocityMode = static_cast<fretmidi::MidiStateMachine::VelocityMode>(std::clamp(velCurve, 0, 3));
    cfg.pressureMode = static_cast<fretmidi::MidiStateMachine::PressureMode>(std::clamp(pressMode, 0, 2));
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_speaker_safe(int enable) {
    auto& s = getState();
    s.speakerSafe = (enable != 0);
    s.bleedCanceller.setEnabled(s.speakerSafe);
    s.dryThru = (!s.speakerSafe) && (s.dryGain > 0.005f);
    pushEngineConfig(s);
}

FM_EXPORT void fm_set_acoustic_profile(int enable) {
    auto& s = getState();
    s.acousticProfile = (enable != 0);
    pushEngineConfig(s);
}

FM_EXPORT void fm_set_studio(int enable) {
    auto& s = getState();
    s.studioMode = (enable != 0);
    pushEngineConfig(s);
}

FM_EXPORT void fm_set_gate_db(float gateDb) {
    auto& s = getState();
    auto cfg = s.engine.getConfig();
    const float clamped = std::clamp(gateDb, -75.0f, -20.0f);
    s.baseGateRms = std::pow(10.0f, clamped / 20.0f);
    cfg.noiseGateRms = s.baseGateRms;
    cfg.releaseGateRms = s.baseGateRms * 0.50f;
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_dry_thru(int enable) {
    auto& s = getState();
    const bool on = (enable != 0) && !s.bleedCanceller.isEnabled();
    s.dryThru = on;
    if (on && s.dryGain <= 0.005f) {
        s.dryGain = 0.45f;
    } else if (!on && enable == 0) {
        s.dryGain = 0.0f;
    }
}

FM_EXPORT void fm_set_dry_level(float level) {
    auto& s = getState();
    s.dryGain = std::clamp(level, 0.0f, 1.0f);
    s.dryThru = (s.dryGain > 0.005f) && !s.bleedCanceller.isEnabled();
}

FM_EXPORT void fm_set_input_gain_db(float gainDb) {
    const float g = std::clamp(gainDb, -18.0f, 24.0f);
    getState().inputGain = std::pow(10.0f, g / 20.0f);
}

FM_EXPORT void fm_set_bend_mode(int mode) {
    auto& s = getState();
    auto cfg = s.engine.getConfig();
    const int m = std::clamp(mode, 0, 2);
    cfg.bendMode = static_cast<fretmidi::MidiStateMachine::BendMode>(m);
    cfg.hexStringMpe = (m == 2);
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_pitch_quantize(float amount) {
    auto& s = getState();
    s.pitchQuantize = std::clamp(amount, 0.0f, 1.0f);
    auto cfg = s.engine.getConfig();
    cfg.pitchQuantize = s.pitchQuantize;
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_octave_shift(int oct) {
    auto& s = getState();
    auto cfg = s.engine.getConfig();
    cfg.octaveShift = std::clamp(oct, -2, 2);
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_open_strings(int s0, int s1, int s2, int s3, int s4, int s5) {
    auto& s = getState();
    s.openStrings = {
        std::clamp(s0, 36, 76),
        std::clamp(s1, 36, 76),
        std::clamp(s2, 36, 76),
        std::clamp(s3, 36, 76),
        std::clamp(s4, 36, 76),
        std::clamp(s5, 36, 76)
    };
    pushEngineConfig(s);
}

FM_EXPORT int fm_panic() {
    auto& s = getState();
    s.freezeActive = false;
    const int nRaw = s.engine.panicAllNotesOff(s.rawEvBuf.data(), kMaxMidiEvents);
    int nEv = s.harmonizer.processEvents(s.rawEvBuf.data(), nRaw, s.evBuf.data(), kMaxMidiEvents);
    if (nEv < kMaxMidiEvents) {
        nEv += s.harmonizer.panic(s.evBuf.data() + nEv, kMaxMidiEvents - nEv, 0);
    }
    s.synth.allNotesOff();
    s.lastMidiCount = nEv;
    for (int i = 0; i < nEv; ++i) {
        const auto& ev = s.evBuf[static_cast<size_t>(i)].ev;
        s.packedMidi[static_cast<size_t>(i * kMidiEventStride + 0)] = static_cast<int32_t>(ev.type);
        s.packedMidi[static_cast<size_t>(i * kMidiEventStride + 1)] = ev.channel;
        s.packedMidi[static_cast<size_t>(i * kMidiEventStride + 2)] = ev.note;
        s.packedMidi[static_cast<size_t>(i * kMidiEventStride + 3)] = ev.value;
        s.packedMidi[static_cast<size_t>(i * kMidiEventStride + 4)] = 0;
    }
    refreshTelemetrySnapshot(s);
    return nEv;
}

FM_EXPORT int fm_process(const float* inMono, float* outL, float* outR, int numSamples) {
    auto& s = getState();
    if (!s.initialized || numSamples <= 0) return 0;

    std::memset(outL, 0, static_cast<size_t>(numSamples) * sizeof(float));
    std::memset(outR, 0, static_cast<size_t>(numSamples) * sizeof(float));

    if (!s.engine.isReady()) return 0;

    const bool bleedEn = s.bleedCanceller.isEnabled();
    const bool addDry = s.dryThru && !bleedEn;

    int totalMidi = 0;
    int offset = 0;
    float localBuf[512];

    while (offset < numSamples) {
        const int chunkN = std::min(512, numSamples - offset);
        const float* inChunk = inMono + offset;
        float* oL = outL + offset;
        float* oR = outR + offset;

        // 1. Copy raw un-gained mic input into zero-alloc stack buffer
        std::memcpy(localBuf, inChunk, static_cast<size_t>(chunkN) * sizeof(float));

        // 2. Speaker-Safe Stereo NLMS + Room-Reverb Bleed Cancellation BEFORE Input Gain!
        //    (Changing the Input Gain dial never shatters the learned acoustic room path.)
        if (bleedEn && !s.tunerMode) {
            s.bleedCanceller.processMicBlock(localBuf, chunkN);
            const float effGain = std::max(0.25f, s.smoothInputGain);
            const float fl = s.bleedCanceller.getBleedGateFloorRms() * effGain;
            s.engine.setDynamicBleedGateFloorRms(fl);
        } else {
            s.engine.setDynamicBleedGateFloorRms(0.0f);
        }

        // 3. Click-free per-sample smoothed Input Gain
        if (std::abs(s.inputGain - 1.0f) > 1e-4f || std::abs(s.smoothInputGain - 1.0f) > 1e-4f) {
            const float targetG = s.inputGain;
            const float alpha = s.gainSmoothCoeff;
            float g = s.smoothInputGain;
            for (int i = 0; i < chunkN; ++i) {
                g += alpha * (targetG - g);
                localBuf[i] = std::clamp(localBuf[i] * g, -1.0f, 1.0f);
            }
            s.smoothInputGain = g;
        }

        // 3b. Built-in Mute Pro Chromatic Tuner mode (both Guitar E2..E4 and Vocal C2..C6!)
        if (s.tunerMode) {
            s.engine.processBlockTunerOnly(localBuf, chunkN, s.lastTuner);
            offset += chunkN;
            continue;
        }
        s.lastTuner.detected = false;

        // 4. Neural guitar-to-MIDI engine
        const int nRaw = s.engine.processBlock(localBuf, chunkN, s.rawEvBuf.data(), kMaxMidiEvents);

        // 5. Zero-latency polyphonic in-key MPE Harmonizer
        const int nEv = s.harmonizer.processEvents(s.rawEvBuf.data(), nRaw, s.evBuf.data(), kMaxMidiEvents);

        // Propagate sub-hop NoteOn onset-age pullback to same-hop pre-NoteOn MPE PitchBend/CC74/re-attack NoteOff
        float effPullback[kMaxMidiEvents]{};
        float chanPullback[17]{};
        int chanSample[17];
        for (int c = 0; c < 17; ++c) chanSample[c] = -1;
        for (int i = nEv - 1; i >= 0; --i) {
            const auto& m = s.evBuf[static_cast<size_t>(i)].ev;
            const int ch = std::clamp(m.channel, 1, 16);
            const int smp = s.evBuf[static_cast<size_t>(i)].sampleOffset;
            if (m.type == fretmidi::MidiStateMachine::EventType::NoteOn && m.pullbackSec > 0.0f) {
                chanPullback[ch] = std::max(chanPullback[ch], m.pullbackSec);
                chanSample[ch] = smp;
                effPullback[i] = chanPullback[ch];
            } else if (chanSample[ch] == smp && chanPullback[ch] > 0.0f) {
                effPullback[i] = chanPullback[ch];
            } else {
                effPullback[i] = m.pullbackSec;
                if (chanSample[ch] != smp) chanPullback[ch] = 0.0f;
            }
        }

        // 6. Sample-accurate MIDI dispatch into PreviewSynth + pack Web MIDI output
        int synthPos = 0;
        for (int i = 0; i < nEv; ++i) {
            const int evSample = std::clamp(s.evBuf[static_cast<size_t>(i)].sampleOffset, synthPos, chunkN);
            if (evSample > synthPos) {
                s.synth.renderAndAdd(oL + synthPos, oR + synthPos, evSample - synthPos);
                synthPos = evSample;
            }
            const auto& ev = s.evBuf[static_cast<size_t>(i)].ev;
            s.synth.handleMidiEvent(ev);
            if (totalMidi < kMaxMidiEvents) {
                const double exactSample = static_cast<double>(offset + evSample)
                                         - static_cast<double>(effPullback[i]) * s.sampleRate;
                const double micros = std::clamp(exactSample * 1e6 / s.sampleRate, -50000.0, 1000000.0);
                s.packedMidi[static_cast<size_t>(totalMidi * kMidiEventStride + 0)] = static_cast<int32_t>(ev.type);
                s.packedMidi[static_cast<size_t>(totalMidi * kMidiEventStride + 1)] = ev.channel;
                s.packedMidi[static_cast<size_t>(totalMidi * kMidiEventStride + 2)] = ev.note;
                s.packedMidi[static_cast<size_t>(totalMidi * kMidiEventStride + 3)] = ev.value;
                s.packedMidi[static_cast<size_t>(totalMidi * kMidiEventStride + 4)] = static_cast<int32_t>(std::lround(micros));
                ++totalMidi;
            }
        }
        if (synthPos < chunkN) {
            s.synth.renderAndAdd(oL + synthPos, oR + synthPos, chunkN - synthPos);
        }

        // 7. Optional dry guitar/mic monitoring (strictly disabled in Speaker-Safe mode!) + C2 soft limiter
        const float targetDry = addDry ? s.dryGain : 0.0f;
        if (targetDry > 1e-4f || s.smoothDryGain > 1e-4f) {
            const float alpha = s.gainSmoothCoeff;
            float dg = s.smoothDryGain;
            for (int i = 0; i < chunkN; ++i) {
                dg += alpha * (targetDry - dg);
                const float d = localBuf[i] * dg;
                oL[i] = softLimitMaster(oL[i] + d);
                oR[i] = softLimitMaster(oR[i] + d);
            }
            s.smoothDryGain = (dg < 1e-6f && targetDry == 0.0f) ? 0.0f : dg;
        } else {
            s.smoothDryGain = 0.0f;
            for (int i = 0; i < chunkN; ++i) {
                oL[i] = softLimitMaster(oL[i]);
                oR[i] = softLimitMaster(oR[i]);
            }
        }

        // 8. Push exact speaker-drive stereo synth reference for NLMS canceller (Pattern B Step 2)
        if (bleedEn) {
            s.bleedCanceller.pushSynthReference(oL, oR, chunkN);
        }

        offset += chunkN;
    }

    s.lastMidiCount = totalMidi;
    refreshTelemetrySnapshot(s);
    return totalMidi;
}

FM_EXPORT const float* fm_get_telemetry_ptr() {
    return getState().telemetry.data();
}

FM_EXPORT const int32_t* fm_get_midi_out_ptr() {
    return getState().packedMidi.data();
}

FM_EXPORT int fm_get_midi_out_count() {
    return getState().lastMidiCount;
}
