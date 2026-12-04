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
// Float32 layout (56 floats = 224 bytes; [0..39] strictly backwards-compatible):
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
constexpr int kTelemetryFloats = 56;

// Compact packed MIDI event buffer for Web MIDI API output (4 ints per event):
//   [4*k + 0] = type (0=NoteOn, 1=NoteOff, 2=PitchBend, 3=ChannelPressure, 4=TimbreCC74)
//   [4*k + 1] = channel (1..16)
//   [4*k + 2] = note (or 14-bit pitch bend 0..16383)
//   [4*k + 3] = value (velocity / pressure / CC74)
constexpr int kMaxMidiEvents = fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS;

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
    std::array<int32_t, kMaxMidiEvents * 4> packedMidi{};
    std::array<float, kTelemetryFloats> telemetry{};
    int lastMidiCount{0};
    bool dryThru{false};
    float dryGain{0.35f};
    float inputGain{1.0f};
    float smoothInputGain{1.0f};
    float gainSmoothCoeff{0.004f};
    float baseGateRms{0.000630957f}; // -64 dBFS default
    bool studioMode{false};
    bool acousticProfile{false};
    bool speakerSafe{false};
    bool initialized{false};
};

WasmState& getState() {
    static WasmState s;
    return s;
}

void applyWebV15ModeConfig(fretmidi::MidiStateMachine::Config& cfg, bool studio, bool acousticProfile) {
    cfg.studioMode = studio;
    cfg.onsetThresh = studio ? 0.25f : 0.18f;
    cfg.frameOnThresh = 0.58f;
    cfg.fastOnsetThresh = 0.44f;
    cfg.softRiseFrameThresh = 0.58f;
    // Smooth live sustain & legato transitions + quiet-pluck responsiveness
    cfg.frameOffThresh = acousticProfile ? 0.30f : 0.32f;
    cfg.offsetThresh = 0.62f;
    cfg.offHoldFrames = 3;
    cfg.reopenCooldownFrames = 3;
    cfg.chordStrumFrameDrop = studio ? 0.04f : 0.06f;
    cfg.chordChangeReattackDrop = 0.0f;
    cfg.reattackThresh = 0.44f;
    cfg.reattackMinAgeFrames = 7;
    cfg.reattackProbThresh = 0.40f;
    cfg.reattackProbCrossBoost = acousticProfile ? 0.20f : 0.12f;
    cfg.hexForceStealMinAge = 8;
    cfg.ageScale = 0.95f;
    cfg.studioConfirmVetoFp = studio ? 0.36f : 0.34f;
    cfg.legatoFrameThresh = acousticProfile ? 0.54f : 0.56f;
    cfg.legatoConfirmFrames = 2;
    cfg.legatoHopoFrameThresh = 0.56f;
    cfg.stepSettledBend = true;
    cfg.stepBendHoldFrames = 3;
    cfg.vocalMelodicAssist = true;
    cfg.releaseGateRms = cfg.noiseGateRms * 0.30f;
}

void applyDefaultLiveConfig(fretmidi::GuitarMidiEngine& eng, bool studio, bool acousticProfile) {
    auto cfg = eng.getConfig();
    cfg.bendMode = fretmidi::MidiStateMachine::BendMode::MPE;
    cfg.bendDeadzoneCents = 18.0f;
    cfg.emitTimbreCC74 = true;
    cfg.pressureMode = fretmidi::MidiStateMachine::PressureMode::Dynamics;
    cfg.hexMode = true;
    cfg.hexStringMpe = true;
    applyWebV15ModeConfig(cfg, studio, acousticProfile);
    eng.setConfig(cfg);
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
    s.studioMode = false;
    s.acousticProfile = false;
    s.speakerSafe = false;
    s.dryThru = false;
    s.inputGain = 1.0f;
    s.smoothInputGain = 1.0f;
    s.gainSmoothCoeff = 1.0f - std::exp(-1.0f / static_cast<float>(std::max(1.0, 0.015 * sr)));

    s.engine.prepare(sr, bs);
    applyDefaultLiveConfig(s.engine, s.studioMode, s.acousticProfile);

    s.harmonizer.reset();

    s.synth.prepare(sr);
    s.synth.setPatch(fretmidi::PreviewSynth::Patch::MkgeeTape);
    s.synth.setPitchBendRange(48);

    s.bleedCanceller.prepare(sr);
    s.bleedCanceller.setEnabled(false);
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

FM_EXPORT void fm_set_harmonizer(int mode, int key, int scale, int customMask, int snapToScale, float mix) {
    auto& s = getState();
    const int m = std::clamp(mode, 0, 8);
    const int k = ((key % 12) + 12) % 12;
    const int sc = std::clamp(scale, 0, 6);
    const uint16_t mask = static_cast<uint16_t>(std::clamp(customMask, 0, 255));
    s.harmonizer.setMode(static_cast<fretmidi::MidiHarmonizer::Mode>(m));
    s.harmonizer.setKey(k);
    s.harmonizer.setScale(static_cast<fretmidi::MidiHarmonizer::Scale>(sc));
    s.harmonizer.setCustomIntervals(mask);
    s.harmonizer.setSnapToScale(snapToScale != 0);
    s.harmonizer.setHarmonyMix(mix);
}

FM_EXPORT void fm_set_speaker_safe(int enable) {
    auto& s = getState();
    s.speakerSafe = (enable != 0);
    s.bleedCanceller.setEnabled(s.speakerSafe);
    if (s.speakerSafe) {
        s.dryThru = false;
    }
    auto cfg = s.engine.getConfig();
    applyWebV15ModeConfig(cfg, s.studioMode, s.acousticProfile);
    if (!s.speakerSafe) {
        cfg.noiseGateRms = s.baseGateRms;
        cfg.releaseGateRms = s.baseGateRms * 0.30f;
    }
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_acoustic_profile(int enable) {
    auto& s = getState();
    s.acousticProfile = (enable != 0);
    auto cfg = s.engine.getConfig();
    applyWebV15ModeConfig(cfg, s.studioMode, s.acousticProfile);
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_studio(int enable) {
    auto& s = getState();
    s.studioMode = (enable != 0);
    auto cfg = s.engine.getConfig();
    applyWebV15ModeConfig(cfg, s.studioMode, s.acousticProfile);
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_gate_db(float gateDb) {
    auto& s = getState();
    auto cfg = s.engine.getConfig();
    const float clamped = std::clamp(gateDb, -75.0f, -20.0f);
    s.baseGateRms = std::pow(10.0f, clamped / 20.0f);
    const float fl = s.bleedCanceller.getBleedGateFloorRms();
    cfg.noiseGateRms = std::max(s.baseGateRms, fl);
    cfg.releaseGateRms = std::max(s.baseGateRms * 0.30f, fl * 0.90f);
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_dry_thru(int enable) {
    auto& s = getState();
    s.dryThru = (enable != 0) && !s.bleedCanceller.isEnabled();
}

FM_EXPORT void fm_set_input_gain_db(float gainDb) {
    const float g = std::clamp(gainDb, -12.0f, 24.0f);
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

FM_EXPORT void fm_set_octave_shift(int oct) {
    auto& s = getState();
    auto cfg = s.engine.getConfig();
    cfg.octaveShift = std::clamp(oct, -2, 2);
    s.engine.setConfig(cfg);
}

FM_EXPORT int fm_panic() {
    auto& s = getState();
    const int nRaw = s.engine.panicAllNotesOff(s.rawEvBuf.data(), kMaxMidiEvents);
    int nEv = s.harmonizer.processEvents(s.rawEvBuf.data(), nRaw, s.evBuf.data(), kMaxMidiEvents);
    if (nEv < kMaxMidiEvents) {
        nEv += s.harmonizer.panic(s.evBuf.data() + nEv, kMaxMidiEvents - nEv, 0);
    }
    s.synth.allNotesOff();
    s.lastMidiCount = nEv;
    for (int i = 0; i < nEv; ++i) {
        const auto& ev = s.evBuf[static_cast<size_t>(i)].ev;
        s.packedMidi[static_cast<size_t>(i * 4 + 0)] = static_cast<int32_t>(ev.type);
        s.packedMidi[static_cast<size_t>(i * 4 + 1)] = ev.channel;
        s.packedMidi[static_cast<size_t>(i * 4 + 2)] = ev.note;
        s.packedMidi[static_cast<size_t>(i * 4 + 3)] = ev.value;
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
        if (bleedEn) {
            s.bleedCanceller.processMicBlock(localBuf, chunkN);
            auto cfg = s.engine.getConfig();
            const float effGain = std::max(0.25f, s.smoothInputGain);
            const float fl = s.bleedCanceller.getBleedGateFloorRms() * effGain;
            cfg.noiseGateRms = std::max(s.baseGateRms, fl);
            cfg.releaseGateRms = std::max(s.baseGateRms * 0.30f, fl * 0.90f);
            s.engine.setConfig(cfg);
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

        // 4. Neural guitar-to-MIDI engine
        const int nRaw = s.engine.processBlock(localBuf, chunkN, s.rawEvBuf.data(), kMaxMidiEvents);

        // 5. Zero-latency polyphonic in-key MPE Harmonizer
        const int nEv = s.harmonizer.processEvents(s.rawEvBuf.data(), nRaw, s.evBuf.data(), kMaxMidiEvents);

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
                s.packedMidi[static_cast<size_t>(totalMidi * 4 + 0)] = static_cast<int32_t>(ev.type);
                s.packedMidi[static_cast<size_t>(totalMidi * 4 + 1)] = ev.channel;
                s.packedMidi[static_cast<size_t>(totalMidi * 4 + 2)] = ev.note;
                s.packedMidi[static_cast<size_t>(totalMidi * 4 + 3)] = ev.value;
                ++totalMidi;
            }
        }
        if (synthPos < chunkN) {
            s.synth.renderAndAdd(oL + synthPos, oR + synthPos, chunkN - synthPos);
        }

        // 7. Optional dry guitar monitoring (strictly disabled in Speaker-Safe mode!) + C2 soft limiter
        if (addDry) {
            const float dg = s.dryGain;
            for (int i = 0; i < chunkN; ++i) {
                const float d = localBuf[i] * dg;
                oL[i] = softLimitMaster(oL[i] + d);
                oR[i] = softLimitMaster(oR[i] + d);
            }
        } else {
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
