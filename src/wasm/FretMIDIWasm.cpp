/**
 * FretMIDI Live WebAssembly Bridge (Zero-Alloc AudioWorklet Engine).
 *
 * Wraps the exact C++ GuitarMidiEngine (CausalAutoLeveler + 60-ch CausalFrontend +
 * StreamingNet + MidiStateMachine) and PreviewSynth (Warm Rhodes, Lush Pad, Sub Bass)
 * behind a minimal C ABI for real-time browser AudioWorklet + Web MIDI execution.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "dsp/GuitarMidiEngine.h"
#include "dsp/PreviewSynth.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define FM_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define FM_EXPORT extern "C"
#endif

namespace {

// Compact fixed-size telemetry layout shared via linear memory with JS AudioWorklet!
// Float32 layout (32 floats = 128 bytes):
//   [0] rawRms
//   [1] autoLevelGain
//   [2] brightness
//   [3] activeCount
//   [4..9]   voice[0..5].active (0 or 1)
//   [10..15] voice[0..5].midiNote (guitar fret pitch, or -1)
//   [16..21] voice[0..5].stringIndex (0..5, or -1)
//   [22..27] voice[0..5].bendSemitones
//   [28..33] voice[0..5].velocity (0..1)
//   [34..39] voice[0..5].articulation (0=Norm, 1=HO/PO, 2=Slide, 3=Mute)
constexpr int kTelemetryFloats = 40;

// Compact packed MIDI event buffer for Web MIDI API output (4 ints per event):
//   [4*k + 0] = type (0=NoteOn, 1=NoteOff, 2=PitchBend, 3=ChannelPressure, 4=TimbreCC74)
//   [4*k + 1] = channel (1..16)
//   [4*k + 2] = note (or 14-bit pitch bend 0..16383)
//   [4*k + 3] = value (velocity / pressure / CC74)
constexpr int kMaxMidiEvents = fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS;

struct WasmState {
    fretmidi::GuitarMidiEngine engine;
    fretmidi::PreviewSynth synth;
    std::array<fretmidi::GuitarMidiEngine::TimestampedMidiEvent, kMaxMidiEvents> evBuf{};
    std::array<int32_t, kMaxMidiEvents * 4> packedMidi{};
    std::array<float, kTelemetryFloats> telemetry{};
    int lastMidiCount{0};
    bool dryThru{false};
    float dryGain{0.35f};
    float inputGain{1.0f};
    bool initialized{false};
};

WasmState& getState() {
    static WasmState s;
    return s;
}

void applyWebV14ModeConfig(fretmidi::MidiStateMachine::Config& cfg, bool studio) {
    cfg.studioMode = studio;
    cfg.onsetThresh = studio ? 0.28f : 0.22f;
    cfg.frameOnThresh = 0.69f;
    cfg.frameOffThresh = 0.48f;
    cfg.offHoldFrames = studio ? 1 : 2;
    cfg.reopenCooldownFrames = 4;
    cfg.chordStrumFrameDrop = studio ? 0.04f : 0.06f;
    cfg.chordChangeReattackDrop = 0.0f;
    cfg.reattackThresh = 0.48f;
    cfg.reattackMinAgeFrames = 7;
    cfg.reattackProbThresh = 0.44f;
    cfg.reattackProbCrossBoost = 0.0f;
    cfg.ageScale = 0.95f;
    cfg.studioConfirmVetoFp = studio ? 0.40f : 0.34f;
}

void applyDefaultLiveConfig(fretmidi::GuitarMidiEngine& eng) {
    auto cfg = eng.getConfig();
    cfg.bendMode = fretmidi::MidiStateMachine::BendMode::MPE;
    cfg.bendDeadzoneCents = 18.0f;
    cfg.emitTimbreCC74 = true;
    cfg.pressureMode = fretmidi::MidiStateMachine::PressureMode::Dynamics;
    cfg.hexMode = true;
    cfg.hexStringMpe = true;
    applyWebV14ModeConfig(cfg, false);
    eng.setConfig(cfg);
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
    s.engine.prepare(sr, bs);
    applyDefaultLiveConfig(s.engine);
    s.synth.prepare(sr);
    s.synth.setPatch(fretmidi::PreviewSynth::Patch::WarmRhodes);
    s.synth.setPitchBendRange(48);
    s.telemetry.fill(0.0f);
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
        s.synth.reset();
    }
    return ok ? 1 : 0;
}

FM_EXPORT int fm_get_arch_version() {
    return getState().engine.getArchVersion();
}

FM_EXPORT void fm_reset() {
    auto& s = getState();
    s.engine.reset();
    s.synth.reset();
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

FM_EXPORT void fm_set_studio(int enable) {
    auto& s = getState();
    auto cfg = s.engine.getConfig();
    applyWebV14ModeConfig(cfg, enable != 0);
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_gate_db(float gateDb) {
    auto& s = getState();
    auto cfg = s.engine.getConfig();
    const float clamped = std::clamp(gateDb, -75.0f, -20.0f);
    cfg.noiseGateRms = std::pow(10.0f, clamped / 20.0f);
    cfg.releaseGateRms = cfg.noiseGateRms * 0.5f;
    s.engine.setConfig(cfg);
}

FM_EXPORT void fm_set_dry_thru(int enable) {
    getState().dryThru = (enable != 0);
}

FM_EXPORT void fm_set_input_gain_db(float gainDb) {
    const float g = std::clamp(gainDb, -12.0f, 18.0f);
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
    int nEv = s.engine.panicAllNotesOff(s.evBuf.data(), kMaxMidiEvents);
    s.synth.allNotesOff();
    s.lastMidiCount = nEv;
    for (int i = 0; i < nEv; ++i) {
        const auto& ev = s.evBuf[static_cast<size_t>(i)].ev;
        s.packedMidi[static_cast<size_t>(i * 4 + 0)] = static_cast<int32_t>(ev.type);
        s.packedMidi[static_cast<size_t>(i * 4 + 1)] = ev.channel;
        s.packedMidi[static_cast<size_t>(i * 4 + 2)] = ev.note;
        s.packedMidi[static_cast<size_t>(i * 4 + 3)] = ev.value;
    }
    return nEv;
}

FM_EXPORT int fm_process(const float* inMono, float* outL, float* outR, int numSamples) {
    auto& s = getState();
    if (!s.initialized || numSamples <= 0) return 0;

    std::memset(outL, 0, static_cast<size_t>(numSamples) * sizeof(float));
    std::memset(outR, 0, static_cast<size_t>(numSamples) * sizeof(float));

    if (!s.engine.isReady()) return 0;

    // Apply optional manual input trim (usually 0 dB thanks to CausalAutoLeveler!)
    float localBuf[512];
    const float* feedPtr = inMono;
    if (std::abs(s.inputGain - 1.0f) > 1e-4f && numSamples <= 512) {
        for (int i = 0; i < numSamples; ++i) {
            localBuf[i] = std::clamp(inMono[i] * s.inputGain, -1.0f, 1.0f);
        }
        feedPtr = localBuf;
    }

    const int nEv = s.engine.processBlock(feedPtr, numSamples, s.evBuf.data(), kMaxMidiEvents);
    s.lastMidiCount = nEv;

    for (int i = 0; i < nEv; ++i) {
        const auto& ev = s.evBuf[static_cast<size_t>(i)].ev;
        s.synth.handleMidiEvent(ev);
        s.packedMidi[static_cast<size_t>(i * 4 + 0)] = static_cast<int32_t>(ev.type);
        s.packedMidi[static_cast<size_t>(i * 4 + 1)] = ev.channel;
        s.packedMidi[static_cast<size_t>(i * 4 + 2)] = ev.note;
        s.packedMidi[static_cast<size_t>(i * 4 + 3)] = ev.value;
    }

    s.synth.renderAndAdd(outL, outR, numSamples);

    if (s.dryThru) {
        const float dg = s.dryGain;
        for (int i = 0; i < numSamples; ++i) {
            const float d = feedPtr[i] * dg;
            outL[i] = std::clamp(outL[i] + d, -1.0f, 1.0f);
            outR[i] = std::clamp(outR[i] + d, -1.0f, 1.0f);
        }
    }

    // Update lightweight UI telemetry snapshot
    s.telemetry[0] = s.engine.getLastHopRms();
    s.telemetry[1] = s.engine.getAutoLevelGain();
    s.telemetry[2] = s.engine.getLastBrightness();
    const auto voices = s.engine.getActiveVoices();
    int activeCnt = 0;
    for (int k = 0; k < 6; ++k) {
        const auto& v = voices[static_cast<size_t>(k)];
        s.telemetry[4 + k] = v.active ? 1.0f : 0.0f;
        s.telemetry[10 + k] = v.active ? static_cast<float>(v.midiNote) : -1.0f;
        s.telemetry[16 + k] = v.active ? static_cast<float>(v.stringIndex) : -1.0f;
        s.telemetry[22 + k] = v.active ? v.bendSemitones : 0.0f;
        s.telemetry[28 + k] = v.active ? v.velocity : 0.0f;
        s.telemetry[34 + k] = v.active ? static_cast<float>(v.articulation) : 0.0f;
        if (v.active) activeCnt++;
    }
    s.telemetry[3] = static_cast<float>(activeCnt);

    return nEv;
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
