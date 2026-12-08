// Felt Live WebAssembly Bridge (Zero-Alloc AudioWorklet Engine, Unified 14-Function C ABI).
#include "dsp/FeltEngineBinding.h"
#include <cstdlib>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define FM_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define FM_EXPORT extern "C"
#endif

namespace {

constexpr int kTelemetryFloats = 80;
constexpr int kMaxMidiEvents = fretmidi::GuitarMidiEngine::MAX_OUT_EVENTS;
constexpr int kMidiStride = 5;

struct WasmState {
    fretmidi::GuitarMidiEngine engine;
    fretmidi::MidiHarmonizer harmonizer;
    fretmidi::PreviewSynth synth;
    fretmidi::SynthBleedCanceller bleedCanceller;
    fretmidi::AutoKeyTracker autoKey;
    std::array<float, fretmidi::kNumParams> params{};
    std::array<fretmidi::GuitarMidiEngine::TimestampedMidiEvent, kMaxMidiEvents> rawEvBuf{}, evBuf{};
    std::array<int32_t, kMaxMidiEvents * kMidiStride> packedMidi{};
    std::array<float, kTelemetryFloats> telemetry{};
    fretmidi::MidiStateMachine::Config lastCfg{};
    fretmidi::GuitarMidiEngine::TunerReading lastTuner{};
    double sampleRate{48000.0};
    float inputGain{1.0f}, smoothInputGain{1.0f}, smoothDryGain{0.0f}, gainSmoothCoeff{0.004f};
    int lastMidiCount{0};
    bool hasCfg{false}, tunerMode{false}, initialized{false};
};

WasmState& state() noexcept { static WasmState s; return s; }

void syncParams(WasmState& s) noexcept {
    auto cfg = s.engine.getConfig();
    fretmidi::applyParamsToDsp(s.params, false, 0.0f, cfg, s.harmonizer, s.synth, s.bleedCanceller);
    if (!s.bleedCanceller.isEnabled()) s.engine.setDynamicBleedGateFloorRms(0.0f);
    if (!s.hasCfg || !(cfg == s.lastCfg)) { s.engine.setConfig(cfg); s.lastCfg = cfg; s.hasCfg = true; }
    s.inputGain = std::pow(10.0f, s.params[static_cast<size_t>(fretmidi::ParamId::InputGainDb)] / 20.0f);
}

void clearTelemetry(WasmState& s) noexcept {
    s.telemetry.fill(0.0f);
    std::fill_n(s.telemetry.data() + 10, 12, -1.0f);
    std::fill_n(s.telemetry.data() + 43, 12, -1.0f);
}

void refreshTelemetry(WasmState& s) noexcept {
    s.telemetry[0] = s.engine.getLastHopRms();
    s.telemetry[1] = s.engine.getAutoLevelGain();
    s.telemetry[2] = s.engine.getLastBrightness();
    const auto voices = s.engine.getActiveVoices();
    int actCnt = 0, actMidis[6]{};
    float actVels[6]{};
    for (int k = 0; k < 6; ++k) {
        const auto& v = voices[static_cast<size_t>(k)];
        const int midis[2] = {v.midiNote, v.emittedMidiNote};
        const int midi = midis[static_cast<size_t>(v.emittedMidiNote > 0)];
        const float actF = static_cast<float>(v.active), offF = 1.0f - actF;
        s.telemetry[4 + k]  = actF;
        s.telemetry[10 + k] = actF * static_cast<float>(midi) - offF;
        s.telemetry[16 + k] = actF * static_cast<float>(v.stringIndex) - offF;
        s.telemetry[22 + k] = actF * v.bendSemitones;
        s.telemetry[28 + k] = actF * v.velocity;
        s.telemetry[34 + k] = actF * static_cast<float>(v.articulation);
        if (v.active) { actMidis[actCnt] = midi; actVels[actCnt] = v.velocity; ++actCnt; }
    }
    s.telemetry[3]  = static_cast<float>(actCnt);
    s.telemetry[40] = s.bleedCanceller.getLastEchoReductionDb();
    s.telemetry[41] = static_cast<float>(s.bleedCanceller.isDelayLocked());
    int harmNotes[12]{};
    const int harmCount = s.harmonizer.getActiveHarmonyNotes(harmNotes, 12);
    s.telemetry[42] = static_cast<float>(harmCount);
    std::fill_n(s.telemetry.data() + 43, 12, -1.0f);
    for (int k = 0; k < harmCount; ++k) s.telemetry[43 + k] = static_cast<float>(harmNotes[k]);
    s.telemetry[55] = static_cast<float>(s.synth.getActiveVoiceCount());
    s.telemetry[56] = static_cast<float>(s.lastTuner.detected);
    s.telemetry[57] = s.lastTuner.freqHz;
    s.telemetry[58] = static_cast<float>(s.lastTuner.midiNote);
    s.telemetry[59] = s.lastTuner.cents;
    if (actCnt > 0) s.autoKey.step(actMidis, actVels, actCnt);
    s.telemetry[60] = static_cast<float>(s.autoKey.valid);
    s.telemetry[61] = static_cast<float>(s.autoKey.root);
    s.telemetry[62] = static_cast<float>(s.autoKey.minor);
    char chordBuf[16]{};
    if (actCnt >= 2) fretmidi::detectChordText(actMidis, actCnt, chordBuf);
    for (int c = 0; c < 16; ++c) s.telemetry[63 + c] = static_cast<float>(static_cast<uint8_t>(chordBuf[c]));
}

} // namespace

FM_EXPORT void* fm_alloc(int nBytes) { return std::malloc(static_cast<size_t>(std::max(1, nBytes))); }
FM_EXPORT void fm_free(void* ptr) { std::free(ptr); }

FM_EXPORT int fm_init(double sampleRate, int maxBlockSize) {
    auto& s = state();
    const double srs[2] = {48000.0, sampleRate};
    s.sampleRate = srs[static_cast<size_t>(sampleRate > 8000.0)];
    for (size_t i = 0; i < fretmidi::kNumParams; ++i) s.params[i] = fretmidi::kParamSpecs[i].defVal;
    s.params[static_cast<size_t>(fretmidi::ParamId::SynthMkgee)] = 1.0f;
    s.params[static_cast<size_t>(fretmidi::ParamId::EmitPressure)] = 1.0f;
    s.tunerMode = s.hasCfg = false;
    s.lastTuner = {}; s.autoKey = {};
    s.inputGain = s.smoothInputGain = 1.0f; s.smoothDryGain = 0.0f;
    s.gainSmoothCoeff = 1.0f - std::exp(-1.0f / static_cast<float>(std::max(1.0, 0.015 * s.sampleRate)));
    s.engine.prepare(s.sampleRate, std::clamp(maxBlockSize, 64, 4096));
    s.harmonizer.reset();
    s.synth.prepare(s.sampleRate);
    s.bleedCanceller.prepare(s.sampleRate);
    s.bleedCanceller.setAggressiveness(0.92f);
    syncParams(s); clearTelemetry(s);
    s.lastMidiCount = 0; s.initialized = true;
    return 1;
}

FM_EXPORT void fm_reset() {
    auto& s = state();
    s.engine.reset(); s.harmonizer.reset(); s.synth.reset(); s.bleedCanceller.reset();
    clearTelemetry(s); s.lastMidiCount = 0;
}

FM_EXPORT int fm_load_weights(const uint8_t* ptr, int nBytes) {
    if (!ptr || nBytes <= 0 || !state().engine.loadWeights(ptr, static_cast<size_t>(nBytes))) return 0;
    fm_reset();
    return 1;
}

FM_EXPORT int fm_get_arch_version() { return state().engine.getArchVersion(); }

FM_EXPORT void fm_set_param(int paramId, float rawValue) {
    if (static_cast<unsigned>(paramId) >= fretmidi::kNumParams) return;
    auto& s = state();
    const auto idx = static_cast<size_t>(paramId);
    const float parsed = fretmidi::kParamSpecs[idx].parse(rawValue);
    const bool modeFlip = (static_cast<fretmidi::ParamId>(paramId) == fretmidi::ParamId::InputMode) && ((parsed > 0.5f) != (s.params[idx] > 0.5f));
    s.params[idx] = parsed;
    if (static_cast<fretmidi::ParamId>(paramId) == fretmidi::ParamId::BendMode)
        s.params[static_cast<size_t>(fretmidi::ParamId::HexStringMpe)] = static_cast<float>(parsed >= 1.5f);
    if (modeFlip) {
        s.params[static_cast<size_t>(fretmidi::ParamId::PadFreeze)] = 0.0f;
        s.engine.reset(); s.harmonizer.reset(); s.synth.allNotesOff();
    }
    syncParams(s);
}

FM_EXPORT void fm_set_open_strings(int s0, int s1, int s2, int s3, int s4, int s5) {
    auto& s = state();
    const int notes[6] = {s0, s1, s2, s3, s4, s5};
    s.params[static_cast<size_t>(fretmidi::ParamId::TuningRange)] = 9.0f;
    for (size_t i = 0; i < 6; ++i) {
        const size_t idx = static_cast<size_t>(fretmidi::ParamId::OpenMidi0) + i;
        s.params[idx] = fretmidi::kParamSpecs[idx].parse(static_cast<float>(notes[i]));
    }
    syncParams(s);
}

FM_EXPORT void fm_set_tuner_mode(int enable) {
    auto& s = state();
    const bool want = (enable != 0);
    if (want == s.tunerMode) return;
    s.tunerMode = want; s.lastTuner = {};
    s.engine.resetTunerState();
    if (want) {
        s.params[static_cast<size_t>(fretmidi::ParamId::PadFreeze)] = 0.0f;
        syncParams(s);
        s.engine.reset(); s.harmonizer.reset(); s.synth.allNotesOff();
    }
}

FM_EXPORT int fm_panic() {
    auto& s = state();
    s.params[static_cast<size_t>(fretmidi::ParamId::PadFreeze)] = 0.0f;
    syncParams(s);
    const int nRaw = s.engine.panicAllNotesOff(s.rawEvBuf.data(), kMaxMidiEvents);
    int nEv = s.harmonizer.processEvents(s.rawEvBuf.data(), nRaw, s.evBuf.data(), kMaxMidiEvents);
    if (nEv < kMaxMidiEvents) nEv += s.harmonizer.panic(s.evBuf.data() + nEv, kMaxMidiEvents - nEv, 0);
    s.synth.allNotesOff();
    s.lastMidiCount = nEv;
    for (int i = 0; i < nEv; ++i) {
        const auto& ev = s.evBuf[static_cast<size_t>(i)].ev;
        int32_t* dst = s.packedMidi.data() + i * kMidiStride;
        dst[0] = static_cast<int32_t>(ev.type); dst[1] = ev.channel; dst[2] = ev.note; dst[3] = ev.value; dst[4] = 0;
    }
    refreshTelemetry(s);
    return nEv;
}

FM_EXPORT int fm_process(const float* inMono, float* outL, float* outR, int numSamples) {
    auto& s = state();
    if (!s.initialized || numSamples <= 0) return 0;
    std::memset(outL, 0, static_cast<size_t>(numSamples) * sizeof(float));
    std::memset(outR, 0, static_cast<size_t>(numSamples) * sizeof(float));
    if (!s.engine.isReady()) return 0;

    const bool bleedEn = s.bleedCanceller.isEnabled();
    const float dryParam = s.params[static_cast<size_t>(fretmidi::ParamId::DryLevel)];
    const float drySel[2] = {0.45f * static_cast<float>(s.params[static_cast<size_t>(fretmidi::ParamId::DryThru)] > 0.5f), dryParam};
    const float targetDry = static_cast<float>(!bleedEn && !s.tunerMode) * drySel[static_cast<size_t>(dryParam > 0.005f)];

    int totalMidi = 0;
    float localBuf[512];
    for (int offset = 0; offset < numSamples;) {
        const int chunkN = std::min(512, numSamples - offset);
        float *oL = outL + offset, *oR = outR + offset;
        std::memcpy(localBuf, inMono + offset, static_cast<size_t>(chunkN) * sizeof(float));

        float bleedFloor = 0.0f;
        if (bleedEn && !s.tunerMode) {
            s.bleedCanceller.processMicBlock(localBuf, chunkN);
            bleedFloor = s.bleedCanceller.getBleedGateFloorRms() * std::max(0.25f, s.smoothInputGain);
        }
        s.engine.setDynamicBleedGateFloorRms(bleedFloor);

        float g = s.smoothInputGain;
        for (int i = 0; i < chunkN; ++i) {
            g += s.gainSmoothCoeff * (s.inputGain - g);
            localBuf[i] = std::clamp(localBuf[i] * g, -1.0f, 1.0f);
        }
        s.smoothInputGain = g;

        if (s.tunerMode) {
            s.engine.processBlockTunerOnly(localBuf, chunkN, s.lastTuner);
            offset += chunkN;
            continue;
        }
        s.lastTuner.detected = false;

        const int nRaw = s.engine.processBlock(localBuf, chunkN, s.rawEvBuf.data(), kMaxMidiEvents);
        const int nEv = s.harmonizer.processEvents(s.rawEvBuf.data(), nRaw, s.evBuf.data(), kMaxMidiEvents);

        float effPull[kMaxMidiEvents]{}, chPull[17]{};
        int chSamp[17];
        std::fill(std::begin(chSamp), std::end(chSamp), -1);
        for (int i = nEv - 1; i >= 0; --i) {
            const auto& m = s.evBuf[static_cast<size_t>(i)].ev;
            const int ch = std::clamp(m.channel, 1, 16), smp = s.evBuf[static_cast<size_t>(i)].sampleOffset;
            if (m.type == fretmidi::MidiStateMachine::EventType::NoteOn && m.pullbackSec > 0.0f) {
                chPull[ch] = std::max(chPull[ch], m.pullbackSec);
                chSamp[ch] = smp;
                effPull[i] = chPull[ch];
            } else {
                chPull[ch] *= static_cast<float>(chSamp[ch] == smp);
                const float ps[2] = {m.pullbackSec, chPull[ch]};
                effPull[i] = ps[static_cast<size_t>(chPull[ch] > 0.0f)];
            }
        }

        int synthPos = 0;
        for (int i = 0; i < nEv; ++i) {
            const int evSample = std::clamp(s.evBuf[static_cast<size_t>(i)].sampleOffset, synthPos, chunkN);
            if (evSample > synthPos) { s.synth.renderAndAdd(oL + synthPos, oR + synthPos, evSample - synthPos); synthPos = evSample; }
            const auto& ev = s.evBuf[static_cast<size_t>(i)].ev;
            s.synth.handleMidiEvent(ev);
            if (totalMidi < kMaxMidiEvents) {
                const double exactSmp = static_cast<double>(offset + evSample) - static_cast<double>(effPull[i]) * s.sampleRate;
                int32_t* dst = s.packedMidi.data() + totalMidi * kMidiStride;
                dst[0] = static_cast<int32_t>(ev.type); dst[1] = ev.channel; dst[2] = ev.note; dst[3] = ev.value;
                dst[4] = static_cast<int32_t>(std::lround(std::clamp(exactSmp * 1e6 / s.sampleRate, -50000.0, 1000000.0)));
                ++totalMidi;
            }
        }
        if (synthPos < chunkN) s.synth.renderAndAdd(oL + synthPos, oR + synthPos, chunkN - synthPos);

        float dg = s.smoothDryGain;
        for (int i = 0; i < chunkN; ++i) {
            dg += s.gainSmoothCoeff * (targetDry - dg);
            const float d = localBuf[i] * dg;
            oL[i] = fretmidi::softLimitMaster(oL[i] + d);
            oR[i] = fretmidi::softLimitMaster(oR[i] + d);
        }
        s.smoothDryGain = dg * static_cast<float>(!(dg < 1e-6f && targetDry == 0.0f));
        if (bleedEn) s.bleedCanceller.pushSynthReference(oL, oR, chunkN);
        offset += chunkN;
    }

    s.lastMidiCount = totalMidi;
    refreshTelemetry(s);
    return totalMidi;
}

FM_EXPORT const float* fm_get_telemetry_ptr() { return state().telemetry.data(); }
FM_EXPORT const int32_t* fm_get_midi_out_ptr() { return state().packedMidi.data(); }
FM_EXPORT int fm_get_midi_out_count() { return state().lastMidiCount; }
