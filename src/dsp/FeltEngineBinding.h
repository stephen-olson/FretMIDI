#pragma once

#include "FeltTypes.h"
#include "GuitarMidiEngine.h"
#include "MidiHarmonizer.h"
#include "PreviewSynth.h"
#include "SynthBleedCanceller.h"

namespace fretmidi {

inline void applyParamsToDsp(const std::array<float, kNumParams>& p, bool extraHold, float spkFloorRms,
                             MidiStateMachine::Config& cfg, MidiHarmonizer& harm, PreviewSynth& synth, SynthBleedCanceller& aec) noexcept {
    const auto val = [&](ParamId id) noexcept { return p[static_cast<size_t>(id)]; };
    const bool vocal = val(ParamId::InputMode) > 0.5f, studio = val(ParamId::StudioMode) > 0.5f;
    cfg.vocalMode = vocal;
    cfg.monoMode = vocal || (static_cast<int>(val(ParamId::TrackingMode)) == 1);
    cfg.maxVoices = 6 - 5 * static_cast<int>(cfg.monoMode);
    cfg.studioMode = studio;

    const float baseGate = std::pow(10.0f, val(ParamId::NoiseGateDb) / 20.0f);
    cfg.noiseGateRms = std::max(baseGate, spkFloorRms);
    cfg.releaseGateRms = std::max(baseGate * 0.50f, spkFloorRms * 0.90f);

    const float delta = (0.50f - val(ParamId::Sensitivity)) * 0.28f, stF = static_cast<float>(studio);
    cfg.onsetThresh       = std::clamp(0.20f + 0.02f * stF + delta, 0.10f, 0.72f);
    cfg.frameOnThresh     = std::clamp(0.71f - 0.11f * static_cast<float>(cfg.monoMode) + delta, 0.30f, 0.88f);
    cfg.frameOffThresh    = std::clamp(0.48f + delta * 0.5f, 0.24f, 0.66f);
    cfg.offsetThresh      = std::clamp(0.54f + delta * 0.4f, 0.40f, 0.85f);
    cfg.fastOnsetThresh   = std::clamp(0.52f + delta * 0.7f, 0.26f, 0.82f);
    cfg.legatoFrameThresh = std::clamp(0.90f + delta * 0.5f, 0.64f, 0.98f);
    cfg.reattackThresh     = std::clamp(0.48f + delta * 0.8f, 0.28f, 0.86f);
    cfg.reattackProbThresh = std::clamp(0.38f + delta * 0.8f, 0.20f, 0.82f);
    cfg.ageScale = 1.10f - 0.22f * stF;
    cfg.studioConfirmVetoFp = 0.34f + 0.02f * stF;

    cfg.lowBassFrameDrop = 0.08f; cfg.legatoConfirmFrames = 3; cfg.legatoHopoFrameThresh = 0.64f; cfg.legatoHopoOnsetThresh = 0.10f;
    cfg.legatoHopoConfirmFrames = 2; cfg.legatoHopoWindowFrames = 6; cfg.stepSettledBend = false; cfg.stepBendHoldFrames = 3;
    cfg.reattackProbCrossBoost = 0.12f; cfg.reattackValleyDelta = 0.0f; cfg.reattackArmThresh = 0.16f; cfg.reattackArmRatio = 0.0f;
    cfg.reattackMinAgeFrames = 7; cfg.reopenCooldownFrames = 5; cfg.chordStrumFrameDrop = 0.04f; cfg.crossStrReattackBoost = 0.04f;
    cfg.chordChangeReattackDrop = 0.0f; cfg.offHoldFrames = 2; cfg.lowOnsetHoldFrames = 7; cfg.highOnsetHoldFrames = 5;
    cfg.lowPitchCutoffMidi = 55; cfg.harmonicGhostMargin = 0.46f; cfg.harmonicGhostOpCap = 0.52f; cfg.confirmFrames = 1;
    cfg.octaveConfirmFrames = 1; cfg.octaveConfirmOpBypass = 0.56f; cfg.subOctOpBypass = 0.78f; cfg.swapStealMargin = 0.02f;
    cfg.softRiseFrameThresh = 0.70f; cfg.hexForceStealProb = 0.75f; cfg.hexAltFreeProb = 0.35f; cfg.hexHandPrior = 0.22f;
    cfg.hexChordSpanPen = 0.0f; cfg.hexForceStealMinAge = 8; cfg.fastFrameOnThresh = 1.10f; cfg.fastJointSum = 1.12f;
    cfg.attackHoldFrames = 0; cfg.attackFrameOffThresh = 0.34f; cfg.adaptiveHand = false; cfg.openHighPenMult = 0.85f;
    cfg.rapidRiseFrameThresh = 0.72f; cfg.rapidRiseDelta = 0.48f; cfg.rapidRiseOnsetMin = 0.08f;

    const int rangeIdx = std::clamp(static_cast<int>(val(ParamId::TuningRange)), 0, 9);
    int minOpen = 40;
    for (size_t s = 0; s < 6; ++s) {
        const int ms[2] = {std::clamp(static_cast<int>(std::lround(p[static_cast<size_t>(ParamId::OpenMidi0) + s])), 36, 76),
                           kTunings[static_cast<size_t>(std::min(rangeIdx, 8))].openMidi[s]};
        const int m = ms[static_cast<size_t>(rangeIdx < 9)];
        cfg.tuningOpenMidi[s] = m; minOpen = std::min(minOpen, m);
    }
    const int minNotes[2] = {std::clamp(minOpen, 36, 40), 36};
    cfg.minMidiNote = minNotes[static_cast<size_t>(vocal)];
    cfg.maxMidiNote = 88;

    const int splitIdx = static_cast<int>(val(ParamId::SplitZone));
    if (!vocal && splitIdx == 1) cfg.maxMidiNote = 50;
    else if (!vocal && splitIdx == 2) cfg.minMidiNote = std::max(cfg.minMidiNote, 55);

    const int prof = static_cast<int>(val(ParamId::InputProfile));
    if (prof == 1) {
        cfg.harmonicGhostMargin = 0.50f;
        cfg.releaseGateRms = std::min(cfg.noiseGateRms * 0.90f, cfg.releaseGateRms * 1.26f);
        cfg.onsetThresh = std::clamp(cfg.onsetThresh + 0.03f, 0.16f, 0.80f);
    } else if (prof == 2) cfg.reattackProbCrossBoost = 0.16f;

    static constexpr int kBendRanges[3] = {2, 12, 48};
    static constexpr float kDeadzones[4] = {0.0f, 12.0f, 18.0f, 25.0f}, kQuantAmts[3] = {0.0f, 0.78f, 1.0f};
    cfg.bendMode = static_cast<MidiStateMachine::BendMode>(std::clamp(static_cast<int>(val(ParamId::BendMode)), 0, 2));
    cfg.pitchBendRange = kBendRanges[std::clamp(static_cast<int>(val(ParamId::BendRange)), 0, 2)];
    cfg.bendDeadzoneCents = kDeadzones[std::clamp(static_cast<int>(val(ParamId::BendDeadzone)), 0, 3)];
    cfg.pitchQuantize = kQuantAmts[std::clamp(static_cast<int>(val(ParamId::PitchQuantize)), 0, 2)];
    cfg.baseChannel = std::clamp(static_cast<int>(val(ParamId::MidiChannel)), 1, 16);
    cfg.emitTimbreCC74 = val(ParamId::EmitTimbre) > 0.5f;
    const int presIdx = std::clamp(static_cast<int>(val(ParamId::EmitPressure)), 0, 2);
    cfg.pressureMode = static_cast<MidiStateMachine::PressureMode>(presIdx);
    cfg.emitPressure = (presIdx > 0);
    cfg.octaveShift = std::clamp(static_cast<int>(val(ParamId::OctaveShift)) - 2, -2, 2);
    cfg.velocityMode = static_cast<MidiStateMachine::VelocityMode>(std::clamp(static_cast<int>(val(ParamId::VelocityMode)), 0, 3));
    cfg.sustainHold = (val(ParamId::SustainHold) > 0.5f) || extraHold;
    cfg.bassOctave = val(ParamId::BassOctave) > 0.5f;
    cfg.scaleType = static_cast<MidiStateMachine::ScaleType>(std::clamp(static_cast<int>(val(ParamId::ScaleType)), 0, 7));
    cfg.scaleRoot = std::clamp(static_cast<int>(val(ParamId::ScaleRoot)), 0, 11);
    cfg.hexStringMpe = val(ParamId::HexStringMpe) > 0.5f;
    for (size_t s = 0; s < 6; ++s)
        cfg.stringMode[s] = static_cast<MidiStateMachine::StringMode>(std::clamp(static_cast<int>(p[static_cast<size_t>(ParamId::StrMode0) + s]), 0, 3));

    uint32_t synthMask = 0u;
    for (size_t i = 0; i < 5; ++i) synthMask |= static_cast<uint32_t>(p[static_cast<size_t>(ParamId::SynthMkgee) + i] > 0.5f) << static_cast<unsigned>(i);
    synth.setPatchMask(synthMask);
    synth.setPitchBendRange(cfg.pitchBendRange); harm.setPitchBendRange(cfg.pitchBendRange);
    synth.setSpaceAmount(val(ParamId::SynthSpace));         synth.setReverbTone(val(ParamId::SynthReverbTone));
    synth.setShimmerAmount(val(ParamId::SynthShimmer));     synth.setShimmerColor(val(ParamId::SynthShimmerColor));
    synth.setToneCutoff(val(ParamId::SynthTone));           synth.setToneResonance(val(ParamId::SynthRes));
    synth.setDriveAmount(val(ParamId::SynthDrive));         synth.setDriveBias(val(ParamId::SynthDriveBias));
    synth.setWarpAmount(val(ParamId::SynthWarp));           synth.setWarpRate(val(ParamId::SynthWarpRate));
    synth.setDelayAmount(val(ParamId::SynthDelay));         synth.setDelayTime(val(ParamId::SynthDelayTime));
    synth.setSplicerAmount(val(ParamId::SynthSplicer));     synth.setSplicerMode(static_cast<int>(val(ParamId::SynthSplicerMode)));
    synth.setSwellAmount(val(ParamId::SynthSwell));         synth.setGlideAmount(val(ParamId::SynthGlide));
    synth.setBpm(val(ParamId::SynthBpm));                   synth.setMasterMix(val(ParamId::SynthMix));

    const bool splitOn = resolvePlayLayout(vocal, cfg.monoMode, val(ParamId::BassSplit) > 0.5f) == PlayLayout::BassSplit;
    synth.setBassSplit(splitOn); harm.setBassSplitSkipLowStrings(splitOn);
    synth.setFreeze(val(ParamId::PadFreeze) > 0.5f);

    harm.setMode(static_cast<MidiHarmonizer::Mode>(std::clamp(static_cast<int>(val(ParamId::HarmMode)), 0, 10)));
    harm.setKey(std::clamp(static_cast<int>(val(ParamId::HarmKey)), 0, 11));
    harm.setScale(static_cast<MidiHarmonizer::Scale>(std::clamp(static_cast<int>(val(ParamId::HarmScale)), 0, 6)));
    harm.setCustomIntervals(static_cast<uint16_t>(std::clamp(static_cast<int>(std::lround(val(ParamId::HarmIntervals))), 0, 1023)));
    harm.setSnapToScale(val(ParamId::HarmSnap) > 0.5f);
    harm.setHarmonyMix(val(ParamId::HarmMix));
    harm.setVocalRangeClamp(vocal);
    aec.setEnabled(val(ParamId::SpeakerSafe) > 0.5f);
    aec.setVocalMode(vocal);
}

} // namespace fretmidi
