#pragma once

#include "MidiStateMachine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

class PreviewSynth {
public:
    enum class Patch : int { Off = 0, MkgeeTape = 1, SigurBow = 2, SubOrgan = 3, Vangelis = 4, GlassChoir = 5 };

    static constexpr uint32_t MaskNone = 0u, MaskMkgeeTape = 1u << 0, MaskSigurBow = 1u << 1;
    static constexpr uint32_t MaskSubOrgan = 1u << 2, MaskVangelis = 1u << 3, MaskGlassChoir = 1u << 4;
    static constexpr uint32_t MaskAll = MaskMkgeeTape | MaskSigurBow | MaskSubOrgan | MaskVangelis | MaskGlassChoir;
    static constexpr int MAX_SYNTH_VOICES = 24;

    void prepare(double sampleRate) {
        sr = std::max(8000.0, sampleRate); invSr = 1.0f / static_cast<float>(sr);
        const float srF = static_cast<float>(sr), halfSr = 0.5f * srF, invHalfSr = 2.0f * invSr, srRatio = srF / 48000.0f;
        revPreDelSamples = std::clamp(static_cast<int>(0.022f * srF), 32, kPreDelBufSize - 8);
        constexpr float kDiffBase[4] = {142.0f, 211.0f, 173.0f, 257.0f}, kRevBase[4] = {1699.0f, 2293.0f, 2909.0f, 3671.0f};
        constexpr int kDiffMin[4] = {24, 32, 24, 32};
        for (size_t c = 0; c < 4; ++c) {
            diffLen[c] = std::clamp(static_cast<int>(kDiffBase[c] * srRatio), kDiffMin[c], kDiffBufSize - 8);
            revLen[c]  = std::clamp(static_cast<int>(kRevBase[c] * srRatio), 256, kMaxRevTap - 80);
        }
        chorusBase1 = std::clamp(0.0068f * srF, 16.0f, static_cast<float>(kChorusBufSize - 160));
        chorusBase2 = std::clamp(0.0124f * srF, 24.0f, static_cast<float>(kChorusBufSize - 160));
        chorusDepth = std::clamp(0.0026f * srF, 2.0f, std::min(360.0f, static_cast<float>(kChorusBufSize) * 0.22f));
        shimGrainL  = std::clamp(0.064f * srF, 512.0f, static_cast<float>(kShimmerBufSize - 96));
        shimGrainR  = std::clamp(0.077f * srF, 640.0f, static_cast<float>(kShimmerBufSize - 96));
        echoTapL    = std::clamp(0.240f * halfSr, 32.0f, static_cast<float>(kEchoBufSize - 96));
        echoTapR    = std::clamp(0.360f * halfSr, 48.0f, static_cast<float>(kEchoBufSize - 96));
        echoModDepth = std::clamp(0.00038f * halfSr, 0.5f, 36.0f);

        constexpr float kTwoPi = 6.283185307179586f;
        auto lpC = [&](float hz, float dt, float lo, float hi) { return std::clamp(1.0f - std::exp(-kTwoPi * hz * dt), lo, hi); };
        revSendHpCoeff = lpC(185.0f, invSr, 0.002f, 0.14f); revLoopHpCoeff = lpC(170.0f, invSr, 0.002f, 0.12f);
        shimPreLpCoeff = lpC(std::min(4200.0f, srF * 0.19f), invSr, 0.05f, 0.78f);
        shimHpCoeff = lpC(480.0f, invSr, 0.005f, 0.28f); shimLpCoeff = lpC(5200.0f, invSr, 0.05f, 0.80f);
        echoAaLpCoeff = lpC(std::min(0.18f * srF, 7200.0f), invSr, 0.08f, 0.82f);
        chorusLpCoeff = lpC(std::min(5800.0f, srF * 0.28f), invSr, 0.08f, 0.85f);
        driveTiltCoeff = lpC(1250.0f, invSr, 0.02f, 0.45f);
        echoLpCoeff = lpC(2600.0f, invHalfSr, 0.06f, 0.78f); echoHpCoeff = lpC(200.0f, invHalfSr, 0.004f, 0.18f);
        mkDcCoeff = lpC(14.0f, invSr, 0.0003f, 0.02f); masterDcCoeff = lpC(9.5f, invSr, 0.0002f, 0.02f);
        splicerPreLpCoeff = lpC(std::min(4600.0f, srF * 0.20f), invSr, 0.05f, 0.80f);
        splicerSilkLpCoeff = lpC(std::min(3100.0f, srF * 0.15f), invSr, 0.03f, 0.68f);
        splicerOptLpCoeff = lpC(std::min(1900.0f, srF * 0.16f), invSr, 0.02f, 0.55f);
        mkHpCoeff = lpC(235.0f, invSr, 0.004f, 0.14f); mkAirCoeff = lpC(1650.0f, invSr, 0.04f, 0.55f);
        mudF = std::min(0.45f, 2.0f * std::sin(3.14159265f * 250.0f * invSr));
        rosinF = std::min(0.68f, 2.0f * std::sin(3.14159265f * 2250.0f * invSr));

        stealFadeDecay = std::exp(-invSr / 0.0045f); loadSmoothCoeff = 1.0f - std::exp(-(64.0f * invSr) / 0.024f);
        bendSmoothCoeff = std::clamp(1.0f - std::exp(-(64.0f * invSr) / 0.0017f), 0.12f, 0.85f);
        layerFadeCoeff = std::clamp(1.0f - std::exp(-(64.0f * invSr) / 0.006f), 0.05f, 0.65f);
        echoTapSmoothCoeff = std::clamp(1.0f - std::exp(-invHalfSr / 0.010f), 0.001f, 0.08f);
        echoEnergyDecay = std::exp(-invHalfSr / 0.028f); shimEnergyDecay = std::exp(-invSr / 0.018f); revEnergyDecay = std::exp(-invSr / 0.028f);
        svfSmoothCoeff = std::clamp(1.0f - std::exp(-(64.0f * invSr) / 0.0045f), 0.08f, 0.75f);
        splicerAttCoeff = std::clamp(1.0f - std::exp(-invSr / 0.00095f), 0.002f, 0.22f);
        splicerRelCoeff = std::clamp(1.0f - std::exp(-invSr / 0.00195f), 0.001f, 0.12f);
        splicerGrainLen = std::clamp(0.034f * srF, 512.0f, static_cast<float>(kSplicerBufSize - 64));

        mkAtt = 1.0f / (0.0040f * srF); mkDec = std::exp(-invSr / 0.72f); mkRel = std::exp(-invSr / 0.34f);
        tineDec = std::exp(-invSr / 0.120f); pluckDec = std::exp(-invSr / 0.036f);
        bowAttBase = 1.0f / (0.095f * srF); bowHarmAtt = 1.0f / (0.260f * srF); bowRel = std::exp(-invSr / 0.48f); bowBrDec = std::exp(-invSr / 0.17f);
        subAtt = 1.0f / (0.0055f * srF); subDec = std::exp(-invSr / 0.35f); subRel = std::exp(-invSr / 0.24f); filtDec = std::exp(-invSr / 0.16f);
        vangAtt = 1.0f / (0.018f * srF); vangRel = std::exp(-invSr / 0.44f); vangBrAtt = 1.0f / (0.055f * srF);
        glAtt = 1.0f / (0.012f * srF); glDec = std::exp(-invSr / 0.65f); glRel = std::exp(-invSr / 0.48f); glHitDec = std::exp(-invSr / 0.210f);
        fastRelMul = std::exp(-invSr / 0.018f); fbSmoothCoeff = 1.0f - std::exp(-invSr / 0.055f);

        updateMasterToneCoeff();
        smoothSvfA1 = svfA1; smoothSvfA2 = svfA2; smoothSvfA3 = svfA3; smoothSvfResComp = svfResComp;
        reset();
    }

    void reset() {
        voices.fill(Voice{}); chBendSemis.fill(0.0f); chSlide.fill(0.5f); chPressure.fill(0.0f);
        driftPhase = wowPhase = flutterPhase = chorusLfo1 = choirBreathPhase = 0.0f; chorusLfo2 = 0.27f;
        chorusWrite = revPreDelWrite = shimmerWrite = echoWrite = echoDecimToggle = splicerWrite = 0;
        chorusBufL.fill(0.0f); chorusBufR.fill(0.0f);
        chorusLpL = chorusLpR = pinkB0 = pinkB1 = pinkB2 = rosinLp = rosinBp = 0.0f;
        ageCounter = 0; noiseSeed = 0x2468ACE1u;
        mkBusHpL = mkBusHpR = mkBusAirL = mkBusAirR = mkBusDcL = mkBusDcR = 0.0f;
        glBusLpL.fill(0.0f); glBusBpL.fill(0.0f); glBusLpR.fill(0.0f); glBusBpR.fill(0.0f);
        stealFadeL = stealFadeR = stealChL = stealChR = 0.0f; smoothedVoiceLoad = cachedVoiceNorm = 1.0f;
        revPreDelBufL.fill(0.0f); revPreDelBufR.fill(0.0f);
        for (size_t c = 0; c < 4; ++c) {
            diffBuf[c].fill(0.0f); revBuf[c].fill(0.0f); diffWrite[c] = revWrite[c] = 0;
            revLp[c] = revHp[c] = 0.0f; revModPhase[c] = static_cast<float>(c) * 0.23f;
        }
        revSendHpL = revSendHpR = revEnergy = shimEnergy = echoEnergy = echoLfoPhase = 0.0f;
        smoothedFb = 0.58f; smoothedEchoFb = 0.28f;
        shimmerBufL.fill(0.0f); shimmerBufR.fill(0.0f);
        shimPhaseL = 0.0f; shimPhaseR = 0.37f; shim2PhaseL = 0.21f; shim2PhaseR = 0.63f;
        shimPre1L = shimPre1R = shimLp1L = shimLp2L = shimHpL = shimLp1R = shimLp2R = shimHpR = shimSilkPrevL = shimSilkPrevR = 0.0f;
        echoBufL.fill(0.0f); echoBufR.fill(0.0f);
        echoAaL = echoAaR = echoPrevOutL = echoPrevOutR = echoCurOutL = echoCurOutR = echoLpL = echoLpR = echoHpL = echoHpR = 0.0f;
        drivePrevL = drivePrevR = driveTiltLpL = driveTiltLpR = driveDcL = driveDcR = revOutTiltL = revOutTiltR = 0.0f;
        mudLpL = mudBpL = mudLpR = mudBpR = masterLp1L = masterLp2L = masterLp1R = masterLp2R = masterDcL = masterDcR = 0.0f;
        splicerPhase = 0.0f; splicerEnvL = splicerEnvR = 1.0f;
        splicerBufL.fill(0.0f); splicerBufR.fill(0.0f);
        splicerHarmPhL = {0.0f, 0.13f, 0.0f, 0.07f}; splicerHarmPhR = {0.50f, 0.38f, 0.25f, 0.32f};
        splicerPreLpL = splicerPreLpR = splicerSilkLpL = splicerSilkLpR = splicerOptLpL = splicerOptLpR = 0.0f;
        splicerSvfIc1L = splicerSvfIc2L = splicerSvfIc1R = splicerSvfIc2R = splicerApFbL = splicerApFbR = 0.0f;
        splicerSmoothCutL = splicerSmoothCutR = 1200.0f; splicerApL.fill(0.0f); splicerApR.fill(0.0f);
        synthTimeSec = prevOutLevel = 0.0f; freezeEnabled = freezeArmed = false; freezeCaptureEndSec = -1.0f;
        lastLeadMidiF = 60.0f; lastLeadOnTime = -100.0f; chLastMidiF.fill(60.0f); chLastOnTime.fill(-100.0f);
        for (size_t k = 0; k < 5; ++k) layerGain[k] = static_cast<float>((patchMask >> k) & 1u);
    }

    void setPatch(Patch p) { const unsigned idx = static_cast<unsigned>(static_cast<int>(p) - 1); setPatchMask(static_cast<uint32_t>(idx < 5u) * (1u << (idx & 7u))); }
    void setPatchMask(uint32_t mask) { mask &= MaskAll; if (mask == MaskNone && patchMask != MaskNone) allNotesOff(); patchMask = mask; }
    bool isEnabled() const { return patchMask != MaskNone; }

    void setPitchBendRange(int semitones) { bendRangeSemis = static_cast<float>(std::clamp(semitones, 1, 96)); }
    void setSpaceAmount(float amt)   { spaceAmount = std::clamp(amt, 0.0f, 1.0f); }
    void setReverbTone(float amt)    { reverbTone = std::clamp(amt, 0.0f, 1.0f); }
    void setShimmerAmount(float amt) { shimmerAmount = std::clamp(amt, 0.0f, 1.0f); }
    void setShimmerColor(float amt)  { shimmerColor = std::clamp(amt, 0.0f, 1.0f); }
    void setToneCutoff(float amt)    { toneCutoff = std::clamp(amt, 0.0f, 1.0f); updateMasterToneCoeff(); }
    void setToneResonance(float amt) { toneResonance = std::clamp(amt, 0.0f, 1.0f); updateMasterToneCoeff(); }
    void setDriveAmount(float amt)   { driveAmount = std::clamp(amt, 0.0f, 1.0f); }
    void setDriveBias(float amt)     { driveBias = std::clamp(amt, 0.0f, 1.0f); }
    void setWarpAmount(float amt)    { warpAmount = std::clamp(amt, 0.0f, 1.0f); }
    void setWarpRate(float amt)      { warpRate = std::clamp(amt, 0.0f, 1.0f); }
    void setDelayAmount(float amt)   { delayAmount = std::clamp(amt, 0.0f, 1.0f); }
    void setDelayTime(float amt)     { delayTime = std::clamp(amt, 0.0f, 1.0f); }
    void setSplicerAmount(float amt) { splicerAmount = std::clamp(amt, 0.0f, 1.0f); }
    void setSplicerMode(int mode)    { splicerMode = std::clamp(mode, 0, 4); }
    void setSwellAmount(float amt)   { swellAmount = std::clamp(amt, 0.0f, 1.0f); }
    void setGlideAmount(float amt)   { glideAmount = std::clamp(amt, 0.0f, 1.0f); }
    void setBpm(float newBpm)        { bpm = std::clamp(newBpm, 60.0f, 180.0f); }
    void setBassSplit(bool enable)   { bassSplit = enable; }
    void setMasterMix(float mix)     { masterMix = std::clamp(mix, 0.0f, 1.0f); }
    void setMasterGain(float g)      { masterGain = std::clamp(g, 0.0f, 2.0f); }

    void setFreeze(bool enable) {
        if (enable == freezeEnabled) return;
        freezeEnabled = enable;
        if (!enable) {
            freezeArmed = false; freezeCaptureEndSec = -1.0f;
            for (auto& v : voices) if (v.active && v.frozen) { v.frozen = v.fastRel = false; v.releasing = true; }
            return;
        }
        int cnt = 0;
        for (auto& v : voices) if (v.active && !v.releasing && cnt < 12) { v.frozen = true; ++cnt; }
        freezeArmed = (cnt == 0);
        freezeCaptureEndSec = pickF(cnt > 0, -1.0f, synthTimeSec + 0.08f);
    }

    int getActiveVoiceCount() const { int n = 0; for (const auto& v : voices) n += static_cast<int>(v.active); return n; }

    void allNotesOff() {
        freezeEnabled = freezeArmed = false; freezeCaptureEndSec = -1.0f;
        for (auto& v : voices) if (v.active) { v.frozen = false; v.releasing = true; }
    }

    void handleMidiEvent(const MidiStateMachine::MidiEvent& ev) {
        const int ch = std::clamp(ev.channel, 1, 16);
        const size_t cu = static_cast<size_t>(ch);
        switch (ev.type) {
            case MidiStateMachine::EventType::PitchBend:       chBendSemis[cu] = ((static_cast<float>(ev.note) - 8192.0f) / 8191.0f) * bendRangeSemis; break;
            case MidiStateMachine::EventType::TimbreCC74:      chSlide[cu] = std::clamp(static_cast<float>(ev.value) / 127.0f, 0.0f, 1.0f); break;
            case MidiStateMachine::EventType::ChannelPressure: chPressure[cu] = std::clamp(static_cast<float>(ev.value) / 127.0f, 0.0f, 1.0f); break;
            case MidiStateMachine::EventType::NoteOff:
                for (auto& v : voices) if (v.active && !v.frozen && v.channel == ch && v.midiNote == ev.note) v.releasing = true;
                break;
            case MidiStateMachine::EventType::NoteOn: {
                const bool splitLow = bassSplit && (static_cast<unsigned>(ev.stringIndex) <= 1u || (ev.stringIndex < 0 && ch >= 2 && ch <= 3 && ev.note < 52));
                if (patchMask == MaskNone && !splitLow) break;
                bool hadSustaining = false, hasSameChLive = false;
                int sameChSlot = 0, activeOtherPrimary = 0, frozenCount = 0;
                float sameChLiveMidiF = 60.0f;
                uint64_t sameChBestBirth = 0;
                for (int vi = 0; vi < MAX_SYNTH_VOICES; ++vi) {
                    const auto& xv = voices[static_cast<size_t>(vi)];
                    if (!xv.active) continue;
                    if (xv.frozen) { ++frozenCount; hadSustaining = true; continue; }
                    if (!xv.releasing) { hadSustaining = true; activeOtherPrimary += static_cast<int>(xv.channel != ch && xv.channel <= 7); }
                    if (xv.channel == ch && (!xv.releasing || xv.lastMaxEnv > 0.04f || xv.noteAgeSec < 0.05f) && (!hasSameChLive || xv.birthOrder > sameChBestBirth)) {
                        hasSameChLive = true; sameChSlot = vi; sameChBestBirth = xv.birthOrder;
                        sameChLiveMidiF = static_cast<float>(xv.midiNote) + xv.smoothBend + xv.glideSemis;
                    }
                }
                const Voice prevSame = voices[static_cast<size_t>(sameChSlot)];
                if (!hadSustaining) splicerPhase = 0.0f;

                float initGlideSemis = 0.0f;
                if (glideAmount > 0.005f) {
                    float srcMidiF = -1000.0f;
                    if (hasSameChLive) srcMidiF = sameChLiveMidiF;
                    else if (ch <= 7 && activeOtherPrimary == 0 && (synthTimeSec - lastLeadOnTime) > 0.018f && (synthTimeSec - lastLeadOnTime) <= 1.8f) srcMidiF = lastLeadMidiF;
                    else if (chLastOnTime[cu] >= 0.0f && (synthTimeSec - chLastOnTime[cu]) <= 4.0f) srcMidiF = chLastMidiF[cu];
                    if (srcMidiF > -100.0f) initGlideSemis = std::clamp(srcMidiF - (static_cast<float>(ev.note) + chBendSemis[cu]), -24.0f, 24.0f);
                }

                for (auto& v : voices)
                    if (v.active && !v.frozen && ((v.channel == ch && (glideAmount > 0.005f || (v.midiNote == ev.note && !v.releasing))) || (splitLow && v.isSplitBass && !v.releasing)))
                        v.releasing = v.fastRel = true;

                auto& v = voices[static_cast<size_t>(findSlot(ch, ev.note))];
                if (v.active) { stealFadeL += v.lastOutL; stealFadeR += v.lastOutR; stealChL += v.lastChL; stealChR += v.lastChR; }
                v = Voice{};
                v.active = true; v.isSplitBass = splitLow;
                if (freezeEnabled) {
                    if (freezeArmed && freezeCaptureEndSec < 0.0f) { freezeArmed = false; freezeCaptureEndSec = synthTimeSec + 0.14f; }
                    v.frozen = (synthTimeSec <= freezeCaptureEndSec && frozenCount < 12);
                }
                v.channel = ch; v.midiNote = ev.note; v.velocity = std::clamp(static_cast<float>(ev.value) / 127.0f, 0.08f, 1.0f);
                v.smoothBend = chBendSemis[cu]; v.glideSemis = initGlideSemis;
                v.swellPhase = v.swellGain0 = v.swellGain1 = static_cast<float>(swellAmount <= 0.005f);
                chLastMidiF[cu] = static_cast<float>(ev.note) + v.smoothBend; chLastOnTime[cu] = synthTimeSec;
                if (ch <= 7) { lastLeadMidiF = chLastMidiF[cu]; lastLeadOnTime = synthTimeSec; }

                const float initMidiF = std::clamp(static_cast<float>(ev.note) + v.smoothBend + v.glideSemis, 12.0f, 136.0f);
                v.cachedFreq = std::clamp(440.0f * std::pow(2.0f, (initMidiF - 69.0f) / 12.0f), 16.0f, static_cast<float>(sr) * 0.42f);
                v.prevCachedInc = v.cachedInc = std::clamp(v.cachedFreq * invSr, 1e-5f, 0.42f);
                v.birthOrder = ++ageCounter; v.pan = std::clamp((static_cast<float>(ev.note) - 57.0f) / 24.0f, -0.68f, 0.68f);

                if (hasSameChLive && glideAmount > 0.005f) {
                    v.mkP1 = prevSame.mkP1; v.mkP2 = prevSame.mkP2; v.mkP3 = prevSame.mkP3; v.mkP4 = prevSame.mkP4;
                    v.bowP1 = prevSame.bowP1; v.bowP2 = prevSame.bowP2; v.bowP5 = prevSame.bowP5; v.bowPOct = prevSame.bowPOct;
                    v.subP1 = prevSame.subP1; v.subP2 = prevSame.subP2; v.subP3 = prevSame.subP3;
                    v.vangP1 = prevSame.vangP1; v.vangP2 = prevSame.vangP2; v.vangSub = prevSame.vangSub;
                    v.glP1 = prevSame.glP1; v.glP2 = prevSame.glP2; v.glHalo = prevSame.glHalo; v.glBell = prevSame.glBell; v.glCrys = prevSame.glCrys;
                } else {
                    const float phi0 = std::fmod(static_cast<float>(ageCounter) * 0.61803398875f, 1.0f);
                    v.mkP1 = phi0; v.mkP2 = frac1(phi0 + 0.12f); v.bowP1 = frac1(phi0 + 0.17f); v.bowP2 = frac1(phi0 + 0.29f); v.bowP5 = frac1(phi0 + 0.41f);
                    v.subP1 = frac1(phi0 + 0.11f); v.subP2 = frac1(phi0 + 0.23f); v.vangP1 = frac1(phi0 + 0.23f); v.vangP2 = frac1(phi0 + 0.35f);
                    v.glP1 = frac1(phi0 + 0.29f); v.glP2 = frac1(phi0 + 0.41f);
                }
                const float sf = static_cast<float>((ageCounter * 37u) % 100u) * 0.01f;
                v.mkWowOff = sf; v.bowVibPh = frac1(sf * 1.73f); v.choirVibPh = frac1(sf * 2.41f); v.driftOff = frac1(sf * 3.17f);
                v.tineEnv = v.pluckEnv = v.glassEnv = v.filterEnv = v.bowBreathEnv = 1.0f;
                break;
            }
        }
    }

    void renderAndAdd(float* outL, float* outR, int numSamples) {
        if (numSamples <= 0) return;
        synthTimeSec += static_cast<float>(numSamples) * invSr;

        int activeIdx[MAX_SYNTH_VOICES], nActive = 0;
        bool anySplitBass = false;
        for (int idx = 0; idx < MAX_SYNTH_VOICES; ++idx)
            if (voices[static_cast<size_t>(idx)].active) { activeIdx[nActive++] = idx; anySplitBass = anySplitBass || voices[static_cast<size_t>(idx)].isSplitBass; }
        const bool anyActive = (nActive > 0);
        const float stealE = std::abs(stealFadeL) + std::abs(stealFadeR) + std::abs(stealChL) + std::abs(stealChR);
        const float activeLayerGainSum = layerGain[0] + layerGain[1] + layerGain[2] + layerGain[3] + layerGain[4];
        const bool tailsAudible = (revEnergy >= 1e-7f) || (echoEnergy >= 1e-7f) || (shimEnergy >= 1e-7f) || (stealE >= 1e-7f);
        if (patchMask == MaskNone && !anySplitBass && !tailsAudible && (!anyActive || activeLayerGainSum < 1e-4f)) {
            layerGain.fill(0.0f); prevOutLevel = 0.0f; return;
        }

        float targetLayerGain[5];
        for (size_t k = 0; k < 5; ++k) targetLayerGain[k] = static_cast<float>((patchMask >> k) & 1u);
        const bool enMkgee = (targetLayerGain[0] + layerGain[0]) > 1e-4f, enSigur = (targetLayerGain[1] + layerGain[1]) > 1e-4f;
        const bool enSub = (targetLayerGain[2] + layerGain[2]) > 1e-4f || anySplitBass;
        const bool enVang = (targetLayerGain[3] + layerGain[3]) > 1e-4f, enGlass = (targetLayerGain[4] + layerGain[4]) > 1e-4f;

        const float srF = static_cast<float>(sr), nyqClamp = srF * 0.37f, halfSr = srF * 0.5f, rateScale = 0.35f + 3.45f * warpRate;
        constexpr float kTwoPi = 6.283185307179586f;
        const float driftInc = 0.33f * rateScale * invSr, wowInc = 0.54f * rateScale * invSr, flutterInc = 5.65f * (0.70f + 0.85f * warpRate) * invSr;
        const float chLfo1Inc = 0.43f * rateScale * invSr, chLfo2Inc = 0.69f * rateScale * invSr, echoLfoInc = 0.94f * invSr;
        const float shimPhIncL = 1.0f / std::max(128.0f, shimGrainL), shimPhIncR = 1.0f / std::max(128.0f, shimGrainR);

        static constexpr float kRevModHz[4] = {0.29f, 0.37f, 0.43f, 0.53f};
        const float revModInc[4] = {kRevModHz[0] * invSr, kRevModHz[1] * invSr, kRevModHz[2] * invSr, kRevModHz[3] * invSr};
        const float revModDepth = std::clamp(0.00042f * srF, 2.0f, 44.0f);
        const float revDampHz = std::min(srF * 0.40f, 420.0f + 13800.0f * reverbTone * reverbTone + 1200.0f * shimmerAmount);
        const float revDampCoeff = std::clamp(1.0f - std::exp(-kTwoPi * revDampHz * invSr), 0.03f, 0.94f);
        const float effShimPostLp = std::clamp(1.0f - std::exp(-kTwoPi * std::min(srF * 0.40f, 1800.0f + 9800.0f * shimmerColor) * invSr), 0.04f, 0.92f);

        const float targetTapSecL = (0.090f + 0.330f * delayTime) * (132.0f / std::clamp(bpm, 60.0f, 180.0f));
        const float targetTapL = std::clamp(targetTapSecL * halfSr, 32.0f, static_cast<float>(kEchoBufSize - 96));
        const float targetTapR = std::clamp(targetTapSecL * 1.50f * halfSr, 48.0f, static_cast<float>(kEchoBufSize - 96));
        const float targetFb = 0.46f + 0.41f * spaceAmount, targetEchoFb = delayAmount * 0.56f, wetMixScale = 0.72f * spaceAmount;
        const float shimCascadeFb = 0.46f * shimmerAmount, shimFbWeight = 0.54f * shimmerAmount, shimOct2Blend = (0.06f + 1.25f * shimmerColor) * shimmerAmount;
        const float shimDirectGain = (0.54f + 0.46f * spaceAmount) * (1.58f * shimmerAmount + 1.24f * shimmerAmount * shimmerAmount);
        const float revTiltAmt = (2.0f * reverbTone - 1.0f) * 0.58f, echoWet = (0.44f * delayAmount) * (0.88f + 0.24f * driveAmount);
        const float driftScale = 0.06f + 2.35f * warpAmount, effChorusDepth = chorusDepth * (0.20f + 1.25f * warpAmount);
        const float chWetScale = 1.28f * warpAmount, warpDryComp = 1.0f / (1.0f + 0.32f * warpAmount);
        const float preDriveGain = 1.0f + (1.85f + 1.45f * driveBias) * driveAmount, preDriveAsym = 0.26f * (1.0f - driveBias) * driveAmount;
        const float preDriveComp = 1.0f / (1.0f + (0.44f + 0.24f * driveBias) * driveAmount), driveTiltAmt = (2.0f * driveBias - 1.0f) * (0.32f * driveAmount);
        const float lpBlend = std::max(static_cast<float>(toneResonance > 0.04f), std::clamp((1.0f - toneCutoff) / 0.022f, 0.0f, 1.0f));
        const bool runShimmer = (shimmerAmount > 0.002f) || (shimEnergy > 1e-7f);
        const float mudCutAmt = 0.24f - 0.16f * static_cast<float>(patchMask == MaskSubOrgan);

        static constexpr float kLayerSend[5][4] = {{0.62f, 0.86f, 0.54f, 0.52f}, {0.56f, 0.66f, 0.42f, 0.90f}, {1.00f, 0.00f, 0.00f, 0.05f}, {0.72f, 0.44f, 0.32f, 0.62f}, {0.54f, 0.58f, 0.48f, 0.92f}};
        static constexpr int kSub = 64;
        float bDryL[kSub], bDryR[kSub], bChL[kSub], bChR[kSub], bEchoL[kSub], bEchoR[kSub], bRevL[kSub], bRevR[kSub];
        float layL[kSub], layR[kSub], glChoirL[kSub], glChoirR[kSub], bPink[kSub], bRosin[kSub];

        for (int base = 0; base < numSamples; base += kSub) {
            const int subN = std::min(kSub, numSamples - base);
            const float subDt = static_cast<float>(subN), invSubN = 1.0f / subDt;

            float sfL = stealFadeL, sfR = stealFadeR, sfChL = stealChL, sfChR = stealChR;
            uint32_t ns = noiseSeed;
            float pb0 = pinkB0, pb1 = pinkB1, pb2 = pinkB2, rLp = rosinLp, rBp = rosinBp;
            for (int i = 0; i < subN; ++i) {
                bDryL[i] = sfL; bDryR[i] = sfR; sfL *= stealFadeDecay; sfR *= stealFadeDecay;
                bChL[i] = sfChL; bChR[i] = sfChR; sfChL *= stealFadeDecay; sfChR *= stealFadeDecay;
                bEchoL[i] = bEchoR[i] = bRevL[i] = bRevR[i] = 0.0f;
                if (enSigur || enGlass) {
                    ns = ns * 1664525u + 1013904223u;
                    const float w = (static_cast<float>(ns >> 9) * (1.0f / 4194304.0f)) - 1.0f;
                    pb0 = 0.9970f * pb0 + w * 0.0290f; pb1 = 0.9850f * pb1 + w * 0.0325f; pb2 = 0.9500f * pb2 + w * 0.0480f;
                    const float pk = pb0 + pb1 + pb2 + w * 0.18f;
                    bPink[i] = pk; rBp += rosinF * (pk - rLp - 0.34f * rBp); rLp += rosinF * rBp; bRosin[i] = rBp;
                }
            }
            stealFadeL = flushDenorm(sfL); stealFadeR = flushDenorm(sfR); stealChL = flushDenorm(sfChL); stealChR = flushDenorm(sfChR);
            noiseSeed = ns; pinkB0 = pb0; pinkB1 = pb1; pinkB2 = pb2; rosinLp = rLp; rosinBp = rBp;

            wrapUnit(driftPhase, driftInc * subDt); wrapUnit(wowPhase, wowInc * subDt);
            wrapUnit(flutterPhase, flutterInc * subDt); wrapUnit(choirBreathPhase, 0.21f * invSr * subDt);
            const float analogDrift = 0.0020f * driftScale * fastSinUnit(driftPhase);

            float lgPrev[5], lgNext[5], effLayerCount = 0.0f;
            for (size_t k = 0; k < 5; ++k) {
                lgPrev[k] = layerGain[k];
                layerGain[k] = flushDenorm(layerGain[k] + layerFadeCoeff * (targetLayerGain[k] - layerGain[k]), 1e-4f);
                layerGain[k] = std::min(1.0f, layerGain[k] + 1e-4f * static_cast<float>(layerGain[k] > 0.9999f));
                lgNext[k] = layerGain[k]; effLayerCount += lgNext[k];
            }
            const float baseOutLevel = (1.0f / std::pow(std::max(1.0f, effLayerCount), 0.48f)) * masterGain * masterMix;

            auto clearLay = [&]() { std::fill_n(layL, subN, 0.0f); std::fill_n(layR, subN, 0.0f); };
            auto sendLayerStereo = [&](int k) {
                const float gStep = (lgNext[k] - lgPrev[k]) * invSubN;
                float g = lgPrev[k];
                const auto& snd = kLayerSend[k];
                for (int i = 0; i < subN; ++i) {
                    g += gStep;
                    const float l = layL[i] * g, r = layR[i] * g;
                    bDryL[i] += l * snd[0]; bDryR[i] += r * snd[0]; bChL[i] += l * snd[1]; bChR[i] += r * snd[1];
                    bEchoL[i] += l * snd[2]; bEchoR[i] += r * snd[2]; bRevL[i] += l * snd[3]; bRevR[i] += r * snd[3];
                }
            };

            float avgSlide = 0.5f, avgPres = 0.0f, avgVel = 0.7f;
            if (anyActive) {
                float sAcc = 0.0f, pAcc = 0.0f, vAcc = 0.0f;
                const float glMul = pickF(glideAmount <= 0.005f, std::exp(-(subDt * invSr) / (0.006f + 0.34f * glideAmount * glideAmount)), 0.20f);
                const float swInc = pickF(swellAmount <= 0.005f, (subDt * invSr) / (0.035f + 1.15f * swellAmount * swellAmount), 1.0f);
                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    const size_t cu = static_cast<size_t>(v.channel);
                    v.prevCachedInc = v.cachedInc;
                    if (!v.frozen) v.smoothBend += bendSmoothCoeff * (chBendSemis[cu] - v.smoothBend);
                    v.glideSemis = flushDenorm(v.glideSemis * glMul, 1e-4f);
                    v.swellGain0 = v.swellGain1; v.swellPhase = std::min(1.0f, v.swellPhase + swInc);
                    v.swellGain1 = v.swellPhase * v.swellPhase * (3.0f - 2.0f * v.swellPhase);
                    const float midiF = std::clamp(static_cast<float>(v.midiNote) + v.smoothBend + v.glideSemis, 12.0f, 136.0f);
                    v.cachedFreq = std::clamp(440.0f * std::pow(2.0f, (midiF - 69.0f) / 12.0f), 16.0f, srF * 0.42f);
                    v.cachedInc = std::clamp(v.cachedFreq * invSr, 1e-5f, 0.42f);
                    v.noteAgeSec += invSr * subDt;
                    v.lastOutL = v.lastOutR = v.lastChL = v.lastChR = v.lastMaxEnv = 0.0f;
                    sAcc += chSlide[cu]; pAcc += chPressure[cu]; vAcc += v.velocity;
                }
                const float invN = 1.0f / static_cast<float>(nActive);
                avgSlide = sAcc * invN; avgPres = pAcc * invN; avgVel = vAcc * invN;
            }

            if (enMkgee && anyActive) {
                clearLay();
                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (v.isSplitBass) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], pres = chPressure[cu], vel = v.velocity, vel2 = vel * vel;
                    const float cutHz = std::clamp(620.0f + 2600.0f * vel2 + (850.0f + 6200.0f * vel2) * v.tineEnv + 1500.0f * slide + 800.0f * pres, 420.0f, std::min(9200.0f, nyqClamp));
                    const float lpC = fastOnePoleCoeff(cutHz * invSr);
                    const float warble = 1.0f + (0.0044f * driftScale) * fastSinWrap2(wowPhase + v.mkWowOff) + (0.0011f * driftScale) * fastSinWrap2(flutterPhase + v.mkWowOff);
                    const float mkInc0 = std::clamp(v.prevCachedInc * warble, 1e-5f, 0.43f), mkInc1 = std::clamp(v.cachedInc * warble, 1e-5f, 0.43f);
                    const float mkIncStep = (mkInc1 - mkInc0) * invSubN, h2Fade = nyqHarmFade(2.0f * mkInc1), hiFade = nyqHarmFade(4.0f * mkInc1);
                    float pL, pR;
                    stereoPan(v.pan, 0.42f, 0.58f, (0.26f + 0.74f * vel) * 0.42f, pL, pR);
                    const float panV = 0.16f * v.pan, drive = 1.08f + 1.45f * vel2 + 0.55f * pres + 0.35f * driveAmount;
                    const float mod2Base = h2Fade * ((0.34f + 2.25f * vel2 * (0.62f + 0.38f * slide)) * 0.15915494f), mod4Base = hiFade * ((0.14f + 1.55f * vel2) * 0.15915494f);
                    const float chimeGain = hiFade * 0.36f * vel2, pluckGain = hiFade * 0.30f * vel2, relM = pickF(v.fastRel, mkRel, fastRelMul), mkSus = 0.44f + 0.28f * swellAmount;
                    float swG = v.swellGain0, curInc = mkInc0, lastL = 0.0f, lastR = 0.0f;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;
                    float p1 = v.mkP1, p2 = v.mkP2, p3 = v.mkP3, p4 = v.mkP4, lp = v.mkLp, env = v.envMk, tEnv = v.tineEnv, plEnv = v.pluckEnv;
                    bool att = v.mkAttack;
                    for (int i = 0; i < subN; ++i) {
                        curInc += mkIncStep; swG += swStep;
                        const float envS = stepAdsrSustain(env, att, v.releasing, mkAtt, mkSus, mkDec, relM) * swG;
                        wrapUnit(p1, std::min(0.45f, curInc * 0.9974f)); wrapUnit(p2, std::min(0.45f, curInc * 1.0026f));
                        wrapUnit(p3, std::min(0.46f, curInc * 2.0000f)); wrapUnit(p4, std::min(0.46f, curInc * 4.0015f));
                        const float s3 = h2Fade * fastSinUnit(p3), s4 = hiFade * fastSinUnit(p4);
                        const float fmBody = fastSinSigned(p1 + (mod2Base * (0.24f + 0.76f * tEnv)) * s3 + (mod4Base * tEnv) * s4);
                        const float tineChime = (chimeGain * (0.20f + 0.80f * tEnv)) * s4 + (pluckGain * plEnv) * fastSinWrap2(p4 + p3 * 0.5f);
                        const float triA = fastTriUnit(p1), triB = fastTriUnit(p2);
                        lp += lpC * ((0.56f * fmBody + 0.21f * (triA + triB) + 0.24f * s3 * (0.34f + 0.66f * tEnv) + tineChime) - lp);
                        const float preSat = lp * drive, sat = fastTanh(preSat + 0.14f * preSat * preSat) - 0.035f * lp * lp, side = 0.22f * (triA - triB) + tineChime * panV;
                        lastL = (sat + side) * envS * pL; lastR = (sat - side) * envS * pR;
                        layL[i] += lastL; layR[i] += lastR; tEnv *= tineDec; plEnv *= pluckDec;
                    }
                    v.mkP1 = p1; v.mkP2 = p2; v.mkP3 = p3; v.mkP4 = p4; v.mkLp = flushDenorm(lp, 1e-18f);
                    v.envMk = flushDenorm(env, 1e-6f); v.tineEnv = flushDenorm(tEnv, 1e-6f); v.pluckEnv = flushDenorm(plEnv, 1e-6f); v.mkAttack = att;
                    finishVoice(v, lastL, lastR, 0.62f, 0.86f, v.envMk, lgNext[0]);
                }
                for (int i = 0; i < subN; ++i) {
                    mkBusDcL += mkDcCoeff * (layL[i] - mkBusDcL); mkBusDcR += mkDcCoeff * (layR[i] - mkBusDcR);
                    const float cL = layL[i] - mkBusDcL, cR = layR[i] - mkBusDcR;
                    mkBusHpL += mkHpCoeff * (cL - mkBusHpL); mkBusHpR += mkHpCoeff * (cR - mkBusHpR);
                    const float clL = cL - 0.60f * mkBusHpL, clR = cR - 0.60f * mkBusHpR;
                    mkBusAirL += mkAirCoeff * (clL - mkBusAirL); mkBusAirR += mkAirCoeff * (clR - mkBusAirR);
                    layL[i] = clL + 0.40f * (clL - mkBusAirL); layR[i] = clR + 0.40f * (clR - mkBusAirR);
                }
                flushAll(mkBusHpL, mkBusHpR, mkBusAirL, mkBusAirR, mkBusDcL, mkBusDcR);
                sendLayerStereo(0);
            }

            if (enSigur && anyActive) {
                clearLay();
                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (v.isSplitBass) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], pres = chPressure[cu], vel = v.velocity;
                    const float bowOpen = std::min(1.0f, 0.24f + 0.64f * v.bowHarmEnv + 0.44f * pres + 0.30f * slide);
                    const float cutHz = std::clamp(380.0f + 3900.0f * bowOpen * (0.35f + 0.65f * vel), 260.0f, std::min(7000.0f, nyqClamp));
                    const float fB = std::min(0.76f, 2.0f * fastSinUnit(0.5f * cutHz * invSr)), sC = fastOnePoleCoeff(cutHz * 0.85f * invSr);
                    wrapUnit(v.bowVibPh, 4.85f * invSr * subDt);
                    const float vibAmt = 0.0027f * std::clamp((v.noteAgeSec - 0.14f) * 3.0f, 0.0f, 1.0f) * (0.60f + 0.60f * pres);
                    const float vibMul = (1.0f + vibAmt * fastSinUnit(v.bowVibPh)) * (1.0f + 0.55f * analogDrift);
                    const float bInc0 = std::clamp(v.prevCachedInc * vibMul, 1e-5f, 0.43f), bInc1 = std::clamp(v.cachedInc * vibMul, 1e-5f, 0.43f);
                    const float bIncStep = (bInc1 - bInc0) * invSubN, octFade = nyqHarmFade(2.0f * bInc1);
                    const float attStep = bowAttBase * (0.72f + 0.92f * vel + 0.65f * pres), harmStep = bowHarmAtt * (0.70f + 0.65f * pres);
                    const float relM = pickF(v.fastRel, bowRel, fastRelMul), octPres = octFade * (0.28f + 0.30f * pres), rosinPres = 0.040f + 0.090f * pres;
                    float pL, pR, inv1, bInv1Step, inv2, bInv2Step;
                    stereoPan(v.pan, 0.46f, 0.54f, (0.32f + 0.68f * vel) * (0.68f + 0.44f * pres) * 0.78f, pL, pR);
                    initInvRamp(bInc0, bInc1, 0.9956f, invSubN, inv1, bInv1Step);
                    initInvRamp(bInc0, bInc1, 1.0044f, invSubN, inv2, bInv2Step);

                    float p1 = v.bowP1, p2 = v.bowP2, p3 = v.bowP5, pO = v.bowPOct, lp = v.bowLp, bp = v.bowBp, sLp = v.bowSideLp;
                    float env = v.envBow, hEnv = v.bowHarmEnv, brEnv = v.bowBreathEnv, curInc = bInc0, swG = v.swellGain0, lastL = 0.0f, lastR = 0.0f;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;
                    for (int i = 0; i < subN; ++i) {
                        curInc += bIncStep; inv1 += bInv1Step; inv2 += bInv2Step; swG += swStep;
                        const float envS = stepArPair(env, hEnv, v.releasing, attStep, harmStep, relM) * swG;
                        brEnv *= bowBrDec;
                        const float inc1 = std::min(0.45f, curInc * 0.9956f), inc2 = std::min(0.45f, curInc * 1.0044f);
                        wrapUnit(p1, inc1); wrapUnit(p2, inc2); wrapUnit(p3, std::min(0.45f, curInc * 0.9992f)); wrapUnit(pO, std::min(0.46f, curInc * 2.0000f));
                        const float strL = 0.52f * blepSawFast(p1, inc1, inv1) + 0.48f * fastTriUnit(p1), strR = 0.52f * blepSawFast(p2, inc2, inv2) + 0.48f * fastTriUnit(p2);
                        const float srcM = 0.36f * (strL + strR) + 0.24f * fastTriUnit(p3) + (hEnv * octPres) * fastSinUnit(pO) + bRosin[i] * (rosinPres + 0.130f * brEnv);
                        bp += fB * (srcM - lp - 0.80f * bp); lp += fB * bp; sLp += sC * (0.36f * (strL - strR) - sLp);
                        const float wide = sLp * (0.45f + 0.55f * hEnv);
                        lastL = (lp + wide) * envS * pL; lastR = (lp - wide) * envS * pR;
                        layL[i] += lastL; layR[i] += lastR;
                    }
                    v.bowP1 = p1; v.bowP2 = p2; v.bowP5 = p3; v.bowPOct = pO;
                    v.bowLp = flushDenorm(lp, 1e-18f); v.bowBp = flushDenorm(bp, 1e-18f); v.bowSideLp = flushDenorm(sLp, 1e-18f);
                    v.envBow = flushDenorm(env, 1e-6f); v.bowHarmEnv = hEnv; v.bowBreathEnv = flushDenorm(brEnv, 1e-6f);
                    finishVoice(v, lastL, lastR, 0.56f, 0.0f, v.envBow, lgNext[1]);
                }
                sendLayerStereo(1);
            }

            if (enSub && anyActive) {
                clearLay();
                const bool organActive = (targetLayerGain[2] + lgNext[2]) > 1e-4f;
                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!organActive && !v.isSplitBass) continue;
                    const float slide = chSlide[static_cast<size_t>(v.channel)], vel = v.velocity;
                    const float cutHz = std::clamp(165.0f + 1020.0f * vel * (0.26f + 0.74f * v.filterEnv) * (0.55f + 0.45f * slide), 115.0f, std::min(2400.0f, nyqClamp));
                    const float subC = fastOnePoleCoeff(cutHz * invSr), octMul = pickF(v.isSplitBass || v.midiNote >= 48, 1.0f, 0.5f);
                    const float subInc0 = std::clamp(v.prevCachedInc * octMul, 1e-5f, 0.43f), subInc1 = std::clamp(v.cachedInc * octMul, 1e-5f, 0.43f);
                    const float subIncStep = (subInc1 - subInc0) * invSubN, s2Fade = nyqHarmFade(2.0f * subInc1), s3Fade = nyqHarmFade(3.0f * subInc1);
                    const float highTame = std::clamp(1.0f - (static_cast<float>(v.midiNote) - 56.0f) / 28.0f, 0.28f, 1.0f);
                    const float gainMul = (0.30f + 0.70f * vel) * (0.58f + 0.42f * highTame) * pickF(v.isSplitBass, 0.24f, 0.28f);
                    const float relM = pickF(v.fastRel, subRel, fastRelMul);

                    float p1 = v.subP1, p2 = v.subP2, p3 = v.subP3, lp1 = v.subLp1, lp2 = v.subLp2, env = v.envSub, fEnv = v.filterEnv;
                    bool att = v.subAttack;
                    float curInc = subInc0, swG = v.swellGain0, lastS = 0.0f;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;
                    for (int i = 0; i < subN; ++i) {
                        curInc += subIncStep; swG += swStep;
                        const float envS = stepAdsrSustain(env, att, v.releasing, subAtt, 0.92f, subDec, relM) * swG;
                        fEnv *= filtDec;
                        wrapUnit(p1, curInc); wrapUnit(p2, std::min(0.46f, curInc * 2.0f)); wrapUnit(p3, std::min(0.46f, curInc * 3.0f));
                        lp1 += subC * (blepSawFast(p1, curInc, 1.0f / std::max(1e-6f, curInc)) - lp1); lp2 += subC * (lp1 - lp2);
                        const float drawbar = ((s2Fade * 0.16f * fastSinUnit(p2)) + (s3Fade * 0.055f * fastSinUnit(p3))) * highTame;
                        lastS = (0.62f * fastSinUnit(p1) + 0.38f * lp2 + drawbar) * envS * gainMul;
                        if (v.isSplitBass) { bDryL[i] += lastS; bDryR[i] += lastS; bRevL[i] += lastS * 0.04f; bRevR[i] += lastS * 0.04f; }
                        else { layL[i] += lastS; layR[i] += lastS; }
                    }
                    v.subP1 = p1; v.subP2 = p2; v.subP3 = p3;
                    v.subLp1 = flushDenorm(lp1, 1e-18f); v.subLp2 = flushDenorm(lp2, 1e-18f);
                    v.envSub = flushDenorm(env, 1e-6f); v.filterEnv = flushDenorm(fEnv, 1e-6f); v.subAttack = att;
                    finishVoice(v, lastS, lastS, 1.0f, 0.0f, v.envSub, pickF(v.isSplitBass, lgNext[2], 1.0f));
                }
                sendLayerStereo(2);
            }

            if (enVang && anyActive) {
                clearLay();
                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (v.isSplitBass) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], pres = chPressure[cu], vel = v.velocity, vel2 = vel * vel;
                    const float brassShape = std::min(1.0f, 0.20f * vel + v.vangBrassEnv * (0.55f + 0.45f * std::exp(-v.noteAgeSec * 1.25f)));
                    const float cutHz = std::clamp(220.0f + 4100.0f * brassShape * (0.25f + 0.75f * vel2) + 1650.0f * pres + 850.0f * slide, 200.0f, std::min(7400.0f, nyqClamp));
                    const float fSvf = std::min(0.75f, 2.0f * fastSinUnit(0.5f * cutHz * invSr)), fLp2 = std::min(0.84f, fSvf * 1.32f), sC = fastOnePoleCoeff(cutHz * 0.90f * invSr);
                    const float vDrift = 1.0f + 0.0022f * driftScale * fastSinWrap2(driftPhase + v.driftOff);
                    const float vInc0 = std::clamp(v.prevCachedInc * vDrift, 1e-5f, 0.43f), vInc1 = std::clamp(v.cachedInc * vDrift, 1e-5f, 0.43f);
                    const float vIncStep = (vInc1 - vInc0) * invSubN, wideScale = 0.28f * brassShape, relM = pickF(v.fastRel, vangRel, fastRelMul);
                    float pL, pR, inv1, vInv1Step, inv2, vInv2Step;
                    stereoPan(v.pan, 0.52f, 0.38f, (0.34f + 0.66f * vel) * (0.72f + 0.36f * pres) * 0.42f, pL, pR);
                    initInvRamp(vInc0, vInc1, 0.9950f, invSubN, inv1, vInv1Step);
                    initInvRamp(vInc0, vInc1, 1.0050f, invSubN, inv2, vInv2Step);

                    float p1 = v.vangP1, p2 = v.vangP2, pS = v.vangSub, lp = v.vangLp, bp = v.vangBp, lp2 = v.vangLp2, sLp = v.vangSideLp;
                    float env = v.envVang, brEnv = v.vangBrassEnv, curInc = vInc0, swG = v.swellGain0, lastL = 0.0f, lastR = 0.0f;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;
                    for (int i = 0; i < subN; ++i) {
                        curInc += vIncStep; inv1 += vInv1Step; inv2 += vInv2Step; swG += swStep;
                        const float envS = stepArPair(env, brEnv, v.releasing, vangAtt, vangBrAtt, relM) * swG;
                        const float inc1 = std::min(0.45f, curInc * 0.9950f), inc2 = std::min(0.45f, curInc * 1.0050f);
                        wrapUnit(p1, inc1); wrapUnit(p2, inc2); wrapUnit(pS, curInc * 0.5f);
                        const float sawL = blepSawFast(p1, inc1, inv1), sawR = blepSawFast(p2, inc2, inv2);
                        bp += fSvf * ((0.45f * (sawL + sawR) + 0.24f * fastSinUnit(pS)) - lp - 0.68f * bp);
                        lp += fSvf * bp; lp2 += fLp2 * (lp - lp2); sLp += sC * (wideScale * (sawL - sawR) - sLp);
                        lastL = (lp2 + sLp) * envS * pL; lastR = (lp2 - sLp) * envS * pR;
                        layL[i] += lastL; layR[i] += lastR;
                    }
                    v.vangP1 = p1; v.vangP2 = p2; v.vangSub = pS;
                    v.vangLp = flushDenorm(lp, 1e-18f); v.vangBp = flushDenorm(bp, 1e-18f); v.vangLp2 = flushDenorm(lp2, 1e-18f); v.vangSideLp = flushDenorm(sLp, 1e-18f);
                    v.envVang = flushDenorm(env, 1e-6f); v.vangBrassEnv = brEnv;
                    finishVoice(v, lastL, lastR, 0.72f, 0.44f, v.envVang, lgNext[3]);
                }
                sendLayerStereo(3);
            }

            if (enGlass && anyActive) {
                clearLay(); std::fill_n(glChoirL, subN, 0.0f); std::fill_n(glChoirR, subN, 0.0f);
                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (v.isSplitBass) continue;
                    const float slide = chSlide[static_cast<size_t>(v.channel)], vel = v.velocity;
                    wrapUnit(v.choirVibPh, 4.65f * invSr * subDt);
                    const float vibMul = 1.0f + (0.0021f * std::clamp((v.noteAgeSec - 0.12f) * 3.5f, 0.0f, 1.0f)) * fastSinUnit(v.choirVibPh);
                    const float cInc0 = std::clamp(v.prevCachedInc * vibMul, 1e-5f, 0.43f), cInc1 = std::clamp(v.cachedInc * vibMul, 1e-5f, 0.43f);
                    const float cIncStep = (cInc1 - cInc0) * invSubN;
                    const float hFade = nyqHarmFade(2.0f * cInc1), f12Fade = nyqHarmFade(3.0f * cInc1), f24Fade = nyqHarmFade(4.0f * cInc1);
                    const float haloRamp = std::clamp(v.noteAgeSec * 2.2f, 0.0f, 1.0f), gainMul = (0.30f + 0.70f * vel) * (0.76f + 0.30f * slide) * 0.76f;
                    const float panR = 0.5f + 0.45f * v.pan, panL = 1.0f - panR;
                    const float pL = (0.45f + 0.55f * panL) * gainMul, pR = (0.45f + 0.55f * panR) * gainMul;
                    const float invPL = 0.12f * panR * gainMul, invPR = 0.12f * panL * gainMul, relM = pickF(v.fastRel, glRel, fastRelMul);
                    float inv1, cInv1Step, inv2, cInv2Step;
                    initInvRamp(cInc0, cInc1, 0.9980f, invSubN, inv1, cInv1Step);
                    initInvRamp(cInc0, cInc1, 1.0036f, invSubN, inv2, cInv2Step);

                    float p1 = v.glP1, p2 = v.glP2, pH = v.glHalo, pB = v.glBell, pC = v.glCrys, env = v.envGlass, gEnv = v.glassEnv;
                    bool att = v.glassAttack;
                    float curInc = cInc0, swG = v.swellGain0, lastBellL = 0.0f, lastBellR = 0.0f;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;
                    for (int i = 0; i < subN; ++i) {
                        curInc += cIncStep; inv1 += cInv1Step; inv2 += cInv2Step; swG += swStep;
                        const float envS = stepAdsrSustain(env, att, v.releasing, glAtt, 0.86f, glDec, relM) * swG;
                        gEnv *= glHitDec;
                        const float inc1 = std::min(0.45f, curInc * 0.9980f), inc2 = std::min(0.45f, curInc * 1.0036f);
                        wrapUnit(p1, inc1); wrapUnit(p2, inc2);
                        wrapUnit(pH, std::min(0.46f, curInc * 2.000f)); wrapUnit(pB, std::min(0.46f, curInc * 3.001f)); wrapUnit(pC, std::min(0.46f, curInc * 4.000f));
                        glChoirL[i] += (0.42f * blepSawFast(p1, inc1, inv1) + 0.32f * fastTriUnit(p1) + 0.065f * bPink[i]) * envS * pL;
                        glChoirR[i] += (0.42f * blepSawFast(p2, inc2, inv2) + 0.32f * fastTriUnit(p2) + 0.065f * bPink[i]) * envS * pR;
                        const float sOct = hFade * fastSinUnit(pH), s12th = f12Fade * fastSinUnit(pB), s24th = f24Fade * fastSinUnit(pC);
                        const float bellT = (0.36f * s24th + 0.30f * s12th) * (0.20f + 0.80f * gEnv);
                        const float glass = (0.18f * fastSinUnit(p1) + 0.36f * bellT + 0.26f * (0.38f * sOct + 0.24f * s24th) * haloRamp) * envS;
                        lastBellL = glass * pL + bellT * envS * invPL; lastBellR = glass * pR + bellT * envS * invPR;
                        layL[i] += lastBellL; layR[i] += lastBellR;
                    }
                    v.glP1 = p1; v.glP2 = p2; v.glHalo = pH; v.glBell = pB; v.glCrys = pC;
                    v.envGlass = flushDenorm(env, 1e-6f); v.glassEnv = flushDenorm(gEnv, 1e-6f); v.glassAttack = att;
                    finishVoice(v, lastBellL, lastBellR, 0.54f, 0.36f, v.envGlass, lgNext[4]);
                }

                const float vm = std::clamp(0.62f * avgSlide + 0.19f * (1.0f + fastSinUnit(choirBreathPhase)), 0.0f, 1.0f);
                const float fC[3] = {
                    std::min(0.76f, 2.0f * fastSinUnit(0.5f * std::clamp(340.0f + 320.0f * vm, 240.0f, nyqClamp) * invSr)),
                    std::min(0.76f, 2.0f * fastSinUnit(0.5f * std::clamp(920.0f + 460.0f * vm + 180.0f * avgPres, 650.0f, nyqClamp) * invSr)),
                    std::min(0.76f, 2.0f * fastSinUnit(0.5f * std::clamp(2480.0f + 360.0f * vm + 240.0f * avgVel, 1800.0f, nyqClamp) * invSr))};
                static constexpr float kDamp[3] = {0.24f, 0.20f, 0.19f}, kMix[3] = {0.58f, 0.68f, 0.44f};
                for (int i = 0; i < subN; ++i) {
                    const float gL = glChoirL[i], gR = glChoirR[i];
                    float sumL = 0.0f, sumR = 0.0f;
                    for (size_t f = 0; f < 3; ++f) {
                        glBusBpL[f] += fC[f] * (gL - glBusLpL[f] - kDamp[f] * glBusBpL[f]); glBusLpL[f] += fC[f] * glBusBpL[f];
                        glBusBpR[f] += fC[f] * (gR - glBusLpR[f] - kDamp[f] * glBusBpR[f]); glBusLpR[f] += fC[f] * glBusBpR[f];
                        sumL += kMix[f] * glBusBpL[f]; sumR += kMix[f] * glBusBpR[f];
                    }
                    layL[i] += 0.56f * sumL; layR[i] += 0.56f * sumR;
                }
                for (size_t f = 0; f < 3; ++f) flushAll(glBusLpL[f], glBusBpL[f], glBusLpR[f], glBusBpR[f]);
                sendLayerStereo(4);
            }

            float voiceEnvSum = 0.0f;
            for (int a = 0; a < nActive; ++a) {
                auto& v = voices[static_cast<size_t>(activeIdx[a])];
                voiceEnvSum += v.lastMaxEnv;
                if (v.releasing && v.lastMaxEnv < 1e-4f) { v.active = false; v.lastOutL = v.lastOutR = 0.0f; }
            }
            smoothedVoiceLoad += loadSmoothCoeff * (voiceEnvSum - smoothedVoiceLoad);
            cachedVoiceNorm = 1.0f / std::sqrt(std::max(1.0f, 0.72f + 0.28f * smoothedVoiceLoad));
            const float targetOutLevel = baseOutLevel * cachedVoiceNorm;
            if (prevOutLevel == 0.0f && !anyActive && !tailsAudible) prevOutLevel = targetOutLevel;
            const float outLevelStep = (targetOutLevel - prevOutLevel) * invSubN;
            float curOutLevel = prevOutLevel; prevOutLevel = targetOutLevel;

            const float sA1Prev = smoothSvfA1, sA2Prev = smoothSvfA2, sA3Prev = smoothSvfA3, sCompPrev = smoothSvfResComp;
            smoothSvfA1 += svfSmoothCoeff * (svfA1 - smoothSvfA1); smoothSvfA2 += svfSmoothCoeff * (svfA2 - smoothSvfA2);
            smoothSvfA3 += svfSmoothCoeff * (svfA3 - smoothSvfA3); smoothSvfResComp += svfSmoothCoeff * (svfResComp - smoothSvfResComp);
            const float sA1Step = (smoothSvfA1 - sA1Prev) * invSubN, sA2Step = (smoothSvfA2 - sA2Prev) * invSubN;
            const float sA3Step = (smoothSvfA3 - sA3Prev) * invSubN, sCompStep = (smoothSvfResComp - sCompPrev) * invSubN;
            float curSvfA1 = sA1Prev, curSvfA2 = sA2Prev, curSvfA3 = sA3Prev, curSvfComp = sCompPrev;

            float* dstL = outL + base;
            float* dstR = outR ? (outR + base) : nullptr;
            const float fdnScale = 1.0f - 0.34f * shimFbWeight, shimInj = 0.42f * shimFbWeight, echoSatGain = (1.0f + 0.40f * driveAmount) * (1.0f / 0.88f);
            const float echoEAlpha = 1.0f - echoEnergyDecay, shimEAlpha = 1.0f - shimEnergyDecay, revEAlpha = 1.0f - revEnergyDecay;

            for (int i = 0; i < subN; ++i) {
                curOutLevel += outLevelStep;
                wrapUnit(chorusLfo1, chLfo1Inc); wrapUnit(chorusLfo2, chLfo2Inc);
                chorusBufL[static_cast<size_t>(chorusWrite)] = bChL[i]; chorusBufR[static_cast<size_t>(chorusWrite)] = bChR[i];
                const float chRawL = chWetScale * (0.44f * readRing<kChorusBufSize>(chorusBufL, chorusWrite, chorusBase1 + effChorusDepth * fastSinUnit(chorusLfo1))
                                                 + 0.22f * readRing<kChorusBufSize>(chorusBufR, chorusWrite, chorusBase2 - 0.65f * effChorusDepth * fastCosUnit(chorusLfo1)));
                const float chRawR = chWetScale * (0.44f * readRing<kChorusBufSize>(chorusBufR, chorusWrite, chorusBase2 + effChorusDepth * fastSinUnit(chorusLfo2))
                                                 + 0.22f * readRing<kChorusBufSize>(chorusBufL, chorusWrite, chorusBase1 + 0.65f * effChorusDepth * fastCosUnit(chorusLfo2)));
                chorusWrite = (chorusWrite + 1) & kChorusBufMask;
                chorusLpL += chorusLpCoeff * (chRawL - chorusLpL); chorusLpR += chorusLpCoeff * (chRawR - chorusLpR);

                float dryL = (bDryL[i] + chorusLpL) * warpDryComp, dryR = (bDryR[i] + chorusLpR) * warpDryComp, driveSendL = 0.0f, driveSendR = 0.0f;
                if (driveAmount > 0.001f) {
                    auto satSample = [&](float x) { const float s = x * preDriveGain; return fastTanh(s + preDriveAsym * s * s); };
                    float drvL = 0.5f * (satSample(0.5f * (drivePrevL + dryL)) + satSample(dryL)) * preDriveComp;
                    float drvR = 0.5f * (satSample(0.5f * (drivePrevR + dryR)) + satSample(dryR)) * preDriveComp;
                    drivePrevL = dryL; drivePrevR = dryR;
                    driveDcL += masterDcCoeff * (drvL - driveDcL); driveDcR += masterDcCoeff * (drvR - driveDcR);
                    drvL -= driveDcL; drvR -= driveDcR;
                    driveTiltLpL += driveTiltCoeff * (drvL - driveTiltLpL); driveTiltLpR += driveTiltCoeff * (drvR - driveTiltLpR);
                    drvL += driveTiltAmt * ((drvL - driveTiltLpL) - 0.55f * driveTiltLpL);
                    drvR += driveTiltAmt * ((drvR - driveTiltLpR) - 0.55f * driveTiltLpR);
                    driveSendL = drvL - dryL; driveSendR = drvR - dryR; dryL = drvL; dryR = drvR;
                } else { drivePrevL = dryL; drivePrevR = dryR; }

                float spSendScale = 1.0f;
                const float spEffDepth = splicerAmount * (2.0f - splicerAmount);
                const bool runSplicer = (splicerAmount > 0.002f || splicerEnvL < 0.998f || splicerEnvR < 0.998f);
                if (runSplicer) {
                    wrapUnit(splicerPhase, (std::clamp(bpm, 60.0f, 180.0f) / 480.0f) * invSr);
                    splicerPreLpL += splicerPreLpCoeff * (dryL - splicerPreLpL); splicerPreLpR += splicerPreLpCoeff * (dryR - splicerPreLpR);
                    splicerSilkLpL += splicerSilkLpCoeff * (splicerPreLpL - splicerSilkLpL); splicerSilkLpR += splicerSilkLpCoeff * (splicerPreLpR - splicerSilkLpR);
                    splicerBufL[static_cast<size_t>(splicerWrite)] = pickF(splicerMode == 4, splicerPreLpL, splicerSilkLpL);
                    splicerBufR[static_cast<size_t>(splicerWrite)] = pickF(splicerMode == 4, splicerPreLpR, splicerSilkLpR);

                    static constexpr float kHarmMul[4] = {-0.50000000f, 0.49830708f, 1.00000000f, 1.99661415f};
                    for (size_t h = 0; h < 4; ++h) {
                        const float inc = kHarmMul[h] / splicerGrainLen;
                        splicerHarmPhL[h] = frac1(splicerHarmPhL[h] + inc); splicerHarmPhR[h] = frac1(splicerHarmPhR[h] + inc);
                    }
                    float tgtL = 1.0f, tgtR = 1.0f;
                    const float p32 = splicerPhase * 32.0f;
                    const int step32 = static_cast<int>(p32) & 31;
                    const float sub16 = p32 - static_cast<float>(step32);
                    if (splicerAmount > 0.002f) evalSplicerGate(splicerMode, splicerPhase, step32, sub16, tgtL, tgtR);

                    splicerEnvL += pickF(tgtL > splicerEnvL, splicerRelCoeff, splicerAttCoeff) * (tgtL - splicerEnvL);
                    splicerEnvR += pickF(tgtR > splicerEnvR, splicerRelCoeff, splicerAttCoeff) * (tgtR - splicerEnvR);

                    float shapedL = dryL, shapedR = dryR;
                    if (splicerAmount > 0.002f) {
                        if (splicerMode == 0) {
                            splicerOptLpL += splicerOptLpCoeff * (shapedL - splicerOptLpL); splicerOptLpR += splicerOptLpCoeff * (shapedR - splicerOptLpR);
                            shapedL = splicerOptLpL + (0.45f + 0.95f * std::clamp(splicerEnvL, 0.0f, 1.1f)) * (shapedL - splicerOptLpL);
                            shapedR = splicerOptLpR + (0.45f + 0.95f * std::clamp(splicerEnvR, 0.0f, 1.1f)) * (shapedR - splicerOptLpR);
                        } else if (splicerMode == 1) {
                            static constexpr float kAcidHz[5] = {280.0f, 1550.0f, 540.0f, 2950.0f, 920.0f};
                            const float baseHz = kAcidHz[step32 % 5], nyqSafe = srF * 0.36f;
                            splicerSmoothCutL += 0.055f * (std::clamp(baseHz * (0.40f + 1.18f * splicerEnvL), 150.0f, nyqSafe) - splicerSmoothCutL);
                            splicerSmoothCutR += 0.055f * (std::clamp(baseHz * (0.82f + 0.44f * static_cast<float>(step32 & 1)) * (0.40f + 1.18f * splicerEnvR), 150.0f, nyqSafe) - splicerSmoothCutR);
                            float v1L, v2L, v1R, v2R;
                            stepAcidSvf(shapedL, 3.14159265f * splicerSmoothCutL * invSr, splicerSvfIc1L, splicerSvfIc2L, v1L, v2L);
                            stepAcidSvf(shapedR, 3.14159265f * splicerSmoothCutR * invSr, splicerSvfIc1R, splicerSvfIc2R, v1R, v2R);
                            const float subG = 0.62f * static_cast<float>((step32 & 3) == 0);
                            const float acidL = 0.80f * v2L + 0.72f * fastTanh(1.35f * v1L) + subG * readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerHarmPhL[0], splicerGrainLen);
                            const float acidR = 0.80f * v2R + 0.72f * fastTanh(1.35f * v1R) + subG * readHannPitch4<kSplicerBufSize>(splicerBufR, splicerWrite, splicerHarmPhR[0], splicerGrainLen);
                            shapedL += spEffDepth * (acidL - shapedL); shapedR += spEffDepth * (acidR - shapedR);
                        } else if (splicerMode == 3) {
                            static constexpr float kNotchHz[8] = {340.0f, 1650.0f, 560.0f, 2400.0f, 420.0f, 1950.0f, 780.0f, 2850.0f};
                            const float baseHz = kNotchHz[step32 & 7], nyqSafe = srF * 0.34f;
                            splicerSmoothCutL += 0.045f * (std::clamp(baseHz * (0.45f + 1.10f * splicerEnvL), 180.0f, nyqSafe) - splicerSmoothCutL);
                            splicerSmoothCutR += 0.045f * (std::clamp(baseHz * (1.35f - 0.55f * splicerEnvR) * (0.50f + 0.95f * splicerEnvR), 180.0f, nyqSafe) - splicerSmoothCutR);
                            const float gL = std::clamp(3.14159265f * splicerSmoothCutL * invSr, 0.008f, 0.82f), gR = std::clamp(3.14159265f * splicerSmoothCutR * invSr, 0.008f, 0.82f);
                            const float aL = (gL - 1.0f) / (gL + 1.0f), aR = (gR - 1.0f) / (gR + 1.0f);
                            float xL = shapedL + 0.62f * fastTanh(splicerApFbL), xR = shapedR + 0.62f * fastTanh(splicerApFbR);
                            for (size_t su = 0; su < 4; ++su) {
                                const float yL = aL * xL + splicerApL[su]; splicerApL[su] = xL - aL * yL; xL = yL;
                                const float yR = aR * xR + splicerApR[su]; splicerApR[su] = xR - aR * yR; xR = yR;
                            }
                            splicerApFbL = xL; splicerApFbR = xR;
                            shapedL += spEffDepth * (0.64f * (shapedL + xL) - shapedL); shapedR += spEffDepth * (0.64f * (shapedR + xR) - shapedR);
                        } else if (splicerMode == 4) {
                            static constexpr uint8_t kArpHarm[32] = {0, 3, 0, 2, 4, 0, 3, 2, 1, 0, 3, 4, 0, 2, 5, 6, 0, 0, 3, 2, 0, 4, 1, 0, 3, 2, 4, 3, 5, 0, 6, 6};
                            uint8_t hCode = kArpHarm[step32];
                            if (hCode == 6) hCode = static_cast<uint8_t>(3 + static_cast<int>(sub16 >= 0.5f));
                            if (hCode >= 1 && hCode <= 4) {
                                static constexpr float kDryWet[4][2] = {{0.25f, 1.15f}, {0.16f, 1.12f}, {0.14f, 1.16f}, {0.14f, 1.18f}};
                                const size_t hu = static_cast<size_t>(hCode - 1);
                                shapedL += spEffDepth * (kDryWet[hu][0] * shapedL + kDryWet[hu][1] * readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerHarmPhL[hu], splicerGrainLen) - shapedL);
                                shapedR += spEffDepth * (kDryWet[hu][0] * shapedR + kDryWet[hu][1] * readHannPitch4<kSplicerBufSize>(splicerBufR, splicerWrite, splicerHarmPhR[hu], splicerGrainLen) - shapedR);
                            } else if (hCode == 5) {
                                const float hL = 0.22f * shapedL + 0.78f * readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerHarmPhL[1], splicerGrainLen)
                                               + 0.52f * readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerHarmPhL[3], splicerGrainLen);
                                const float hR = 0.22f * shapedR + 0.96f * readHannPitch4<kSplicerBufSize>(splicerBufR, splicerWrite, splicerHarmPhR[2], splicerGrainLen);
                                shapedL += spEffDepth * (hL - shapedL); shapedR += spEffDepth * (hR - shapedR);
                            }
                        }
                    }
                    splicerWrite = (splicerWrite + 1) & kSplicerBufMask;
                    const float makeup = 1.0f + 0.24f * spEffDepth;
                    const float gL = (1.0f - spEffDepth * (1.0f - splicerEnvL)) * makeup, gR = (1.0f - spEffDepth * (1.0f - splicerEnvR)) * makeup;
                    dryL = shapedL * gL; dryR = shapedR * gR; driveSendL *= gL; driveSendR *= gR;
                    spSendScale = 1.0f - spEffDepth * (1.0f - std::min(1.0f, 0.5f * (splicerEnvL + splicerEnvR) * 1.15f));
                }

                smoothedEchoFb += fbSmoothCoeff * (targetEchoFb - smoothedEchoFb);
                echoAaL += echoAaLpCoeff * ((bEchoL[i] * spSendScale + 0.55f * driveSendL) - echoAaL);
                echoAaR += echoAaLpCoeff * ((bEchoR[i] * spSendScale + 0.55f * driveSendR) - echoAaR);
                echoDecimToggle ^= 1;
                float echoOutL, echoOutR;
                if (echoDecimToggle == 0) {
                    echoTapL += echoTapSmoothCoeff * (targetTapL - echoTapL); echoTapR += echoTapSmoothCoeff * (targetTapR - echoTapR);
                    wrapUnit(echoLfoPhase, echoLfoInc);
                    const float mod = echoModDepth * (0.55f + 0.75f * driveAmount) * fastSinUnit(echoLfoPhase);
                    const float rawTapL = readRing<kEchoBufSize>(echoBufL, echoWrite, std::clamp(echoTapL + mod, 16.0f, static_cast<float>(kEchoBufSize - 48)));
                    const float rawTapR = readRing<kEchoBufSize>(echoBufR, echoWrite, std::clamp(echoTapR - mod, 16.0f, static_cast<float>(kEchoBufSize - 48)));
                    echoLpL += echoLpCoeff * (rawTapL - echoLpL); echoHpL += echoHpCoeff * (echoLpL - echoHpL);
                    echoLpR += echoLpCoeff * (rawTapR - echoLpR); echoHpR += echoHpCoeff * (echoLpR - echoHpR);
                    const float filtL = echoLpL - echoHpL, filtR = echoLpR - echoHpR;
                    const float wL = flushDenorm(0.88f * fastTanh((echoAaL + smoothedEchoFb * (0.28f * filtL + 0.72f * filtR)) * echoSatGain));
                    const float wR = flushDenorm(0.88f * fastTanh((echoAaR + smoothedEchoFb * (0.72f * filtL + 0.28f * filtR)) * echoSatGain));
                    echoBufL[static_cast<size_t>(echoWrite)] = wL; echoBufR[static_cast<size_t>(echoWrite)] = wR;
                    echoWrite = (echoWrite + 1) & kEchoBufMask;
                    echoPrevOutL = echoCurOutL; echoPrevOutR = echoCurOutR;
                    echoCurOutL = echoOutL = filtL; echoCurOutR = echoOutR = filtR;
                    echoEnergy = flushDenorm(echoEnergyDecay * echoEnergy + echoEAlpha * (filtL * filtL + filtR * filtR + wL * wL + wR * wR));
                } else { echoOutL = 0.5f * (echoPrevOutL + echoCurOutL); echoOutR = 0.5f * (echoPrevOutR + echoCurOutR); }

                smoothedFb += fbSmoothCoeff * (targetFb - smoothedFb);
                const float rInRawL = bRevL[i] * spSendScale + 0.45f * driveSendL + 0.24f * echoWet * echoOutL;
                const float rInRawR = bRevR[i] * spSendScale + 0.45f * driveSendR + 0.24f * echoWet * echoOutR;
                revSendHpL += revSendHpCoeff * (rInRawL - revSendHpL); revSendHpR += revSendHpCoeff * (rInRawR - revSendHpR);
                revPreDelBufL[static_cast<size_t>(revPreDelWrite)] = rInRawL - revSendHpL;
                revPreDelBufR[static_cast<size_t>(revPreDelWrite)] = rInRawR - revSendHpR;
                const size_t preRd = static_cast<size_t>((revPreDelWrite - revPreDelSamples) & kPreDelBufMask);
                const float rInL = runAllpass(1, runAllpass(0, revPreDelBufL[preRd], 0.62f), 0.58f);
                const float rInR = runAllpass(3, runAllpass(2, revPreDelBufR[preRd], 0.62f), 0.58f);
                revPreDelWrite = (revPreDelWrite + 1) & kPreDelBufMask;

                float d[4];
                for (size_t c = 0; c < 4; ++c) {
                    wrapUnit(revModPhase[c], revModInc[c]);
                    const float tap = readRing<kMaxRevTap>(revBuf[c], revWrite[c], static_cast<float>(revLen[c]) + revModDepth * fastSinUnit(revModPhase[c]));
                    revLp[c] += revDampCoeff * (tap - revLp[c]); revHp[c] += revLoopHpCoeff * (revLp[c] - revHp[c]);
                    d[c] = revLp[c] - revHp[c];
                }

                float shimSilkL = 0.0f, shimSilkR = 0.0f;
                if (runShimmer) {
                    shimPre1L += shimPreLpCoeff * ((0.56f * d[0] + 0.46f * d[2] + 0.48f * rInL + shimCascadeFb * (0.35f * shimSilkPrevL + 0.65f * shimSilkPrevR)) - shimPre1L);
                    shimPre1R += shimPreLpCoeff * ((0.56f * d[1] + 0.46f * d[3] + 0.48f * rInR + shimCascadeFb * (0.65f * shimSilkPrevL + 0.35f * shimSilkPrevR)) - shimPre1R);
                    shimmerBufL[static_cast<size_t>(shimmerWrite)] = shimPre1L; shimmerBufR[static_cast<size_t>(shimmerWrite)] = shimPre1R;
                    wrapUnit(shimPhaseL, shimPhIncL); wrapUnit(shimPhaseR, shimPhIncR);
                    wrapUnit(shim2PhaseL, 3.0f * shimPhIncL); wrapUnit(shim2PhaseR, 3.0f * shimPhIncR);
                    const float rawShimL = readHannPitch4(shimmerBufL, shimmerWrite, shimPhaseL, shimGrainL) + shimOct2Blend * readHannPitch4(shimmerBufL, shimmerWrite, shim2PhaseL, shimGrainL * 0.80f);
                    const float rawShimR = readHannPitch4(shimmerBufR, shimmerWrite, shimPhaseR, shimGrainR) + shimOct2Blend * readHannPitch4(shimmerBufR, shimmerWrite, shim2PhaseR, shimGrainR * 0.80f);
                    shimmerWrite = (shimmerWrite + 1) & kShimmerBufMask;
                    shimHpL += shimHpCoeff * (rawShimL - shimHpL); shimLp1L += shimLpCoeff * ((rawShimL - shimHpL) - shimLp1L); shimLp2L += effShimPostLp * (shimLp1L - shimLp2L);
                    shimHpR += shimHpCoeff * (rawShimR - shimHpR); shimLp1R += shimLpCoeff * ((rawShimR - shimHpR) - shimLp1R); shimLp2R += effShimPostLp * (shimLp1R - shimLp2R);
                    shimSilkPrevL = 0.82f * fastTanh(shimLp1L * (1.0f / 0.82f)); shimSilkPrevR = 0.82f * fastTanh(shimLp1R * (1.0f / 0.82f));
                    shimSilkL = 0.85f * fastTanh(shimLp2L * (1.0f / 0.85f));     shimSilkR = 0.85f * fastTanh(shimLp2R * (1.0f / 0.85f));
                    shimEnergy = shimEnergyDecay * shimEnergy + shimEAlpha * (shimSilkL * shimSilkL + shimSilkR * shimSilkR);
                }

                const float mean = 0.5f * (d[0] + d[1] + d[2] + d[3]);
                const float inC[4] = {rInL, rInR, 0.72f * rInL + 0.28f * rInR, 0.28f * rInL + 0.72f * rInR};
                const float shimTap[4] = {shimSilkL, shimSilkR, 0.75f * shimSilkL + 0.25f * shimSilkR, 0.25f * shimSilkL + 0.75f * shimSilkR};
                float eAcc = 0.0f;
                for (size_t c = 0; c < 4; ++c) {
                    const float nxt = inC[c] + smoothedFb * (fdnScale * (mean - d[c]) + shimInj * shimTap[c]);
                    revBuf[c][static_cast<size_t>(revWrite[c])] = nxt; revWrite[c] = (revWrite[c] + 1) & kRevBufMask; eAcc += nxt * nxt;
                }
                revEnergy = revEnergyDecay * revEnergy + revEAlpha * eAcc;

                float revWetL = wetMixScale * (0.76f * d[0] + 0.52f * d[2] + 0.20f * d[1]), revWetR = wetMixScale * (0.76f * d[1] + 0.52f * d[3] + 0.20f * d[0]);
                revOutTiltL += driveTiltCoeff * (revWetL - revOutTiltL); revOutTiltR += driveTiltCoeff * (revWetR - revOutTiltR);
                revWetL += revTiltAmt * (revWetL - revOutTiltL); revWetR += revTiltAmt * (revWetR - revOutTiltR);

                float sigL = (dryL + echoWet * echoOutL + revWetL + shimDirectGain * (0.84f * shimSilkL + 0.26f * shimSilkR)) * curOutLevel;
                float sigR = (dryR + echoWet * echoOutR + revWetR + shimDirectGain * (0.84f * shimSilkR + 0.26f * shimSilkL)) * curOutLevel;
                mudBpL += mudF * (sigL - mudLpL - 0.92f * mudBpL); mudLpL += mudF * mudBpL; sigL -= mudCutAmt * mudBpL;
                mudBpR += mudF * (sigR - mudLpR - 0.92f * mudBpR); mudLpR += mudF * mudBpR; sigR -= mudCutAmt * mudBpR;

                curSvfA1 += sA1Step; curSvfA2 += sA2Step; curSvfA3 += sA3Step; curSvfComp += sCompStep;
                sigL += lpBlend * (stepZdfLp(sigL, curSvfA1, curSvfA2, curSvfA3, masterLp1L, masterLp2L) * curSvfComp - sigL);
                sigR += lpBlend * (stepZdfLp(sigR, curSvfA1, curSvfA2, curSvfA3, masterLp1R, masterLp2R) * curSvfComp - sigR);

                if (runSplicer && splicerAmount > 0.002f) {
                    sigL *= 1.0f - (0.93f * spEffDepth) * (1.0f - std::min(1.0f, 0.92f * splicerEnvL + 0.08f * splicerEnvR));
                    sigR *= 1.0f - (0.93f * spEffDepth) * (1.0f - std::min(1.0f, 0.92f * splicerEnvR + 0.08f * splicerEnvL));
                }
                masterDcL += masterDcCoeff * (sigL - masterDcL); masterDcR += masterDcCoeff * (sigR - masterDcR);
                dstL[i] += 0.89f * fastTanh((sigL - masterDcL) * (1.0f / 0.89f));
                if (dstR) dstR[i] += 0.89f * fastTanh((sigR - masterDcR) * (1.0f / 0.89f));
            }

            flushAll(revEnergy, shimEnergy, revSendHpL, revSendHpR, revLp[0], revLp[1], revLp[2], revLp[3],
                     revHp[0], revHp[1], revHp[2], revHp[3], shimPre1L, shimPre1R, shimHpL, shimHpR,
                     shimLp1L, shimLp2L, shimLp1R, shimLp2R, shimSilkPrevL, shimSilkPrevR,
                     echoAaL, echoAaR, echoLpL, echoLpR, echoHpL, echoHpR, echoPrevOutL, echoPrevOutR,
                     echoCurOutL, echoCurOutR, chorusLpL, chorusLpR, driveTiltLpL, driveTiltLpR,
                     driveDcL, driveDcR, mudLpL, mudBpL, mudLpR, mudBpR, masterLp1L, masterLp2L,
                     masterLp1R, masterLp2R, masterDcL, masterDcR, pinkB0, pinkB1, pinkB2, rosinLp, rosinBp);
        }
    }

private:
    struct Voice {
        bool active{false}, releasing{false}, fastRel{false}, frozen{false}, isSplitBass{false};
        bool mkAttack{true}, subAttack{true}, glassAttack{true};
        int channel{1}, midiNote{60};
        float velocity{0.8f}, pan{0.0f}, smoothBend{0.0f}, glideSemis{0.0f};
        float swellPhase{1.0f}, swellGain0{1.0f}, swellGain1{1.0f}, noteAgeSec{0.0f}, driftOff{0.0f};
        float cachedFreq{261.63f}, cachedInc{0.0f}, prevCachedInc{0.0f};
        float lastOutL{0.0f}, lastOutR{0.0f}, lastChL{0.0f}, lastChR{0.0f}, lastMaxEnv{0.0f};
        float mkP1{0.0f}, mkP2{0.0f}, mkP3{0.0f}, mkP4{0.0f}, mkLp{0.0f}, mkWowOff{0.0f};
        float bowP1{0.0f}, bowP2{0.0f}, bowP5{0.0f}, bowPOct{0.0f}, bowLp{0.0f}, bowBp{0.0f}, bowSideLp{0.0f}, bowVibPh{0.0f}, bowBreathEnv{0.0f}, bowHarmEnv{0.0f};
        float subP1{0.0f}, subP2{0.0f}, subP3{0.0f}, subLp1{0.0f}, subLp2{0.0f};
        float vangP1{0.0f}, vangP2{0.0f}, vangSub{0.0f}, vangLp{0.0f}, vangBp{0.0f}, vangLp2{0.0f}, vangSideLp{0.0f};
        float glP1{0.0f}, glP2{0.0f}, glBell{0.0f}, glHalo{0.0f}, glCrys{0.0f}, choirVibPh{0.0f};
        float envMk{0.0f}, envBow{0.0f}, envSub{0.0f}, envVang{0.0f}, vangBrassEnv{0.0f}, envGlass{0.0f};
        float tineEnv{0.0f}, pluckEnv{0.0f}, filterEnv{0.0f}, glassEnv{0.0f};
        uint64_t birthOrder{0};
    };

    static inline void finishVoice(Voice& v, float l, float r, float outG, float chG, float env, float lg) noexcept {
        v.lastOutL += l * outG * lg; v.lastOutR += r * outG * lg;
        v.lastChL += l * chG * lg;   v.lastChR += r * chG * lg;
        v.lastMaxEnv = std::max(v.lastMaxEnv, env * v.swellGain1 * lg);
    }
    static inline float pickF(bool cond, float fVal, float tVal) noexcept { return fVal + static_cast<float>(cond) * (tVal - fVal); }
    static inline float frac1(float x) noexcept { return x - std::floor(x); }
    static inline float flushDenorm(float v, float eps = 1e-12f) noexcept { return v * static_cast<float>(std::abs(v) >= eps); }
    template <typename... Args> static inline void flushAll(Args&... xs) noexcept { ((xs = flushDenorm(xs)), ...); }
    static inline void wrapUnit(float& ph, float inc) noexcept { ph += inc; ph -= static_cast<float>(ph >= 1.0f); }
    static inline float nyqHarmFade(float harmInc) noexcept { return std::clamp((0.44f - harmInc) * 16.0f, 0.0f, 1.0f); }
    static inline void stereoPan(float pan, float base, float span, float gain, float& outL, float& outR) noexcept {
        const float panR = 0.5f + 0.45f * pan;
        outL = (base + span * (1.0f - panR)) * gain; outR = (base + span * panR) * gain;
    }
    static inline void initInvRamp(float inc0, float inc1, float mul, float invSubN, float& invOut, float& stepOut) noexcept {
        invOut = 1.0f / std::max(1e-6f, std::min(0.45f, inc0 * mul));
        stepOut = (1.0f / std::max(1e-6f, std::min(0.45f, inc1 * mul)) - invOut) * invSubN;
    }
    static inline float stepAdsrSustain(float& env, bool& att, bool rel, float attStep, float sus, float dec, float relM) noexcept {
        if (rel) env *= relM;
        else if (att) { env = std::min(1.0f, env + attStep); att = (env < 1.0f); }
        else env = sus + (env - sus) * dec;
        return pickF(!rel && att, env, env * env * (3.0f - 2.0f * env));
    }
    static inline float stepArPair(float& env1, float& env2, bool rel, float att1, float att2, float relM) noexcept {
        env1 = pickF(rel, std::min(1.0f, env1 + att1), env1 * relM);
        env2 = pickF(rel, std::min(1.0f, env2 + att2), env2 * relM);
        return pickF(rel, env1 * env1 * (3.0f - 2.0f * env1), env1);
    }
    static inline float stepZdfLp(float x, float a1, float a2, float a3, float& ic1, float& ic2) noexcept {
        const float v3 = x - ic2, v1 = a1 * ic1 + a2 * v3, v2 = ic2 + a2 * ic1 + a3 * v3;
        ic1 = 2.0f * v1 - ic1; ic2 = 2.0f * v2 - ic2;
        return v2;
    }
    static inline void stepAcidSvf(float x, float g, float& ic1, float& ic2, float& v1, float& v2) noexcept {
        const float a1 = 1.0f / (1.0f + g * (g + 0.26f)), a2 = g * a1, a3 = g * a2, v3 = x - ic2;
        v1 = a1 * ic1 + a2 * v3; v2 = ic2 + a2 * ic1 + a3 * v3;
        ic1 = 2.0f * v1 - ic1; ic2 = 2.0f * v2 - ic2;
    }
    static inline float pulseDecay(float u, float duty, float vel, float drop) noexcept {
        return static_cast<float>(u < duty) * vel * (1.0f - drop * std::min(1.0f, u / std::max(1e-4f, duty)));
    }
    static inline void ratchet32(float sub16, float duty, float vel, float drop, float pan0L, float pan1L, float& tgtL, float& tgtR) noexcept {
        const float h2 = static_cast<float>(sub16 >= 0.5f), env = pulseDecay(sub16 * 2.0f - h2, duty, vel, drop);
        tgtL = env * (pan0L + h2 * (pan1L - pan0L)); tgtR = env * (pan1L + h2 * (pan0L - pan1L));
    }

    static void evalSplicerGate(int mode, float phase, int step32, float sub16, float& tgtL, float& tgtR) noexcept {
        if (mode == 0) {
            static constexpr uint8_t kTrancePat[32] = {1, 0, 2, 1, 0, 3, 1, 2, 4, 1, 0, 3, 1, 0, 4, 5, 1, 2, 0, 1, 3, 0, 1, 0, 4, 1, 2, 3, 1, 5, 4, 6};
            const uint8_t code = kTrancePat[step32];
            if (code <= 4) {
                static constexpr float kDuty[5] = {0.0f, 0.50f, 0.27f, 0.27f, 0.38f}, kVel[5] = {0.0f, 1.05f, 0.78f, 0.78f, 0.84f};
                static constexpr float kPL[5] = {0.0f, 1.0f, 1.0f, 0.10f, 1.0f}, kPR[5] = {0.0f, 1.0f, 0.10f, 1.0f, 1.0f};
                const float duty = kDuty[code], q = 1.0f - std::min(1.0f, sub16 / std::max(1e-4f, duty));
                const float env = static_cast<float>(sub16 < duty) * kVel[code] * pickF(code == 1 || code == 4, 0.35f + 0.65f * q, 0.30f + 0.70f * q * q);
                tgtL = env * kPL[code]; tgtR = env * kPR[code];
            } else if (code == 5) {
                ratchet32(sub16, 0.48f, 0.94f, 0.55f, 1.0f, 0.18f, tgtL, tgtR);
            } else {
                const float p3 = sub16 * 3.0f;
                const int s3 = std::min(2, static_cast<int>(p3));
                const float env = pulseDecay(p3 - static_cast<float>(s3), 0.52f, 0.78f + 0.12f * static_cast<float>(s3), 0.50f);
                static constexpr float kL3[3] = {1.0f, 0.22f, 1.0f}, kR3[3] = {0.22f, 1.0f, 1.0f};
                tgtL = env * kL3[s3]; tgtR = env * kR3[s3];
            }
        } else if (mode == 1) {
            const int beatSub = step32 & 3, mod5 = step32 % 5;
            if ((step32 & 7) == 7) {
                ratchet32(sub16, 0.46f, 0.96f, 0.50f, 0.24f, 1.0f, tgtL, tgtR);
            } else if (beatSub == 2) {
                const float u = std::min(1.0f, sub16 / 0.62f);
                tgtL = tgtR = static_cast<float>(sub16 < 0.62f) * pickF(u < 0.26f, 1.07f * (1.0f - 0.62f * ((u - 0.26f) / 0.74f)), 0.45f + 0.62f * (u / 0.26f));
            } else if (beatSub == 0) {
                tgtL = tgtR = static_cast<float>(((step32 & 4) == 0) || (mod5 == 0)) * pulseDecay(sub16, 0.36f, 0.96f, 0.60f);
            } else {
                const float env = static_cast<float>(mod5 == 1 || mod5 == 3) * pulseDecay(sub16, 0.34f, 0.86f, 0.58f), r = static_cast<float>((step32 + mod5) & 1);
                tgtL = env * (1.0f - 0.84f * r); tgtR = env * (0.16f + 0.84f * r);
            }
        } else if (mode == 2) {
            const float beatPos = phase * 8.0f;
            const int beat = static_cast<int>(beatPos) & 7;
            const float bf = beatPos - static_cast<float>(beat);
            if ((beat & 3) == 0) {
                if (bf < 0.50f) { tgtL = tgtR = pulseDecay(bf, 0.33f, 1.05f, 0.55f); }
                else if (bf < 0.75f) { tgtL = pulseDecay(bf - 0.50f, 0.13f, 0.90f, 0.50f); tgtR = 0.14f * tgtL; }
                else {
                    const float p2 = (bf - 0.75f) * 8.0f, env = pulseDecay(frac1(p2), 0.50f, 0.94f, 0.48f);
                    tgtL = env * (0.14f + 0.86f * static_cast<float>(static_cast<int>(p2) & 1)); tgtR = env;
                }
            } else if ((beat & 3) == 1) {
                const float p6 = bf * 6.0f;
                const int s6 = std::min(5, static_cast<int>(p6));
                const float env = pulseDecay(p6 - static_cast<float>(s6), 0.48f, 0.78f + 0.045f * static_cast<float>(s6), 0.52f);
                const float u = static_cast<float>(s6) * 0.2f, pan = pickF(beat == 1, 1.0f - u, u);
                tgtL = env * (1.0f - 0.86f * pan); tgtR = env * (0.14f + 0.86f * pan);
            } else if ((beat & 3) == 2) {
                const float ps = bf * (4.0f + 2.0f * static_cast<float>(beat == 6));
                const int ss = static_cast<int>(ps);
                const float env = pulseDecay(ps - static_cast<float>(ss), 0.46f, 0.96f, 0.48f), r = static_cast<float>(ss & 1);
                tgtL = env * (1.0f - r); tgtR = env * r;
            } else if (beat == 3) {
                static constexpr uint8_t kB3[8] = {1, 0, 2, 3, 1, 2, 3, 0};
                const float p8 = bf * 8.0f;
                const int s8 = static_cast<int>(p8) & 7;
                const uint8_t c = kB3[s8];
                const float env = static_cast<float>(c != 0) * pulseDecay(p8 - static_cast<float>(s8), 0.50f, 0.94f, 0.50f);
                tgtL = env * pickF(c == 3, 1.0f, 0.14f); tgtR = env * pickF(c == 2, 1.0f, 0.14f);
            } else {
                const int seg = static_cast<int>(bf >= 0.50f) + static_cast<int>(bf >= 0.75f);
                static constexpr float kOff[3] = {0.0f, 0.50f, 0.75f}, kMul[3] = {6.0f, 8.0f, 16.0f};
                static constexpr int kBase[3] = {0, 3, 5};
                const float p = (bf - kOff[seg]) * kMul[seg], env = pulseDecay(frac1(p), 0.48f, 0.98f, 0.45f);
                const float r = static_cast<float>((kBase[seg] + static_cast<int>(p)) & 1);
                tgtL = env * (1.0f - 0.78f * r); tgtR = env * (0.22f + 0.78f * r);
            }
        } else if (mode == 3) {
            const float beatPos = phase * 8.0f;
            const int beat = static_cast<int>(beatPos) & 7;
            const float bf = beatPos - static_cast<float>(beat);
            if ((beat & 3) == 1) {
                const float u = std::min(1.0f, bf / 0.88f), swell = static_cast<float>(bf < 0.88f) * 1.08f * u * u;
                tgtL = swell * pickF(beat == 1, 1.0f, 0.30f + 0.70f * u); tgtR = swell * pickF(beat == 5, 1.0f, 0.30f + 0.70f * u);
            } else if ((beat & 3) == 3) {
                const float p6 = bf * 6.0f;
                const int s6 = std::min(5, static_cast<int>(p6));
                const float env = pulseDecay(p6 - static_cast<float>(s6), 0.46f, 0.95f, 0.48f), r = static_cast<float>(s6 & 1);
                tgtL = env * (1.0f - 0.84f * r); tgtR = env * (0.16f + 0.84f * r);
            } else {
                static constexpr float kPhVel[4] = {1.02f, 0.00f, 0.76f, 0.96f}, kPhDuty[4] = {0.46f, 0.00f, 0.34f, 0.44f};
                static constexpr float kPL[4] = {1.0f, 1.0f, 1.0f, 0.20f}, kPR[4] = {1.0f, 1.0f, 0.20f, 1.0f};
                const int s4 = step32 & 3;
                const float env = pulseDecay(sub16, kPhDuty[s4], kPhVel[s4], 0.54f);
                tgtL = env * kPL[s4]; tgtR = env * kPR[s4];
            }
        } else {
            static constexpr uint8_t kArpGate[32] = {1, 2, 0, 1, 2, 0, 1, 2, 1, 0, 2, 1, 0, 2, 1, 3, 1, 0, 2, 1, 0, 2, 1, 0, 1, 2, 1, 2, 1, 0, 3, 3};
            const uint8_t gCode = kArpGate[step32];
            if (gCode == 3) ratchet32(sub16, 0.48f, 0.96f, 0.48f, 1.0f, 0.22f, tgtL, tgtR);
            else {
                static constexpr float kDuty[3] = {0.0f, 0.48f, 0.36f}, kVel[3] = {0.0f, 1.02f, 0.88f};
                const float env = pulseDecay(sub16, kDuty[gCode], kVel[gCode], 0.54f), r = static_cast<float>(((step32 * 3) & 2) != 0);
                tgtL = env * pickF(gCode == 1, 1.0f - 0.80f * r, 0.96f); tgtR = env * pickF(gCode == 1, 0.20f + 0.80f * r, 0.96f);
            }
        }
    }

    static inline float fastSinUnit(float u) noexcept   { const float x = u - 0.5f, s = -16.0f * x * (0.5f - std::abs(x)); return s * (0.775f + 0.225f * std::abs(s)); }
    static inline float fastSinSigned(float ph) noexcept { const float p = ph + 4.0f; return fastSinUnit(p - static_cast<float>(static_cast<int>(p))); }
    static inline float fastSinWrap2(float ph) noexcept  { return fastSinUnit(ph - static_cast<float>(static_cast<int>(ph))); }
    static inline float fastCosUnit(float u) noexcept    { const float c = u + 0.25f; return fastSinUnit(c - static_cast<float>(static_cast<int>(c))); }
    static inline float fastTriUnit(float u) noexcept    { return 1.0f - 4.0f * std::abs(u - 0.5f); }
    static inline float blepSawFast(float ph, float, float invInc) noexcept {
        const float uL = std::max(0.0f, 1.0f - ph * invInc), uR = std::max(0.0f, 1.0f + (ph - 1.0f) * invInc);
        return (2.0f * ph - 1.0f) + uL * uL - uR * uR;
    }
    static inline float fastTanh(float x) noexcept { const float c = std::clamp(x, -3.0f, 3.0f), c2 = c * c; return c * (27.0f + c2) / (27.0f + 9.0f * c2); }
    static inline float fastOnePoleCoeff(float fNorm) noexcept { const float w = 6.283185307179586f * fNorm; return std::clamp(w / (1.0f + w), 0.01f, 0.88f); }

    template <int N>
    static inline float readRing(const std::array<float, N>& buf, int writePos, float delaySmp) noexcept {
        const float rp = static_cast<float>(writePos + N) - delaySmp;
        const int i0 = static_cast<int>(rp);
        constexpr int mask = N - 1;
        const size_t m0 = static_cast<size_t>(i0 & mask), m1 = static_cast<size_t>((i0 + 1) & mask);
        return buf[m0] + (rp - static_cast<float>(i0)) * (buf[m1] - buf[m0]);
    }

    static constexpr int kPreDelBufSize = 4096, kPreDelBufMask = kPreDelBufSize - 1, kDiffBufSize = 1024, kDiffBufMask = kDiffBufSize - 1;
    static constexpr int kMaxRevTap = 8192, kRevBufMask = kMaxRevTap - 1, kChorusBufSize = 2048, kChorusBufMask = kChorusBufSize - 1;
    static constexpr int kShimmerBufSize = 16384, kShimmerBufMask = kShimmerBufSize - 1, kEchoBufSize = 32768, kEchoBufMask = kEchoBufSize - 1;
    static constexpr int kSplicerBufSize = 8192, kSplicerBufMask = kSplicerBufSize - 1;

    inline float runAllpass(int idx, float x, float g) noexcept {
        const size_t iu = static_cast<size_t>(idx);
        const int w = diffWrite[iu], r = (w - diffLen[iu]) & kDiffBufMask;
        const float dOut = diffBuf[iu][static_cast<size_t>(r)], v = flushDenorm(x + g * dOut, 1e-14f);
        diffBuf[iu][static_cast<size_t>(w)] = v; diffWrite[iu] = (w + 1) & kDiffBufMask;
        return dOut - g * v;
    }

    template <size_t N = kShimmerBufSize>
    static inline float readHannPitch4(const std::array<float, N>& buf, int writePos, float ph, float gLen) noexcept {
        const float p0 = ph, p1 = frac1(ph + 0.25f), p2 = frac1(ph + 0.50f), p3 = frac1(ph + 0.75f);
        const float w0 = 0.5f - 0.5f * fastCosUnit(p0), w1 = 0.5f - 0.5f * fastCosUnit(p1);
        return 0.5f * (w0 * readRing<static_cast<int>(N)>(buf, writePos, 4.0f + (1.0f - p0) * gLen)
                     + w1 * readRing<static_cast<int>(N)>(buf, writePos, 4.0f + (1.0f - p1) * gLen)
                     + (1.0f - w0) * readRing<static_cast<int>(N)>(buf, writePos, 4.0f + (1.0f - p2) * gLen)
                     + (1.0f - w1) * readRing<static_cast<int>(N)>(buf, writePos, 4.0f + (1.0f - p3) * gLen));
    }

    void updateMasterToneCoeff() {
        const float cutHz = std::min(static_cast<float>(sr) * 0.42f, 120.0f * std::pow(150.0f, toneCutoff));
        const float g = std::tan(3.14159265358979323846f * std::clamp(cutHz * invSr, 0.001f, 0.42f));
        const float k = 1.0f / (0.7071f + 4.5f * toneResonance * toneResonance);
        svfA1 = 1.0f / (1.0f + g * (g + k)); svfA2 = g * svfA1; svfA3 = g * svfA2; svfResComp = 1.0f / (1.0f + 0.22f * toneResonance);
    }

    int findSlot(int ch, int note) const {
        for (int i = 0; i < MAX_SYNTH_VOICES; ++i) if (!voices[static_cast<size_t>(i)].active) return i;
        int bestRelIdx = -1, bestIdx = 0;
        float bestRelEnv = 1e9f, bestEnv = 1e9f;
        uint64_t bestRelAge = UINT64_MAX, oldest = UINT64_MAX;
        bool found = false;
        for (int i = 0; i < MAX_SYNTH_VOICES; ++i) {
            const auto& v = voices[static_cast<size_t>(i)];
            if (v.releasing) {
                const float sc = v.lastMaxEnv * pickF(v.channel == ch && v.midiNote == note, 1.0f, 0.25f);
                if (sc < bestRelEnv - 1e-4f || (std::abs(sc - bestRelEnv) <= 1e-4f && v.birthOrder < bestRelAge)) { bestRelEnv = sc; bestRelAge = v.birthOrder; bestRelIdx = i; }
            }
            if (!v.frozen) {
                const float effEnv = std::max(v.lastMaxEnv, pickF(!v.releasing && v.swellPhase < 1.0f, static_cast<float>(v.noteAgeSec == 0.0f && !v.releasing), 0.5f));
                if (!found || effEnv < bestEnv - 0.05f || (std::abs(effEnv - bestEnv) <= 0.05f && v.birthOrder < oldest)) { found = true; bestEnv = effEnv; oldest = v.birthOrder; bestIdx = i; }
            }
        }
        const int res[2] = {bestIdx, bestRelIdx};
        return res[static_cast<size_t>(bestRelIdx >= 0)];
    }

    double sr{48000.0};
    float invSr{1.0f / 48000.0f};
    uint32_t patchMask{MaskNone};
    float bendRangeSemis{48.0f}, spaceAmount{0.58f}, reverbTone{0.52f}, shimmerAmount{0.45f}, shimmerColor{0.55f};
    float toneCutoff{0.72f}, toneResonance{0.18f}, driveAmount{0.30f}, driveBias{0.35f}, warpAmount{0.45f}, warpRate{0.42f}, delayAmount{0.32f}, delayTime{0.45f};
    float splicerAmount{0.0f}, swellAmount{0.0f}, glideAmount{0.0f}, bpm{132.0f}, masterMix{1.0f}, masterGain{1.0f};
    int splicerMode{2}, splicerWrite{0}, chorusWrite{0}, revPreDelWrite{0}, revPreDelSamples{1056}, shimmerWrite{0}, echoWrite{0}, echoDecimToggle{0};
    bool bassSplit{false}, freezeEnabled{false}, freezeArmed{false};
    float freezeCaptureEndSec{-1.0f}, synthTimeSec{0.0f}, lastLeadMidiF{60.0f}, lastLeadOnTime{-100.0f};
    std::array<float, 17> chLastMidiF{}, chLastOnTime{}, chBendSemis{}, chSlide{}, chPressure{};
    float splicerPhase{0.0f}, splicerEnvL{1.0f}, splicerEnvR{1.0f}, splicerAttCoeff{0.02f}, splicerRelCoeff{0.01f};
    float splicerPreLpCoeff{0.46f}, splicerSilkLpCoeff{0.34f}, splicerOptLpCoeff{0.22f}, splicerGrainLen{1632.0f};
    std::array<float, 4> splicerHarmPhL{0.0f, 0.13f, 0.0f, 0.07f}, splicerHarmPhR{0.50f, 0.38f, 0.25f, 0.32f}, splicerApL{}, splicerApR{};
    float splicerPreLpL{0.0f}, splicerPreLpR{0.0f}, splicerSilkLpL{0.0f}, splicerSilkLpR{0.0f}, splicerOptLpL{0.0f}, splicerOptLpR{0.0f};
    float splicerSvfIc1L{0.0f}, splicerSvfIc2L{0.0f}, splicerSvfIc1R{0.0f}, splicerSvfIc2R{0.0f}, splicerSmoothCutL{1200.0f}, splicerSmoothCutR{1200.0f}, splicerApFbL{0.0f}, splicerApFbR{0.0f};
    std::array<float, kSplicerBufSize> splicerBufL{}, splicerBufR{};
    float mkAtt{0.007f}, mkDec{0.9999f}, mkRel{0.9999f}, tineDec{0.9998f}, pluckDec{0.9994f}, mkHpCoeff{0.030f}, mkAirCoeff{0.19f};
    float bowAttBase{0.0002f}, bowHarmAtt{0.00008f}, bowRel{0.9999f}, bowBrDec{0.9999f}, subAtt{0.004f}, subDec{0.9999f}, subRel{0.9998f}, filtDec{0.9999f};
    float vangAtt{0.0014f}, vangRel{0.9999f}, vangBrAtt{0.00038f}, glAtt{0.0021f}, glDec{0.9999f}, glRel{0.9999f}, glHitDec{0.9999f};
    float fastRelMul{0.9987f}, fbSmoothCoeff{0.00038f}, bendSmoothCoeff{0.55f}, layerFadeCoeff{0.20f}, mkDcCoeff{0.0018f}, masterDcCoeff{0.0012f};
    float echoTapSmoothCoeff{0.004f}, echoEnergyDecay{0.9980f}, shimEnergyDecay{0.9985f}, revEnergyDecay{0.9990f}, svfSmoothCoeff{0.25f};
    float shimPreLpCoeff{0.42f}, echoAaLpCoeff{0.62f}, chorusLpCoeff{0.54f}, driveTiltCoeff{0.15f};
    float svfA1{0.5f}, svfA2{0.25f}, svfA3{0.125f}, svfResComp{1.0f}, smoothSvfA1{0.5f}, smoothSvfA2{0.25f}, smoothSvfA3{0.125f}, smoothSvfResComp{1.0f}, prevOutLevel{0.0f};
    std::array<float, 5> layerGain{};
    float masterLp1L{0.0f}, masterLp2L{0.0f}, masterLp1R{0.0f}, masterLp2R{0.0f}, masterDcL{0.0f}, masterDcR{0.0f};
    float drivePrevL{0.0f}, drivePrevR{0.0f}, driveTiltLpL{0.0f}, driveTiltLpR{0.0f}, driveDcL{0.0f}, driveDcR{0.0f};
    float mudF{0.0327f}, rosinF{0.294f}, mudLpL{0.0f}, mudBpL{0.0f}, mudLpR{0.0f}, mudBpR{0.0f}, rosinLp{0.0f}, rosinBp{0.0f};
    float mkBusHpL{0.0f}, mkBusHpR{0.0f}, mkBusAirL{0.0f}, mkBusAirR{0.0f}, mkBusDcL{0.0f}, mkBusDcR{0.0f}, choirBreathPhase{0.0f};
    std::array<float, 3> glBusLpL{}, glBusBpL{}, glBusLpR{}, glBusBpR{};
    float stealFadeL{0.0f}, stealFadeR{0.0f}, stealChL{0.0f}, stealChR{0.0f}, stealFadeDecay{0.995f}, smoothedVoiceLoad{1.0f}, cachedVoiceNorm{1.0f}, loadSmoothCoeff{0.055f};
    float driftPhase{0.0f}, wowPhase{0.0f}, flutterPhase{0.0f}, chorusLfo1{0.0f}, chorusLfo2{0.27f}, chorusBase1{326.0f}, chorusBase2{595.0f}, chorusDepth{125.0f}, chorusLpL{0.0f}, chorusLpR{0.0f};
    uint64_t ageCounter{0};
    uint32_t noiseSeed{0x2468ACE1u};
    float pinkB0{0.0f}, pinkB1{0.0f}, pinkB2{0.0f}, revOutTiltL{0.0f}, revOutTiltR{0.0f};
    std::array<Voice, MAX_SYNTH_VOICES> voices{};
    std::array<float, kChorusBufSize> chorusBufL{}, chorusBufR{};
    std::array<float, kPreDelBufSize> revPreDelBufL{}, revPreDelBufR{};
    std::array<std::array<float, kDiffBufSize>, 4> diffBuf{};
    std::array<int, 4> diffLen{142, 211, 173, 257}, diffWrite{}, revLen{1699, 2293, 2909, 3671}, revWrite{};
    std::array<std::array<float, kMaxRevTap>, 4> revBuf{};
    std::array<float, 4> revLp{}, revHp{}, revModPhase{0.0f, 0.23f, 0.46f, 0.69f};
    float revSendHpL{0.0f}, revSendHpR{0.0f}, revSendHpCoeff{0.024f}, revLoopHpCoeff{0.022f}, smoothedFb{0.58f}, revEnergy{0.0f};
    std::array<float, kShimmerBufSize> shimmerBufL{}, shimmerBufR{};
    float shimPhaseL{0.0f}, shimPhaseR{0.37f}, shim2PhaseL{0.21f}, shim2PhaseR{0.63f}, shimGrainL{3072.0f}, shimGrainR{3696.0f};
    float shimPre1L{0.0f}, shimPre1R{0.0f}, shimLp1L{0.0f}, shimLp2L{0.0f}, shimHpL{0.0f}, shimLp1R{0.0f}, shimLp2R{0.0f}, shimHpR{0.0f}, shimSilkPrevL{0.0f}, shimSilkPrevR{0.0f}, shimLpCoeff{0.49f}, shimHpCoeff{0.061f}, shimEnergy{0.0f};
    std::array<float, kEchoBufSize> echoBufL{}, echoBufR{};
    float echoTapL{5760.0f}, echoTapR{8640.0f}, echoModDepth{9.0f}, echoAaL{0.0f}, echoAaR{0.0f}, echoPrevOutL{0.0f}, echoPrevOutR{0.0f}, echoCurOutL{0.0f}, echoCurOutR{0.0f}, echoLpL{0.0f}, echoLpR{0.0f}, echoHpL{0.0f}, echoHpR{0.0f};
    float echoLpCoeff{0.49f}, echoHpCoeff{0.05f}, echoLfoPhase{0.0f}, smoothedEchoFb{0.28f}, echoEnergy{0.0f};
};

}  // namespace fretmidi
