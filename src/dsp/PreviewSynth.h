#pragma once

#include "MidiStateMachine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

/**
 * Zero-allocation, hard real-time safe, stereo 24-voice MPE Multi-Layer Studio Synth (v17).
 *
 * Supports layering ANY combination of 5 studio engines simultaneously via `setPatchMask(mask)`:
 *   - Bit 0 (1):  MkgeeTape  (Woody FM tine pluck -> warm sustaining tape-warped electric bed)
 *   - Bit 1 (2):  SigurBow   (Lush detuned cello/string PolyBLEP ensemble + silky rosin breath + oct swell)
 *   - Bit 2 (4):  SubOrgan   (Mono-centered locked -12 analog sub + warm PolyBLEP saw + full-sustain drawbars)
 *   - Bit 3 (8):  Vangelis   (Analog detuned PolyBLEP brass/poly swell + resonant stereo filter + drift)
 *   - Bit 4 (16): GlassChoir (1x f0 bandlimited PolyBLEP 3-formant sustaining human choir + glass bell halo)
 *
 * Studio Master Stereo FX Chain (64-sample register-resident micro-block engine):
 *   - Per-sample pitch ramping (zero vibrato zippering), smooth Nyquist harmonic ramps, full-bus steal de-click
 *   - Pre-space gain-compensated BBD Dimension Stereo Chorus (WARP X=rate, Y=depth)
 *   - Pre-space 2x-oversampled smooth tanh Analog Drive with Tube/Crisp tilt EQ (DRIVE X=character, Y=drive)
 *   - Anti-aliased 2x-decimated Stereo Dotted-Eighth Tape Ping-Pong Echo (DELAY X=time, Y=mix/fb)
 *   - 22 ms pre-delay + 4-Allpass Input Diffusion + 4-Tap Modulated Hadamard FDN (REVERB X=tone, Y=size/wet)
 *   - 4.2 kHz Pre-LPF + 4-Head Hann True-Stereo (+12/+24) Silk Shimmer (SHIMMER X=color, Y=amount)
 *   - Click-free Cytomic ZDF 2-pole Resonant Lowpass Filter (FILTER X=cutoff, Y=resonance) + 0.89 soft ceiling
 *
 * Works identically on Apple Silicon macOS and single-threaded Emscripten WASM (`-msimd128`).
 * Zero heap allocations on the audio thread!
 */
class PreviewSynth {
public:
    enum class Patch : int {
        Off        = 0,
        MkgeeTape  = 1,
        SigurBow   = 2,
        SubOrgan   = 3,
        Vangelis   = 4,
        GlassChoir = 5,
    };

    static constexpr uint32_t MaskNone       = 0u;
    static constexpr uint32_t MaskMkgeeTape  = 1u << 0;
    static constexpr uint32_t MaskSigurBow   = 1u << 1;
    static constexpr uint32_t MaskSubOrgan   = 1u << 2;
    static constexpr uint32_t MaskVangelis   = 1u << 3;
    static constexpr uint32_t MaskGlassChoir = 1u << 4;
    static constexpr uint32_t MaskAll        = MaskMkgeeTape | MaskSigurBow | MaskSubOrgan | MaskVangelis | MaskGlassChoir;

    static constexpr int MAX_SYNTH_VOICES = 24;

    void prepare(double sampleRate) {
        sr = std::max(8000.0, sampleRate);
        invSr = 1.0f / static_cast<float>(sr);
        const float srF = static_cast<float>(sr);
        const float halfSr = 0.5f * srF;
        const float invHalfSr = 2.0f * invSr;
        const float srRatio = srF / 48000.0f;

        // 22 ms stereo pre-delay before diffused FDN (preserves dry vocal & fingerstyle clarity!)
        revPreDelSamples = std::clamp(static_cast<int>(0.022f * srF), 32, kPreDelBufSize - 8);

        // 4 prime-length Schroeder input diffusion allpasses (2 L + 2 R, scaled to SR)
        diffLen[0] = std::clamp(static_cast<int>(142.0f * srRatio), 24, kDiffBufSize - 8);
        diffLen[1] = std::clamp(static_cast<int>(211.0f * srRatio), 32, kDiffBufSize - 8);
        diffLen[2] = std::clamp(static_cast<int>(173.0f * srRatio), 24, kDiffBufSize - 8);
        diffLen[3] = std::clamp(static_cast<int>(257.0f * srRatio), 32, kDiffBufSize - 8);

        // Prime-spaced Hadamard FDN base delay lengths (full 96 kHz headroom for LFO modulation)
        revLen[0] = std::clamp(static_cast<int>(1699.0f * srRatio), 256, kMaxRevTap - 80);
        revLen[1] = std::clamp(static_cast<int>(2293.0f * srRatio), 256, kMaxRevTap - 80);
        revLen[2] = std::clamp(static_cast<int>(2909.0f * srRatio), 256, kMaxRevTap - 80);
        revLen[3] = std::clamp(static_cast<int>(3671.0f * srRatio), 256, kMaxRevTap - 80);

        // Dimension Stereo Chorus base delays (~6.8 ms & ~12.4 ms) and lush depth (~2.6 ms)
        chorusBase1 = std::clamp(0.0068f * srF, 16.0f, static_cast<float>(kChorusBufSize - 160));
        chorusBase2 = std::clamp(0.0124f * srF, 24.0f, static_cast<float>(kChorusBufSize - 160));
        chorusDepth = std::clamp(0.0026f * srF, 2.0f, std::min(360.0f, static_cast<float>(kChorusBufSize) * 0.22f));

        // Full-rate decorrelated stereo shimmer grain lengths (~64 ms L & ~77 ms R -> liquid velvet glass!)
        shimGrainL = std::clamp(0.064f * srF, 512.0f, static_cast<float>(kShimmerBufSize - 96));
        shimGrainR = std::clamp(0.077f * srF, 640.0f, static_cast<float>(kShimmerBufSize - 96));

        // 2x-decimated Stereo Dotted-Eighth Tape Ping-Pong Echo (240 ms L / 360 ms R at SR/2)
        echoTapL = std::clamp(0.240f * halfSr, 32.0f, static_cast<float>(kEchoBufSize - 96));
        echoTapR = std::clamp(0.360f * halfSr, 48.0f, static_cast<float>(kEchoBufSize - 96));
        echoModDepth = std::clamp(0.00038f * halfSr, 0.5f, 36.0f);

        constexpr float kTwoPi = 6.283185307179586f;
        // Pre-reverb 185 Hz high-pass (keeps cavernous tails & 18-voice chords mud-free!)
        revSendHpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 185.0f * invSr), 0.002f, 0.14f);
        revLoopHpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 170.0f * invSr), 0.002f, 0.12f);

        // 4.2 kHz 2-pole anti-alias pre-LPF before shimmer pitch shifting + post-shifter silk filter
        shimPreLpCoeff  = std::clamp(1.0f - std::exp(-kTwoPi * std::min(4200.0f, srF * 0.19f) * invSr), 0.05f, 0.78f);
        shimHpCoeff     = std::clamp(1.0f - std::exp(-kTwoPi * 480.0f * invSr), 0.005f, 0.28f);
        shimLpCoeff     = std::clamp(1.0f - std::exp(-kTwoPi * 5200.0f * invSr), 0.05f, 0.80f);
        shimPostLpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 4600.0f * invSr), 0.05f, 0.78f);

        // Pre-decimation anti-alias LPF for SR/2 tape echo + BBD chorus warmth LPF + Drive tilt pivot
        echoAaLpCoeff   = std::clamp(1.0f - std::exp(-kTwoPi * std::min(0.18f * srF, 7200.0f) * invSr), 0.08f, 0.82f);
        chorusLpCoeff   = std::clamp(1.0f - std::exp(-kTwoPi * std::min(5800.0f, srF * 0.28f) * invSr), 0.08f, 0.85f);
        driveTiltCoeff  = std::clamp(1.0f - std::exp(-kTwoPi * 1250.0f * invSr), 0.02f, 0.45f);

        // Tape echo warm tone filters (running at SR/2: 2600 Hz LP + 200 Hz HP)
        echoLpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 2600.0f * invHalfSr), 0.06f, 0.78f);
        echoHpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 200.0f * invHalfSr), 0.004f, 0.18f);

        // Gentle studio-console 250 Hz mud-control SVF bandpass & shared silky cello rosin bandpass
        mudF   = std::min(0.45f, 2.0f * std::sin(3.14159265f * 250.0f * invSr));
        rosinF = std::min(0.68f, 2.0f * std::sin(3.14159265f * 2250.0f * invSr));

        // Sample-rate normalized smoothing, DC blocking, and energy-detector constants
        stealFadeDecay     = std::exp(-invSr / 0.0045f);
        loadSmoothCoeff    = 1.0f - std::exp(-(64.0f * invSr) / 0.024f);
        bendSmoothCoeff    = std::clamp(1.0f - std::exp(-(64.0f * invSr) / 0.0017f), 0.12f, 0.85f);
        layerFadeCoeff     = std::clamp(1.0f - std::exp(-(64.0f * invSr) / 0.006f), 0.05f, 0.65f);
        mkDcCoeff          = std::clamp(1.0f - std::exp(-kTwoPi * 14.0f * invSr), 0.0003f, 0.02f);
        masterDcCoeff      = std::clamp(1.0f - std::exp(-kTwoPi * 9.5f * invSr), 0.0002f, 0.02f);
        echoTapSmoothCoeff = std::clamp(1.0f - std::exp(-invHalfSr / 0.010f), 0.001f, 0.08f);
        echoEnergyDecay    = std::exp(-invHalfSr / 0.028f);
        shimEnergyDecay    = std::exp(-invSr / 0.018f);
        revEnergyDecay     = std::exp(-invSr / 0.028f);
        svfSmoothCoeff     = std::clamp(1.0f - std::exp(-(64.0f * invSr) / 0.0045f), 0.08f, 0.75f);
        splicerAttCoeff    = std::clamp(1.0f - std::exp(-invSr / 0.00095f), 0.002f, 0.22f);
        splicerRelCoeff    = std::clamp(1.0f - std::exp(-invSr / 0.00195f), 0.001f, 0.12f);
        splicerPreLpCoeff  = std::clamp(1.0f - std::exp(-kTwoPi * std::min(4600.0f, srF * 0.20f) * invSr), 0.05f, 0.80f);
        splicerSilkLpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * std::min(3100.0f, srF * 0.15f) * invSr), 0.03f, 0.68f);
        splicerOptLpCoeff  = std::clamp(1.0f - std::exp(-kTwoPi * std::min(1900.0f, srF * 0.16f) * invSr), 0.02f, 0.55f);
        splicerGrainLen    = std::clamp(0.034f * srF, 512.0f, static_cast<float>(kSplicerBufSize - 64));

        // Precompute sample-rate-dependent envelope constants once in prepare()!
        mkAtt      = 1.0f / (0.0040f * srF);
        mkDec      = std::exp(-invSr / 0.72f);  // Decays smoothly from 1.0 pluck peak down to 0.44 warm sustain bed!
        mkRel      = std::exp(-invSr / 0.34f);
        tineDec    = std::exp(-invSr / 0.120f);
        pluckDec   = std::exp(-invSr / 0.036f);
        mkHpCoeff  = std::clamp(1.0f - std::exp(-kTwoPi * 235.0f * invSr), 0.004f, 0.14f);
        mkAirCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 1650.0f * invSr), 0.04f, 0.55f);

        bowAttBase = 1.0f / (0.095f * srF);
        bowHarmAtt = 1.0f / (0.260f * srF);
        bowRel     = std::exp(-invSr / 0.48f);
        bowBrDec   = std::exp(-invSr / 0.17f);

        subAtt     = 1.0f / (0.0055f * srF);
        subDec     = std::exp(-invSr / 0.35f);  // Tiny initial organ key-click bloom -> holds full 0.92 sustain!
        subRel     = std::exp(-invSr / 0.24f);
        filtDec    = std::exp(-invSr / 0.16f);

        vangAtt    = 1.0f / (0.018f * srF);
        vangRel    = std::exp(-invSr / 0.44f);
        vangBrAtt  = 1.0f / (0.055f * srF);

        glAtt      = 1.0f / (0.012f * srF);
        glDec      = std::exp(-invSr / 0.65f);  // Bell attack -> holds lush 0.86 vocal choir sustain plateau!
        glRel      = std::exp(-invSr / 0.48f);
        glHitDec   = std::exp(-invSr / 0.210f);

        fastRelMul    = std::exp(-invSr / 0.018f);
        fbSmoothCoeff = 1.0f - std::exp(-invSr / 0.055f);

        updateMasterToneCoeff();
        smoothSvfA1 = svfA1;
        smoothSvfA2 = svfA2;
        smoothSvfA3 = svfA3;
        smoothSvfResComp = svfResComp;
        reset();
    }

    void reset() {
        for (auto& v : voices) v = Voice{};
        chBendSemis.fill(0.0f);
        chSlide.fill(0.5f);
        chPressure.fill(0.0f);

        driftPhase = 0.0f;
        wowPhase = 0.0f;
        flutterPhase = 0.0f;
        chorusLfo1 = 0.0f;
        chorusLfo2 = 0.27f;
        chorusWrite = 0;
        chorusBufL.fill(0.0f);
        chorusBufR.fill(0.0f);
        chorusLpL = chorusLpR = 0.0f;

        ageCounter = 0;
        noiseSeed = 0x2468ACE1u;
        pinkB0 = pinkB1 = pinkB2 = 0.0f;
        rosinLp = rosinBp = 0.0f;

        mkBusHpL = mkBusHpR = 0.0f;
        mkBusAirL = mkBusAirR = 0.0f;
        mkBusDcL = mkBusDcR = 0.0f;
        glBusF1LpL = glBusF1BpL = glBusF2LpL = glBusF2BpL = glBusF3LpL = glBusF3BpL = 0.0f;
        glBusF1LpR = glBusF1BpR = glBusF2LpR = glBusF2BpR = glBusF3LpR = glBusF3BpR = 0.0f;
        choirBreathPhase = 0.0f;

        stealFadeL = stealFadeR = 0.0f;
        stealChL = stealChR = 0.0f;
        smoothedVoiceLoad = 1.0f;
        cachedVoiceNorm = 1.0f;

        revPreDelBufL.fill(0.0f);
        revPreDelBufR.fill(0.0f);
        revPreDelWrite = 0;
        for (int c = 0; c < 4; ++c) {
            const size_t cu = static_cast<size_t>(c);
            diffBuf[cu].fill(0.0f);
            diffWrite[cu] = 0;
            revBuf[cu].fill(0.0f);
            revWrite[cu] = 0;
            revLp[cu] = 0.0f;
            revHp[cu] = 0.0f;
            revModPhase[cu] = static_cast<float>(c) * 0.23f;
        }
        revSendHpL = revSendHpR = 0.0f;
        revEnergy = 0.0f;
        smoothedFb = 0.58f;

        shimmerBufL.fill(0.0f);
        shimmerBufR.fill(0.0f);
        shimmerWrite = 0;
        shimPhaseL = 0.0f;
        shimPhaseR = 0.37f;
        shim2PhaseL = 0.21f;
        shim2PhaseR = 0.63f;
        shimPre1L = shimPre2L = shimPre1R = shimPre2R = 0.0f;
        shimLp1L = shimLp2L = shimHpL = 0.0f;
        shimLp1R = shimLp2R = shimHpR = 0.0f;
        shimSilkPrevL = shimSilkPrevR = 0.0f;
        shimEnergy = 0.0f;

        echoBufL.fill(0.0f);
        echoBufR.fill(0.0f);
        echoWrite = 0;
        echoDecimToggle = 0;
        echoAaL = echoAaR = 0.0f;
        echoPrevOutL = echoPrevOutR = 0.0f;
        echoCurOutL = echoCurOutR = 0.0f;
        echoLpL = echoLpR = 0.0f;
        echoHpL = echoHpR = 0.0f;
        echoLfoPhase = 0.0f;
        echoEnergy = 0.0f;
        smoothedEchoFb = 0.28f;

        drivePrevL = drivePrevR = 0.0f;
        driveTiltLpL = driveTiltLpR = 0.0f;
        driveDcL = driveDcR = 0.0f;
        revOutTiltL = revOutTiltR = 0.0f;

        mudLpL = mudBpL = mudLpR = mudBpR = 0.0f;
        masterLp1L = masterLp2L = 0.0f;
        masterLp1R = masterLp2R = 0.0f;
        masterDcL = masterDcR = 0.0f;
        splicerPhase = 0.0f;
        splicerEnvL = 1.0f;
        splicerEnvR = 1.0f;
        splicerBufL.fill(0.0f);
        splicerBufR.fill(0.0f);
        splicerWrite = 0;
        splicerSubPhL = 0.0f;
        splicerSubPhR = 0.50f;
        splicerOctPhL = 0.0f;
        splicerOctPhR = 0.25f;
        splicerFifthPhL = 0.13f;
        splicerFifthPhR = 0.38f;
        splicerHiPhL = 0.07f;
        splicerHiPhR = 0.32f;
        splicerPreLpL = splicerPreLpR = 0.0f;
        splicerSilkLpL = splicerSilkLpR = 0.0f;
        splicerOptLpL = splicerOptLpR = 0.0f;
        splicerSvfIc1L = splicerSvfIc2L = 0.0f;
        splicerSvfIc1R = splicerSvfIc2R = 0.0f;
        splicerSmoothCutL = splicerSmoothCutR = 1200.0f;
        splicerApL.fill(0.0f);
        splicerApR.fill(0.0f);
        splicerApFbL = splicerApFbR = 0.0f;
        synthTimeSec = 0.0f;
        freezeEnabled = false;
        freezeArmed = false;
        freezeCaptureEndSec = -1.0f;
        lastLeadMidiF = 60.0f;
        lastLeadOnTime = -100.0f;
        chLastMidiF.fill(60.0f);
        chLastOnTime.fill(-100.0f);
        prevOutLevel = 0.0f;
        for (int k = 0; k < 5; ++k) {
            layerGain[static_cast<size_t>(k)] = ((patchMask & (1u << k)) != 0u) ? 1.0f : 0.0f;
        }
    }

    void setPatch(Patch p) {
        uint32_t newMask = MaskNone;
        switch (p) {
            case Patch::MkgeeTape:  newMask = MaskMkgeeTape; break;
            case Patch::SigurBow:   newMask = MaskSigurBow; break;
            case Patch::SubOrgan:   newMask = MaskSubOrgan; break;
            case Patch::Vangelis:   newMask = MaskVangelis; break;
            case Patch::GlassChoir: newMask = MaskGlassChoir; break;
            case Patch::Off:
            default:                newMask = MaskNone; break;
        }
        setPatchMask(newMask);
    }

    void setPatchMask(uint32_t mask) {
        mask &= MaskAll;
        if (mask == MaskNone && patchMask != MaskNone) {
            allNotesOff();
        }
        patchMask = mask;
    }

    uint32_t getPatchMask() const { return patchMask; }
    bool isEnabled() const { return patchMask != MaskNone; }

    Patch getPatch() const {
        if (patchMask == MaskNone) return Patch::Off;
        if (patchMask & MaskMkgeeTape)  return Patch::MkgeeTape;
        if (patchMask & MaskSigurBow)   return Patch::SigurBow;
        if (patchMask & MaskSubOrgan)   return Patch::SubOrgan;
        if (patchMask & MaskVangelis)   return Patch::Vangelis;
        if (patchMask & MaskGlassChoir) return Patch::GlassChoir;
        return Patch::Off;
    }

    void setPitchBendRange(int semitones) {
        bendRangeSemis = static_cast<float>(std::clamp(semitones, 1, 96));
    }

    void setSpaceAmount(float amt) { spaceAmount = std::clamp(amt, 0.0f, 1.0f); }
    float getSpaceAmount() const { return spaceAmount; }

    void setReverbTone(float amt) { reverbTone = std::clamp(amt, 0.0f, 1.0f); }
    float getReverbTone() const { return reverbTone; }

    void setShimmerAmount(float amt) { shimmerAmount = std::clamp(amt, 0.0f, 1.0f); }
    float getShimmerAmount() const { return shimmerAmount; }

    void setShimmerColor(float amt) { shimmerColor = std::clamp(amt, 0.0f, 1.0f); }
    float getShimmerColor() const { return shimmerColor; }

    void setToneCutoff(float amt) {
        toneCutoff = std::clamp(amt, 0.0f, 1.0f);
        updateMasterToneCoeff();
    }
    float getToneCutoff() const { return toneCutoff; }

    void setToneResonance(float amt) {
        toneResonance = std::clamp(amt, 0.0f, 1.0f);
        updateMasterToneCoeff();
    }
    float getToneResonance() const { return toneResonance; }

    void setDriveAmount(float amt) { driveAmount = std::clamp(amt, 0.0f, 1.0f); }
    float getDriveAmount() const { return driveAmount; }

    void setDriveBias(float amt) { driveBias = std::clamp(amt, 0.0f, 1.0f); }
    float getDriveBias() const { return driveBias; }

    void setWarpAmount(float amt) { warpAmount = std::clamp(amt, 0.0f, 1.0f); }
    float getWarpAmount() const { return warpAmount; }

    void setWarpRate(float amt) { warpRate = std::clamp(amt, 0.0f, 1.0f); }
    float getWarpRate() const { return warpRate; }

    void setDelayAmount(float amt) { delayAmount = std::clamp(amt, 0.0f, 1.0f); }
    float getDelayAmount() const { return delayAmount; }

    void setDelayTime(float amt) { delayTime = std::clamp(amt, 0.0f, 1.0f); }
    float getDelayTime() const { return delayTime; }

    void setSplicerAmount(float amt) { splicerAmount = std::clamp(amt, 0.0f, 1.0f); }
    float getSplicerAmount() const { return splicerAmount; }

    void setSplicerMode(int mode) { splicerMode = std::clamp(mode, 0, 4); }
    int getSplicerMode() const { return splicerMode; }

    void setSwellAmount(float amt) { swellAmount = std::clamp(amt, 0.0f, 1.0f); }
    float getSwellAmount() const { return swellAmount; }

    void setGlideAmount(float amt) { glideAmount = std::clamp(amt, 0.0f, 1.0f); }
    float getGlideAmount() const { return glideAmount; }

    void setBpm(float newBpm) { bpm = std::clamp(newBpm, 60.0f, 180.0f); }
    float getBpm() const { return bpm; }

    void setBassSplit(bool enable) { bassSplit = enable; }
    bool getBassSplit() const { return bassSplit; }

    void setFreeze(bool enable) {
        if (enable == freezeEnabled) return;
        freezeEnabled = enable;
        if (!enable) {
            freezeArmed = false;
            freezeCaptureEndSec = -1.0f;
            for (auto& v : voices) {
                if (v.active && v.frozen) {
                    v.frozen = false;
                    v.releasing = true;
                    v.fastRel = false;
                }
            }
            return;
        }
        int frozenCnt = 0;
        for (auto& v : voices) {
            if (v.active && !v.releasing && frozenCnt < 12) {
                v.frozen = true;
                ++frozenCnt;
            }
        }
        if (frozenCnt > 0) {
            freezeArmed = false;
            freezeCaptureEndSec = synthTimeSec + 0.08f;
        } else {
            freezeArmed = true;
            freezeCaptureEndSec = -1.0f;
        }
    }
    bool getFreeze() const { return freezeEnabled; }

    void setMasterMix(float mix) { masterMix = std::clamp(mix, 0.0f, 1.0f); }
    float getMasterMix() const { return masterMix; }

    void setMasterGain(float g) { masterGain = std::clamp(g, 0.0f, 2.0f); }
    float getMasterGain() const { return masterGain; }

    int getActiveVoiceCount() const {
        int n = 0;
        for (const auto& v : voices) {
            if (v.active) ++n;
        }
        return n;
    }

    void allNotesOff() {
        freezeEnabled = false;
        freezeArmed = false;
        freezeCaptureEndSec = -1.0f;
        for (auto& v : voices) {
            if (v.active) {
                v.frozen = false;
                if (!v.releasing) v.releasing = true;
            }
        }
    }

    void handleMidiEvent(const MidiStateMachine::MidiEvent& ev) {
        const int ch = std::clamp(ev.channel, 1, 16);
        const size_t cu = static_cast<size_t>(ch);

        switch (ev.type) {
            case MidiStateMachine::EventType::PitchBend: {
                const float norm = (static_cast<float>(ev.note) - 8192.0f) / 8191.0f;
                chBendSemis[cu] = norm * bendRangeSemis;
                break;
            }
            case MidiStateMachine::EventType::TimbreCC74: {
                chSlide[cu] = std::clamp(static_cast<float>(ev.value) / 127.0f, 0.0f, 1.0f);
                break;
            }
            case MidiStateMachine::EventType::ChannelPressure: {
                chPressure[cu] = std::clamp(static_cast<float>(ev.value) / 127.0f, 0.0f, 1.0f);
                break;
            }
            case MidiStateMachine::EventType::NoteOn: {
                const bool splitLow = bassSplit && ((ev.stringIndex == 0 || ev.stringIndex == 1)
                                                    || (ev.stringIndex < 0 && ch >= 2 && ch <= 3 && ev.note < 52));
                if (patchMask == MaskNone && !splitLow) break;
                bool hadSustaining = false;
                bool hasSameChLive = false;
                int sameChSlot = -1;
                float sameChLiveMidiF = 60.0f;
                uint64_t sameChBestBirth = 0;
                int activeOtherPrimary = 0;
                int frozenCount = 0;
                for (int vi = 0; vi < MAX_SYNTH_VOICES; ++vi) {
                    const auto& xv = voices[static_cast<size_t>(vi)];
                    if (!xv.active) continue;
                    if (xv.frozen) {
                        ++frozenCount;
                        hadSustaining = true;
                        continue;
                    }
                    if (!xv.releasing) {
                        hadSustaining = true;
                        if (xv.channel != ch && xv.channel <= 7) {
                            ++activeOtherPrimary;
                        }
                    }
                    if (xv.channel == ch && (!xv.releasing || xv.lastMaxEnv > 0.04f || xv.noteAgeSec < 0.05f)) {
                        if (!hasSameChLive || xv.birthOrder > sameChBestBirth) {
                            hasSameChLive = true;
                            sameChSlot = vi;
                            sameChBestBirth = xv.birthOrder;
                            sameChLiveMidiF = static_cast<float>(xv.midiNote) + xv.smoothBend + xv.glideSemis;
                        }
                    }
                }
                const Voice prevSameChVoice = (sameChSlot >= 0) ? voices[static_cast<size_t>(sameChSlot)] : Voice{};
                if (!hadSustaining) {
                    splicerPhase = 0.0f;
                }
                float initGlideSemis = 0.0f;
                if (glideAmount > 0.005f) {
                    float srcMidiF = -1000.0f;
                    if (hasSameChLive) {
                        srcMidiF = sameChLiveMidiF;
                    } else if (ch <= 7 && activeOtherPrimary == 0
                               && (synthTimeSec - lastLeadOnTime) > 0.018f
                               && (synthTimeSec - lastLeadOnTime) <= 1.8f) {
                        srcMidiF = lastLeadMidiF;
                    } else if (chLastOnTime[cu] >= 0.0f && (synthTimeSec - chLastOnTime[cu]) <= 4.0f) {
                        srcMidiF = chLastMidiF[cu];
                    }
                    if (srcMidiF > -100.0f) {
                        initGlideSemis = std::clamp(srcMidiF - (static_cast<float>(ev.note) + chBendSemis[cu]), -24.0f, 24.0f);
                    }
                }
                for (auto& v : voices) {
                    if (v.active && !v.frozen && v.channel == ch) {
                        if (glideAmount > 0.005f) {
                            v.releasing = true;
                            v.fastRel = true;
                        } else if (v.midiNote == ev.note && !v.releasing) {
                            v.releasing = true;
                            v.fastRel = true;
                        }
                    } else if (v.active && !v.frozen && splitLow && v.isSplitBass && !v.releasing) {
                        // Monophonic tight bass-split low register: release previous bass note cleanly so low E & A never muddy!
                        v.releasing = true;
                        v.fastRel = true;
                    }
                }
                const int slot = findSlot(ch, ev.note);
                auto& v = voices[static_cast<size_t>(slot)];
                if (v.active) {
                    stealFadeL += v.lastOutL;
                    stealFadeR += v.lastOutR;
                    stealChL   += v.lastChL;
                    stealChR   += v.lastChR;
                }
                v = Voice{};
                v.active = true;
                v.releasing = false;
                v.fastRel = false;
                v.isSplitBass = splitLow;
                if (freezeEnabled) {
                    if (freezeArmed && freezeCaptureEndSec < 0.0f) {
                        freezeArmed = false;
                        freezeCaptureEndSec = synthTimeSec + 0.14f;
                    }
                    if (synthTimeSec <= freezeCaptureEndSec && frozenCount < 12) {
                        v.frozen = true;
                    }
                }
                v.channel = ch;
                v.midiNote = ev.note;
                v.velocity = std::clamp(static_cast<float>(ev.value) / 127.0f, 0.08f, 1.0f);
                v.smoothBend = chBendSemis[cu];
                v.glideSemis = initGlideSemis;
                const bool useSwell = (swellAmount > 0.005f);
                v.swellPhase = useSwell ? 0.0f : 1.0f;
                v.swellGain0 = useSwell ? 0.0f : 1.0f;
                v.swellGain1 = useSwell ? 0.0f : 1.0f;
                chLastMidiF[cu] = static_cast<float>(ev.note) + v.smoothBend;
                chLastOnTime[cu] = synthTimeSec;
                if (ch <= 7) {
                    lastLeadMidiF = chLastMidiF[cu];
                    lastLeadOnTime = synthTimeSec;
                }
                const float initMidiF = std::clamp(static_cast<float>(ev.note) + v.smoothBend + v.glideSemis, 12.0f, 136.0f);
                const float initFreq = std::clamp(440.0f * std::pow(2.0f, (initMidiF - 69.0f) / 12.0f), 16.0f, static_cast<float>(sr) * 0.42f);
                v.cachedFreq = initFreq;
                v.cachedInc = std::clamp(initFreq * invSr, 1e-5f, 0.42f);
                v.prevCachedInc = v.cachedInc;
                v.birthOrder = ++ageCounter;
                v.pan = std::clamp((static_cast<float>(ev.note) - 57.0f) / 24.0f, -0.68f, 0.68f);

                // Deterministic Golden-Ratio voice-to-voice phase dispersion (eliminates 18-voice chord thumps!)
                // while preserving true analog VCO phase continuity on same-channel legato portamento glides!
                if (hasSameChLive && glideAmount > 0.005f) {
                    v.mkP1 = prevSameChVoice.mkP1; v.mkP2 = prevSameChVoice.mkP2;
                    v.mkP3 = prevSameChVoice.mkP3; v.mkP4 = prevSameChVoice.mkP4;
                    v.bowP1 = prevSameChVoice.bowP1; v.bowP2 = prevSameChVoice.bowP2;
                    v.bowP5 = prevSameChVoice.bowP5; v.bowPOct = prevSameChVoice.bowPOct;
                    v.subP1 = prevSameChVoice.subP1; v.subP2 = prevSameChVoice.subP2; v.subP3 = prevSameChVoice.subP3;
                    v.vangP1 = prevSameChVoice.vangP1; v.vangP2 = prevSameChVoice.vangP2; v.vangSub = prevSameChVoice.vangSub;
                    v.glP1 = prevSameChVoice.glP1; v.glP2 = prevSameChVoice.glP2;
                    v.glHalo = prevSameChVoice.glHalo; v.glBell = prevSameChVoice.glBell; v.glCrys = prevSameChVoice.glCrys;
                } else {
                    const float phi0 = std::fmod(static_cast<float>(ageCounter) * 0.61803398875f, 1.0f);
                    v.mkP1 = phi0;
                    v.mkP2 = std::fmod(phi0 + 0.12f, 1.0f);
                    v.bowP1 = std::fmod(phi0 + 0.17f, 1.0f);
                    v.bowP2 = std::fmod(phi0 + 0.29f, 1.0f);
                    v.bowP5 = std::fmod(phi0 + 0.41f, 1.0f);
                    v.subP1 = std::fmod(phi0 + 0.11f, 1.0f);
                    v.subP2 = std::fmod(phi0 + 0.23f, 1.0f);
                    v.vangP1 = std::fmod(phi0 + 0.23f, 1.0f);
                    v.vangP2 = std::fmod(phi0 + 0.35f, 1.0f);
                    v.glP1   = std::fmod(phi0 + 0.29f, 1.0f);
                    v.glP2   = std::fmod(phi0 + 0.41f, 1.0f);
                }

                const float seedFrac = static_cast<float>((ageCounter * 37u) % 100u) * 0.01f;
                v.mkWowOff     = seedFrac;
                v.bowVibPh     = std::fmod(seedFrac * 1.73f, 1.0f);
                v.choirVibPh   = std::fmod(seedFrac * 2.41f, 1.0f);
                v.driftOff     = std::fmod(seedFrac * 3.17f, 1.0f);
                v.tineEnv      = 1.0f;
                v.pluckEnv     = 1.0f;
                v.glassEnv     = 1.0f;
                v.filterEnv    = 1.0f;
                v.bowBreathEnv = 1.0f;
                break;
            }
            case MidiStateMachine::EventType::NoteOff: {
                for (auto& v : voices) {
                    if (v.active && !v.frozen && v.channel == ch && v.midiNote == ev.note && !v.releasing) {
                        v.releasing = true;
                    }
                }
                break;
            }
        }
    }

    /** Mix stereo multi-layer studio synth output cleanly into outL / outR (zero allocations!). */
    void renderAndAdd(float* outL, float* outR, int numSamples) {
        if (numSamples <= 0) return;
        synthTimeSec += static_cast<float>(numSamples) * invSr;

        int activeIdx[MAX_SYNTH_VOICES];
        int nActive = 0;
        bool anySplitBass = false;
        for (int idx = 0; idx < MAX_SYNTH_VOICES; ++idx) {
            if (voices[static_cast<size_t>(idx)].active) {
                activeIdx[nActive++] = idx;
                if (voices[static_cast<size_t>(idx)].isSplitBass) anySplitBass = true;
            }
        }
        const bool anyActive = (nActive > 0);
        const float stealE = std::abs(stealFadeL) + std::abs(stealFadeR) + std::abs(stealChL) + std::abs(stealChR);
        float activeLayerGainSum = 0.0f;
        for (int k = 0; k < 5; ++k) activeLayerGainSum += layerGain[static_cast<size_t>(k)];
        const bool tailsAudible = (revEnergy >= 1e-7f) || (echoEnergy >= 1e-7f) || (shimEnergy >= 1e-7f) || (stealE >= 1e-7f);
        if (patchMask == MaskNone && !anySplitBass && !tailsAudible && (!anyActive || activeLayerGainSum < 1e-4f)) {
            if (patchMask == MaskNone) {
                for (int k = 0; k < 5; ++k) layerGain[static_cast<size_t>(k)] = 0.0f;
                prevOutLevel = 0.0f;
            }
            return;
        }

        const float targetLayerGain[5] = {
            ((patchMask & MaskMkgeeTape)  != 0u) ? 1.0f : 0.0f,
            ((patchMask & MaskSigurBow)   != 0u) ? 1.0f : 0.0f,
            ((patchMask & MaskSubOrgan)   != 0u) ? 1.0f : 0.0f,
            ((patchMask & MaskVangelis)   != 0u) ? 1.0f : 0.0f,
            ((patchMask & MaskGlassChoir) != 0u) ? 1.0f : 0.0f,
        };
        const bool enMkgee = (targetLayerGain[0] > 0.0f) || (layerGain[0] > 1e-4f);
        const bool enSigur = (targetLayerGain[1] > 0.0f) || (layerGain[1] > 1e-4f);
        const bool enSub   = (targetLayerGain[2] > 0.0f) || (layerGain[2] > 1e-4f) || anySplitBass;
        const bool enVang  = (targetLayerGain[3] > 0.0f) || (layerGain[3] > 1e-4f);
        const bool enGlass = (targetLayerGain[4] > 0.0f) || (layerGain[4] > 1e-4f);

        const float srF = static_cast<float>(sr);
        const float nyqClamp = srF * 0.37f;
        constexpr float kTwoPi = 6.283185307179586f;

        const float rateScale   = 0.35f + 3.45f * warpRate;
        const float driftInc    = 0.33f * rateScale * invSr;
        const float wowInc      = 0.54f * rateScale * invSr;
        const float flutterInc  = 5.65f * (0.70f + 0.85f * warpRate) * invSr;
        const float chLfo1Inc   = 0.43f * rateScale * invSr;
        const float chLfo2Inc   = 0.69f * rateScale * invSr;
        const float echoLfoInc  = 0.47f * (2.0f * invSr);
        const float shimPhIncL  = 1.0f / std::max(128.0f, shimGrainL);
        const float shimPhIncR  = 1.0f / std::max(128.0f, shimGrainR);
        const float shim2PhIncL = 3.0f * shimPhIncL;
        const float shim2PhIncR = 3.0f * shimPhIncR;

        static constexpr float kRevModHz[4] = {0.29f, 0.37f, 0.43f, 0.53f};
        float revModInc[4];
        for (int c = 0; c < 4; ++c) revModInc[c] = kRevModHz[c] * invSr;
        const float revModDepth = std::clamp(0.00042f * srF, 2.0f, 44.0f);

        // Dynamic FDN damping controlled by REVERB X-axis (reverbTone: 420 Hz felt dark -> 14.2 kHz bright hall)
        const float revDampHz = std::min(srF * 0.40f, 420.0f + 13800.0f * (reverbTone * reverbTone) + 1200.0f * shimmerAmount);
        const float revDampCoeff = std::clamp(1.0f - std::exp(-kTwoPi * revDampHz * invSr), 0.03f, 0.94f);

        // Dynamic Shimmer LP brightness controlled by SHIMMER X-axis (shimmerColor: 1.8 kHz warm -> 11.6 kHz air)
        const float shimCutHz = std::min(srF * 0.40f, 1800.0f + 9800.0f * shimmerColor);
        const float effShimPostLp = std::clamp(1.0f - std::exp(-kTwoPi * shimCutHz * invSr), 0.04f, 0.92f);

        // Dynamic Delay Time controlled by DELAY X-axis + master BPM sync (132 BPM baseline = bit-exact!)
        const float halfSr = srF * 0.5f;
        const float tempoScale = 132.0f / std::clamp(bpm, 60.0f, 180.0f);
        const float targetTapSecL = (0.090f + 0.330f * delayTime) * tempoScale;
        const float targetTapL = std::clamp(targetTapSecL * halfSr, 32.0f, static_cast<float>(kEchoBufSize - 96));
        const float targetTapR = std::clamp(targetTapSecL * 1.50f * halfSr, 48.0f, static_cast<float>(kEchoBufSize - 96));

        // Natural un-choked BIBO-stable reverb, shimmer & tape echo tails!
        // (Orthogonal Hadamard FDN damped by revDampCoeff + revLoopHpCoeff decays cleanly to 0 without harsh abrupt gate!)
        const float targetFb = 0.46f + 0.41f * spaceAmount;
        const float targetEchoFb = delayAmount * 0.56f;

        const float wetMixScale    = 0.72f * spaceAmount;
        const float shimCascadeFb  = 0.46f * shimmerAmount;
        const float shimFbWeight   = 0.54f * shimmerAmount;
        const float shimOct2Blend  = (0.06f + 1.25f * shimmerColor) * shimmerAmount;
        const float shimDirectGain = (0.54f + 0.46f * spaceAmount)
                                   * (1.58f * shimmerAmount + 1.24f * shimmerAmount * shimmerAmount);
        // Reverb output dark-felt <-> bright-hall tilt shelf (makes REVERB X unmistakably expressive!)
        const float revTiltAmt     = (2.0f * reverbTone - 1.0f) * 0.58f;
        const float echoWet        = (0.44f * delayAmount) * (0.88f + 0.24f * driveAmount);

        const float driftScale     = 0.06f + 2.35f * warpAmount;
        const float effChorusDepth = chorusDepth * (0.20f + 1.25f * warpAmount);
        const float chWetScale     = 1.28f * warpAmount;
        const float warpDryComp    = 1.0f / (1.0f + 0.32f * warpAmount);

        // Pre-space 2x-oversampled Drive + Tilt EQ character (X = 0 TUBE warm dark <-> 1 CRISP bite)
        const float preDriveGain   = 1.0f + (1.85f + 1.45f * driveBias) * driveAmount;
        const float preDriveAsym   = 0.26f * (1.0f - driveBias) * driveAmount;
        const float preDriveComp   = 1.0f / (1.0f + (0.44f + 0.24f * driveBias) * driveAmount);
        const float driveTiltAmt   = (2.0f * driveBias - 1.0f) * (0.32f * driveAmount);

        // Smooth click-free Filter bypass wet blend (0.980 .. 1.000 fades smoothly when resonance is near 0)
        const float lpBlend = (toneResonance > 0.04f)
                                  ? 1.0f
                                  : std::clamp((1.0f - toneCutoff) / 0.022f, 0.0f, 1.0f);

        const bool runShimmer = (shimmerAmount > 0.002f) || (shimEnergy > 1e-7f);
        const float mudCutAmt = (patchMask == MaskSubOrgan) ? 0.08f : 0.24f;

        // Compact stack-resident 64-sample micro-block buffers (fits completely in L1 cache!)
        static constexpr int kSub = 64;
        float bDryL[kSub], bDryR[kSub];
        float bChL[kSub],  bChR[kSub];
        float bEchoL[kSub], bEchoR[kSub];
        float bRevL[kSub], bRevR[kSub];
        float layL[kSub],  layR[kSub];
        float glChoirL[kSub], glChoirR[kSub];
        float bPink[kSub], bRosin[kSub];

        for (int base = 0; base < numSamples; base += kSub) {
            const int subN = std::min(kSub, numSamples - base);
            const float subDt = static_cast<float>(subN);
            const float invSubN = 1.0f / static_cast<float>(subN);

            // 1. Seed micro-block bus buffers + pre-compute shared pink air & silky cello rosin breath!
            float sfL = stealFadeL, sfR = stealFadeR;
            float sfChL = stealChL, sfChR = stealChR;
            const float sfDec = stealFadeDecay;
            uint32_t ns = noiseSeed;
            float pb0 = pinkB0, pb1 = pinkB1, pb2 = pinkB2;
            float rLp = rosinLp, rBp = rosinBp;
            const bool needPink = enSigur || enGlass;

            for (int i = 0; i < subN; ++i) {
                bDryL[i] = sfL; bDryR[i] = sfR;
                sfL *= sfDec; sfR *= sfDec;
                bChL[i] = sfChL; bChR[i] = sfChR;
                sfChL *= sfDec; sfChR *= sfDec;
                bEchoL[i] = 0.0f; bEchoR[i] = 0.0f;
                bRevL[i] = 0.0f;  bRevR[i] = 0.0f;
                if (needPink) {
                    ns = ns * 1664525u + 1013904223u;
                    const float w = (static_cast<float>(ns >> 9) * (1.0f / 4194304.0f)) - 1.0f;
                    pb0 = 0.9970f * pb0 + w * 0.0290f;
                    pb1 = 0.9850f * pb1 + w * 0.0325f;
                    pb2 = 0.9500f * pb2 + w * 0.0480f;
                    const float pk = pb0 + pb1 + pb2 + w * 0.18f;
                    bPink[i] = pk;
                    if (enSigur) {
                        const float rHp = pk - rLp - 0.34f * rBp;
                        rBp += rosinF * rHp;
                        rLp += rosinF * rBp;
                        bRosin[i] = rBp;
                    }
                }
            }
            stealFadeL = (std::abs(sfL) < 1e-12f) ? 0.0f : sfL;
            stealFadeR = (std::abs(sfR) < 1e-12f) ? 0.0f : sfR;
            stealChL   = (std::abs(sfChL) < 1e-12f) ? 0.0f : sfChL;
            stealChR   = (std::abs(sfChR) < 1e-12f) ? 0.0f : sfChR;
            noiseSeed = ns;
            pinkB0 = pb0; pinkB1 = pb1; pinkB2 = pb2;
            rosinLp = rLp; rosinBp = rBp;

            // Advance slow global LFO phases once per 64-sample micro-block
            driftPhase += driftInc * subDt;     if (driftPhase >= 1.0f) driftPhase -= 1.0f;
            wowPhase += wowInc * subDt;         if (wowPhase >= 1.0f) wowPhase -= 1.0f;
            flutterPhase += flutterInc * subDt; if (flutterPhase >= 1.0f) flutterPhase -= 1.0f;
            choirBreathPhase += 0.21f * invSr * subDt; if (choirBreathPhase >= 1.0f) choirBreathPhase -= 1.0f;
            const float analogDrift = 0.0020f * driftScale * fastSinUnit(driftPhase);

            // Smooth per-layer fade gains (click-free layer toggles & preset switches!)
            float lgPrev[5], lgNext[5];
            float effLayerCount = 0.0f;
            for (int k = 0; k < 5; ++k) {
                const size_t ku = static_cast<size_t>(k);
                lgPrev[k] = layerGain[ku];
                layerGain[ku] += layerFadeCoeff * (targetLayerGain[k] - layerGain[ku]);
                if (targetLayerGain[k] == 0.0f && layerGain[ku] < 1e-4f) layerGain[ku] = 0.0f;
                if (targetLayerGain[k] == 1.0f && layerGain[ku] > 0.9999f) layerGain[ku] = 1.0f;
                lgNext[k] = layerGain[ku];
                effLayerCount += lgNext[k];
            }
            const float layerNorm = 1.0f / std::pow(std::max(1.0f, effLayerCount), 0.48f);
            const float baseOutLevel = layerNorm * masterGain * masterMix;

            // 2. Per-voice control-rate pitch/expression update with per-sample inc interpolation targets!
            float avgSlide = 0.5f, avgPres = 0.0f, avgVel = 0.7f;
            if (anyActive) {
                float sAcc = 0.0f, pAcc = 0.0f, vAcc = 0.0f;
                const float maxSafeFreq = srF * 0.42f;
                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    v.prevCachedInc = v.cachedInc;
                    if (!v.frozen) {
                        v.smoothBend += bendSmoothCoeff * (chBendSemis[cu] - v.smoothBend);
                    }
                    if (std::abs(v.glideSemis) > 1e-4f) {
                        if (glideAmount <= 0.005f) {
                            v.glideSemis *= 0.20f;
                        } else {
                            const float glideTau = 0.006f + 0.34f * glideAmount * glideAmount;
                            v.glideSemis *= std::exp(-(subDt * invSr) / glideTau);
                        }
                        if (std::abs(v.glideSemis) < 1e-4f) v.glideSemis = 0.0f;
                    }
                    v.swellGain0 = v.swellGain1;
                    if (v.swellPhase < 1.0f) {
                        if (swellAmount <= 0.005f) {
                            v.swellPhase = 1.0f;
                            v.swellGain1 = 1.0f;
                        } else {
                            const float swellRiseSec = 0.035f + 1.15f * swellAmount * swellAmount;
                            v.swellPhase = std::min(1.0f, v.swellPhase + (subDt * invSr) / swellRiseSec);
                            const float sp = v.swellPhase;
                            v.swellGain1 = sp * sp * (3.0f - 2.0f * sp);
                        }
                    } else {
                        v.swellGain1 = 1.0f;
                    }
                    const float midiF = std::clamp(static_cast<float>(v.midiNote) + v.smoothBend + v.glideSemis, 12.0f, 136.0f);
                    v.cachedFreq = std::clamp(440.0f * std::pow(2.0f, (midiF - 69.0f) / 12.0f), 16.0f, maxSafeFreq);
                    v.cachedInc = std::clamp(v.cachedFreq * invSr, 1e-5f, 0.42f);
                    v.noteAgeSec += invSr * subDt;
                    v.lastOutL = 0.0f;
                    v.lastOutR = 0.0f;
                    v.lastChL  = 0.0f;
                    v.lastChR  = 0.0f;
                    v.lastMaxEnv = 0.0f;
                    sAcc += chSlide[cu];
                    pAcc += chPressure[cu];
                    vAcc += v.velocity;
                }
                const float invN = 1.0f / static_cast<float>(nActive);
                avgSlide = sAcc * invN;
                avgPres  = pAcc * invN;
                avgVel   = vAcc * invN;
            }

            // ---- LAYER 0: MkgeeTape (Woody FM Tine Pluck -> Sustaining Tape-Warped Electric Bed) ----
            if (enMkgee && anyActive) {
                for (int i = 0; i < subN; ++i) { layL[i] = 0.0f; layR[i] = 0.0f; }

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active || v.isSplitBass) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], pres = chPressure[cu];
                    const float vel = v.velocity, vel2 = vel * vel;

                    const float cutHz = std::clamp(
                        620.0f + 2600.0f * vel2
                               + (850.0f + 6200.0f * vel2) * v.tineEnv
                               + 1500.0f * slide + 800.0f * pres,
                        420.0f, std::min(9200.0f, nyqClamp));
                    const float lpC = fastOnePoleCoeff(cutHz * invSr);

                    const float tapeWarble = 1.0f
                        + (0.0044f * driftScale) * fastSinWrap2(wowPhase + v.mkWowOff)
                        + (0.0011f * driftScale) * fastSinWrap2(flutterPhase + v.mkWowOff);
                    const float mkInc0 = std::clamp(v.prevCachedInc * tapeWarble, 1e-5f, 0.43f);
                    const float mkInc1 = std::clamp(v.cachedInc * tapeWarble, 1e-5f, 0.43f);
                    const float mkIncStep = (mkInc1 - mkInc0) * invSubN;
                    // Smooth Nyquist crossfades instead of hard boolean jumps!
                    const float h2Fade = std::clamp((0.44f - 2.0f * mkInc1) * 16.0f, 0.0f, 1.0f);
                    const float hiFade = std::clamp((0.44f - 4.0f * mkInc1) * 16.0f, 0.0f, 1.0f);

                    const float panR = 0.5f + 0.45f * v.pan;
                    const float panL = 1.0f - panR;
                    const float velGain = (0.26f + 0.74f * vel) * 0.42f;
                    const float pL = (0.42f + 0.58f * panL) * velGain;
                    const float pR = (0.42f + 0.58f * panR) * velGain;
                    const float panV = 0.16f * v.pan;
                    const float drive = 1.08f + 1.45f * vel2 + 0.55f * pres + 0.35f * driveAmount;
                    const float mod2Base = h2Fade * ((0.34f + 2.25f * vel2 * (0.62f + 0.38f * slide)) * 0.15915494f);
                    const float mod4Base = hiFade * ((0.14f + 1.55f * vel2) * 0.15915494f);
                    const float chimeGain = hiFade * 0.36f * vel2;
                    const float pluckGain = hiFade * 0.30f * vel2;
                    const bool rel = v.releasing;
                    const float relM = v.fastRel ? fastRelMul : mkRel;
                    const float mkSus = 0.44f + 0.28f * swellAmount;
                    float swG = v.swellGain0;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;

                    float p1 = v.mkP1, p2 = v.mkP2, p3 = v.mkP3, p4 = v.mkP4;
                    float lp = v.mkLp;
                    float env = v.envMk, tEnv = v.tineEnv, plEnv = v.pluckEnv;
                    bool att = v.mkAttack;
                    float curInc = mkInc0;
                    float lastL = 0.0f, lastR = 0.0f;

                    for (int i = 0; i < subN; ++i) {
                        curInc += mkIncStep;
                        swG += swStep;
                        if (rel) {
                            env *= relM;
                        } else if (att) {
                            env += mkAtt;
                            if (env >= 1.0f) { env = 1.0f; att = false; }
                        } else {
                            // Exponential decay from pluck transient (1.0) onto warm sustaining electric-piano bed (0.44..0.72)!
                            env = mkSus + (env - mkSus) * mkDec;
                        }
                        const float inc1 = std::min(0.45f, curInc * 0.9974f);
                        const float inc2 = std::min(0.45f, curInc * 1.0026f);
                        const float inc3 = (h2Fade > 0.0f) ? std::min(0.46f, curInc * 2.0000f) : 0.0f;
                        const float inc4 = (hiFade > 0.0f) ? std::min(0.46f, curInc * 4.0015f) : 0.0f;

                        p1 += inc1; if (p1 >= 1.0f) p1 -= 1.0f;
                        p2 += inc2; if (p2 >= 1.0f) p2 -= 1.0f;
                        p3 += inc3; if (p3 >= 1.0f) p3 -= 1.0f;
                        p4 += inc4; if (p4 >= 1.0f) p4 -= 1.0f;

                        const float s3 = (h2Fade > 0.0f) ? (h2Fade * fastSinUnit(p3)) : 0.0f;
                        const float s4 = (hiFade > 0.0f) ? (hiFade * fastSinUnit(p4)) : 0.0f;
                        const float fmBody = fastSinSigned(p1 + (mod2Base * (0.24f + 0.76f * tEnv)) * s3 + (mod4Base * tEnv) * s4);

                        float tineChime = 0.0f;
                        if (hiFade > 0.0f) {
                            tineChime = (chimeGain * (0.20f + 0.80f * tEnv)) * s4;
                            if (plEnv > 1e-4f) tineChime += (pluckGain * plEnv) * fastSinWrap2(p4 + p3 * 0.5f);
                        }

                        const float triA = fastTriUnit(p1);
                        const float triB = fastTriUnit(p2);
                        const float rawMono = 0.56f * fmBody + 0.21f * (triA + triB)
                                            + 0.24f * s3 * (0.34f + 0.66f * tEnv) + tineChime;
                        lp += lpC * (rawMono - lp);

                        const float preSat = lp * drive;
                        const float sat = fastTanh(preSat + 0.14f * preSat * preSat) - 0.035f * lp * lp;
                        const float side = 0.22f * (triA - triB) + tineChime * panV;

                        const float envS = ((!rel && att) ? (env * env * (3.0f - 2.0f * env)) : env) * swG;
                        lastL = (sat + side) * envS * pL;
                        lastR = (sat - side) * envS * pR;
                        layL[i] += lastL;
                        layR[i] += lastR;

                        tEnv  *= tineDec;
                        plEnv *= pluckDec;
                    }
                    if (env < 1e-6f) env = 0.0f;
                    if (tEnv < 1e-6f) tEnv = 0.0f;
                    if (plEnv < 1e-6f) plEnv = 0.0f;
                    v.mkP1 = p1; v.mkP2 = p2; v.mkP3 = p3; v.mkP4 = p4;
                    v.mkLp = (std::abs(lp) < 1e-18f) ? 0.0f : lp;
                    v.envMk = env; v.tineEnv = tEnv; v.pluckEnv = plEnv; v.mkAttack = att;
                    v.lastOutL += lastL * 0.62f * lgNext[0];
                    v.lastOutR += lastR * 0.62f * lgNext[0];
                    v.lastChL  += lastL * 0.86f * lgNext[0];
                    v.lastChR  += lastR * 0.86f * lgNext[0];
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env * v.swellGain1 * lgNext[0]);
                }

                float hpL = mkBusHpL, hpR = mkBusHpR, airL = mkBusAirL, airR = mkBusAirR, dcL = mkBusDcL, dcR = mkBusDcR;
                const float hpC = mkHpCoeff, airC = mkAirCoeff, dcC = mkDcCoeff;
                const float gStep0 = (lgNext[0] - lgPrev[0]) * invSubN;
                float g0 = lgPrev[0];
                for (int i = 0; i < subN; ++i) {
                    g0 += gStep0;
                    dcL += dcC * (layL[i] - dcL);
                    dcR += dcC * (layR[i] - dcR);
                    const float cL = layL[i] - dcL;
                    const float cR = layR[i] - dcR;
                    hpL += hpC * (cL - hpL);
                    hpR += hpC * (cR - hpR);
                    const float clL = cL - 0.60f * hpL;
                    const float clR = cR - 0.60f * hpR;
                    airL += airC * (clL - airL);
                    airR += airC * (clR - airR);
                    const float l = (clL + 0.40f * (clL - airL)) * g0;
                    const float r = (clR + 0.40f * (clR - airR)) * g0;
                    bDryL[i]  += l * 0.62f; bDryR[i]  += r * 0.62f;
                    bChL[i]   += l * 0.86f; bChR[i]   += r * 0.86f;
                    bEchoL[i] += l * 0.54f; bEchoR[i] += r * 0.54f;
                    bRevL[i]  += l * 0.52f; bRevR[i]  += r * 0.52f;
                }
                mkBusHpL  = (std::abs(hpL)  < 1e-12f) ? 0.0f : hpL;
                mkBusHpR  = (std::abs(hpR)  < 1e-12f) ? 0.0f : hpR;
                mkBusAirL = (std::abs(airL) < 1e-12f) ? 0.0f : airL;
                mkBusAirR = (std::abs(airR) < 1e-12f) ? 0.0f : airR;
                mkBusDcL  = (std::abs(dcL)  < 1e-12f) ? 0.0f : dcL;
                mkBusDcR  = (std::abs(dcR)  < 1e-12f) ? 0.0f : dcR;
            }

            // ---- LAYER 1: SigurBow (Lush 3-Voice Bowed Chamber String Ensemble + Octave Swell, ZERO Dissonant +7!) ----
            if (enSigur && anyActive) {
                for (int i = 0; i < subN; ++i) { layL[i] = 0.0f; layR[i] = 0.0f; }

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active || v.isSplitBass) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], pres = chPressure[cu];
                    const float vel = v.velocity;

                    const float bowOpen = std::min(1.0f, 0.24f + 0.64f * v.bowHarmEnv + 0.44f * pres + 0.30f * slide);
                    const float cutHz = std::clamp(
                        380.0f + 3900.0f * bowOpen * (0.35f + 0.65f * vel),
                        260.0f, std::min(7000.0f, nyqClamp));
                    const float fB = std::min(0.76f, 2.0f * fastSinUnit(0.5f * cutHz * invSr));
                    const float sC = fastOnePoleCoeff(cutHz * 0.85f * invSr);

                    v.bowVibPh += 4.85f * invSr * subDt;
                    if (v.bowVibPh >= 1.0f) v.bowVibPh -= 1.0f;
                    const float vibAmt = 0.0027f * std::clamp((v.noteAgeSec - 0.14f) * 3.0f, 0.0f, 1.0f) * (0.60f + 0.60f * pres);
                    const float vibMul = (1.0f + vibAmt * fastSinUnit(v.bowVibPh)) * (1.0f + 0.55f * analogDrift);
                    const float bInc0 = std::clamp(v.prevCachedInc * vibMul, 1e-5f, 0.43f);
                    const float bInc1 = std::clamp(v.cachedInc * vibMul, 1e-5f, 0.43f);
                    const float bIncStep = (bInc1 - bInc0) * invSubN;
                    const float octFade = std::clamp((0.44f - 2.0f * bInc1) * 16.0f, 0.0f, 1.0f);

                    const float attStep = bowAttBase * (0.72f + 0.92f * vel + 0.65f * pres);
                    const float harmStep = bowHarmAtt * (0.70f + 0.65f * pres);
                    const bool rel = v.releasing;
                    const float relM = v.fastRel ? fastRelMul : bowRel;
                    const float gainMul = (0.32f + 0.68f * vel) * (0.68f + 0.44f * pres) * 0.78f;
                    const float octPres = octFade * (0.28f + 0.30f * pres);
                    const float rosinPres = 0.040f + 0.090f * pres;
                    const float panR = 0.5f + 0.45f * v.pan;
                    const float panL = 1.0f - panR;
                    const float pL = (0.46f + 0.54f * panL) * gainMul;
                    const float pR = (0.46f + 0.54f * panR) * gainMul;

                    float p1 = v.bowP1, p2 = v.bowP2, p3 = v.bowP5, pO = v.bowPOct;
                    float lp = v.bowLp, bp = v.bowBp, sLp = v.bowSideLp;
                    float env = v.envBow, hEnv = v.bowHarmEnv, brEnv = v.bowBreathEnv;
                    float curInc = bInc0;
                    const float bInv1_0 = 1.0f / std::max(1e-6f, std::min(0.45f, bInc0 * 0.9956f));
                    const float bInv1_1 = 1.0f / std::max(1e-6f, std::min(0.45f, bInc1 * 0.9956f));
                    const float bInv1Step = (bInv1_1 - bInv1_0) * invSubN;
                    const float bInv2_0 = 1.0f / std::max(1e-6f, std::min(0.45f, bInc0 * 1.0044f));
                    const float bInv2_1 = 1.0f / std::max(1e-6f, std::min(0.45f, bInc1 * 1.0044f));
                    const float bInv2Step = (bInv2_1 - bInv2_0) * invSubN;
                    float inv1 = bInv1_0, inv2 = bInv2_0;
                    float swG = v.swellGain0;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;
                    float lastL = 0.0f, lastR = 0.0f;

                    for (int i = 0; i < subN; ++i) {
                        curInc += bIncStep;
                        inv1 += bInv1Step;
                        inv2 += bInv2Step;
                        swG += swStep;
                        if (!rel) {
                            env = std::min(1.0f, env + attStep);
                            hEnv = std::min(1.0f, hEnv + harmStep);
                        } else {
                            env *= relM;
                            hEnv *= relM;
                        }
                        brEnv *= bowBrDec;

                        // 3-string lush chamber section (zero per-sample fdiv!)
                        const float inc1 = std::min(0.45f, curInc * 0.9956f);
                        const float inc2 = std::min(0.45f, curInc * 1.0044f);
                        const float inc3 = std::min(0.45f, curInc * 0.9992f);
                        const float incO = (octFade > 0.0f) ? std::min(0.46f, curInc * 2.0000f) : 0.0f;

                        p1 += inc1; if (p1 >= 1.0f) p1 -= 1.0f;
                        p2 += inc2; if (p2 >= 1.0f) p2 -= 1.0f;
                        p3 += inc3; if (p3 >= 1.0f) p3 -= 1.0f;
                        pO += incO; if (pO >= 1.0f) pO -= 1.0f;

                        const float strL = 0.52f * blepSawFast(p1, inc1, inv1) + 0.48f * fastTriUnit(p1);
                        const float strR = 0.52f * blepSawFast(p2, inc2, inv2) + 0.48f * fastTriUnit(p2);
                        const float strC = fastTriUnit(p3);
                        const float srcM = 0.36f * (strL + strR) + 0.24f * strC
                                         + (hEnv * octPres) * fastSinUnit(pO)
                                         + bRosin[i] * (rosinPres + 0.130f * brEnv);

                        bp += fB * (srcM - lp - 0.80f * bp);
                        lp += fB * bp;
                        sLp += sC * (0.36f * (strL - strR) - sLp);

                        const float envS = ((!rel && env < 1.0f) ? (env * env * (3.0f - 2.0f * env)) : env) * swG;
                        const float wide = sLp * (0.45f + 0.55f * hEnv);
                        lastL = (lp + wide) * envS * pL;
                        lastR = (lp - wide) * envS * pR;
                        layL[i] += lastL;
                        layR[i] += lastR;
                    }
                    if (brEnv < 1e-6f) brEnv = 0.0f;
                    if (env < 1e-6f) env = 0.0f;
                    v.bowP1 = p1; v.bowP2 = p2; v.bowP5 = p3; v.bowPOct = pO;
                    v.bowLp = (std::abs(lp) < 1e-18f) ? 0.0f : lp;
                    v.bowBp = (std::abs(bp) < 1e-18f) ? 0.0f : bp;
                    v.bowSideLp = (std::abs(sLp) < 1e-18f) ? 0.0f : sLp;
                    v.envBow = env; v.bowHarmEnv = hEnv; v.bowBreathEnv = brEnv;
                    v.lastOutL += lastL * 0.56f * lgNext[1];
                    v.lastOutR += lastR * 0.56f * lgNext[1];
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env * v.swellGain1 * lgNext[1]);
                }

                const float gStep1 = (lgNext[1] - lgPrev[1]) * invSubN;
                float g1 = lgPrev[1];
                for (int i = 0; i < subN; ++i) {
                    g1 += gStep1;
                    const float l = layL[i] * g1, r = layR[i] * g1;
                    bDryL[i]  += l * 0.56f; bDryR[i]  += r * 0.56f;
                    bChL[i]   += l * 0.66f; bChR[i]   += r * 0.66f;
                    bEchoL[i] += l * 0.42f; bEchoR[i] += r * 0.42f;
                    bRevL[i]  += l * 0.90f; bRevR[i]  += r * 0.90f;
                }
            }

            // ---- LAYER 2: SubOrgan (Full-Sustain Mono-Centered Locked -12 Analog Sub + Warm Drawbar Organ) ----
            if (enSub && anyActive) {
                for (int i = 0; i < subN; ++i) { layL[i] = 0.0f; }
                const bool organLayerActive = (targetLayerGain[2] > 0.0f) || (lgNext[2] > 1e-4f);

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active || (!organLayerActive && !v.isSplitBass)) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], vel = v.velocity;

                    const float cutHz = std::clamp(
                        165.0f + 1020.0f * vel * (0.26f + 0.74f * v.filterEnv) * (0.55f + 0.45f * slide),
                        115.0f, std::min(2400.0f, nyqClamp));
                    const float subC = fastOnePoleCoeff(cutHz * invSr);

                    const float octMul = (v.isSplitBass || v.midiNote >= 48) ? 0.5f : 1.0f;
                    const float subInc0 = std::clamp(v.prevCachedInc * octMul, 1e-5f, 0.43f);
                    const float subInc1 = std::clamp(v.cachedInc * octMul, 1e-5f, 0.43f);
                    const float subIncStep = (subInc1 - subInc0) * invSubN;
                    const float s2Fade = std::clamp((0.44f - 2.0f * subInc1) * 16.0f, 0.0f, 1.0f);
                    const float s3Fade = std::clamp((0.44f - 3.0f * subInc1) * 16.0f, 0.0f, 1.0f);

                    const float highTame = std::clamp(1.0f - (static_cast<float>(v.midiNote) - 56.0f) / 28.0f, 0.28f, 1.0f);
                    const float gainMul = (0.30f + 0.70f * vel) * (0.58f + 0.42f * highTame) * (v.isSplitBass ? 0.28f : 0.24f);
                    const bool rel = v.releasing;
                    const float relM = v.fastRel ? fastRelMul : subRel;
                    constexpr float kSubSustain = 0.92f;

                    float p1 = v.subP1, p2 = v.subP2, p3 = v.subP3;
                    float lp1 = v.subLp1, lp2 = v.subLp2;
                    float env = v.envSub, fEnv = v.filterEnv;
                    bool att = v.subAttack;
                    float curInc = subInc0;
                    float swG = v.swellGain0;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;
                    float lastS = 0.0f;

                    for (int i = 0; i < subN; ++i) {
                        curInc += subIncStep;
                        swG += swStep;
                        if (rel) {
                            env *= relM;
                        } else if (att) {
                            env += subAtt;
                            if (env >= 1.0f) { env = 1.0f; att = false; }
                        } else {
                            // True organ full sustain plateau (0.92) — holds indefinitely while note/vocal is held!
                            env = kSubSustain + (env - kSubSustain) * subDec;
                        }
                        fEnv *= filtDec;

                        const float invSub = 1.0f / std::max(1e-6f, curInc);
                        p1 += curInc; if (p1 >= 1.0f) p1 -= 1.0f;
                        p2 += (s2Fade > 0.0f ? curInc * 2.0f : 0.0f); if (p2 >= 1.0f) p2 -= 1.0f;
                        p3 += (s3Fade > 0.0f ? curInc * 3.0f : 0.0f); if (p3 >= 1.0f) p3 -= 1.0f;

                        const float rawSaw = blepSawFast(p1, curInc, invSub);
                        lp1 += subC * (rawSaw - lp1);
                        lp2 += subC * (lp1 - lp2);
                        const float drawbar = ((s2Fade * 0.16f * fastSinUnit(p2))
                                             + (s3Fade * 0.055f * fastSinUnit(p3))) * highTame;
                        const float envS = ((!rel && att) ? (env * env * (3.0f - 2.0f * env)) : env) * swG;
                        lastS = (0.62f * fastSinUnit(p1) + 0.38f * lp2 + drawbar) * envS * gainMul;
                        if (v.isSplitBass) {
                            bDryL[i] += lastS; bDryR[i] += lastS;
                            bRevL[i] += lastS * 0.04f; bRevR[i] += lastS * 0.04f;
                        } else {
                            layL[i] += lastS;
                        }
                    }
                    if (env < 1e-6f) env = 0.0f;
                    if (fEnv < 1e-6f) fEnv = 0.0f;
                    v.subP1 = p1; v.subP2 = p2; v.subP3 = p3;
                    v.subLp1 = (std::abs(lp1) < 1e-18f) ? 0.0f : lp1;
                    v.subLp2 = (std::abs(lp2) < 1e-18f) ? 0.0f : lp2;
                    v.envSub = env; v.filterEnv = fEnv; v.subAttack = att;
                    const float effSubLg = v.isSplitBass ? 1.0f : lgNext[2];
                    v.lastOutL += lastS * effSubLg;
                    v.lastOutR += lastS * effSubLg;
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env * v.swellGain1 * effSubLg);
                }

                const float gStep2 = (lgNext[2] - lgPrev[2]) * invSubN;
                float g2 = lgPrev[2];
                for (int i = 0; i < subN; ++i) {
                    g2 += gStep2;
                    const float s = layL[i] * g2;
                    bDryL[i] += s; bDryR[i] += s;
                    bRevL[i] += s * 0.05f; bRevR[i] += s * 0.05f;
                }
            }

            // ---- LAYER 3: Vangelis (Analog Detuned PolyBLEP Brass Swell, Per-Sample Pitch Ramp) ----
            if (enVang && anyActive) {
                for (int i = 0; i < subN; ++i) { layL[i] = 0.0f; layR[i] = 0.0f; }

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active || v.isSplitBass) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], pres = chPressure[cu];
                    const float vel = v.velocity, vel2 = vel * vel;

                    const float brassShape = std::min(1.0f, 0.20f * vel +
                        v.vangBrassEnv * (0.55f + 0.45f * std::exp(-v.noteAgeSec * 1.25f)));
                    const float cutHz = std::clamp(
                        220.0f + 4100.0f * brassShape * (0.25f + 0.75f * vel2) + 1650.0f * pres + 850.0f * slide,
                        200.0f, std::min(7400.0f, nyqClamp));
                    const float fSvf = std::min(0.75f, 2.0f * fastSinUnit(0.5f * cutHz * invSr));
                    const float fLp2 = std::min(0.84f, fSvf * 1.32f);
                    const float sC   = fastOnePoleCoeff(cutHz * 0.90f * invSr);

                    const float vDrift = 1.0f + 0.0022f * driftScale * fastSinWrap2(driftPhase + v.driftOff);
                    const float vInc0 = std::clamp(v.prevCachedInc * vDrift, 1e-5f, 0.43f);
                    const float vInc1 = std::clamp(v.cachedInc * vDrift, 1e-5f, 0.43f);
                    const float vIncStep = (vInc1 - vInc0) * invSubN;

                    const float gainMul = (0.34f + 0.66f * vel) * (0.72f + 0.36f * pres) * 0.42f;
                    const float wideScale = 0.28f * brassShape;
                    const float panR = 0.5f + 0.45f * v.pan;
                    const float panL = 1.0f - panR;
                    const float pL = (0.52f + 0.38f * panL) * gainMul;
                    const float pR = (0.52f + 0.38f * panR) * gainMul;
                    const bool rel = v.releasing;
                    const float relM = v.fastRel ? fastRelMul : vangRel;

                    float p1 = v.vangP1, p2 = v.vangP2, pS = v.vangSub;
                    float lp = v.vangLp, bp = v.vangBp, lp2 = v.vangLp2, sLp = v.vangSideLp;
                    float env = v.envVang, brEnv = v.vangBrassEnv;
                    float curInc = vInc0;
                    const float vInv1_0 = 1.0f / std::max(1e-6f, std::min(0.45f, vInc0 * 0.9950f));
                    const float vInv1_1 = 1.0f / std::max(1e-6f, std::min(0.45f, vInc1 * 0.9950f));
                    const float vInv1Step = (vInv1_1 - vInv1_0) * invSubN;
                    const float vInv2_0 = 1.0f / std::max(1e-6f, std::min(0.45f, vInc0 * 1.0050f));
                    const float vInv2_1 = 1.0f / std::max(1e-6f, std::min(0.45f, vInc1 * 1.0050f));
                    const float vInv2Step = (vInv2_1 - vInv2_0) * invSubN;
                    float inv1 = vInv1_0, inv2 = vInv2_0;
                    float swG = v.swellGain0;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;
                    float lastL = 0.0f, lastR = 0.0f;

                    for (int i = 0; i < subN; ++i) {
                        curInc += vIncStep;
                        inv1 += vInv1Step;
                        inv2 += vInv2Step;
                        swG += swStep;
                        if (!rel) {
                            env = std::min(1.0f, env + vangAtt);
                            brEnv = std::min(1.0f, brEnv + vangBrAtt);
                        } else {
                            env *= relM;
                            brEnv *= relM;
                        }

                        const float inc1 = std::min(0.45f, curInc * 0.9950f);
                        const float inc2 = std::min(0.45f, curInc * 1.0050f);
                        const float incS = curInc * 0.5f;

                        p1 += inc1; if (p1 >= 1.0f) p1 -= 1.0f;
                        p2 += inc2; if (p2 >= 1.0f) p2 -= 1.0f;
                        pS += incS; if (pS >= 1.0f) pS -= 1.0f;

                        const float sawL = blepSawFast(p1, inc1, inv1);
                        const float sawR = blepSawFast(p2, inc2, inv2);
                        const float oscM = 0.45f * (sawL + sawR) + 0.24f * fastSinUnit(pS);

                        bp += fSvf * (oscM - lp - 0.68f * bp);
                        lp += fSvf * bp;
                        lp2 += fLp2 * (lp - lp2);
                        sLp += sC * (wideScale * (sawL - sawR) - sLp);

                        const float envS = ((!rel && env < 1.0f) ? (env * env * (3.0f - 2.0f * env)) : env) * swG;
                        lastL = (lp2 + sLp) * envS * pL;
                        lastR = (lp2 - sLp) * envS * pR;
                        layL[i] += lastL;
                        layR[i] += lastR;
                    }
                    if (env < 1e-6f) env = 0.0f;
                    v.vangP1 = p1; v.vangP2 = p2; v.vangSub = pS;
                    v.vangLp = (std::abs(lp) < 1e-18f) ? 0.0f : lp;
                    v.vangBp = (std::abs(bp) < 1e-18f) ? 0.0f : bp;
                    v.vangLp2 = (std::abs(lp2) < 1e-18f) ? 0.0f : lp2;
                    v.vangSideLp = (std::abs(sLp) < 1e-18f) ? 0.0f : sLp;
                    v.envVang = env; v.vangBrassEnv = brEnv;
                    v.lastOutL += lastL * 0.72f * lgNext[3];
                    v.lastOutR += lastR * 0.72f * lgNext[3];
                    v.lastChL  += lastL * 0.44f * lgNext[3];
                    v.lastChR  += lastR * 0.44f * lgNext[3];
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env * v.swellGain1 * lgNext[3]);
                }

                const float gStep3 = (lgNext[3] - lgPrev[3]) * invSubN;
                float g3 = lgPrev[3];
                for (int i = 0; i < subN; ++i) {
                    g3 += gStep3;
                    const float l = layL[i] * g3, r = layR[i] * g3;
                    bDryL[i]  += l * 0.72f; bDryR[i]  += r * 0.72f;
                    bChL[i]   += l * 0.44f; bChR[i]   += r * 0.44f;
                    bEchoL[i] += l * 0.32f; bEchoR[i] += r * 0.32f;
                    bRevL[i]  += l * 0.62f; bRevR[i]  += r * 0.62f;
                }
            }

            // ---- LAYER 4: GlassChoir (1x f0 Bandlimited PolyBLEP Sustaining Choir + Crystalline Glass Halo) ----
            if (enGlass && anyActive) {
                for (int i = 0; i < subN; ++i) {
                    layL[i] = 0.0f; layR[i] = 0.0f;
                    glChoirL[i] = 0.0f; glChoirR[i] = 0.0f;
                }

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active || v.isSplitBass) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], vel = v.velocity;

                    v.choirVibPh += 4.65f * invSr * subDt;
                    if (v.choirVibPh >= 1.0f) v.choirVibPh -= 1.0f;
                    const float cVib = 0.0021f * std::clamp((v.noteAgeSec - 0.12f) * 3.5f, 0.0f, 1.0f);
                    const float vibMul = 1.0f + cVib * fastSinUnit(v.choirVibPh);
                    const float cInc0 = std::clamp(v.prevCachedInc * vibMul, 1e-5f, 0.43f);
                    const float cInc1 = std::clamp(v.cachedInc * vibMul, 1e-5f, 0.43f);
                    const float cIncStep = (cInc1 - cInc0) * invSubN;

                    const float hFade   = std::clamp((0.44f - 2.0f * cInc1) * 16.0f, 0.0f, 1.0f);
                    const float f12Fade = std::clamp((0.44f - 3.0f * cInc1) * 16.0f, 0.0f, 1.0f);
                    const float f24Fade = std::clamp((0.44f - 4.0f * cInc1) * 16.0f, 0.0f, 1.0f);

                    const float haloRamp = std::clamp(v.noteAgeSec * 2.2f, 0.0f, 1.0f);
                    const float gainMul = (0.30f + 0.70f * vel) * (0.76f + 0.30f * slide) * 0.76f;
                    const float panR = 0.5f + 0.45f * v.pan;
                    const float panL = 1.0f - panR;
                    const float pL = (0.45f + 0.55f * panL) * gainMul;
                    const float pR = (0.45f + 0.55f * panR) * gainMul;
                    const float invPL = 0.12f * (1.0f - panL) * gainMul;
                    const float invPR = 0.12f * (1.0f - panR) * gainMul;
                    const bool rel = v.releasing;
                    const float relM = v.fastRel ? fastRelMul : glRel;
                    constexpr float kGlassSustain = 0.86f;

                    float p1 = v.glP1, p2 = v.glP2, pH = v.glHalo, pB = v.glBell, pC = v.glCrys;
                    float env = v.envGlass, gEnv = v.glassEnv;
                    bool att = v.glassAttack;
                    float curInc = cInc0;
                    const float cInv1_0 = 1.0f / std::max(1e-6f, std::min(0.45f, cInc0 * 0.9980f));
                    const float cInv1_1 = 1.0f / std::max(1e-6f, std::min(0.45f, cInc1 * 0.9980f));
                    const float cInv1Step = (cInv1_1 - cInv1_0) * invSubN;
                    const float cInv2_0 = 1.0f / std::max(1e-6f, std::min(0.45f, cInc0 * 1.0036f));
                    const float cInv2_1 = 1.0f / std::max(1e-6f, std::min(0.45f, cInc1 * 1.0036f));
                    const float cInv2Step = (cInv2_1 - cInv2_0) * invSubN;
                    float inv1 = cInv1_0, inv2 = cInv2_0;
                    float swG = v.swellGain0;
                    const float swStep = (v.swellGain1 - v.swellGain0) * invSubN;
                    float lastBellL = 0.0f, lastBellR = 0.0f, lastGlotL = 0.0f, lastGlotR = 0.0f;

                    for (int i = 0; i < subN; ++i) {
                        curInc += cIncStep;
                        inv1 += cInv1Step;
                        inv2 += cInv2Step;
                        swG += swStep;
                        if (rel) {
                            env *= relM;
                        } else if (att) {
                            env += glAtt;
                            if (env >= 1.0f) { env = 1.0f; att = false; }
                        } else {
                            // True sustaining vocal choir plateau (0.86) while glass bell transient decays naturally!
                            env = kGlassSustain + (env - kGlassSustain) * glDec;
                        }
                        gEnv *= glHitDec;

                        const float inc1 = std::min(0.45f, curInc * 0.9980f);
                        const float inc2 = std::min(0.45f, curInc * 1.0036f);
                        const float incH = (hFade > 0.0f)   ? std::min(0.46f, curInc * 2.000f) : 0.0f;
                        const float incB = (f12Fade > 0.0f) ? std::min(0.46f, curInc * 3.001f) : 0.0f;
                        const float incC = (f24Fade > 0.0f) ? std::min(0.46f, curInc * 4.000f) : 0.0f;

                        p1 += inc1; if (p1 >= 1.0f) p1 -= 1.0f;
                        p2 += inc2; if (p2 >= 1.0f) p2 -= 1.0f;
                        pH += incH; if (pH >= 1.0f) pH -= 1.0f;
                        pB += incB; if (pB >= 1.0f) pB -= 1.0f;
                        pC += incC; if (pC >= 1.0f) pC -= 1.0f;

                        const float sOct  = hFade   * fastSinUnit(pH);
                        const float s12th = f12Fade * fastSinUnit(pB);
                        const float s24th = f24Fade * fastSinUnit(pC);
                        const float envS  = ((!rel && att) ? (env * env * (3.0f - 2.0f * env)) : env) * swG;

                        // Authentic 1x f0 bandlimited PolyBLEP detuned glottal exciter (ZERO aliasing, warm F1/F2 vowel body!)
                        const float glotL = (0.42f * blepSawFast(p1, inc1, inv1) + 0.32f * fastTriUnit(p1) + 0.065f * bPink[i]) * envS;
                        const float glotR = (0.42f * blepSawFast(p2, inc2, inv2) + 0.32f * fastTriUnit(p2) + 0.065f * bPink[i]) * envS;
                        lastGlotL = glotL * pL;
                        lastGlotR = glotR * pR;
                        glChoirL[i] += lastGlotL;
                        glChoirR[i] += lastGlotR;

                        // Delicate crystalline glass harmonica + celestial +12/+24 halo!
                        const float bellT = (0.36f * s24th + 0.30f * s12th) * (0.20f + 0.80f * gEnv);
                        const float haloS = (0.38f * sOct + 0.24f * s24th) * haloRamp;
                        const float glass = (0.18f * fastSinUnit(p1) + 0.36f * bellT + 0.26f * haloS) * envS;

                        lastBellL = glass * pL + bellT * envS * invPL;
                        lastBellR = glass * pR + bellT * envS * invPR;
                        layL[i] += lastBellL;
                        layR[i] += lastBellR;
                    }
                    if (env < 1e-6f) env = 0.0f;
                    if (gEnv < 1e-6f) gEnv = 0.0f;
                    v.glP1 = p1; v.glP2 = p2; v.glHalo = pH; v.glBell = pB; v.glCrys = pC;
                    v.envGlass = env; v.glassEnv = gEnv; v.glassAttack = att;
                    // Only feed filtered crystalline bell into dry steal-fade (NEVER raw un-formant-filtered lastGlotL sawtooth!)
                    v.lastOutL += lastBellL * 0.54f * lgNext[4];
                    v.lastOutR += lastBellR * 0.54f * lgNext[4];
                    v.lastChL  += lastBellL * 0.36f * lgNext[4];
                    v.lastChR  += lastBellR * 0.36f * lgNext[4];
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env * v.swellGain1 * lgNext[4]);
                }

                // Shared Stereo 3-Formant Human Choir Bank ("oo" <-> "oh" <-> "ah" + velvety F3 air!)
                const float breathDrift = 0.5f + 0.5f * fastSinUnit(choirBreathPhase);
                const float vowelMix = std::clamp(0.62f * avgSlide + 0.38f * breathDrift, 0.0f, 1.0f);
                const float f1Hz = std::clamp(340.0f + 320.0f * vowelMix, 240.0f, nyqClamp);
                const float f2Hz = std::clamp(920.0f + 460.0f * vowelMix + 180.0f * avgPres, 650.0f, nyqClamp);
                const float f3Hz = std::clamp(2480.0f + 360.0f * vowelMix + 240.0f * avgVel, 1800.0f, nyqClamp);
                const float f1C = std::min(0.76f, 2.0f * fastSinUnit(0.5f * f1Hz * invSr));
                const float f2C = std::min(0.76f, 2.0f * fastSinUnit(0.5f * f2Hz * invSr));
                const float f3C = std::min(0.76f, 2.0f * fastSinUnit(0.5f * f3Hz * invSr));

                float l1L = glBusF1LpL, b1L = glBusF1BpL, l2L = glBusF2LpL, b2L = glBusF2BpL, l3L = glBusF3LpL, b3L = glBusF3BpL;
                float l1R = glBusF1LpR, b1R = glBusF1BpR, l2R = glBusF2LpR, b2R = glBusF2BpR, l3R = glBusF3LpR, b3R = glBusF3BpR;

                const float gStep4 = (lgNext[4] - lgPrev[4]) * invSubN;
                float g4 = lgPrev[4];
                for (int i = 0; i < subN; ++i) {
                    g4 += gStep4;
                    const float gL = glChoirL[i], gR = glChoirR[i];
                    b1L += f1C * (gL - l1L - 0.24f * b1L);  l1L += f1C * b1L;
                    b2L += f2C * (gL - l2L - 0.20f * b2L);  l2L += f2C * b2L;
                    b3L += f3C * (gL - l3L - 0.19f * b3L);  l3L += f3C * b3L;

                    b1R += f1C * (gR - l1R - 0.24f * b1R);  l1R += f1C * b1R;
                    b2R += f2C * (gR - l2R - 0.20f * b2R);  l2R += f2C * b2R;
                    b3R += f3C * (gR - l3R - 0.19f * b3R);  l3R += f3C * b3R;

                    const float cL = 0.56f * (0.58f * b1L + 0.68f * b2L + 0.44f * b3L);
                    const float cR = 0.56f * (0.58f * b1R + 0.68f * b2R + 0.44f * b3R);
                    const float l = (layL[i] + cL) * g4;
                    const float r = (layR[i] + cR) * g4;

                    bDryL[i]  += l * 0.54f; bDryR[i]  += r * 0.54f;
                    bChL[i]   += l * 0.58f; bChR[i]   += r * 0.58f;
                    bEchoL[i] += l * 0.48f; bEchoR[i] += r * 0.48f;
                    bRevL[i]  += l * 0.92f; bRevR[i]  += r * 0.92f;
                }
                glBusF1LpL = (std::abs(l1L) < 1e-12f) ? 0.0f : l1L; glBusF1BpL = (std::abs(b1L) < 1e-12f) ? 0.0f : b1L;
                glBusF2LpL = (std::abs(l2L) < 1e-12f) ? 0.0f : l2L; glBusF2BpL = (std::abs(b2L) < 1e-12f) ? 0.0f : b2L;
                glBusF3LpL = (std::abs(l3L) < 1e-12f) ? 0.0f : l3L; glBusF3BpL = (std::abs(b3L) < 1e-12f) ? 0.0f : b3L;
                glBusF1LpR = (std::abs(l1R) < 1e-12f) ? 0.0f : l1R; glBusF1BpR = (std::abs(b1R) < 1e-12f) ? 0.0f : b1R;
                glBusF2LpR = (std::abs(l2R) < 1e-12f) ? 0.0f : l2R; glBusF2BpR = (std::abs(b2R) < 1e-12f) ? 0.0f : b2R;
                glBusF3LpR = (std::abs(l3R) < 1e-12f) ? 0.0f : l3R; glBusF3BpR = (std::abs(b3R) < 1e-12f) ? 0.0f : b3R;
            }

            // Reap finished releasing voices & update smooth dynamic polyphonic headroom scaling!
            float voiceEnvSum = 0.0f;
            for (int a = 0; a < nActive; ++a) {
                auto& v = voices[static_cast<size_t>(activeIdx[a])];
                if (!v.active) continue;
                voiceEnvSum += v.lastMaxEnv;
                if (v.releasing && v.lastMaxEnv < 1e-4f) {
                    v.active = false;
                    v.lastOutL = 0.0f;
                    v.lastOutR = 0.0f;
                }
            }
            smoothedVoiceLoad += loadSmoothCoeff * (voiceEnvSum - smoothedVoiceLoad);
            cachedVoiceNorm = 1.0f / std::sqrt(std::max(1.0f, 0.72f + 0.28f * smoothedVoiceLoad));
            const float targetOutLevel = baseOutLevel * cachedVoiceNorm;
            if (prevOutLevel == 0.0f && targetOutLevel > 0.0f && !anyActive && !tailsAudible) {
                prevOutLevel = targetOutLevel;
            }
            const float outLevelStep = (targetOutLevel - prevOutLevel) * invSubN;
            float curOutLevel = prevOutLevel;
            prevOutLevel = targetOutLevel;

            // Smooth ZDF SVF coefficients across micro-blocks (eliminates zipper noise on Filter X/Y drag!)
            const float sA1Prev = smoothSvfA1, sA2Prev = smoothSvfA2, sA3Prev = smoothSvfA3, sCompPrev = smoothSvfResComp;
            smoothSvfA1      += svfSmoothCoeff * (svfA1      - smoothSvfA1);
            smoothSvfA2      += svfSmoothCoeff * (svfA2      - smoothSvfA2);
            smoothSvfA3      += svfSmoothCoeff * (svfA3      - smoothSvfA3);
            smoothSvfResComp += svfSmoothCoeff * (svfResComp - smoothSvfResComp);
            const float sA1Step   = (smoothSvfA1      - sA1Prev)   * invSubN;
            const float sA2Step   = (smoothSvfA2      - sA2Prev)   * invSubN;
            const float sA3Step   = (smoothSvfA3      - sA3Prev)   * invSubN;
            const float sCompStep = (smoothSvfResComp - sCompPrev) * invSubN;
            float curSvfA1 = sA1Prev, curSvfA2 = sA2Prev, curSvfA3 = sA3Prev, curSvfComp = sCompPrev;

            // 3. Register-Resident Studio Master FX Chain:
            //    Warp Chorus -> 2x-Oversampled Pre-Space Drive + Tilt EQ -> Anti-Aliased Tape Echo
            //    -> 22ms Pre-Delay + 4-Allpass Diffused Hadamard FDN + 4-Head True-Stereo Silk Shimmer
            //    -> 250Hz Console Trim -> Click-Free ZDF Filter -> 0.89 Soft Ceiling
            float* dstL = outL + base;
            float* dstR = (outR != nullptr) ? (outR + base) : nullptr;
            const float fdnScale    = 1.0f - 0.34f * shimFbWeight;
            const float shimInj     = 0.42f * shimFbWeight;
            const float echoSatGain = (1.0f + 0.40f * driveAmount) * (1.0f / 0.88f);
            const float echoEAlpha  = 1.0f - echoEnergyDecay;
            const float shimEAlpha  = 1.0f - shimEnergyDecay;
            const float revEAlpha   = 1.0f - revEnergyDecay;

            for (int i = 0; i < subN; ++i) {
                curOutLevel += outLevelStep;

                // ---- Macro 5: Gain-Compensated BBD Dimension Stereo Chorus (WARP) ----
                chorusLfo1 += chLfo1Inc; if (chorusLfo1 >= 1.0f) chorusLfo1 -= 1.0f;
                chorusLfo2 += chLfo2Inc; if (chorusLfo2 >= 1.0f) chorusLfo2 -= 1.0f;
                chorusBufL[static_cast<size_t>(chorusWrite)] = bChL[i];
                chorusBufR[static_cast<size_t>(chorusWrite)] = bChR[i];

                const float dL  = chorusBase1 + effChorusDepth * fastSinUnit(chorusLfo1);
                const float dR  = chorusBase2 + effChorusDepth * fastSinUnit(chorusLfo2);
                const float dL2 = chorusBase2 - 0.65f * effChorusDepth * fastCosUnit(chorusLfo1);
                const float dR2 = chorusBase1 + 0.65f * effChorusDepth * fastCosUnit(chorusLfo2);

                const float chRawL = chWetScale * (0.44f * readRing<kChorusBufSize>(chorusBufL, chorusWrite, dL)
                                                 + 0.22f * readRing<kChorusBufSize>(chorusBufR, chorusWrite, dL2));
                const float chRawR = chWetScale * (0.44f * readRing<kChorusBufSize>(chorusBufR, chorusWrite, dR)
                                                 + 0.22f * readRing<kChorusBufSize>(chorusBufL, chorusWrite, dR2));
                chorusWrite = (chorusWrite + 1) & kChorusBufMask;

                // Soft analog BBD warmth LPF on chorus return
                chorusLpL += chorusLpCoeff * (chRawL - chorusLpL);
                chorusLpR += chorusLpCoeff * (chRawR - chorusLpR);
                const float chOutL = chorusLpL;
                const float chOutR = chorusLpR;

                // ---- Macro 4: Pre-Space 2x-Oversampled Smooth tanh Drive + Tube/Crisp Tilt EQ ----
                float dryL = (bDryL[i] + chOutL) * warpDryComp;
                float dryR = (bDryR[i] + chOutR) * warpDryComp;
                float driveSendL = 0.0f, driveSendR = 0.0f;
                if (driveAmount > 0.001f) {
                    // 2x oversampled midpoint + current sample saturation -> suppresses odd-harmonic aliasing!
                    const float midL = 0.5f * (drivePrevL + dryL);
                    const float midR = 0.5f * (drivePrevR + dryR);
                    drivePrevL = dryL;
                    drivePrevR = dryR;

                    const float mL = midL * preDriveGain;
                    const float mR = midR * preDriveGain;
                    const float cL = dryL * preDriveGain;
                    const float cR = dryR * preDriveGain;

                    const float satMidL = fastTanh(mL + preDriveAsym * mL * mL);
                    const float satMidR = fastTanh(mR + preDriveAsym * mR * mR);
                    const float satCurL = fastTanh(cL + preDriveAsym * cL * cL);
                    const float satCurR = fastTanh(cR + preDriveAsym * cR * cR);

                    float drvL = 0.5f * (satMidL + satCurL) * preDriveComp;
                    float drvR = 0.5f * (satMidR + satCurR) * preDriveComp;

                    // Remove asymmetric DC offset
                    driveDcL += masterDcCoeff * (drvL - driveDcL);
                    driveDcR += masterDcCoeff * (drvR - driveDcR);
                    drvL -= driveDcL;
                    drvR -= driveDcR;

                    // Musical X-axis Tilt EQ around 1.25 kHz (0 = warm dark tube, 1 = crisp present crunch)
                    driveTiltLpL += driveTiltCoeff * (drvL - driveTiltLpL);
                    driveTiltLpR += driveTiltCoeff * (drvR - driveTiltLpR);
                    const float hiL = drvL - driveTiltLpL;
                    const float hiR = drvR - driveTiltLpR;
                    drvL = drvL + driveTiltAmt * (hiL - 0.55f * driveTiltLpL);
                    drvR = drvR + driveTiltAmt * (hiR - 0.55f * driveTiltLpR);

                    // Feed saturated harmonic color into Delay & Reverb sends while keeping reverb tails clean!
                    driveSendL = drvL - dryL;
                    driveSendR = drvR - dryR;
                    dryL = drvL;
                    dryR = drvR;
                } else {
                    drivePrevL = dryL;
                    drivePrevR = dryR;
                }

                // ---- Macro 7A: Complex 2-Bar Stereo Electronic & Hardware-Pedal Splicer Engine ----
                // 0 = trance (32-step 3+3+3+3+2+2 euphoric trance gate + stereo ghost ticks + 32nd/48th rolls)
                // 1 = techno (32-step 5-against-16 Berlin polymetric acid gate + off-beat pump + Q=4.0 ZDF bark + -12 sub)
                // 2 = slicer (multi-subdivision hardware slicer: dotted-16th + 1/24 sextuplet roll + L/R hocket + 1/64 zipper)
                // 3 = phaser (4-stage resonant stereo jet-phaser + reverse-envelope suction swells + triplet rotary chops)
                // 4 = arp    (32-step polyrhythmic multi-interval harmonic slicer: -12, 0, +7, +12, +19, +24 + crystal ratchets)
                float spSendScale = 1.0f;
                const float spEffDepth = splicerAmount * (2.0f - splicerAmount); // steep perceptual hardware depth curve
                const bool runSplicer = (splicerAmount > 0.002f || splicerEnvL < 0.998f || splicerEnvR < 0.998f);
                if (runSplicer) {
                    splicerPhase += (std::clamp(bpm, 60.0f, 180.0f) / 480.0f) * invSr; // 2-bar (8-beat / 32-step) master clock @ BPM
                    if (splicerPhase >= 1.0f) splicerPhase -= 1.0f;

                    // Keep dual-LPF harmonic grain buffers primed whenever splicer is active
                    splicerPreLpL += splicerPreLpCoeff * (dryL - splicerPreLpL);
                    splicerPreLpR += splicerPreLpCoeff * (dryR - splicerPreLpR);
                    splicerSilkLpL += splicerSilkLpCoeff * (splicerPreLpL - splicerSilkLpL);
                    splicerSilkLpR += splicerSilkLpCoeff * (splicerPreLpR - splicerSilkLpR);
                    splicerBufL[static_cast<size_t>(splicerWrite)] = (splicerMode == 4) ? splicerSilkLpL : splicerPreLpL;
                    splicerBufR[static_cast<size_t>(splicerWrite)] = (splicerMode == 4) ? splicerSilkLpR : splicerPreLpR;

                    const float subInc   = -0.50000000f / splicerGrainLen; // -12 st (0.50x sub-octave)
                    const float fifthInc =  0.49830708f / splicerGrainLen; // +7 st  (1.4983x fifth)
                    const float octInc   =  1.00000000f / splicerGrainLen; // +12 st (2.00x octave)
                    const float hiInc    =  1.99661415f / splicerGrainLen; // +19 st (2.9966x oct + fifth)
                    splicerSubPhL   += subInc;   if (splicerSubPhL   <  0.0f) splicerSubPhL   += 1.0f;
                    splicerSubPhR   += subInc;   if (splicerSubPhR   <  0.0f) splicerSubPhR   += 1.0f;
                    splicerFifthPhL += fifthInc; if (splicerFifthPhL >= 1.0f) splicerFifthPhL -= 1.0f;
                    splicerFifthPhR += fifthInc; if (splicerFifthPhR >= 1.0f) splicerFifthPhR -= 1.0f;
                    splicerOctPhL   += octInc;   if (splicerOctPhL   >= 1.0f) splicerOctPhL   -= 1.0f;
                    splicerOctPhR   += octInc;   if (splicerOctPhR   >= 1.0f) splicerOctPhR   -= 1.0f;
                    splicerHiPhL    += hiInc;    if (splicerHiPhL    >= 1.0f) splicerHiPhL    -= 1.0f;
                    splicerHiPhR    += hiInc;    if (splicerHiPhR    >= 1.0f) splicerHiPhR    -= 1.0f;

                    float tgtL = 1.0f, tgtR = 1.0f;
                    const float p32 = splicerPhase * 32.0f;
                    const int step32 = static_cast<int>(p32) & 31;
                    const float sub16 = p32 - static_cast<float>(step32);

                    if (splicerAmount > 0.002f) {
                        if (splicerMode == 0) {
                            // Mode 0: TRANCE -- 32-Step Euphoric Trance Gate (3+3+3+3+2+2 + stereo ghost ticks + 32nd/48th rolls)
                            // Codes: 0=rest, 1=accent center, 2=ghost-L micro-tick, 3=ghost-R micro-tick, 4=mid stab, 5=32nd L->R roll, 6=48th triplet roll
                            static constexpr uint8_t kTrancePat[32] = {
                                1, 0, 2, 1,  0, 3, 1, 2,  4, 1, 0, 3,  1, 0, 4, 5,
                                1, 2, 0, 1,  3, 0, 1, 0,  4, 1, 2, 3,  1, 5, 4, 6
                            };
                            const uint8_t code = kTrancePat[step32];
                            if (code == 0) {
                                tgtL = 0.0f; tgtR = 0.0f;
                            } else if (code == 1 || code == 4) {
                                const float duty = (code == 1) ? 0.50f : 0.38f;
                                if (sub16 < duty) {
                                    const float u = sub16 / duty;
                                    const float env = ((code == 1) ? 1.05f : 0.84f) * (0.30f + 0.70f * (1.0f - u) * (1.0f - u));
                                    tgtL = env; tgtR = env;
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else if (code == 2 || code == 3) {
                                // Ultra-tight 26% staccato Haas ping-pong ghost tick
                                if (sub16 < 0.27f) {
                                    const float u = sub16 / 0.27f;
                                    const float env = 0.78f * (1.0f - 0.65f * u);
                                    tgtL = (code == 2) ? env : (0.10f * env);
                                    tgtR = (code == 3) ? env : (0.10f * env);
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else if (code == 5) {
                                // 32nd-note stereo chase roll
                                const bool h2 = (sub16 >= 0.5f);
                                const float u32 = h2 ? ((sub16 - 0.5f) * 2.0f) : (sub16 * 2.0f);
                                const float env = (u32 < 0.48f) ? (0.94f * (1.0f - 0.55f * (u32 / 0.48f))) : 0.0f;
                                tgtL = env * (h2 ? 0.18f : 1.00f);
                                tgtR = env * (h2 ? 1.00f : 0.18f);
                            } else {
                                // 48th-note (3 hits inside 1 16th!) euphoric turnaround burst
                                const float p3 = sub16 * 3.0f;
                                const int s3 = static_cast<int>(p3);
                                const float u3 = p3 - static_cast<float>(s3);
                                const float env = (u3 < 0.52f) ? ((0.78f + 0.12f * static_cast<float>(s3)) * (1.0f - 0.50f * (u3 / 0.52f))) : 0.0f;
                                tgtL = env * ((s3 == 0) ? 1.0f : ((s3 == 1) ? 0.22f : 1.0f));
                                tgtR = env * ((s3 == 0) ? 0.22f : 1.0f);
                            }
                        } else if (splicerMode == 1) {
                            // Mode 1: TECHNO -- 32-Step Berlin Polymetric Acid-Techno (5-step Euclidean + off-beat "&" pump + 32nd industrial ratchets)
                            const int beatSub = step32 & 3;
                            const int mod5 = step32 % 5;
                            if (step32 == 7 || step32 == 15 || step32 == 23 || step32 == 31) {
                                // Industrial 32nd double-ratchet on beat-4 offbeats
                                const bool h2 = (sub16 >= 0.5f);
                                const float u32 = h2 ? ((sub16 - 0.5f) * 2.0f) : (sub16 * 2.0f);
                                const float env = (u32 < 0.46f) ? (0.96f * (1.0f - 0.50f * (u32 / 0.46f))) : 0.0f;
                                tgtL = env * (h2 ? 1.0f : 0.24f);
                                tgtR = env * (h2 ? 0.24f : 1.0f);
                            } else if (beatSub == 2) {
                                // Iconic techno "&" off-beat: suction attack into hard acid stab
                                if (sub16 < 0.62f) {
                                    const float u = sub16 / 0.62f;
                                    const float env = (u < 0.26f) ? (0.45f + 0.62f * (u / 0.26f)) : (1.07f * (1.0f - 0.62f * ((u - 0.26f) / 0.74f)));
                                    tgtL = env; tgtR = env;
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else if (beatSub == 0) {
                                // Downbeat: punchy staccato sub-anchor on even beats, sidechain duck gap on odd beats
                                const bool kickHit = ((step32 & 4) == 0) || (mod5 == 0);
                                if (kickHit && sub16 < 0.36f) {
                                    const float env = 0.96f * (1.0f - 0.60f * (sub16 / 0.36f));
                                    tgtL = env; tgtR = env;
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else {
                                // Polymetric 5-step Euclidean stabs across slots 1 & 3
                                const bool fire = (mod5 == 1 || mod5 == 3);
                                if (fire && sub16 < 0.34f) {
                                    const float env = 0.86f * (1.0f - 0.58f * (sub16 / 0.34f));
                                    const bool panR = ((step32 + mod5) & 1) != 0;
                                    tgtL = env * (panR ? 0.16f : 1.00f);
                                    tgtR = env * (panR ? 1.00f : 0.16f);
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            }
                        } else if (splicerMode == 2) {
                            // Mode 2: SLICER -- Multi-Subdivision Hardware Slicer (dotted-16th + 1/24 sextuplet roll + L/R stereo hocket + 1/64 zipper)
                            const float beatPos = splicerPhase * 8.0f;
                            const int beat = static_cast<int>(beatPos) & 7;
                            const float bf = beatPos - static_cast<float>(beat);
                            if (beat == 0 || beat == 4) {
                                // Beat 1/5: Dotted-8th punch (0..0.34) -> gap -> 16th Left stab (0.50..0.64) -> 32nd R->C double snap (0.75..1.0)
                                if (bf < 0.33f) {
                                    const float u = bf / 0.33f;
                                    const float env = 1.05f * (1.0f - 0.55f * u);
                                    tgtL = env; tgtR = env;
                                } else if (bf >= 0.50f && bf < 0.63f) {
                                    const float u = (bf - 0.50f) / 0.13f;
                                    const float env = 0.90f * (1.0f - 0.50f * u);
                                    tgtL = env; tgtR = 0.14f * env;
                                } else if (bf >= 0.75f) {
                                    const float p2 = (bf - 0.75f) * 8.0f; // two 32nds inside last quarter
                                    const int s2 = static_cast<int>(p2) & 1;
                                    const float u2 = p2 - static_cast<float>(static_cast<int>(p2));
                                    const float env = (u2 < 0.50f) ? (0.94f * (1.0f - 0.48f * (u2 / 0.50f))) : 0.0f;
                                    tgtL = env * (s2 == 0 ? 0.14f : 1.00f);
                                    tgtR = env * 1.00f;
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else if (beat == 1 || beat == 5) {
                                // Beat 2/6: 1/24 Sextuplet Triplet Machine-Gun Roll sweeping Left <-> Right!
                                const float p6 = bf * 6.0f;
                                const int s6 = std::min(5, static_cast<int>(p6));
                                const float u6 = p6 - static_cast<float>(s6);
                                if (u6 < 0.48f) {
                                    const float env = (0.78f + 0.045f * static_cast<float>(s6)) * (1.0f - 0.52f * (u6 / 0.48f));
                                    const float pan = (beat == 1) ? (static_cast<float>(s6) / 5.0f) : (1.0f - static_cast<float>(s6) / 5.0f);
                                    tgtL = env * (1.0f - 0.86f * pan);
                                    tgtR = env * (0.14f + 0.86f * pan);
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else if (beat == 2 || beat == 6) {
                                // Beat 3/7: True Out-of-Phase L/R Stereo Hocket (3D Cross alternating slices!)
                                const int subdiv = (beat == 6) ? 6 : 4;
                                const float ps = bf * static_cast<float>(subdiv);
                                const int ss = static_cast<int>(ps);
                                const float us = ps - static_cast<float>(ss);
                                if (us < 0.46f) {
                                    const float env = 0.96f * (1.0f - 0.48f * (us / 0.46f));
                                    const bool rightTurn = (ss & 1) != 0;
                                    tgtL = rightTurn ? 0.0f : env;
                                    tgtR = rightTurn ? env  : 0.0f;
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else if (beat == 3) {
                                // Beat 4: Syncopated 32nd-note stereo bounce + silence pocket before Bar 2
                                static constexpr uint8_t kB3[8] = {1, 0, 2, 3, 1, 2, 3, 0};
                                const float p8 = bf * 8.0f;
                                const int s8 = static_cast<int>(p8) & 7;
                                const float u8 = p8 - static_cast<float>(s8);
                                const uint8_t c = kB3[s8];
                                if (c != 0 && u8 < 0.50f) {
                                    const float env = 0.94f * (1.0f - 0.50f * (u8 / 0.50f));
                                    tgtL = env * ((c == 3) ? 0.14f : 1.00f);
                                    tgtR = env * ((c == 2) ? 0.14f : 1.00f);
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else {
                                // Beat 8: Accelerating 16th-triplet -> 32nd -> 64th Zipper Stutter Turnaround!
                                float u = 0.0f;
                                int panIdx = 0;
                                if (bf < 0.50f) {
                                    const float p3 = (bf / 0.50f) * 3.0f;
                                    panIdx = static_cast<int>(p3);
                                    u = p3 - static_cast<float>(panIdx);
                                } else if (bf < 0.75f) {
                                    const float p2 = ((bf - 0.50f) / 0.25f) * 2.0f;
                                    panIdx = 3 + static_cast<int>(p2);
                                    u = p2 - std::floor(p2);
                                } else {
                                    const float p4 = ((bf - 0.75f) / 0.25f) * 4.0f; // 1/64th zipper!
                                    panIdx = 5 + static_cast<int>(p4);
                                    u = p4 - std::floor(p4);
                                }
                                if (u < 0.48f) {
                                    const float env = 0.98f * (1.0f - 0.45f * (u / 0.48f));
                                    const bool rSide = (panIdx & 1) != 0;
                                    tgtL = env * (rSide ? 0.22f : 1.00f);
                                    tgtR = env * (rSide ? 1.00f : 0.22f);
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            }
                        } else if (splicerMode == 3) {
                            // Mode 3: PHASER -- 4-Stage Stereo Jet-Phaser + Reverse-Suction Swells + Triplet Rotary Chops
                            const float beatPos = splicerPhase * 8.0f;
                            const int beat = static_cast<int>(beatPos) & 7;
                            const float bf = beatPos - static_cast<float>(beat);
                            if (beat == 1 || beat == 5) {
                                // Reverse-envelope vacuum suction swell that snaps shut cleanly at bf=0.88!
                                if (bf < 0.88f) {
                                    const float u = bf / 0.88f;
                                    const float swell = 1.08f * u * u;
                                    tgtL = swell * ((beat == 1) ? (0.30f + 0.70f * u) : 1.0f);
                                    tgtR = swell * ((beat == 5) ? (0.30f + 0.70f * u) : 1.0f);
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else if (beat == 3 || beat == 7) {
                                // 1/24 Sextuplet stereo rotary phaser swirl
                                const float p6 = bf * 6.0f;
                                const int s6 = std::min(5, static_cast<int>(p6));
                                const float u6 = p6 - static_cast<float>(s6);
                                if (u6 < 0.46f) {
                                    const float env = 0.95f * (1.0f - 0.48f * (u6 / 0.46f));
                                    const bool odd = (s6 & 1) != 0;
                                    tgtL = env * (odd ? 0.16f : 1.00f);
                                    tgtR = env * (odd ? 1.00f : 0.16f);
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            } else {
                                // Staccato syncopated phaser-notch stabs (1 . x X)
                                static constexpr float kPhVel[4]  = {1.02f, 0.00f, 0.76f, 0.96f};
                                static constexpr float kPhDuty[4] = {0.46f, 0.00f, 0.34f, 0.44f};
                                const int s4 = step32 & 3;
                                const float v = kPhVel[s4], d = kPhDuty[s4];
                                if (v > 0.0f && sub16 < d) {
                                    const float env = v * (1.0f - 0.54f * (sub16 / d));
                                    tgtL = env * ((s4 == 2) ? 1.00f : ((s4 == 3) ? 0.20f : 1.00f));
                                    tgtR = env * ((s4 == 2) ? 0.20f : 1.00f);
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            }
                        } else {
                            // Mode 4: ARP -- 32-Step Polyrhythmic Multi-Interval Harmonic Slicer (-12, 0, +7, +12, +19) + 32nd Crystal Ratchets
                            static constexpr uint8_t kArpGate[32] = {
                                1, 2, 0, 1,  2, 0, 1, 2,  1, 0, 2, 1,  0, 2, 1, 3,
                                1, 0, 2, 1,  0, 2, 1, 0,  1, 2, 1, 2,  1, 0, 3, 3
                            };
                            const uint8_t gCode = kArpGate[step32];
                            if (gCode == 0) {
                                tgtL = 0.0f; tgtR = 0.0f;
                            } else if (gCode == 3) {
                                // 32nd-note ascending crystal ratchet
                                const bool h2 = (sub16 >= 0.5f);
                                const float u32 = h2 ? ((sub16 - 0.5f) * 2.0f) : (sub16 * 2.0f);
                                const float env = (u32 < 0.48f) ? (0.96f * (1.0f - 0.48f * (u32 / 0.48f))) : 0.0f;
                                tgtL = env * (h2 ? 0.22f : 1.00f);
                                tgtR = env * (h2 ? 1.00f : 0.22f);
                            } else {
                                const float duty = (gCode == 1) ? 0.48f : 0.36f;
                                if (sub16 < duty) {
                                    const float u = sub16 / duty;
                                    const float env = ((gCode == 1) ? 1.02f : 0.88f) * (1.0f - 0.54f * u);
                                    const bool panSide = ((step32 * 3) & 2) != 0;
                                    tgtL = env * ((gCode == 1) ? 0.96f : (panSide ? 0.20f : 1.00f));
                                    tgtR = env * ((gCode == 1) ? 0.96f : (panSide ? 1.00f : 0.20f));
                                } else {
                                    tgtL = 0.0f; tgtR = 0.0f;
                                }
                            }
                        }
                    }

                    const float cL = (tgtL > splicerEnvL) ? splicerAttCoeff : splicerRelCoeff;
                    const float cR = (tgtR > splicerEnvR) ? splicerAttCoeff : splicerRelCoeff;
                    splicerEnvL += cL * (tgtL - splicerEnvL);
                    splicerEnvR += cR * (tgtR - splicerEnvR);

                    float shapedL = dryL;
                    float shapedR = dryR;

                    if (splicerAmount > 0.002f) {
                        if (splicerMode == 0) {
                            // Trance Gate dynamic high-shelf transient sparkle on accented hits, tight dark mute in valleys
                            splicerOptLpL += splicerOptLpCoeff * (shapedL - splicerOptLpL);
                            splicerOptLpR += splicerOptLpCoeff * (shapedR - splicerOptLpR);
                            const float hiL = shapedL - splicerOptLpL;
                            const float hiR = shapedR - splicerOptLpR;
                            const float sheenL = 0.45f + 0.95f * std::clamp(splicerEnvL, 0.0f, 1.1f);
                            const float sheenR = 0.45f + 0.95f * std::clamp(splicerEnvR, 0.0f, 1.1f);
                            shapedL = splicerOptLpL + sheenL * hiL;
                            shapedR = splicerOptLpR + sheenR * hiR;
                        } else if (splicerMode == 1) {
                            // Techno: 5-step Polymetric Acid Resonant ZDF Filter (Q = 4.0) + Downbeat -12 Sub-Octave Rumble
                            static constexpr float kAcidHz[5] = {280.0f, 1550.0f, 540.0f, 2950.0f, 920.0f};
                            const int mod5 = step32 % 5;
                            const float baseHz = kAcidHz[mod5];
                            const float nyqSafe = static_cast<float>(sr) * 0.36f;
                            const float targetCutL = std::clamp(baseHz * (0.40f + 1.18f * splicerEnvL), 150.0f, nyqSafe);
                            const float targetCutR = std::clamp(baseHz * (((step32 & 1) != 0) ? 1.26f : 0.82f) * (0.40f + 1.18f * splicerEnvR), 150.0f, nyqSafe);
                            splicerSmoothCutL += 0.055f * (targetCutL - splicerSmoothCutL);
                            splicerSmoothCutR += 0.055f * (targetCutR - splicerSmoothCutR);

                            const float gL = 3.14159265f * splicerSmoothCutL * invSr;
                            const float gR = 3.14159265f * splicerSmoothCutR * invSr;
                            constexpr float kAcidRes = 0.26f; // Q = 3.85 aggressive TB acid bark!
                            const float a1L = 1.0f / (1.0f + gL * (gL + kAcidRes));
                            const float a2L = gL * a1L, a3L = gL * a2L;
                            const float v3L = shapedL - splicerSvfIc2L;
                            const float v1L = a1L * splicerSvfIc1L + a2L * v3L;
                            const float v2L = splicerSvfIc2L + a2L * splicerSvfIc1L + a3L * v3L;
                            splicerSvfIc1L = 2.0f * v1L - splicerSvfIc1L;
                            splicerSvfIc2L = 2.0f * v2L - splicerSvfIc2L;

                            const float a1R = 1.0f / (1.0f + gR * (gR + kAcidRes));
                            const float a2R = gR * a1R, a3R = gR * a2R;
                            const float v3R = shapedR - splicerSvfIc2R;
                            const float v1R = a1R * splicerSvfIc1R + a2R * v3R;
                            const float v2R = splicerSvfIc2R + a2R * splicerSvfIc1R + a3R * v3R;
                            splicerSvfIc1R = 2.0f * v1R - splicerSvfIc1R;
                            splicerSvfIc2R = 2.0f * v2R - splicerSvfIc2R;

                            float acidL = 0.80f * v2L + 0.72f * fastTanh(1.35f * v1L);
                            float acidR = 0.80f * v2R + 0.72f * fastTanh(1.35f * v1R);
                            if ((step32 & 3) == 0) {
                                // Inject -12 sub-octave bass punch on techno downbeats
                                const float subL = readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerSubPhL, splicerGrainLen);
                                const float subR = readHannPitch4<kSplicerBufSize>(splicerBufR, splicerWrite, splicerSubPhR, splicerGrainLen);
                                acidL += 0.62f * subL;
                                acidR += 0.62f * subR;
                            }
                            shapedL = shapedL + spEffDepth * (acidL - shapedL);
                            shapedR = shapedR + spEffDepth * (acidR - shapedR);
                        } else if (splicerMode == 3) {
                            // Phaser: 4-Stage Resonant Stereo Allpass Jet-Phaser swept by step matrix + reverse swells
                            static constexpr float kNotchHz[8] = {
                                340.0f, 1650.0f, 560.0f, 2400.0f, 420.0f, 1950.0f, 780.0f, 2850.0f
                            };
                            const float baseHz = kNotchHz[step32 & 7];
                            const float nyqSafe = static_cast<float>(sr) * 0.34f;
                            const float fL = std::clamp(baseHz * (0.45f + 1.10f * splicerEnvL), 180.0f, nyqSafe);
                            const float fR = std::clamp(baseHz * (1.35f - 0.55f * splicerEnvR) * (0.50f + 0.95f * splicerEnvR), 180.0f, nyqSafe);
                            splicerSmoothCutL += 0.045f * (fL - splicerSmoothCutL);
                            splicerSmoothCutR += 0.045f * (fR - splicerSmoothCutR);

                            const float gL = std::clamp(3.14159265f * splicerSmoothCutL * invSr, 0.008f, 0.82f);
                            const float gR = std::clamp(3.14159265f * splicerSmoothCutR * invSr, 0.008f, 0.82f);
                            const float aL = (gL - 1.0f) / (gL + 1.0f);
                            const float aR = (gR - 1.0f) / (gR + 1.0f);

                            float xL = shapedL + 0.62f * fastTanh(splicerApFbL);
                            float xR = shapedR + 0.62f * fastTanh(splicerApFbR);
                            for (int stg = 0; stg < 4; ++stg) {
                                const size_t su = static_cast<size_t>(stg);
                                const float yL = aL * xL + splicerApL[su];
                                splicerApL[su] = xL - aL * yL;
                                xL = yL;
                                const float yR = aR * xR + splicerApR[su];
                                splicerApR[su] = xR - aR * yR;
                                xR = yR;
                            }
                            splicerApFbL = xL;
                            splicerApFbR = xR;
                            const float phOutL = 0.64f * (shapedL + xL);
                            const float phOutR = 0.64f * (shapedR + xR);
                            shapedL = shapedL + spEffDepth * (phOutL - shapedL);
                            shapedR = shapedR + spEffDepth * (phOutR - shapedR);
                        } else if (splicerMode == 4) {
                            // Arp: 32-Step Polyrhythmic Multi-Interval Harmonic Matrix (-12, 0, +7, +12, +19, Dyads & 32nd Ascending Rolls)
                            // 0=Root, 1=-12 Sub, 2=+7 Fifth, 3=+12 Oct, 4=+19 Oct+5th, 5=Stereo +7/+12 Dyad, 6=32nd +12->+19 Roll
                            static constexpr uint8_t kArpHarm[32] = {
                                0, 3, 0, 2,  4, 0, 3, 2,  1, 0, 3, 4,  0, 2, 5, 6,
                                0, 0, 3, 2,  0, 4, 1, 0,  3, 2, 4, 3,  5, 0, 6, 6
                            };
                            uint8_t hCode = kArpHarm[step32];
                            if (hCode == 6) {
                                hCode = (sub16 < 0.5f) ? 3 : 4; // 32nd +12 -> +19 ascending sparkle!
                            }
                            if (hCode != 0) {
                                float hL = shapedL, hR = shapedR;
                                if (hCode == 1) {
                                    const float subL = readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerSubPhL, splicerGrainLen);
                                    const float subR = readHannPitch4<kSplicerBufSize>(splicerBufR, splicerWrite, splicerSubPhR, splicerGrainLen);
                                    hL = 0.25f * shapedL + 1.15f * subL;
                                    hR = 0.25f * shapedR + 1.15f * subR;
                                } else if (hCode == 2) {
                                    const float f5L = readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerFifthPhL, splicerGrainLen);
                                    const float f5R = readHannPitch4<kSplicerBufSize>(splicerBufR, splicerWrite, splicerFifthPhR, splicerGrainLen);
                                    hL = 0.16f * shapedL + 1.12f * f5L;
                                    hR = 0.16f * shapedR + 1.12f * f5R;
                                } else if (hCode == 3) {
                                    const float oL = readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerOctPhL, splicerGrainLen);
                                    const float oR = readHannPitch4<kSplicerBufSize>(splicerBufR, splicerWrite, splicerOctPhR, splicerGrainLen);
                                    hL = 0.14f * shapedL + 1.16f * oL;
                                    hR = 0.14f * shapedR + 1.16f * oR;
                                } else if (hCode == 4) {
                                    const float hiL = readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerHiPhL, splicerGrainLen);
                                    const float hiR = readHannPitch4<kSplicerBufSize>(splicerBufR, splicerWrite, splicerHiPhR, splicerGrainLen);
                                    hL = 0.14f * shapedL + 1.18f * hiL;
                                    hR = 0.14f * shapedR + 1.18f * hiR;
                                } else {
                                    const float f5L = readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerFifthPhL, splicerGrainLen);
                                    const float oR  = readHannPitch4<kSplicerBufSize>(splicerBufR, splicerWrite, splicerOctPhR,   splicerGrainLen);
                                    const float hiL = readHannPitch4<kSplicerBufSize>(splicerBufL, splicerWrite, splicerHiPhL,    splicerGrainLen);
                                    hL = 0.22f * shapedL + 0.78f * f5L + 0.52f * hiL;
                                    hR = 0.22f * shapedR + 0.96f * oR;
                                }
                                shapedL = shapedL + spEffDepth * (hL - shapedL);
                                shapedR = shapedR + spEffDepth * (hR - shapedR);
                            }
                        }
                    }
                    splicerWrite = (splicerWrite + 1) & kSplicerBufMask;

                    const float makeup = 1.0f + 0.24f * spEffDepth;
                    const float gL = (1.0f - spEffDepth * (1.0f - splicerEnvL)) * makeup;
                    const float gR = (1.0f - spEffDepth * (1.0f - splicerEnvR)) * makeup;
                    dryL = shapedL * gL;
                    dryR = shapedR * gR;
                    driveSendL *= gL;
                    driveSendR *= gR;
                    spSendScale = 1.0f - spEffDepth * (1.0f - std::min(1.0f, 0.5f * (splicerEnvL + splicerEnvR) * 1.15f));
                }

                // ---- Macro 6: Anti-Aliased Stereo Dotted-Eighth Tape Ping-Pong Echo (SR/2) ----
                smoothedEchoFb += fbSmoothCoeff * (targetEchoFb - smoothedEchoFb);
                echoAaL += echoAaLpCoeff * ((bEchoL[i] * spSendScale + 0.55f * driveSendL) - echoAaL);
                echoAaR += echoAaLpCoeff * ((bEchoR[i] * spSendScale + 0.55f * driveSendR) - echoAaR);
                echoDecimToggle ^= 1;
                float echoOutL, echoOutR;
                if (echoDecimToggle == 0) {
                    const float inL = echoAaL;
                    const float inR = echoAaR;

                    echoTapL += echoTapSmoothCoeff * (targetTapL - echoTapL);
                    echoTapR += echoTapSmoothCoeff * (targetTapR - echoTapR);
                    echoLfoPhase += echoLfoInc; if (echoLfoPhase >= 1.0f) echoLfoPhase -= 1.0f;
                    const float mod = echoModDepth * (0.55f + 0.75f * driveAmount) * fastSinUnit(echoLfoPhase);

                    const float rawTapL = readRing<kEchoBufSize>(echoBufL, echoWrite, std::clamp(echoTapL + mod, 16.0f, static_cast<float>(kEchoBufSize - 48)));
                    const float rawTapR = readRing<kEchoBufSize>(echoBufR, echoWrite, std::clamp(echoTapR - mod, 16.0f, static_cast<float>(kEchoBufSize - 48)));

                    echoLpL += echoLpCoeff * (rawTapL - echoLpL);
                    echoHpL += echoHpCoeff * (echoLpL - echoHpL);
                    const float filtL = echoLpL - echoHpL;

                    echoLpR += echoLpCoeff * (rawTapR - echoLpR);
                    echoHpR += echoHpCoeff * (echoLpR - echoHpR);
                    const float filtR = echoLpR - echoHpR;

                    float wL = 0.88f * fastTanh((inL + smoothedEchoFb * (0.28f * filtL + 0.72f * filtR)) * echoSatGain);
                    float wR = 0.88f * fastTanh((inR + smoothedEchoFb * (0.72f * filtL + 0.28f * filtR)) * echoSatGain);
                    if (std::abs(wL) < 1e-12f) wL = 0.0f;
                    if (std::abs(wR) < 1e-12f) wR = 0.0f;

                    echoBufL[static_cast<size_t>(echoWrite)] = wL;
                    echoBufR[static_cast<size_t>(echoWrite)] = wR;
                    echoWrite = (echoWrite + 1) & kEchoBufMask;

                    echoPrevOutL = echoCurOutL; echoPrevOutR = echoCurOutR;
                    echoCurOutL = filtL; echoCurOutR = filtR;
                    const float ee = filtL * filtL + filtR * filtR + wL * wL + wR * wR;
                    echoEnergy = echoEnergyDecay * echoEnergy + echoEAlpha * ee;
                    if (echoEnergy < 1e-12f) echoEnergy = 0.0f;

                    echoOutL = filtL; echoOutR = filtR;
                } else {
                    echoOutL = 0.5f * (echoPrevOutL + echoCurOutL);
                    echoOutR = 0.5f * (echoPrevOutR + echoCurOutR);
                }

                // ---- Macro 1 + 2: 22 ms Pre-Delay + 4-Allpass Diffused Hadamard FDN + 4-Head True-Stereo Shimmer ----
                smoothedFb += fbSmoothCoeff * (targetFb - smoothedFb);
                const float rInRawL = bRevL[i] * spSendScale + 0.45f * driveSendL + 0.24f * echoWet * echoOutL;
                const float rInRawR = bRevR[i] * spSendScale + 0.45f * driveSendR + 0.24f * echoWet * echoOutR;
                revSendHpL += revSendHpCoeff * (rInRawL - revSendHpL);
                revSendHpR += revSendHpCoeff * (rInRawR - revSendHpR);
                const float rHpL = rInRawL - revSendHpL;
                const float rHpR = rInRawR - revSendHpR;

                // 22 ms Stereo Pre-Delay
                revPreDelBufL[static_cast<size_t>(revPreDelWrite)] = rHpL;
                revPreDelBufR[static_cast<size_t>(revPreDelWrite)] = rHpR;
                const int preRd = (revPreDelWrite - revPreDelSamples) & kPreDelBufMask;
                float rInL = revPreDelBufL[static_cast<size_t>(preRd)];
                float rInR = revPreDelBufR[static_cast<size_t>(preRd)];
                revPreDelWrite = (revPreDelWrite + 1) & kPreDelBufMask;

                // 4 Cascaded Schroeder Input Diffusion Allpasses (2 L + 2 R -> velvety non-metallic density!)
                rInL = runAllpass(0, rInL, 0.62f);
                rInL = runAllpass(1, rInL, 0.58f);
                rInR = runAllpass(2, rInR, 0.62f);
                rInR = runAllpass(3, rInR, 0.58f);

                float d[4];
                for (int c = 0; c < 4; ++c) {
                    const size_t cu = static_cast<size_t>(c);
                    revModPhase[cu] += revModInc[c];
                    if (revModPhase[cu] >= 1.0f) revModPhase[cu] -= 1.0f;
                    const float del = static_cast<float>(revLen[cu]) + revModDepth * fastSinUnit(revModPhase[cu]);
                    const float tap = readRing<kMaxRevTap>(revBuf[cu], revWrite[cu], del);
                    revLp[cu] += revDampCoeff * (tap - revLp[cu]);
                    revHp[cu] += revLoopHpCoeff * (revLp[cu] - revHp[cu]);
                    d[c] = revLp[cu] - revHp[cu];
                }

                float shimSilkL = 0.0f, shimSilkR = 0.0f;
                if (runShimmer) {
                    const float sRawL = 0.56f * d[0] + 0.46f * d[2] + 0.48f * rInL
                                      + shimCascadeFb * (0.35f * shimSilkPrevL + 0.65f * shimSilkPrevR);
                    const float sRawR = 0.56f * d[1] + 0.46f * d[3] + 0.48f * rInR
                                      + shimCascadeFb * (0.65f * shimSilkPrevL + 0.35f * shimSilkPrevR);

                    // Gentle anti-alias pre-shifter LPF -> eliminates +12/+24 Nyquist buzz while keeping crystal air!
                    shimPre1L += shimPreLpCoeff * (sRawL - shimPre1L);
                    shimPre1R += shimPreLpCoeff * (sRawR - shimPre1R);

                    shimmerBufL[static_cast<size_t>(shimmerWrite)] = shimPre1L;
                    shimmerBufR[static_cast<size_t>(shimmerWrite)] = shimPre1R;

                    shimPhaseL  += shimPhIncL;  if (shimPhaseL  >= 1.0f) shimPhaseL  -= 1.0f;
                    shimPhaseR  += shimPhIncR;  if (shimPhaseR  >= 1.0f) shimPhaseR  -= 1.0f;
                    shim2PhaseL += shim2PhIncL; if (shim2PhaseL >= 1.0f) shim2PhaseL -= 1.0f;
                    shim2PhaseR += shim2PhIncR; if (shim2PhaseR >= 1.0f) shim2PhaseR -= 1.0f;

                    // 4-head quarter-phase Hann overlap true stereo +12 and +24 (zero AM grain buzz!)
                    const float oct1L = readHannPitch4(shimmerBufL, shimmerWrite, shimPhaseL,  shimGrainL);
                    const float oct1R = readHannPitch4(shimmerBufR, shimmerWrite, shimPhaseR,  shimGrainR);
                    const float oct2L = readHannPitch4(shimmerBufL, shimmerWrite, shim2PhaseL, shimGrainL * 0.80f);
                    const float oct2R = readHannPitch4(shimmerBufR, shimmerWrite, shim2PhaseR, shimGrainR * 0.80f);
                    shimmerWrite = (shimmerWrite + 1) & kShimmerBufMask;

                    const float rawShimL = oct1L + shimOct2Blend * oct2L;
                    const float rawShimR = oct1R + shimOct2Blend * oct2R;

                    shimHpL  += shimHpCoeff * (rawShimL - shimHpL);
                    shimLp1L += shimLpCoeff * ((rawShimL - shimHpL) - shimLp1L);
                    shimLp2L += effShimPostLp * (shimLp1L - shimLp2L);

                    shimHpR  += shimHpCoeff * (rawShimR - shimHpR);
                    shimLp1R += shimLpCoeff * ((rawShimR - shimHpR) - shimLp1R);
                    shimLp2R += effShimPostLp * (shimLp1R - shimLp2R);

                    shimSilkPrevL = 0.82f * fastTanh(shimLp1L * (1.0f / 0.82f));
                    shimSilkPrevR = 0.82f * fastTanh(shimLp1R * (1.0f / 0.82f));
                    shimSilkL     = 0.85f * fastTanh(shimLp2L * (1.0f / 0.85f));
                    shimSilkR     = 0.85f * fastTanh(shimLp2R * (1.0f / 0.85f));

                    shimEnergy = shimEnergyDecay * shimEnergy + shimEAlpha * (shimSilkL * shimSilkL + shimSilkR * shimSilkR);
                }

                const float mean = 0.5f * (d[0] + d[1] + d[2] + d[3]);
                const float inC[4] = {
                    rInL, rInR,
                    0.72f * rInL + 0.28f * rInR,
                    0.28f * rInL + 0.72f * rInR
                };
                const float shimTap[4] = {
                    shimSilkL, shimSilkR,
                    0.75f * shimSilkL + 0.25f * shimSilkR,
                    0.25f * shimSilkL + 0.75f * shimSilkR
                };

                float eAcc = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    const size_t cu = static_cast<size_t>(c);
                    const float nxt = inC[c] + smoothedFb * (fdnScale * (mean - d[c]) + shimInj * shimTap[c]);
                    revBuf[cu][static_cast<size_t>(revWrite[cu])] = nxt;
                    revWrite[cu] = (revWrite[cu] + 1) & kRevBufMask;
                    eAcc += nxt * nxt;
                }
                revEnergy = revEnergyDecay * revEnergy + revEAlpha * eAcc;

                float revWetL = wetMixScale * (0.76f * d[0] + 0.52f * d[2] + 0.20f * d[1]);
                float revWetR = wetMixScale * (0.76f * d[1] + 0.52f * d[3] + 0.20f * d[0]);
                // Output tilt shelf driven by REVERB X-axis (reverbTone: dark felt attenuation <-> bright air sheen)
                revOutTiltL += driveTiltCoeff * (revWetL - revOutTiltL);
                revOutTiltR += driveTiltCoeff * (revWetR - revOutTiltR);
                revWetL += revTiltAmt * (revWetL - revOutTiltL);
                revWetR += revTiltAmt * (revWetR - revOutTiltR);

                const float wetL = revWetL + shimDirectGain * (0.84f * shimSilkL + 0.26f * shimSilkR);
                const float wetR = revWetR + shimDirectGain * (0.84f * shimSilkR + 0.26f * shimSilkL);

                float sigL = (dryL + echoWet * echoOutL + wetL) * curOutLevel;
                float sigR = (dryR + echoWet * echoOutR + wetR) * curOutLevel;

                // Gentle studio-console 250 Hz mud-taming bell EQ
                {
                    const float hpL = sigL - mudLpL - 0.92f * mudBpL;
                    mudBpL += mudF * hpL; mudLpL += mudF * mudBpL;
                    sigL -= mudCutAmt * mudBpL;

                    const float hpR = sigR - mudLpR - 0.92f * mudBpR;
                    mudBpR += mudF * hpR; mudLpR += mudF * mudBpR;
                    sigR -= mudCutAmt * mudBpR;
                }

                // Macro 3: Click-Free Cytomic ZDF 2-pole Resonant Stereo Lowpass SVF
                {
                    curSvfA1   += sA1Step;
                    curSvfA2   += sA2Step;
                    curSvfA3   += sA3Step;
                    curSvfComp += sCompStep;

                    const float v3L = sigL - masterLp2L;
                    const float v1L = curSvfA1 * masterLp1L + curSvfA2 * v3L;
                    const float v2L = masterLp2L + curSvfA2 * masterLp1L + curSvfA3 * v3L;
                    masterLp1L = 2.0f * v1L - masterLp1L;
                    masterLp2L = 2.0f * v2L - masterLp2L;

                    const float v3R = sigR - masterLp2R;
                    const float v1R = curSvfA1 * masterLp1R + curSvfA2 * v3R;
                    const float v2R = masterLp2R + curSvfA2 * masterLp1R + curSvfA3 * v3R;
                    masterLp1R = 2.0f * v1R - masterLp1R;
                    masterLp2R = 2.0f * v2R - masterLp2R;

                    sigL = sigL + lpBlend * (v2L * curSvfComp - sigL);
                    sigR = sigR + lpBlend * (v2R * curSvfComp - sigR);
                }

                // Macro 7B: True-Stereo Post-Space Gate Contour (razor-deep Trance/Techno/Slicer pockets + stereo hocket separation!)
                if (runSplicer && splicerAmount > 0.002f) {
                    const float chEnvL = std::min(1.0f, 0.92f * splicerEnvL + 0.08f * splicerEnvR);
                    const float chEnvR = std::min(1.0f, 0.92f * splicerEnvR + 0.08f * splicerEnvL);
                    const float pocketL = 1.0f - (0.93f * spEffDepth) * (1.0f - chEnvL);
                    const float pocketR = 1.0f - (0.93f * spEffDepth) * (1.0f - chEnvR);
                    sigL *= pocketL;
                    sigR *= pocketR;
                }

                // Smooth master DC block + transparent 0.89 soft ceiling (never flat-tops!)
                masterDcL += masterDcCoeff * (sigL - masterDcL);
                masterDcR += masterDcCoeff * (sigR - masterDcR);
                sigL = 0.89f * fastTanh((sigL - masterDcL) * (1.0f / 0.89f));
                sigR = 0.89f * fastTanh((sigR - masterDcR) * (1.0f / 0.89f));

                dstL[i] += sigL;
                if (dstR != nullptr) {
                    dstR[i] += sigR;
                }
            }

            // Flush any tiny tail denormals once per 64-sample micro-block
            if (revEnergy < 1e-12f) revEnergy = 0.0f;
            if (shimEnergy < 1e-12f) shimEnergy = 0.0f;
            if (std::abs(revSendHpL) < 1e-12f) revSendHpL = 0.0f;
            if (std::abs(revSendHpR) < 1e-12f) revSendHpR = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const size_t cu = static_cast<size_t>(c);
                if (std::abs(revLp[cu]) < 1e-12f) revLp[cu] = 0.0f;
                if (std::abs(revHp[cu]) < 1e-12f) revHp[cu] = 0.0f;
            }
            if (std::abs(shimPre1L) < 1e-12f) shimPre1L = 0.0f;
            if (std::abs(shimPre2L) < 1e-12f) shimPre2L = 0.0f;
            if (std::abs(shimPre1R) < 1e-12f) shimPre1R = 0.0f;
            if (std::abs(shimPre2R) < 1e-12f) shimPre2R = 0.0f;
            if (std::abs(shimHpL) < 1e-12f) shimHpL = 0.0f;
            if (std::abs(shimHpR) < 1e-12f) shimHpR = 0.0f;
            if (std::abs(shimLp1L) < 1e-12f) shimLp1L = 0.0f;
            if (std::abs(shimLp2L) < 1e-12f) shimLp2L = 0.0f;
            if (std::abs(shimLp1R) < 1e-12f) shimLp1R = 0.0f;
            if (std::abs(shimLp2R) < 1e-12f) shimLp2R = 0.0f;
            if (std::abs(shimSilkPrevL) < 1e-12f) shimSilkPrevL = 0.0f;
            if (std::abs(shimSilkPrevR) < 1e-12f) shimSilkPrevR = 0.0f;
            if (std::abs(echoAaL) < 1e-12f) echoAaL = 0.0f;
            if (std::abs(echoAaR) < 1e-12f) echoAaR = 0.0f;
            if (std::abs(echoLpL) < 1e-12f) echoLpL = 0.0f;
            if (std::abs(echoLpR) < 1e-12f) echoLpR = 0.0f;
            if (std::abs(echoHpL) < 1e-12f) echoHpL = 0.0f;
            if (std::abs(echoHpR) < 1e-12f) echoHpR = 0.0f;
            if (std::abs(echoPrevOutL) < 1e-12f) echoPrevOutL = 0.0f;
            if (std::abs(echoPrevOutR) < 1e-12f) echoPrevOutR = 0.0f;
            if (std::abs(echoCurOutL) < 1e-12f) echoCurOutL = 0.0f;
            if (std::abs(echoCurOutR) < 1e-12f) echoCurOutR = 0.0f;
            if (std::abs(chorusLpL) < 1e-12f) chorusLpL = 0.0f;
            if (std::abs(chorusLpR) < 1e-12f) chorusLpR = 0.0f;
            if (std::abs(driveTiltLpL) < 1e-12f) driveTiltLpL = 0.0f;
            if (std::abs(driveTiltLpR) < 1e-12f) driveTiltLpR = 0.0f;
            if (std::abs(driveDcL) < 1e-12f) driveDcL = 0.0f;
            if (std::abs(driveDcR) < 1e-12f) driveDcR = 0.0f;
            if (std::abs(mudLpL) < 1e-12f) mudLpL = 0.0f;
            if (std::abs(mudBpL) < 1e-12f) mudBpL = 0.0f;
            if (std::abs(mudLpR) < 1e-12f) mudLpR = 0.0f;
            if (std::abs(mudBpR) < 1e-12f) mudBpR = 0.0f;
            if (std::abs(masterLp1L) < 1e-12f) masterLp1L = 0.0f;
            if (std::abs(masterLp2L) < 1e-12f) masterLp2L = 0.0f;
            if (std::abs(masterLp1R) < 1e-12f) masterLp1R = 0.0f;
            if (std::abs(masterLp2R) < 1e-12f) masterLp2R = 0.0f;
            if (std::abs(masterDcL) < 1e-12f) masterDcL = 0.0f;
            if (std::abs(masterDcR) < 1e-12f) masterDcR = 0.0f;
            if (std::abs(pinkB0) < 1e-12f) pinkB0 = 0.0f;
            if (std::abs(pinkB1) < 1e-12f) pinkB1 = 0.0f;
            if (std::abs(pinkB2) < 1e-12f) pinkB2 = 0.0f;
            if (std::abs(rosinLp) < 1e-12f) rosinLp = 0.0f;
            if (std::abs(rosinBp) < 1e-12f) rosinBp = 0.0f;
        }
    }

private:
    static inline float fastSinUnit(float u) {
        const float x = u - 0.5f;
        const float s = -16.0f * x * (0.5f - std::abs(x));
        return s * (0.775f + 0.225f * std::abs(s));
    }
    static inline float fastSinSigned(float ph) {
        const float pos = ph + 4.0f;
        return fastSinUnit(pos - static_cast<float>(static_cast<int>(pos)));
    }
    static inline float fastSinWrap2(float ph) {
        return fastSinUnit(ph - static_cast<float>(static_cast<int>(ph)));
    }
    static inline float fastCosUnit(float u) {
        const float c = u + 0.25f;
        return fastSinUnit(c - static_cast<float>(static_cast<int>(c)));
    }
    static inline float fastTriUnit(float u) {
        return 1.0f - 4.0f * std::abs(u - 0.5f);
    }
    static inline float blepSawFast(float ph, float inc, float invInc) {
        float s = 2.0f * ph - 1.0f;
        if (ph < inc) {
            const float t = ph * invInc;
            s -= (t + t - t * t - 1.0f);
        } else if (ph > 1.0f - inc) {
            const float t = (ph - 1.0f) * invInc;
            s -= (t * t + t + t + 1.0f);
        }
        return s;
    }
    // Smooth Padé-approximated tanh: C-infinity continuous, strictly bounded (-1, 1), never flat-tops!
    static inline float fastTanh(float x) {
        if (x > 4.5f) return 1.0f;
        if (x < -4.5f) return -1.0f;
        const float x2 = x * x;
        return x * (27.0f + x2) / (27.0f + 9.0f * x2);
    }
    static inline float fastOnePoleCoeff(float fNorm) {
        const float w = 6.283185307179586f * fNorm;
        return std::clamp(w / (1.0f + w), 0.01f, 0.88f);
    }
    template <int N>
    static inline float readRing(const std::array<float, N>& buf, int writePos, float delaySmp) {
        const float rp = static_cast<float>(writePos + N) - delaySmp;
        const int i0 = static_cast<int>(rp);
        const float frac = rp - static_cast<float>(i0);
        constexpr int mask = N - 1;
        const int m0 = i0 & mask;
        const int m1 = (m0 + 1) & mask;
        return buf[static_cast<size_t>(m0)] + frac * (buf[static_cast<size_t>(m1)] - buf[static_cast<size_t>(m0)]);
    }

    static constexpr int kPreDelBufSize  = 4096;  // Up to 42 ms @ 96 kHz
    static constexpr int kPreDelBufMask  = kPreDelBufSize - 1;
    static constexpr int kDiffBufSize    = 1024;  // Up to 10.6 ms @ 96 kHz per allpass
    static constexpr int kDiffBufMask    = kDiffBufSize - 1;
    static constexpr int kMaxRevTap      = 8192;  // Full 96 kHz headroom for 3671*2 + LFO mod!
    static constexpr int kRevBufMask     = kMaxRevTap - 1;
    static constexpr int kChorusBufSize  = 2048;  // Full 96 kHz headroom for 12.4ms + depth!
    static constexpr int kChorusBufMask  = kChorusBufSize - 1;
    static constexpr int kShimmerBufSize = 16384; // Full-rate 96 kHz -> 170 ms max, zero aliasing!
    static constexpr int kShimmerBufMask = kShimmerBufSize - 1;
    static constexpr int kEchoBufSize    = 32768; // SR/2 -> 682 ms max even at 96 kHz!
    static constexpr int kEchoBufMask    = kEchoBufSize - 1;
    static constexpr int kSplicerBufSize = 8192;  // 85 ms @ 96 kHz for tight +12/+7 harmonic pitch slices!
    static constexpr int kSplicerBufMask = kSplicerBufSize - 1;

    inline float runAllpass(int idx, float x, float g) {
        const size_t iu = static_cast<size_t>(idx);
        const int w = diffWrite[iu];
        const int r = (w - diffLen[iu]) & kDiffBufMask;
        const float dOut = diffBuf[iu][static_cast<size_t>(r)];
        float v = x + g * dOut;
        if (std::abs(v) < 1e-14f) v = 0.0f;
        diffBuf[iu][static_cast<size_t>(w)] = v;
        diffWrite[iu] = (w + 1) & kDiffBufMask;
        return dOut - g * v;
    }

    // 4-head quarter-phase Hann overlap pitch reader (constant sum = 2.0 -> zero grain AM buzz!)
    template <size_t N = kShimmerBufSize>
    static inline float readHannPitch4(const std::array<float, N>& buf, int writePos, float ph, float gLen) {
        const float p0 = ph;
        const float p1 = (ph >= 0.75f) ? (ph - 0.75f) : (ph + 0.25f);
        const float p2 = (ph >= 0.50f) ? (ph - 0.50f) : (ph + 0.50f);
        const float p3 = (ph >= 0.25f) ? (ph - 0.25f) : (ph + 0.75f);

        const float s0 = readRing<static_cast<int>(N)>(buf, writePos, 4.0f + (1.0f - p0) * gLen);
        const float s1 = readRing<static_cast<int>(N)>(buf, writePos, 4.0f + (1.0f - p1) * gLen);
        const float s2 = readRing<static_cast<int>(N)>(buf, writePos, 4.0f + (1.0f - p2) * gLen);
        const float s3 = readRing<static_cast<int>(N)>(buf, writePos, 4.0f + (1.0f - p3) * gLen);

        const float w0 = 0.5f - 0.5f * fastCosUnit(p0);
        const float w1 = 0.5f - 0.5f * fastCosUnit(p1);
        const float w2 = 1.0f - w0;
        const float w3 = 1.0f - w1;
        return 0.5f * (w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3);
    }

    void updateMasterToneCoeff() {
        constexpr float kPi = 3.14159265358979323846f;
        const float cutHz = std::min(static_cast<float>(sr) * 0.42f,
                                     120.0f * std::pow(150.0f, toneCutoff));
        const float g = std::tan(kPi * std::clamp(cutHz * invSr, 0.001f, 0.42f));
        const float q = 0.7071f + 4.5f * toneResonance * toneResonance;
        const float k = 1.0f / q;
        svfA1 = 1.0f / (1.0f + g * (g + k));
        svfA2 = g * svfA1;
        svfA3 = g * svfA2;
        svfResComp = 1.0f / (1.0f + 0.22f * toneResonance);
        masterToneCoeff = svfA2;
    }

    struct Voice {
        bool active{false};
        bool releasing{false};
        bool fastRel{false};
        bool frozen{false};
        bool isSplitBass{false};
        bool mkAttack{true};
        bool subAttack{true};
        bool glassAttack{true};
        int channel{1};
        int midiNote{60};
        float velocity{0.8f};
        float pan{0.0f};
        float smoothBend{0.0f};
        float glideSemis{0.0f};
        float swellPhase{1.0f};
        float swellGain0{1.0f};
        float swellGain1{1.0f};
        float noteAgeSec{0.0f};
        float driftOff{0.0f};
        float cachedFreq{261.63f};
        float cachedInc{0.0f};
        float prevCachedInc{0.0f};

        float lastOutL{0.0f}, lastOutR{0.0f};
        float lastChL{0.0f},  lastChR{0.0f};
        float lastMaxEnv{0.0f};

        float mkP1{0.0f}, mkP2{0.0f}, mkP3{0.0f}, mkP4{0.0f}, mkLp{0.0f}, mkWowOff{0.0f};
        float bowP1{0.0f}, bowP2{0.0f}, bowP5{0.0f}, bowPOct{0.0f};
        float bowLp{0.0f}, bowBp{0.0f}, bowSideLp{0.0f};
        float bowVibPh{0.0f}, bowBreathEnv{0.0f}, bowHarmEnv{0.0f};
        float subP1{0.0f}, subP2{0.0f}, subP3{0.0f}, subLp1{0.0f}, subLp2{0.0f};
        float vangP1{0.0f}, vangP2{0.0f}, vangSub{0.0f};
        float vangLp{0.0f}, vangBp{0.0f}, vangLp2{0.0f}, vangSideLp{0.0f};
        float glP1{0.0f}, glP2{0.0f}, glBell{0.0f}, glHalo{0.0f}, glCrys{0.0f}, choirVibPh{0.0f};

        float envMk{0.0f}, envBow{0.0f}, envSub{0.0f}, envVang{0.0f}, vangBrassEnv{0.0f}, envGlass{0.0f};
        float tineEnv{0.0f}, pluckEnv{0.0f}, filterEnv{0.0f}, glassEnv{0.0f};

        uint64_t birthOrder{0};
    };

    int findSlot(int ch, int note) const {
        for (int i = 0; i < MAX_SYNTH_VOICES; ++i) {
            if (!voices[static_cast<size_t>(i)].active) return i;
        }
        int bestRelIdx = -1;
        float bestRelEnv = 1e9f;
        uint64_t bestRelAge = UINT64_MAX;
        for (int i = 0; i < MAX_SYNTH_VOICES; ++i) {
            const auto& v = voices[static_cast<size_t>(i)];
            if (v.releasing) {
                const float scoreEnv = (v.channel == ch && v.midiNote == note) ? (v.lastMaxEnv * 0.25f) : v.lastMaxEnv;
                if (scoreEnv < bestRelEnv - 1e-4f || (std::abs(scoreEnv - bestRelEnv) <= 1e-4f && v.birthOrder < bestRelAge)) {
                    bestRelEnv = scoreEnv;
                    bestRelAge = v.birthOrder;
                    bestRelIdx = i;
                }
            }
        }
        if (bestRelIdx >= 0) return bestRelIdx;

        int bestIdx = 0;
        float bestEnv = 1e9f;
        uint64_t oldest = UINT64_MAX;
        bool foundNonFrozen = false;
        for (int i = 0; i < MAX_SYNTH_VOICES; ++i) {
            const auto& v = voices[static_cast<size_t>(i)];
            if (v.frozen) continue;
            const float effEnv = (!v.releasing && v.swellPhase < 1.0f)
                                     ? std::max(0.5f, v.lastMaxEnv)
                                     : ((v.noteAgeSec == 0.0f && !v.releasing) ? 1.0f : v.lastMaxEnv);
            if (!foundNonFrozen || effEnv < bestEnv - 0.05f || (std::abs(effEnv - bestEnv) <= 0.05f && v.birthOrder < oldest)) {
                foundNonFrozen = true;
                bestEnv = effEnv;
                oldest = v.birthOrder;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    double sr{48000.0};
    float invSr{1.0f / 48000.0f};
    uint32_t patchMask{MaskNone};
    float bendRangeSemis{48.0f};
    float spaceAmount{0.58f};
    float reverbTone{0.52f};
    float shimmerAmount{0.45f};
    float shimmerColor{0.55f};
    float toneCutoff{0.72f};
    float toneResonance{0.18f};
    float driveAmount{0.30f};
    float driveBias{0.35f};
    float warpAmount{0.45f};
    float warpRate{0.42f};
    float delayAmount{0.32f};
    float delayTime{0.45f};
    float splicerAmount{0.0f};
    int splicerMode{2};
    float swellAmount{0.0f};
    float glideAmount{0.0f};
    float bpm{132.0f};
    bool bassSplit{false};
    bool freezeEnabled{false};
    bool freezeArmed{false};
    float freezeCaptureEndSec{-1.0f};
    float synthTimeSec{0.0f};
    float lastLeadMidiF{60.0f};
    float lastLeadOnTime{-100.0f};
    std::array<float, 17> chLastMidiF{60.0f, 60.0f, 60.0f, 60.0f, 60.0f, 60.0f, 60.0f, 60.0f, 60.0f,
                                      60.0f, 60.0f, 60.0f, 60.0f, 60.0f, 60.0f, 60.0f, 60.0f};
    std::array<float, 17> chLastOnTime{-100.0f, -100.0f, -100.0f, -100.0f, -100.0f, -100.0f, -100.0f, -100.0f, -100.0f,
                                       -100.0f, -100.0f, -100.0f, -100.0f, -100.0f, -100.0f, -100.0f, -100.0f};
    float splicerPhase{0.0f};
    float splicerEnvL{1.0f}, splicerEnvR{1.0f};
    float splicerAttCoeff{0.02f}, splicerRelCoeff{0.01f};
    float splicerPreLpCoeff{0.46f}, splicerSilkLpCoeff{0.34f}, splicerOptLpCoeff{0.22f};
    float splicerGrainLen{1632.0f};
    int splicerWrite{0};
    float splicerSubPhL{0.0f}, splicerSubPhR{0.50f};
    float splicerOctPhL{0.0f}, splicerOctPhR{0.25f};
    float splicerFifthPhL{0.13f}, splicerFifthPhR{0.38f};
    float splicerHiPhL{0.07f}, splicerHiPhR{0.32f};
    float splicerPreLpL{0.0f}, splicerPreLpR{0.0f};
    float splicerSilkLpL{0.0f}, splicerSilkLpR{0.0f};
    float splicerOptLpL{0.0f}, splicerOptLpR{0.0f};
    float splicerSvfIc1L{0.0f}, splicerSvfIc2L{0.0f};
    float splicerSvfIc1R{0.0f}, splicerSvfIc2R{0.0f};
    float splicerSmoothCutL{1200.0f}, splicerSmoothCutR{1200.0f};
    std::array<float, 4> splicerApL{};
    std::array<float, 4> splicerApR{};
    float splicerApFbL{0.0f}, splicerApFbR{0.0f};
    std::array<float, kSplicerBufSize> splicerBufL{};
    std::array<float, kSplicerBufSize> splicerBufR{};
    float masterMix{1.0f};
    float masterGain{1.0f};

    float mkAtt{0.007f}, mkDec{0.9999f}, mkRel{0.9999f}, tineDec{0.9998f}, pluckDec{0.9994f}, mkHpCoeff{0.030f}, mkAirCoeff{0.19f};
    float bowAttBase{0.0002f}, bowHarmAtt{0.00008f}, bowRel{0.9999f}, bowBrDec{0.9999f};
    float subAtt{0.004f}, subDec{0.9999f}, subRel{0.9998f}, filtDec{0.9999f};
    float vangAtt{0.0014f}, vangRel{0.9999f}, vangBrAtt{0.00038f};
    float glAtt{0.0021f}, glDec{0.9999f}, glRel{0.9999f}, glHitDec{0.9999f};
    float fastRelMul{0.9987f}, fbSmoothCoeff{0.00038f};
    float bendSmoothCoeff{0.55f}, layerFadeCoeff{0.20f};
    float mkDcCoeff{0.0018f}, masterDcCoeff{0.0012f}, echoTapSmoothCoeff{0.004f};
    float echoEnergyDecay{0.9980f}, shimEnergyDecay{0.9985f}, revEnergyDecay{0.9990f};
    float svfSmoothCoeff{0.25f};
    float shimPreLpCoeff{0.42f}, echoAaLpCoeff{0.62f}, chorusLpCoeff{0.54f}, driveTiltCoeff{0.15f};

    float masterToneCoeff{0.72f};
    float svfA1{0.5f}, svfA2{0.25f}, svfA3{0.125f}, svfResComp{1.0f};
    float smoothSvfA1{0.5f}, smoothSvfA2{0.25f}, smoothSvfA3{0.125f}, smoothSvfResComp{1.0f};
    float prevOutLevel{0.0f};
    std::array<float, 5> layerGain{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float masterLp1L{0.0f}, masterLp2L{0.0f};
    float masterLp1R{0.0f}, masterLp2R{0.0f};
    float masterDcL{0.0f}, masterDcR{0.0f};

    float drivePrevL{0.0f}, drivePrevR{0.0f};
    float driveTiltLpL{0.0f}, driveTiltLpR{0.0f};
    float driveDcL{0.0f}, driveDcR{0.0f};

    float mudF{0.0327f}, rosinF{0.294f};
    float mudLpL{0.0f}, mudBpL{0.0f}, mudLpR{0.0f}, mudBpR{0.0f};
    float rosinLp{0.0f}, rosinBp{0.0f};

    float mkBusHpL{0.0f}, mkBusHpR{0.0f}, mkBusAirL{0.0f}, mkBusAirR{0.0f}, mkBusDcL{0.0f}, mkBusDcR{0.0f};
    float glBusF1LpL{0.0f}, glBusF1BpL{0.0f}, glBusF2LpL{0.0f}, glBusF2BpL{0.0f}, glBusF3LpL{0.0f}, glBusF3BpL{0.0f};
    float glBusF1LpR{0.0f}, glBusF1BpR{0.0f}, glBusF2LpR{0.0f}, glBusF2BpR{0.0f}, glBusF3LpR{0.0f}, glBusF3BpR{0.0f};
    float choirBreathPhase{0.0f};

    float stealFadeL{0.0f}, stealFadeR{0.0f};
    float stealChL{0.0f},   stealChR{0.0f};
    float stealFadeDecay{0.995f};
    float smoothedVoiceLoad{1.0f};
    float cachedVoiceNorm{1.0f};
    float loadSmoothCoeff{0.055f};

    float driftPhase{0.0f};
    float wowPhase{0.0f};
    float flutterPhase{0.0f};
    float chorusLfo1{0.0f};
    float chorusLfo2{0.27f};
    float chorusBase1{326.0f};
    float chorusBase2{595.0f};
    float chorusDepth{125.0f};
    int chorusWrite{0};
    float chorusLpL{0.0f}, chorusLpR{0.0f};

    uint64_t ageCounter{0};
    uint32_t noiseSeed{0x2468ACE1u};
    float pinkB0{0.0f}, pinkB1{0.0f}, pinkB2{0.0f};

    std::array<Voice, MAX_SYNTH_VOICES> voices{};
    std::array<float, 17> chBendSemis{};
    std::array<float, 17> chSlide{};
    std::array<float, 17> chPressure{};

    std::array<float, kChorusBufSize> chorusBufL{};
    std::array<float, kChorusBufSize> chorusBufR{};

    // 22 ms Pre-Delay + 4 Cascaded Diffusion Allpasses + 4-Tap Modulated Hadamard FDN Space
    std::array<float, kPreDelBufSize> revPreDelBufL{};
    std::array<float, kPreDelBufSize> revPreDelBufR{};
    int revPreDelWrite{0};
    int revPreDelSamples{1056};
    float revOutTiltL{0.0f}, revOutTiltR{0.0f};
    std::array<std::array<float, kDiffBufSize>, 4> diffBuf{};
    std::array<int, 4> diffLen{142, 211, 173, 257};
    std::array<int, 4> diffWrite{0, 0, 0, 0};

    std::array<std::array<float, kMaxRevTap>, 4> revBuf{};
    std::array<int, 4> revLen{1699, 2293, 2909, 3671};
    std::array<int, 4> revWrite{0, 0, 0, 0};
    std::array<float, 4> revLp{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> revHp{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> revModPhase{0.0f, 0.23f, 0.46f, 0.69f};
    float revSendHpL{0.0f}, revSendHpR{0.0f};
    float revSendHpCoeff{0.024f};
    float revLoopHpCoeff{0.022f};
    float smoothedFb{0.58f};
    float revEnergy{0.0f};

    // Full-Rate 4-Head True-Stereo (+12/+24) Silk Shimmer Engine with 4.2 kHz Pre-LPF
    std::array<float, kShimmerBufSize> shimmerBufL{};
    std::array<float, kShimmerBufSize> shimmerBufR{};
    int shimmerWrite{0};
    float shimPhaseL{0.0f}, shimPhaseR{0.37f}, shim2PhaseL{0.21f}, shim2PhaseR{0.63f};
    float shimGrainL{3072.0f}, shimGrainR{3696.0f};
    float shimPre1L{0.0f}, shimPre2L{0.0f}, shimPre1R{0.0f}, shimPre2R{0.0f};
    float shimLp1L{0.0f}, shimLp2L{0.0f}, shimHpL{0.0f};
    float shimLp1R{0.0f}, shimLp2R{0.0f}, shimHpR{0.0f};
    float shimSilkPrevL{0.0f}, shimSilkPrevR{0.0f};
    float shimLpCoeff{0.49f}, shimPostLpCoeff{0.45f}, shimHpCoeff{0.061f};
    float shimEnergy{0.0f};

    // Anti-Aliased 2x-Decimated Stereo Dotted-Eighth Tape Ping-Pong Echo
    std::array<float, kEchoBufSize> echoBufL{};
    std::array<float, kEchoBufSize> echoBufR{};
    int echoWrite{0};
    int echoDecimToggle{0};
    float echoTapL{5760.0f}, echoTapR{8640.0f}, echoModDepth{9.0f};
    float echoAaL{0.0f}, echoAaR{0.0f};
    float echoPrevOutL{0.0f}, echoPrevOutR{0.0f};
    float echoCurOutL{0.0f}, echoCurOutR{0.0f};
    float echoLpL{0.0f}, echoLpR{0.0f};
    float echoHpL{0.0f}, echoHpR{0.0f};
    float echoLpCoeff{0.49f}, echoHpCoeff{0.05f};
    float echoLfoPhase{0.0f};
    float smoothedEchoFb{0.28f};
    float echoEnergy{0.0f};
};

}  // namespace fretmidi
