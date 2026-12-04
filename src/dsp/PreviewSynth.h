#pragma once

#include "MidiStateMachine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

/**
 * Zero-allocation, hard real-time safe, stereo 24-voice MPE Multi-Layer Studio Synth (v15).
 *
 * Album-ready ethereal guitar-synth architecture inspired by Mk.gee (*Two Star & the Dream Police*,
 * Roland VG-8 / tape-warped baritone chorus / woody FM glass), Sigur Ros (cello-bowed guitar
 * harmonics, cavernous stereo shimmer clouds, Nordic glass choir), Yamaha CS-80, and
 * Eventide Blackhole / Strymon BigSky spaces.
 *
 * Supports layering ANY combination of 5 studio engines simultaneously via `setPatchMask(mask)`:
 *   - Bit 0 (1):  MkgeeTape  (Woody VG-8/DX7 FM tine transient + warm tape-warped baritone chorus + tube saturation)
 *   - Bit 1 (2):  SigurBow   (Cello-bowed PolyBLEP guitar ensemble + silky rosin breath + 5th/oct harmonic shimmer swell)
 *   - Bit 2 (4):  SubOrgan   (Clean, mono-centered locked -12 analog sub-sine + PolyBLEP warm sub-saw + drawbar anchor)
 *   - Bit 3 (8):  Vangelis   (Blade Runner Yamaha CS-80 detuned PolyBLEP brass/poly swell + resonant stereo filter + drift)
 *   - Bit 4 (16): GlassChoir (Nordic crystalline glass harmonica bells + 3-formant angelic choir + octave/twelfth halo)
 *
 * Master Stereo Space & Mix Polish (64-sample register-resident micro-block engine):
 *   - Click-free voice stealing (4.5 ms exact-sample stereo de-click fade) + dynamic polyphonic headroom scaling
 *   - Warm quadrature-modulated Stereo Dimension Chorus
 *   - Warm dark-filtered 240/360 ms Stereo Dotted-Eighth Tape Ping-Pong Echo (2x-decimated zero-alloc)
 *   - High-passed 4-Tap Modulated Hadamard FDN Space with full-rate Stereo Dual-Head Hann-Windowed
 *     Octave-Up (+12 & ethereal +24) Silk Shimmer Engine (decorrelated 62/73 ms grains, silky 4.6 kHz LPF)
 *   - Gentle 250 Hz low-mid mud taming + silky tone shaper + warm tape saturation + bounded 0.89 ceiling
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

        // Prime-spaced Hadamard FDN base delay lengths (with headroom for +/-26-sample LFO modulation)
        revLen[0] = std::clamp(static_cast<int>(1699.0f * srRatio), 256, kMaxRevTap - 48);
        revLen[1] = std::clamp(static_cast<int>(2293.0f * srRatio), 256, kMaxRevTap - 48);
        revLen[2] = std::clamp(static_cast<int>(2909.0f * srRatio), 256, kMaxRevTap - 48);
        revLen[3] = std::clamp(static_cast<int>(3671.0f * srRatio), 256, kMaxRevTap - 48);

        // Dimension Stereo Chorus base delays (~6.8 ms & ~12.4 ms) and lush depth (~2.6 ms)
        chorusBase1 = std::clamp(0.0068f * srF, 16.0f, static_cast<float>(kChorusBufSize - 96));
        chorusBase2 = std::clamp(0.0124f * srF, 24.0f, static_cast<float>(kChorusBufSize - 96));
        chorusDepth = std::clamp(0.0026f * srF, 2.0f, 220.0f);

        // Full-rate decorrelated stereo shimmer grain lengths (~62 ms L & ~73 ms R -> pure liquid glass!)
        shimGrainL = std::clamp(0.062f * srF, 512.0f, static_cast<float>(kShimmerBufSize - 64));
        shimGrainR = std::clamp(0.073f * srF, 640.0f, static_cast<float>(kShimmerBufSize - 64));

        // 2x-decimated Stereo Dotted-Eighth Tape Ping-Pong Echo (240 ms L / 360 ms R at SR/2)
        echoTapL = std::clamp(0.240f * halfSr, 32.0f, static_cast<float>(kEchoBufSize - 64));
        echoTapR = std::clamp(0.360f * halfSr, 48.0f, static_cast<float>(kEchoBufSize - 64));
        echoModDepth = std::clamp(0.00038f * halfSr, 0.5f, 24.0f);

        constexpr float kTwoPi = 6.283185307179586f;
        // Pre-reverb 185 Hz high-pass (keeps cavernous tails & 18-voice chords mud-free!)
        revSendHpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 185.0f * invSr), 0.002f, 0.14f);
        revLoopHpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 170.0f * invSr), 0.002f, 0.12f);

        // Full-rate liquid-glass shimmer silk filter (480 Hz HP + velvety 4.6 kHz LP -> angelic air, zero grit!)
        shimHpCoeff     = std::clamp(1.0f - std::exp(-kTwoPi * 480.0f * invSr), 0.005f, 0.28f);
        shimLpCoeff     = std::clamp(1.0f - std::exp(-kTwoPi * 5200.0f * invSr), 0.05f, 0.80f);
        shimPostLpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 4600.0f * invSr), 0.05f, 0.78f);

        // Tape echo warm tone filters (running at SR/2: 2600 Hz LP + 200 Hz HP)
        echoLpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 2600.0f * invHalfSr), 0.06f, 0.78f);
        echoHpCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 200.0f * invHalfSr), 0.004f, 0.18f);

        // Gentle studio-console 250 Hz mud-control SVF bandpass & shared silky cello rosin bandpass
        mudF   = std::min(0.45f, 2.0f * std::sin(3.14159265f * 250.0f * invSr));
        rosinF = std::min(0.68f, 2.0f * std::sin(3.14159265f * 2250.0f * invSr));

        // 4.5 ms silky anti-click fade for voice stealing & 24 ms voice-load smoothing
        stealFadeDecay  = std::exp(-invSr / 0.0045f);
        loadSmoothCoeff = 1.0f - std::exp(-(64.0f * invSr) / 0.024f);

        // Precompute sample-rate-dependent envelope constants once in prepare()!
        mkAtt      = 1.0f / (0.0028f * srF);
        mkDec      = std::exp(-invSr / 1.85f);
        mkRel      = std::exp(-invSr / 0.32f);
        tineDec    = std::exp(-invSr / 0.120f);
        pluckDec   = std::exp(-invSr / 0.036f);
        mkHpCoeff  = std::clamp(1.0f - std::exp(-kTwoPi * 235.0f * invSr), 0.004f, 0.14f);
        mkAirCoeff = std::clamp(1.0f - std::exp(-kTwoPi * 1650.0f * invSr), 0.04f, 0.55f);

        bowAttBase = 1.0f / (0.095f * srF);
        bowHarmAtt = 1.0f / (0.260f * srF);
        bowRel     = std::exp(-invSr / 0.48f);
        bowBrDec   = std::exp(-invSr / 0.17f);

        subAtt     = 1.0f / (0.0050f * srF);
        subDec     = std::exp(-invSr / 2.25f);
        subRel     = std::exp(-invSr / 0.22f);
        filtDec    = std::exp(-invSr / 0.16f);

        vangAtt    = 1.0f / (0.015f * srF);
        vangRel    = std::exp(-invSr / 0.44f);
        vangBrAtt  = 1.0f / (0.055f * srF);

        glAtt      = 1.0f / (0.010f * srF);
        glDec      = std::exp(-invSr / 2.40f);
        glRel      = std::exp(-invSr / 0.48f);
        glHitDec   = std::exp(-invSr / 0.210f);

        fastRelMul    = std::exp(-invSr / 0.016f);
        fbSmoothCoeff = 1.0f - std::exp(-invSr / 0.055f);

        updateMasterToneCoeff();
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

        ageCounter = 0;
        noiseSeed = 0x2468ACE1u;
        pinkB0 = pinkB1 = pinkB2 = 0.0f;
        rosinLp = rosinBp = 0.0f;

        // Shared bus-level LTI filter states
        mkBusHpL = mkBusHpR = 0.0f;
        mkBusAirL = mkBusAirR = 0.0f;
        mkBusDcL = mkBusDcR = 0.0f;
        glBusF1LpL = glBusF1BpL = glBusF2LpL = glBusF2BpL = glBusF3LpL = glBusF3BpL = 0.0f;
        glBusF1LpR = glBusF1BpR = glBusF2LpR = glBusF2BpR = glBusF3LpR = glBusF3BpR = 0.0f;
        choirBreathPhase = 0.0f;

        stealFadeL = stealFadeR = 0.0f;
        smoothedVoiceLoad = 1.0f;
        cachedVoiceNorm = 1.0f;

        for (int c = 0; c < 4; ++c) {
            const size_t cu = static_cast<size_t>(c);
            revBuf[cu].fill(0.0f);
            revWrite[cu] = 0;
            revLp[cu] = 0.0f;
            revHp[cu] = 0.0f;
            revModPhase[cu] = static_cast<float>(c) * 0.23f;
        }
        revSendHpL = revSendHpR = 0.0f;
        revEnergy = 0.0f;
        smoothedFb = 0.50f;

        shimmerBufL.fill(0.0f);
        shimmerBufR.fill(0.0f);
        shimmerWrite = 0;
        shimPhaseL = 0.0f;
        shimPhaseR = 0.37f;
        shim2Phase = 0.21f;
        shimLp1L = shimLp2L = shimHpL = 0.0f;
        shimLp1R = shimLp2R = shimHpR = 0.0f;
        shimSilkPrevL = shimSilkPrevR = 0.0f;
        shimEnergy = 0.0f;

        echoBufL.fill(0.0f);
        echoBufR.fill(0.0f);
        echoWrite = 0;
        echoDecimToggle = 0;
        echoAccL = echoAccR = 0.0f;
        echoPrevOutL = echoPrevOutR = 0.0f;
        echoCurOutL = echoCurOutR = 0.0f;
        echoLpL = echoLpR = 0.0f;
        echoHpL = echoHpR = 0.0f;
        echoLfoPhase = 0.0f;
        echoEnergy = 0.0f;
        smoothedEchoFb = 0.28f;

        mudLpL = mudBpL = mudLpR = mudBpR = 0.0f;
        masterLp1L = masterLp2L = 0.0f;
        masterLp1R = masterLp2R = 0.0f;
        masterDcL = masterDcR = 0.0f;
    }

    /** Select a single synth layer (or Off = 0). */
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

    /** Enable ANY combination of synths simultaneously via bitmask (e.g. MaskMkgeeTape | MaskSigurBow). */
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

    /** Macro 1: Reverb space size & wetness (0..1, default 0.58). */
    void setSpaceAmount(float amt) {
        spaceAmount = std::clamp(amt, 0.0f, 1.0f);
    }
    float getSpaceAmount() const { return spaceAmount; }

    /** Macro 1b: Reverb damping / room brightness (0..1 -> 1.2 kHz felt dark .. 9.8 kHz bright glass, default 0.52). */
    void setReverbTone(float amt) {
        reverbTone = std::clamp(amt, 0.0f, 1.0f);
    }
    float getReverbTone() const { return reverbTone; }

    /** Macro 2: Octave-up (+12/+24) stereo shimmer halo feedback & blend (0..1, default 0.45). */
    void setShimmerAmount(float amt) {
        shimmerAmount = std::clamp(amt, 0.0f, 1.0f);
    }
    float getShimmerAmount() const { return shimmerAmount; }

    /** Macro 2b: Shimmer octave color / +24 harmonic air & brightness (0..1, default 0.55). */
    void setShimmerColor(float amt) {
        shimmerColor = std::clamp(amt, 0.0f, 1.0f);
    }
    float getShimmerColor() const { return shimmerColor; }

    /** Macro 3: Global resonant 2-pole ZDF SVF lowpass cutoff (0..1 -> 120 Hz .. 18 kHz, default 0.72). */
    void setToneCutoff(float amt) {
        toneCutoff = std::clamp(amt, 0.0f, 1.0f);
        updateMasterToneCoeff();
    }
    float getToneCutoff() const { return toneCutoff; }

    /** Macro 3b: Global ZDF SVF lowpass resonance (0..1 -> Q 0.71 .. 5.2, default 0.18). */
    void setToneResonance(float amt) {
        toneResonance = std::clamp(amt, 0.0f, 1.0f);
        updateMasterToneCoeff();
    }
    float getToneResonance() const { return toneResonance; }

    /** Macro 4: Warm analog tape/tube saturation (0..1, default 0.30). */
    void setDriveAmount(float amt) {
        driveAmount = std::clamp(amt, 0.0f, 1.0f);
    }
    float getDriveAmount() const { return driveAmount; }

    /** Macro 4b: Drive character — 0 = warm asymmetric even-harmonic tube/tape, 1 = tight crisp symmetric crunch. */
    void setDriveBias(float amt) {
        driveBias = std::clamp(amt, 0.0f, 1.0f);
    }
    float getDriveBias() const { return driveBias; }

    /** Macro 5: Stereo chorus width & analog tape pitch drift/warp (0..1, default 0.45). */
    void setWarpAmount(float amt) {
        warpAmount = std::clamp(amt, 0.0f, 1.0f);
    }
    float getWarpAmount() const { return warpAmount; }

    /** Macro 5b: Stereo chorus & tape wobble modulation rate (0..1 -> 0.35x .. 3.8x speed, default 0.42). */
    void setWarpRate(float amt) {
        warpRate = std::clamp(amt, 0.0f, 1.0f);
    }
    float getWarpRate() const { return warpRate; }

    /** Macro 6: Independent stereo dotted-eighth tape echo mix & feedback (0..1, default 0.32). */
    void setDelayAmount(float amt) {
        delayAmount = std::clamp(amt, 0.0f, 1.0f);
    }
    float getDelayAmount() const { return delayAmount; }

    /** Macro 6b: Stereo tape echo time (0..1 -> 90 ms slapback .. 420 ms L / 630 ms R dotted-eighth, default 0.45). */
    void setDelayTime(float amt) {
        delayTime = std::clamp(amt, 0.0f, 1.0f);
    }
    float getDelayTime() const { return delayTime; }

    /** Synth wet output level (0..1, default 1.0). */
    void setMasterMix(float mix) {
        masterMix = std::clamp(mix, 0.0f, 1.0f);
    }
    float getMasterMix() const { return masterMix; }

    /** Additional master output trim (0..2, default 1.0). */
    void setMasterGain(float g) {
        masterGain = std::clamp(g, 0.0f, 2.0f);
    }
    float getMasterGain() const { return masterGain; }

    int getActiveVoiceCount() const {
        int n = 0;
        for (const auto& v : voices) {
            if (v.active) ++n;
        }
        return n;
    }

    void allNotesOff() {
        for (auto& v : voices) {
            if (v.active && !v.releasing) {
                v.releasing = true;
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
                if (patchMask == MaskNone) break;
                for (auto& v : voices) {
                    if (v.active && v.channel == ch && v.midiNote == ev.note && !v.releasing) {
                        v.releasing = true;
                        v.fastRel = true;
                    }
                }
                const int slot = findSlot(ch, ev.note);
                auto& v = voices[static_cast<size_t>(slot)];
                if (v.active) {
                    // Exact last-sample stereo de-click handoff into 4.5 ms exponential fadeout!
                    stealFadeL += v.lastOutL;
                    stealFadeR += v.lastOutR;
                }
                v = Voice{};
                v.active = true;
                v.releasing = false;
                v.fastRel = false;
                v.channel = ch;
                v.midiNote = ev.note;
                v.velocity = std::clamp(static_cast<float>(ev.value) / 127.0f, 0.08f, 1.0f);
                v.birthOrder = ++ageCounter;
                v.pan = std::clamp((static_cast<float>(ev.note) - 57.0f) / 24.0f, -0.68f, 0.68f);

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
                    if (v.active && v.channel == ch && v.midiNote == ev.note && !v.releasing) {
                        v.releasing = true;
                    }
                }
                break;
            }
        }
    }

    /** Mix stereo multi-layer studio synth output cleanly into outL / outR (zero allocations!). */
    void renderAndAdd(float* outL, float* outR, int numSamples) {
        if (patchMask == MaskNone || numSamples <= 0) return;

        int activeIdx[MAX_SYNTH_VOICES];
        int nActive = 0;
        for (int idx = 0; idx < MAX_SYNTH_VOICES; ++idx) {
            if (voices[static_cast<size_t>(idx)].active) {
                activeIdx[nActive++] = idx;
            }
        }
        const bool anyActive = (nActive > 0);
        const float stealE = std::abs(stealFadeL) + std::abs(stealFadeR);
        if (!anyActive && revEnergy < 1e-7f && echoEnergy < 1e-7f && shimEnergy < 1e-7f && stealE < 1e-7f) return;

        const bool enMkgee = (patchMask & MaskMkgeeTape)  != 0u;
        const bool enSigur = (patchMask & MaskSigurBow)   != 0u;
        const bool enSub   = (patchMask & MaskSubOrgan)   != 0u;
        const bool enVang  = (patchMask & MaskVangelis)   != 0u;
        const bool enGlass = (patchMask & MaskGlassChoir) != 0u;

        const int nLayers = (enMkgee ? 1 : 0) + (enSigur ? 1 : 0) + (enSub ? 1 : 0) +
                            (enVang ? 1 : 0) + (enGlass ? 1 : 0);
        if (nLayers <= 0) return;

        const float layerNorm = 1.0f / std::pow(static_cast<float>(nLayers), 0.48f);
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
        const float shim2PhInc  = 3.0f * shimPhIncL; // 4.0x read speed (+24 liquid-glass air halo!)

        static constexpr float kRevModHz[4] = {0.29f, 0.37f, 0.43f, 0.53f};
        float revModInc[4];
        for (int c = 0; c < 4; ++c) revModInc[c] = kRevModHz[c] * invSr;
        const float revModDepth = std::clamp(0.00042f * srF, 2.0f, 24.0f);

        // Dynamic FDN damping controlled directly by REVERB X-axis (reverbTone: 650 Hz warm dark felt -> 11.1 kHz bright hall!)
        const float revDampHz = std::min(srF * 0.40f, 650.0f + 10500.0f * (reverbTone * reverbTone) + 1200.0f * shimmerAmount);
        const float revDampCoeff = std::clamp(1.0f - std::exp(-kTwoPi * revDampHz * invSr), 0.04f, 0.90f);

        // Dynamic Shimmer LP brightness controlled directly by SHIMMER X-axis (shimmerColor: 2.2 kHz warm -> 8.8 kHz air!)
        const float shimCutHz = std::min(srF * 0.40f, 2200.0f + 6600.0f * shimmerColor);
        const float effShimPostLp = std::clamp(1.0f - std::exp(-kTwoPi * shimCutHz * invSr), 0.04f, 0.88f);

        // Dynamic Delay Time controlled directly by DELAY X-axis (delayTime: 90 ms slapback -> 420 ms L / 630 ms R!)
        const float halfSr = srF * 0.5f;
        const float targetTapSecL = 0.090f + 0.330f * delayTime;
        const float targetTapL = std::clamp(targetTapSecL * halfSr, 32.0f, static_cast<float>(kEchoBufSize - 64));
        const float targetTapR = std::clamp(targetTapSecL * 1.50f * halfSr, 48.0f, static_cast<float>(kEchoBufSize - 64));

        // BIBO-stable target reverb, cascading shimmer & tape echo parameters
        const float targetFb = anyActive
            ? (0.42f + 0.43f * spaceAmount)
            : (0.22f + 0.26f * spaceAmount);
        const float targetEchoFb = delayAmount * (anyActive ? 0.58f : 0.34f);

        const float wetMixScale = 0.72f * spaceAmount;
        const float shimCascadeFb = (anyActive ? 0.52f : 0.16f) * shimmerAmount;
        const float shimFbWeight  = 0.54f * shimmerAmount;
        const float shimOct2Blend = (0.10f + 0.90f * shimmerColor) * shimmerAmount; // X controls +1 warm vs +2 crystal!
        const float shimDirectGain = (0.50f + 0.50f * spaceAmount)
                                   * (1.08f * shimmerAmount + 0.96f * shimmerAmount * shimmerAmount);
        const float echoWet = (0.44f * delayAmount) * (0.86f + 0.28f * driveAmount);

        const float driftScale = 0.06f + 2.35f * warpAmount;
        const float effChorusDepth = chorusDepth * (0.20f + 1.25f * warpAmount);
        const float chWetScale = 1.45f * warpAmount;
        const float masterDrive = 1.0f + (1.35f + 0.95f * driveBias) * driveAmount;
        const float masterAsym  = (0.22f * (1.0f - driveBias) + 0.02f) * driveAmount;
        const float masterDriveComp = 1.0f / (1.0f + (0.42f + 0.22f * driveBias) * driveAmount);
        const float baseOutLevel = layerNorm * masterGain * masterMix;
        const bool applyMasterLp = (toneCutoff < 0.992f) || (toneResonance > 0.05f);
        const bool runShimmer = (shimmerAmount > 0.002f) || (shimEnergy > 1e-7f);
        const float mudCutAmt = (patchMask == MaskSubOrgan) ? 0.08f : 0.25f;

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

            // 1. Seed micro-block bus buffers + pre-compute shared pink air & silky cello rosin breath!
            float sfL = stealFadeL, sfR = stealFadeR;
            const float sfDec = stealFadeDecay;
            uint32_t ns = noiseSeed;
            float pb0 = pinkB0, pb1 = pinkB1, pb2 = pinkB2;
            float rLp = rosinLp, rBp = rosinBp;
            const bool needPink = enSigur || enGlass;

            for (int i = 0; i < subN; ++i) {
                bDryL[i] = sfL; bDryR[i] = sfR;
                sfL *= sfDec; sfR *= sfDec;
                bChL[i] = 0.0f;   bChR[i] = 0.0f;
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
            noiseSeed = ns;
            pinkB0 = pb0; pinkB1 = pb1; pinkB2 = pb2;
            rosinLp = rLp; rosinBp = rBp;

            // Advance slow global LFO phases once per 64-sample micro-block
            driftPhase += driftInc * subDt;     if (driftPhase >= 1.0f) driftPhase -= 1.0f;
            wowPhase += wowInc * subDt;         if (wowPhase >= 1.0f) wowPhase -= 1.0f;
            flutterPhase += flutterInc * subDt; if (flutterPhase >= 1.0f) flutterPhase -= 1.0f;
            choirBreathPhase += 0.21f * invSr * subDt; if (choirBreathPhase >= 1.0f) choirBreathPhase -= 1.0f;
            const float analogDrift = 0.0020f * driftScale * fastSinUnit(driftPhase);

            // 2. Per-voice control-rate pitch/expression update ONCE per 64-sample block
            float avgSlide = 0.5f, avgPres = 0.0f, avgVel = 0.7f;
            if (anyActive) {
                float sAcc = 0.0f, pAcc = 0.0f, vAcc = 0.0f;
                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    v.ctrlDirty = false;
                    v.smoothBend += 0.55f * (chBendSemis[cu] - v.smoothBend);
                    const float midiF = static_cast<float>(v.midiNote) + v.smoothBend;
                    v.cachedFreq = 440.0f * std::pow(2.0f, (midiF - 69.0f) / 12.0f);
                    v.cachedInc = v.cachedFreq * invSr;
                    v.noteAgeSec += invSr * subDt;
                    v.lastOutL = 0.0f;
                    v.lastOutR = 0.0f;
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

            // ---- LAYER 0: MkgeeTape (Woody VG-8/DX7 FM Tine + Tape-Warped Baritone Chorus) ----
            if (enMkgee && anyActive) {
                for (int i = 0; i < subN; ++i) { layL[i] = 0.0f; layR[i] = 0.0f; }

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active) continue;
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
                    const float mkInc = v.cachedInc * tapeWarble;
                    const float inc1  = mkInc * 0.9974f;
                    const float inc2  = mkInc * 1.0026f;
                    const float inc3  = mkInc * 2.0000f;
                    const float inc4  = mkInc * 4.0015f;
                    const bool allowHi  = (mkInc < 0.09f);
                    const bool hasPluck = (v.pluckEnv > 1e-4f) && allowHi;

                    const float panR = 0.5f + 0.45f * v.pan;
                    const float panL = 1.0f - panR;
                    const float velGain = (0.24f + 0.76f * vel) * 0.36f;
                    const float pL = (0.42f + 0.58f * panL) * velGain;
                    const float pR = (0.42f + 0.58f * panR) * velGain;
                    const float panV = 0.16f * v.pan;
                    const float drive = 1.08f + 1.55f * vel2 + 0.55f * pres + 0.48f * driveAmount;
                    const float mod2Base = (0.34f + 2.35f * vel2 * (0.62f + 0.38f * slide)) * 0.15915494f;
                    const float mod4Base = (0.14f + 1.65f * vel2) * 0.15915494f;
                    const float chimeGain = 0.38f * vel2;
                    const float pluckGain = 0.32f * vel2;
                    const bool rel = v.releasing;
                    const float envMul = rel ? (v.fastRel ? fastRelMul : mkRel) : mkDec;

                    float p1 = v.mkP1, p2 = v.mkP2, p3 = v.mkP3, p4 = v.mkP4;
                    float lp = v.mkLp;
                    float env = v.envMk, tEnv = v.tineEnv, plEnv = v.pluckEnv;
                    bool att = v.mkAttack;
                    float lastL = 0.0f, lastR = 0.0f;
                    const bool steadyDecay = (!rel && !att) || rel;

                    if (steadyDecay) {
                        for (int i = 0; i < subN; ++i) {
                            env *= envMul;
                            p1 += inc1; if (p1 >= 1.0f) p1 -= 1.0f;
                            p2 += inc2; if (p2 >= 1.0f) p2 -= 1.0f;
                            p3 += inc3; if (p3 >= 1.0f) p3 -= 1.0f;
                            p4 += inc4; if (p4 >= 1.0f) p4 -= 1.0f;

                            const float s3 = fastSinUnit(p3);
                            const float s4 = fastSinUnit(p4);
                            const float fmBody = fastSinSigned(p1 + (mod2Base * (0.24f + 0.76f * tEnv)) * s3 + (mod4Base * tEnv) * s4);

                            float tineChime = 0.0f;
                            if (allowHi) {
                                tineChime = (chimeGain * (0.20f + 0.80f * tEnv)) * s4;
                                if (hasPluck) tineChime += (pluckGain * plEnv) * fastSinWrap2(p4 + p3 * 0.5f);
                            }

                            const float triA = fastTriUnit(p1);
                            const float triB = fastTriUnit(p2);
                            const float rawMono = 0.56f * fmBody + 0.21f * (triA + triB)
                                                + 0.24f * s3 * (0.34f + 0.66f * tEnv) + tineChime;
                            lp += lpC * (rawMono - lp);

                            const float preSat = lp * drive;
                            const float sat = fastSoftSat(preSat + 0.17f * preSat * preSat) - 0.042f * lp * lp;
                            const float side = 0.22f * (triA - triB) + tineChime * panV;

                            lastL = (sat + side) * env * pL;
                            lastR = (sat - side) * env * pR;
                            layL[i] += lastL;
                            layR[i] += lastR;

                            tEnv  *= tineDec;
                            plEnv *= pluckDec;
                        }
                    } else {
                        for (int i = 0; i < subN; ++i) {
                            if (att) {
                                env += mkAtt;
                                if (env >= 1.0f) { env = 1.0f; att = false; }
                            } else {
                                env *= mkDec;
                            }
                            p1 += inc1; if (p1 >= 1.0f) p1 -= 1.0f;
                            p2 += inc2; if (p2 >= 1.0f) p2 -= 1.0f;
                            p3 += inc3; if (p3 >= 1.0f) p3 -= 1.0f;
                            p4 += inc4; if (p4 >= 1.0f) p4 -= 1.0f;

                            const float s3 = fastSinUnit(p3);
                            const float s4 = fastSinUnit(p4);
                            const float fmBody = fastSinSigned(p1 + (mod2Base * (0.24f + 0.76f * tEnv)) * s3 + (mod4Base * tEnv) * s4);

                            float tineChime = 0.0f;
                            if (allowHi) {
                                tineChime = (chimeGain * (0.20f + 0.80f * tEnv)) * s4;
                                if (hasPluck) tineChime += (pluckGain * plEnv) * fastSinWrap2(p4 + p3 * 0.5f);
                            }

                            const float triA = fastTriUnit(p1);
                            const float triB = fastTriUnit(p2);
                            const float rawMono = 0.56f * fmBody + 0.21f * (triA + triB)
                                                + 0.24f * s3 * (0.34f + 0.66f * tEnv) + tineChime;
                            lp += lpC * (rawMono - lp);

                            const float preSat = lp * drive;
                            const float sat = fastSoftSat(preSat + 0.17f * preSat * preSat) - 0.042f * lp * lp;
                            const float side = 0.22f * (triA - triB) + tineChime * panV;

                            const float envS = att ? (env * env * (3.0f - 2.0f * env)) : env;
                            lastL = (sat + side) * envS * pL;
                            lastR = (sat - side) * envS * pR;
                            layL[i] += lastL;
                            layR[i] += lastR;

                            tEnv  *= tineDec;
                            plEnv *= pluckDec;
                        }
                    }
                    if (env < 1e-6f) env = 0.0f;
                    if (tEnv < 1e-6f) tEnv = 0.0f;
                    if (plEnv < 1e-6f) plEnv = 0.0f;
                    v.mkP1 = p1; v.mkP2 = p2; v.mkP3 = p3; v.mkP4 = p4;
                    v.mkLp = lp; v.envMk = env; v.tineEnv = tEnv; v.pluckEnv = plEnv; v.mkAttack = att;
                    v.lastOutL += lastL * 0.62f;
                    v.lastOutR += lastR * 0.62f;
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env);
                }

                // Shared LTI 235 Hz low-mid clarity trim + glossy VG-8 1.65 kHz presence shelf + DC block!
                float hpL = mkBusHpL, hpR = mkBusHpR, airL = mkBusAirL, airR = mkBusAirR, dcL = mkBusDcL, dcR = mkBusDcR;
                const float hpC = mkHpCoeff, airC = mkAirCoeff;
                for (int i = 0; i < subN; ++i) {
                    dcL += 0.0018f * (layL[i] - dcL);
                    dcR += 0.0018f * (layR[i] - dcR);
                    const float cL = layL[i] - dcL;
                    const float cR = layR[i] - dcR;
                    hpL += hpC * (cL - hpL);
                    hpR += hpC * (cR - hpR);
                    const float clL = cL - 0.64f * hpL;
                    const float clR = cR - 0.64f * hpR;
                    airL += airC * (clL - airL);
                    airR += airC * (clR - airR);
                    const float l = clL + 0.42f * (clL - airL);
                    const float r = clR + 0.42f * (clR - airR);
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

            // ---- LAYER 1: SigurBow (Cello-Bowed PolyBLEP Guitar Ensemble + Harmonic Shimmer Swell) ----
            if (enSigur && anyActive) {
                for (int i = 0; i < subN; ++i) { layL[i] = 0.0f; layR[i] = 0.0f; }

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], pres = chPressure[cu];
                    const float vel = v.velocity;

                    const float bowOpen = std::min(1.0f, 0.22f + 0.65f * v.bowHarmEnv + 0.45f * pres + 0.32f * slide);
                    const float cutHz = std::clamp(
                        380.0f + 4000.0f * bowOpen * (0.35f + 0.65f * vel),
                        260.0f, std::min(7000.0f, nyqClamp));
                    const float fB = std::min(0.76f, 2.0f * fastSinUnit(0.5f * cutHz * invSr));
                    const float sC = fastOnePoleCoeff(cutHz * 0.85f * invSr);

                    v.bowVibPh += 4.85f * invSr * subDt;
                    if (v.bowVibPh >= 1.0f) v.bowVibPh -= 1.0f;
                    const float vibAmt = 0.0027f * std::clamp((v.noteAgeSec - 0.14f) * 3.0f, 0.0f, 1.0f) * (0.60f + 0.60f * pres);
                    const float bInc = v.cachedInc * (1.0f + vibAmt * fastSinUnit(v.bowVibPh)) * (1.0f + 0.55f * analogDrift);
                    const float inc1 = bInc * 0.9960f;
                    const float inc2 = bInc * 1.0040f;
                    const float inv1 = 1.0f / std::max(1e-6f, inc1);
                    const float inv2 = 1.0f / std::max(1e-6f, inc2);
                    const float inc5 = bInc * 1.5000f;
                    const float incO = bInc * 2.0000f;

                    const float attStep = bowAttBase * (0.72f + 0.92f * vel + 0.65f * pres);
                    const float harmStep = bowHarmAtt * (0.70f + 0.65f * pres);
                    const bool rel = v.releasing;
                    const float relM = v.fastRel ? fastRelMul : bowRel;
                    const float gainMul = (0.32f + 0.68f * vel) * (0.68f + 0.44f * pres) * 0.37f;
                    const float octPres = 0.26f + 0.30f * pres;
                    const float rosinPres = 0.044f + 0.095f * pres;
                    const float panR = 0.5f + 0.45f * v.pan;
                    const float panL = 1.0f - panR;
                    const float pL = (0.46f + 0.54f * panL) * gainMul;
                    const float pR = (0.46f + 0.54f * panR) * gainMul;

                    float p1 = v.bowP1, p2 = v.bowP2, p5 = v.bowP5, pO = v.bowPOct;
                    float lp = v.bowLp, bp = v.bowBp, sLp = v.bowSideLp;
                    float env = v.envBow, hEnv = v.bowHarmEnv, brEnv = v.bowBreathEnv;
                    float lastL = 0.0f, lastR = 0.0f;

                    if (!rel && env >= 0.9999f && hEnv >= 0.9999f) {
                        for (int i = 0; i < subN; ++i) {
                            brEnv *= bowBrDec;
                            p1 += inc1; if (p1 >= 1.0f) p1 -= 1.0f;
                            p2 += inc2; if (p2 >= 1.0f) p2 -= 1.0f;
                            p5 += inc5; if (p5 >= 1.0f) p5 -= 1.0f;
                            pO += incO; if (pO >= 1.0f) pO -= 1.0f;

                            const float strL = 0.54f * blepSawFast(p1, inc1, inv1) + 0.46f * fastTriUnit(p1);
                            const float strR = 0.54f * blepSawFast(p2, inc2, inv2) + 0.46f * fastTriUnit(p2);
                            const float srcM = 0.42f * (strL + strR)
                                             + 0.20f * fastSinUnit(p5) + octPres * fastSinUnit(pO)
                                             + bRosin[i] * (rosinPres + 0.135f * brEnv);

                            bp += fB * (srcM - lp - 0.80f * bp);
                            lp += fB * bp;
                            sLp += sC * (0.34f * (strL - strR) - sLp);

                            lastL = (lp + sLp) * pL;
                            lastR = (lp - sLp) * pR;
                            layL[i] += lastL;
                            layR[i] += lastR;
                        }
                    } else {
                        for (int i = 0; i < subN; ++i) {
                            if (!rel) {
                                env = std::min(1.0f, env + attStep);
                                hEnv = std::min(1.0f, hEnv + harmStep);
                            } else {
                                env *= relM;
                                hEnv *= relM;
                            }
                            brEnv *= bowBrDec;

                            p1 += inc1; if (p1 >= 1.0f) p1 -= 1.0f;
                            p2 += inc2; if (p2 >= 1.0f) p2 -= 1.0f;
                            p5 += inc5; if (p5 >= 1.0f) p5 -= 1.0f;
                            pO += incO; if (pO >= 1.0f) pO -= 1.0f;

                            const float strL = 0.54f * blepSawFast(p1, inc1, inv1) + 0.46f * fastTriUnit(p1);
                            const float strR = 0.54f * blepSawFast(p2, inc2, inv2) + 0.46f * fastTriUnit(p2);
                            const float srcM = 0.42f * (strL + strR)
                                             + hEnv * (0.20f * fastSinUnit(p5) + octPres * fastSinUnit(pO))
                                             + bRosin[i] * (rosinPres + 0.135f * brEnv);

                            bp += fB * (srcM - lp - 0.80f * bp);
                            lp += fB * bp;
                            sLp += sC * (0.34f * (strL - strR) - sLp);

                            const float envS = env * env * (3.0f - 2.0f * env);
                            const float wide = sLp * (0.45f + 0.55f * hEnv);
                            lastL = (lp + wide) * envS * pL;
                            lastR = (lp - wide) * envS * pR;
                            layL[i] += lastL;
                            layR[i] += lastR;
                        }
                    }
                    if (brEnv < 1e-6f) brEnv = 0.0f;
                    if (env < 1e-6f) env = 0.0f;
                    v.bowP1 = p1; v.bowP2 = p2; v.bowP5 = p5; v.bowPOct = pO;
                    v.bowLp = lp; v.bowBp = bp; v.bowSideLp = sLp;
                    v.envBow = env; v.bowHarmEnv = hEnv; v.bowBreathEnv = brEnv;
                    v.lastOutL += lastL * 0.56f;
                    v.lastOutR += lastR * 0.56f;
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env);
                }

                for (int i = 0; i < subN; ++i) {
                    const float l = layL[i], r = layR[i];
                    bDryL[i]  += l * 0.56f; bDryR[i]  += r * 0.56f;
                    bChL[i]   += l * 0.66f; bChR[i]   += r * 0.66f;
                    bEchoL[i] += l * 0.42f; bEchoR[i] += r * 0.42f;
                    bRevL[i]  += l * 0.90f; bRevR[i]  += r * 0.90f;
                }
            }

            // ---- LAYER 2: SubOrgan (Clean Mono-Centered Locked -12 Analog Sub + PolyBLEP Warm Saw) ----
            if (enSub && anyActive) {
                for (int i = 0; i < subN; ++i) { layL[i] = 0.0f; }

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], vel = v.velocity;

                    const float cutHz = std::clamp(
                        145.0f + 980.0f * vel * (0.20f + 0.80f * v.filterEnv) * (0.55f + 0.45f * slide),
                        105.0f, std::min(2200.0f, nyqClamp));
                    const float subC = fastOnePoleCoeff(cutHz * invSr);

                    const float subInc = (v.midiNote >= 48) ? (v.cachedInc * 0.5f) : v.cachedInc;
                    const float invSub = 1.0f / std::max(1e-6f, subInc);
                    const float inc2 = subInc * 2.0f;
                    const float inc3 = subInc * 3.0f;
                    const float highTame = std::clamp(1.0f - (static_cast<float>(v.midiNote) - 56.0f) / 28.0f, 0.25f, 1.0f);
                    const float gainMul = (0.30f + 0.70f * vel) * (0.55f + 0.45f * highTame) * 0.30f;
                    const bool rel = v.releasing;
                    const float envMul = rel ? (v.fastRel ? fastRelMul : subRel) : subDec;

                    float p1 = v.subP1, p2 = v.subP2, p3 = v.subP3;
                    float lp1 = v.subLp1, lp2 = v.subLp2;
                    float env = v.envSub, fEnv = v.filterEnv;
                    bool att = v.subAttack;
                    float lastS = 0.0f;

                    for (int i = 0; i < subN; ++i) {
                        if (!rel && att) {
                            env += subAtt;
                            if (env >= 1.0f) { env = 1.0f; att = false; }
                        } else {
                            env *= envMul;
                        }
                        fEnv *= filtDec;

                        p1 += subInc; if (p1 >= 1.0f) p1 -= 1.0f;
                        p2 += inc2;   if (p2 >= 1.0f) p2 -= 1.0f;
                        p3 += inc3;   if (p3 >= 1.0f) p3 -= 1.0f;

                        const float rawSaw = blepSawFast(p1, subInc, invSub);
                        lp1 += subC * (rawSaw - lp1);
                        lp2 += subC * (lp1 - lp2);
                        const float drawbar = (0.14f * fastSinUnit(p2) + 0.045f * fastSinUnit(p3)) * highTame;
                        const float envS = att ? (env * env * (3.0f - 2.0f * env)) : env;
                        lastS = (0.64f * fastSinUnit(p1) + 0.36f * lp2 + drawbar) * envS * gainMul;
                        layL[i] += lastS;
                    }
                    if (env < 1e-6f) env = 0.0f;
                    if (fEnv < 1e-6f) fEnv = 0.0f;
                    v.subP1 = p1; v.subP2 = p2; v.subP3 = p3;
                    v.subLp1 = lp1; v.subLp2 = lp2;
                    v.envSub = env; v.filterEnv = fEnv; v.subAttack = att;
                    v.lastOutL += lastS;
                    v.lastOutR += lastS;
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env);
                }

                for (int i = 0; i < subN; ++i) {
                    const float s = layL[i];
                    bDryL[i] += s; bDryR[i] += s;
                    bRevL[i] += s * 0.03f; bRevR[i] += s * 0.03f;
                }
            }

            // ---- LAYER 3: Vangelis (Blade Runner Yamaha CS-80 Detuned PolyBLEP Brass Swell) ----
            if (enVang && anyActive) {
                for (int i = 0; i < subN; ++i) { layL[i] = 0.0f; layR[i] = 0.0f; }

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active) continue;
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

                    const float vDrift = 0.0022f * driftScale * fastSinWrap2(driftPhase + v.driftOff);
                    const float vInc = v.cachedInc * (1.0f + vDrift);
                    const float inc1 = vInc * 0.9950f;
                    const float inc2 = vInc * 1.0050f;
                    const float inv1 = 1.0f / std::max(1e-6f, inc1);
                    const float inv2 = 1.0f / std::max(1e-6f, inc2);
                    const float incS = vInc * 0.5f;
                    const float gainMul = (0.34f + 0.66f * vel) * (0.72f + 0.36f * pres) * 0.35f;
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
                    float lastL = 0.0f, lastR = 0.0f;

                    if (!rel && env >= 0.9999f && brEnv >= 0.9999f) {
                        for (int i = 0; i < subN; ++i) {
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

                            lastL = (lp2 + sLp) * pL;
                            lastR = (lp2 - sLp) * pR;
                            layL[i] += lastL;
                            layR[i] += lastR;
                        }
                    } else {
                        for (int i = 0; i < subN; ++i) {
                            if (!rel) {
                                env = std::min(1.0f, env + vangAtt);
                                brEnv = std::min(1.0f, brEnv + vangBrAtt);
                            } else {
                                env *= relM;
                                brEnv *= relM;
                            }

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

                            lastL = (lp2 + sLp) * env * pL;
                            lastR = (lp2 - sLp) * env * pR;
                            layL[i] += lastL;
                            layR[i] += lastR;
                        }
                    }
                    if (env < 1e-6f) env = 0.0f;
                    v.vangP1 = p1; v.vangP2 = p2; v.vangSub = pS;
                    v.vangLp = lp; v.vangBp = bp; v.vangLp2 = lp2; v.vangSideLp = sLp;
                    v.envVang = env; v.vangBrassEnv = brEnv;
                    v.lastOutL += lastL * 0.72f;
                    v.lastOutR += lastR * 0.72f;
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env);
                }

                for (int i = 0; i < subN; ++i) {
                    const float l = layL[i], r = layR[i];
                    bDryL[i]  += l * 0.72f; bDryR[i]  += r * 0.72f;
                    bChL[i]   += l * 0.44f; bChR[i]   += r * 0.44f;
                    bEchoL[i] += l * 0.32f; bEchoR[i] += r * 0.32f;
                    bRevL[i]  += l * 0.62f; bRevR[i]  += r * 0.62f;
                }
            }

            // ---- LAYER 4: GlassChoir (Nordic Crystalline Glass Bells + Shared Stereo 3-Formant Angelic Choir) ----
            if (enGlass && anyActive) {
                for (int i = 0; i < subN; ++i) {
                    layL[i] = 0.0f; layR[i] = 0.0f;
                    glChoirL[i] = 0.0f; glChoirR[i] = 0.0f;
                }

                for (int a = 0; a < nActive; ++a) {
                    auto& v = voices[static_cast<size_t>(activeIdx[a])];
                    if (!v.active) continue;
                    const size_t cu = static_cast<size_t>(v.channel);
                    const float slide = chSlide[cu], vel = v.velocity;

                    v.choirVibPh += 4.65f * invSr * subDt;
                    if (v.choirVibPh >= 1.0f) v.choirVibPh -= 1.0f;
                    const float cVib = 0.0021f * std::clamp((v.noteAgeSec - 0.12f) * 3.5f, 0.0f, 1.0f);
                    const float cInc  = v.cachedInc * (1.0f + cVib * fastSinUnit(v.choirVibPh));
                    const float cInc2 = cInc * 1.0034f;
                    const float incH  = cInc * 2.000f;
                    const float incB  = cInc * 3.001f;
                    const float incC  = cInc * 4.000f;
                    const bool allow12 = (cInc < 0.12f);
                    const bool allow24 = (cInc < 0.09f);

                    const float haloRamp = std::clamp(v.noteAgeSec * 2.2f, 0.0f, 1.0f);
                    const float gainMul = (0.30f + 0.70f * vel) * (0.76f + 0.30f * slide) * 0.72f;
                    const float panR = 0.5f + 0.45f * v.pan;
                    const float panL = 1.0f - panR;
                    const float pL = (0.45f + 0.55f * panL) * gainMul;
                    const float pR = (0.45f + 0.55f * panR) * gainMul;
                    const float invPL = 0.12f * (1.0f - panL) * gainMul;
                    const float invPR = 0.12f * (1.0f - panR) * gainMul;
                    const bool rel = v.releasing;
                    const float envMul = rel ? (v.fastRel ? fastRelMul : glRel) : glDec;

                    float p1 = v.glP1, p2 = v.glP2, pH = v.glHalo, pB = v.glBell, pC = v.glCrys;
                    float env = v.envGlass, gEnv = v.glassEnv;
                    bool att = v.glassAttack;
                    float lastBellL = 0.0f, lastBellR = 0.0f;

                    for (int i = 0; i < subN; ++i) {
                        if (!rel && att) {
                            env += glAtt;
                            if (env >= 1.0f) { env = 1.0f; att = false; }
                        } else {
                            env *= envMul;
                        }
                        gEnv *= glHitDec;

                        p1 += cInc;  if (p1 >= 1.0f) p1 -= 1.0f;
                        p2 += cInc2; if (p2 >= 1.0f) p2 -= 1.0f;
                        pH += incH;  if (pH >= 1.0f) pH -= 1.0f;
                        pB += incB;  if (pB >= 1.0f) pB -= 1.0f;
                        pC += incC;  if (pC >= 1.0f) pC -= 1.0f;

                        const float sOct  = fastSinUnit(pH);
                        const float s12th = allow12 ? fastSinUnit(pB) : 0.0f;
                        const float s24th = allow24 ? fastSinUnit(pC) : 0.0f;

                        // Smooth angelic glottal choir excitation -> fed to shared stereo 3-formant bank!
                        const float glot = (0.46f * (2.0f * pH - 1.0f) * (1.0f - 0.35f * pH)
                                          + 0.34f * fastTriUnit(p2)
                                          + 0.16f * s12th
                                          + 0.072f * bPink[i]) * env;
                        glChoirL[i] += glot * pL;
                        glChoirR[i] += glot * pR;

                        // Pure Nordic crystalline glass harmonica + celestial +12/+24 halo!
                        const float bellT = (0.44f * s24th + 0.34f * s12th) * (0.24f + 0.76f * gEnv);
                        const float haloS = (0.44f * sOct + 0.28f * s24th) * haloRamp;
                        const float glass = (0.14f * fastSinUnit(p1) + 0.42f * bellT + 0.30f * haloS) * env;

                        lastBellL = glass * pL + bellT * env * invPL;
                        lastBellR = glass * pR + bellT * env * invPR;
                        layL[i] += lastBellL;
                        layR[i] += lastBellR;
                    }
                    if (env < 1e-6f) env = 0.0f;
                    if (gEnv < 1e-6f) gEnv = 0.0f;
                    v.glP1 = p1; v.glP2 = p2; v.glHalo = pH; v.glBell = pB; v.glCrys = pC;
                    v.envGlass = env; v.glassEnv = gEnv; v.glassAttack = att;
                    v.lastOutL += lastBellL * 0.56f;
                    v.lastOutR += lastBellR * 0.56f;
                    v.lastMaxEnv = std::max(v.lastMaxEnv, env);
                }

                // Shared Stereo 3-Formant Angelic Nordic Choir Bank ("oo" <-> "ah" + luminous F3 sheen!)
                // Mathematically exact LTI vocal tract resonance — 3x-9x faster than per-voice SVFs!
                const float breathDrift = 0.5f + 0.5f * fastSinUnit(choirBreathPhase);
                const float vowelMix = std::clamp(0.65f * avgSlide + 0.35f * breathDrift, 0.0f, 1.0f);
                const float f1Hz = std::clamp(350.0f + 290.0f * vowelMix, 240.0f, nyqClamp);
                const float f2Hz = std::clamp(1040.0f + 360.0f * vowelMix + 200.0f * avgPres, 700.0f, nyqClamp);
                const float f3Hz = std::clamp(2580.0f + 380.0f * vowelMix + 280.0f * avgVel, 1800.0f, nyqClamp);
                const float f1C = std::min(0.76f, 2.0f * fastSinUnit(0.5f * f1Hz * invSr));
                const float f2C = std::min(0.76f, 2.0f * fastSinUnit(0.5f * f2Hz * invSr));
                const float f3C = std::min(0.76f, 2.0f * fastSinUnit(0.5f * f3Hz * invSr));

                float l1L = glBusF1LpL, b1L = glBusF1BpL, l2L = glBusF2LpL, b2L = glBusF2BpL, l3L = glBusF3LpL, b3L = glBusF3BpL;
                float l1R = glBusF1LpR, b1R = glBusF1BpR, l2R = glBusF2LpR, b2R = glBusF2BpR, l3R = glBusF3LpR, b3R = glBusF3BpR;

                for (int i = 0; i < subN; ++i) {
                    const float gL = glChoirL[i], gR = glChoirR[i];
                    b1L += f1C * (gL - l1L - 0.25f * b1L);  l1L += f1C * b1L;
                    b2L += f2C * (gL - l2L - 0.21f * b2L);  l2L += f2C * b2L;
                    b3L += f3C * (gL - l3L - 0.185f * b3L); l3L += f3C * b3L;

                    b1R += f1C * (gR - l1R - 0.25f * b1R);  l1R += f1C * b1R;
                    b2R += f2C * (gR - l2R - 0.21f * b2R);  l2R += f2C * b2R;
                    b3R += f3C * (gR - l3R - 0.185f * b3R); l3R += f3C * b3R;

                    const float cL = 0.54f * (0.48f * b1L + 0.70f * b2L + 0.58f * b3L);
                    const float cR = 0.54f * (0.48f * b1R + 0.70f * b2R + 0.58f * b3R);
                    const float l = layL[i] + cL;
                    const float r = layR[i] + cR;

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
            const float outLevel = baseOutLevel * cachedVoiceNorm;

            // 3. Tight Register-Resident Master Stereo FX Loop (Chorus + SR/2 Echo + FDN + Full-48k Shimmer + EQ/Drive)
            float* dstL = outL + base;
            float* dstR = (outR != nullptr) ? (outR + base) : nullptr;
            const float fdnScale = 1.0f - 0.34f * shimFbWeight;
            const float shimInj  = 0.44f * shimFbWeight;
            const float echoSatGain = (1.0f + 0.45f * driveAmount) * (1.0f / 0.88f);

            for (int i = 0; i < subN; ++i) {
                // ---- Dimension Stereo Ensemble Chorus ----
                chorusLfo1 += chLfo1Inc; if (chorusLfo1 >= 1.0f) chorusLfo1 -= 1.0f;
                chorusLfo2 += chLfo2Inc; if (chorusLfo2 >= 1.0f) chorusLfo2 -= 1.0f;
                chorusBufL[static_cast<size_t>(chorusWrite)] = bChL[i];
                chorusBufR[static_cast<size_t>(chorusWrite)] = bChR[i];

                const float dL  = chorusBase1 + effChorusDepth * fastSinUnit(chorusLfo1);
                const float dR  = chorusBase2 + effChorusDepth * fastSinUnit(chorusLfo2);
                const float dL2 = chorusBase2 - 0.65f * effChorusDepth * fastCosUnit(chorusLfo1);
                const float dR2 = chorusBase1 + 0.65f * effChorusDepth * fastCosUnit(chorusLfo2);

                const float chOutL = chWetScale * (0.44f * readRing<kChorusBufSize>(chorusBufL, chorusWrite, dL)
                                                 + 0.22f * readRing<kChorusBufSize>(chorusBufR, chorusWrite, dL2));
                const float chOutR = chWetScale * (0.44f * readRing<kChorusBufSize>(chorusBufR, chorusWrite, dR)
                                                 + 0.22f * readRing<kChorusBufSize>(chorusBufL, chorusWrite, dR2));
                chorusWrite = (chorusWrite + 1) & kChorusBufMask;

                // ---- Warm 240/360 ms Stereo Dotted-Eighth Tape Ping-Pong Echo (SR/2) ----
                smoothedEchoFb += fbSmoothCoeff * (targetEchoFb - smoothedEchoFb);
                echoAccL += bEchoL[i];
                echoAccR += bEchoR[i];
                echoDecimToggle ^= 1;
                float echoOutL, echoOutR;
                if (echoDecimToggle == 0) {
                    const float inL = 0.5f * echoAccL;
                    const float inR = 0.5f * echoAccR;
                    echoAccL = 0.0f; echoAccR = 0.0f;

                    echoTapL += 0.004f * (targetTapL - echoTapL);
                    echoTapR += 0.004f * (targetTapR - echoTapR);
                    echoLfoPhase += echoLfoInc; if (echoLfoPhase >= 1.0f) echoLfoPhase -= 1.0f;
                    const float mod = echoModDepth * (0.55f + 0.75f * driveAmount) * fastSinUnit(echoLfoPhase);

                    const float rawTapL = readRing<kEchoBufSize>(echoBufL, echoWrite, std::clamp(echoTapL + mod, 16.0f, static_cast<float>(kEchoBufSize - 32)));
                    const float rawTapR = readRing<kEchoBufSize>(echoBufR, echoWrite, std::clamp(echoTapR - mod, 16.0f, static_cast<float>(kEchoBufSize - 32)));

                    echoLpL += echoLpCoeff * (rawTapL - echoLpL);
                    echoHpL += echoHpCoeff * (echoLpL - echoHpL);
                    const float filtL = echoLpL - echoHpL;

                    echoLpR += echoLpCoeff * (rawTapR - echoLpR);
                    echoHpR += echoHpCoeff * (echoLpR - echoHpR);
                    const float filtR = echoLpR - echoHpR;

                    float wL = 0.88f * fastSoftSat((inL + smoothedEchoFb * (0.28f * filtL + 0.72f * filtR)) * echoSatGain);
                    float wR = 0.88f * fastSoftSat((inR + smoothedEchoFb * (0.72f * filtL + 0.28f * filtR)) * echoSatGain);
                    if (std::abs(wL) < 1e-12f) wL = 0.0f;
                    if (std::abs(wR) < 1e-12f) wR = 0.0f;

                    echoBufL[static_cast<size_t>(echoWrite)] = wL;
                    echoBufR[static_cast<size_t>(echoWrite)] = wR;
                    echoWrite = (echoWrite + 1) & kEchoBufMask;

                    echoPrevOutL = echoCurOutL; echoPrevOutR = echoCurOutR;
                    echoCurOutL = filtL; echoCurOutR = filtR;
                    const float ee = filtL * filtL + filtR * filtR + wL * wL + wR * wR;
                    echoEnergy = 0.9980f * echoEnergy + 0.0020f * ee;
                    if (echoEnergy < 1e-12f) echoEnergy = 0.0f;

                    echoOutL = filtL; echoOutR = filtR;
                } else {
                    echoOutL = 0.5f * (echoPrevOutL + echoCurOutL);
                    echoOutR = 0.5f * (echoPrevOutR + echoCurOutR);
                }

                // ---- High-Passed 4-Tap Modulated Hadamard FDN + Full-Rate (+12/+24) Stereo Silk Shimmer ----
                smoothedFb += fbSmoothCoeff * (targetFb - smoothedFb);
                const float rInRawL = bRevL[i] + 0.24f * echoWet * echoOutL;
                const float rInRawR = bRevR[i] + 0.24f * echoWet * echoOutR;
                revSendHpL += revSendHpCoeff * (rInRawL - revSendHpL);
                revSendHpR += revSendHpCoeff * (rInRawR - revSendHpR);
                const float rInL = rInRawL - revSendHpL;
                const float rInR = rInRawR - revSendHpR;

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
                    const float sInL = 0.58f * d[0] + 0.48f * d[2] + 0.50f * rInL
                                     + shimCascadeFb * (0.35f * shimSilkPrevL + 0.65f * shimSilkPrevR);
                    const float sInR = 0.58f * d[1] + 0.48f * d[3] + 0.50f * rInR
                                     + shimCascadeFb * (0.65f * shimSilkPrevL + 0.35f * shimSilkPrevR);
                    shimmerBufL[static_cast<size_t>(shimmerWrite)] = sInL;
                    shimmerBufR[static_cast<size_t>(shimmerWrite)] = sInR;

                    shimPhaseL += shimPhIncL; if (shimPhaseL >= 1.0f) shimPhaseL -= 1.0f;
                    shimPhaseR += shimPhIncR; if (shimPhaseR >= 1.0f) shimPhaseR -= 1.0f;
                    shim2Phase += shim2PhInc; if (shim2Phase >= 1.0f) shim2Phase -= 1.0f;

                    const float oct1L = readHannPitch(shimmerBufL, shimmerWrite, shimPhaseL, shimGrainL);
                    const float oct1R = readHannPitch(shimmerBufR, shimmerWrite, shimPhaseR, shimGrainR);
                    const float oct2A = readHannPitch(shimmerBufL, shimmerWrite, shim2Phase, shimGrainL * 0.80f);
                    shimmerWrite = (shimmerWrite + 1) & kShimmerBufMask;

                    const float rawShimL = oct1L + shimOct2Blend * oct2A;
                    const float rawShimR = oct1R + shimOct2Blend * (0.65f * oct2A + 0.35f * oct1L);

                    shimHpL += shimHpCoeff * (rawShimL - shimHpL);
                    shimLp1L += shimLpCoeff * ((rawShimL - shimHpL) - shimLp1L);
                    shimLp2L += effShimPostLp * (shimLp1L - shimLp2L);

                    shimHpR += shimHpCoeff * (rawShimR - shimHpR);
                    shimLp1R += shimLpCoeff * ((rawShimR - shimHpR) - shimLp1R);
                    shimLp2R += effShimPostLp * (shimLp1R - shimLp2R);

                    shimSilkPrevL = 0.82f * fastSoftSat(shimLp1L * (1.0f / 0.82f));
                    shimSilkPrevR = 0.82f * fastSoftSat(shimLp1R * (1.0f / 0.82f));
                    shimSilkL     = 0.85f * fastSoftSat(shimLp2L * (1.0f / 0.85f));
                    shimSilkR     = 0.85f * fastSoftSat(shimLp2R * (1.0f / 0.85f));

                    shimEnergy = 0.9985f * shimEnergy + 0.0015f * (shimSilkL * shimSilkL + shimSilkR * shimSilkR);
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
                revEnergy = 0.9990f * revEnergy + 0.0010f * eAcc;

                const float wetL = wetMixScale * (0.76f * d[0] + 0.52f * d[2] + 0.20f * d[1])
                                 + shimDirectGain * (0.84f * shimSilkL + 0.26f * shimSilkR);
                const float wetR = wetMixScale * (0.76f * d[1] + 0.52f * d[3] + 0.20f * d[0])
                                 + shimDirectGain * (0.84f * shimSilkR + 0.26f * shimSilkL);

                float sigL = (bDryL[i] + chOutL + echoWet * echoOutL + wetL) * outLevel;
                float sigR = (bDryR[i] + chOutR + echoWet * echoOutR + wetR) * outLevel;

                // Gentle studio-console 250 Hz mud-taming bell EQ
                {
                    const float hpL = sigL - mudLpL - 0.92f * mudBpL;
                    mudBpL += mudF * hpL; mudLpL += mudF * mudBpL;
                    sigL -= mudCutAmt * mudBpL;

                    const float hpR = sigR - mudLpR - 0.92f * mudBpR;
                    mudBpR += mudF * hpR; mudLpR += mudF * mudBpR;
                    sigR -= mudCutAmt * mudBpR;
                }

                // Macro 3: Real Cytomic ZDF 2-pole Resonant Stereo Lowpass SVF (120 Hz .. 18 kHz, Q 0.71..5.2)
                if (applyMasterLp) {
                    const float v3L = sigL - masterLp2L;
                    const float v1L = svfA1 * masterLp1L + svfA2 * v3L;
                    const float v2L = masterLp2L + svfA2 * masterLp1L + svfA3 * v3L;
                    masterLp1L = 2.0f * v1L - masterLp1L;
                    masterLp2L = 2.0f * v2L - masterLp2L;
                    sigL = v2L * svfResComp;

                    const float v3R = sigR - masterLp2R;
                    const float v1R = svfA1 * masterLp1R + svfA2 * v3R;
                    const float v2R = masterLp2R + svfA2 * masterLp1R + svfA3 * v3R;
                    masterLp1R = 2.0f * v1R - masterLp1R;
                    masterLp2R = 2.0f * v2R - masterLp2R;
                    sigR = v2R * svfResComp;
                }

                // Macro 4: Real 2-Axis Analog Saturation (Y = drive gain, X = warm asymmetric tube vs crisp symmetric crunch)
                if (driveAmount > 0.001f) {
                    const float pL = sigL * masterDrive;
                    const float pR = sigR * masterDrive;
                    const float sL = fastSoftSat(pL + masterAsym * pL * pL) * masterDriveComp;
                    const float sR = fastSoftSat(pR + masterAsym * pR * pR) * masterDriveComp;
                    masterDcL += 0.0012f * (sL - masterDcL);
                    masterDcR += 0.0012f * (sR - masterDcR);
                    sigL = 0.89f * fastSoftSat((sL - masterDcL) * (1.0f / 0.89f));
                    sigR = 0.89f * fastSoftSat((sR - masterDcR) * (1.0f / 0.89f));
                } else {
                    sigL = 0.89f * fastSoftSat(sigL * (1.0f / 0.89f));
                    sigR = 0.89f * fastSoftSat(sigR * (1.0f / 0.89f));
                }

                dstL[i] += sigL;
                if (dstR != nullptr) {
                    dstR[i] += sigR;
                }
            }

            // Flush any tiny tail denormals once per 64-sample micro-block (zero per-sample branch!)
            if (revEnergy < 1e-12f) revEnergy = 0.0f;
            if (shimEnergy < 1e-12f) shimEnergy = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const size_t cu = static_cast<size_t>(c);
                if (std::abs(revLp[cu]) < 1e-12f) revLp[cu] = 0.0f;
                if (std::abs(revHp[cu]) < 1e-12f) revHp[cu] = 0.0f;
            }
            if (std::abs(shimLp1L) < 1e-12f) shimLp1L = 0.0f;
            if (std::abs(shimLp2L) < 1e-12f) shimLp2L = 0.0f;
            if (std::abs(shimLp1R) < 1e-12f) shimLp1R = 0.0f;
            if (std::abs(shimLp2R) < 1e-12f) shimLp2R = 0.0f;
            if (std::abs(shimSilkPrevL) < 1e-12f) shimSilkPrevL = 0.0f;
            if (std::abs(shimSilkPrevR) < 1e-12f) shimSilkPrevR = 0.0f;
            if (std::abs(mudLpL) < 1e-12f) mudLpL = 0.0f;
            if (std::abs(mudLpR) < 1e-12f) mudLpR = 0.0f;
            if (std::abs(masterLp2L) < 1e-12f) masterLp2L = 0.0f;
            if (std::abs(masterLp2R) < 1e-12f) masterLp2R = 0.0f;
            if (std::abs(masterDcL) < 1e-12f) masterDcL = 0.0f;
            if (std::abs(masterDcR) < 1e-12f) masterDcR = 0.0f;
        }
    }

private:
    // 100% branchless warm sine approximation on u in [0, 1) (< -58 dB max error, 4 cycles!)
    static inline float fastSinUnit(float u) {
        const float x = u - 0.5f;
        const float s = -16.0f * x * (0.5f - std::abs(x));
        return s * (0.775f + 0.225f * std::abs(s));
    }
    // 100% branchless phase wrap for signed phases in [-4, +1000]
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
    // C1-continuous, strictly bounded [-1, 1], unity linear gain at 0, ZERO divisions!
    static inline float fastSoftSat(float x) {
        const float xc = std::clamp(x, -1.5f, 1.5f);
        return xc - (4.0f / 27.0f) * xc * xc * xc;
    }
    static inline float fastOnePoleCoeff(float fNorm) {
        const float w = 6.283185307179586f * fNorm;
        return std::clamp(w / (1.0f + w), 0.01f, 0.88f);
    }
    template <int N>
    static inline float readRing(const std::array<float, N>& buf, int writePos, float delaySmp) {
        // Guaranteed positive without branch (since 0 <= delaySmp < N)!
        const float rp = static_cast<float>(writePos + N) - delaySmp;
        const int i0 = static_cast<int>(rp);
        const float frac = rp - static_cast<float>(i0);
        constexpr int mask = N - 1;
        const int m0 = i0 & mask;
        const int m1 = (m0 + 1) & mask;
        return buf[static_cast<size_t>(m0)] + frac * (buf[static_cast<size_t>(m1)] - buf[static_cast<size_t>(m0)]);
    }
    static inline float readHannPitch(const std::array<float, 8192>& buf, int writePos, float ph, float gLen) {
        const float phB = (ph >= 0.5f) ? (ph - 0.5f) : (ph + 0.5f);
        const float sA = readRing<8192>(buf, writePos, 4.0f + (1.0f - ph)  * gLen);
        const float sB = readRing<8192>(buf, writePos, 4.0f + (1.0f - phB) * gLen);
        const float wA = 0.5f - 0.5f * fastCosUnit(ph);
        return wA * sA + (1.0f - wA) * sB;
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

    static constexpr int kMaxRevTap      = 4096;
    static constexpr int kRevBufMask     = kMaxRevTap - 1;
    static constexpr int kChorusBufSize  = 1024;
    static constexpr int kChorusBufMask  = kChorusBufSize - 1;
    static constexpr int kShimmerBufSize = 8192;  // Full-rate 48 kHz -> 170 ms max, zero aliasing!
    static constexpr int kShimmerBufMask = kShimmerBufSize - 1;
    static constexpr int kEchoBufSize    = 16384; // SR/2 -> 682 ms max @ 48 kHz
    static constexpr int kEchoBufMask    = kEchoBufSize - 1;

    struct Voice {
        bool active{false};
        bool releasing{false};
        bool fastRel{false};
        bool ctrlDirty{true};
        bool mkAttack{true};
        bool subAttack{true};
        bool glassAttack{true};
        int channel{1};
        int midiNote{60};
        float velocity{0.8f};
        float pan{0.0f};
        float smoothBend{0.0f};
        float noteAgeSec{0.0f};
        float driftOff{0.0f};
        float cachedFreq{261.63f};
        float cachedInc{0.0f};

        float lastOutL{0.0f}, lastOutR{0.0f};
        float lastMaxEnv{0.0f};

        // Layer 0: MkgeeTape
        float mkP1{0.0f}, mkP2{0.0f}, mkP3{0.0f}, mkP4{0.0f}, mkLp{0.0f}, mkWowOff{0.0f};
        // Layer 1: SigurBow
        float bowP1{0.0f}, bowP2{0.0f}, bowP5{0.0f}, bowPOct{0.0f};
        float bowLp{0.0f}, bowBp{0.0f}, bowSideLp{0.0f};
        float bowVibPh{0.0f}, bowBreathEnv{0.0f}, bowHarmEnv{0.0f};
        // Layer 2: SubOrgan
        float subP1{0.0f}, subP2{0.0f}, subP3{0.0f}, subLp1{0.0f}, subLp2{0.0f};
        // Layer 3: Vangelis
        float vangP1{0.0f}, vangP2{0.0f}, vangSub{0.0f};
        float vangLp{0.0f}, vangBp{0.0f}, vangLp2{0.0f}, vangSideLp{0.0f};
        // Layer 4: GlassChoir
        float glP1{0.0f}, glP2{0.0f}, glBell{0.0f}, glHalo{0.0f}, glCrys{0.0f}, choirVibPh{0.0f};

        // Envelopes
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
        for (int i = 0; i < MAX_SYNTH_VOICES; ++i) {
            const auto& v = voices[static_cast<size_t>(i)];
            if (v.lastMaxEnv < bestEnv - 0.05f || (std::abs(v.lastMaxEnv - bestEnv) <= 0.05f && v.birthOrder < oldest)) {
                bestEnv = v.lastMaxEnv;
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
    float masterMix{1.0f};
    float masterGain{1.0f};

    // Precomputed envelope constants
    float mkAtt{0.007f}, mkDec{0.9999f}, mkRel{0.9999f}, tineDec{0.9998f}, pluckDec{0.9994f}, mkHpCoeff{0.030f}, mkAirCoeff{0.19f};
    float bowAttBase{0.0002f}, bowHarmAtt{0.00008f}, bowRel{0.9999f}, bowBrDec{0.9999f};
    float subAtt{0.004f}, subDec{0.9999f}, subRel{0.9998f}, filtDec{0.9999f};
    float vangAtt{0.0014f}, vangRel{0.9999f}, vangBrAtt{0.00038f};
    float glAtt{0.0021f}, glDec{0.9999f}, glRel{0.9999f}, glHitDec{0.9999f};
    float fastRelMul{0.9987f}, fbSmoothCoeff{0.00038f};

    float masterToneCoeff{0.72f};
    float svfA1{0.5f}, svfA2{0.25f}, svfA3{0.125f}, svfResComp{1.0f};
    float masterLp1L{0.0f}, masterLp2L{0.0f};
    float masterLp1R{0.0f}, masterLp2R{0.0f};
    float masterDcL{0.0f}, masterDcR{0.0f};

    float mudF{0.0327f}, rosinF{0.294f};
    float mudLpL{0.0f}, mudBpL{0.0f}, mudLpR{0.0f}, mudBpR{0.0f};
    float rosinLp{0.0f}, rosinBp{0.0f};

    // Shared layer LTI filter states (MkgeeTape clarity HP/air/DC & GlassChoir 3-formant stereo vocal tract)
    float mkBusHpL{0.0f}, mkBusHpR{0.0f}, mkBusAirL{0.0f}, mkBusAirR{0.0f}, mkBusDcL{0.0f}, mkBusDcR{0.0f};
    float glBusF1LpL{0.0f}, glBusF1BpL{0.0f}, glBusF2LpL{0.0f}, glBusF2BpL{0.0f}, glBusF3LpL{0.0f}, glBusF3BpL{0.0f};
    float glBusF1LpR{0.0f}, glBusF1BpR{0.0f}, glBusF2LpR{0.0f}, glBusF2BpR{0.0f}, glBusF3LpR{0.0f}, glBusF3BpR{0.0f};
    float choirBreathPhase{0.0f};

    float stealFadeL{0.0f}, stealFadeR{0.0f};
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

    uint64_t ageCounter{0};
    uint32_t noiseSeed{0x2468ACE1u};
    float pinkB0{0.0f}, pinkB1{0.0f}, pinkB2{0.0f};

    std::array<Voice, MAX_SYNTH_VOICES> voices{};
    std::array<float, 17> chBendSemis{};
    std::array<float, 17> chSlide{};
    std::array<float, 17> chPressure{};

    std::array<float, kChorusBufSize> chorusBufL{};
    std::array<float, kChorusBufSize> chorusBufR{};

    // 4-Tap Modulated Hadamard FDN Space
    std::array<std::array<float, kMaxRevTap>, 4> revBuf{};
    std::array<int, 4> revLen{1699, 2293, 2909, 3671};
    std::array<int, 4> revWrite{0, 0, 0, 0};
    std::array<float, 4> revLp{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> revHp{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> revModPhase{0.0f, 0.23f, 0.46f, 0.69f};
    float revSendHpL{0.0f}, revSendHpR{0.0f};
    float revSendHpCoeff{0.024f};
    float revLoopHpCoeff{0.022f};
    float smoothedFb{0.50f};
    float revEnergy{0.0f};

    // Full-Rate Stereo Dual-Head Hann-Windowed (+12/+24) Silk Shimmer Engine
    std::array<float, kShimmerBufSize> shimmerBufL{};
    std::array<float, kShimmerBufSize> shimmerBufR{};
    int shimmerWrite{0};
    float shimPhaseL{0.0f}, shimPhaseR{0.37f}, shim2Phase{0.21f};
    float shimGrainL{2976.0f}, shimGrainR{3504.0f};
    float shimLp1L{0.0f}, shimLp2L{0.0f}, shimHpL{0.0f};
    float shimLp1R{0.0f}, shimLp2R{0.0f}, shimHpR{0.0f};
    float shimSilkPrevL{0.0f}, shimSilkPrevR{0.0f};
    float shimLpCoeff{0.49f}, shimPostLpCoeff{0.45f}, shimHpCoeff{0.061f};
    float shimEnergy{0.0f};

    // 2x-Decimated Stereo Dotted-Eighth Tape Ping-Pong Echo (240 ms / 360 ms)
    std::array<float, kEchoBufSize> echoBufL{};
    std::array<float, kEchoBufSize> echoBufR{};
    int echoWrite{0};
    int echoDecimToggle{0};
    float echoTapL{5760.0f}, echoTapR{8640.0f}, echoModDepth{9.0f};
    float echoAccL{0.0f}, echoAccR{0.0f};
    float echoPrevOutL{0.0f}, echoPrevOutR{0.0f};
    float echoCurOutL{0.0f}, echoCurOutR{0.0f};
    float echoLpL{0.0f}, echoLpR{0.0f}, echoHpL{0.0f}, echoHpR{0.0f};
    float echoLpCoeff{0.49f}, echoHpCoeff{0.05f};
    float echoLfoPhase{0.0f};
    float smoothedEchoFb{0.28f};
    float echoEnergy{0.0f};
};

}  // namespace fretmidi
