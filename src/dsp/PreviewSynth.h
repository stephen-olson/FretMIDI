#pragma once

#include "MidiStateMachine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

/**
 * Zero-allocation, hard real-time safe, stereo 12-voice MPE Multi-Layer Studio Synth.
 *
 * Supports layering ANY combination of 5 lush instruments simultaneously via `setPatchMask(mask)`:
 *   - Bit 0 (1):  Warm Rhodes  (classic FM bell tine + stereo auto-pan tremolo)
 *   - Bit 1 (2):  Lush Pad     (3-osc warm detuned analog pad + MPE pressure/slide filter)
 *   - Bit 2 (4):  Sub Bass     (deep octave-down analog saw + sine foundation)
 *   - Bit 3 (8):  Vangelis     (Blade Runner Yamaha CS-80 detuned resonant brass swell + shimmer space)
 *   - Bit 4 (16): Ethereal Cat (celestial musical feline "m-ee-aa-oo-w" triple-formant choir + octave halo + shimmer reverb!)
 *
 * Backwards-compatible `setPatch(Patch)` sets a single layer (or Off = 0) so existing VST3/unit tests
 * stay 100% compatible. Zero heap allocations on the audio thread!
 */
class PreviewSynth {
public:
    enum class Patch : int {
        Off = 0,
        WarmRhodes = 1,
        LushPad = 2,
        SubBass = 3,
        Vangelis = 4,
        EtherealCat = 5,
    };

    static constexpr uint32_t MaskNone        = 0u;
    static constexpr uint32_t MaskRhodes      = 1u << 0;
    static constexpr uint32_t MaskLushPad     = 1u << 1;
    static constexpr uint32_t MaskSubBass     = 1u << 2;
    static constexpr uint32_t MaskVangelis    = 1u << 3;
    static constexpr uint32_t MaskEtherealCat = 1u << 4;
    static constexpr uint32_t MaskAll         = MaskRhodes | MaskLushPad | MaskSubBass | MaskVangelis | MaskEtherealCat;

    static constexpr int MAX_SYNTH_VOICES = 24;

    void prepare(double sampleRate) {
        sr = std::max(8000.0, sampleRate);
        invSr = 1.0f / static_cast<float>(sr);
        const float srRatio = static_cast<float>(sr / 48000.0);
        revLen[0] = std::clamp(static_cast<int>(1697.0f * srRatio), 256, kMaxRevTap - 1);
        revLen[1] = std::clamp(static_cast<int>(2287.0f * srRatio), 256, kMaxRevTap - 1);
        revLen[2] = std::clamp(static_cast<int>(2909.0f * srRatio), 256, kMaxRevTap - 1);
        revLen[3] = std::clamp(static_cast<int>(3671.0f * srRatio), 256, kMaxRevTap - 1);
        reset();
    }

    void reset() {
        for (auto& v : voices) v = Voice{};
        chBendSemis.fill(0.0f);
        chSlide.fill(0.5f);
        chPressure.fill(0.0f);
        tremPhase = 0.0f;
        driftPhase = 0.0f;
        ageCounter = 0;
        noiseSeed = 0x12345678u;
        for (int c = 0; c < 4; ++c) {
            revBuf[static_cast<size_t>(c)].fill(0.0f);
            revPos[static_cast<size_t>(c)] = 0;
            revLp[static_cast<size_t>(c)] = 0.0f;
        }
        revEnergy = 0.0f;
    }

    /** Select a single synth layer (backwards-compatible with v10/v11). */
    void setPatch(Patch p) {
        uint32_t newMask = MaskNone;
        switch (p) {
            case Patch::WarmRhodes:  newMask = MaskRhodes; break;
            case Patch::LushPad:     newMask = MaskLushPad; break;
            case Patch::SubBass:     newMask = MaskSubBass; break;
            case Patch::Vangelis:    newMask = MaskVangelis; break;
            case Patch::EtherealCat: newMask = MaskEtherealCat; break;
            case Patch::Off:
            default:                 newMask = MaskNone; break;
        }
        setPatchMask(newMask);
    }

    /** Enable ANY combination of synths simultaneously via bitmask (MaskVangelis | MaskEtherealCat ...). */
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
        if (patchMask & MaskRhodes) return Patch::WarmRhodes;
        if (patchMask & MaskLushPad) return Patch::LushPad;
        if (patchMask & MaskSubBass) return Patch::SubBass;
        if (patchMask & MaskVangelis) return Patch::Vangelis;
        if (patchMask & MaskEtherealCat) return Patch::EtherealCat;
        return Patch::Off;
    }

    void setPitchBendRange(int semitones) {
        bendRangeSemis = static_cast<float>(std::clamp(semitones, 1, 96));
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
                    }
                }
                int slot = findSlot();
                auto& v = voices[static_cast<size_t>(slot)];
                v = Voice{};
                v.active = true;
                v.releasing = false;
                v.channel = ch;
                v.midiNote = ev.note;
                v.velocity = std::clamp(static_cast<float>(ev.value) / 127.0f, 0.08f, 1.0f);
                v.birthOrder = ++ageCounter;
                v.pan = std::clamp((static_cast<float>(ev.note) - 56.0f) / 28.0f, -0.55f, 0.55f);
                v.tineEnv = 1.0f;
                v.filterEnv = 1.0f;
                v.catBreathEnv = 1.0f;
                v.catVibratoPhase = static_cast<float>((ageCounter * 37u) % 100u) * 0.06283185f;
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

    /** Mix stereo multi-layer audition synth output cleanly into outL / outR (zero allocations!). */
    void renderAndAdd(float* outL, float* outR, int numSamples) {
        if (patchMask == MaskNone || numSamples <= 0) return;

        bool anyActive = false;
        for (const auto& v : voices) {
            if (v.active) { anyActive = true; break; }
        }
        if (!anyActive && revEnergy < 1e-6f) return;

        const bool enRhodes = (patchMask & MaskRhodes) != 0u;
        const bool enPad    = (patchMask & MaskLushPad) != 0u;
        const bool enBass   = (patchMask & MaskSubBass) != 0u;
        const bool enVang   = (patchMask & MaskVangelis) != 0u;
        const bool enCat    = (patchMask & MaskEtherealCat) != 0u;

        int nLayers = (enRhodes ? 1 : 0) + (enPad ? 1 : 0) + (enBass ? 1 : 0) + (enVang ? 1 : 0) + (enCat ? 1 : 0);
        if (nLayers <= 0) return;
        const float layerNorm = 1.0f / std::sqrt(static_cast<float>(nLayers));

        constexpr float kTwoPi = 6.283185307179586f;
        const float tremInc  = 3.8f * invSr;
        const float driftInc = 0.42f * invSr;

        // Ultra-fast warm sine approximation over normalized phase [0, 1): < -58 dB max error, 25x faster than libm sinf!
        auto fastSin01 = [](float ph01) -> float {
            const float u = ph01 - std::floor(ph01);
            const float s = (u < 0.5f) ? (16.0f * u * (0.5f - u)) : (-16.0f * (u - 0.5f) * (1.0f - u));
            return s * (0.775f + 0.225f * std::abs(s));
        };

        const float rhAtt  = 1.0f / (0.0025f * static_cast<float>(sr));
        const float rhDec  = std::exp(-invSr / 1.45f);
        const float rhRel  = std::exp(-invSr / 0.14f);
        const float tineDec = std::exp(-invSr / 0.085f);

        const float padAtt = 1.0f / (0.016f * static_cast<float>(sr));
        const float padRel = std::exp(-invSr / 0.30f);

        const float bassAtt = 1.0f / (0.003f * static_cast<float>(sr));
        const float bassDec = std::exp(-invSr / 1.80f);
        const float bassRel = std::exp(-invSr / 0.09f);
        const float filtDec = std::exp(-invSr / 0.16f);

        const float vangAtt = 1.0f / (0.012f * static_cast<float>(sr));
        const float vangRel = std::exp(-invSr / 0.32f);
        const float vangBrAtt = 1.0f / (0.048f * static_cast<float>(sr));

        const float catAtt  = 1.0f / (0.008f * static_cast<float>(sr));
        const float catDec  = std::exp(-invSr / 1.65f);
        const float catRel  = std::exp(-invSr / 0.30f);
        const float catBreathDec = std::exp(-invSr / 0.055f);

        const float revFb = anyActive ? 0.72f : 0.56f;

        auto softSaw = [](float ph) {
            const float s = 2.0f * ph - 1.0f;
            const float tri = 1.0f - 4.0f * std::abs(ph - 0.5f);
            return 0.58f * s + 0.42f * tri;
        };

        auto fastSinRad = [&](float rad) -> float {
            return fastSin01(rad * 0.15915494309f);
        };

        for (int i = 0; i < numSamples; ++i) {
            tremPhase += tremInc;
            if (tremPhase >= 1.0f) tremPhase -= 1.0f;
            const float sTrem = fastSin01(tremPhase);
            const float tremL = 0.88f + 0.12f * sTrem;
            const float tremR = 0.88f - 0.12f * sTrem;

            driftPhase += driftInc;
            if (driftPhase >= 1.0f) driftPhase -= 1.0f;
            const float analogDrift = 0.0022f * fastSin01(driftPhase);

            // Recompute expensive std::pow/std::exp/std::sin pitch & filter coeffs every 16 samples (0.33 ms @ 48 kHz!)
            const bool ctrlTick = ((i & 15) == 0);

            float sumL = 0.0f;
            float sumR = 0.0f;
            float revSendL = 0.0f;
            float revSendR = 0.0f;

            for (auto& v : voices) {
                if (!v.active) continue;

                const size_t cu = static_cast<size_t>(v.channel);
                const float bend  = chBendSemis[cu];
                const float slide = chSlide[cu];
                const float pres  = chPressure[cu];

                if (ctrlTick || v.ctrlDirty) {
                    v.ctrlDirty = false;
                    v.smoothBend += 0.32f * (bend - v.smoothBend);
                    const float midiF = static_cast<float>(v.midiNote) + v.smoothBend;
                    const float freq = 440.0f * std::pow(2.0f, (midiF - 69.0f) / 12.0f);
                    v.cachedInc = freq * invSr;
                    if (enPad) {
                        const float cutoffHz = std::clamp(
                            380.0f + 2200.0f * (0.35f * v.velocity + 0.45f * slide + 0.55f * pres),
                            240.0f, 5200.0f);
                        v.cachedPadCoeff = std::clamp(1.0f - std::exp(-kTwoPi * cutoffHz * invSr), 0.01f, 0.65f);
                    }
                    if (enBass) {
                        const float cutoffHz = std::clamp(
                            180.0f + 1600.0f * v.velocity * (0.20f + 0.80f * v.filterEnv) * (0.5f + 0.5f * slide),
                            120.0f, 3600.0f);
                        v.cachedBassCoeff = std::clamp(1.0f - std::exp(-kTwoPi * cutoffHz * invSr), 0.01f, 0.65f);
                    }
                    if (enVang) {
                        const float brassShape = std::min(1.0f, 0.25f * v.velocity + v.vangBrassEnv * (0.55f + 0.45f * std::exp(-v.noteAgeSec * 1.4f)));
                        v.cachedBrassShape = brassShape;
                        const float cutoffHz = std::clamp(
                            260.0f + 3100.0f * brassShape * (0.45f + 0.55f * v.velocity) + 1400.0f * pres + 750.0f * slide,
                            220.0f, 6400.0f);
                        v.cachedVangF = std::min(0.75f, 2.0f * std::sin(3.14159265f * cutoffHz * invSr));
                    }
                    if (enCat) {
                        const float t = v.noteAgeSec;
                        const float catBaseMidi = (midiF < 52.0f) ? (midiF + 12.0f) : midiF;
                        const float rise = 1.0f - std::exp(-t / 0.022f);
                        const float peakBump = std::exp(-((t - 0.085f) * (t - 0.085f)) / 0.0045f);
                        const float relDroop = v.releasing ? (-0.28f * (1.0f - v.envCat)) : 0.0f;
                        v.catVibratoPhase += 5.1f * invSr * 16.0f;
                        if (v.catVibratoPhase >= 1.0f) v.catVibratoPhase -= 1.0f;
                        const float vibDepth = 0.13f * std::clamp((t - 0.08f) * 4.5f, 0.0f, 1.0f);
                        const float catSemiOffset = -0.85f * (1.0f - rise) + 0.28f * peakBump + relDroop + vibDepth * fastSin01(v.catVibratoPhase);
                        const float catFreq = 440.0f * std::pow(2.0f, (catBaseMidi + catSemiOffset - 69.0f) / 12.0f);
                        v.cachedCatInc = catFreq * invSr;
                        const float u = std::clamp(t / 0.24f, 0.0f, 1.0f);
                        float f1 = 480.0f, f2 = 1600.0f, f3 = 3000.0f;
                        if (u < 0.22f) {
                            const float k = u / 0.22f;
                            f1 = 340.0f + 190.0f * k;
                            f2 = 1150.0f + 1250.0f * k;
                            f3 = 2650.0f + 650.0f * k;
                        } else if (u < 0.58f) {
                            const float k = (u - 0.22f) / 0.36f;
                            f1 = 530.0f + 330.0f * k;
                            f2 = 2400.0f - 780.0f * k;
                            f3 = 3300.0f - 300.0f * k;
                        } else {
                            const float k = (u - 0.58f) / 0.42f;
                            f1 = 860.0f - 420.0f * k;
                            f2 = 1620.0f - 720.0f * k;
                            f3 = 3000.0f - 500.0f * k;
                        }
                        const float pScale = std::clamp(0.86f + 0.00055f * (catFreq - 260.0f), 0.82f, 1.28f);
                        const float nyqClamp = static_cast<float>(sr) * 0.36f;
                        v.cachedCatF1 = std::min(0.82f, 2.0f * std::sin(3.14159265f * std::clamp(f1 * pScale, 120.0f, nyqClamp) * invSr));
                        v.cachedCatF2 = std::min(0.82f, 2.0f * std::sin(3.14159265f * std::clamp(f2 * pScale, 120.0f, nyqClamp) * invSr));
                        v.cachedCatF3 = std::min(0.82f, 2.0f * std::sin(3.14159265f * std::clamp(f3 * pScale, 120.0f, nyqClamp) * invSr));
                    }
                }
                const float inc = v.cachedInc;
                v.noteAgeSec += invSr;

                float maxEnv = 0.0f;
                if (enRhodes) {
                    if (!v.releasing) {
                        if (v.rhAttack) { v.envRh += rhAtt; if (v.envRh >= 1.0f) { v.envRh = 1.0f; v.rhAttack = false; } }
                        else v.envRh *= rhDec;
                    } else v.envRh *= rhRel;
                    maxEnv = std::max(maxEnv, v.envRh);
                }
                if (enPad) {
                    if (!v.releasing) { v.envPad = std::min(1.0f, v.envPad + padAtt); }
                    else v.envPad *= padRel;
                    maxEnv = std::max(maxEnv, v.envPad);
                }
                if (enBass) {
                    if (!v.releasing) {
                        if (v.bassAttack) { v.envBass += bassAtt; if (v.envBass >= 1.0f) { v.envBass = 1.0f; v.bassAttack = false; } }
                        else v.envBass *= bassDec;
                    } else v.envBass *= bassRel;
                    maxEnv = std::max(maxEnv, v.envBass);
                }
                if (enVang) {
                    if (!v.releasing) {
                        v.envVang = std::min(1.0f, v.envVang + vangAtt);
                        v.vangBrassEnv = std::min(1.0f, v.vangBrassEnv + vangBrAtt);
                    } else {
                        v.envVang *= vangRel;
                        v.vangBrassEnv *= vangRel;
                    }
                    maxEnv = std::max(maxEnv, v.envVang);
                }
                if (enCat) {
                    if (!v.releasing) {
                        if (v.catAttack) { v.envCat += catAtt; if (v.envCat >= 1.0f) { v.envCat = 1.0f; v.catAttack = false; } }
                        else v.envCat *= catDec;
                    } else {
                        v.envCat *= catRel;
                    }
                    v.catBreathEnv *= catBreathDec;
                    maxEnv = std::max(maxEnv, v.envCat);
                }

                if (v.releasing && maxEnv < 1e-4f) {
                    v.active = false;
                    continue;
                }

                v.tineEnv *= tineDec;
                v.filterEnv *= filtDec;

                const float panR = 0.5f + 0.45f * v.pan;
                const float panL = 1.0f - panR;

                // ---- Layer 1: Warm Rhodes ----
                if (enRhodes && v.envRh > 1e-5f) {
                    v.p1 += inc;          if (v.p1 >= 1.0f) v.p1 -= 1.0f;
                    v.p2 += inc * 2.0f;   if (v.p2 >= 1.0f) v.p2 -= 1.0f;
                    v.p3 += inc * 7.0f;   if (v.p3 >= 1.0f) v.p3 -= 1.0f;

                    const float modIdx = (0.35f + 0.95f * v.velocity * (0.6f + 0.4f * slide)) * v.tineEnv;
                    const float fm = fastSinRad(kTwoPi * v.p1 + modIdx * fastSin01(v.p3));
                    const float warm2 = 0.22f * v.velocity * fastSin01(v.p2) * (0.4f + 0.6f * v.tineEnv);
                    const float s = (fm + warm2) * v.envRh * (0.25f + 0.75f * v.velocity) * 0.24f;
                    const float l = s * panL * tremL;
                    const float r = s * panR * tremR;
                    sumL += l; sumR += r;
                    revSendL += l * 0.14f; revSendR += r * 0.14f;
                }

                // ---- Layer 2: Lush Analog Pad ----
                if (enPad && v.envPad > 1e-5f) {
                    v.padP1 += inc * 0.9965f; if (v.padP1 >= 1.0f) v.padP1 -= 1.0f;
                    v.padP2 += inc;           if (v.padP2 >= 1.0f) v.padP2 -= 1.0f;
                    v.padP3 += inc * 1.0035f; if (v.padP3 >= 1.0f) v.padP3 -= 1.0f;

                    const float rawL = 0.55f * softSaw(v.padP1) + 0.45f * softSaw(v.padP2);
                    const float rawR = 0.55f * softSaw(v.padP3) + 0.45f * softSaw(v.padP2);
                    const float rawM = 0.5f * (rawL + rawR);

                    const float fCoeff = v.cachedPadCoeff;
                    v.padLp1 += fCoeff * (rawM - v.padLp1);
                    v.padLp2 += fCoeff * (v.padLp1 - v.padLp2);

                    const float amp = v.envPad * (0.35f + 0.65f * v.velocity) * (0.55f + 0.45f * pres) * 0.18f;
                    const float stereoW = 0.18f * (rawL - rawR);
                    const float l = (v.padLp2 + stereoW) * amp * panL;
                    const float r = (v.padLp2 - stereoW) * amp * panR;
                    sumL += l; sumR += r;
                    revSendL += l * 0.30f; revSendR += r * 0.30f;
                }

                // ---- Layer 3: Punchy Warm Analog Sub Bass ----
                if (enBass && v.envBass > 1e-5f) {
                    const float bassInc = (v.midiNote > 56) ? (inc * 0.5f) : inc;
                    v.bassP1 += bassInc;        if (v.bassP1 >= 1.0f) v.bassP1 -= 1.0f;
                    v.bassP2 += bassInc * 0.5f; if (v.bassP2 >= 1.0f) v.bassP2 -= 1.0f;

                    const float saw = 2.0f * v.bassP1 - 1.0f;
                    const float sub = fastSin01(v.bassP2);
                    const float fCoeff = v.cachedBassCoeff;
                    v.bassLp1 += fCoeff * (saw - v.bassLp1);
                    v.bassLp2 += fCoeff * (v.bassLp1 - v.bassLp2);

                    const float s = (0.62f * v.bassLp2 + 0.48f * sub) * v.envBass * (0.30f + 0.70f * v.velocity) * 0.21f;
                    sumL += s; sumR += s;
                }

                // ---- Layer 4: Vangelis (Blade Runner CS-80 Brass / Lead / Ethereal Space) ----
                if (enVang && v.envVang > 1e-5f) {
                    const float vInc = inc * (1.0f + analogDrift);
                    v.vangP1 += vInc * 0.9954f; if (v.vangP1 >= 1.0f) v.vangP1 -= 1.0f;
                    v.vangP2 += vInc * 1.0046f; if (v.vangP2 >= 1.0f) v.vangP2 -= 1.0f;
                    v.vangSub += vInc * 0.5f;   if (v.vangSub >= 1.0f) v.vangSub -= 1.0f;

                    const float sawL = 2.0f * v.vangP1 - 1.0f;
                    const float sawR = 2.0f * v.vangP2 - 1.0f;
                    const float subW = fastSin01(v.vangSub);
                    const float oscM = 0.45f * (sawL + sawR) + 0.28f * subW;

                    const float fSvf = v.cachedVangF;
                    const float hpV = oscM - v.vangLp - 0.68f * v.vangBp;
                    v.vangBp += fSvf * hpV;
                    v.vangLp += fSvf * v.vangBp;
                    v.vangLp2 += std::min(0.85f, fSvf * 1.35f) * (v.vangLp - v.vangLp2);

                    const float amp = v.envVang * (0.38f + 0.62f * v.velocity) * (0.72f + 0.35f * pres) * 0.22f;
                    const float wide = 0.16f * (sawL - sawR) * v.cachedBrassShape;
                    const float l = (v.vangLp2 + wide) * amp * (0.55f + 0.35f * (1.0f - panR));
                    const float r = (v.vangLp2 - wide) * amp * (0.55f + 0.35f * panR);
                    sumL += l; sumR += r;
                    revSendL += l * 0.58f; revSendR += r * 0.58f;
                }

                // ---- Layer 5: Ethereal Cat (Heavenly Musical Feline "M-ee-aa-oo-w" + Shimmer Halo!) ----
                if (enCat && v.envCat > 1e-5f) {
                    const float t = v.noteAgeSec;
                    const float catInc = v.cachedCatInc;

                    v.catP1 += catInc;          if (v.catP1 >= 1.0f) v.catP1 -= 1.0f;
                    v.catP2 += catInc * 1.003f; if (v.catP2 >= 1.0f) v.catP2 -= 1.0f;
                    v.catHalo += catInc * 2.0f; if (v.catHalo >= 1.0f) v.catHalo -= 1.0f;

                    const float glot1 = 0.52f * softSaw(v.catP1) + 0.38f * (1.0f - 4.0f * std::abs(v.catP1 - 0.5f))
                                      + 0.10f * fastSin01(v.catP1);
                    const float glot2 = softSaw(v.catP2);
                    noiseSeed = noiseSeed * 1664525u + 1013904223u;
                    const float wNoise = (static_cast<float>(noiseSeed >> 9) * (1.0f / 4194304.0f)) - 1.0f;
                    const float breath = wNoise * (0.045f + 0.14f * v.catBreathEnv);
                    const float vocalSrc = 0.72f * glot1 + 0.28f * glot2 + breath;

                    auto svfBpFast = [](float x, float f, float invQ, float& lp, float& bp) -> float {
                        const float hp = x - lp - invQ * bp;
                        bp += f * hp;
                        lp += f * bp;
                        return bp;
                    };
                    const float b1 = svfBpFast(vocalSrc, v.cachedCatF1, 1.0f / 3.8f, v.catF1Lp, v.catF1Bp);
                    const float b2 = svfBpFast(vocalSrc, v.cachedCatF2, 1.0f / 4.6f, v.catF2Lp, v.catF2Bp);
                    const float b3 = svfBpFast(vocalSrc, v.cachedCatF3, 1.0f / 4.0f, v.catF3Lp, v.catF3Bp);

                    const float pureFund = fastSin01(v.catP1);
                    const float shimmerHalo = fastSin01(v.catHalo) * std::clamp(t * 3.5f, 0.0f, 1.0f);
                    const float meow = 0.52f * b1 + 0.44f * b2 + 0.16f * b3 + 0.24f * pureFund + 0.20f * shimmerHalo;

                    const float amp = v.envCat * (0.34f + 0.66f * v.velocity) * (0.80f + 0.25f * slide) * 0.25f;
                    const float catL = meow * amp * (0.45f + 0.55f * panL);
                    const float catR = meow * amp * (0.45f + 0.55f * panR);
                    sumL += catL; sumR += catR;
                    revSendL += (catL + 0.22f * shimmerHalo * amp) * 0.72f;
                    revSendR += (catR - 0.18f * shimmerHalo * amp) * 0.72f;
                }
            }

            float wetL = 0.0f, wetR = 0.0f;
            {
                float d[4];
                for (int c = 0; c < 4; ++c) {
                    const size_t cu = static_cast<size_t>(c);
                    const float tap = revBuf[cu][static_cast<size_t>(revPos[cu])];
                    revLp[cu] += 0.34f * (tap - revLp[cu]);
                    d[c] = revLp[cu];
                }
                const float mean = 0.5f * (d[0] + d[1] + d[2] + d[3]);
                const float inC[4] = {revSendL, revSendR, 0.7f * revSendL + 0.3f * revSendR, 0.3f * revSendL + 0.7f * revSendR};
                float eAcc = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    const size_t cu = static_cast<size_t>(c);
                    float nxt = inC[c] + revFb * (mean - d[c]);
                    if (std::abs(nxt) < 1e-18f) nxt = 0.0f;
                    revBuf[cu][static_cast<size_t>(revPos[cu])] = nxt;
                    revPos[cu]++;
                    if (revPos[cu] >= revLen[cu]) revPos[cu] = 0;
                    eAcc += nxt * nxt;
                }
                revEnergy = 0.9992f * revEnergy + 0.0008f * eAcc;
                wetL = 0.34f * (d[0] + d[2]);
                wetR = 0.34f * (d[1] + d[3]);
            }

            outL[i] += std::tanh((sumL + wetL) * layerNorm);
            if (outR != nullptr) {
                outR[i] += std::tanh((sumR + wetR) * layerNorm);
            }
        }
    }

private:
    static constexpr int kMaxRevTap = 4096;

    struct Voice {
        bool active{false};
        bool releasing{false};
        bool ctrlDirty{true};
        bool rhAttack{true};
        bool bassAttack{true};
        bool catAttack{true};
        int channel{1};
        int midiNote{60};
        float velocity{0.8f};
        float pan{0.0f};
        float smoothBend{0.0f};
        float noteAgeSec{0.0f};
        float p1{0.0f}, p2{0.0f}, p3{0.0f};
        float padP1{0.0f}, padP2{0.0f}, padP3{0.0f}, padLp1{0.0f}, padLp2{0.0f};
        float bassP1{0.0f}, bassP2{0.0f}, bassLp1{0.0f}, bassLp2{0.0f};
        float vangP1{0.0f}, vangP2{0.0f}, vangSub{0.0f}, vangLp{0.0f}, vangBp{0.0f}, vangLp2{0.0f};
        float catP1{0.0f}, catP2{0.0f}, catHalo{0.0f}, catVibratoPhase{0.0f}, catBreathEnv{0.0f};
        float catF1Lp{0.0f}, catF1Bp{0.0f}, catF2Lp{0.0f}, catF2Bp{0.0f}, catF3Lp{0.0f}, catF3Bp{0.0f};
        float envRh{0.0f}, envPad{0.0f}, envBass{0.0f}, envVang{0.0f}, vangBrassEnv{0.0f}, envCat{0.0f};
        float tineEnv{0.0f}, filterEnv{0.0f};
        float cachedInc{0.0f}, cachedPadCoeff{0.1f}, cachedBassCoeff{0.1f};
        float cachedVangF{0.15f}, cachedBrassShape{1.0f};
        float cachedCatInc{0.0f}, cachedCatF1{0.08f}, cachedCatF2{0.25f}, cachedCatF3{0.40f};
        uint64_t birthOrder{0};
    };

    int findSlot() const {
        for (int i = 0; i < MAX_SYNTH_VOICES; ++i) {
            if (!voices[static_cast<size_t>(i)].active) return i;
        }
        int bestIdx = 0;
        bool bestRel = false;
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < MAX_SYNTH_VOICES; ++i) {
            const auto& v = voices[static_cast<size_t>(i)];
            if ((v.releasing && !bestRel) || (v.releasing == bestRel && v.birthOrder < oldest)) {
                bestRel = v.releasing;
                oldest = v.birthOrder;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    double sr{44100.0};
    float invSr{1.0f / 44100.0f};
    uint32_t patchMask{MaskNone};
    float bendRangeSemis{48.0f};
    float tremPhase{0.0f};
    float driftPhase{0.0f};
    uint64_t ageCounter{0};
    uint32_t noiseSeed{0x12345678u};
    std::array<Voice, MAX_SYNTH_VOICES> voices{};
    std::array<float, 17> chBendSemis{};
    std::array<float, 17> chSlide{};
    std::array<float, 17> chPressure{};

    std::array<std::array<float, kMaxRevTap>, 4> revBuf{};
    std::array<int, 4> revLen{1697, 2287, 2909, 3671};
    std::array<int, 4> revPos{0, 0, 0, 0};
    std::array<float, 4> revLp{0.0f, 0.0f, 0.0f, 0.0f};
    float revEnergy{0.0f};
};

}  // namespace fretmidi
