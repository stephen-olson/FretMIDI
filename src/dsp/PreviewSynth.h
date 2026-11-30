#pragma once

#include "MidiStateMachine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace fretmidi {

/**
 * Zero-allocation, hard real-time safe, stereo 8-voice MPE Studio Audition Synth.
 *
 * Lets any guitarist plug into FretMIDI Standalone (or VST3) and immediately hear
 * studio-grade polyphonic Rhodes, Lush Analog Pad, or Punchy Sub Bass responding
 * to per-string MPE pitch bends, velocity, CC74 Slide, and MPE Pressure — with zero
 * DAW routing required. Defaults to Patch::Off so VST3 Ableton workflows stay untouched.
 */
class PreviewSynth {
public:
    enum class Patch : int { Off = 0, WarmRhodes = 1, LushPad = 2, SubBass = 3 };
    static constexpr int MAX_SYNTH_VOICES = 12;

    void prepare(double sampleRate) {
        sr = std::max(8000.0, sampleRate);
        invSr = 1.0f / static_cast<float>(sr);
        reset();
    }

    void reset() {
        for (auto& v : voices) v = Voice{};
        chBendSemis.fill(0.0f);
        chSlide.fill(0.5f);
        chPressure.fill(0.0f);
        tremPhase = 0.0f;
        ageCounter = 0;
    }

    void setPatch(Patch p) {
        if (p == Patch::Off && currentPatch != Patch::Off) {
            allNotesOff();
        }
        currentPatch = p;
    }

    Patch getPatch() const { return currentPatch; }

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
                if (currentPatch == Patch::Off) break;
                // Release any identical (ch, note) voice first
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
                // Spread voices gently in stereo based on pitch (low left, high right like piano!)
                v.pan = std::clamp((static_cast<float>(ev.note) - 56.0f) / 28.0f, -0.55f, 0.55f);
                v.env = 0.0f;
                v.tineEnv = 1.0f;
                v.filterEnv = 1.0f;
                v.lpf1 = 0.0f;
                v.lpf2 = 0.0f;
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

    /** Mix stereo audition synth output cleanly into outL / outR (zero allocations!). */
    void renderAndAdd(float* outL, float* outR, int numSamples) {
        if (currentPatch == Patch::Off || numSamples <= 0) return;

        bool anyActive = false;
        for (const auto& v : voices) {
            if (v.active) { anyActive = true; break; }
        }
        if (!anyActive) return;

        constexpr float kTwoPi = 6.283185307179586f;
        const float tremInc = kTwoPi * 3.8f * invSr;

        // Per-patch envelope constants
        float attRate = 1.0f / (0.004f * static_cast<float>(sr));
        float decCoeff = std::exp(-invSr / 1.45f);
        float relCoeff = std::exp(-invSr / 0.14f);
        float tineDec = std::exp(-invSr / 0.085f);
        float filtDec = std::exp(-invSr / 0.24f);
        float patchGain = 0.24f;

        if (currentPatch == Patch::LushPad) {
            attRate = 1.0f / (0.075f * static_cast<float>(sr));
            decCoeff = 1.0f;
            relCoeff = std::exp(-invSr / 0.42f);
            patchGain = 0.18f;
        } else if (currentPatch == Patch::SubBass) {
            attRate = 1.0f / (0.005f * static_cast<float>(sr));
            decCoeff = std::exp(-invSr / 1.80f);
            relCoeff = std::exp(-invSr / 0.09f);
            filtDec = std::exp(-invSr / 0.16f);
            patchGain = 0.30f;
        }

        for (int i = 0; i < numSamples; ++i) {
            tremPhase += tremInc;
            if (tremPhase >= kTwoPi) tremPhase -= kTwoPi;
            const float tremL = 0.88f + 0.12f * std::sin(tremPhase);
            const float tremR = 0.88f - 0.12f * std::sin(tremPhase);

            float sumL = 0.0f;
            float sumR = 0.0f;

            for (auto& v : voices) {
                if (!v.active) continue;

                const size_t cu = static_cast<size_t>(v.channel);
                const float bend = chBendSemis[cu];
                const float slide = chSlide[cu];
                const float pres = chPressure[cu];

                // Smooth pitch glide (eliminates zipper noise on MPE bends)
                v.smoothBend += 0.025f * (bend - v.smoothBend);
                const float midiF = static_cast<float>(v.midiNote) + v.smoothBend;
                const float freq = 440.0f * std::pow(2.0f, (midiF - 69.0f) / 12.0f);
                const float inc = freq * invSr;

                // Envelope update
                if (!v.releasing) {
                    if (v.inAttack) {
                        v.env += attRate;
                        if (v.env >= 1.0f) {
                            v.env = 1.0f;
                            v.inAttack = false;
                        }
                    } else {
                        v.env *= decCoeff;
                    }
                } else {
                    v.env *= relCoeff;
                    if (v.env < 1e-4f) {
                        v.active = false;
                        continue;
                    }
                }
                v.tineEnv *= tineDec;
                v.filterEnv *= filtDec;

                float sample = 0.0f;
                if (currentPatch == Patch::WarmRhodes) {
                    v.p1 += inc;
                    if (v.p1 >= 1.0f) v.p1 -= 1.0f;
                    v.p2 += inc * 2.0f;
                    if (v.p2 >= 1.0f) v.p2 -= 1.0f;
                    v.p3 += inc * 7.0f;  // Classic Rhodes bell tine overtone
                    if (v.p3 >= 1.0f) v.p3 -= 1.0f;

                    const float modIdx = (0.35f + 0.95f * v.velocity * (0.6f + 0.4f * slide)) * v.tineEnv;
                    const float fm = std::sin(kTwoPi * v.p1 + modIdx * std::sin(kTwoPi * v.p3));
                    const float warm2 = 0.22f * v.velocity * std::sin(kTwoPi * v.p2) * (0.4f + 0.6f * v.tineEnv);
                    sample = (fm + warm2) * v.env * (0.25f + 0.75f * v.velocity);
                    const float panR = 0.5f + 0.5f * v.pan;
                    const float panL = 1.0f - panR;
                    sumL += sample * panL * tremL;
                    sumR += sample * panR * tremR;
                } else if (currentPatch == Patch::LushPad) {
                    // 3 detuned warm oscillators -> resonant 2-pole LPF driven by Slide + MPE Pressure
                    v.p1 += inc * 0.9965f;
                    v.p2 += inc;
                    v.p3 += inc * 1.0035f;
                    if (v.p1 >= 1.0f) v.p1 -= 1.0f;
                    if (v.p2 >= 1.0f) v.p2 -= 1.0f;
                    if (v.p3 >= 1.0f) v.p3 -= 1.0f;

                    // Soft band-limited-ish saw+tri waveshape
                    auto softSaw = [](float ph) {
                        float s = 2.0f * ph - 1.0f;
                        float tri = 1.0f - 4.0f * std::abs(ph - 0.5f);
                        return 0.55f * s + 0.45f * tri;
                    };
                    const float rawL = 0.55f * softSaw(v.p1) + 0.45f * softSaw(v.p2);
                    const float rawR = 0.55f * softSaw(v.p3) + 0.45f * softSaw(v.p2);
                    const float rawM = 0.5f * (rawL + rawR);

                    const float cutoffHz = std::clamp(
                        380.0f + 2200.0f * (0.35f * v.velocity + 0.45f * slide + 0.55f * pres),
                        240.0f, 5200.0f);
                    const float fCoeff = std::clamp(1.0f - std::exp(-kTwoPi * cutoffHz * invSr), 0.01f, 0.65f);
                    v.lpf1 += fCoeff * (rawM - v.lpf1);
                    v.lpf2 += fCoeff * (v.lpf1 - v.lpf2);

                    const float swell = 0.55f + 0.45f * pres;
                    const float amp = v.env * (0.35f + 0.65f * v.velocity) * swell;
                    const float stereoW = 0.18f * (rawL - rawR);
                    const float panR = 0.5f + 0.4f * v.pan;
                    const float panL = 1.0f - panR;
                    sumL += (v.lpf2 + stereoW) * amp * panL;
                    sumR += (v.lpf2 - stereoW) * amp * panR;
                } else {
                    // Punchy Warm Analog Sub Bass (octave-down warmth + filtered saw punch)
                    const float bassInc = (v.midiNote > 56) ? (inc * 0.5f) : inc;
                    v.p1 += bassInc;
                    v.p2 += bassInc * 0.5f;  // Sub octave sine
                    if (v.p1 >= 1.0f) v.p1 -= 1.0f;
                    if (v.p2 >= 1.0f) v.p2 -= 1.0f;

                    const float saw = 2.0f * v.p1 - 1.0f;
                    const float sub = std::sin(kTwoPi * v.p2);
                    const float cutoffHz = std::clamp(
                        180.0f + 1600.0f * v.velocity * (0.20f + 0.80f * v.filterEnv) * (0.5f + 0.5f * slide),
                        120.0f, 3600.0f);
                    const float fCoeff = std::clamp(1.0f - std::exp(-kTwoPi * cutoffHz * invSr), 0.01f, 0.65f);
                    v.lpf1 += fCoeff * (saw - v.lpf1);
                    v.lpf2 += fCoeff * (v.lpf1 - v.lpf2);

                    sample = (0.62f * v.lpf2 + 0.48f * sub) * v.env * (0.30f + 0.70f * v.velocity);
                    sumL += sample * 0.72f;
                    sumR += sample * 0.72f;
                }
            }

            // Silky analog soft-clip safety limiter
            outL[i] += std::tanh(sumL * patchGain);
            if (outR != nullptr) {
                outR[i] += std::tanh(sumR * patchGain);
            }
        }
    }

private:
    struct Voice {
        bool active{false};
        bool releasing{false};
        bool inAttack{true};
        int channel{1};
        int midiNote{60};
        float velocity{0.8f};
        float pan{0.0f};
        float smoothBend{0.0f};
        float p1{0.0f}, p2{0.0f}, p3{0.0f};
        float env{0.0f}, tineEnv{0.0f}, filterEnv{0.0f};
        float lpf1{0.0f}, lpf2{0.0f};
        uint64_t birthOrder{0};
    };

    int findSlot() const {
        for (int i = 0; i < MAX_SYNTH_VOICES; ++i) {
            if (!voices[static_cast<size_t>(i)].active) return i;
        }
        // Steal oldest releasing voice first, else oldest active voice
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
    Patch currentPatch{Patch::Off};
    float bendRangeSemis{48.0f};
    float tremPhase{0.0f};
    uint64_t ageCounter{0};
    std::array<Voice, MAX_SYNTH_VOICES> voices{};
    std::array<float, 17> chBendSemis{};
    std::array<float, 17> chSlide{};
    std::array<float, 17> chPressure{};
};

}  // namespace fretmidi
