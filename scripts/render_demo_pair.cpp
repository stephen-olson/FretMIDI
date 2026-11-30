/**
 * Zero-dependency C++ Playable Audio A/B Demo Renderer for FretMIDI Showcase.
 *
 * Feeds a real guitar WAV directly through the ACTUAL compiled C++ GuitarMidiEngine
 * and renders its live MPE MIDI output through the built-in PreviewSynth (Warm Rhodes /
 * Lush Pad / Sub Bass), saving:
 *   1. Normalized dry guitar stereo 16-bit WAV (<out_prefix>_guitar.wav)
 *   2. Pure FretMIDI MPE synth stereo 16-bit WAV (<out_prefix>_synth.wav)
 *   3. Exact JSON note timeline (<out_prefix>_events.json) for synchronized 60fps
 *      animated 6-string fretboard playback inside docs/showcase.html!
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "dsp/GuitarMidiEngine.h"
#include "dsp/ModelWeights.h"
#include "dsp/PreviewSynth.h"

using namespace fretmidi;

static bool loadWavMono(const std::string& path, std::vector<float>& audio, int& srOut) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char riff[4], wave[4]; uint32_t fsz = 0;
    f.read(riff, 4); f.read(reinterpret_cast<char*>(&fsz), 4); f.read(wave, 4);
    if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(wave, "WAVE", 4) != 0) return false;
    uint16_t fmt = 0, ch = 0, bps = 0; uint32_t sr = 0;
    while (f) {
        char id[4]; uint32_t sz = 0;
        if (!f.read(id, 4) || !f.read(reinterpret_cast<char*>(&sz), 4)) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            f.read(reinterpret_cast<char*>(&fmt), 2); f.read(reinterpret_cast<char*>(&ch), 2);
            f.read(reinterpret_cast<char*>(&sr), 4); f.seekg(6, std::ios::cur);
            f.read(reinterpret_cast<char*>(&bps), 2);
            if (sz > 16) f.seekg(sz - 16, std::ios::cur);
        } else if (std::memcmp(id, "data", 4) == 0) {
            srOut = static_cast<int>(sr);
            if (fmt == 1 && bps == 16) {
                std::vector<int16_t> raw(sz / 2);
                f.read(reinterpret_cast<char*>(raw.data()), sz);
                size_t frames = raw.size() / std::max<uint16_t>(1, ch);
                audio.resize(frames);
                for (size_t i = 0; i < frames; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < ch; ++c) s += raw[i * ch + c] / 32768.0f;
                    audio[i] = s / std::max<uint16_t>(1, ch);
                }
                return true;
            }
            return false;
        } else {
            f.seekg(sz, std::ios::cur);
        }
    }
    return false;
}

static void writeStereoWav(const std::string& path, const std::vector<float>& L, const std::vector<float>& R, int sr) {
    const uint32_t n = static_cast<uint32_t>(L.size());
    const uint32_t dataBytes = n * 4;
    const uint32_t fileBytes = 36 + dataBytes;
    std::ofstream f(path, std::ios::binary);
    f.write("RIFF", 4); f.write(reinterpret_cast<const char*>(&fileBytes), 4); f.write("WAVE", 4);
    f.write("fmt ", 4);
    uint32_t fmtSz = 16; uint16_t pcm = 1, ch = 2, ba = 4, bps = 16;
    uint32_t usr = static_cast<uint32_t>(sr), br = usr * 4;
    f.write(reinterpret_cast<const char*>(&fmtSz), 4);
    f.write(reinterpret_cast<const char*>(&pcm), 2);
    f.write(reinterpret_cast<const char*>(&ch), 2);
    f.write(reinterpret_cast<const char*>(&usr), 4);
    f.write(reinterpret_cast<const char*>(&br), 4);
    f.write(reinterpret_cast<const char*>(&ba), 2);
    f.write(reinterpret_cast<const char*>(&bps), 2);
    f.write("data", 4); f.write(reinterpret_cast<const char*>(&dataBytes), 4);
    std::vector<int16_t> interleaved(static_cast<size_t>(n) * 2);
    for (uint32_t i = 0; i < n; ++i) {
        interleaved[2 * i + 0] = static_cast<int16_t>(std::clamp(L[i], -1.0f, 1.0f) * 32767.0f);
        interleaved[2 * i + 1] = static_cast<int16_t>(std::clamp(R[i], -1.0f, 1.0f) * 32767.0f);
    }
    f.write(reinterpret_cast<const char*>(interleaved.data()), static_cast<std::streamsize>(dataBytes));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: render_demo_pair <in.wav> <out_prefix> [--start sec] [--dur sec] [--patch 1|2|3] [--gain dB]\n";
        return 1;
    }
    std::string inWav = argv[1];
    std::string outPrefix = argv[2];
    double startSec = 0.0, durSec = 10.0;
    int patchIdx = 1;
    float gainDb = 0.0f;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--start" && i + 1 < argc) startSec = std::stod(argv[++i]);
        else if (a == "--dur" && i + 1 < argc) durSec = std::stod(argv[++i]);
        else if (a == "--patch" && i + 1 < argc) patchIdx = std::stoi(argv[++i]);
        else if (a == "--gain" && i + 1 < argc) gainDb = std::stof(argv[++i]);
    }

    std::vector<float> fullAudio;
    int sr = 44100;
    if (!loadWavMono(inWav, fullAudio, sr)) {
        std::cerr << "Failed to load WAV: " << inWav << "\n";
        return 1;
    }
    size_t i0 = std::min(fullAudio.size(), static_cast<size_t>(std::max(0.0, startSec) * sr));
    size_t nSamp = std::min(fullAudio.size() - i0, static_cast<size_t>(std::max(1.0, durSec) * sr));
    std::vector<float> seg(fullAudio.begin() + static_cast<ptrdiff_t>(i0),
                           fullAudio.begin() + static_cast<ptrdiff_t>(i0 + nSamp));
    const float linGain = std::pow(10.0f, gainDb / 20.0f);
    for (float& s : seg) s = std::clamp(s * linGain, -0.99f, 0.99f);
    // Append 0.55s silence tail so final chord rings cleanly
    const size_t tailSamp = static_cast<size_t>(0.55 * sr);
    seg.resize(nSamp + tailSamp, 0.0f);
    const size_t totalN = seg.size();

    GuitarMidiEngine engine;
    if (!engine.loadWeights(MODEL_WEIGHTS_DATA, MODEL_WEIGHTS_SIZE)) {
        std::cerr << "Failed to load embedded weights!\n";
        return 1;
    }
    constexpr int kBlk = 128;
    engine.prepare(static_cast<double>(sr), kBlk);
    auto cfg = engine.getConfig();
    cfg.bendMode = MidiStateMachine::BendMode::MPE;
    cfg.pitchBendRange = 48;
    cfg.bendDeadzoneCents = 14.0f;  // Musical deadzone for clean studio demo sound!
    cfg.emitTimbreCC74 = true;
    cfg.hexStringMpe = true;
    engine.setConfig(cfg);

    PreviewSynth synth;
    synth.prepare(static_cast<double>(sr));
    synth.setPatch(static_cast<PreviewSynth::Patch>(std::clamp(patchIdx, 1, 3)));
    synth.setPitchBendRange(48);

    std::vector<float> synL(totalN, 0.0f), synR(totalN, 0.0f);
    std::array<GuitarMidiEngine::TimestampedMidiEvent, GuitarMidiEngine::MAX_OUT_EVENTS> evs{};

    struct RecNote { double onset, offset; int midi, stringIdx, vel; };
    struct OpenNote { bool open{false}; double onset{0}; int str{-1}, vel{80}; };
    OpenNote openMap[17][128]{};
    std::vector<RecNote> notes;

    for (size_t off = 0; off < totalN; off += kBlk) {
        int n = static_cast<int>(std::min<size_t>(kBlk, totalN - off));
        int nEv = engine.processBlock(seg.data() + off, n, evs.data(), static_cast<int>(evs.size()));
        int cur = 0;
        for (int e = 0; e < nEv; ++e) {
            int es = std::clamp(evs[static_cast<size_t>(e)].sampleOffset, cur, n);
            if (es > cur) {
                synth.renderAndAdd(synL.data() + off + cur, synR.data() + off + cur, es - cur);
                cur = es;
            }
            const auto& m = evs[static_cast<size_t>(e)].ev;
            synth.handleMidiEvent(m);
            double tSec = static_cast<double>(off + es) / static_cast<double>(sr);
            if (m.type == MidiStateMachine::EventType::NoteOn) {
                if (openMap[m.channel][m.note].open && tSec > openMap[m.channel][m.note].onset) {
                    notes.push_back({openMap[m.channel][m.note].onset, tSec, m.note,
                                     openMap[m.channel][m.note].str, openMap[m.channel][m.note].vel});
                }
                openMap[m.channel][m.note] = {true, tSec, m.stringIndex, m.value};
            } else if (m.type == MidiStateMachine::EventType::NoteOff) {
                if (openMap[m.channel][m.note].open) {
                    if (tSec > openMap[m.channel][m.note].onset) {
                        notes.push_back({openMap[m.channel][m.note].onset, tSec, m.note,
                                         openMap[m.channel][m.note].str, openMap[m.channel][m.note].vel});
                    }
                    openMap[m.channel][m.note].open = false;
                }
            }
        }
        if (cur < n) {
            synth.renderAndAdd(synL.data() + off + cur, synR.data() + off + cur, n - cur);
        }
    }
    const double totalDur = static_cast<double>(totalN) / static_cast<double>(sr);
    for (int ch = 1; ch <= 16; ++ch) {
        for (int note = 0; note < 128; ++note) {
            if (openMap[ch][note].open) {
                notes.push_back({openMap[ch][note].onset, totalDur, note, openMap[ch][note].str, openMap[ch][note].vel});
            }
        }
    }
    std::sort(notes.begin(), notes.end(), [](const RecNote& a, const RecNote& b) { return a.onset < b.onset; });

    // Normalize both guitar and synth gently to -2.5 dBFS peak for balanced A/B listening!
    float gPeak = 1e-6f, sPeak = 1e-6f;
    for (size_t i = 0; i < totalN; ++i) {
        gPeak = std::max(gPeak, std::abs(seg[i]));
        sPeak = std::max(sPeak, std::max(std::abs(synL[i]), std::abs(synR[i])));
    }
    const float gScale = 0.72f / gPeak;
    const float sScale = 0.74f / sPeak;
    std::vector<float> gL(totalN), gR(totalN);
    for (size_t i = 0; i < totalN; ++i) {
        gL[i] = seg[i] * gScale;
        gR[i] = seg[i] * gScale;
        synL[i] *= sScale;
        synR[i] *= sScale;
    }

    writeStereoWav(outPrefix + "_guitar.wav", gL, gR, sr);
    writeStereoWav(outPrefix + "_synth.wav", synL, synR, sr);

    std::ofstream jf(outPrefix + "_events.json");
    jf << "{\n  \"duration\": " << totalDur << ",\n  \"arch_version\": " << engine.getArchVersion()
       << ",\n  \"notes\": [\n";
    for (size_t i = 0; i < notes.size(); ++i) {
        const auto& n = notes[i];
        jf << "    {\"on\": " << n.onset << ", \"off\": " << n.offset << ", \"m\": " << n.midi
           << ", \"s\": " << n.stringIdx << ", \"v\": " << n.vel << "}"
           << ((i + 1 < notes.size()) ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    std::cout << "Rendered " << outPrefix << " (" << totalDur << "s, " << notes.size() << " notes, arch_v="
              << engine.getArchVersion() << ")\n";
    return 0;
}
