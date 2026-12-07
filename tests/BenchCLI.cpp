/**
 * Headless C++ Ground-Truth Benchmark CLI (v1..v5).
 *
 * Feeds any WAV file in realistic 128-sample DAW blocks through the EXACT C++
 * GuitarMidiEngine (CausalResampler -> CausalFrontend(V2) -> StreamingNet -> MidiStateMachine v4)
 * and outputs JSON containing emitted MIDI notes, 10ms continuous pitch contours, and C++ CPU%.
 */

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "dsp/GuitarMidiEngine.h"
#include "dsp/ModelWeights.h"

using namespace fretmidi;

static bool loadWavMono(const std::string& path, std::vector<float>& audio, int& sampleRate) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    char riff[4];
    f.read(riff, 4);
    if (std::memcmp(riff, "RIFF", 4) != 0) return false;
    uint32_t fileSize = 0;
    f.read(reinterpret_cast<char*>(&fileSize), 4);
    char wave[4];
    f.read(wave, 4);
    if (std::memcmp(wave, "WAVE", 4) != 0) return false;

    uint16_t audioFmt = 0, numCh = 0, bitsPerSample = 0;
    uint32_t sr = 0;

    while (f) {
        char id[4];
        uint32_t sz = 0;
        if (!f.read(id, 4) || !f.read(reinterpret_cast<char*>(&sz), 4)) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            f.read(reinterpret_cast<char*>(&audioFmt), 2);
            f.read(reinterpret_cast<char*>(&numCh), 2);
            f.read(reinterpret_cast<char*>(&sr), 4);
            f.seekg(6, std::ios::cur);
            f.read(reinterpret_cast<char*>(&bitsPerSample), 2);
            if (sz > 16) f.seekg(sz - 16, std::ios::cur);
        } else if (std::memcmp(id, "data", 4) == 0) {
            sampleRate = static_cast<int>(sr);
            if (audioFmt == 1 && bitsPerSample == 16) {
                size_t nTotal = sz / 2;
                std::vector<int16_t> raw(nTotal);
                f.read(reinterpret_cast<char*>(raw.data()), sz);
                size_t frames = nTotal / std::max<uint16_t>(1, numCh);
                audio.resize(frames);
                for (size_t i = 0; i < frames; ++i) {
                    float sum = 0.0f;
                    for (int c = 0; c < numCh; ++c) sum += raw[i * numCh + c] / 32768.0f;
                    audio[i] = sum / std::max<uint16_t>(1, numCh);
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

struct RecordedNote {
    double onset{0.0};
    double offset{0.0};
    int midi{0};
    float velocity{0.8f};
    int channel{1};
    int stringIndex{-1};
    bool stuck{false};
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: FretMIDIBenchCLI <wav_path> [--mono] [--gate-db -57.1] [--sens 0.5] [--weights path.bin]\n";
        return 1;
    }

    std::string wavPath = argv[1];
    std::string extWeightsPath;
    std::string aux0Path, aux1Path;
    float aux0W = 0.25f, aux1W = 0.35f;
    bool useEmbeddedAux = true;
    bool webPreset = false;
    bool monoMode = false;
    float gateDb = -58.4f;  // Matches v8 Cycle-2 Val-tuned noiseGateRms=0.0012f
    float sens = 0.50f;
    int minMidi = 36;
    float onsetOverride = -1.0f;
    float frameOnOverride = -1.0f;
    float frameOffOverride = -1.0f;
    float offsetOverride = -1.0f;
    float legatoOverride = -1.0f;
    float reattackOverride = -1.0f;
    int confirmOverride = -1;
    int octConfirmOverride = -1;
    int hmmHandOverride = -1;
    float handPriorOverride = -1.0f;
    float rapidFrameOverride = -1.0f;
    float rapidDeltaOverride = -1.0f;
    float rapidOnsetOverride = -1.0f;
    int reattackAgeOverride = -1;
    int reopenCooldownOverride = -1;
    float chordStrumDropOverride = -1.0f;
    float fastFrameOnOverride = -1.0f;
    float fastJointSumOverride = -1.0f;
    float reattackValleyOverride = -1.0f;
    float reattackArmOverride = -1.0f;
    int attackHoldOverride = -1;
    float reattackProbOverride = -1.0f;
    float ageScaleOverride = -1.0f;
    float studioVetoOverride = -1.0f;
    bool asyncTest = false;
    bool studioMode = false;
    bool inlineAux = false;
    float ensW0 = -1.0f, ensW1 = -1.0f, ensW2 = -1.0f;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mono") monoMode = true;
        else if (arg == "--studio") studioMode = true;
        else if (arg == "--inline-aux") inlineAux = true;
        else if (arg == "--ens-weights" && i + 3 < argc) {
            ensW0 = std::stof(argv[++i]);
            ensW1 = std::stof(argv[++i]);
            ensW2 = std::stof(argv[++i]);
        }
        else if (arg == "--web-preset") webPreset = true;
        else if (arg == "--async-test") asyncTest = true;
        else if (arg == "--no-aux") useEmbeddedAux = false;
        else if (arg == "--weights" && i + 1 < argc) extWeightsPath = argv[++i];
        else if (arg == "--aux0" && i + 2 < argc) { aux0Path = argv[++i]; aux0W = std::stof(argv[++i]); }
        else if (arg == "--aux1" && i + 2 < argc) { aux1Path = argv[++i]; aux1W = std::stof(argv[++i]); }
        else if (arg == "--gate-db" && i + 1 < argc) gateDb = std::stof(argv[++i]);
        else if (arg == "--sens" && i + 1 < argc) sens = std::stof(argv[++i]);
        else if (arg == "--min-midi" && i + 1 < argc) minMidi = std::stoi(argv[++i]);
        else if (arg == "--onset" && i + 1 < argc) onsetOverride = std::stof(argv[++i]);
        else if (arg == "--frame-on" && i + 1 < argc) frameOnOverride = std::stof(argv[++i]);
        else if (arg == "--frame-off" && i + 1 < argc) frameOffOverride = std::stof(argv[++i]);
        else if (arg == "--offset" && i + 1 < argc) offsetOverride = std::stof(argv[++i]);
        else if (arg == "--legato" && i + 1 < argc) legatoOverride = std::stof(argv[++i]);
        else if (arg == "--reattack" && i + 1 < argc) reattackOverride = std::stof(argv[++i]);
        else if (arg == "--reattack-prob" && i + 1 < argc) reattackProbOverride = std::stof(argv[++i]);
        else if (arg == "--age-scale" && i + 1 < argc) ageScaleOverride = std::stof(argv[++i]);
        else if (arg == "--studio-veto" && i + 1 < argc) studioVetoOverride = std::stof(argv[++i]);
        else if (arg == "--reattack-age" && i + 1 < argc) reattackAgeOverride = std::stoi(argv[++i]);
        else if (arg == "--reopen-cooldown" && i + 1 < argc) reopenCooldownOverride = std::stoi(argv[++i]);
        else if (arg == "--chord-strum-drop" && i + 1 < argc) chordStrumDropOverride = std::stof(argv[++i]);
        else if (arg == "--fast-frame-on" && i + 1 < argc) fastFrameOnOverride = std::stof(argv[++i]);
        else if (arg == "--fast-joint-sum" && i + 1 < argc) fastJointSumOverride = std::stof(argv[++i]);
        else if (arg == "--confirm" && i + 1 < argc) confirmOverride = std::stoi(argv[++i]);
        else if (arg == "--oct-confirm" && i + 1 < argc) octConfirmOverride = std::stoi(argv[++i]);
        else if (arg == "--hmm-hand" && i + 1 < argc) hmmHandOverride = std::stoi(argv[++i]);
        else if (arg == "--hand-prior" && i + 1 < argc) handPriorOverride = std::stof(argv[++i]);
        else if (arg == "--rapid-frame" && i + 1 < argc) rapidFrameOverride = std::stof(argv[++i]);
        else if (arg == "--rapid-delta" && i + 1 < argc) rapidDeltaOverride = std::stof(argv[++i]);
        else if (arg == "--rapid-onset" && i + 1 < argc) rapidOnsetOverride = std::stof(argv[++i]);
        else if (arg == "--reattack-valley" && i + 1 < argc) reattackValleyOverride = std::stof(argv[++i]);
        else if (arg == "--reattack-arm" && i + 1 < argc) reattackArmOverride = std::stof(argv[++i]);
        else if (arg == "--attack-hold" && i + 1 < argc) attackHoldOverride = std::stoi(argv[++i]);
    }

    std::vector<float> audio;
    int sr = 22050;
    if (!loadWavMono(wavPath, audio, sr)) {
        std::cerr << "Failed to load WAV: " << wavPath << "\n";
        return 1;
    }

    GuitarMidiEngine engine;
    if (inlineAux) {
        engine.setParallelEnsemble(false);
    }
    auto loadBin = [](const std::string& p, std::vector<uint8_t>& out) -> bool {
        std::ifstream wf(p, std::ios::binary | std::ios::ate);
        if (!wf) return false;
        out.resize(static_cast<size_t>(wf.tellg()));
        wf.seekg(0);
        return static_cast<bool>(wf.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size())));
    };
    if (!extWeightsPath.empty()) {
        std::vector<uint8_t> wb;
        if (!loadBin(extWeightsPath, wb) || !engine.loadWeights(wb.data(), wb.size())) {
            std::cerr << "Failed to load external weights: " << extWeightsPath << "\n";
            return 1;
        }
    } else if (!engine.loadWeights(MODEL_WEIGHTS_DATA, MODEL_WEIGHTS_SIZE)) {
        std::cerr << "Failed to load embedded weights\n";
        return 1;
    } else if (useEmbeddedAux) {
        if (AUX_WEIGHTS_0_DATA != nullptr && AUX_WEIGHTS_0_SIZE > 0) {
            engine.loadAuxBrain(0, AUX_WEIGHTS_0_DATA, AUX_WEIGHTS_0_SIZE, aux0W);
        }
        if (AUX_WEIGHTS_1_DATA != nullptr && AUX_WEIGHTS_1_SIZE > 0) {
            engine.loadAuxBrain(1, AUX_WEIGHTS_1_DATA, AUX_WEIGHTS_1_SIZE, aux1W);
            engine.setEnsembleWeights(0.40f, aux0W, aux1W);
        } else {
            engine.setEnsembleWeights(0.75f, aux0W, 0.0f);
        }
    }
    if (!aux0Path.empty()) {
        std::vector<uint8_t> wb;
        if (!loadBin(aux0Path, wb) || !engine.loadAuxBrain(0, wb.data(), wb.size(), aux0W)) {
            std::cerr << "Failed to load aux0 weights: " << aux0Path << "\n"; return 1;
        }
    }
    if (!aux1Path.empty()) {
        std::vector<uint8_t> wb;
        if (!loadBin(aux1Path, wb) || !engine.loadAuxBrain(1, wb.data(), wb.size(), aux1W)) {
            std::cerr << "Failed to load aux1 weights: " << aux1Path << "\n"; return 1;
        }
    }
    if (ensW0 >= 0.0f) {
        engine.setEnsembleWeights(ensW0, ensW1, ensW2);
    }
    if (inlineAux) {
        engine.setParallelEnsemble(false);
    }

    constexpr int kBlockSize = 128;
    engine.prepare(static_cast<double>(sr), kBlockSize);

    auto cfg = engine.getConfig();
    cfg.monoMode = monoMode;
    cfg.maxVoices = monoMode ? 1 : 6;
    if (webPreset) {
        cfg.onsetThresh = studioMode ? 0.28f : 0.22f;
        cfg.frameOnThresh = 0.69f;
        cfg.frameOffThresh = 0.48f;
        cfg.offHoldFrames = studioMode ? 1 : 2;
        cfg.reopenCooldownFrames = 4;
        cfg.chordStrumFrameDrop = studioMode ? 0.04f : 0.06f;
        cfg.chordChangeReattackDrop = 0.0f;
        cfg.reattackMinAgeFrames = 7;
        cfg.reattackProbThresh = 0.44f;
        cfg.reattackProbCrossBoost = 0.0f;
        cfg.ageScale = 0.95f;
        cfg.studioConfirmVetoFp = studioMode ? 0.40f : 0.34f;
    } else if (studioMode) {
        cfg.onsetThresh = 0.22f;
        cfg.ageScale = 0.88f;
        cfg.studioConfirmVetoFp = 0.36f;
    }
    if (monoMode) { cfg.frameOnThresh = 0.60f; cfg.onsetThresh = 0.30f; }  // Matches mono default
    cfg.noiseGateRms = std::pow(10.0f, gateDb / 20.0f);
    cfg.releaseGateRms = cfg.noiseGateRms * 0.50f;
    float delta = (0.50f - sens) * 0.28f;
    cfg.onsetThresh = std::clamp(cfg.onsetThresh + delta, 0.16f, 0.78f);
    cfg.frameOnThresh = std::clamp(cfg.frameOnThresh + delta, 0.26f, 0.88f);
    cfg.frameOffThresh = std::clamp(cfg.frameOffThresh + delta * 0.5f, 0.18f, 0.64f);
    cfg.legatoFrameThresh = std::clamp(cfg.legatoFrameThresh + delta * 0.6f, 0.64f, 0.99f);
    cfg.reattackThresh = std::clamp(cfg.reattackThresh + delta * 0.8f, 0.28f, 0.86f);
    cfg.reattackProbThresh = std::clamp(cfg.reattackProbThresh + delta * 0.8f, 0.20f, 0.82f);
    if (onsetOverride >= 0.0f) cfg.onsetThresh = onsetOverride;
    if (frameOnOverride >= 0.0f) cfg.frameOnThresh = frameOnOverride;
    if (frameOffOverride >= 0.0f) cfg.frameOffThresh = frameOffOverride;
    if (offsetOverride >= 0.0f) cfg.offsetThresh = offsetOverride;
    if (legatoOverride >= 0.0f) cfg.legatoFrameThresh = legatoOverride;
    if (reattackOverride >= 0.0f) cfg.reattackThresh = reattackOverride;
    if (reattackProbOverride >= 0.0f) cfg.reattackProbThresh = reattackProbOverride;
    if (ageScaleOverride >= 0.0f) cfg.ageScale = ageScaleOverride;
    if (studioVetoOverride >= 0.0f) cfg.studioConfirmVetoFp = studioVetoOverride;
    if (confirmOverride >= 1) cfg.confirmFrames = confirmOverride;
    if (octConfirmOverride >= 1) cfg.octaveConfirmFrames = octConfirmOverride;
    if (hmmHandOverride >= 0) cfg.hmmHand = (hmmHandOverride != 0);
    if (handPriorOverride >= 0.0f) cfg.hexHandPrior = handPriorOverride;
    if (rapidFrameOverride >= 0.0f) cfg.rapidRiseFrameThresh = rapidFrameOverride;
    if (rapidDeltaOverride >= 0.0f) cfg.rapidRiseDelta = rapidDeltaOverride;
    if (rapidOnsetOverride >= 0.0f) cfg.rapidRiseOnsetMin = rapidOnsetOverride;
    if (reattackAgeOverride >= 1) cfg.reattackMinAgeFrames = reattackAgeOverride;
    if (reopenCooldownOverride >= 1) cfg.reopenCooldownFrames = reopenCooldownOverride;
    if (chordStrumDropOverride >= 0.0f) cfg.chordStrumFrameDrop = chordStrumDropOverride;
    if (fastFrameOnOverride >= 0.0f) cfg.fastFrameOnThresh = fastFrameOnOverride;
    if (fastJointSumOverride >= 0.0f) cfg.fastJointSum = fastJointSumOverride;
    if (reattackValleyOverride >= 0.0f) cfg.reattackValleyDelta = reattackValleyOverride;
    if (reattackArmOverride >= 0.0f) cfg.reattackArmThresh = reattackArmOverride;
    if (attackHoldOverride >= 0) cfg.attackHoldFrames = attackHoldOverride;
    cfg.minMidiNote = minMidi;
    cfg.studioMode = studioMode;
    cfg.bendMode = MidiStateMachine::BendMode::MPE;
    cfg.pitchBendRange = 48;
    cfg.bendDeadzoneCents = 0.0f;  // Raw unclipped contour precision for scientific eval
    engine.setConfig(cfg);
    if (asyncTest) engine.setAsyncLiveMode(true);

    struct OpenNote { bool open{false}; double onset{0.0}; float vel{0.8f}; int stringIndex{-1}; };
    OpenNote openMap[17][128]{};
    std::vector<RecordedNote> finished;
    std::vector<std::vector<float>> contours10ms;
    const double totalDur = static_cast<double>(audio.size()) / static_cast<double>(sr);
    const int nContourFrames = std::max(1, static_cast<int>(totalDur / 0.010));
    contours10ms.resize(nContourFrames);

    std::array<GuitarMidiEngine::TimestampedMidiEvent, GuitarMidiEngine::MAX_OUT_EVENTS> evs{};

    auto handleEvs = [&](int nEv, double defaultTimeSec) {
        for (int e = 0; e < nEv; ++e) {
            const auto& m = evs[e].ev;
            if (m.type == MidiStateMachine::EventType::NoteOn) {
                if (openMap[m.channel][m.note].open) {
                    if (defaultTimeSec > openMap[m.channel][m.note].onset) {
                        finished.push_back({openMap[m.channel][m.note].onset, defaultTimeSec, m.note,
                                            openMap[m.channel][m.note].vel, m.channel,
                                            openMap[m.channel][m.note].stringIndex, false});
                    }
                }
                openMap[m.channel][m.note] = {true, defaultTimeSec, m.value / 127.0f, m.stringIndex};
            } else if (m.type == MidiStateMachine::EventType::NoteOff) {
                if (openMap[m.channel][m.note].open) {
                    if (defaultTimeSec > openMap[m.channel][m.note].onset) {
                        finished.push_back({openMap[m.channel][m.note].onset, defaultTimeSec, m.note,
                                            openMap[m.channel][m.note].vel, m.channel,
                                            openMap[m.channel][m.note].stringIndex, false});
                    }
                    openMap[m.channel][m.note].open = false;
                }
            }
        }
    };

    const size_t blkStep = asyncTest ? 64u : static_cast<size_t>(kBlockSize);
    auto t0 = std::chrono::steady_clock::now();
    const double pdcSec = studioMode ? (2.0 * static_cast<double>(CausalFrontend::HOP) / static_cast<double>(CausalFrontend::SR)) : 0.0;
    int lastContourIdx = -1;
    double asyncSumUs = 0.0, asyncMaxUs = 0.0;
    int asyncBlocks = 0;
    for (size_t offset = 0; offset < audio.size(); offset += blkStep) {
        int n = static_cast<int>(std::min<size_t>(blkStep, audio.size() - offset));
        const auto cb0 = std::chrono::steady_clock::now();
        int nEv = engine.processBlock(audio.data() + offset, n, evs.data(), static_cast<int>(evs.size()));
        const auto cb1 = std::chrono::steady_clock::now();
        if (asyncTest) {
            const double cbUs = std::chrono::duration<double, std::micro>(cb1 - cb0).count();
            asyncSumUs += cbUs;
            asyncMaxUs = std::max(asyncMaxUs, cbUs);
            asyncBlocks++;
        }

        for (int e = 0; e < nEv; ++e) {
            const auto& m = evs[e].ev;
            double tSec = std::max(0.0, static_cast<double>(offset + evs[e].sampleOffset) / static_cast<double>(sr)
                                        - pdcSec - static_cast<double>(m.pullbackSec));
            if (m.type == MidiStateMachine::EventType::NoteOn) {
                if (openMap[m.channel][m.note].open) {
                    const double endT = std::max(openMap[m.channel][m.note].onset + 1e-4, tSec);
                    finished.push_back({openMap[m.channel][m.note].onset, endT, m.note,
                                        openMap[m.channel][m.note].vel, m.channel,
                                        openMap[m.channel][m.note].stringIndex, false});
                }
                openMap[m.channel][m.note] = {true, tSec, m.value / 127.0f, m.stringIndex};
            } else if (m.type == MidiStateMachine::EventType::NoteOff) {
                if (openMap[m.channel][m.note].open) {
                    const double endT = std::max(openMap[m.channel][m.note].onset + 1e-4, tSec);
                    finished.push_back({openMap[m.channel][m.note].onset, endT, m.note,
                                        openMap[m.channel][m.note].vel, m.channel,
                                        openMap[m.channel][m.note].stringIndex, false});
                    openMap[m.channel][m.note].open = false;
                }
            }
        }

        double blockEndSec = static_cast<double>(offset + n) / static_cast<double>(sr);
        int ci = std::min(nContourFrames - 1, static_cast<int>(blockEndSec / 0.010));
        if (ci > lastContourIdx) {
            auto snap = engine.getActiveVoices();
            std::vector<float> pitches;
            for (const auto& v : snap) if (v.active) pitches.push_back(v.continuousMidi);
            for (int k = lastContourIdx + 1; k <= ci; ++k) contours10ms[k] = pitches;
            lastContourIdx = ci;
        }
        if (asyncTest) {
            std::this_thread::sleep_for(std::chrono::microseconds(1200));
        }
    }
    if (asyncTest) {
        std::array<float, 64> zero64{};
        for (int d = 0; d < 4; ++d) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            int nEv = engine.processBlock(zero64.data(), 64, evs.data(), static_cast<int>(evs.size()));
            handleEvs(nEv, totalDur);
        }
        engine.setAsyncLiveMode(false);
        std::fprintf(stderr, "[async-test] blocks=%d avg=%.2fus max=%.2fus\n",
                     asyncBlocks, asyncSumUs / std::max(1, asyncBlocks), asyncMaxUs);
    }
    if (studioMode) {
        int nTail = engine.flushStudioTail(0, evs.data(), static_cast<int>(evs.size()));
        for (int e = 0; e < nTail; ++e) {
            double tSec = totalDur;
            const auto& m = evs[e].ev;
            if (m.type == MidiStateMachine::EventType::NoteOff && openMap[m.channel][m.note].open) {
                if (tSec > openMap[m.channel][m.note].onset) {
                    finished.push_back({openMap[m.channel][m.note].onset, tSec, m.note,
                                        openMap[m.channel][m.note].vel, m.channel,
                                        openMap[m.channel][m.note].stringIndex, false});
                }
                openMap[m.channel][m.note].open = false;
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double procSec = std::chrono::duration<double>(t1 - t0).count();

    float endRms = 0.0f;
    size_t tailN = std::min<size_t>(audio.size(), static_cast<size_t>(sr / 10));
    for (size_t i = audio.size() - tailN; i < audio.size(); ++i) endRms += audio[i] * audio[i];
    endRms = std::sqrt(endRms / static_cast<float>(std::max<size_t>(1, tailN)));
    bool endedSilent = (endRms < cfg.releaseGateRms);

    for (int ch = 1; ch <= 16; ++ch) {
        for (int note = 0; note < 128; ++note) {
            if (openMap[ch][note].open) {
                finished.push_back({openMap[ch][note].onset, totalDur, note,
                                    openMap[ch][note].vel, ch, openMap[ch][note].stringIndex, endedSilent});
            }
        }
    }

    std::printf("{\n  \"duration\": %.4f,\n  \"proc_sec\": %.6f,\n  \"rt_percent\": %.3f,\n  \"notes\": [\n",
                totalDur, procSec, 100.0 * procSec / std::max(0.001, totalDur));
    for (size_t i = 0; i < finished.size(); ++i) {
        const auto& n = finished[i];
        std::printf("    {\"onset\": %.4f, \"offset\": %.4f, \"midi\": %d, \"velocity\": %.3f, \"channel\": %d, \"string\": %d, \"stuck\": %s}%s\n",
                    n.onset, n.offset, n.midi, n.velocity, n.channel, n.stringIndex,
                    n.stuck ? "true" : "false",
                    (i + 1 < finished.size()) ? "," : "");
    }
    std::printf("  ],\n  \"contours_midi\": [\n");
    for (size_t i = 0; i < contours10ms.size(); ++i) {
        std::printf("    [");
        for (size_t j = 0; j < contours10ms[i].size(); ++j) {
            std::printf("%.3f%s", contours10ms[i][j], (j + 1 < contours10ms[i].size()) ? "," : "");
        }
        std::printf("]%s\n", (i + 1 < contours10ms.size()) ? "," : "");
    }
    std::printf("  ]\n}\n");
    return 0;
}
