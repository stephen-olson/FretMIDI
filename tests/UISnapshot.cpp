#include "PluginEditor.h"
#include "PluginProcessor.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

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
                const size_t frames = raw.size() / std::max<uint16_t>(1, ch);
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

static void saveRetinaPng(juce::Component& comp, const juce::File& outFile) {
    outFile.getParentDirectory().createDirectory();
    auto img = comp.createComponentSnapshot(comp.getLocalBounds(), true, 2.0f);
    juce::FileOutputStream fos(outFile);
    if (fos.openedOk()) {
        fos.setPosition(0);
        fos.truncate();
        juce::PNGImageFormat png;
        png.writeImageToStream(img, fos);
        std::cout << "Saved 2x Retina PNG (" << img.getWidth() << "x" << img.getHeight()
                  << ") -> " << outFile.getFullPathName().toStdString() << "\n";
    }
}

static void feedAudio(FretMIDIProcessor& proc, const std::vector<float>& mono, size_t maxSamples) {
    constexpr int kBlk = 128;
    juce::AudioBuffer<float> buf(2, kBlk);
    juce::MidiBuffer midi;
    const size_t lim = std::min(mono.size(), maxSamples);
    for (size_t off = 0; off + kBlk <= lim; off += kBlk) {
        buf.clear();
        std::memcpy(buf.getWritePointer(0), mono.data() + off, kBlk * sizeof(float));
        std::memcpy(buf.getWritePointer(1), mono.data() + off, kBlk * sizeof(float));
        midi.clear();
        proc.processBlock(buf, midi);
    }
}

int main(int argc, char** argv) {
    juce::ScopedJuceInitialiser_GUI guiInit;
    const std::string outDir  = (argc >= 2) ? argv[1] : "docs/screenshots";
    const std::string wavPath = (argc >= 3) ? argv[2] : "data/chord6_bench/01_block_simultaneous_6note.wav";

    std::vector<float> chordWav;
    int wavSr = 22050;
    if (!loadWavMono(wavPath, chordWav, wavSr)) {
        std::cerr << "Warning: could not load " << wavPath << ", synthesizing fallback Open E chord.\n";
        wavSr = 44100;
        chordWav.resize(static_cast<size_t>(wavSr * 1.2), 0.0f);
        const float freqs[6] = {82.41f, 123.47f, 164.81f, 207.65f, 246.94f, 329.63f};
        for (size_t i = 0; i < chordWav.size(); ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(wavSr);
            const float env = (t > 0.10f) ? std::exp(-(t - 0.10f) * 1.2f) : 0.0f;
            float s = 0.0f;
            for (int k = 0; k < 6; ++k) {
                for (int h = 1; h <= 5; ++h)
                    s += (0.12f / static_cast<float>(h)) * std::sin(2.0f * 3.14159265f * freqs[k] * h * t);
            }
            chordWav[i] = s * env;
        }
    }

    FretMIDIProcessor proc;
    proc.setNonRealtime(true);
    proc.setRateAndBufferSizeDetails(static_cast<double>(wavSr), 128);
    proc.prepareToPlay(static_cast<double>(wavSr), 128);
    auto setParam = [&](const char* id, float plainVal) {
        if (auto* p = proc.getAPVTS().getParameter(id))
            p->setValueNotifyingHost(p->convertTo0to1(plainVal));
    };

    std::unique_ptr<FretMIDIEditor> editor(static_cast<FretMIDIEditor*>(proc.createEditor()));

    // 1. IDLE Warm Alabaster Light (default minimalist pocket monolith, dead-flat scope)
    proc.applyPreset(0);
    editor->setSnapshotView(false, false, false, false);
    editor->syncForSnapshot(false);
    saveRetinaPng(*editor, juce::File(outDir).getChildFile("fretmidi_v15_idle_paper.png"));

    // 2. HERO LIVE 6-Note Chord + Harmonies in Flagship Warm Alabaster ("04 Velvet Ninth" + quantize soft + splicer)
    proc.prepareToPlay(static_cast<double>(wavSr), 128);
    proc.applyPreset(3);  // "Velvet Ninth"
    setParam("hexStringMpe", 1.0f);
    setParam("emitTimbre", 1.0f);
    setParam("pitchQuantize", 1.0f);   // Soft magnetic pitch wells
    setParam("synthSplicer", 0.82f);   // Active complex stereo splicer
    setParam("synthSplicerMode", 0.0f); // Trance gate
    feedAudio(proc, chordWav, static_cast<size_t>(wavSr * 0.62));
    editor->setSnapshotView(false, false, false, false);
    editor->syncForSnapshot(false);
    editor->syncForSnapshot(false);
    saveRetinaPng(*editor, juce::File(outDir).getChildFile("fretmidi_v15_simple_6chord.png"));

    // 3. LIVE 6-Note Chord + Harmonies in Carbon Dark mode (1-click half-moon toggle)
    editor->setSnapshotView(true, false, false, false);
    editor->syncForSnapshot(false);
    saveRetinaPng(*editor, juce::File(outDir).getChildFile("fretmidi_v15_ink_dark.png"));

    // 4. LIVE 6-Note Chord in Warm Alabaster with BOTH Piano Keys & Fretboard open
    editor->setSnapshotView(false, true, true, false);
    editor->syncForSnapshot(false);
    saveRetinaPng(*editor, juce::File(outDir).getChildFile("fretmidi_v15_fretboard.png"));

    // 5. Clean 3-Column Studio Settings Panel open in Warm Alabaster
    setParam("bassOctave", 1.0f);
    setParam("scaleType", 2.0f);
    setParam("scaleRoot", 4.0f);
    setParam("strMode0", 1.0f);
    setParam("strMode1", 1.0f);
    editor->setSnapshotView(false, false, false, true);
    editor->syncForSnapshot(true);
    saveRetinaPng(*editor, juce::File(outDir).getChildFile("fretmidi_v15_advanced_hex.png"));

    // 6. Editorial Chromatic Tuner Overlay in Warm Alabaster (A2 = 110.0 Hz locked)
    proc.setTunerMode(true);
    std::vector<float> a2(static_cast<size_t>(wavSr * 0.7), 0.0f);
    for (size_t i = 0; i < a2.size(); ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(wavSr);
        float s = 0.0f;
        for (int h = 1; h <= 6; ++h)
            s += (0.28f / static_cast<float>(h)) * std::sin(2.0f * 3.14159265f * 110.0f * h * t);
        a2[i] = s * std::min(1.0f, t / 0.02f);
    }
    feedAudio(proc, a2, a2.size());
    editor->setSnapshotView(false, false, false, false);
    editor->syncForSnapshot(false);
    saveRetinaPng(*editor, juce::File(outDir).getChildFile("fretmidi_v15_pro_tuner.png"));
    proc.setTunerMode(false);

    // 7. 5-Second Pickup Calibrator Wizard in Warm Alabaster
    proc.startLearnGuitar();
    auto synthTone = [&](float freqHz, float durSec, float amp) {
        std::vector<float> buf(static_cast<size_t>(wavSr * durSec), 0.0f);
        for (size_t i = 0; i < buf.size(); ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(wavSr);
            const float env = std::min(1.0f, t / 0.015f) * std::exp(-t * 1.4f);
            float s = 0.0f;
            for (int h = 1; h <= 6; ++h)
                s += (amp / static_cast<float>(h)) * std::sin(2.0f * 3.14159265f * freqHz * h * t);
            buf[i] = s * env;
        }
        return buf;
    };
    auto sil = std::vector<float>(static_cast<size_t>(wavSr * 0.14), 0.0f);
    auto tE2 = synthTone(82.4069f, 0.36f, 0.32f);
    auto tA2 = synthTone(110.0f, 0.36f, 0.32f);
    auto tD3 = synthTone(146.832f, 0.14f, 0.32f);
    feedAudio(proc, tE2, tE2.size());
    feedAudio(proc, sil, sil.size());
    feedAudio(proc, tA2, tA2.size());
    feedAudio(proc, sil, sil.size());
    feedAudio(proc, tD3, tD3.size());
    editor->setSnapshotView(false, false, false, false);
    editor->syncForSnapshot(false);
    saveRetinaPng(*editor, juce::File(outDir).getChildFile("fretmidi_v15_learn_guitar.png"));
    proc.cancelLearnGuitar();

    // 8. Dedicated Vocal Mode Live Snapshot in Carbon Dark ("07 Vocal Choir" + sung E4 + Choir Low harmonies)
    proc.prepareToPlay(static_cast<double>(wavSr), 128);
    proc.applyPreset(6);  // "07 Vocal Choir" (automatically engages inputMode=Vocal + Choir Below!)
    std::vector<float> vocalE4(static_cast<size_t>(wavSr * 0.72), 0.0f);
    double ph = 0.0;
    for (size_t i = 0; i < vocalE4.size(); ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(wavSr);
        const float env = std::min(1.0f, t / 0.03f);
        // Realistic singing vibrato (+/- 35 cents @ 5.5 Hz) around E4 (329.63 Hz)
        const float fInst = 329.63f * std::pow(2.0f, (0.35f * std::sin(2.0f * 3.14159265f * 5.5f * t)) / 12.0f);
        ph += 2.0 * 3.14159265358979323846 * static_cast<double>(fInst) / static_cast<double>(wavSr);
        float s = 0.45f * std::sin(ph) + 0.30f * std::sin(2.0 * ph) + 0.18f * std::sin(3.0 * ph)
                + 0.08f * std::sin(4.0 * ph);
        vocalE4[i] = static_cast<float>(s) * 0.35f * env;
    }
    feedAudio(proc, vocalE4, vocalE4.size());
    editor->setSnapshotView(true, false, false, false);
    editor->syncForSnapshot(false);
    editor->syncForSnapshot(false);
    saveRetinaPng(*editor, juce::File(outDir).getChildFile("fretmidi_v17_vocal_choir.png"));

    return 0;
}
