#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <variant>

namespace fretmidi {

enum class PlayLayout : uint8_t { Poly6 = 0, BassSplit = 1, MonoLead = 2 };

struct FactoryPatch { int index{0}; bool dirty{false}; };
struct UserPatch    { int slot{0};  bool dirty{false}; };
struct RandomPatch  { bool dirty{false}; };
using PatchSelection = std::variant<FactoryPatch, UserPatch, RandomPatch>;

struct ExecTrackGuitar {};
struct ExecTrackVocal  {};
struct ExecTuner       {};
struct ExecLearnPickup {};
using EngineExecMode = std::variant<ExecTrackGuitar, ExecTrackVocal, ExecTuner, ExecLearnPickup>;

inline constexpr PlayLayout resolvePlayLayout(bool vocal, bool mono, bool split) noexcept {
    const bool m = vocal || mono;
    return static_cast<PlayLayout>(static_cast<uint8_t>(m) * 2u + static_cast<uint8_t>(!m && split));
}

template <typename T>
class SeqLock {
public:
    SeqLock() = default;
    explicit SeqLock(const T& init) : value(init) {}

    void publish(const T& v) noexcept {
        const uint32_t s = seq.load(std::memory_order_relaxed);
        seq.store(s + 1u, std::memory_order_seq_cst);
        value = v;
        seq.store(s + 2u, std::memory_order_release);
    }

    T read() const noexcept {
        T copy{};
        for (int attempt = 0; attempt < 64; ++attempt) {
            const uint32_t s0 = seq.load(std::memory_order_acquire);
            if (s0 & 1u) continue;
            copy = value;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (s0 == seq.load(std::memory_order_relaxed)) return copy;
        }
        return copy;
    }

    bool readIfChanged(uint32_t& seenSeq, T& out) const noexcept {
        for (int attempt = 0; attempt < 64; ++attempt) {
            const uint32_t s0 = seq.load(std::memory_order_acquire);
            if (s0 & 1u) continue;
            if (s0 == seenSeq) return false;
            out = value;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (s0 == seq.load(std::memory_order_relaxed)) { seenSeq = s0; return true; }
        }
        return false;
    }

private:
    T value{};
    mutable std::atomic<uint32_t> seq{0u};
};

enum class ParamId : uint8_t {
    InputMode = 0, TrackingMode, NoiseGateDb, Sensitivity, TuningRange,
    OpenMidi0, OpenMidi1, OpenMidi2, OpenMidi3, OpenMidi4, OpenMidi5,
    BendMode, BendRange, BendDeadzone, MidiChannel, EmitTimbre, EmitPressure, VirtualMpeOut, DryThru, SpeakerSafe,
    PreviewSynthPatch, SynthMkgee, SynthSigur, SynthSubOrgan, SynthVangelis, SynthGlassChoir,
    SynthSpace, SynthReverbTone, SynthShimmer, SynthShimmerColor, SynthTone, SynthRes,
    SynthDrive, SynthDriveBias, SynthWarp, SynthWarpRate, SynthDelay, SynthDelayTime, SynthMix,
    HarmMode, HarmKey, HarmScale, HarmIntervals, HarmSnap, HarmMix,
    InputGainDb, OctaveShift, VelocityMode, SustainHold, SplitZone, InputProfile, BassOctave,
    ScaleType, ScaleRoot, HexStringMpe, StudioMode, InputChannelMode,
    StrMode0, StrMode1, StrMode2, StrMode3, StrMode4, StrMode5,
    PitchQuantize, SynthSplicer, SynthSplicerMode, DryLevel, SynthSwell, SynthGlide, SynthBpm, BassSplit, PadFreeze,
    Count
};

constexpr size_t kNumParams = static_cast<size_t>(ParamId::Count);
enum class ParamKind : uint8_t { Float, Int, Bool, Choice };

struct ParamSpec {
    ParamId id;
    const char* key;
    const char* title;
    ParamKind kind;
    float minVal, maxVal, step, defVal;
    const char* const* choices;
    uint8_t numChoices;

    constexpr float parse(float raw) const noexcept {
        if (!(raw >= -1e9f && raw <= 1e9f)) return defVal;
        const float c = std::clamp(raw, minVal, maxVal);
        if (kind == ParamKind::Bool) return static_cast<float>(c >= 0.5f);
        if (kind == ParamKind::Int || kind == ParamKind::Choice) return static_cast<float>(static_cast<int>(c + 0.5f - static_cast<float>(c < 0.0f)));
        return c;
    }
};

namespace choices {
inline constexpr const char* kInputMode[]   = {"Guitar", "Vocal"};
inline constexpr const char* kTrackMode[]   = {"Poly (6 Strings)", "Mono (Lead)"};
inline constexpr const char* kTuning[]      = {"Standard", "Drop D", "Eb Standard", "D Standard", "Drop C", "DADGAD", "Open D", "Open G", "FACGCE", "Custom"};
inline constexpr const char* kBendMode[]    = {"Off (Quantized)", "Standard MIDI", "MPE (Polyphonic)"};
inline constexpr const char* kBendRange[]   = {"+/- 2 st", "+/- 12 st", "+/- 48 st (MPE)"};
inline constexpr const char* kDeadzone[]    = {"Off (Raw)", "Tight (12 ct)", "Smart (18 ct)", "Firm (25 ct)"};
inline constexpr const char* kPressure[]    = {"Off", "Dynamics", "Bow Swell"};
inline constexpr const char* kLegacyPatch[] = {"Off (MIDI Only)", "Tape", "Bowed", "Organ", "Brass", "Glass"};
inline constexpr const char* kHarmMode[]    = {"Off", "3rd", "5th", "Oct Halo", "Power 5th", "Triad", "Open Fifths", "Velvet 9th", "Custom", "Choir Below", "Close Choir"};
inline constexpr const char* kNotes12[]     = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};
inline constexpr const char* kHarmScale[]   = {"Major", "Minor", "Lydian", "Dorian", "Mixolydian", "Pent Maj", "Pent Min"};
inline constexpr const char* kOctave[]      = {"-2 Oct", "-1 Oct", "0 (Guitar)", "+1 Oct", "+2 Oct"};
inline constexpr const char* kVelocity[]    = {"Natural", "Expressive", "Punchy", "Fixed (100)"};
inline constexpr const char* kSplitZone[]   = {"Full Neck", "Bass <= D3", "Upper >= G3"};
inline constexpr const char* kInProfile[]   = {"Clean DI", "Crunch / Drive", "Acoustic"};
inline constexpr const char* kScaleLock[]   = {"Off (Chromatic)", "Major", "Minor", "Pent Maj", "Pent Min", "Blues", "Dorian", "Mixolydian"};
inline constexpr const char* kInChan[]      = {"Auto", "L + R", "Ch 1", "Ch 2"};
inline constexpr const char* kStrMode[]     = {"Normal", "-1 Oct", "+1 Oct", "Mute"};
inline constexpr const char* kQuantize[]    = {"Off", "Soft", "Lock"};
inline constexpr const char* kSplicer[]     = {"Trance", "Techno", "Slicer", "Phaser", "Arp"};
} // namespace choices

#define FM_CHOICE(arr) choices::arr, static_cast<uint8_t>(sizeof(choices::arr) / sizeof(choices::arr[0]))

inline constexpr std::array<ParamSpec, kNumParams> kParamSpecs{{
    {ParamId::InputMode,         "inputMode",         "Input Mode",            ParamKind::Choice,   0.f,    1.f, 1.f,     0.f, FM_CHOICE(kInputMode)},
    {ParamId::TrackingMode,      "trackingMode",      "Tracking Mode",         ParamKind::Choice,   0.f,    1.f, 1.f,     0.f, FM_CHOICE(kTrackMode)},
    {ParamId::NoiseGateDb,       "noiseGateDb",       "Noise Gate (dB)",       ParamKind::Float,  -75.f,  -18.f, 0.5f, -58.5f, nullptr, 0},
    {ParamId::Sensitivity,       "sensitivity",       "Sensitivity",           ParamKind::Float,    0.f,    1.f, 0.01f,  0.5f, nullptr, 0},
    {ParamId::TuningRange,       "tuningRange",       "Guitar Tuning",         ParamKind::Choice,   0.f,    9.f, 1.f,     0.f, FM_CHOICE(kTuning)},
    {ParamId::OpenMidi0,         "openMidi0",         "String 6 Open Note",    ParamKind::Int,     36.f,   76.f, 1.f,    40.f, nullptr, 0},
    {ParamId::OpenMidi1,         "openMidi1",         "String 5 Open Note",    ParamKind::Int,     36.f,   76.f, 1.f,    45.f, nullptr, 0},
    {ParamId::OpenMidi2,         "openMidi2",         "String 4 Open Note",    ParamKind::Int,     36.f,   76.f, 1.f,    50.f, nullptr, 0},
    {ParamId::OpenMidi3,         "openMidi3",         "String 3 Open Note",    ParamKind::Int,     36.f,   76.f, 1.f,    55.f, nullptr, 0},
    {ParamId::OpenMidi4,         "openMidi4",         "String 2 Open Note",    ParamKind::Int,     36.f,   76.f, 1.f,    59.f, nullptr, 0},
    {ParamId::OpenMidi5,         "openMidi5",         "String 1 Open Note",    ParamKind::Int,     36.f,   76.f, 1.f,    64.f, nullptr, 0},
    {ParamId::BendMode,          "bendMode",          "Pitch Bend Mode",       ParamKind::Choice,   0.f,    2.f, 1.f,     2.f, FM_CHOICE(kBendMode)},
    {ParamId::BendRange,         "bendRange",         "Pitch Bend Range",      ParamKind::Choice,   0.f,    2.f, 1.f,     2.f, FM_CHOICE(kBendRange)},
    {ParamId::BendDeadzone,      "bendDeadzone",      "Bend Deadzone",         ParamKind::Choice,   0.f,    3.f, 1.f,     2.f, FM_CHOICE(kDeadzone)},
    {ParamId::MidiChannel,       "midiChannel",       "MIDI Channel",          ParamKind::Int,      1.f,   16.f, 1.f,     1.f, nullptr, 0},
    {ParamId::EmitTimbre,        "emitTimbre",        "MPE Slide (CC74)",      ParamKind::Bool,     0.f,    1.f, 1.f,     1.f, nullptr, 0},
    {ParamId::EmitPressure,      "emitPressure",      "MPE Pressure",          ParamKind::Choice,   0.f,    2.f, 1.f,     0.f, FM_CHOICE(kPressure)},
    {ParamId::VirtualMpeOut,     "virtualMpeOut",     "CoreMIDI MPE Out",      ParamKind::Bool,     0.f,    1.f, 1.f,     1.f, nullptr, 0},
    {ParamId::DryThru,           "dryThru",           "Dry Guitar Thru",       ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::SpeakerSafe,       "speakerSafe",       "Speaker Safe",          ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::PreviewSynthPatch, "previewSynthPatch", "Built-In Synth",        ParamKind::Choice,   0.f,    5.f, 1.f,     0.f, FM_CHOICE(kLegacyPatch)},
    {ParamId::SynthMkgee,        "synthMkgee",        "Voice: Tape",           ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::SynthSigur,        "synthSigur",        "Voice: Bowed",          ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::SynthSubOrgan,     "synthSubOrgan",     "Voice: Organ",          ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::SynthVangelis,     "synthVangelis",     "Voice: Brass",          ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::SynthGlassChoir,   "synthGlassChoir",   "Voice: Glass",          ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::SynthSpace,        "synthSpace",        "Synth Space",           ParamKind::Float,    0.f,    1.f, 0.01f, 0.58f, nullptr, 0},
    {ParamId::SynthReverbTone,   "synthReverbTone",   "Synth Reverb Tone",     ParamKind::Float,    0.f,    1.f, 0.01f, 0.52f, nullptr, 0},
    {ParamId::SynthShimmer,      "synthShimmer",      "Synth Shimmer",         ParamKind::Float,    0.f,    1.f, 0.01f, 0.45f, nullptr, 0},
    {ParamId::SynthShimmerColor, "synthShimmerColor", "Synth Shimmer Color",   ParamKind::Float,    0.f,    1.f, 0.01f, 0.55f, nullptr, 0},
    {ParamId::SynthTone,         "synthTone",         "Synth Tone",            ParamKind::Float,    0.f,    1.f, 0.01f, 0.72f, nullptr, 0},
    {ParamId::SynthRes,          "synthRes",          "Synth Filter Res",      ParamKind::Float,    0.f,    1.f, 0.01f, 0.18f, nullptr, 0},
    {ParamId::SynthDrive,        "synthDrive",        "Synth Drive",           ParamKind::Float,    0.f,    1.f, 0.01f, 0.30f, nullptr, 0},
    {ParamId::SynthDriveBias,    "synthDriveBias",    "Synth Drive Char",      ParamKind::Float,    0.f,    1.f, 0.01f, 0.35f, nullptr, 0},
    {ParamId::SynthWarp,         "synthWarp",         "Synth Warp",            ParamKind::Float,    0.f,    1.f, 0.01f, 0.45f, nullptr, 0},
    {ParamId::SynthWarpRate,     "synthWarpRate",     "Synth Warp Rate",       ParamKind::Float,    0.f,    1.f, 0.01f, 0.42f, nullptr, 0},
    {ParamId::SynthDelay,        "synthDelay",        "Synth Delay",           ParamKind::Float,    0.f,    1.f, 0.01f, 0.32f, nullptr, 0},
    {ParamId::SynthDelayTime,    "synthDelayTime",    "Synth Delay Time",      ParamKind::Float,    0.f,    1.f, 0.01f, 0.45f, nullptr, 0},
    {ParamId::SynthMix,          "synthMix",          "Synth Mix",             ParamKind::Float,    0.f,    1.f, 0.01f, 1.00f, nullptr, 0},
    {ParamId::HarmMode,          "harmMode",          "Harmonizer Mode",       ParamKind::Choice,   0.f,   10.f, 1.f,     0.f, FM_CHOICE(kHarmMode)},
    {ParamId::HarmKey,           "harmKey",           "Harmonizer Key",        ParamKind::Choice,   0.f,   11.f, 1.f,     4.f, FM_CHOICE(kNotes12)},
    {ParamId::HarmScale,         "harmScale",         "Harmonizer Scale",      ParamKind::Choice,   0.f,    6.f, 1.f,     0.f, FM_CHOICE(kHarmScale)},
    {ParamId::HarmIntervals,     "harmIntervals",     "Harmonizer Intervals",  ParamKind::Int,      0.f, 1023.f, 1.f,     0.f, nullptr, 0},
    {ParamId::HarmSnap,          "harmSnap",          "Harmonizer Snap",       ParamKind::Bool,     0.f,    1.f, 1.f,     1.f, nullptr, 0},
    {ParamId::HarmMix,           "harmMix",           "Harmonizer Mix",        ParamKind::Float,    0.f,    1.f, 0.01f, 0.76f, nullptr, 0},
    {ParamId::InputGainDb,       "inputGainDb",       "Input Gain (dB)",       ParamKind::Float,  -18.f,   24.f, 0.5f,   0.f, nullptr, 0},
    {ParamId::OctaveShift,       "octaveShift",       "Octave Shift",          ParamKind::Choice,   0.f,    4.f, 1.f,     2.f, FM_CHOICE(kOctave)},
    {ParamId::VelocityMode,      "velocityMode",      "Velocity Feel",         ParamKind::Choice,   0.f,    3.f, 1.f,     0.f, FM_CHOICE(kVelocity)},
    {ParamId::SustainHold,       "sustainHold",       "Sustain Hold",          ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::SplitZone,         "splitZone",         "Neck Split Zone",       ParamKind::Choice,   0.f,    2.f, 1.f,     0.f, FM_CHOICE(kSplitZone)},
    {ParamId::InputProfile,      "inputProfile",      "Input Profile",         ParamKind::Choice,   0.f,    2.f, 1.f,     0.f, FM_CHOICE(kInProfile)},
    {ParamId::BassOctave,        "bassOctave",        "Bass Octave (-1)",      ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::ScaleType,         "scaleType",         "Scale Lock",            ParamKind::Choice,   0.f,    7.f, 1.f,     0.f, FM_CHOICE(kScaleLock)},
    {ParamId::ScaleRoot,         "scaleRoot",         "Scale Key",             ParamKind::Choice,   0.f,   11.f, 1.f,     0.f, FM_CHOICE(kNotes12)},
    {ParamId::HexStringMpe,      "hexStringMpe",      "Hex String MPE",        ParamKind::Bool,     0.f,    1.f, 1.f,     1.f, nullptr, 0},
    {ParamId::StudioMode,        "studioMode",        "Studio Mode (+12ms)",   ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::InputChannelMode,  "inputChannelMode",  "Input Channel",         ParamKind::Choice,   0.f,    3.f, 1.f,     0.f, FM_CHOICE(kInChan)},
    {ParamId::StrMode0,          "strMode0",          "String 1 (E2) Mode",    ParamKind::Choice,   0.f,    3.f, 1.f,     0.f, FM_CHOICE(kStrMode)},
    {ParamId::StrMode1,          "strMode1",          "String 2 (A2) Mode",    ParamKind::Choice,   0.f,    3.f, 1.f,     0.f, FM_CHOICE(kStrMode)},
    {ParamId::StrMode2,          "strMode2",          "String 3 (D3) Mode",    ParamKind::Choice,   0.f,    3.f, 1.f,     0.f, FM_CHOICE(kStrMode)},
    {ParamId::StrMode3,          "strMode3",          "String 4 (G3) Mode",    ParamKind::Choice,   0.f,    3.f, 1.f,     0.f, FM_CHOICE(kStrMode)},
    {ParamId::StrMode4,          "strMode4",          "String 5 (B3) Mode",    ParamKind::Choice,   0.f,    3.f, 1.f,     0.f, FM_CHOICE(kStrMode)},
    {ParamId::StrMode5,          "strMode5",          "String 6 (E4) Mode",    ParamKind::Choice,   0.f,    3.f, 1.f,     0.f, FM_CHOICE(kStrMode)},
    {ParamId::PitchQuantize,     "pitchQuantize",     "Pitch Quantize",        ParamKind::Choice,   0.f,    2.f, 1.f,     0.f, FM_CHOICE(kQuantize)},
    {ParamId::SynthSplicer,      "synthSplicer",      "Synth Splicer",         ParamKind::Float,    0.f,    1.f, 0.01f,  0.f, nullptr, 0},
    {ParamId::SynthSplicerMode,  "synthSplicerMode",  "Splicer Pulse",         ParamKind::Choice,   0.f,    4.f, 1.f,     2.f, FM_CHOICE(kSplicer)},
    {ParamId::DryLevel,          "dryLevel",          "Dry Monitor Level",     ParamKind::Float,    0.f,    1.f, 0.01f,  0.f, nullptr, 0},
    {ParamId::SynthSwell,        "synthSwell",        "Synth Swell",           ParamKind::Float,    0.f,    1.f, 0.01f,  0.f, nullptr, 0},
    {ParamId::SynthGlide,        "synthGlide",        "Synth Glide",           ParamKind::Float,    0.f,    1.f, 0.01f,  0.f, nullptr, 0},
    {ParamId::SynthBpm,          "synthBpm",          "Synth BPM",             ParamKind::Float,   60.f,  180.f, 1.f,   132.f, nullptr, 0},
    {ParamId::BassSplit,         "bassSplit",         "Bass Split",            ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
    {ParamId::PadFreeze,         "padFreeze",         "Pad Freeze",            ParamKind::Bool,     0.f,    1.f, 1.f,     0.f, nullptr, 0},
}};

#undef FM_CHOICE

struct TuningSpec { const char* name; const char* badge; std::array<int, 6> openMidi; };
inline constexpr std::array<TuningSpec, 9> kTunings{{
    {"Standard", "EADGBE", {{40, 45, 50, 55, 59, 64}}}, {"Drop D", "DADGBE", {{38, 45, 50, 55, 59, 64}}},
    {"Eb Standard", "Eb", {{39, 44, 49, 54, 58, 63}}},  {"D Standard", "DGCFAD", {{38, 43, 48, 53, 57, 62}}},
    {"Drop C", "CGCFAD", {{36, 43, 48, 53, 57, 62}}},   {"DADGAD", "DADGAD", {{38, 45, 50, 55, 57, 62}}},
    {"Open D", "DADF#AD", {{38, 45, 50, 54, 57, 62}}},  {"Open G", "DGDGBD", {{38, 43, 50, 55, 59, 62}}},
    {"FACGCE", "FACGCE", {{41, 45, 48, 55, 60, 64}}}}};

struct SoundscapeSpec {
    const char* name;
    bool vocal;
    uint8_t layerMask;
    float space, shimmer, tone, drive, warp, delay, mix, warpRate, res, shimmerColor, driveBias, delayTime, reverbTone;
    uint8_t hMode, hKey, hScale;
    uint16_t hIntervals;
    bool hSnap;
    float hMix;
    bool spkSafe;
    uint8_t inProf, velMode, pressMode;
    float gateDb, sens;
};

inline constexpr std::array<SoundscapeSpec, 8> kSoundscapes{{
    {"tape deck",     false, 0x01u, 0.44f, 0.14f, 0.64f, 0.56f, 0.58f, 0.30f, 1.00f, 0.38f, 0.20f, 0.42f, 0.25f, 0.45f, 0.44f,  0, 4, 0,   0u, true, 0.72f, false, 0, 0, 1, -58.5f, 0.50f},
    {"still water",   false, 0x02u, 0.72f, 0.34f, 0.72f, 0.18f, 0.44f, 0.38f, 1.00f, 0.26f, 0.15f, 0.50f, 0.20f, 0.58f, 0.54f,  0, 4, 0,   0u, true, 0.72f, false, 0, 0, 2, -58.5f, 0.50f},
    {"warm organ",    false, 0x05u, 0.52f, 0.12f, 0.68f, 0.38f, 0.40f, 0.22f, 1.00f, 0.34f, 0.16f, 0.40f, 0.22f, 0.42f, 0.46f,  0, 4, 0,   0u, true, 0.72f, false, 0, 0, 1, -58.5f, 0.50f},
    {"velvet ninth",  false, 0x11u, 0.72f, 0.62f, 0.70f, 0.42f, 0.52f, 0.42f, 1.00f, 0.44f, 0.24f, 0.64f, 0.30f, 0.50f, 0.56f,  7, 4, 0, 160u, true, 0.74f, false, 0, 1, 1, -58.5f, 0.50f},
    {"brass horizon", false, 0x0Cu, 0.78f, 0.42f, 0.66f, 0.34f, 0.48f, 0.36f, 1.00f, 0.30f, 0.28f, 0.58f, 0.36f, 0.52f, 0.58f,  4, 4, 0,  96u, true, 0.72f, false, 0, 0, 2, -58.5f, 0.50f},
    {"open air",      false, 0x03u, 0.58f, 0.42f, 0.68f, 0.22f, 0.30f, 0.24f, 0.88f, 0.30f, 0.14f, 0.48f, 0.30f, 0.38f, 0.52f,  3, 4, 0,  64u, true, 0.58f, true,  2, 1, 1, -58.0f, 0.50f},
    {"vocal choir",   true,  0x14u, 0.70f, 0.34f, 0.78f, 0.16f, 0.38f, 0.26f, 0.94f, 0.28f, 0.12f, 0.52f, 0.18f, 0.46f, 0.62f,  9, 4, 0, 261u, true, 0.80f, true,  2, 0, 1, -54.0f, 0.55f},
    {"vocal bloom",   true,  0x12u, 0.82f, 0.56f, 0.74f, 0.14f, 0.44f, 0.34f, 0.96f, 0.30f, 0.14f, 0.66f, 0.20f, 0.54f, 0.70f, 10, 4, 0, 776u, true, 0.78f, true,  2, 0, 2, -54.0f, 0.55f},
}};

inline float softLimitMaster(float x) noexcept {
    const float ax = std::abs(x);
    if (ax <= 0.85f) return x;
    return std::copysign(0.85f + 0.13f * std::tanh((ax - 0.85f) * (1.0f / 0.13f)), x);
}

inline void formatMidiNote(int midi, char* out8) noexcept {
    const int m = std::clamp(midi, 0, 127);
    std::snprintf(out8, 8, "%s%d", choices::kNotes12[m % 12], (m / 12) - 1);
}

inline bool detectChordText(const int* notes, int count, char* out16) noexcept {
    out16[0] = '\0';
    if (count <= 0) return false;
    if (count == 1) { formatMidiNote(notes[0], out16); return true; }
    int bass = 127;
    uint16_t pcMask = 0u;
    for (int i = 0; i < count; ++i) {
        const int n = std::clamp(notes[i], 0, 127);
        bass = std::min(bass, n);
        pcMask = static_cast<uint16_t>(pcMask | (1u << (n % 12)));
    }
    const int nPc = __builtin_popcount(pcMask), bassPc = bass % 12;
    if (nPc == 1) { std::snprintf(out16, 16, "%s oct", choices::kNotes12[bassPc]); return true; }
    if (nPc == 2) {
        if ((pcMask >> ((bassPc + 7) % 12)) & 1u) { std::snprintf(out16, 16, "%s5", choices::kNotes12[bassPc]); return true; }
        if ((pcMask >> ((bassPc + 5) % 12)) & 1u) { std::snprintf(out16, 16, "%s5", choices::kNotes12[(bassPc + 5) % 12]); return true; }
    }
    struct Tmpl { uint16_t req, opt; const char* suf; float bonus; };
    static constexpr Tmpl kTmpls[] = {
        {0x091u, 0x000u, "", 0.20f}, {0x089u, 0x000u, "m", 0.20f}, {0x891u, 0x004u, "maj7", 0.34f}, {0x489u, 0x004u, "m7", 0.34f},
        {0x491u, 0x004u, "7", 0.32f}, {0x095u, 0x000u, "add9", 0.30f}, {0x0A1u, 0x000u, "sus4", 0.14f}, {0x085u, 0x000u, "sus2", 0.14f},
        {0x291u, 0x000u, "6", 0.24f}, {0x289u, 0x000u, "m6", 0.24f}, {0x049u, 0x200u, "dim", 0.18f}};
    float bestSc = -1e9f;
    int bestRoot = bassPc;
    const char* bestSuf = "";
    for (int r = 0; r < 12; ++r) {
        const uint16_t rel = static_cast<uint16_t>(((pcMask >> r) | (pcMask << (12 - r))) & 0x0FFFu);
        for (const auto& t : kTmpls) {
            if ((rel & t.req) != t.req) continue;
            const uint16_t extra = static_cast<uint16_t>(rel & ~(t.req | t.opt));
            const float sc = static_cast<float>(__builtin_popcount(t.req)) * 1.1f + t.bonus - static_cast<float>(__builtin_popcount(extra)) * 1.4f + 0.45f * static_cast<float>(r == bassPc);
            if (sc > bestSc) { bestSc = sc; bestRoot = r; bestSuf = t.suf; }
        }
    }
    if (bestSc < 1.5f) { formatMidiNote(bass, out16); return true; }
    if (bestRoot != bassPc) std::snprintf(out16, 16, "%s%s/%s", choices::kNotes12[bestRoot], bestSuf, choices::kNotes12[bassPc]);
    else std::snprintf(out16, 16, "%s%s", choices::kNotes12[bestRoot], bestSuf);
    return true;
}

struct AutoKeyTracker {
    std::array<float, 12> hist{};
    int root{4};
    bool minor{false}, valid{false};

    void step(const int* activeMidis, const float* activeVels, int count) noexcept {
        for (float& h : hist) h *= 0.992f;
        for (int i = 0; i < count; ++i) hist[static_cast<size_t>(std::clamp(activeMidis[i], 0, 127) % 12)] += 0.25f + 0.75f * activeVels[i];
        float total = 0.0f;
        for (float h : hist) total += h;
        if (total < 4.5f) return;

        static constexpr float kMaj[12] = {6.35f, 2.23f, 3.48f, 2.33f, 4.38f, 4.09f, 2.52f, 5.19f, 2.39f, 3.66f, 2.29f, 2.88f};
        static constexpr float kMin[12] = {6.33f, 2.68f, 3.52f, 5.38f, 2.60f, 3.53f, 2.54f, 4.75f, 3.98f, 2.69f, 3.34f, 3.17f};
        float best = -1e9f;
        for (int r = 0; r < 12; ++r) {
            float sMaj = 0.0f, sMin = 0.0f;
            for (int p = 0; p < 12; ++p) { const float w = hist[static_cast<size_t>((r + p) % 12)]; sMaj += w * kMaj[p]; sMin += w * kMin[p]; }
            sMaj *= 1.0f + 0.04f * static_cast<float>(r == root && !minor);
            sMin *= 1.0f + 0.04f * static_cast<float>(r == root && minor);
            if (sMaj > best) { best = sMaj; root = r; minor = false; valid = true; }
            if (sMin > best) { best = sMin; root = r; minor = true;  valid = true; }
        }
    }
};

} // namespace fretmidi
