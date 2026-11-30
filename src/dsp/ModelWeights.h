#pragma once
// Lightweight declarations backed by instant Mach-O .incbin embedding in src/dsp/ModelWeightsBin.cpp
#include <cstddef>
#include <cstdint>

namespace fretmidi {

extern const uint8_t* const MODEL_WEIGHTS_DATA;
extern const size_t MODEL_WEIGHTS_SIZE;

extern const uint8_t* const AUX_WEIGHTS_0_DATA;
extern const size_t AUX_WEIGHTS_0_SIZE;

extern const uint8_t* const AUX_WEIGHTS_1_DATA;
extern const size_t AUX_WEIGHTS_1_SIZE;

}  // namespace fretmidi
