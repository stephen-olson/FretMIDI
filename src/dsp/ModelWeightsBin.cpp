#include "dsp/ModelWeights.h"
#include "ModelWeightsPaths.h"

extern "C" {
extern const uint8_t fm_primary_start[];
extern const uint8_t fm_primary_end[];
#if FRETMIDI_HAS_AUX0
extern const uint8_t fm_aux0_start[];
extern const uint8_t fm_aux0_end[];
#endif
#if FRETMIDI_HAS_AUX1
extern const uint8_t fm_aux1_start[];
extern const uint8_t fm_aux1_end[];
#endif
}

#if defined(__APPLE__)
__asm__(
    ".section __DATA,__const\n"
    ".p2align 4\n"
    ".globl _fm_primary_start\n"
    "_fm_primary_start:\n"
    ".incbin \"" FRETMIDI_PRIMARY_BIN "\"\n"
    ".globl _fm_primary_end\n"
    "_fm_primary_end:\n"
);

#if FRETMIDI_HAS_AUX0
__asm__(
    ".section __DATA,__const\n"
    ".p2align 4\n"
    ".globl _fm_aux0_start\n"
    "_fm_aux0_start:\n"
    ".incbin \"" FRETMIDI_AUX0_BIN "\"\n"
    ".globl _fm_aux0_end\n"
    "_fm_aux0_end:\n"
);
#endif

#if FRETMIDI_HAS_AUX1
__asm__(
    ".section __DATA,__const\n"
    ".p2align 4\n"
    ".globl _fm_aux1_start\n"
    "_fm_aux1_start:\n"
    ".incbin \"" FRETMIDI_AUX1_BIN "\"\n"
    ".globl _fm_aux1_end\n"
    "_fm_aux1_end:\n"
);
#endif
#else
__asm__(
    ".section .rodata\n"
    ".p2align 4\n"
    ".globl fm_primary_start\n"
    "fm_primary_start:\n"
    ".incbin \"" FRETMIDI_PRIMARY_BIN "\"\n"
    ".globl fm_primary_end\n"
    "fm_primary_end:\n"
);

#if FRETMIDI_HAS_AUX0
__asm__(
    ".section .rodata\n"
    ".p2align 4\n"
    ".globl fm_aux0_start\n"
    "fm_aux0_start:\n"
    ".incbin \"" FRETMIDI_AUX0_BIN "\"\n"
    ".globl fm_aux0_end\n"
    "fm_aux0_end:\n"
);
#endif

#if FRETMIDI_HAS_AUX1
__asm__(
    ".section .rodata\n"
    ".p2align 4\n"
    ".globl fm_aux1_start\n"
    "fm_aux1_start:\n"
    ".incbin \"" FRETMIDI_AUX1_BIN "\"\n"
    ".globl fm_aux1_end\n"
    "fm_aux1_end:\n"
);
#endif
#endif

namespace fretmidi {

const uint8_t* const MODEL_WEIGHTS_DATA = fm_primary_start;
const size_t MODEL_WEIGHTS_SIZE = static_cast<size_t>(fm_primary_end - fm_primary_start);

#if FRETMIDI_HAS_AUX0
const uint8_t* const AUX_WEIGHTS_0_DATA = fm_aux0_start;
const size_t AUX_WEIGHTS_0_SIZE = static_cast<size_t>(fm_aux0_end - fm_aux0_start);
#else
const uint8_t* const AUX_WEIGHTS_0_DATA = nullptr;
const size_t AUX_WEIGHTS_0_SIZE = 0;
#endif

#if FRETMIDI_HAS_AUX1
const uint8_t* const AUX_WEIGHTS_1_DATA = fm_aux1_start;
const size_t AUX_WEIGHTS_1_SIZE = static_cast<size_t>(fm_aux1_end - fm_aux1_start);
#else
const uint8_t* const AUX_WEIGHTS_1_DATA = nullptr;
const size_t AUX_WEIGHTS_1_SIZE = 0;
#endif

}  // namespace fretmidi
