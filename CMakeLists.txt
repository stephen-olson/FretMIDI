cmake_minimum_required(VERSION 3.22)
project(FretMIDI VERSION 15.0.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use an existing local JUCE checkout via -DJUCE_PATH=/path/to/JUCE, or fetch JUCE 8 automatically
set(JUCE_PATH "" CACHE PATH "Optional path to an existing local JUCE checkout")
if(JUCE_PATH AND EXISTS "${JUCE_PATH}/CMakeLists.txt")
    add_subdirectory("${JUCE_PATH}" "${CMAKE_BINARY_DIR}/juce_build")
else()
    include(FetchContent)
    FetchContent_Declare(
        JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG        8.0.6
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(JUCE)
endif()

juce_add_binary_data(FretMIDIFonts
    SOURCES
        assets/fonts/SpaceGroteskRegular.ttf
        assets/fonts/SpaceGroteskMedium.ttf
        assets/fonts/SpaceGroteskSemiBold.ttf
        assets/fonts/SpaceGroteskBold.ttf
)

# ============================================================================
# Ableton Live VST3 + Standalone Plugin (Audio Effect with VST3 MIDI Event Out)
# ============================================================================
juce_add_plugin(FretMIDI
    COMPANY_NAME "FretMIDI"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT TRUE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE
    PLUGIN_MANUFACTURER_CODE Frmd
    PLUGIN_CODE Frm1
    FORMATS VST3 Standalone
    PRODUCT_NAME "FretMIDI"
    MICROPHONE_PERMISSION_ENABLED TRUE
    MICROPHONE_PERMISSION_TEXT "Felt needs microphone or audio interface input to track your guitar in real time."
)

target_sources(FretMIDI PRIVATE
    src/PluginProcessor.cpp
    src/PluginEditor.cpp
    src/dsp/ModelWeightsBin.cpp
)

set(FRETMIDI_PRIMARY_BIN "${CMAKE_CURRENT_SOURCE_DIR}/checkpoints/titan_v15.fmw")
set(FRETMIDI_AUX0_BIN    "${CMAKE_CURRENT_SOURCE_DIR}/checkpoints/web_v18_aux.fmw")
set(FRETMIDI_AUX1_BIN    "${CMAKE_CURRENT_SOURCE_DIR}/checkpoints/titan_v19_aux1.fmw")
set(FRETMIDI_HAS_AUX0 1)
set(FRETMIDI_HAS_AUX1 1)

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/ModelWeightsPaths.h"
"#pragma once
#define FRETMIDI_PRIMARY_BIN \"${FRETMIDI_PRIMARY_BIN}\"
#define FRETMIDI_AUX0_BIN    \"${FRETMIDI_AUX0_BIN}\"
#define FRETMIDI_AUX1_BIN    \"${FRETMIDI_AUX1_BIN}\"
#define FRETMIDI_HAS_AUX0    ${FRETMIDI_HAS_AUX0}
#define FRETMIDI_HAS_AUX1    ${FRETMIDI_HAS_AUX1}
")
set_source_files_properties(src/dsp/ModelWeightsBin.cpp PROPERTIES
    OBJECT_DEPENDS "${FRETMIDI_PRIMARY_BIN};${FRETMIDI_AUX0_BIN};${FRETMIDI_AUX1_BIN}"
)

target_include_directories(FretMIDI PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_BINARY_DIR}
)

target_compile_definitions(FretMIDI PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    DONT_SET_USING_JUCE_NAMESPACE=1
    ACCELERATE_NEW_LAPACK=1
)

juce_generate_juce_header(FretMIDI)

target_link_libraries(FretMIDI
    PRIVATE
        FretMIDIFonts
        juce::juce_audio_utils
        juce::juce_dsp
        "-framework Accelerate"
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
)

target_compile_options(FretMIDI PUBLIC -Wall -Wextra -Wswitch-enum -Wimplicit-fallthrough -Werror)

if(TARGET FretMIDI_Standalone)
    target_sources(FretMIDI_Standalone PRIVATE
        src/StandaloneBridge.cpp
    )
endif()

# ============================================================================
# Zero-Dependency Headless C++ Parity Tests & Ground-Truth Benchmark CLI
# (Compiles in <2s without JUCE so we can verify C++ engine directly!)
# ============================================================================
add_executable(FretMIDIParityTests tests/ParityAndUnitTests.cpp src/dsp/ModelWeightsBin.cpp)
target_include_directories(FretMIDIParityTests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(FretMIDIParityTests PRIVATE ACCELERATE_NEW_LAPACK=1)
target_compile_options(FretMIDIParityTests PRIVATE -O3 -Wall -Wextra -Wswitch-enum -Wimplicit-fallthrough -Werror)
target_link_libraries(FretMIDIParityTests PRIVATE "-framework Accelerate")

add_executable(FretMIDIBenchCLI tests/BenchCLI.cpp src/dsp/ModelWeightsBin.cpp)
target_include_directories(FretMIDIBenchCLI PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(FretMIDIBenchCLI PRIVATE ACCELERATE_NEW_LAPACK=1)
target_compile_options(FretMIDIBenchCLI PRIVATE -O3 -Wall -Wextra -Wswitch-enum -Wimplicit-fallthrough -Werror)
target_link_libraries(FretMIDIBenchCLI PRIVATE "-framework Accelerate")

juce_add_console_app(FretMIDISnapshot PRODUCT_NAME "FretMIDISnapshot")
target_sources(FretMIDISnapshot PRIVATE
    tests/UISnapshot.cpp
    src/PluginProcessor.cpp
    src/PluginEditor.cpp
    src/dsp/ModelWeightsBin.cpp
)
target_include_directories(FretMIDISnapshot PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR})
target_compile_options(FretMIDISnapshot PRIVATE -Wall -Wextra -Wswitch-enum -Wimplicit-fallthrough -Werror)
target_compile_definitions(FretMIDISnapshot PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_DISPLAY_SPLASH_SCREEN=0
    DONT_SET_USING_JUCE_NAMESPACE=1
    ACCELERATE_NEW_LAPACK=1
    JucePlugin_Name="FretMIDI"
)
juce_generate_juce_header(FretMIDISnapshot)
target_link_libraries(FretMIDISnapshot
    PRIVATE
        FretMIDIFonts
        juce::juce_audio_utils
        juce::juce_dsp
        "-framework Accelerate"
        "-framework CoreMIDI"
    PUBLIC
        juce::juce_recommended_config_flags
)
