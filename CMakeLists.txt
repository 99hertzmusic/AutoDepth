cmake_minimum_required(VERSION 3.24)

set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS version")
set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64" CACHE STRING "Universal binary")
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")   # self-contained Windows build, no VC++ redist needed

project(AutoDepth VERSION 1.0.0)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(AUTODEPTH_BUILD_TEST "Build the offline test app" OFF)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/JUCE/CMakeLists.txt")
    add_subdirectory(JUCE)
else()
    include(FetchContent)
    FetchContent_Declare(JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG        8.0.13
        GIT_SHALLOW    TRUE)
    FetchContent_MakeAvailable(JUCE)
endif()

# Audio effect (aufx ADep Hz99 / VST3 Fx Spatial). Stereo or mono.
juce_add_plugin(AutoDepth
    COMPANY_NAME "99Hertz"
    BUNDLE_ID "com.99hertz.autodepth"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD OFF
    PLUGIN_MANUFACTURER_CODE Hz99
    PLUGIN_CODE ADep
    FORMATS VST3 AU
    AU_MAIN_TYPE kAudioUnitType_Effect
    VST3_CATEGORIES Fx Spatial
    PRODUCT_NAME "AutoDepth"
)

juce_add_binary_data(AutoDepthData SOURCES
    Resources/Fonts/BarlowCondensed-Bold.ttf
    Resources/Fonts/BarlowCondensed-SemiBold.ttf
    Resources/Fonts/BarlowCondensed-Medium.ttf
    Resources/Fonts/ShareTechMono-Regular.ttf)
set_target_properties(AutoDepthData PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(AUTODEPTH_SOURCES
    Source/PluginProcessor.cpp
    Source/PluginEditor.cpp
    Source/Licence/Licence.cpp
    Source/Licence/tweetnacl.c)

target_sources(AutoDepth PRIVATE ${AUTODEPTH_SOURCES})
target_compile_definitions(AutoDepth PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_compile_features(AutoDepth PUBLIC cxx_std_17)
target_link_libraries(AutoDepth
    PRIVATE AutoDepthData juce::juce_audio_utils juce::juce_dsp juce::juce_cryptography
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)

# Offline test: depth cues, low end, clicks, mono, CPU, allocations, the master link, state, UI snapshots, demo.
if(AUTODEPTH_BUILD_TEST)
    juce_add_console_app(AutoDepthTest PRODUCT_NAME "AutoDepthTest")
    target_sources(AutoDepthTest PRIVATE Test/Main.cpp ${AUTODEPTH_SOURCES})
    target_compile_definitions(AutoDepthTest PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_STANDALONE_APPLICATION=1
        AUTODEPTH_TEST=1 JucePlugin_VersionString="1.0.0" JucePlugin_Name="AutoDepth" JUCE_MODAL_LOOPS_PERMITTED=1)
    target_compile_features(AutoDepthTest PRIVATE cxx_std_17)
    target_link_libraries(AutoDepthTest PRIVATE AutoDepthData juce::juce_audio_utils juce::juce_dsp juce::juce_cryptography juce::juce_recommended_config_flags)
endif()
