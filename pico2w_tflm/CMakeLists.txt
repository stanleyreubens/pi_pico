cmake_minimum_required(VERSION 3.13)

# Initialize pico_sdk from installed location
set(PICO_SDK_PATH $ENV{PICO_SDK_PATH})
set(PICO_BOARD pico2_w)

include(pico_sdk_import.cmake)

project(audio_classifier C CXX ASM)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

pico_sdk_init()

# Add pico-tflmicro library
add_subdirectory(third_party/pico-tflmicro)

# Main application
add_executable(audio_classifier
    src/main.cpp
    src/audio_features.cpp
)

target_include_directories(audio_classifier PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/model
)

target_link_libraries(audio_classifier
    pico_stdlib
    pico_cyw43_arch_none
    hardware_timer
    hardware_adc
    pico-tflmicro
)

# Enable USB output, disable UART output
pico_enable_stdio_usb(audio_classifier 1)
pico_enable_stdio_uart(audio_classifier 0)

# Create UF2 file for flashing
pico_add_extra_outputs(audio_classifier)
