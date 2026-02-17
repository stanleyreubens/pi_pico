#!/bin/bash
# Setup script for Pico 2W TensorFlow Lite Micro project

set -e

echo "=== Pico 2W TFLite Micro Setup ==="

# Check for Pico SDK
if [ -z "$PICO_SDK_PATH" ]; then
    echo "ERROR: PICO_SDK_PATH not set"
    echo "Please set it: export PICO_SDK_PATH=/path/to/pico-sdk"
    exit 1
fi
echo "Using Pico SDK at: $PICO_SDK_PATH"

# Copy pico_sdk_import.cmake
if [ ! -f "pico_sdk_import.cmake" ]; then
    echo "Copying pico_sdk_import.cmake..."
    # Try the standard location first, then fallback to external/
    if [ -f "$PICO_SDK_PATH/pico_sdk_import.cmake" ]; then
        cp "$PICO_SDK_PATH/pico_sdk_import.cmake" .
    elif [ -f "$PICO_SDK_PATH/external/pico_sdk_import.cmake" ]; then
        cp "$PICO_SDK_PATH/external/pico_sdk_import.cmake" .
    else
        echo "ERROR: Could not find pico_sdk_import.cmake in Pico SDK"
        echo "Tried: $PICO_SDK_PATH/pico_sdk_import.cmake"
        echo "Tried: $PICO_SDK_PATH/external/pico_sdk_import.cmake"
        exit 1
    fi
fi

# Download pico-tflmicro (TensorFlow Lite Micro for Pico)
if [ ! -d "third_party/pico-tflmicro" ]; then
    echo "Downloading pico-tflmicro (TFLite Micro for Pico)..."
    mkdir -p third_party
    cd third_party

    # Clone pico-tflmicro - pre-built TFLite Micro for Raspberry Pi Pico
    git clone --depth 1 https://github.com/raspberrypi/pico-tflmicro.git

    cd ..
fi

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To build:"
echo "  mkdir build && cd build"
echo "  cmake .."
echo "  make -j4"
echo ""
echo "To flash to Pico 2W:"
echo "  1. Hold BOOTSEL button and connect USB"
echo "  2. Copy build/audio_classifier.uf2 to RPI-RP2 drive"
echo ""
