# Audio Classifier for Raspberry Pi Pico 2W

TensorFlow Lite Micro implementation for running audio classification inference on Pico 2W.

## Prerequisites

1. **Pico SDK** installed and `PICO_SDK_PATH` environment variable set
2. **ARM GCC toolchain** (`arm-none-eabi-gcc`)
3. **CMake** 3.13+

### macOS Installation

```bash
# Install ARM toolchain
brew install --cask gcc-arm-embedded

# Install Pico SDK
git clone https://github.com/raspberrypi/pico-sdk.git
cd pico-sdk
git submodule update --init
export PICO_SDK_PATH=$(pwd)
```

### Linux Installation

```bash
sudo apt install cmake gcc-arm-none-eabi libnewlib-arm-none-eabi
git clone https://github.com/raspberrypi/pico-sdk.git
cd pico-sdk && git submodule update --init
export PICO_SDK_PATH=$(pwd)
```

## Project Structure

```
pico2w_tflm/
├── CMakeLists.txt          # Build configuration
├── setup.sh                # Setup script
├── src/
│   ├── main.cpp            # Main application
│   └── audio_features.cpp  # Feature extraction
├── include/
│   └── audio_features.h    # Feature extraction header
├── model/
│   └── model_data.h        # TFLite model as C array
└── third_party/
    └── tflite-micro/       # TFLite Micro (downloaded by setup)
```

## Building

```bash
# Run setup (downloads TFLite Micro)
./setup.sh

# Build
mkdir build && cd build
cmake ..
make -j4
```

## Flashing to Pico 2W

1. Hold the **BOOTSEL** button on the Pico 2W
2. Connect USB cable while holding BOOTSEL
3. Release BOOTSEL - a drive named "RPI-RP2" appears
4. Copy `build/audio_classifier.uf2` to the RPI-RP2 drive
5. The Pico will automatically reboot and run the code

## Usage

Connect to the Pico 2W via USB serial (115200 baud):

```bash
# macOS
screen /dev/tty.usbmodem* 115200

# Linux
screen /dev/ttyACM0 115200
```

### Commands

- **Any key**: Run single inference with detailed output
- **b**: Batch benchmark (100 inferences)
- **s**: Show statistics
- **q**: Quit and show final stats

## Customization

### Update Labels

Edit `src/main.cpp` to match your model's class labels:

```cpp
const char* labels[] = {
    "backward",
    "forward",
    // ... add your labels in training order
};
```

### Adjust Memory

If you get memory errors, modify `kTensorArenaSize` in `main.cpp`:

```cpp
constexpr int kTensorArenaSize = 100 * 1024;  // Adjust as needed
```

### Real Audio Input

Replace `generate_test_audio()` with actual ADC sampling:

```cpp
#include "hardware/adc.h"

void sample_audio(int16_t* buffer) {
    adc_init();
    adc_gpio_init(26);  // ADC0 on GP26
    adc_select_input(0);

    for (int i = 0; i < AUDIO_LENGTH; i++) {
        uint16_t raw = adc_read();  // 12-bit ADC
        buffer[i] = (int16_t)((raw - 2048) * 16);  // Center and scale
        sleep_us(125);  // 8kHz sample rate
    }
}
```

## Memory Considerations

The Pico 2W has 520KB SRAM. This project uses:
- ~142KB for the model
- ~100KB for tensor arena
- ~15KB for audio buffer
- ~2KB for features

Total: ~260KB, leaving room for stack and other operations.

## Troubleshooting

### "AllocateTensors() failed"
- Increase `kTensorArenaSize`
- Or use a smaller/quantized model

### Build errors about missing ops
Add the required operations to the resolver in `main.cpp`:
```cpp
resolver.AddConv2D();
resolver.AddMaxPool2D();
// etc.
```

### No serial output
- Ensure USB is enabled in CMakeLists.txt
- Wait 2 seconds after connecting for USB to enumerate
