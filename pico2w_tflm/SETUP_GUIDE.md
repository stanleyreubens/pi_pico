# Pico 2W ML Benchmark - Setup & Usage Guide

## Prerequisites

### On Raspberry Pi (Build Machine)
```bash
# Install required packages
sudo apt update
sudo apt install -y cmake gcc-arm-none-eabi libnewlib-arm-none-eabi build-essential git screen

# Install Pico SDK
cd ~
git clone https://github.com/raspberrypi/pico-sdk.git
cd pico-sdk
git submodule update --init
echo 'export PICO_SDK_PATH=~/pico-sdk' >> ~/.bashrc
source ~/.bashrc
```

## Project Setup

### 1. Get the Project Files
Transfer the `pico2w_tflm` folder to your Pi:
```bash
# From your Mac:
scp -r /path/to/pico2w_tflm pi@<pi-ip>:~/
```

### 2. Clone pico-tflmicro Library
```bash
cd ~/pico2w_tflm
mkdir -p third_party
cd third_party
git clone --depth 1 https://github.com/raspberrypi/pico-tflmicro.git
```

### 3. Build the Firmware
```bash
cd ~/pico2w_tflm
rm -rf build
mkdir build && cd build
cmake ..
make -j4
```

This creates `audio_classifier.uf2` in the build folder.

---

## Flashing the Pico 2W

### Step 1: Enter Bootloader Mode
1. **Unplug** the Pico 2W from USB
2. **Hold** the BOOTSEL button (small button on the board)
3. **Plug in** the USB cable while holding BOOTSEL
4. **Release** BOOTSEL after connecting

### Step 2: Verify Bootloader Mode
```bash
lsusb
```
Should show: `Raspberry Pi RP2350 Boot`

```bash
ls /media/pi/
```
Should show: `RP2350`

### Step 3: Flash the Firmware
```bash
cp ~/pico2w_tflm/build/audio_classifier.uf2 /media/pi/RP2350/
```

Wait 2-3 seconds for the Pico to reboot automatically.

### Step 4: Verify Firmware Running
```bash
lsusb
```
Should now show: `Raspberry Pi Pico` (NOT "RP2350 Boot")

```bash
ls /dev/ttyACM0
```
Should show the device exists.

---

## Connecting to Serial Console

```bash
screen /dev/ttyACM0 115200
```

**To exit screen:** Press `Ctrl+A` then `d`

---

## Using the Benchmark

### Commands

| Key | Action |
|-----|--------|
| `f` | **Full benchmark** - Includes power meter readings (IDLE and LOAD) |
| `b` | **Quick batch** - 100 inferences, timing only |
| `p` | **Power readings** - Enter USB meter values manually |
| `s` | **Statistics** - Show current benchmark stats |
| `q` | **Quit** - Exit and show final stats |
| Any other key | Run single inference |

### Full Benchmark Mode (`f`)

1. **STEP 1:** Enter IDLE power readings from USB meter (before inference)
2. **STEP 2:** Warmup runs (10 inferences)
3. **STEP 3:** Benchmark runs (100 inferences) - watch USB meter!
4. **STEP 4:** Enter LOAD power readings from USB meter
5. **Results:** Complete report with timing, memory, and power data

### Example Output
```
╔══════════════════════════════════════════════════════════════╗
║           COMPLETE BENCHMARK RESULTS                         ║
╠══════════════════════════════════════════════════════════════╣
║ DEVICE INFO                                                  ║
║   Platform:             Raspberry Pi Pico 2W                 ║
║   CPU:                  RP2350 @ 150 MHz                     ║
║   RAM:                  520 KB SRAM                          ║
╠══════════════════════════════════════════════════════════════╣
║ MODEL INFO                                                   ║
║   Model size:           142296 bytes (138.9 KB)              ║
║   Input shape:          [1, 30, 16, 1]                       ║
║   Output classes:       28                                   ║
║   Input type:           float32                              ║
╠══════════════════════════════════════════════════════════════╣
║ INFERENCE TIMING                                             ║
║   Total inferences:        100                               ║
║   Average time:         200.41 ms                            ║
║   Min time:             200.37 ms                            ║
║   Max time:             200.71 ms                            ║
║   Throughput:             4.99 inf/sec                       ║
╠══════════════════════════════════════════════════════════════╣
║ MEMORY USAGE                                                 ║
║   Arena allocated:      102400 bytes (100.0 KB)              ║
║   Arena used:            XXXXX bytes (XX.X KB)               ║
╠══════════════════════════════════════════════════════════════╣
║ POWER MEASUREMENTS                                           ║
║   IDLE:                                                      ║
║     Voltage:              5.00 V                             ║
║     Current:             25.00 mA                            ║
║     Power:              125.00 mW                            ║
║   LOAD (during inference):                                   ║
║     Voltage:              5.00 V                             ║
║     Current:             45.00 mA                            ║
║     Power:              225.00 mW                            ║
║   DELTA (inference overhead):                                ║
║     Current:             20.00 mA                            ║
║     Power:              100.00 mW                            ║
╚══════════════════════════════════════════════════════════════╝
```

---

## Troubleshooting

### "No such file /dev/ttyACM0"
- **Cause:** Pico is still in bootloader mode or not connected
- **Solution:** Flash the UF2 file, then unplug and replug (without BOOTSEL)

### "screen is terminating" immediately
- **Cause:** Device not ready
- **Solution:** Wait 3 seconds after plugging in, then try again

### lsusb shows "RP2350 Boot" but /media/pi/RP2350 doesn't exist
- **Cause:** Drive not auto-mounted
- **Solution:** Unplug, hold BOOTSEL, replug, wait 2 seconds

### CMake error "No SOURCES given to target: tensorflow-lite-micro"
- **Cause:** Wrong CMakeLists.txt or missing pico-tflmicro
- **Solution:** Make sure you cloned pico-tflmicro and CMakeLists.txt uses `add_subdirectory(third_party/pico-tflmicro)`

### CMake error "add_subdirectory given source which is not an existing directory"
- **Cause:** pico-tflmicro not cloned
- **Solution:** Run:
  ```bash
  cd ~/pico2w_tflm/third_party
  git clone --depth 1 https://github.com/raspberrypi/pico-tflmicro.git
  ```

### Model fails to load (AllocateTensors error)
- **Cause:** Arena too small or missing ops
- **Solution:** Increase `kTensorArenaSize` in main.cpp or add missing ops to resolver

### LED blinking fast after boot
- **Cause:** Model setup failed
- **Solution:** Check serial output for error messages

---

## Hardware Requirements

- Raspberry Pi Pico 2W
- USB cable (data + power)
- USB power meter (for power measurements)
- Raspberry Pi (or Linux PC) for building and serial connection

---

## Project Structure

```
pico2w_tflm/
├── CMakeLists.txt          # Build configuration
├── pico_sdk_import.cmake   # Pico SDK import script
├── SETUP_GUIDE.md          # This file
├── src/
│   ├── main.cpp            # Main benchmark application
│   └── audio_features.cpp  # Audio feature extraction
├── include/
│   └── audio_features.h    # Feature extraction header
├── model/
│   └── model_data.h        # TFLite model as C array
└── third_party/
    └── pico-tflmicro/      # TensorFlow Lite Micro library (clone from GitHub)
```

**Note:** The `third_party/pico-tflmicro/` directory must be cloned separately (see step 2 in Project Setup).

---

## Customization

### Change Model
1. Convert your TFLite model to C array:
   ```bash
   xxd -i your_model.tflite > model/model_data.h
   ```
2. Update variable names in `model_data.h` to `g_model_data` and `g_model_data_len`
3. Rebuild

### Adjust Memory
If you get memory errors, modify `kTensorArenaSize` in `main.cpp`:
```cpp
constexpr int kTensorArenaSize = 150 * 1024;  // Increase as needed
```

### Add Model Operations
If model fails with "Didn't find op for builtin opcode", add the op to resolver in `main.cpp`:
```cpp
resolver.AddYourOpName();
```

---

## Comparison with Raspberry Pi Benchmark

This Pico 2W benchmark collects similar metrics to the `benchmarking+inference_cpu_only_usb.py` script:

| Metric | Raspberry Pi Script | Pico 2W Benchmark |
|--------|---------------------|-------------------|
| Inference Time | Yes | Yes |
| Voltage | Manual USB meter | Manual USB meter |
| Current | Manual USB meter | Manual USB meter |
| Power | Manual USB meter | Manual USB meter |
| CPU Usage | Yes (psutil) | N/A (bare metal) |
| Memory Usage | Yes (psutil) | Arena usage only |
| Model Size | Yes | Yes |
