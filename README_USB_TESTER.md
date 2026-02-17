# USB Power Tester Integration for Benchmarking

This document explains how to use the FNIRSI FNB58 USB power tester to automatically capture power measurements during ML inference benchmarking on Raspberry Pi and Pico 2W.

## Supported Devices

- **FNIRSI FNB58** (Bluetooth Low Energy) - Primary supported device
- **UM24C/UM25C/UM34C** (Bluetooth RFCOMM) - Secondary support
- **J7-C / ATORCH protocol** (Bluetooth RFCOMM) - Secondary support

## Hardware Setup

### FNIRSI FNB58 Setup

1. Connect the FNB58 between your power source and Raspberry Pi:
   ```
   [Power Source] → [FNB58 USB Input] → [FNB58 USB Output] → [Raspberry Pi]
   ```

2. Power on the FNB58 - it will display voltage, current, and power readings

3. The FNB58 has built-in Bluetooth (BLE) - no dongle required

## Software Requirements

### On Raspberry Pi

Install the required Python library for BLE communication:

```bash
pip3 install bleak
```

### Files Required

Copy these files to your Raspberry Pi:

- `usb_tester_reader.py` - USB tester communication module
- `benchmarking+inference_cpu_only_usb.py` - Benchmarking script with USB tester integration

## Usage

### Running the Benchmark

Simply run the benchmarking script - it will auto-detect the FNB58:

```bash
python3 benchmarking+inference_cpu_only_usb.py
```

The script will:
1. Scan for the FNB58 via Bluetooth
2. Connect automatically
3. Read power values after each inference
4. Log all measurements to files

### Expected Output

```
Checking for USB Power Tester...
  Scanning for FNIRSI FNB58 (BLE)...
[Scan] Scanning for FNB58...
[Scan] Found FNB58: 98:DA:B0:10:A8:0F
  [OK] Found FNB58 at 98:DA:B0:10:A8:0F
  [OK] FNB58 connected - Auto-read enabled!
...
Reading from USB Tester (auto)...
  [AUTO] V=5.19630V, A=0.29920A, W=1.55470W
```

### Standalone Testing

Test the USB tester connection independently:

```bash
# Scan for FNB58
python3 usb_tester_reader.py --scan

# Connect and read values
python3 usb_tester_reader.py --ble <MAC_ADDRESS>

# Example:
python3 usb_tester_reader.py --ble 98:DA:B0:10:A8:0F
```

### Live Monitor

Use the live monitor script to verify readings match the FNB58 display:

```bash
python3 live_fnb58_monitor.py
```

Press Enter to freeze/capture a reading for comparison with the display.

## Output Files

After benchmarking completes, find results in `Inference+benchmarking/`:

| File | Description |
|------|-------------|
| `*_log.txt` | Text log with all inference results and power readings |
| `*_resource_log.csv` | CSV with timestamps, CPU, memory, temperature, and power data |
| `*_confusion_matrix.png` | Model accuracy visualization |
| `*_power.png` | Power consumption over time |
| `*_cpu_*.png` | CPU usage graphs |
| `*_temp_*.png` | Temperature graphs |

## Troubleshooting

### FNB58 Not Found

1. Restart Bluetooth on the Pi:
   ```bash
   sudo systemctl restart bluetooth
   ```

2. Make sure FNB58 is powered on and displaying values

3. Check if other devices are connected to the FNB58 (only one connection allowed)

### Connection Failed

If you see `failed to discover services, device disconnected`:

1. Wait a few seconds and try again
2. Power cycle the FNB58
3. Restart Bluetooth service

### Wrong/Missing bleak Library

```bash
pip3 install --upgrade bleak
```

### Manual Fallback

If the FNB58 cannot be detected, the script falls back to manual input mode where you type the values from the display.

## Technical Details

### FNB58 BLE Protocol

- **Write Characteristic:** `0000ffe9-0000-1000-8000-00805f9b34fb`
- **Notify Characteristic:** `0000ffe4-0000-1000-8000-00805f9b34fb`
- **Data Format:** 45-byte packets with V/A/W at offset 21
- **Scale Factor:** 10000 (divide raw int32 values by 10000)

### Data Packet Structure

```
Offset 21-24: Voltage (int32, little-endian) / 10000 = Volts
Offset 25-28: Current (int32, little-endian) / 10000 = Amps
Offset 29-32: Power (int32, little-endian) / 10000 = Watts
```

### Measurement Accuracy

- Voltage: 5 decimal places (e.g., 5.19630V)
- Current: 5 decimal places (e.g., 0.29920A)
- Power: 5 decimal places (e.g., 1.55470W)

Note: Values may differ slightly from the FNB58 display due to rapid fluctuations in power consumption. Both readings are accurate but sampled at different moments.

## Files Overview

```
├── usb_tester_reader.py          # Main USB tester module
├── benchmarking+inference_cpu_only_usb.py  # Benchmarking with USB tester
├── live_fnb58_monitor.py         # Live reading monitor for verification
├── debug_fnb58.py                # Debug script for packet analysis
└── README_USB_TESTER.md          # This file
```

## API Reference

### FNIRSI_FNB58_Reader Class

```python
from usb_tester_reader import FNIRSI_FNB58_Reader, scan_for_fnb58

# Find FNB58
address = scan_for_fnb58(timeout=5.0)

# Connect and read
reader = FNIRSI_FNB58_Reader(address)
reader.connect()

# Single reading
data = reader.read_single()
print(f"V={data['voltage']}, A={data['current']}, W={data['power']}")

# Averaged reading (3 samples)
data = reader.read_averaged(samples=3, delay=0.1)

# Cleanup
reader.disconnect()
```

### Context Manager

```python
with FNIRSI_FNB58_Reader(address) as reader:
    data = reader.read_single()
    print(data)
```

---

## Pico 2W Integration

The Pico 2W is a microcontroller that cannot run Python or Bluetooth directly. Instead, a **host computer** (Mac, Linux, or Raspberry Pi) connects to both the Pico 2W (via USB serial) and the FNB58 (via Bluetooth), automatically sending power readings when requested.

### Hardware Setup for Pico 2W

```
[Power Source] → [FNB58 USB Input] → [FNB58 USB Output] → [Pico 2W]
                                                              ↓
                                                         [USB Cable]
                                                              ↓
                                                      [Host Computer]
                                                              ↓
                                                      [Bluetooth to FNB58]
```

### Software Requirements (Host Computer)

```bash
pip3 install bleak pyserial
```

### Running Pico 2W Benchmark with Auto Power

1. **Flash the Pico 2W** with the audio classifier firmware (`audio_classifier.uf2`)

2. **Connect the Pico 2W** to your host computer via USB

3. **Power on the FNB58** (make sure it's displaying values)

4. **Run the host script**:
   ```bash
   cd pico2w_tflm
   python3 pico2w_benchmark_host.py
   ```

   The script will:
   - Auto-detect the Pico 2W serial port
   - Auto-scan for the FNB58 via Bluetooth
   - Automatically send power readings when the Pico requests them

### Running with Real Audio Dataset

To benchmark with actual audio files from your dataset:

```bash
# With dataset from the standard location
python3 pico2w_benchmark_host.py --dataset /home/pi/benchmarking\ items/dataset/dataset_all/test_recordings_split_1_sec_all

# Or use a local dataset path
python3 pico2w_benchmark_host.py --dataset ../dataset/dataset_all/test_recordings_split_1_sec_all
```

**Interactive Commands (with dataset loaded):**
- `a` - Send a random audio file from dataset to Pico for inference
- `d` - Run full dataset benchmark (processes all files and calculates accuracy)
- `c` - Show current accuracy summary

**Dataset Requirements:**
- WAV files at 8000 Hz, 16-bit mono
- Organized in folders by class name (e.g., `backward/`, `forward/`, etc.)
- Files will be padded/truncated to 7680 samples to match model input

### Expected Output

```
Using serial port: /dev/tty.usbmodem14201
[FNB58] Scanning for device...
[FNB58] Found: FNB58 at 98:DA:B0:08:A1:82
[FNB58] Connecting to 98:DA:B0:08:A1:82...
[FNB58] Connected! Initial reading: V=5.20510 A=0.29220 W=1.52100
[SERIAL] Connected to Pico 2W

============================================================
PICO 2W BENCHMARK HOST - AUTO POWER READINGS
============================================================
Commands:
  f - Full benchmark with power readings (auto)
  b - Quick batch (100 inferences)
  s - Show statistics
  r - Read current power values
  q - Quit
============================================================

[PICO] === USB Power Meter Readings ===
[PICO] Please read values from your USB power meter.
[PICO] Enter Voltage (V):
[AUTO] Sending voltage: 5.20510 V
[PICO] Enter Current (mA):
[AUTO] Sending current: 292.20 mA
[PICO] Enter Power (mW):
[AUTO] Sending power: 1521.00 mW
```

### Troubleshooting Pico 2W

#### FNB58 Not Found on Host

1. **Restart Bluetooth on the host:**
   ```bash
   sudo systemctl restart bluetooth
   ```

2. **Make sure FNB58 is powered on** and displaying values

3. **Disconnect other devices** - the FNB58 only allows one Bluetooth connection at a time (disconnect from phone apps, other computers, etc.)

4. **Check bleak is installed:**
   ```bash
   pip3 install bleak
   ```

### Manual Port Selection

If auto-detection fails, specify the ports manually:

```bash
# Specify serial port
python3 pico2w_benchmark_host.py --serial /dev/ttyACM0

# Specify FNB58 MAC address
python3 pico2w_benchmark_host.py --fnb58 98:DA:B0:08:A1:82

# Both
python3 pico2w_benchmark_host.py --serial /dev/ttyACM0 --fnb58 98:DA:B0:08:A1:82

# Run without power meter (manual mode on Pico)
python3 pico2w_benchmark_host.py --no-power
```

### Output Files (Pico 2W)

Results are saved in `pico2w_tflm/pico2w_benchmarks/`:

| File | Description |
|------|-------------|
| `pico2w_benchmark_YYYYMMDD_HHMMSS.txt` | Full serial log from Pico 2W |
| `pico2w_benchmark_YYYYMMDD_HHMMSS.csv` | Power readings with timestamps |
| `pico2w_results_YYYYMMDD_HHMMSS.csv` | Dataset benchmark results (true/predicted labels, accuracy) |

### Pico 2W Files Overview

```
pico2w_tflm/
├── pico2w_benchmark_host.py    # Host script for auto power readings & dataset benchmark
├── src/main.cpp                # Pico 2W firmware with serial audio reception
├── pico2w_benchmarks/          # Output directory (created automatically)
│   ├── pico2w_benchmark_*.txt  # Serial logs
│   ├── pico2w_benchmark_*.csv  # Power data
│   └── pico2w_results_*.csv    # Dataset benchmark results with accuracy
└── README.md                   # Pico 2W build instructions
```

### Audio Transfer Protocol

The host script communicates with the Pico firmware using a simple protocol:

1. Host sends `a` command
2. Pico responds with `AUDIO_READY`
3. Host sends header: `AUDIO:<num_samples>:<label>`
4. Pico responds with `SEND_DATA`
5. Host sends binary audio data (int16, little-endian)
6. Pico responds with `AUDIO_RECEIVED:<samples>` and `RESULT:<true>:<pred>:<class>`

This allows the host to send any audio file from the dataset and receive the inference result with ground truth comparison.
