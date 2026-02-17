#!/usr/bin/env python3
"""
Pico 2W Benchmark Host with FNB58 USB Power Tester Integration

This script runs on the host computer (Mac/Pi) and:
1. Connects to the Pico 2W via USB serial
2. Connects to the FNB58 USB power tester via Bluetooth
3. Automatically sends power readings when the Pico requests them
4. Can send real audio files from the dataset for inference
5. Logs all benchmark data to CSV

Usage:
    python3 pico2w_benchmark_host.py [--serial /dev/ttyACM0] [--fnb58 MAC_ADDRESS]
    python3 pico2w_benchmark_host.py --dataset /path/to/test_recordings_split_1_sec_all

Requirements:
    pip3 install bleak pyserial scipy numpy
"""

import asyncio
import argparse
import csv
import os
import sys
import time
import struct
import re
import glob
import random
from datetime import datetime

# Add parent directory for usb_tester_reader module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("ERROR: pyserial not installed. Run: pip3 install pyserial")
    sys.exit(1)

try:
    from bleak import BleakClient, BleakScanner
except ImportError:
    print("ERROR: bleak not installed. Run: pip3 install bleak")
    sys.exit(1)

try:
    import numpy as np
    from scipy.io import wavfile
except ImportError:
    print("WARNING: scipy/numpy not installed. Audio file support disabled.")
    print("         Run: pip3 install scipy numpy")
    np = None
    wavfile = None


# FNB58 BLE Configuration
WRITE_CHARACTERISTIC = "0000ffe9-0000-1000-8000-00805f9b34fb"
NOTIFY_CHARACTERISTIC = "0000ffe4-0000-1000-8000-00805f9b34fb"
WRITE_VALUES = [bytes([0xaa, 0x81, 0x00, 0xf4]), bytes([0xaa, 0x82, 0x00, 0xa7])]
DATA_OFFSET = 21
SCALE = 10000


class FNB58Reader:
    """Reads power values from FNIRSI FNB58 via BLE."""

    def __init__(self):
        self.client = None
        self.address = None
        self.voltage = 0.0
        self.current = 0.0
        self.power = 0.0
        self.connected = False
        self._loop = None

    def _notification_handler(self, sender, data: bytearray):
        """Handle incoming BLE notifications."""
        if len(data) >= 45:
            try:
                values = struct.unpack_from('<iii', data, DATA_OFFSET)
                voltage = values[0] / SCALE
                current = values[1] / SCALE
                power = values[2] / SCALE

                if 0.0 <= voltage <= 30.0 and 0.0 <= current <= 10.0:
                    self.voltage = voltage
                    self.current = current
                    self.power = power
            except Exception:
                pass

    async def scan_and_connect(self, address=None, timeout=10.0):
        """Scan for and connect to FNB58."""
        if address:
            self.address = address
        else:
            print("[FNB58] Scanning for device...")
            devices = await BleakScanner.discover(timeout=timeout)
            for device in devices:
                if device.name and ("FNB58" in device.name.upper() or "FNIRSI" in device.name.upper()):
                    self.address = device.address
                    print(f"[FNB58] Found: {device.name} at {self.address}")
                    break

            if not self.address:
                print("[FNB58] Device not found!")
                return False

        print(f"[FNB58] Connecting to {self.address}...")
        try:
            self.client = BleakClient(self.address, timeout=15.0)
            await self.client.connect()

            # Subscribe to notifications
            await self.client.start_notify(NOTIFY_CHARACTERISTIC, self._notification_handler)

            # Send init commands
            for cmd in WRITE_VALUES:
                await self.client.write_gatt_char(WRITE_CHARACTERISTIC, cmd)
                await asyncio.sleep(0.1)

            # Wait for first reading
            await asyncio.sleep(0.5)

            self.connected = True
            print(f"[FNB58] Connected! Initial reading: V={self.voltage:.5f} A={self.current:.5f} W={self.power:.5f}")
            return True

        except Exception as e:
            print(f"[FNB58] Connection failed: {e}")
            return False

    async def disconnect(self):
        """Disconnect from FNB58."""
        if self.client and self.client.is_connected:
            try:
                await self.client.stop_notify(NOTIFY_CHARACTERISTIC)
                await self.client.disconnect()
            except Exception:
                pass
        self.connected = False
        print("[FNB58] Disconnected")

    def get_reading(self):
        """Get current power reading."""
        return {
            'voltage': self.voltage,
            'current': self.current,
            'power': self.power
        }


class AudioDataset:
    """Manages loading audio files from the dataset directory."""

    AUDIO_LENGTH = 7680  # Must match Pico firmware
    SAMPLE_RATE = 8000

    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.files = []
        self.labels = []
        self.class_files = {}

        if not os.path.exists(dataset_path):
            print(f"[DATASET] ERROR: Path not found: {dataset_path}")
            return

        # Scan for class folders and audio files
        for class_name in sorted(os.listdir(dataset_path)):
            class_path = os.path.join(dataset_path, class_name)
            if not os.path.isdir(class_path):
                continue

            wav_files = glob.glob(os.path.join(class_path, "*.wav"))
            if wav_files:
                self.class_files[class_name] = wav_files
                for f in wav_files:
                    self.files.append(f)
                    self.labels.append(class_name)

        print(f"[DATASET] Loaded {len(self.files)} files from {len(self.class_files)} classes")
        for cls, files in sorted(self.class_files.items()):
            print(f"  {cls}: {len(files)} files")

    def get_random_sample(self):
        """Get a random audio file and its label."""
        if not self.files:
            return None, None
        idx = random.randint(0, len(self.files) - 1)
        return self.files[idx], self.labels[idx]

    def get_sample_by_class(self, class_name):
        """Get a random audio file from a specific class."""
        if class_name not in self.class_files:
            return None, None
        files = self.class_files[class_name]
        fpath = files[random.randint(0, len(files) - 1)]
        return fpath, class_name

    def load_audio(self, filepath):
        """Load and preprocess audio file to match Pico firmware expectations."""
        if wavfile is None:
            print("[DATASET] ERROR: scipy not available")
            return None

        try:
            sr, audio = wavfile.read(filepath)
            if sr != self.SAMPLE_RATE:
                print(f"[DATASET] WARNING: Sample rate {sr} != {self.SAMPLE_RATE}")

            # Ensure int16
            if audio.dtype != np.int16:
                if audio.dtype == np.float32 or audio.dtype == np.float64:
                    audio = (audio * 32767).astype(np.int16)
                else:
                    audio = audio.astype(np.int16)

            # Pad or truncate to AUDIO_LENGTH (7680 samples)
            if len(audio) < self.AUDIO_LENGTH:
                audio = np.pad(audio, (0, self.AUDIO_LENGTH - len(audio)))
            else:
                audio = audio[:self.AUDIO_LENGTH]

            return audio
        except Exception as e:
            print(f"[DATASET] ERROR loading {filepath}: {e}")
            return None

    def iterate_all(self):
        """Iterate through all files in the dataset."""
        for fpath, label in zip(self.files, self.labels):
            yield fpath, label

    def __len__(self):
        return len(self.files)


def find_pico_serial():
    """Find Pico 2W serial port."""
    ports = list(serial.tools.list_ports.comports())

    for port in ports:
        # Pico shows up as various names depending on OS
        if any(x in port.description.lower() for x in ['pico', 'rp2', 'board']):
            return port.device
        if any(x in port.device.lower() for x in ['usbmodem', 'ttyacm']):
            return port.device

    # Return first likely candidate
    for port in ports:
        if 'usb' in port.device.lower() or 'acm' in port.device.lower():
            return port.device

    return None


class PicoBenchmarkHost:
    """Host controller for Pico 2W benchmarking with automatic power readings."""

    def __init__(self, serial_port, fnb58_reader, dataset=None):
        self.serial_port = serial_port
        self.fnb58 = fnb58_reader
        self.dataset = dataset
        self.ser = None
        self.log_data = []
        self.output_dir = "pico2w_benchmarks"
        os.makedirs(self.output_dir, exist_ok=True)

        # Accuracy tracking
        self.total_predictions = 0
        self.correct_predictions = 0
        self.class_correct = {}
        self.class_total = {}
        self.confusion = {}  # (true_label, pred_label) -> count

        # Generate output filename
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_file = os.path.join(self.output_dir, f"pico2w_benchmark_{now_str}.csv")
        self.log_file = os.path.join(self.output_dir, f"pico2w_benchmark_{now_str}.txt")
        self.results_file = os.path.join(self.output_dir, f"pico2w_results_{now_str}.csv")

    def connect_serial(self):
        """Connect to Pico via serial."""
        print(f"[SERIAL] Connecting to {self.serial_port}...")
        try:
            self.ser = serial.Serial(self.serial_port, 115200, timeout=1)
            time.sleep(0.5)  # Wait for connection to stabilize
            print(f"[SERIAL] Connected to Pico 2W")
            return True
        except Exception as e:
            print(f"[SERIAL] Connection failed: {e}")
            return False

    def send_command(self, cmd):
        """Send a command to Pico."""
        if self.ser and self.ser.is_open:
            self.ser.write(cmd.encode())
            self.ser.flush()

    async def send_audio_to_pico(self, audio_data, label):
        """Send audio data to Pico for inference.

        Protocol:
        1. Send 'a' command to Pico
        2. Wait for AUDIO_READY
        3. Send header: AUDIO:<num_samples>:<label>
        4. Wait for SEND_DATA
        5. Send binary audio data (int16, little-endian)
        6. Wait for AUDIO_RECEIVED and RESULT
        """
        if not self.ser or not self.ser.is_open:
            return None

        # Send 'a' command
        self.ser.write(b'a')
        self.ser.flush()

        # Wait for AUDIO_READY
        timeout = time.time() + 5.0
        while time.time() < timeout:
            if self.ser.in_waiting:
                line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                print(f"[PICO] {line}")
                if line == "AUDIO_READY":
                    break
            await asyncio.sleep(0.01)
        else:
            print("[HOST] Timeout waiting for AUDIO_READY")
            return None

        # Send header
        num_samples = len(audio_data)
        header = f"AUDIO:{num_samples}:{label}\r\n"
        self.ser.write(header.encode())
        self.ser.flush()
        print(f"[HOST] Sent header: AUDIO:{num_samples}:{label}")

        # Wait for SEND_DATA
        timeout = time.time() + 5.0
        while time.time() < timeout:
            if self.ser.in_waiting:
                line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                print(f"[PICO] {line}")
                if line == "SEND_DATA":
                    break
            await asyncio.sleep(0.01)
        else:
            print("[HOST] Timeout waiting for SEND_DATA")
            return None

        # Send binary audio data
        audio_bytes = audio_data.astype('<i2').tobytes()  # Little-endian int16
        self.ser.write(audio_bytes)
        self.ser.flush()
        print(f"[HOST] Sent {len(audio_bytes)} bytes of audio data")

        # Wait for result
        result = None
        timeout = time.time() + 10.0
        while time.time() < timeout:
            if self.ser.in_waiting:
                line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                print(f"[PICO] {line}")
                if line.startswith("RESULT:"):
                    # Parse: RESULT:<true_label>:<pred_label>:<pred_class>
                    parts = line.split(":")
                    if len(parts) >= 4:
                        result = {
                            'true_label': parts[1],
                            'pred_label': parts[2],
                            'pred_class': int(parts[3]),
                            'correct': parts[1] == parts[2]
                        }
                        break
            await asyncio.sleep(0.01)

        return result

    def update_accuracy(self, true_label, pred_label):
        """Update accuracy tracking."""
        self.total_predictions += 1
        if true_label == pred_label:
            self.correct_predictions += 1

        # Per-class tracking
        if true_label not in self.class_total:
            self.class_total[true_label] = 0
            self.class_correct[true_label] = 0
        self.class_total[true_label] += 1
        if true_label == pred_label:
            self.class_correct[true_label] += 1

        # Confusion matrix
        key = (true_label, pred_label)
        self.confusion[key] = self.confusion.get(key, 0) + 1

    def print_accuracy_summary(self):
        """Print accuracy summary."""
        if self.total_predictions == 0:
            print("\n[ACCURACY] No predictions recorded")
            return

        acc = self.correct_predictions / self.total_predictions * 100
        print("\n" + "=" * 60)
        print("ACCURACY SUMMARY")
        print("=" * 60)
        print(f"Overall: {self.correct_predictions}/{self.total_predictions} ({acc:.2f}%)")
        print("\nPer-class accuracy:")
        for cls in sorted(self.class_total.keys()):
            total = self.class_total[cls]
            correct = self.class_correct[cls]
            cls_acc = correct / total * 100 if total > 0 else 0
            print(f"  {cls}: {correct}/{total} ({cls_acc:.1f}%)")
        print("=" * 60)

    async def run_interactive(self):
        """Run interactive session with auto power readings."""
        if not self.ser:
            return

        print("\n" + "="*60)
        print("PICO 2W BENCHMARK HOST - AUTO POWER READINGS")
        print("="*60)
        print("Commands:")
        print("  f - Full benchmark with power readings (auto)")
        print("  b - Quick batch (100 inferences)")
        print("  s - Show statistics")
        print("  r - Read current power values")
        if self.dataset:
            print("  a - Send random audio from dataset")
            print("  d - Run full dataset benchmark")
            print("  c - Show accuracy summary")
        print("  q - Quit")
        print("="*60 + "\n")

        # Read buffer for partial lines
        line_buffer = ""

        # Patterns to detect power input requests
        voltage_pattern = re.compile(r'Enter Voltage \(V\):|Voltage \(V\):')
        current_pattern = re.compile(r'Enter Current \(mA\):|Current \(mA\):')
        power_pattern = re.compile(r'Enter Power \(mW\):|Power \(mW\):')

        log_lines = []

        while True:
            # Check for serial input from Pico - read aggressively
            while self.ser.in_waiting:
                data = self.ser.read(self.ser.in_waiting).decode('utf-8', errors='ignore')
                line_buffer += data
                await asyncio.sleep(0.01)  # Small delay to allow more data to arrive

            # Process complete lines
            while '\n' in line_buffer:
                line, line_buffer = line_buffer.split('\n', 1)
                line = line.strip()
                if line:
                    print(f"[PICO] {line}")
                    log_lines.append(line)

            # Check for power input prompts in buffer (check immediately, don't wait)
            if voltage_pattern.search(line_buffer):
                if self.fnb58.connected:
                    # Get current reading from FNB58
                    reading = self.fnb58.get_reading()
                    voltage_str = f"{reading['voltage']:.5f}\r"
                    print(f"[AUTO] Sending voltage: {reading['voltage']:.5f} V")
                    self.ser.write(voltage_str.encode())
                    self.ser.flush()

                    # Log the reading
                    self.log_data.append({
                        'timestamp': time.time(),
                        'voltage': reading['voltage'],
                        'current_ma': reading['current'] * 1000,
                        'power_mw': reading['power'] * 1000
                    })
                else:
                    # Manual input fallback
                    print("[MANUAL] Enter voltage from FNB58 display (V): ", end="", flush=True)
                    voltage_input = input().strip()
                    voltage_str = f"{voltage_input}\r"
                    self.ser.write(voltage_str.encode())
                    self.ser.flush()
                line_buffer = ""

            elif current_pattern.search(line_buffer):
                if self.fnb58.connected:
                    reading = self.fnb58.get_reading()
                    current_ma_str = f"{reading['current'] * 1000:.5f}\r"
                    print(f"[AUTO] Sending current: {reading['current'] * 1000:.5f} mA")
                    self.ser.write(current_ma_str.encode())
                    self.ser.flush()
                else:
                    # Manual input fallback
                    print("[MANUAL] Enter current from FNB58 display (mA): ", end="", flush=True)
                    current_input = input().strip()
                    current_str = f"{current_input}\r"
                    self.ser.write(current_str.encode())
                    self.ser.flush()
                line_buffer = ""

            elif power_pattern.search(line_buffer):
                if self.fnb58.connected:
                    reading = self.fnb58.get_reading()
                    power_mw_str = f"{reading['power'] * 1000:.5f}\r"
                    print(f"[AUTO] Sending power: {reading['power'] * 1000:.5f} mW")
                    self.ser.write(power_mw_str.encode())
                    self.ser.flush()
                else:
                    # Manual input fallback
                    print("[MANUAL] Enter power from FNB58 display (mW): ", end="", flush=True)
                    power_input = input().strip()
                    power_str = f"{power_input}\r"
                    self.ser.write(power_str.encode())
                    self.ser.flush()
                line_buffer = ""

            # Check for keyboard input (non-blocking)
            # Note: This uses asyncio to allow other operations
            try:
                import select
                if select.select([sys.stdin], [], [], 0)[0]:
                    user_input = sys.stdin.readline().strip().lower()

                    if user_input == 'q':
                        print("\n[HOST] Quitting...")
                        self.send_command('q')
                        await asyncio.sleep(1)
                        break
                    elif user_input == 'f':
                        print("[HOST] Starting full benchmark...")
                        self.send_command('f')
                    elif user_input == 'b':
                        print("[HOST] Starting batch inference...")
                        self.send_command('b')
                    elif user_input == 's':
                        self.send_command('s')
                    elif user_input == 'r':
                        reading = self.fnb58.get_reading()
                        print(f"[FNB58] V={reading['voltage']:.5f}V  A={reading['current']:.5f}A  W={reading['power']:.5f}W")
                    elif user_input == 'a' and self.dataset:
                        # Send random audio from dataset
                        fpath, label = self.dataset.get_random_sample()
                        if fpath:
                            print(f"[HOST] Loading: {os.path.basename(fpath)} (label: {label})")
                            audio = self.dataset.load_audio(fpath)
                            if audio is not None:
                                result = await self.send_audio_to_pico(audio, label)
                                if result:
                                    self.update_accuracy(result['true_label'], result['pred_label'])
                                    match_str = "CORRECT" if result['correct'] else "WRONG"
                                    print(f"[HOST] Result: {match_str}")
                    elif user_input == 'd' and self.dataset:
                        # Run full dataset benchmark
                        await self.run_dataset_benchmark()
                    elif user_input == 'c' and self.dataset:
                        # Show accuracy summary
                        self.print_accuracy_summary()
                    elif user_input:
                        # Send any other key to trigger single inference
                        self.send_command(user_input)
            except Exception:
                pass

            await asyncio.sleep(0.01)  # Faster polling for quicker response

        # Save logs
        self.save_logs(log_lines)

    async def run_dataset_benchmark(self):
        """Run inference on all files in the dataset."""
        if not self.dataset:
            print("[HOST] No dataset loaded")
            return

        print("\n" + "=" * 60)
        print(f"RUNNING DATASET BENCHMARK ({len(self.dataset)} files)")
        print("=" * 60)

        # Reset accuracy tracking
        self.total_predictions = 0
        self.correct_predictions = 0
        self.class_correct = {}
        self.class_total = {}
        self.confusion = {}

        results = []
        start_time = time.time()

        for i, (fpath, label) in enumerate(self.dataset.iterate_all()):
            print(f"\n[{i+1}/{len(self.dataset)}] {label}/{os.path.basename(fpath)}")

            audio = self.dataset.load_audio(fpath)
            if audio is None:
                print("  [SKIP] Failed to load audio")
                continue

            result = await self.send_audio_to_pico(audio, label)
            if result:
                self.update_accuracy(result['true_label'], result['pred_label'])
                match_str = "CORRECT" if result['correct'] else "WRONG"
                print(f"  [{match_str}] Predicted: {result['pred_label']}")

                # Get power reading
                power_data = self.fnb58.get_reading() if self.fnb58.connected else {}

                results.append({
                    'file': os.path.basename(fpath),
                    'true_label': result['true_label'],
                    'pred_label': result['pred_label'],
                    'correct': result['correct'],
                    'voltage': power_data.get('voltage', 0),
                    'current_ma': power_data.get('current', 0) * 1000,
                    'power_mw': power_data.get('power', 0) * 1000
                })

                # Show running accuracy every 100 samples
                if (i + 1) % 100 == 0:
                    running_acc = self.correct_predictions / self.total_predictions * 100
                    print(f"\n  [PROGRESS] {self.correct_predictions}/{self.total_predictions} ({running_acc:.2f}%)")

        elapsed = time.time() - start_time

        # Save results
        if results:
            with open(self.results_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['file', 'true_label', 'pred_label', 'correct', 'voltage', 'current_ma', 'power_mw'])
                writer.writeheader()
                writer.writerows(results)
            print(f"\n[HOST] Results saved to {self.results_file}")

        # Print final summary
        print("\n" + "=" * 60)
        print("DATASET BENCHMARK COMPLETE")
        print("=" * 60)
        print(f"Total time: {elapsed:.1f} seconds")
        print(f"Files processed: {len(results)}")
        print(f"Average time per file: {elapsed/len(results):.2f} seconds")
        self.print_accuracy_summary()

    def save_logs(self, log_lines):
        """Save benchmark logs to files."""
        # Save text log
        with open(self.log_file, 'w') as f:
            for line in log_lines:
                f.write(line + '\n')
        print(f"[HOST] Saved log to {self.log_file}")

        # Save CSV with power readings
        if self.log_data:
            with open(self.csv_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['timestamp', 'voltage', 'current_ma', 'power_mw'])
                writer.writeheader()
                writer.writerows(self.log_data)
            print(f"[HOST] Saved power data to {self.csv_file}")

    def close(self):
        """Close serial connection."""
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[SERIAL] Disconnected")


async def main():
    parser = argparse.ArgumentParser(description='Pico 2W Benchmark Host with FNB58 Power Readings')
    parser.add_argument('--serial', '-s', help='Serial port for Pico 2W (auto-detected if not specified)')
    parser.add_argument('--fnb58', '-f', help='FNB58 MAC address (auto-scanned if not specified)')
    parser.add_argument('--no-power', action='store_true', help='Run without power meter (manual mode)')
    parser.add_argument('--dataset', '-d', help='Path to dataset directory (e.g., test_recordings_split_1_sec_all)')
    args = parser.parse_args()

    # Find serial port
    serial_port = args.serial or find_pico_serial()
    if not serial_port:
        print("ERROR: No Pico 2W found. Specify port with --serial")
        print("\nAvailable ports:")
        for port in serial.tools.list_ports.comports():
            print(f"  {port.device}: {port.description}")
        sys.exit(1)

    print(f"Using serial port: {serial_port}")

    # Initialize FNB58 reader
    fnb58 = FNB58Reader()

    if not args.no_power:
        # Connect to FNB58
        connected = await fnb58.scan_and_connect(args.fnb58)
        if not connected:
            print("\nWARNING: FNB58 not available. Running in manual mode.")
            print("         Use --no-power to skip this warning.\n")

    # Load dataset if specified
    dataset = None
    if args.dataset:
        if np is None:
            print("ERROR: scipy/numpy required for dataset mode. Install with: pip3 install scipy numpy")
            sys.exit(1)
        dataset = AudioDataset(args.dataset)
        if len(dataset) == 0:
            print("ERROR: No audio files found in dataset")
            sys.exit(1)

    # Create host controller
    host = PicoBenchmarkHost(serial_port, fnb58, dataset)

    if not host.connect_serial():
        await fnb58.disconnect()
        sys.exit(1)

    try:
        await host.run_interactive()
    except KeyboardInterrupt:
        print("\n[HOST] Interrupted by user")
    finally:
        host.close()
        await fnb58.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
