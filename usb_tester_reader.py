"""
USB Power Tester Bluetooth Reader

Supports multiple USB power testers:
- FNIRSI FNB58 (BLE)
- J7-C / ATORCH protocol (RFCOMM)
- UM24C/UM25C/UM34C (RFCOMM)

Setup on Raspberry Pi:

For FNIRSI FNB58 (BLE):
1. Install bleak: pip3 install bleak
2. Find device: sudo bluetoothctl -> scan on (look for "FNB58")
3. Note the MAC address
4. Run: python3 usb_tester_reader.py --ble <MAC_ADDRESS>

For J7-C/UM series (RFCOMM):
1. Pair: sudo bluetoothctl -> scan on -> pair <MAC> -> trust <MAC>
2. Bind: sudo rfcomm bind 0 <MAC_ADDRESS> 1
3. Run: python3 usb_tester_reader.py /dev/rfcomm0
"""

import struct
import time
from typing import Optional, Dict

# Try to import serial for RFCOMM devices
try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

# Try to import bleak for BLE devices (FNIRSI FNB58)
try:
    import asyncio
    from bleak import BleakClient, BleakScanner
    BLEAK_AVAILABLE = True
except ImportError:
    BLEAK_AVAILABLE = False


# ============================================================================
# FNIRSI FNB58 BLE Reader
# ============================================================================

class FNIRSI_FNB58_Reader:
    """Reader for FNIRSI FNB58 USB power tester via Bluetooth Low Energy."""

    # BLE UUIDs for FNB58
    WRITE_CHARACTERISTIC = "0000ffe9-0000-1000-8000-00805f9b34fb"
    NOTIFY_CHARACTERISTIC = "0000ffe4-0000-1000-8000-00805f9b34fb"

    # Commands to request data
    WRITE_VALUES = [bytes([0xaa, 0x81, 0x00, 0xf4]), bytes([0xaa, 0x82, 0x00, 0xa7])]

    # Data parsing constants
    DATA_OFFSET = 21
    SCALE = 10000

    def __init__(self, address: str, timeout: float = 10.0, debug: bool = False):
        """
        Initialize the FNB58 reader.

        Args:
            address: Bluetooth MAC address of the FNB58
            timeout: Connection timeout in seconds
            debug: Enable debug output to see raw packets
        """
        if not BLEAK_AVAILABLE:
            raise ImportError("bleak library required. Install with: pip3 install bleak")

        self.address = address
        self.timeout = timeout
        self.debug = debug
        self.client: Optional[BleakClient] = None
        self.latest_data: Optional[Dict] = None
        self._data_event = asyncio.Event()

    def _notification_handler(self, sender, data: bytearray):
        """Handle incoming BLE notifications."""
        # Debug: print raw packet info
        if self.debug:
            print(f"[FNB58 DEBUG] Packet len={len(data)}, hex={data.hex()[:80]}...")

        # FNB58 sends multiple packet types - only 45-byte packets contain V/A/W data
        # The packet must be at least 45 bytes and contain the right data at offset 21
        if len(data) >= 45:
            try:
                # Parse voltage, current, power (little-endian signed ints) at offset 21
                values = struct.unpack_from('<iii', data, self.DATA_OFFSET)
                voltage = values[0] / self.SCALE
                current = values[1] / self.SCALE
                power = values[2] / self.SCALE

                # Validate reasonable ranges (USB power: 0-30V, 0-10A)
                if 0.0 <= voltage <= 30.0 and 0.0 <= current <= 10.0:
                    self.latest_data = {
                        'voltage': voltage,
                        'current': current,
                        'power': power,
                    }
                    self._data_event.set()
                    if self.debug:
                        print(f"[FNB58 DEBUG] Valid: V={voltage:.4f}, A={current:.4f}, W={power:.4f}")
                elif self.debug:
                    print(f"[FNB58 DEBUG] Out of range: V={voltage}, A={current}, W={power}")

            except (struct.error, IndexError) as e:
                if self.debug:
                    print(f"[FNB58] Parse error: {e}")

    async def _connect_async(self) -> bool:
        """Async connect to the FNB58."""
        try:
            self.client = BleakClient(self.address, timeout=self.timeout)
            await self.client.connect()

            # Subscribe to notifications
            await self.client.start_notify(
                self.NOTIFY_CHARACTERISTIC,
                self._notification_handler
            )

            # Send initial commands to start data stream
            for cmd in self.WRITE_VALUES:
                await self.client.write_gatt_char(self.WRITE_CHARACTERISTIC, cmd)
                await asyncio.sleep(0.1)

            return True
        except Exception as e:
            print(f"[FNB58] Connection failed: {e}")
            return False

    async def _disconnect_async(self):
        """Async disconnect from the FNB58."""
        if self.client and self.client.is_connected:
            try:
                await self.client.stop_notify(self.NOTIFY_CHARACTERISTIC)
                await self.client.disconnect()
            except Exception:
                pass
        self.client = None

    async def _read_single_async(self) -> Optional[Dict]:
        """Async read a single measurement."""
        if not self.client or not self.client.is_connected:
            if not await self._connect_async():
                return None

        self._data_event.clear()
        self.latest_data = None

        # Wait for data notification
        try:
            await asyncio.wait_for(self._data_event.wait(), timeout=5.0)
            return self.latest_data
        except asyncio.TimeoutError:
            print("[FNB58] Timeout waiting for data")
            return None

    def connect(self) -> bool:
        """Connect to the FNB58."""
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        return loop.run_until_complete(self._connect_async())

    def disconnect(self):
        """Disconnect from the FNB58."""
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        loop.run_until_complete(self._disconnect_async())

    def read_single(self, retries: int = 3) -> Optional[Dict]:
        """Read a single measurement."""
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        for attempt in range(retries):
            result = loop.run_until_complete(self._read_single_async())
            if result:
                return result
            time.sleep(0.5)
        return None

    def read_averaged(self, samples: int = 3, delay: float = 0.5) -> Optional[Dict]:
        """Read multiple samples and return averaged values."""
        readings = []

        for _ in range(samples):
            data = self.read_single()
            if data:
                readings.append(data)
            time.sleep(delay)

        if not readings:
            return None

        return {
            'voltage': sum(r['voltage'] for r in readings) / len(readings),
            'current': sum(r['current'] for r in readings) / len(readings),
            'power': sum(r['power'] for r in readings) / len(readings),
            'samples': len(readings),
        }

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()


# ============================================================================
# J7-C / ATORCH Protocol Reader (also works with UM24C/UM25C/UM34C)
# ============================================================================

class USBTesterReader:
    """Reader for J7-C / ATORCH protocol USB power testers via RFCOMM."""

    def __init__(self, port: str = "/dev/rfcomm0", timeout: float = 5.0):
        """
        Initialize the USB tester reader.

        Args:
            port: Serial port path (e.g., /dev/rfcomm0 on Linux, COM3 on Windows)
            timeout: Read timeout in seconds
        """
        if not SERIAL_AVAILABLE:
            raise ImportError("pyserial library required. Install with: pip3 install pyserial")

        self.port = port
        self.timeout = timeout
        self.serial: Optional[serial.Serial] = None

    def connect(self) -> bool:
        """Connect to the USB tester."""
        try:
            self.serial = serial.Serial(self.port, timeout=self.timeout)
            self.serial.reset_input_buffer()
            return True
        except serial.SerialException as e:
            print(f"[USB Tester] Connection failed: {e}")
            return False

    def disconnect(self):
        """Disconnect from the USB tester."""
        if self.serial:
            self.serial.close()
            self.serial = None

    def _parse_packet(self, data: bytes) -> Optional[Dict]:
        """
        Parse a 36-byte data packet from the USB tester.

        Supports ATORCH protocol (J7-C, UM24C, UM25C, UM34C).
        """
        if not data or len(data) != 36:
            return None

        # Check header
        if data[0:2] != b'\xFF\x55':
            return None

        try:
            # Parse voltage (3 bytes, big-endian) -> divide by 100 for volts
            voltage_raw = struct.unpack('>I', b'\x00' + data[4:7])[0]
            voltage = voltage_raw / 100.0

            # Parse current (3 bytes, big-endian) -> divide by 100 for amps
            current_raw = struct.unpack('>I', b'\x00' + data[7:10])[0]
            current = current_raw / 100.0

            # Calculate power
            power = voltage * current

            # Parse additional fields
            mah = struct.unpack('>I', b'\x00' + data[10:13])[0]
            wh_raw = struct.unpack('>I', data[13:17])[0]
            wh = wh_raw / 100.0

            d_plus = struct.unpack('>H', data[17:19])[0] / 100.0
            d_minus = struct.unpack('>H', data[19:21])[0] / 100.0
            temperature = struct.unpack('>H', data[21:23])[0]

            return {
                'voltage': voltage,
                'current': current,
                'power': power,
                'mah': mah,
                'wh': wh,
                'd_plus': d_plus,
                'd_minus': d_minus,
                'temperature': temperature,
            }
        except (struct.error, IndexError) as e:
            print(f"[USB Tester] Parse error: {e}")
            return None

    def read_single(self, retries: int = 3) -> Optional[Dict]:
        """Read a single measurement from the USB tester."""
        if not self.serial:
            if not self.connect():
                return None

        for attempt in range(retries):
            try:
                self.serial.reset_input_buffer()

                # Wait for header byte
                start_time = time.time()
                while time.time() - start_time < self.timeout:
                    byte = self.serial.read(1)
                    if byte == b'\xFF':
                        next_byte = self.serial.read(1)
                        if next_byte == b'\x55':
                            remaining = self.serial.read(34)
                            if len(remaining) == 34:
                                packet = b'\xFF\x55' + remaining
                                result = self._parse_packet(packet)
                                if result:
                                    return result

            except serial.SerialException as e:
                print(f"[USB Tester] Read error (attempt {attempt + 1}): {e}")
                time.sleep(0.5)
                self.disconnect()
                self.connect()

        return None

    def read_averaged(self, samples: int = 3, delay: float = 0.5) -> Optional[Dict]:
        """Read multiple samples and return averaged values."""
        readings = []

        for _ in range(samples):
            data = self.read_single()
            if data:
                readings.append(data)
            time.sleep(delay)

        if not readings:
            return None

        return {
            'voltage': sum(r['voltage'] for r in readings) / len(readings),
            'current': sum(r['current'] for r in readings) / len(readings),
            'power': sum(r['power'] for r in readings) / len(readings),
            'samples': len(readings),
        }

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()


# ============================================================================
# Auto-detection and convenience functions
# ============================================================================

def scan_for_fnb58(timeout: float = 10.0) -> Optional[str]:
    """
    Scan for FNIRSI FNB58 device via BLE.

    Returns:
        MAC address if found, None otherwise
    """
    if not BLEAK_AVAILABLE:
        print("[Scan] bleak library not available")
        return None

    async def _scan():
        print("[Scan] Scanning for FNB58...")
        devices = await BleakScanner.discover(timeout=timeout)
        for device in devices:
            if device.name and "FNB58" in device.name.upper():
                print(f"[Scan] Found FNB58: {device.address}")
                return device.address
            # Some FNB58 show up with different names
            if device.name and "FNIRSI" in device.name.upper():
                print(f"[Scan] Found FNIRSI device: {device.address}")
                return device.address
        return None

    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    return loop.run_until_complete(_scan())


def get_usb_tester_reading(port: str = "/dev/rfcomm0", samples: int = 3) -> tuple:
    """
    Convenience function to get a reading from RFCOMM USB tester.

    Returns:
        Tuple of (voltage, current, power) or (None, None, None) if failed
    """
    try:
        with USBTesterReader(port) as reader:
            data = reader.read_averaged(samples=samples)
            if data:
                return (data['voltage'], data['current'], data['power'])
    except Exception as e:
        print(f"[USB Tester] Error: {e}")
    return (None, None, None)


def get_fnb58_reading(address: str, samples: int = 3) -> tuple:
    """
    Convenience function to get a reading from FNIRSI FNB58.

    Returns:
        Tuple of (voltage, current, power) or (None, None, None) if failed
    """
    try:
        with FNIRSI_FNB58_Reader(address) as reader:
            data = reader.read_averaged(samples=samples)
            if data:
                return (data['voltage'], data['current'], data['power'])
    except Exception as e:
        print(f"[FNB58] Error: {e}")
    return (None, None, None)


def check_usb_tester_available(port: str = "/dev/rfcomm0") -> bool:
    """Check if RFCOMM USB tester is available."""
    try:
        with USBTesterReader(port, timeout=3.0) as reader:
            data = reader.read_single(retries=1)
            return data is not None
    except Exception:
        return False


def check_fnb58_available(address: str) -> bool:
    """Check if FNIRSI FNB58 is available at the given address."""
    try:
        with FNIRSI_FNB58_Reader(address, timeout=5.0) as reader:
            data = reader.read_single(retries=1)
            return data is not None
    except Exception:
        return False


# ============================================================================
# Main - Test the module
# ============================================================================

if __name__ == "__main__":
    import sys

    print("USB Power Tester Reader")
    print("=" * 50)

    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--ble" or sys.argv[1] == "-b":
            # BLE mode (FNB58)
            if len(sys.argv) > 2:
                address = sys.argv[2]
            else:
                print("Scanning for FNB58...")
                address = scan_for_fnb58()
                if not address:
                    print("FNB58 not found. Please specify address:")
                    print(f"  {sys.argv[0]} --ble <MAC_ADDRESS>")
                    sys.exit(1)

            print(f"\nTesting FNIRSI FNB58 at {address}")
            print("-" * 50)

            if not check_fnb58_available(address):
                print(f"FNB58 not responding at {address}")
                sys.exit(1)

            with FNIRSI_FNB58_Reader(address) as reader:
                print("Reading 5 samples...")
                for i in range(5):
                    data = reader.read_single()
                    if data:
                        print(f"  [{i+1}] V={data['voltage']:.3f}V, "
                              f"A={data['current']:.4f}A, "
                              f"W={data['power']:.4f}W")
                    else:
                        print(f"  [{i+1}] Failed to read")
                    time.sleep(1)

                print("\nAveraged reading (3 samples):")
                avg = reader.read_averaged(samples=3)
                if avg:
                    print(f"  V={avg['voltage']:.3f}V, "
                          f"A={avg['current']:.4f}A, "
                          f"W={avg['power']:.4f}W")

        elif sys.argv[1] == "--scan" or sys.argv[1] == "-s":
            # Scan for devices
            print("Scanning for BLE devices...")
            address = scan_for_fnb58(timeout=15.0)
            if address:
                print(f"\nFound FNB58 at: {address}")
                print(f"Use: {sys.argv[0]} --ble {address}")
            else:
                print("No FNB58 found. Make sure it's powered on.")

        else:
            # RFCOMM mode (J7-C, UM series)
            port = sys.argv[1]
            print(f"\nTesting RFCOMM device at {port}")
            print("-" * 50)

            if not check_usb_tester_available(port):
                print(f"USB Tester not available on {port}")
                print("\nSetup instructions:")
                print("1. sudo bluetoothctl -> scan on -> pair <MAC> -> trust <MAC>")
                print("2. sudo rfcomm bind 0 <MAC_ADDRESS> 1")
                sys.exit(1)

            with USBTesterReader(port) as reader:
                print("Reading 5 samples...")
                for i in range(5):
                    data = reader.read_single()
                    if data:
                        print(f"  [{i+1}] V={data['voltage']:.2f}V, "
                              f"A={data['current']:.3f}A, "
                              f"W={data['power']:.3f}W")
                    else:
                        print(f"  [{i+1}] Failed to read")
                    time.sleep(1)

    else:
        print("\nUsage:")
        print(f"  {sys.argv[0]} --scan              # Scan for BLE devices")
        print(f"  {sys.argv[0]} --ble <MAC>         # Connect to FNB58")
        print(f"  {sys.argv[0]} /dev/rfcomm0        # Connect to J7-C/UM series")
        print("\nExamples:")
        print(f"  {sys.argv[0]} --scan")
        print(f"  {sys.argv[0]} --ble 98:DA:B0:08:A1:82")
        print(f"  {sys.argv[0]} /dev/rfcomm0")
