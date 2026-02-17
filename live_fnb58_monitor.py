#!/usr/bin/env python3
"""
Live monitor for FNIRSI FNB58 - prints readings in real-time to compare with display.
Press Enter to freeze/capture a reading for comparison.

Usage: python3 live_fnb58_monitor.py [MAC_ADDRESS]
"""

import asyncio
import struct
import sys
import select
from bleak import BleakClient, BleakScanner

WRITE_CHARACTERISTIC = "0000ffe9-0000-1000-8000-00805f9b34fb"
NOTIFY_CHARACTERISTIC = "0000ffe4-0000-1000-8000-00805f9b34fb"
WRITE_VALUES = [bytes([0xaa, 0x81, 0x00, 0xf4]), bytes([0xaa, 0x82, 0x00, 0xa7])]

DATA_OFFSET = 21
SCALE = 10000

# Store latest reading
latest_voltage = 0.0
latest_current = 0.0
latest_power = 0.0
frozen = False
freeze_count = 0


def notification_handler(sender, data: bytearray):
    """Handle incoming BLE notifications and store values."""
    global latest_voltage, latest_current, latest_power

    if len(data) >= 45:
        try:
            values = struct.unpack_from('<iii', data, DATA_OFFSET)
            voltage = values[0] / SCALE
            current = values[1] / SCALE
            power = values[2] / SCALE

            if 0.0 <= voltage <= 30.0 and 0.0 <= current <= 10.0:
                latest_voltage = voltage
                latest_current = current
                latest_power = power
        except:
            pass


def check_key_press():
    """Check if Enter key was pressed (non-blocking)."""
    if select.select([sys.stdin], [], [], 0)[0]:
        sys.stdin.readline()
        return True
    return False


async def main(address: str):
    global frozen, freeze_count

    print(f"Connecting to FNB58 at {address}...")

    async with BleakClient(address, timeout=15.0) as client:
        print(f"Connected!")
        print("=" * 50)
        print("INSTRUCTIONS:")
        print("  - Watch the live values update below")
        print("  - Press ENTER to FREEZE the current reading")
        print("  - Compare the frozen value to your FNB58 display")
        print("  - Press ENTER again to unfreeze and continue")
        print("  - Press Ctrl+C to stop")
        print("=" * 50)
        print()

        await client.start_notify(NOTIFY_CHARACTERISTIC, notification_handler)

        for cmd in WRITE_VALUES:
            await client.write_gatt_char(WRITE_CHARACTERISTIC, cmd)
            await asyncio.sleep(0.1)

        try:
            while True:
                # Check for Enter key
                if check_key_press():
                    if not frozen:
                        frozen = True
                        freeze_count += 1
                        print(f"\n>>> FROZEN #{freeze_count} <<<")
                        print(f"    V={latest_voltage:.5f}  A={latest_current:.5f}  W={latest_power:.5f}")
                        print("    Compare this to your FNB58 display now!")
                        print("    Press ENTER to unfreeze...\n")
                    else:
                        frozen = False
                        print(">>> UNFROZEN - Live values resuming <<<\n")

                # Display live values (only if not frozen)
                if not frozen:
                    print(f"\rLIVE: V={latest_voltage:.5f}  A={latest_current:.5f}  W={latest_power:.5f}    ", end="", flush=True)

                await asyncio.sleep(0.1)

        except asyncio.CancelledError:
            pass

        await client.stop_notify(NOTIFY_CHARACTERISTIC)


async def scan_and_connect():
    print("Scanning for FNB58...")
    devices = await BleakScanner.discover(timeout=10.0)

    for device in devices:
        if device.name and ("FNB58" in device.name.upper() or "FNIRSI" in device.name.upper()):
            print(f"Found: {device.name} at {device.address}")
            return device.address

    return None


if __name__ == "__main__":
    if len(sys.argv) > 1:
        address = sys.argv[1]
    else:
        address = asyncio.run(scan_and_connect())
        if not address:
            print("FNB58 not found. Please specify MAC address.")
            sys.exit(1)

    try:
        asyncio.run(main(address))
    except KeyboardInterrupt:
        print("\n\nStopped.")
