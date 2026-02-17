#!/usr/bin/env python3
"""
Debug script for FNIRSI FNB58 - shows raw BLE packets to diagnose parsing issues.

Usage: python3 debug_fnb58.py [MAC_ADDRESS]
"""

import asyncio
import struct
from bleak import BleakClient, BleakScanner

WRITE_CHARACTERISTIC = "0000ffe9-0000-1000-8000-00805f9b34fb"
NOTIFY_CHARACTERISTIC = "0000ffe4-0000-1000-8000-00805f9b34fb"
WRITE_VALUES = [bytes([0xaa, 0x81, 0x00, 0xf4]), bytes([0xaa, 0x82, 0x00, 0xa7])]

packet_count = 0

def parse_and_show(data: bytearray):
    """Parse packet and show all possible interpretations."""
    global packet_count
    packet_count += 1

    print(f"\n{'='*60}")
    print(f"PACKET #{packet_count}")
    print(f"{'='*60}")
    print(f"Length: {len(data)} bytes")
    print(f"Raw hex: {data.hex()}")
    print(f"Raw bytes: {list(data)}")

    # Try different offsets
    print(f"\n--- Trying different offsets (scale=10000) ---")
    for offset in [0, 2, 4, 8, 12, 16, 20, 21, 24]:
        if len(data) >= offset + 12:
            try:
                values = struct.unpack_from('<iii', data, offset)
                v = values[0] / 10000
                a = values[1] / 10000
                w = values[2] / 10000
                valid = "✓" if (0 < v < 30 and 0 <= a < 10) else "✗"
                print(f"  Offset {offset:2d}: V={v:8.4f}, A={a:8.4f}, W={w:8.4f} {valid}")
            except:
                pass

    # Try different scales at offset 21
    print(f"\n--- Trying different scales at offset=21 ---")
    if len(data) >= 33:
        values = struct.unpack_from('<iii', data, 21)
        for scale in [1, 10, 100, 1000, 10000, 100000]:
            v = values[0] / scale
            a = values[1] / scale
            w = values[2] / scale
            valid = "✓" if (0 < v < 30 and 0 <= a < 10) else "✗"
            print(f"  Scale {scale:6d}: V={v:10.4f}, A={a:10.4f}, W={w:10.4f} {valid}")

    # Try unsigned integers
    print(f"\n--- Trying unsigned ints at offset=21 ---")
    if len(data) >= 33:
        values = struct.unpack_from('<III', data, 21)  # Unsigned
        for scale in [1000, 10000, 100000]:
            v = values[0] / scale
            a = values[1] / scale
            w = values[2] / scale
            valid = "✓" if (0 < v < 30 and 0 <= a < 10) else "✗"
            print(f"  Scale {scale:6d}: V={v:10.4f}, A={a:10.4f}, W={w:10.4f} {valid}")


async def notification_handler(sender, data):
    parse_and_show(data)


async def main(address: str):
    print(f"Connecting to FNB58 at {address}...")

    async with BleakClient(address, timeout=15.0) as client:
        print(f"Connected!")

        # Subscribe to notifications
        await client.start_notify(NOTIFY_CHARACTERISTIC, notification_handler)

        # Send init commands
        for cmd in WRITE_VALUES:
            await client.write_gatt_char(WRITE_CHARACTERISTIC, cmd)
            await asyncio.sleep(0.1)

        print("\nListening for packets (Ctrl+C to stop)...")
        print("Looking for valid readings where V=~5V and A=~0.1-1A")

        # Listen for 30 seconds
        try:
            await asyncio.sleep(30)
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
    import sys

    if len(sys.argv) > 1:
        address = sys.argv[1]
    else:
        address = asyncio.run(scan_and_connect())
        if not address:
            print("FNB58 not found. Please specify MAC address.")
            print(f"Usage: {sys.argv[0]} <MAC_ADDRESS>")
            sys.exit(1)

    try:
        asyncio.run(main(address))
    except KeyboardInterrupt:
        print("\nStopped.")
