#!/bin/bash
# Setup script for J7-C / KJ-KayJI USB Tester Bluetooth connection on Raspberry Pi
#
# This script helps you:
# 1. Find your USB tester's Bluetooth MAC address
# 2. Pair and trust the device
# 3. Bind it to /dev/rfcomm0
#
# Usage: sudo ./setup_usb_tester_bluetooth.sh

set -e

echo "=============================================="
echo "  J7-C USB Tester Bluetooth Setup"
echo "=============================================="
echo ""

# Check if running as root
if [ "$EUID" -ne 0 ]; then
    echo "Please run as root: sudo $0"
    exit 1
fi

# Install dependencies
echo "[1/5] Installing dependencies..."
apt-get update -qq
apt-get install -y -qq bluez python3-serial > /dev/null 2>&1
pip3 install pyserial --quiet 2>/dev/null || true
echo "      Done."

# Enable Bluetooth
echo "[2/5] Enabling Bluetooth service..."
systemctl enable bluetooth
systemctl start bluetooth
sleep 2
echo "      Done."

# Scan for devices
echo ""
echo "[3/5] Scanning for USB Tester (look for UC96_SPP or similar)..."
echo "      This will scan for 15 seconds..."
echo ""

# Start scan and capture output
timeout 15 bluetoothctl scan on &
SCAN_PID=$!
sleep 15
kill $SCAN_PID 2>/dev/null || true

echo ""
echo "=============================================="
echo "  Available Bluetooth Devices"
echo "=============================================="
bluetoothctl devices

echo ""
echo "Look for a device named 'UC96_SPP' or 'UC96_BLE' or similar."
echo ""
read -p "Enter the MAC address of your USB tester (e.g., XX:XX:XX:XX:XX:XX): " MAC_ADDRESS

if [ -z "$MAC_ADDRESS" ]; then
    echo "No MAC address entered. Exiting."
    exit 1
fi

# Validate MAC format
if ! [[ $MAC_ADDRESS =~ ^([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}$ ]]; then
    echo "Invalid MAC address format. Please use XX:XX:XX:XX:XX:XX"
    exit 1
fi

echo ""
echo "[4/5] Pairing and trusting device $MAC_ADDRESS..."

# Pair device
bluetoothctl << EOF
power on
agent on
default-agent
pair $MAC_ADDRESS
trust $MAC_ADDRESS
quit
EOF

sleep 2
echo "      Done."

# Bind rfcomm
echo ""
echo "[5/5] Binding to /dev/rfcomm0..."

# Remove existing binding if any
rfcomm release 0 2>/dev/null || true

# Bind new device (channel 2 for RFCOMM SPP)
rfcomm bind 0 $MAC_ADDRESS 2

if [ -e /dev/rfcomm0 ]; then
    echo "      Success! Device bound to /dev/rfcomm0"
else
    echo "      Warning: /dev/rfcomm0 not created. Trying channel 1..."
    rfcomm release 0 2>/dev/null || true
    rfcomm bind 0 $MAC_ADDRESS 1
fi

# Set permissions
chmod 666 /dev/rfcomm0 2>/dev/null || true

echo ""
echo "=============================================="
echo "  Setup Complete!"
echo "=============================================="
echo ""
echo "Your USB tester should now be available at: /dev/rfcomm0"
echo ""
echo "To test it, run:"
echo "  python3 usb_tester_reader.py /dev/rfcomm0"
echo ""
echo "To make this persistent across reboots, add this line to /etc/rc.local:"
echo "  rfcomm bind 0 $MAC_ADDRESS 2"
echo ""

# Save MAC address for reference
echo "$MAC_ADDRESS" > /home/pi/.usb_tester_mac
chown pi:pi /home/pi/.usb_tester_mac 2>/dev/null || true
echo "MAC address saved to /home/pi/.usb_tester_mac"
