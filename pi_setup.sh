#!/bin/bash
# Setup script to run on Raspberry Pi
# Run this after transferring files

set -e

echo "=== Raspberry Pi Benchmarking Setup ==="

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "Working directory: $SCRIPT_DIR"

# Create Python virtual environment
echo "Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install dependencies
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install ai-edge-litert numpy scipy matplotlib psutil

# Update paths in the Python script
echo "Updating paths in benchmarking script..."

# Create a modified version with correct paths
sed -i "s|NPY_PATH = '.*'|NPY_PATH = '$SCRIPT_DIR/dataset/dataset_all/npy-files-all'|" benchmarking+inference_cpu_only_usb.py
sed -i "s|TEST_DIR = '.*test_recordings.*'|TEST_DIR = '$SCRIPT_DIR/dataset/dataset_all/test_recordings_split_1_sec_all'|" benchmarking+inference_cpu_only_usb.py
sed -i "s|MODEL_PATH = '.*'|MODEL_PATH = '$SCRIPT_DIR/model_all_last.tflite'|" benchmarking+inference_cpu_only_usb.py

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To run the benchmark:"
echo "  source venv/bin/activate"
echo "  python3 benchmarking+inference_cpu_only_usb.py"
echo ""
echo "Have your USB power meter ready - the script will prompt you to enter readings!"
