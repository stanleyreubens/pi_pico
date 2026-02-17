#!/bin/bash
# Transfer benchmarking files to Raspberry Pi
# Usage: ./transfer_to_pi.sh <pi-ip-address> [username]
# Example: ./transfer_to_pi.sh 192.168.1.100 pi

set -e

PI_IP="${1:-}"
PI_USER="${2:-pi}"

if [ -z "$PI_IP" ]; then
    echo "Usage: ./transfer_to_pi.sh <pi-ip-address> [username]"
    echo "Example: ./transfer_to_pi.sh 192.168.1.100 pi"
    exit 1
fi

PI_DEST="/home/$PI_USER/benchmarking_items"

echo "=== Transferring to $PI_USER@$PI_IP:$PI_DEST ==="

# Create remote directory
ssh "$PI_USER@$PI_IP" "mkdir -p '$PI_DEST'"

# Transfer files
echo "Transferring Python script..."
scp benchmarking+inference_cpu_only_usb.py "$PI_USER@$PI_IP:$PI_DEST/"

echo "Transferring model..."
scp model_all_last.tflite "$PI_USER@$PI_IP:$PI_DEST/"

echo "Transferring dataset (this may take a while)..."
scp -r dataset "$PI_USER@$PI_IP:$PI_DEST/"

echo "Transferring setup script..."
scp pi_setup.sh "$PI_USER@$PI_IP:$PI_DEST/"

echo ""
echo "=== Transfer Complete ==="
echo ""
echo "Now SSH into your Pi and run:"
echo "  ssh $PI_USER@$PI_IP"
echo "  cd $PI_DEST"
echo "  chmod +x pi_setup.sh && ./pi_setup.sh"
echo "  source venv/bin/activate"
echo "  python3 benchmarking+inference_cpu_only_usb.py"
