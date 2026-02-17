# Raspberry Pi TFLite Benchmarking Setup Guide

This guide documents how to set up the TFLite-based audio classification benchmarking script on a Raspberry Pi.

## Overview

The benchmarking script runs audio classification inference using TensorFlow Lite on a Raspberry Pi, measuring:
- Inference time per sample
- CPU usage
- Power consumption (via manual USB digital tester input)

## Prerequisites

### On Raspberry Pi
- Raspberry Pi (tested on Pi 5)
- Python 3.x
- Virtual environment (recommended)

### On Development Machine (Mac/PC)
- Python with TensorFlow installed (for model conversion)

## Setup Steps

### 1. Create Python Virtual Environment on Pi

```bash
python3 -m venv tensorflow_env
source tensorflow_env/bin/activate
```

### 2. Install Required Packages on Pi

```bash
pip install ai-edge-litert numpy scipy matplotlib psutil
```

### 3. Convert Keras Model to TFLite (on Mac/PC with TensorFlow)

If you have a `.h5` Keras model, convert it to TFLite format:

```bash
# Install TensorFlow if not already installed
pip install tensorflow

# Run the conversion script
python convert_h5_to_tflite.py
```

The conversion script (`convert_h5_to_tflite.py`):
```python
import tensorflow as tf

H5_MODEL_PATH = 'model_all_last.h5'
TFLITE_MODEL_PATH = 'model_all_last.tflite'

model = tf.keras.models.load_model(H5_MODEL_PATH)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open(TFLITE_MODEL_PATH, 'wb') as f:
    f.write(tflite_model)
```

### 4. Transfer Files to Raspberry Pi

Copy the following to your Pi:
- `benchmarking+inference_cpu_only_usb.py` (the main script)
- `model_all_last.tflite` (the converted model)
- Dataset folder with test audio files

```bash
scp model_all_last.tflite pi@<pi-ip>:"/home/pi/benchmarking items/"
scp benchmarking+inference_cpu_only_usb.py pi@<pi-ip>:"/home/pi/benchmarking items/"
```

### 5. Configure Paths in Script

Edit the script to match your Pi's directory structure:

```python
# ==== CONFIG ====
SAMPLE_RATE = 8000
NPY_PATH = '/home/pi/benchmarking items/dataset/dataset_all/npy-files-all'
TEST_DIR = '/home/pi/benchmarking items/dataset/dataset_all/test_recordings_split_1_sec_all'
MODEL_PATH = '/home/pi/benchmarking items/model_all_last.tflite'
PLOTS_DIR = 'Inference+benchmarking'
```

### 6. Directory Structure

Ensure your Pi has this structure:
```
/home/pi/benchmarking items/
├── benchmarking+inference_cpu_only_usb.py
├── model_all_last.tflite
├── dataset/
│   └── dataset_all/
│       ├── npy-files-all/          # Label .npy files
│       └── test_recordings_split_1_sec_all/
│           ├── Backward/           # Test .wav files by class
│           ├── Forward/
│           └── ...
└── Inference+benchmarking/         # Output directory (created automatically)
```

### 7. Run the Benchmarking Script

```bash
cd ~/benchmarking\ items
source ~/tensorflow_env/bin/activate
python3 benchmarking+inference_cpu_only_usb.py
```

## Key Changes Made for Pi Compatibility

The original script used Keras, which requires full TensorFlow. For Raspberry Pi, we made these changes:

1. **Replaced Keras with TFLite Runtime**:
   ```python
   # Before
   import keras
   model = keras.models.load_model(MODEL_PATH)
   preds = model.predict(features, verbose=0)

   # After
   from ai_edge_litert.interpreter import Interpreter
   interpreter = Interpreter(model_path=MODEL_PATH)
   interpreter.allocate_tensors()
   input_details = interpreter.get_input_details()
   output_details = interpreter.get_output_details()

   # For inference:
   interpreter.set_tensor(input_details[0]['index'], features)
   interpreter.invoke()
   preds = interpreter.get_tensor(output_details[0]['index'])
   ```

2. **Changed model format** from `.h5` to `.tflite`

3. **Updated paths** to match Pi directory structure

## Output

The script generates:
- `Inference+benchmarking/<device>_<time>_test_results_cpu_6_24.txt` - Inference results log
- `Inference+benchmarking/<device>_<time>_resource_usage_cpu_6_24.csv` - Resource usage data
- Various `.png` plots for CPU usage, RAM, power consumption

## Troubleshooting

### "No module named 'ai_edge_litert'"
```bash
pip install ai-edge-litert
```

### "Could not open 'model.tflite'"
- Check the MODEL_PATH matches your actual file location
- Verify the .tflite file exists: `ls -la ~/benchmarking\ items/*.tflite`

### "No module named 'tensorflow'" (on Pi)
- You don't need TensorFlow on the Pi - only `ai-edge-litert`
- TensorFlow is only needed on your dev machine for model conversion

### Import errors for keras
- Ensure you're using the modified script that uses `ai_edge_litert` instead of `keras`
