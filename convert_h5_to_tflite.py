"""
Convert Keras .h5 model to TFLite format.
Run this script on a machine with TensorFlow installed (not on the Pi).

Usage:
    python convert_h5_to_tflite.py
"""

import tensorflow as tf

# Path to your .h5 model
H5_MODEL_PATH = 'model_all_last.h5'
# Output path for .tflite model
TFLITE_MODEL_PATH = 'model_all_last.tflite'

# Load the Keras model
print(f"Loading model from {H5_MODEL_PATH}...")
model = tf.keras.models.load_model(H5_MODEL_PATH)

# Convert to TFLite
print("Converting to TFLite format...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the TFLite model
print(f"Saving TFLite model to {TFLITE_MODEL_PATH}...")
with open(TFLITE_MODEL_PATH, 'wb') as f:
    f.write(tflite_model)

print(f"Conversion complete! Model saved to {TFLITE_MODEL_PATH}")
print(f"Now copy {TFLITE_MODEL_PATH} to your Raspberry Pi.")
