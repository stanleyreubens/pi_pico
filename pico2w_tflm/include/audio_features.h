#ifndef AUDIO_FEATURES_H
#define AUDIO_FEATURES_H

#include <stdint.h>

// Audio configuration matching the Python script
#define SAMPLE_RATE 8000
#define AUDIO_LENGTH 7680  // ~960ms at 8kHz
#define FRAME_SIZE 256
#define HOP_SIZE 256
#define NUM_FRAMES (AUDIO_LENGTH / HOP_SIZE)  // 30 frames
#define NUM_FILTERS 16
#define FFT_SIZE 256

// Feature extraction output shape: [30, 16, 1]
#define FEATURE_ROWS NUM_FRAMES
#define FEATURE_COLS NUM_FILTERS
#define FEATURE_CHANNELS 1
#define FEATURE_SIZE (FEATURE_ROWS * FEATURE_COLS * FEATURE_CHANNELS)

// Function to extract mel-filterbank features from audio
// Input: audio samples (int16_t array of AUDIO_LENGTH samples)
// Output: features array (float, shape [30, 16, 1])
void extract_features(const int16_t* audio, float* features);

// Integer-only version for quantized models
void extract_features_int(const int16_t* audio, int8_t* features);

#endif // AUDIO_FEATURES_H
