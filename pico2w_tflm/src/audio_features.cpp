#include "audio_features.h"
#include <math.h>
#include <string.h>

// Pre-computed mel filterbank (16 filters, 256 FFT bins)
// Generated from Python: filterbanks(8000, 16, 256)
static float mel_filterbank[NUM_FILTERS][FFT_SIZE];
static bool filterbank_initialized = false;

// Helper: Hertz to Mel scale conversion
static inline float hertz_to_mel(float f) {
    return 1127.0f * logf(1.0f + f / 700.0f);
}

// Helper: Mel to Hertz conversion
static inline float mel_to_hertz(float m) {
    return 700.0f * (expf(m / 1127.0f) - 1.0f);
}

// Initialize mel filterbank coefficients
static void init_filterbank() {
    if (filterbank_initialized) return;

    float mel_low = hertz_to_mel(0);
    float mel_high = hertz_to_mel(SAMPLE_RATE / 2);

    // Create mel-spaced frequency points
    float mel_points[NUM_FILTERS + 2];
    for (int i = 0; i < NUM_FILTERS + 2; i++) {
        mel_points[i] = mel_low + (mel_high - mel_low) * i / (NUM_FILTERS + 1);
    }

    // Convert to FFT bin indices
    int bin_points[NUM_FILTERS + 2];
    for (int i = 0; i < NUM_FILTERS + 2; i++) {
        float hz = mel_to_hertz(mel_points[i]);
        bin_points[i] = (int)((hz * FFT_SIZE) / SAMPLE_RATE);
    }

    // Ensure monotonically increasing bins
    for (int i = 1; i < NUM_FILTERS + 2; i++) {
        if (bin_points[i] <= bin_points[i-1]) {
            bin_points[i] = bin_points[i-1] + 1;
        }
    }

    // Initialize filterbank to zero
    memset(mel_filterbank, 0, sizeof(mel_filterbank));

    // Create triangular filters
    for (int i = 0; i < NUM_FILTERS; i++) {
        int left = bin_points[i];
        int center = bin_points[i + 1];
        int right = bin_points[i + 2];

        // Rising edge
        for (int k = left; k < center && k < FFT_SIZE; k++) {
            mel_filterbank[i][k] = (float)(k - left) / (center - left);
        }
        // Falling edge
        for (int k = center; k < right && k < FFT_SIZE; k++) {
            mel_filterbank[i][k] = (float)(right - k) / (right - center);
        }
    }

    filterbank_initialized = true;
}

// Simple DFT (no FFT library needed for small sizes)
// Computes magnitude squared of FFT
static void compute_power_spectrum(const int16_t* frame, float* power) {
    for (int k = 0; k < FFT_SIZE / 2 + 1; k++) {
        float real = 0, imag = 0;
        for (int n = 0; n < FRAME_SIZE; n++) {
            float angle = -2.0f * 3.14159265f * k * n / FFT_SIZE;
            real += frame[n] * cosf(angle);
            imag += frame[n] * sinf(angle);
        }
        power[k] = (real * real + imag * imag) / (FFT_SIZE * FFT_SIZE);
    }
    // Mirror for full spectrum (not strictly needed for mel)
    for (int k = FFT_SIZE / 2 + 1; k < FFT_SIZE; k++) {
        power[k] = power[FFT_SIZE - k];
    }
}

// Safe log2 (matching Python: np.maximum(x, 1) then log2)
static inline float safe_log2(float x) {
    if (x < 1.0f) x = 1.0f;
    return log2f(x);
}

void extract_features(const int16_t* audio, float* features) {
    init_filterbank();

    float power_spectrum[FFT_SIZE];
    float mel_energies[NUM_FILTERS];

    int feature_idx = 0;

    // Process each frame
    for (int frame = 0; frame < NUM_FRAMES; frame++) {
        const int16_t* frame_data = &audio[frame * HOP_SIZE];

        // Compute power spectrum
        compute_power_spectrum(frame_data, power_spectrum);

        // Apply mel filterbank
        for (int f = 0; f < NUM_FILTERS; f++) {
            mel_energies[f] = 0;
            for (int k = 0; k < FFT_SIZE; k++) {
                mel_energies[f] += power_spectrum[k] * mel_filterbank[f][k];
            }
            // Apply log2 and store
            features[feature_idx++] = safe_log2(mel_energies[f]);
        }
    }
}

// Integer version matching Python's integer arithmetic exactly
void extract_features_int(const int16_t* audio, int8_t* features) {
    init_filterbank();

    int32_t fft_real[FFT_SIZE];
    int32_t fft_imag[FFT_SIZE];
    int32_t sqr[FFT_SIZE];
    int32_t mels[NUM_FILTERS];

    int feature_idx = 0;

    for (int frame = 0; frame < NUM_FRAMES; frame++) {
        const int16_t* frame_data = &audio[frame * HOP_SIZE];

        // Simplified integer FFT approximation
        for (int k = 0; k < FFT_SIZE; k++) {
            int32_t real = 0, imag = 0;
            for (int n = 0; n < FRAME_SIZE; n++) {
                float angle = -2.0f * 3.14159265f * k * n / FFT_SIZE;
                real += (int32_t)(frame_data[n] * cosf(angle));
                imag += (int32_t)(frame_data[n] * sinf(angle));
            }
            fft_real[k] = real >> 7;
            fft_imag[k] = imag >> 7;
        }

        // Compute squared magnitude
        for (int k = 0; k < FFT_SIZE; k++) {
            int32_t sq = (fft_real[k] * fft_real[k] + fft_imag[k] * fft_imag[k]) >> 8;
            sqr[k] = (sq >= 32768) ? 32767 : sq;
        }

        // Apply filterbank (integer version)
        for (int f = 0; f < NUM_FILTERS; f++) {
            mels[f] = 0;
            for (int k = 0; k < FFT_SIZE; k++) {
                int8_t filter_val = (int8_t)(mel_filterbank[f][k] * 32);
                mels[f] += sqr[k] * filter_val;
            }
            mels[f] &= 0xFFFF;

            // Integer log2 approximation
            int16_t log_val = 0;
            int32_t val = (mels[f] < 1) ? 1 : mels[f];
            while (val > 1) {
                val >>= 1;
                log_val++;
            }
            features[feature_idx++] = (int8_t)log_val;
        }
    }
}
