#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "pico/cyw43_arch.h"
#include "hardware/timer.h"

// TensorFlow Lite Micro includes
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Local includes
#include "audio_features.h"
#include "model_data.h"

// Labels (must match training order from npy-files-all - alphabetically sorted)
const char* labels[] = {
    "backward",
    "backward_people_talking",
    "backward_vehicle_sound",
    "backward_white_noise",
    "forward",
    "forward_people_talking",
    "forward_vehicle_sound",
    "forward_white_noise",
    "left",
    "left_people_talking",
    "left_vehicle_sound",
    "left_white_noise",
    "right",
    "right_people_talking",
    "right_vehicle_sound",
    "right_white_noise",
    "sit",
    "sit_people_talking",
    "sit_vehicle_sound",
    "sit_white_noise",
    "stand",
    "stand_people_talking",
    "stand_vehicle_sound",
    "stand_white_noise",
    "unknown",
    "unknown_people_talking",
    "unknown_vehicle_sound",
    "unknown_white_noise"
};
const int num_labels = sizeof(labels) / sizeof(labels[0]);

// TensorFlow Lite Micro arena size
constexpr int kTensorArenaSize = 100 * 1024;  // 100KB
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

// Model and interpreter
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Test audio data (sine wave for testing or received from host)
int16_t test_audio[AUDIO_LENGTH];

// Buffer for receiving audio from host
int16_t received_audio[AUDIO_LENGTH];
bool audio_received = false;
char received_label[64] = "";

// Timing statistics
uint32_t inference_count = 0;
uint64_t total_inference_time_us = 0;
float min_inference_ms = 999999.0f;
float max_inference_ms = 0.0f;

// Power meter readings (manual entry)
float meter_voltage = 0.0f;
float meter_current_ma = 0.0f;
float meter_power_mw = 0.0f;

// Memory tracking
uint32_t model_size_bytes = 0;
uint32_t arena_used_bytes = 0;

void generate_test_audio() {
    for (int i = 0; i < AUDIO_LENGTH; i++) {
        float t = (float)i / SAMPLE_RATE;
        test_audio[i] = (int16_t)(16000 * sinf(2.0f * 3.14159f * 440.0f * t));
    }
}

// Read a line from serial input (for label/filename)
int read_line(char* buffer, int max_len, int timeout_ms) {
    int idx = 0;
    while (idx < max_len - 1) {
        int c = getchar_timeout_us(timeout_ms * 1000);
        if (c == PICO_ERROR_TIMEOUT) {
            buffer[idx] = '\0';
            return -1;  // Timeout
        }
        if (c == '\r' || c == '\n') {
            buffer[idx] = '\0';
            return idx;  // Success
        }
        buffer[idx++] = (char)c;
    }
    buffer[idx] = '\0';
    return idx;
}

// Receive audio data from host via serial
// Protocol: Host sends "AUDIO:<samples>:<label>\n" followed by binary int16 data
bool receive_audio_from_host() {
    printf("AUDIO_READY\n");
    fflush(stdout);

    // Read header line: "AUDIO:<num_samples>:<label>"
    char header[128];
    int header_len = read_line(header, sizeof(header), 5000);
    if (header_len < 0) {
        printf("ERROR: Timeout waiting for audio header\n");
        return false;
    }

    // Parse header
    if (strncmp(header, "AUDIO:", 6) != 0) {
        printf("ERROR: Invalid header '%s'\n", header);
        return false;
    }

    char* ptr = header + 6;
    int num_samples = atoi(ptr);

    // Find label after second colon
    char* label_ptr = strchr(ptr, ':');
    if (label_ptr) {
        strncpy(received_label, label_ptr + 1, sizeof(received_label) - 1);
        received_label[sizeof(received_label) - 1] = '\0';
    } else {
        received_label[0] = '\0';
    }

    if (num_samples <= 0 || num_samples > AUDIO_LENGTH) {
        printf("ERROR: Invalid sample count %d (max %d)\n", num_samples, AUDIO_LENGTH);
        return false;
    }

    printf("Receiving %d samples (label: %s)...\n", num_samples, received_label);
    fflush(stdout);

    // Send acknowledgment to start binary transfer
    printf("SEND_DATA\n");
    fflush(stdout);

    // Receive binary audio data (int16_t, little-endian)
    uint8_t* audio_bytes = (uint8_t*)received_audio;
    int bytes_needed = num_samples * 2;  // 2 bytes per int16
    int bytes_received = 0;

    while (bytes_received < bytes_needed) {
        int c = getchar_timeout_us(10000000);  // 10 second timeout
        if (c == PICO_ERROR_TIMEOUT) {
            printf("ERROR: Timeout receiving audio data at byte %d/%d\n", bytes_received, bytes_needed);
            return false;
        }
        audio_bytes[bytes_received++] = (uint8_t)c;
    }

    // Pad with zeros if fewer samples than AUDIO_LENGTH
    for (int i = num_samples; i < AUDIO_LENGTH; i++) {
        received_audio[i] = 0;
    }

    // Copy to test_audio for inference
    memcpy(test_audio, received_audio, AUDIO_LENGTH * sizeof(int16_t));
    audio_received = true;

    printf("AUDIO_RECEIVED:%d\n", num_samples);
    fflush(stdout);
    return true;
}

// Read a float value from serial input
float read_float_input(const char* prompt) {
    char buffer[32];
    int idx = 0;

    printf("%s", prompt);
    fflush(stdout);

    while (idx < 31) {
        int c = getchar_timeout_us(30000000);  // 30 second timeout
        if (c == PICO_ERROR_TIMEOUT) {
            printf("\nTimeout - using 0.0\n");
            return 0.0f;
        }
        if (c == '\r' || c == '\n') {
            buffer[idx] = '\0';
            printf("\n");
            break;
        }
        if ((c >= '0' && c <= '9') || c == '.' || c == '-') {
            buffer[idx++] = (char)c;
            printf("%c", c);  // Echo character
            fflush(stdout);
        }
    }
    buffer[idx] = '\0';
    return (float)atof(buffer);
}

bool setup_model() {
    printf("\n=== Audio Classifier for Pico 2W ===\n");
    printf("Model size: %u bytes\n", g_model_data_len);
    printf("Tensor arena: %d bytes\n", kTensorArenaSize);
    model_size_bytes = g_model_data_len;

    model = tflite::GetModel(g_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("ERROR: Model schema version %lu doesn't match %d\n",
               model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }
    printf("Model loaded successfully (schema v%lu)\n", model->version());

    static tflite::MicroMutableOpResolver<20> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddMaxPool2D();
    resolver.AddAveragePool2D();
    resolver.AddReshape();
    resolver.AddShape();
    resolver.AddStridedSlice();
    resolver.AddPack();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddRelu();
    resolver.AddRelu6();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddMean();
    resolver.AddPad();
    resolver.AddAdd();
    resolver.AddMul();

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;

    TfLiteStatus allocate_status = interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        printf("ERROR: AllocateTensors() failed\n");
        return false;
    }

    arena_used_bytes = interpreter->arena_used_bytes();
    printf("Tensors allocated successfully\n");
    printf("Arena used: %lu bytes\n", arena_used_bytes);

    input = interpreter->input(0);
    output = interpreter->output(0);

    printf("Input shape: [%d, %d, %d, %d]\n",
           input->dims->data[0], input->dims->data[1],
           input->dims->data[2], input->dims->data[3]);
    printf("Input type: %s\n", input->type == kTfLiteFloat32 ? "float32" : "int8");
    printf("Output classes: %d\n", output->dims->data[1]);

    return true;
}

int run_inference(const int16_t* audio) {
    float features[FEATURE_SIZE];
    extract_features(audio, features);

    if (input->type == kTfLiteFloat32) {
        memcpy(input->data.f, features, FEATURE_SIZE * sizeof(float));
    } else {
        float scale = input->params.scale;
        int zero_point = input->params.zero_point;
        for (int i = 0; i < FEATURE_SIZE; i++) {
            int32_t quantized = (int32_t)(features[i] / scale) + zero_point;
            if (quantized < -128) quantized = -128;
            if (quantized > 127) quantized = 127;
            input->data.int8[i] = (int8_t)quantized;
        }
    }

    uint64_t start_us = time_us_64();
    TfLiteStatus invoke_status = interpreter->Invoke();
    uint64_t end_us = time_us_64();

    if (invoke_status != kTfLiteOk) {
        printf("ERROR: Invoke() failed\n");
        return -1;
    }

    float inference_ms = (end_us - start_us) / 1000.0f;
    total_inference_time_us += (end_us - start_us);
    inference_count++;
    if (inference_ms < min_inference_ms) min_inference_ms = inference_ms;
    if (inference_ms > max_inference_ms) max_inference_ms = inference_ms;

    int num_classes = output->dims->data[1];
    int predicted_class = 0;
    float max_score = -999999.0f;

    if (output->type == kTfLiteFloat32) {
        for (int i = 0; i < num_classes; i++) {
            if (output->data.f[i] > max_score) {
                max_score = output->data.f[i];
                predicted_class = i;
            }
        }
    } else {
        float scale = output->params.scale;
        int zero_point = output->params.zero_point;
        for (int i = 0; i < num_classes; i++) {
            float score = (output->data.int8[i] - zero_point) * scale;
            if (score > max_score) {
                max_score = score;
                predicted_class = i;
            }
        }
    }

    return predicted_class;
}

void print_results(int predicted_class, bool detailed) {
    printf("\n--- Inference Result ---\n");

    if (predicted_class >= 0 && predicted_class < num_labels) {
        printf("Predicted: %s (class %d)\n", labels[predicted_class], predicted_class);
    } else {
        printf("Predicted: class %d\n", predicted_class);
    }

    if (detailed) {
        printf("\nAll scores:\n");
        int num_classes = output->dims->data[1];
        for (int i = 0; i < num_classes && i < num_labels; i++) {
            float score;
            if (output->type == kTfLiteFloat32) {
                score = output->data.f[i];
            } else {
                score = (output->data.int8[i] - output->params.zero_point) * output->params.scale;
            }
            printf("  %s: %.4f\n", labels[i], score);
        }
    }
}

void print_benchmark_stats() {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║           PICO 2W BENCHMARK RESULTS                          ║\n");
    printf("╠══════════════════════════════════════════════════════════════╣\n");
    printf("║ INFERENCE TIMING                                             ║\n");
    printf("║   Total inferences:     %6lu                                ║\n", inference_count);
    if (inference_count > 0) {
        float avg_ms = (total_inference_time_us / inference_count) / 1000.0f;
        printf("║   Average time:         %6.2f ms                            ║\n", avg_ms);
        printf("║   Min time:             %6.2f ms                            ║\n", min_inference_ms);
        printf("║   Max time:             %6.2f ms                            ║\n", max_inference_ms);
        printf("║   Throughput:           %6.2f inf/sec                       ║\n", 1000.0f / avg_ms);
    }
    printf("╠══════════════════════════════════════════════════════════════╣\n");
    printf("║ MEMORY USAGE                                                 ║\n");
    printf("║   Model size:           %6lu bytes (%.1f KB)                 ║\n", model_size_bytes, model_size_bytes / 1024.0f);
    printf("║   Arena allocated:      %6d bytes (%.1f KB)                 ║\n", kTensorArenaSize, kTensorArenaSize / 1024.0f);
    printf("║   Arena used:           %6lu bytes (%.1f KB)                 ║\n", arena_used_bytes, arena_used_bytes / 1024.0f);
    printf("╠══════════════════════════════════════════════════════════════╣\n");
    printf("║ POWER MEASUREMENTS (USB Meter)                               ║\n");
    printf("║   Voltage:              %6.2f V                              ║\n", meter_voltage);
    printf("║   Current:              %6.2f mA                             ║\n", meter_current_ma);
    printf("║   Power:                %6.2f mW                             ║\n", meter_power_mw);
    printf("╚══════════════════════════════════════════════════════════════╝\n");
}

void collect_power_readings() {
    printf("\n=== USB Power Meter Readings ===\n");
    printf("Please read values from your USB power meter.\n\n");

    meter_voltage = read_float_input("Enter Voltage (V): ");
    meter_current_ma = read_float_input("Enter Current (mA): ");
    meter_power_mw = read_float_input("Enter Power (mW): ");

    printf("\nPower readings recorded:\n");
    printf("  Voltage: %.2f V\n", meter_voltage);
    printf("  Current: %.2f mA\n", meter_current_ma);
    printf("  Power:   %.2f mW\n", meter_power_mw);
}

void run_full_benchmark() {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║           FULL BENCHMARK MODE                                ║\n");
    printf("╚══════════════════════════════════════════════════════════════╝\n\n");

    // Reset statistics
    inference_count = 0;
    total_inference_time_us = 0;
    min_inference_ms = 999999.0f;
    max_inference_ms = 0.0f;

    // Collect initial power readings
    printf("STEP 1: Record IDLE power consumption\n");
    printf("        (Before running inferences)\n");
    collect_power_readings();
    float idle_voltage = meter_voltage;
    float idle_current = meter_current_ma;
    float idle_power = meter_power_mw;

    // Run warmup inferences
    printf("\nSTEP 2: Running warmup (10 inferences)...\n");
    for (int i = 0; i < 10; i++) {
        run_inference(test_audio);
        printf(".");
    }
    printf(" Done\n");

    // Reset stats after warmup
    inference_count = 0;
    total_inference_time_us = 0;
    min_inference_ms = 999999.0f;
    max_inference_ms = 0.0f;

    // Run benchmark inferences
    printf("\nSTEP 3: Running benchmark (100 inferences)...\n");
    printf("        Watch your USB meter for LOAD readings!\n\n");

    for (int i = 0; i < 100; i++) {
        int pred = run_inference(test_audio);
        if (i == 0) {
            printf("First prediction: %s\n",
                   (pred >= 0 && pred < num_labels) ? labels[pred] : "unknown");
        }
        printf(".");
        if ((i + 1) % 10 == 0) printf(" %d\n", i + 1);
    }

    // Collect load power readings
    printf("\nSTEP 4: Record LOAD power consumption\n");
    printf("        (During/after running inferences)\n");
    collect_power_readings();
    float load_voltage = meter_voltage;
    float load_current = meter_current_ma;
    float load_power = meter_power_mw;

    // Print full results
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║           COMPLETE BENCHMARK RESULTS                         ║\n");
    printf("╠══════════════════════════════════════════════════════════════╣\n");
    printf("║ DEVICE INFO                                                  ║\n");
    printf("║   Platform:             Raspberry Pi Pico 2W                 ║\n");
    printf("║   CPU:                  RP2350 @ 150 MHz                     ║\n");
    printf("║   RAM:                  520 KB SRAM                          ║\n");
    printf("╠══════════════════════════════════════════════════════════════╣\n");
    printf("║ MODEL INFO                                                   ║\n");
    printf("║   Model size:           %6lu bytes (%.1f KB)                 ║\n", model_size_bytes, model_size_bytes / 1024.0f);
    printf("║   Input shape:          [1, %d, %d, 1]                        ║\n", input->dims->data[1], input->dims->data[2]);
    printf("║   Output classes:       %d                                    ║\n", output->dims->data[1]);
    printf("║   Input type:           %s                              ║\n", input->type == kTfLiteFloat32 ? "float32" : "int8   ");
    printf("╠══════════════════════════════════════════════════════════════╣\n");
    printf("║ INFERENCE TIMING                                             ║\n");
    printf("║   Total inferences:     %6lu                                ║\n", inference_count);
    if (inference_count > 0) {
        float avg_ms = (total_inference_time_us / inference_count) / 1000.0f;
        printf("║   Average time:         %6.2f ms                            ║\n", avg_ms);
        printf("║   Min time:             %6.2f ms                            ║\n", min_inference_ms);
        printf("║   Max time:             %6.2f ms                            ║\n", max_inference_ms);
        printf("║   Throughput:           %6.2f inf/sec                       ║\n", 1000.0f / avg_ms);
    }
    printf("╠══════════════════════════════════════════════════════════════╣\n");
    printf("║ MEMORY USAGE                                                 ║\n");
    printf("║   Arena allocated:      %6d bytes (%.1f KB)                 ║\n", kTensorArenaSize, kTensorArenaSize / 1024.0f);
    printf("║   Arena used:           %6lu bytes (%.1f KB)                 ║\n", arena_used_bytes, arena_used_bytes / 1024.0f);
    printf("╠══════════════════════════════════════════════════════════════╣\n");
    printf("║ POWER MEASUREMENTS                                           ║\n");
    printf("║   IDLE:                                                      ║\n");
    printf("║     Voltage:            %6.2f V                              ║\n", idle_voltage);
    printf("║     Current:            %6.2f mA                             ║\n", idle_current);
    printf("║     Power:              %6.2f mW                             ║\n", idle_power);
    printf("║   LOAD (during inference):                                   ║\n");
    printf("║     Voltage:            %6.2f V                              ║\n", load_voltage);
    printf("║     Current:            %6.2f mA                             ║\n", load_current);
    printf("║     Power:              %6.2f mW                             ║\n", load_power);
    printf("║   DELTA (inference overhead):                                ║\n");
    printf("║     Current:            %6.2f mA                             ║\n", load_current - idle_current);
    printf("║     Power:              %6.2f mW                             ║\n", load_power - idle_power);
    printf("╚══════════════════════════════════════════════════════════════╝\n");
}

int main() {
    stdio_init_all();

    if (cyw43_arch_init()) {
        return -1;
    }

    while (!stdio_usb_connected()) {
        cyw43_arch_gpio_put(CYW43_WL_GPIO_LED_PIN, 1);
        sleep_ms(250);
        cyw43_arch_gpio_put(CYW43_WL_GPIO_LED_PIN, 0);
        sleep_ms(250);
    }

    sleep_ms(500);
    cyw43_arch_gpio_put(CYW43_WL_GPIO_LED_PIN, 1);

    printf("\n\n");
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║     PICO 2W AUDIO CLASSIFIER - ML BENCHMARK                  ║\n");
    printf("╚══════════════════════════════════════════════════════════════╝\n");

    if (!setup_model()) {
        printf("FATAL: Model setup failed!\n");
        while (1) {
            cyw43_arch_gpio_put(CYW43_WL_GPIO_LED_PIN, 1);
            sleep_ms(100);
            cyw43_arch_gpio_put(CYW43_WL_GPIO_LED_PIN, 0);
            sleep_ms(100);
        }
    }

    generate_test_audio();
    printf("\nTest audio generated (440Hz sine wave)\n");

    printf("\n=== COMMANDS ===\n");
    printf("  [a] Receive audio from host and run inference\n");
    printf("  [f] Full benchmark (with power meter readings)\n");
    printf("  [b] Quick batch (100 inferences, no power)\n");
    printf("  [p] Enter power meter readings\n");
    printf("  [s] Show statistics\n");
    printf("  [any] Single inference (test audio)\n");
    printf("  [q] Quit\n\n");

    while (1) {
        cyw43_arch_gpio_put(CYW43_WL_GPIO_LED_PIN, 1);

        int c = getchar_timeout_us(100000);

        if (c == 'q' || c == 'Q') {
            print_benchmark_stats();
            printf("\nExiting...\n");
            break;
        } else if (c == 'f' || c == 'F') {
            run_full_benchmark();
        } else if (c == 'p' || c == 'P') {
            collect_power_readings();
        } else if (c == 's' || c == 'S') {
            print_benchmark_stats();
        } else if (c == 'a' || c == 'A') {
            // Receive audio from host and run inference
            if (receive_audio_from_host()) {
                printf("\nRunning inference on received audio...\n");
                int predicted = run_inference(test_audio);

                // Output result in parseable format
                const char* pred_label = (predicted >= 0 && predicted < num_labels) ? labels[predicted] : "unknown";
                printf("RESULT:%s:%s:%d\n", received_label, pred_label, predicted);

                // Check if prediction matches ground truth
                bool correct = (strcmp(received_label, pred_label) == 0);
                printf("Ground truth: %s\n", received_label);
                printf("Predicted:    %s (class %d)\n", pred_label, predicted);
                printf("Match:        %s\n", correct ? "YES" : "NO");

                float last_inference_ms = (total_inference_time_us / inference_count) / 1000.0f;
                printf("Inference time: %.2f ms\n", last_inference_ms);
            }
        } else if (c == 'b' || c == 'B') {
            printf("\nRunning 100 inferences...\n");
            for (int i = 0; i < 100; i++) {
                int pred = run_inference(test_audio);
                if (i == 0) {
                    print_results(pred, false);
                }
                printf(".");
                if ((i + 1) % 10 == 0) printf(" %d\n", i + 1);
            }
            print_benchmark_stats();
        } else if (c != PICO_ERROR_TIMEOUT) {
            printf("Running inference...\n");
            int predicted = run_inference(test_audio);
            print_results(predicted, true);

            float last_inference_ms = (total_inference_time_us / inference_count) / 1000.0f;
            printf("\nInference time: %.2f ms\n", last_inference_ms);
        }

        cyw43_arch_gpio_put(CYW43_WL_GPIO_LED_PIN, 0);
        sleep_ms(50);
    }

    cyw43_arch_deinit();
    return 0;
}
