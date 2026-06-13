#ifndef FEATURE_PIPELINE_H_
#define FEATURE_PIPELINE_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Initialize feature pipeline (precompute FFT twiddle factors, filter coefficients)
void feature_pipeline_init(void);

// Compute 561 features from raw IMU data window
// accel_data: interleaved [ax0,ay0,az0, ax1,ay1,az1, ...] length = 3 * window_size
// gyro_data:  interleaved [gx0,gy0,gz0, gx1,gy1,gz1, ...] length = 3 * window_size
// window_size: number of samples (typically 128 for 2.56s @ 50 Hz)
// features_out: output array of 561 float32 values
void feature_pipeline_compute(
    const float* accel_data,
    const float* gyro_data,
    int window_size,
    float* features_out
);

#ifdef __cplusplus
}
#endif

#endif  // FEATURE_PIPELINE_H_
