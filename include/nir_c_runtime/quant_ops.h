/* Native int8 quantized compute path.
 *
 * Weights stay in their per-tensor int8 envelope (scale/zero_point)
 * in memory; activations are quantized per tensor on the fly,
 * products accumulate in int32_t, and each result is requantized to
 * a float output as acc * input_scale * weight_scale + bias.
 * Accumulation overflow, non-finite inputs, shape mismatches, and
 * non-positive scales fail the call (return 0) rather than wrapping.
 * Outputs write float tensors and must be disjoint from inputs
 * (same rule as the spatial/affine float ops in ops.h).
 */
#ifndef NIR_C_RUNTIME_QUANT_OPS_H
#define NIR_C_RUNTIME_QUANT_OPS_H

#include <stddef.h>
#include <stdint.h>

#include "nir_c_runtime/graph.h"
#include "nir_c_runtime/tensor.h"

/* Clamp(round(value / scale) + zero_point, -128, 127). `scale` must
 * be finite and positive and `zero_point` in [-128, 127]; callers
 * validate before use (the *_i8 ops below do). */
int8_t nir_quantize_i8(float value, float scale, int32_t zero_point);

/* (q - zero_point) * scale, computed in float. */
float nir_dequantize_i8(int8_t q, float scale, int32_t zero_point);

/* Quantized Affine: y[o] = bias[o] + scale_in * scale_w *
 * sum_i (quantize_i8(x[i]) - zp_in) * (w[o][i] - zp_w). */
typedef struct {
    const int8_t *weight; /* [out_features][in_features] */
    size_t out_features, in_features;
    float weight_scale;
    int32_t weight_zero_point;
    const float *bias; /* [out_features] or NULL */
    float input_scale;
    int32_t input_zero_point;
} nir_quant_affine_params_t;

int nir_quant_affine_i8(
    const nir_quant_affine_params_t *params, const nir_tensor_t *input,
    nir_tensor_t *output
);

/* y = W @ x with no bias, as above without the bias term. */
typedef struct {
    const int8_t *weight;
    size_t out_features, in_features;
    float weight_scale;
    int32_t weight_zero_point;
    float input_scale;
    int32_t input_zero_point;
} nir_quant_linear_params_t;

int nir_quant_linear_i8(
    const nir_quant_linear_params_t *params, const nir_tensor_t *input,
    nir_tensor_t *output
);

/* Quantized Conv2d, mirroring nir_op_conv2d's geometry. */
typedef struct {
    const int8_t *weight; /* [out][in][kernel_h][kernel_w] */
    size_t out_channels, in_channels, kernel_h, kernel_w;
    float weight_scale;
    int32_t weight_zero_point;
    const float *bias; /* [out_channels] or NULL */
    int stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w;
    float input_scale;
    int32_t input_zero_point;
} nir_quant_conv2d_params_t;

int nir_quant_conv2d_i8(
    const nir_quant_conv2d_params_t *params, const nir_tensor_t *input,
    nir_tensor_t *output
);

/* Quantized Conv1d, mirroring nir_op_conv1d's geometry. */
typedef struct {
    const int8_t *weight; /* [out][in][kernel] */
    size_t out_channels, in_channels, kernel;
    float weight_scale;
    int32_t weight_zero_point;
    const float *bias; /* [out_channels] or NULL */
    int stride, padding, dilation;
    float input_scale;
    int32_t input_zero_point;
} nir_quant_conv1d_params_t;

int nir_quant_conv1d_i8(
    const nir_quant_conv1d_params_t *params, const nir_tensor_t *input,
    nir_tensor_t *output
);

/* Builders from graph params carrying a quantized envelope. Return 0
 * when the graph params have no int8 envelope (weight_i8 == NULL) or
 * the quantization parameters are invalid. */
int nir_quant_affine_params_init(
    nir_quant_affine_params_t *out, const nir_affine_params_t *params,
    float input_scale, int32_t input_zero_point
);
int nir_quant_linear_params_init(
    nir_quant_linear_params_t *out, const nir_linear_params_t *params,
    float input_scale, int32_t input_zero_point
);
int nir_quant_conv2d_params_init(
    nir_quant_conv2d_params_t *out, const nir_conv2d_params_t *params,
    float input_scale, int32_t input_zero_point
);
int nir_quant_conv1d_params_init(
    nir_quant_conv1d_params_t *out, const nir_conv1d_params_t *params,
    float input_scale, int32_t input_zero_point
);

/* Nonzero when any weighted node in `graph` carries an int8 envelope. */
int nir_graph_has_quantized_weights(const nir_graph_t *graph);

/* Per-tensor symmetric input scale for dynamic activation
 * quantization: max(|x|) / 127, or 1.0 for an all-zero (or empty)
 * tensor. Returns 0.0f on a NULL tensor or non-finite data. */
float nir_quant_dynamic_input_scale(const nir_tensor_t *input);

#endif /* NIR_C_RUNTIME_QUANT_OPS_H */
