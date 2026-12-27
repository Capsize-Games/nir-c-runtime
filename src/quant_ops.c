#include "nir_c_runtime/quant_ops.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Helpers mirror src/ops.c's validation style: size-checked shape
 * products, disjoint input/output storage, and output shapes
 * derived from the params rather than trusted from the caller. */

static int shape_size(const size_t *shape, size_t ndim, size_t *size) {
    if (shape == NULL || ndim > NIR_TENSOR_MAX_DIMS) return 0;
    size_t n = 1;
    for (size_t i = 0; i < ndim; i++) {
        if (shape[i] != 0 && n > SIZE_MAX / shape[i]) return 0;
        n *= shape[i];
    }
    if (n > SIZE_MAX / sizeof(float)) return 0;
    *size = n;
    return 1;
}

static int checked_mul(size_t a, size_t b, size_t *out) {
    if (b != 0 && a > SIZE_MAX / b) return 0;
    *out = a * b;
    return 1;
}

static int fits_padded_long(size_t in, int padding) {
    return padding >= 0 && (long long)padding * 2 <= LONG_MAX &&
        in <= (size_t)(LONG_MAX - (long)((long long)padding * 2));
}

static int tensor_valid(const nir_tensor_t *t, size_t ndim) {
    size_t size;
    return t != NULL && t->data != NULL && t->ndim == ndim &&
        shape_size(t->shape, t->ndim, &size) && size == t->size &&
        t->capacity >= size;
}

static int tensors_overlap(const nir_tensor_t *a, const nir_tensor_t *b) {
    uintptr_t ab = (uintptr_t)a->data, bb = (uintptr_t)b->data;
    size_t as = a->size * sizeof(float), bs = b->size * sizeof(float);
    if (as == 0 || bs == 0) return 0;
    return ab <= UINTPTR_MAX - as && bb <= UINTPTR_MAX - bs &&
        ab < bb + bs && bb < ab + as;
}

static int overlaps_output_shape(
    const nir_tensor_t *input, const nir_tensor_t *output,
    const size_t *shape, size_t ndim
) {
    size_t size;
    if (output == NULL || output->data == NULL ||
        !shape_size(shape, ndim, &size)) return 0;
    nir_tensor_t planned = *output;
    planned.size = size;
    return tensors_overlap(input, &planned);
}

static int conv_out_dim(
    size_t in, int padding, int dilation, size_t kernel, int stride,
    size_t *out
) {
    if (!fits_padded_long(in, padding) || dilation <= 0 ||
        kernel == 0 || kernel > (size_t)INT_MAX || stride <= 0) return 0;
    long long numerator = (long long)in + 2LL * padding -
        (long long)dilation * ((long long)kernel - 1) - 1;
    if (numerator < 0) return 0;
    *out = (size_t)(numerator / stride + 1);
    return 1;
}

static int prepare_output(
    nir_tensor_t *output, const size_t *shape, size_t ndim
) {
    if (output == NULL || output->data == NULL || ndim > NIR_TENSOR_MAX_DIMS ||
        shape == NULL) {
        return 0;
    }
    size_t output_shape[NIR_TENSOR_MAX_DIMS] = {0};
    for (size_t i = 0; i < ndim; i++) output_shape[i] = shape[i];
    size_t size;
    if (!shape_size(output_shape, ndim, &size)) return 0;
    if (output->capacity < size) {
        return 0;
    }
    output->ndim = ndim;
    memcpy(output->shape, output_shape, sizeof(output_shape));
    output->size = size;
    return 1;
}

static int valid_scale(float scale) {
    return isfinite(scale) && scale > 0.0f;
}

static int valid_zero_point(int32_t zero_point) {
    return zero_point >= -128 && zero_point <= 127;
}

static int finite_data(const nir_tensor_t *tensor) {
    for (size_t i = 0; i < tensor->size; i++) {
        if (!isfinite(tensor->data[i])) return 0;
    }
    return 1;
}

static int finite_array(const float *data, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(data[i])) return 0;
    }
    return 1;
}

/* Add one product to the accumulator, failing instead of wrapping
 * when the running sum would leave int32 range. The product of two
 * (q - zero_point) differences is at most 255 * 255, so the int64
 * sum itself always fits; the range pre-check is what enforces the
 * int32 contract per add. */
static int acc_add(int64_t *acc, int32_t lhs, int32_t rhs) {
    int64_t next = *acc + (int64_t)lhs * (int64_t)rhs;
    if (next > INT32_MAX || next < INT32_MIN) return 0;
    *acc = next;
    return 1;
}

int8_t nir_quantize_i8(float value, float scale, int32_t zero_point) {
    if (!isfinite(value) || !valid_scale(scale)) {
        /* Precondition is a finite positive scale; fail closed to
         * the zero point rather than casting a non-finite float. */
        if (!isfinite(value) && value > 0.0f) return INT8_MAX;
        if (!isfinite(value)) return INT8_MIN;
        if (zero_point > 127) return INT8_MAX;
        if (zero_point < -128) return INT8_MIN;
        return (int8_t)zero_point;
    }
    float rounded = roundf(value / scale) + (float)zero_point;
    if (!isfinite(rounded) || rounded >= 127.0f) return INT8_MAX;
    if (rounded <= -128.0f) return INT8_MIN;
    return (int8_t)rounded;
}

float nir_dequantize_i8(int8_t q, float scale, int32_t zero_point) {
    return ((float)q - (float)zero_point) * scale;
}

static int32_t quantize_diff(float value, float scale, int32_t zero_point) {
    return (int32_t)nir_quantize_i8(value, scale, zero_point) - zero_point;
}

int nir_quant_affine_i8(
    const nir_quant_affine_params_t *params, const nir_tensor_t *input,
    nir_tensor_t *output
) {
    if (params == NULL || !tensor_valid(input, 1) ||
        params->weight == NULL || params->out_features == 0 ||
        params->in_features == 0 || input->size != params->in_features ||
        !valid_scale(params->weight_scale) ||
        !valid_scale(params->input_scale) ||
        !valid_zero_point(params->weight_zero_point) ||
        !valid_zero_point(params->input_zero_point) ||
        !finite_data(input) ||
        (params->bias != NULL &&
            !finite_array(params->bias, params->out_features))) {
        return 0;
    }
    size_t weight_count;
    if (!checked_mul(params->out_features, params->in_features,
            &weight_count) ||
        weight_count > SIZE_MAX / sizeof(float) ||
        params->out_features > SIZE_MAX / sizeof(float)) return 0;
    size_t shape[1] = {params->out_features};
    if (output == input || overlaps_output_shape(input, output, shape, 1) ||
        !prepare_output(output, shape, 1)) {
        return 0;
    }
    float combined_scale = params->input_scale * params->weight_scale;
    for (size_t o = 0; o < params->out_features; o++) {
        int64_t acc = 0;
        for (size_t i = 0; i < params->in_features; i++) {
            int32_t x_diff = quantize_diff(
                input->data[i], params->input_scale,
                params->input_zero_point
            );
            int32_t w_diff = (int32_t)params->weight[
                o * params->in_features + i] - params->weight_zero_point;
            if (!acc_add(&acc, x_diff, w_diff)) return 0;
        }
        float bias = params->bias != NULL ? params->bias[o] : 0.0f;
        output->data[o] = (float)acc * combined_scale + bias;
    }
    return 1;
}

int nir_quant_linear_i8(
    const nir_quant_linear_params_t *params, const nir_tensor_t *input,
    nir_tensor_t *output
) {
    if (params == NULL || !tensor_valid(input, 1) ||
        params->weight == NULL || params->out_features == 0 ||
        params->in_features == 0 || input->size != params->in_features ||
        !valid_scale(params->weight_scale) ||
        !valid_scale(params->input_scale) ||
        !valid_zero_point(params->weight_zero_point) ||
        !valid_zero_point(params->input_zero_point) ||
        !finite_data(input)) {
        return 0;
    }
    size_t weight_count;
    if (!checked_mul(params->out_features, params->in_features,
            &weight_count) ||
        weight_count > SIZE_MAX / sizeof(float) ||
        params->out_features > SIZE_MAX / sizeof(float)) return 0;
    size_t shape[1] = {params->out_features};
    if (output == input || overlaps_output_shape(input, output, shape, 1) ||
        !prepare_output(output, shape, 1)) {
        return 0;
    }
    float combined_scale = params->input_scale * params->weight_scale;
    for (size_t o = 0; o < params->out_features; o++) {
        int64_t acc = 0;
        for (size_t i = 0; i < params->in_features; i++) {
            int32_t x_diff = quantize_diff(
                input->data[i], params->input_scale,
                params->input_zero_point
            );
            int32_t w_diff = (int32_t)params->weight[
                o * params->in_features + i] - params->weight_zero_point;
            if (!acc_add(&acc, x_diff, w_diff)) return 0;
        }
        output->data[o] = (float)acc * combined_scale;
    }
    return 1;
}

int nir_quant_conv2d_i8(
    const nir_quant_conv2d_params_t *params, const nir_tensor_t *input,
    nir_tensor_t *output
) {
    if (params == NULL || !tensor_valid(input, 3) ||
        params->weight == NULL ||
        params->in_channels != input->shape[0] ||
        params->out_channels == 0 || params->in_channels == 0 ||
        params->kernel_h == 0 || params->kernel_w == 0 ||
        !valid_scale(params->weight_scale) ||
        !valid_scale(params->input_scale) ||
        !valid_zero_point(params->weight_zero_point) ||
        !valid_zero_point(params->input_zero_point) ||
        !finite_data(input) ||
        (params->bias != NULL &&
            !finite_array(params->bias, params->out_channels))) {
        return 0;
    }
    size_t weight_count;
    if (!checked_mul(params->out_channels, params->in_channels,
            &weight_count) ||
        !checked_mul(weight_count, params->kernel_h, &weight_count) ||
        !checked_mul(weight_count, params->kernel_w, &weight_count) ||
        weight_count > SIZE_MAX / sizeof(float)) return 0;
    size_t in_h = input->shape[1], in_w = input->shape[2];
    size_t out_h, out_w;
    if (!conv_out_dim(
            in_h, params->padding_h, params->dilation_h,
            params->kernel_h, params->stride_h, &out_h) ||
        !conv_out_dim(
            in_w, params->padding_w, params->dilation_w,
            params->kernel_w, params->stride_w, &out_w)) return 0;
    size_t shape[3] = {params->out_channels, out_h, out_w};
    if (output == input || overlaps_output_shape(input, output, shape, 3) ||
        !prepare_output(output, shape, 3)) {
        return 0;
    }
    float combined_scale = params->input_scale * params->weight_scale;
    for (size_t oc = 0; oc < params->out_channels; oc++) {
        float bias = params->bias != NULL ? params->bias[oc] : 0.0f;
        for (size_t oh = 0; oh < out_h; oh++) {
            for (size_t ow = 0; ow < out_w; ow++) {
                int64_t acc = 0;
                for (size_t ic = 0; ic < params->in_channels; ic++) {
                    for (size_t kh = 0; kh < params->kernel_h; kh++) {
                        long ih = (long)(oh * (size_t)params->stride_h)
                            - params->padding_h
                            + (long)kh * params->dilation_h;
                        if (ih < 0 || (size_t)ih >= in_h) continue;
                        for (size_t kw = 0; kw < params->kernel_w; kw++) {
                            long iw = (long)(ow * (size_t)params->stride_w)
                                - params->padding_w
                                + (long)kw * params->dilation_w;
                            if (iw < 0 || (size_t)iw >= in_w) continue;
                            size_t in_index =
                                (ic * in_h + (size_t)ih) * in_w + (size_t)iw;
                            size_t w_index =
                                ((oc * params->in_channels + ic)
                                    * params->kernel_h + kh)
                                * params->kernel_w + kw;
                            int32_t x_diff = quantize_diff(
                                input->data[in_index], params->input_scale,
                                params->input_zero_point
                            );
                            int32_t w_diff = (int32_t)params->weight[w_index]
                                - params->weight_zero_point;
                            if (!acc_add(&acc, x_diff, w_diff)) return 0;
                        }
                    }
                }
                output->data[(oc * out_h + oh) * out_w + ow] =
                    (float)acc * combined_scale + bias;
            }
        }
    }
    return 1;
}

int nir_quant_conv1d_i8(
    const nir_quant_conv1d_params_t *params, const nir_tensor_t *input,
    nir_tensor_t *output
) {
    if (params == NULL || !tensor_valid(input, 2) ||
        params->weight == NULL ||
        params->in_channels != input->shape[0] ||
        params->out_channels == 0 || params->in_channels == 0 ||
        params->kernel == 0 ||
        !valid_scale(params->weight_scale) ||
        !valid_scale(params->input_scale) ||
        !valid_zero_point(params->weight_zero_point) ||
        !valid_zero_point(params->input_zero_point) ||
        !finite_data(input) ||
        (params->bias != NULL &&
            !finite_array(params->bias, params->out_channels))) {
        return 0;
    }
    size_t weight_count;
    if (!checked_mul(params->out_channels, params->in_channels,
            &weight_count) ||
        !checked_mul(weight_count, params->kernel, &weight_count) ||
        weight_count > SIZE_MAX / sizeof(float)) return 0;
    size_t in_len = input->shape[1];
    size_t out_len;
    if (!conv_out_dim(
            in_len, params->padding, params->dilation,
            params->kernel, params->stride, &out_len)) return 0;
    size_t shape[2] = {params->out_channels, out_len};
    if (output == input || overlaps_output_shape(input, output, shape, 2) ||
        !prepare_output(output, shape, 2)) {
        return 0;
    }
    float combined_scale = params->input_scale * params->weight_scale;
    for (size_t oc = 0; oc < params->out_channels; oc++) {
        float bias = params->bias != NULL ? params->bias[oc] : 0.0f;
        for (size_t ol = 0; ol < out_len; ol++) {
            int64_t acc = 0;
            for (size_t ic = 0; ic < params->in_channels; ic++) {
                for (size_t k = 0; k < params->kernel; k++) {
                    long il = (long)(ol * (size_t)params->stride)
                        - params->padding + (long)k * params->dilation;
                    if (il < 0 || (size_t)il >= in_len) continue;
                    size_t in_index = ic * in_len + (size_t)il;
                    size_t w_index = (oc * params->in_channels + ic)
                        * params->kernel + k;
                    int32_t x_diff = quantize_diff(
                        input->data[in_index], params->input_scale,
                        params->input_zero_point
                    );
                    int32_t w_diff = (int32_t)params->weight[w_index]
                        - params->weight_zero_point;
                    if (!acc_add(&acc, x_diff, w_diff)) return 0;
                }
            }
            output->data[oc * out_len + ol] =
                (float)acc * combined_scale + bias;
        }
    }
    return 1;
}

static int quant_envelope_valid(
    const int8_t *weight_i8, float weight_scale, int32_t weight_zero_point,
    float input_scale, int32_t input_zero_point
) {
    return weight_i8 != NULL && valid_scale(weight_scale) &&
        valid_scale(input_scale) &&
        valid_zero_point(weight_zero_point) &&
        valid_zero_point(input_zero_point);
}

int nir_quant_affine_params_init(
    nir_quant_affine_params_t *out, const nir_affine_params_t *params,
    float input_scale, int32_t input_zero_point
) {
    if (out == NULL || params == NULL || params->out_features == 0 ||
        params->in_features == 0 ||
        !quant_envelope_valid(
            params->weight_i8, params->weight_scale,
            params->weight_zero_point, input_scale, input_zero_point)) {
        return 0;
    }
    nir_quant_affine_params_t built = {
        .weight = params->weight_i8,
        .out_features = params->out_features,
        .in_features = params->in_features,
        .weight_scale = params->weight_scale,
        .weight_zero_point = params->weight_zero_point,
        .bias = params->bias,
        .input_scale = input_scale,
        .input_zero_point = input_zero_point,
    };
    *out = built;
    return 1;
}

int nir_quant_linear_params_init(
    nir_quant_linear_params_t *out, const nir_linear_params_t *params,
    float input_scale, int32_t input_zero_point
) {
    if (out == NULL || params == NULL || params->out_features == 0 ||
        params->in_features == 0 ||
        !quant_envelope_valid(
            params->weight_i8, params->weight_scale,
            params->weight_zero_point, input_scale, input_zero_point)) {
        return 0;
    }
    nir_quant_linear_params_t built = {
        .weight = params->weight_i8,
        .out_features = params->out_features,
        .in_features = params->in_features,
        .weight_scale = params->weight_scale,
        .weight_zero_point = params->weight_zero_point,
        .input_scale = input_scale,
        .input_zero_point = input_zero_point,
    };
    *out = built;
    return 1;
}

int nir_quant_conv2d_params_init(
    nir_quant_conv2d_params_t *out, const nir_conv2d_params_t *params,
    float input_scale, int32_t input_zero_point
) {
    if (out == NULL || params == NULL || params->out_channels == 0 ||
        params->in_channels == 0 || params->kernel_h == 0 ||
        params->kernel_w == 0 ||
        !quant_envelope_valid(
            params->weight_i8, params->weight_scale,
            params->weight_zero_point, input_scale, input_zero_point)) {
        return 0;
    }
    nir_quant_conv2d_params_t built = {
        .weight = params->weight_i8,
        .out_channels = params->out_channels,
        .in_channels = params->in_channels,
        .kernel_h = params->kernel_h,
        .kernel_w = params->kernel_w,
        .weight_scale = params->weight_scale,
        .weight_zero_point = params->weight_zero_point,
        .bias = params->bias,
        .stride_h = params->stride_h,
        .stride_w = params->stride_w,
        .padding_h = params->padding_h,
        .padding_w = params->padding_w,
        .dilation_h = params->dilation_h,
        .dilation_w = params->dilation_w,
        .input_scale = input_scale,
        .input_zero_point = input_zero_point,
    };
    *out = built;
    return 1;
}

int nir_quant_conv1d_params_init(
    nir_quant_conv1d_params_t *out, const nir_conv1d_params_t *params,
    float input_scale, int32_t input_zero_point
) {
    if (out == NULL || params == NULL || params->out_channels == 0 ||
        params->in_channels == 0 || params->kernel == 0 ||
        !quant_envelope_valid(
            params->weight_i8, params->weight_scale,
            params->weight_zero_point, input_scale, input_zero_point)) {
        return 0;
    }
    nir_quant_conv1d_params_t built = {
        .weight = params->weight_i8,
        .out_channels = params->out_channels,
        .in_channels = params->in_channels,
        .kernel = params->kernel,
        .weight_scale = params->weight_scale,
        .weight_zero_point = params->weight_zero_point,
        .bias = params->bias,
        .stride = params->stride,
        .padding = params->padding,
        .dilation = params->dilation,
        .input_scale = input_scale,
        .input_zero_point = input_zero_point,
    };
    *out = built;
    return 1;
}

int nir_graph_has_quantized_weights(const nir_graph_t *graph) {
    if (graph == NULL || graph->nodes == NULL) return 0;
    for (size_t i = 0; i < graph->node_count; i++) {
        switch (graph->nodes[i].kind) {
            case NIR_NODE_CONV2D:
                if (graph->nodes[i].params.conv2d.weight_i8 != NULL) {
                    return 1;
                }
                break;
            case NIR_NODE_AFFINE:
                if (graph->nodes[i].params.affine.weight_i8 != NULL) {
                    return 1;
                }
                break;
            case NIR_NODE_CONV1D:
                if (graph->nodes[i].params.conv1d.weight_i8 != NULL) {
                    return 1;
                }
                break;
            case NIR_NODE_LINEAR:
                if (graph->nodes[i].params.linear.weight_i8 != NULL) {
                    return 1;
                }
                break;
            default:
                break;
        }
    }
    return 0;
}

float nir_quant_dynamic_input_scale(const nir_tensor_t *input) {
    if (input == NULL) return 0.0f;
    if (input->size == 0) return 1.0f;
    if (input->data == NULL) return 0.0f;
    float max_abs = 0.0f;
    for (size_t i = 0; i < input->size; i++) {
        if (!isfinite(input->data[i])) return 0.0f;
        float magnitude = fabsf(input->data[i]);
        if (magnitude > max_abs) max_abs = magnitude;
    }
    if (max_abs == 0.0f) return 1.0f;
    return max_abs / 127.0f;
}
