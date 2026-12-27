#include "nir_c_runtime/graph.h"
#include "nir_c_runtime/json.h"
#include "nir_c_runtime/ops.h"
#include "nir_c_runtime/quant_ops.h"
#include "nir_c_runtime/runtime.h"
#include "test_util.h"

#include <math.h>
#include <string.h>

static nir_tensor_t tensor_from(
    const float *data, const size_t *shape, size_t ndim
) {
    nir_tensor_t tensor = nir_tensor_alloc(shape, ndim);
    CHECK(tensor.data != NULL);
    memcpy(tensor.data, data, tensor.size * sizeof(float));
    return tensor;
}

static void test_quantize_dequantize_exact(void) {
    /* roundf(value / scale) + zero_point, clamped to [-128, 127]. */
    CHECK(nir_quantize_i8(1.25f, 0.5f, 2) == 5);   /* round(2.5)=3, +2 */
    CHECK(nir_quantize_i8(-1.25f, 0.5f, 2) == -1);  /* round(-2.5)=-3, +2 */
    CHECK(nir_quantize_i8(0.24f, 0.5f, 0) == 0);
    CHECK(nir_quantize_i8(0.26f, 0.5f, 0) == 1);
    CHECK(nir_quantize_i8(1000.0f, 0.5f, 0) == 127);   /* clamp high */
    CHECK(nir_quantize_i8(-1000.0f, 0.5f, -5) == -128); /* clamp low */
    CHECK(nir_quantize_i8(63.5f, 0.5f, 0) == 127);
    CHECK(nir_quantize_i8(-64.0f, 0.5f, 0) == -128);
    /* (q - zero_point) * scale in float. */
    CHECK_NEAR(nir_dequantize_i8(5, 0.5f, 2), 1.5, 1e-6);
    CHECK_NEAR(nir_dequantize_i8(-128, 0.5f, -128), 0.0, 1e-6);
    CHECK_NEAR(nir_dequantize_i8(127, 0.25f, -1), 32.0, 1e-6);
}

static void test_affine_i8_exact(void) {
    /* Hand-computed, exact in float (all scales are powers of two):
     * input_scale 0.5, zp_in 1: x=[1,-2,0.5] quantizes to [3,-3,2],
     * diffs [2,-4,1]. weight_scale 0.5, zp_w -2.
     * row0 w=[4,1,-6] diffs [6,3,-4]: acc=12-12-4=-4,
     *   out=-4*0.5*0.5+0.25=-0.75.
     * row1 w=[-2,4,2] diffs [0,6,4]: acc=0-24+4=-20,
     *   out=-20*0.25-0.5=-5.5. */
    float x[3] = {1.0f, -2.0f, 0.5f};
    size_t in_shape[1] = {3};
    nir_tensor_t input = tensor_from(x, in_shape, 1);
    int8_t weight[6] = {4, 1, -6, -2, 4, 2};
    float bias[2] = {0.25f, -0.5f};
    nir_quant_affine_params_t params = {
        .weight = weight, .out_features = 2, .in_features = 3,
        .weight_scale = 0.5f, .weight_zero_point = -2,
        .bias = bias, .input_scale = 0.5f, .input_zero_point = 1,
    };
    size_t out_shape[1] = {2};
    nir_tensor_t output = nir_tensor_alloc(out_shape, 1);
    CHECK(output.data != NULL);
    CHECK(nir_quant_affine_i8(&params, &input, &output));
    CHECK(output.ndim == 1 && output.shape[0] == 2);
    CHECK_NEAR(output.data[0], -0.75, 1e-6);
    CHECK_NEAR(output.data[1], -5.5, 1e-6);
    nir_tensor_free(&output);

    /* NULL bias is allowed by the params contract. */
    params.bias = NULL;
    output = nir_tensor_alloc(out_shape, 1);
    CHECK(nir_quant_affine_i8(&params, &input, &output));
    CHECK_NEAR(output.data[0], -1.0, 1e-6);
    CHECK_NEAR(output.data[1], -5.0, 1e-6);
    nir_tensor_free(&output);
    nir_tensor_free(&input);
}

static void test_affine_i8_vs_float(void) {
    /* Compare against nir_op_affine_into on dequantized weights with
     * the original float input. Error bound: each input element's
     * quantization error is at most 0.5 * input_scale, so output o
     * differs by at most sum_i |w_deq[o][i]| * 0.5 * input_scale
     * (plus float rounding slack). */
    float x[4] = {0.7f, -1.3f, 2.1f, 0.2f};
    size_t in_shape[1] = {4};
    nir_tensor_t input = tensor_from(x, in_shape, 1);
    int8_t weight_i8[8] = {3, -5, 2, 7, -4, 1, 0, -2};
    float weight[8];
    for (size_t i = 0; i < 8; i++) {
        weight[i] = nir_dequantize_i8(weight_i8[i], 0.25f, 1);
    }
    float bias[2] = {0.3f, -0.8f};
    nir_affine_params_t float_params = {
        .out_features = 2, .in_features = 4,
        .weight = weight, .bias = bias,
    };
    nir_quant_affine_params_t quant_params = {
        .weight = weight_i8, .out_features = 2, .in_features = 4,
        .weight_scale = 0.25f, .weight_zero_point = 1,
        .bias = bias, .input_scale = 0.1f, .input_zero_point = -3,
    };
    size_t out_shape[1] = {2};
    nir_tensor_t expected = nir_tensor_alloc(out_shape, 1);
    nir_tensor_t actual = nir_tensor_alloc(out_shape, 1);
    CHECK(expected.data != NULL && actual.data != NULL);
    CHECK(nir_op_affine_into(&float_params, &input, &expected));
    CHECK(nir_quant_affine_i8(&quant_params, &input, &actual));
    for (size_t o = 0; o < 2; o++) {
        double bound = 1e-4;
        for (size_t i = 0; i < 4; i++) {
            double w = weight[o * 4 + i];
            bound += (w < 0 ? -w : w) * 0.5 * 0.1;
        }
        CHECK_NEAR(actual.data[o], expected.data[o], bound);
    }
    nir_tensor_free(&actual);
    nir_tensor_free(&expected);
    nir_tensor_free(&input);
}

static void test_conv2d_i8_vs_float(void) {
    /* Small case vs nir_op_conv2d_into on dequantized weights.
     * Bound: at most 4 taps per output, each contributing at most
     * |w_deq| * 0.5 * input_scale of quantization error; the bound
     * below sums |w_deq| over all taps plus float slack. */
    float x[9] = {1, 0, -1, 2, -0.5f, 0.25f, -2, 1.5f, 0.75f};
    size_t in_shape[3] = {1, 3, 3};
    nir_tensor_t input = tensor_from(x, in_shape, 3);
    int8_t weight_i8[8] = {2, -1, 0, 3, -3, 1, 2, -2};
    float bias[2] = {0.5f, -0.25f};
    float weight[8];
    double bound = 1e-4;
    for (size_t i = 0; i < 8; i++) {
        weight[i] = nir_dequantize_i8(weight_i8[i], 0.5f, 0);
        bound += (weight[i] < 0 ? -weight[i] : weight[i]) * 0.5 * 0.05;
    }
    nir_conv2d_params_t float_params = {
        .out_channels = 2, .in_channels = 1,
        .kernel_h = 2, .kernel_w = 2,
        .weight = weight, .bias = bias,
        .stride_h = 1, .stride_w = 1,
        .padding_h = 0, .padding_w = 0,
        .dilation_h = 1, .dilation_w = 1,
    };
    nir_quant_conv2d_params_t quant_params = {
        .weight = weight_i8,
        .out_channels = 2, .in_channels = 1,
        .kernel_h = 2, .kernel_w = 2,
        .weight_scale = 0.5f, .weight_zero_point = 0,
        .bias = bias,
        .stride_h = 1, .stride_w = 1,
        .padding_h = 0, .padding_w = 0,
        .dilation_h = 1, .dilation_w = 1,
        .input_scale = 0.05f, .input_zero_point = 0,
    };
    size_t out_shape[3] = {2, 2, 2};
    nir_tensor_t expected = nir_tensor_alloc(out_shape, 3);
    nir_tensor_t actual = nir_tensor_alloc(out_shape, 3);
    CHECK(expected.data != NULL && actual.data != NULL);
    CHECK(nir_op_conv2d_into(&float_params, &input, &expected));
    CHECK(nir_quant_conv2d_i8(&quant_params, &input, &actual));
    CHECK(actual.ndim == 3 && actual.shape[0] == 2 &&
          actual.shape[1] == 2 && actual.shape[2] == 2);
    for (size_t i = 0; i < 8; i++) {
        CHECK_NEAR(actual.data[i], expected.data[i], bound);
    }
    nir_tensor_free(&actual);
    nir_tensor_free(&expected);
    nir_tensor_free(&input);
}

static void test_linear_conv1d_i8_smoke(void) {
    /* Linear vs float on dequantized weights; bound is the same
     * sum_i |w_deq| * 0.5 * input_scale argument as affine. */
    float x[3] = {1.2f, -0.4f, 2.0f};
    size_t in_shape[1] = {3};
    nir_tensor_t input = tensor_from(x, in_shape, 1);
    int8_t lin_w8[6] = {4, -2, 1, -1, 3, -5};
    float lin_w[6];
    double lin_bound = 1e-4;
    for (size_t i = 0; i < 6; i++) {
        lin_w[i] = nir_dequantize_i8(lin_w8[i], 0.25f, 0);
        lin_bound += (lin_w[i] < 0 ? -lin_w[i] : lin_w[i]) * 0.5 * 0.1;
    }
    nir_linear_params_t float_lin = {
        .out_features = 2, .in_features = 3, .weight = lin_w,
    };
    nir_quant_linear_params_t quant_lin = {
        .weight = lin_w8, .out_features = 2, .in_features = 3,
        .weight_scale = 0.25f, .weight_zero_point = 0,
        .input_scale = 0.1f, .input_zero_point = 0,
    };
    size_t out_shape[1] = {2};
    nir_tensor_t expected = nir_tensor_alloc(out_shape, 1);
    nir_tensor_t actual = nir_tensor_alloc(out_shape, 1);
    CHECK(expected.data != NULL && actual.data != NULL);
    CHECK(nir_op_linear_into(&float_lin, &input, &expected));
    CHECK(nir_quant_linear_i8(&quant_lin, &input, &actual));
    for (size_t i = 0; i < 2; i++) {
        CHECK_NEAR(actual.data[i], expected.data[i], lin_bound);
    }
    nir_tensor_free(&actual);
    nir_tensor_free(&expected);
    nir_tensor_free(&input);

    /* Conv1d smoke vs float, stride 2 with padding 1 exercises the
     * geometry derivation, not just the happy path. */
    float cx[6] = {1, -1, 0.5f, 2, -0.25f, 0.75f};
    size_t conv_in_shape[2] = {1, 6};
    nir_tensor_t conv_input = tensor_from(cx, conv_in_shape, 2);
    int8_t conv_w8[6] = {2, -3, 1, -1, 0, 4};
    float conv_bias[2] = {0.25f, -0.5f};
    float conv_w[6];
    double conv_bound = 1e-4;
    for (size_t i = 0; i < 6; i++) {
        conv_w[i] = nir_dequantize_i8(conv_w8[i], 0.5f, -1);
        conv_bound += (conv_w[i] < 0 ? -conv_w[i] : conv_w[i]) * 0.5 * 0.05;
    }
    nir_conv1d_params_t float_conv = {
        .out_channels = 2, .in_channels = 1, .kernel = 3,
        .weight = conv_w, .bias = conv_bias,
        .stride = 2, .padding = 1, .dilation = 1,
    };
    nir_quant_conv1d_params_t quant_conv = {
        .weight = conv_w8, .out_channels = 2, .in_channels = 1,
        .kernel = 3,
        .weight_scale = 0.5f, .weight_zero_point = -1,
        .bias = conv_bias,
        .stride = 2, .padding = 1, .dilation = 1,
        .input_scale = 0.05f, .input_zero_point = 2,
    };
    size_t conv_out_shape[2] = {2, 3};
    expected = nir_tensor_alloc(conv_out_shape, 2);
    actual = nir_tensor_alloc(conv_out_shape, 2);
    CHECK(expected.data != NULL && actual.data != NULL);
    CHECK(nir_op_conv1d_into(&float_conv, &conv_input, &expected));
    CHECK(nir_quant_conv1d_i8(&quant_conv, &conv_input, &actual));
    CHECK(actual.ndim == 2 && actual.shape[0] == 2 && actual.shape[1] == 3);
    for (size_t i = 0; i < 6; i++) {
        CHECK_NEAR(actual.data[i], expected.data[i], conv_bound);
    }
    nir_tensor_free(&actual);
    nir_tensor_free(&expected);
    nir_tensor_free(&conv_input);
}

static nir_quant_affine_params_t base_affine_params(int8_t *weight) {
    nir_quant_affine_params_t params = {
        .weight = weight, .out_features = 2, .in_features = 3,
        .weight_scale = 0.5f, .weight_zero_point = 0,
        .bias = NULL, .input_scale = 0.5f, .input_zero_point = 0,
    };
    return params;
}

static void test_affine_i8_rejections(void) {
    float x[3] = {1.0f, -2.0f, 0.5f};
    size_t in_shape[1] = {3};
    nir_tensor_t input = tensor_from(x, in_shape, 1);
    int8_t weight[6] = {1, 2, 3, 4, 5, 6};
    size_t out_shape[1] = {2};
    nir_tensor_t output = nir_tensor_alloc(out_shape, 1);
    CHECK(output.data != NULL);

    nir_quant_affine_params_t params = base_affine_params(weight);
    CHECK(!nir_quant_affine_i8(NULL, &input, &output));
    CHECK(!nir_quant_affine_i8(&params, NULL, &output));
    CHECK(!nir_quant_affine_i8(&params, &input, NULL));
    CHECK(!nir_quant_affine_i8(&params, &input, &input));

    nir_quant_affine_params_t bad = params;
    bad.weight_scale = 0.0f;
    CHECK(!nir_quant_affine_i8(&bad, &input, &output));
    bad = params;
    bad.input_scale = 0.0f;
    CHECK(!nir_quant_affine_i8(&bad, &input, &output));
    bad = params;
    bad.weight_scale = -0.5f;
    CHECK(!nir_quant_affine_i8(&bad, &input, &output));
    bad = params;
    bad.input_scale = NAN;
    CHECK(!nir_quant_affine_i8(&bad, &input, &output));
    bad = params;
    bad.weight_zero_point = 128;
    CHECK(!nir_quant_affine_i8(&bad, &input, &output));
    bad = params;
    bad.input_zero_point = -129;
    CHECK(!nir_quant_affine_i8(&bad, &input, &output));
    bad = params;
    bad.weight = NULL;
    CHECK(!nir_quant_affine_i8(&bad, &input, &output));
    bad = params;
    bad.in_features = 0;
    CHECK(!nir_quant_affine_i8(&bad, &input, &output));

    /* Wrong input shape: 2 elements where 3 are expected, and a 2-D
     * tensor where a 1-D tensor is expected. */
    float short_x[2] = {1.0f, 2.0f};
    size_t short_shape[1] = {2};
    nir_tensor_t short_input = tensor_from(short_x, short_shape, 1);
    CHECK(!nir_quant_affine_i8(&params, &short_input, &output));
    nir_tensor_free(&short_input);
    size_t shape2d[2] = {1, 3};
    nir_tensor_t input2d = tensor_from(x, shape2d, 2);
    CHECK(!nir_quant_affine_i8(&params, &input2d, &output));
    nir_tensor_free(&input2d);

    /* NaN input element. */
    float nan_x[3] = {1.0f, NAN, 0.5f};
    nir_tensor_t nan_input = tensor_from(nan_x, in_shape, 1);
    CHECK(!nir_quant_affine_i8(&params, &nan_input, &output));
    nir_tensor_free(&nan_input);

    /* Output storage too small for the expected shape. */
    float tiny_data[1] = {0};
    size_t tiny_shape[1] = {1};
    nir_tensor_t tiny = {0};
    CHECK(nir_tensor_bind(&tiny, tiny_data, 1, tiny_shape, 1));
    CHECK(!nir_quant_affine_i8(&params, &input, &tiny));
    nir_tensor_free(&tiny);

    nir_tensor_free(&output);
    nir_tensor_free(&input);
}

static void test_affine_i8_overflow(void) {
    /* 40000 terms of 255 * 254 (max-magnitude diffs) exceed int32
     * range (40000 * 64770 = 2.59e9 > 2^31 - 1), so the call must
     * fail rather than wrap. */
    enum { N = 40000 };
    float *x = (float *)malloc(sizeof(float) * N);
    int8_t *weight = (int8_t *)malloc(sizeof(int8_t) * N);
    CHECK(x != NULL && weight != NULL);
    for (size_t i = 0; i < N; i++) {
        /* x=255 at scale 1 with zp_in=-128 quantizes to the 127
         * clamp, diff 255; w=127 at zp_w=-127 diffs 254. */
        x[i] = 255.0f;
        weight[i] = 127;
    }
    size_t in_shape[1] = {N};
    nir_tensor_t input = tensor_from(x, in_shape, 1);
    nir_quant_affine_params_t params = {
        .weight = weight, .out_features = 1, .in_features = N,
        .weight_scale = 1.0f, .weight_zero_point = -127,
        .bias = NULL, .input_scale = 1.0f, .input_zero_point = -128,
    };
    size_t out_shape[1] = {1};
    nir_tensor_t output = nir_tensor_alloc(out_shape, 1);
    CHECK(output.data != NULL);
    CHECK(!nir_quant_affine_i8(&params, &input, &output));
    nir_tensor_free(&output);
    nir_tensor_free(&input);
    free(x);
    free(weight);
}

static void test_builders_and_dynamic_scale(void) {
    float weight_f[6] = {0};
    float bias_f[2] = {0};
    nir_affine_params_t float_only = {
        .out_features = 2, .in_features = 3,
        .weight = weight_f, .bias = bias_f,
        .weight_i8 = NULL, .weight_scale = 0.5f, .weight_zero_point = 0,
    };
    nir_quant_affine_params_t quant_params;
    CHECK(!nir_quant_affine_params_init(&quant_params, &float_only, 0.5f, 0));
    CHECK(!nir_quant_affine_params_init(NULL, &float_only, 0.5f, 0));
    CHECK(!nir_quant_affine_params_init(&quant_params, NULL, 0.5f, 0));

    int8_t weight_i8[6] = {1, 2, 3, 4, 5, 6};
    nir_affine_params_t enveloped = float_only;
    enveloped.weight_i8 = weight_i8;
    CHECK(nir_quant_affine_params_init(&quant_params, &enveloped, 0.25f, -2));
    CHECK(quant_params.weight == weight_i8);
    CHECK(quant_params.bias == bias_f);
    CHECK_NEAR(quant_params.weight_scale, 0.5, 1e-6);
    CHECK_NEAR(quant_params.input_scale, 0.25, 1e-6);
    CHECK(quant_params.input_zero_point == -2);
    /* Invalid envelope/input quantization parameters fail the build. */
    CHECK(!nir_quant_affine_params_init(&quant_params, &enveloped, 0.0f, 0));
    CHECK(!nir_quant_affine_params_init(&quant_params, &enveloped, 0.5f, 128));
    nir_affine_params_t bad_scale = enveloped;
    bad_scale.weight_scale = 0.0f;
    CHECK(!nir_quant_affine_params_init(
        &quant_params, &bad_scale, 0.5f, 0));

    /* Other builders reject float-only params the same way. */
    nir_linear_params_t float_linear = {
        .out_features = 2, .in_features = 3, .weight = weight_f,
        .weight_i8 = NULL, .weight_scale = 0.5f, .weight_zero_point = 0,
    };
    nir_quant_linear_params_t quant_linear;
    CHECK(!nir_quant_linear_params_init(
        &quant_linear, &float_linear, 0.5f, 0));
    nir_conv2d_params_t float_conv2d = {
        .out_channels = 2, .in_channels = 1,
        .kernel_h = 2, .kernel_w = 2, .weight = weight_f,
        .stride_h = 1, .stride_w = 1,
        .dilation_h = 1, .dilation_w = 1,
        .weight_i8 = NULL, .weight_scale = 0.5f, .weight_zero_point = 0,
    };
    nir_quant_conv2d_params_t quant_conv2d;
    CHECK(!nir_quant_conv2d_params_init(
        &quant_conv2d, &float_conv2d, 0.5f, 0));
    nir_conv1d_params_t float_conv1d = {
        .out_channels = 2, .in_channels = 1, .kernel = 3,
        .weight = weight_f, .stride = 1, .dilation = 1,
        .weight_i8 = NULL, .weight_scale = 0.5f, .weight_zero_point = 0,
    };
    nir_quant_conv1d_params_t quant_conv1d;
    CHECK(!nir_quant_conv1d_params_init(
        &quant_conv1d, &float_conv1d, 0.5f, 0));

    /* Dynamic per-tensor scale: max|x| / 127, 1.0 for all-zero. */
    CHECK_NEAR(nir_quant_dynamic_input_scale(NULL), 0.0, 1e-6);
    float zeros[3] = {0, 0, 0};
    size_t shape[1] = {3};
    nir_tensor_t zero_tensor = tensor_from(zeros, shape, 1);
    CHECK_NEAR(nir_quant_dynamic_input_scale(&zero_tensor), 1.0, 1e-6);
    nir_tensor_free(&zero_tensor);
    float vals[3] = {0.5f, -1.5f, 0.25f};
    nir_tensor_t tensor = tensor_from(vals, shape, 1);
    CHECK_NEAR(nir_quant_dynamic_input_scale(&tensor), 1.5 / 127.0, 1e-6);
    nir_tensor_free(&tensor);
    float nan_vals[2] = {1.0f, NAN};
    size_t nan_shape[1] = {2};
    nir_tensor_t nan_tensor = tensor_from(nan_vals, nan_shape, 1);
    CHECK_NEAR(nir_quant_dynamic_input_scale(&nan_tensor), 0.0, 1e-6);
    nir_tensor_free(&nan_tensor);

    CHECK(!nir_graph_has_quantized_weights(NULL));
}

static void load_graph(const char *text, nir_graph_t *graph,
                       json_value_t **json_out) {
    char *error = NULL;
    json_value_t *json = json_parse(text, &error);
    CHECK(error == NULL && json != NULL);
    CHECK(nir_graph_load(json, graph, &error));
    CHECK(error == NULL);
    *json_out = json;
}

static nir_tensor_t *make_frames(void) {
    static float frame0[2] = {1.0f, 2.0f};
    static float frame1[2] = {-1.0f, 1.0f};
    static nir_tensor_t frames[2];
    static int made = 0;
    if (!made) {
        size_t shape[1] = {2};
        frames[0] = tensor_from(frame0, shape, 1);
        frames[1] = tensor_from(frame1, shape, 1);
        made = 1;
    }
    return frames;
}

static void bind_vector(nir_tensor_t *tensor, float *data, size_t size) {
    size_t shape[1] = {size};
    CHECK(nir_tensor_bind(tensor, data, size, shape, 1));
}

/* Run the 4-node Input->Affine->LI->Output graph (all tensors size 2)
 * through a caller-bound workspace; `quantized` selects the entry
 * point. Results are copied into `results` before the workspace
 * storage goes out of scope. */
static void run_workspace_graph(
    nir_graph_t *graph, int quantized, float results[2]
) {
    char *error = NULL;
    nir_runtime_t runtime;
    CHECK(nir_runtime_init(&runtime, graph, &error));

    float values_data[4][2] = {{0}};
    float li_data[4][2] = {{0}};
    float delay_data[4][2] = {{0}};
    float sum_data[2] = {0};
    float total_data[2] = {0};
    float actual_data[2] = {0};
    nir_tensor_t values[4] = {0};
    nir_tensor_t li_state[4] = {0};
    nir_tensor_t delay_buffer[4] = {0};
    for (size_t i = 0; i < 4; i++) {
        bind_vector(&values[i], values_data[i], 2);
        bind_vector(&li_state[i], li_data[i], 2);
        bind_vector(&delay_buffer[i], delay_data[i], 2);
    }
    nir_tensor_t sum = {0};
    nir_tensor_t total = {0};
    nir_tensor_t actual = {0};
    bind_vector(&sum, sum_data, 2);
    bind_vector(&total, total_data, 2);
    bind_vector(&actual, actual_data, 2);
    int li_primed[4] = {0};
    int delay_primed[4] = {0};
    nir_runtime_workspace_t workspace = {
        .values = values, .li_state = li_state, .li_primed = li_primed,
        .delay_buffer = delay_buffer, .delay_primed = delay_primed,
        .sum = &sum, .total = &total, .node_capacity = 4,
    };
    nir_tensor_t *frames = make_frames();
    int ok = quantized ?
        nir_runtime_run_quantized_workspace(
            &runtime, frames, 2, &workspace, &actual, &error) :
        nir_runtime_run_workspace(
            &runtime, frames, 2, &workspace, &actual, &error);
    CHECK(ok);
    CHECK(error == NULL);
    CHECK(runtime.quantized == 0);
    CHECK(actual.size == 2);
    results[0] = actual.data[0];
    results[1] = actual.data[1];
    nir_tensor_free(&actual);

    nir_tensor_free(&total);
    nir_tensor_free(&sum);
    for (size_t i = 0; i < 4; i++) {
        nir_tensor_free(&delay_buffer[i]);
        nir_tensor_free(&li_state[i]);
        nir_tensor_free(&values[i]);
    }
    nir_runtime_free(&runtime);
}

static void test_runtime_quantized(void) {
    /* Quantized-run tolerance: with dynamic input scales 2/127 and
     * 1/127 for the two frames, each affine quantization error is at
     * most sum|w_deq| * 0.5 * input_scale <= 1.5 * 0.5 * 2/127 ~
     * 0.012 per step; the LI step and the time average contract
     * that error, so 0.05 is a safe stated bound. */
    const char *text =
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{"
        "\"weight\":{\"data\":[[2,-1],[0,3]],\"dtype\":\"int8\","
        "\"scale\":0.5,\"zero_point\":0},"
        "\"bias\":[0.5,-0.5]}},"
        "{\"name\":\"li\",\"kind\":\"LI\",\"params\":{"
        "\"tau\":1,\"r\":1,\"v_leak\":0}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"li\"},"
        "{\"source\":\"li\",\"target\":\"output\"}]}";
    nir_graph_t graph;
    json_value_t *json = NULL;
    load_graph(text, &graph, &json);
    CHECK(graph.nodes[1].params.affine.weight_i8 != NULL);
    CHECK(nir_graph_has_quantized_weights(&graph));

    char *error = NULL;
    nir_tensor_t *frames = make_frames();
    nir_runtime_t float_rt;
    nir_runtime_t quant_rt;
    CHECK(nir_runtime_init(&float_rt, &graph, &error));
    CHECK(nir_runtime_init(&quant_rt, &graph, &error));

    nir_tensor_t expected;
    nir_tensor_t actual;
    CHECK(nir_runtime_run(&float_rt, frames, 2, &expected, &error));
    CHECK(float_rt.quantized == 0);
    CHECK(nir_runtime_run_quantized(&quant_rt, frames, 2, &actual, &error));
    CHECK(quant_rt.quantized == 0);
    CHECK(actual.size == expected.size);
    for (size_t i = 0; i < actual.size; i++) {
        CHECK_NEAR(actual.data[i], expected.data[i], 0.05);
    }

    /* Workspace quantized run matches allocating quantized run
     * (identical op loop, so a tight tolerance applies). */
    float ws_results[2];
    run_workspace_graph(&graph, 1, ws_results);
    for (size_t i = 0; i < actual.size; i++) {
        CHECK_NEAR(ws_results[i], actual.data[i], 1e-6);
    }

    nir_tensor_free(&expected);
    nir_tensor_free(&actual);
    nir_runtime_free(&float_rt);
    nir_runtime_free(&quant_rt);
    nir_graph_free(&graph);
    json_free(json);
}

static void test_runtime_quantized_float_only_graph(void) {
    /* A quantized run on a graph with no int8 envelope takes the
     * float path unchanged and matches the float run exactly. */
    const char *text =
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{"
        "\"weight\":[[1,2],[-1,1]],\"bias\":[0.5,-0.5]}},"
        "{\"name\":\"li\",\"kind\":\"LI\",\"params\":{"
        "\"tau\":1,\"r\":1,\"v_leak\":0}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"li\"},"
        "{\"source\":\"li\",\"target\":\"output\"}]}";
    nir_graph_t graph;
    json_value_t *json = NULL;
    load_graph(text, &graph, &json);
    CHECK(!nir_graph_has_quantized_weights(&graph));

    char *error = NULL;
    nir_tensor_t *frames = make_frames();
    nir_runtime_t float_rt;
    nir_runtime_t quant_rt;
    CHECK(nir_runtime_init(&float_rt, &graph, &error));
    CHECK(nir_runtime_init(&quant_rt, &graph, &error));
    nir_tensor_t expected;
    nir_tensor_t actual;
    CHECK(nir_runtime_run(&float_rt, frames, 2, &expected, &error));
    CHECK(nir_runtime_run_quantized(&quant_rt, frames, 2, &actual, &error));
    CHECK(quant_rt.quantized == 0);
    CHECK(actual.size == expected.size);
    for (size_t i = 0; i < actual.size; i++) {
        CHECK_NEAR(actual.data[i], expected.data[i], 1e-6);
    }
    /* Workspace quantized entry point agrees too. */
    float ws_results[2];
    run_workspace_graph(&graph, 1, ws_results);
    for (size_t i = 0; i < expected.size; i++) {
        CHECK_NEAR(ws_results[i], expected.data[i], 1e-6);
    }
    nir_tensor_free(&expected);
    nir_tensor_free(&actual);
    nir_runtime_free(&float_rt);
    nir_runtime_free(&quant_rt);
    nir_graph_free(&graph);
    json_free(json);
}

static void test_runtime_quantized_null_args(void) {
    char *error = NULL;
    CHECK(!nir_runtime_run_quantized(NULL, NULL, 1, NULL, &error));
    CHECK(error != NULL);
    free(error);
    error = NULL;
    CHECK(!nir_runtime_run_quantized_workspace(
        NULL, NULL, 1, NULL, NULL, &error));
    CHECK(error != NULL);
    free(error);
    /* A NULL error pointer must not crash. */
    CHECK(!nir_runtime_run_quantized(NULL, NULL, 1, NULL, NULL));
    CHECK(!nir_runtime_run_quantized_workspace(
        NULL, NULL, 1, NULL, NULL, NULL));
}

int main(void) {
    test_quantize_dequantize_exact();
    test_affine_i8_exact();
    test_affine_i8_vs_float();
    test_conv2d_i8_vs_float();
    test_linear_conv1d_i8_smoke();
    test_affine_i8_rejections();
    test_affine_i8_overflow();
    test_builders_and_dynamic_scale();
    test_runtime_quantized();
    test_runtime_quantized_float_only_graph();
    test_runtime_quantized_null_args();
    nir_tensor_t *frames = make_frames();
    nir_tensor_free(&frames[0]);
    nir_tensor_free(&frames[1]);
    return 0;
}
