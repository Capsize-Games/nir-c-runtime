/* nir_bench: deterministic timing harness for the NIR C runtime.
 *
 * Builds five fixed workloads from generated JSON graphs, times
 * individual nir_runtime_run / nir_runtime_run_quantized calls with
 * timespec_get(TIME_UTC), and prints one machine-readable JSON object
 * to stdout. Energy is never measured here: no hardware counter is
 * supplied to this tool, so "energy_measured" is always false rather
 * than fabricated.
 */
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "nir_c_runtime/graph.h"
#include "nir_c_runtime/json.h"
#include "nir_c_runtime/runtime.h"
#include "nir_c_runtime/tensor.h"

#define NIR_BENCH_VERSION "0.9.1"

/* ---- deterministic LCG (Numerical Recipes constants) ---- */

typedef struct {
    uint32_t state;
} lcg_t;

static uint32_t lcg_next(lcg_t *lcg) {
    lcg->state = lcg->state * 1664525u + 1013904223u;
    return lcg->state;
}

/* Float in [-scale, scale). */
static float lcg_float(lcg_t *lcg, float scale) {
    uint32_t v = (lcg_next(lcg) >> 8) & 0xFFFFFFu;
    return ((float)v / 16777216.0f * 2.0f - 1.0f) * scale;
}

static int quantize_i8(float value, float scale) {
    float scaled = value / scale;
    int q = (int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    return q;
}

/* ---- growable string buffer for generated graph JSON ---- */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} strbuf_t;

static int sb_reserve(strbuf_t *buf, size_t extra) {
    if (buf->len + extra + 1 <= buf->cap) return 1;
    size_t cap = buf->cap == 0 ? 1024 : buf->cap;
    while (cap < buf->len + extra + 1) {
        if (cap > (size_t)-1 / 2) return 0;
        cap *= 2;
    }
    char *data = (char *)realloc(buf->data, cap);
    if (data == NULL) return 0;
    buf->data = data;
    buf->cap = cap;
    return 1;
}

static int sb_append(strbuf_t *buf, const char *text) {
    size_t n = strlen(text);
    if (!sb_reserve(buf, n)) return 0;
    memcpy(buf->data + buf->len, text, n + 1);
    buf->len += n;
    return 1;
}

static int sb_appendf(strbuf_t *buf, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    va_list copy;
    va_copy(copy, args);
    int need = vsnprintf(NULL, 0, fmt, copy);
    va_end(copy);
    if (need < 0 || !sb_reserve(buf, (size_t)need)) {
        va_end(args);
        return 0;
    }
    vsnprintf(buf->data + buf->len, buf->cap - buf->len, fmt, args);
    va_end(args);
    buf->len += (size_t)need;
    return 1;
}

/* ---- graph JSON builders (weights from a fixed-seed LCG) ---- */

/* Append a 2D weight value: plain float, or int8-quantized when
 * `quantized` is set (envelope scale/zp handled by the caller). */
static int append_weight_2d(
    strbuf_t *buf, size_t rows, size_t cols, uint32_t seed,
    float scale, int quantized
) {
    lcg_t lcg = {seed};
    if (!sb_append(buf, "[")) return 0;
    for (size_t r = 0; r < rows; r++) {
        if (r > 0 && !sb_append(buf, ",")) return 0;
        if (!sb_append(buf, "[")) return 0;
        for (size_t c = 0; c < cols; c++) {
            if (c > 0 && !sb_append(buf, ",")) return 0;
            float w = lcg_float(&lcg, 0.5f);
            if (quantized) {
                if (!sb_appendf(buf, "%d", quantize_i8(w, scale))) return 0;
            } else {
                if (!sb_appendf(buf, "%.6g", (double)w)) return 0;
            }
        }
        if (!sb_append(buf, "]")) return 0;
    }
    return sb_append(buf, "]");
}

static int append_weight_4d(
    strbuf_t *buf, size_t out_c, size_t in_c, size_t kh, size_t kw,
    uint32_t seed, float scale, int quantized
) {
    lcg_t lcg = {seed};
    if (!sb_append(buf, "[")) return 0;
    for (size_t o = 0; o < out_c; o++) {
        if (o > 0 && !sb_append(buf, ",")) return 0;
        if (!sb_append(buf, "[")) return 0;
        for (size_t i = 0; i < in_c; i++) {
            if (i > 0 && !sb_append(buf, ",")) return 0;
            if (!sb_append(buf, "[")) return 0;
            for (size_t h = 0; h < kh; h++) {
                if (h > 0 && !sb_append(buf, ",")) return 0;
                if (!sb_append(buf, "[")) return 0;
                for (size_t w = 0; w < kw; w++) {
                    if (w > 0 && !sb_append(buf, ",")) return 0;
                    float v = lcg_float(&lcg, 0.5f);
                    if (quantized) {
                        if (!sb_appendf(buf, "%d", quantize_i8(v, scale))) {
                            return 0;
                        }
                    } else {
                        if (!sb_appendf(buf, "%.6g", (double)v)) return 0;
                    }
                }
                if (!sb_append(buf, "]")) return 0;
            }
            if (!sb_append(buf, "]")) return 0;
        }
        if (!sb_append(buf, "]")) return 0;
    }
    return sb_append(buf, "]");
}

static int append_float_array(
    strbuf_t *buf, size_t count, uint32_t seed, float scale
) {
    lcg_t lcg = {seed};
    if (!sb_append(buf, "[")) return 0;
    for (size_t i = 0; i < count; i++) {
        if (i > 0 && !sb_append(buf, ",")) return 0;
        if (!sb_appendf(buf, "%.6g", (double)lcg_float(&lcg, scale))) {
            return 0;
        }
    }
    return sb_append(buf, "]");
}

static const char *LIF_PARAMS =
    "\"tau\":4,\"r\":1,\"v_leak\":0,\"v_threshold\":0.5,\"v_reset\":0";

/* Input(32) -> Affine(32->16) -> LIF -> Output. */
static int build_affine_json(strbuf_t *buf, int quantized) {
    const float scale = 0.01f;
    if (!sb_append(buf, "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{\"weight\":"))
        return 0;
    if (quantized && !sb_append(buf, "{\"data\":")) return 0;
    if (!append_weight_2d(buf, 16, 32, 12345u, scale, quantized)) return 0;
    if (quantized &&
        !sb_appendf(buf, ",\"dtype\":\"int8\",\"scale\":%.6g,"
                        "\"zero_point\":0}", (double)scale))
        return 0;
    if (!sb_append(buf, ",\"bias\":")) return 0;
    if (!append_float_array(buf, 16, 6789u, 0.1f)) return 0;
    if (!sb_appendf(buf,
        "}},{\"name\":\"lif\",\"kind\":\"LIF\",\"params\":{%s}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"lif\"},"
        "{\"source\":\"lif\",\"target\":\"output\"}]}",
        LIF_PARAMS))
        return 0;
    return 1;
}

/* Input(3x8x8) -> Conv2d(3->4,k3,s1,p1,bias) -> Flatten ->
 * Affine(256->8,bias) -> Output (k3/s1/p1 keeps 8x8, so Flatten
 * yields 4*8*8 = 256 features). */
static int build_conv2d_json(strbuf_t *buf, int quantized) {
    const float scale = 0.01f;
    if (!sb_append(buf, "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"conv\",\"kind\":\"Conv2d\",\"params\":{\"weight\":"))
        return 0;
    if (quantized && !sb_append(buf, "{\"data\":")) return 0;
    if (!append_weight_4d(buf, 4, 3, 3, 3, 12345u, scale, quantized)) {
        return 0;
    }
    if (quantized &&
        !sb_appendf(buf, ",\"dtype\":\"int8\",\"scale\":%.6g,"
                        "\"zero_point\":0}", (double)scale))
        return 0;
    if (!sb_append(buf, ",\"bias\":")) return 0;
    if (!append_float_array(buf, 4, 6789u, 0.1f)) return 0;
    if (!sb_append(buf,
        ",\"stride\":[1,1],\"padding\":[1,1],\"dilation\":[1,1]}},"
        "{\"name\":\"flatten\",\"kind\":\"Flatten\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{\"weight\":"))
        return 0;
    if (!append_weight_2d(buf, 8, 256, 12345u, scale, 0)) return 0;
    if (!sb_append(buf, ",\"bias\":")) return 0;
    if (!append_float_array(buf, 8, 6789u, 0.1f)) return 0;
    if (!sb_append(buf,
        "}},{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"conv\"},"
        "{\"source\":\"conv\",\"target\":\"flatten\"},"
        "{\"source\":\"flatten\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"output\"}]}"))
        return 0;
    return 1;
}

/* Input(16) -> Linear(16->8) -> LIF -> Output. */
static int build_lif_json(strbuf_t *buf) {
    if (!sb_append(buf, "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Linear\",\"params\":{\"weight\":"))
        return 0;
    if (!append_weight_2d(buf, 8, 16, 12345u, 0.01f, 0)) return 0;
    if (!sb_appendf(buf,
        "}},{\"name\":\"lif\",\"kind\":\"LIF\",\"params\":{%s}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"lif\"},"
        "{\"source\":\"lif\",\"target\":\"output\"}]}",
        LIF_PARAMS))
        return 0;
    return 1;
}

/* ---- workload table ---- */

typedef struct {
    const char *name;
    const char *mode;
    int quantized;
    int kind; /* 0 affine, 1 conv2d, 2 lif */
    size_t frame_shape[3];
    size_t frame_ndim;
    uint32_t frame_seed;
} workload_spec_t;

static const workload_spec_t WORKLOADS[] = {
    {"affine_f32", "float32", 0, 0, {32, 0, 0}, 1, 4242u},
    {"affine_i8", "int8", 1, 0, {32, 0, 0}, 1, 4243u},
    {"conv2d_f32", "float32", 0, 1, {3, 8, 8}, 3, 4244u},
    {"conv2d_i8", "int8", 1, 1, {3, 8, 8}, 3, 4245u},
    {"lif_f32", "float32", 0, 2, {16, 0, 0}, 1, 4246u},
};

static int build_workload_json(const workload_spec_t *spec, strbuf_t *buf) {
    if (spec->kind == 0) return build_affine_json(buf, spec->quantized);
    if (spec->kind == 1) return build_conv2d_json(buf, spec->quantized);
    return build_lif_json(buf);
}

/* ---- per-node output sizes for exact workspace capacities ---- */

typedef struct {
    size_t dims[3];
    size_t ndim;
    size_t size;
} shape_t;

static int shape_product(shape_t *shape) {
    size_t product = 1;
    for (size_t i = 0; i < shape->ndim; i++) {
        if (shape->dims[i] != 0 && product > (size_t)-1 / shape->dims[i]) {
            return 0;
        }
        product *= shape->dims[i];
    }
    shape->size = product;
    return 1;
}

/* Output spatial extent: floor((in + 2*pad - dil*(k-1) - 1) / stride) + 1. */
static int spatial_out(
    size_t in, int pad, int dilation, size_t kernel, int stride,
    size_t *out
) {
    long long eff = (long long)dilation * ((long long)kernel - 1) + 1;
    long long num = (long long)in + 2LL * pad - eff;
    if (num < 0 || stride <= 0) return 0;
    *out = (size_t)(num / stride + 1);
    return 1;
}

/* Fill sizes[i] with the exact element count node i produces for the
 * workload's fixed input shape. Nodes appear in topological order in
 * these graphs, so each node's first incoming source shape is known
 * by the time the node is visited. Returns 0 on an unshapeable graph. */
static int compute_node_sizes(
    const nir_graph_t *graph, const size_t *in_shape, size_t in_ndim,
    size_t *sizes
) {
    size_t n = graph->node_count;
    shape_t *shapes = (shape_t *)calloc(n == 0 ? 1 : n, sizeof(shape_t));
    if (shapes == NULL) return 0;
    int ok = 1;
    for (size_t i = 0; i < n && ok; i++) {
        const nir_node_t *node = &graph->nodes[i];
        shape_t *out = &shapes[i];
        if (node->kind == NIR_NODE_INPUT) {
            out->ndim = in_ndim;
            for (size_t d = 0; d < in_ndim; d++) out->dims[d] = in_shape[d];
            ok = shape_product(out);
            continue;
        }
        const shape_t *src = NULL;
        for (size_t e = 0; e < graph->edge_count; e++) {
            if (graph->edges[e].target_index == i) {
                src = &shapes[graph->edges[e].source_index];
                break;
            }
        }
        if (src == NULL) { ok = 0; break; }
        switch (node->kind) {
            case NIR_NODE_CONV2D: {
                const nir_conv2d_params_t *p = &node->params.conv2d;
                size_t oh = 0, ow = 0;
                if (src->ndim != 3 ||
                    !spatial_out(src->dims[1], p->padding_h, p->dilation_h,
                                 p->kernel_h, p->stride_h, &oh) ||
                    !spatial_out(src->dims[2], p->padding_w, p->dilation_w,
                                 p->kernel_w, p->stride_w, &ow)) {
                    ok = 0;
                    break;
                }
                out->dims[0] = p->out_channels;
                out->dims[1] = oh;
                out->dims[2] = ow;
                out->ndim = 3;
                ok = shape_product(out);
                break;
            }
            case NIR_NODE_CONV1D: {
                const nir_conv1d_params_t *p = &node->params.conv1d;
                size_t ol = 0;
                if (src->ndim != 2 ||
                    !spatial_out(src->dims[1], p->padding, p->dilation,
                                 p->kernel, p->stride, &ol)) {
                    ok = 0;
                    break;
                }
                out->dims[0] = p->out_channels;
                out->dims[1] = ol;
                out->ndim = 2;
                ok = shape_product(out);
                break;
            }
            case NIR_NODE_AVGPOOL2D:
            case NIR_NODE_SUMPOOL2D: {
                const nir_pool2d_params_t *p = &node->params.pool2d;
                size_t oh = 0, ow = 0;
                if (src->ndim != 3 ||
                    !spatial_out(src->dims[1], p->padding_h, 1,
                                 p->kernel_h, p->stride_h, &oh) ||
                    !spatial_out(src->dims[2], p->padding_w, 1,
                                 p->kernel_w, p->stride_w, &ow)) {
                    ok = 0;
                    break;
                }
                out->dims[0] = src->dims[0];
                out->dims[1] = oh;
                out->dims[2] = ow;
                out->ndim = 3;
                ok = shape_product(out);
                break;
            }
            case NIR_NODE_AFFINE:
                out->dims[0] = node->params.affine.out_features;
                out->ndim = 1;
                ok = shape_product(out);
                break;
            case NIR_NODE_LINEAR:
                out->dims[0] = node->params.linear.out_features;
                out->ndim = 1;
                ok = shape_product(out);
                break;
            case NIR_NODE_FLATTEN:
                out->dims[0] = src->size;
                out->ndim = 1;
                ok = shape_product(out);
                break;
            default: /* elementwise / stateful: shape passes through */
                *out = *src;
                break;
        }
    }
    if (ok) {
        for (size_t i = 0; i < n; i++) {
            sizes[i] = shapes[i].size == 0 ? 1 : shapes[i].size;
        }
    }
    free(shapes);
    return ok;
}

/* ---- one workspace-path run with exactly-sized bound buffers ---- */

/* Allocate and bind a workspace whose per-node capacities equal the
 * sizes computed above, run once, and report the bytes actually
 * allocated (float storage + primed flags). Returns 0 with *error
 * set on failure. */
static int run_workspace_once(
    nir_runtime_t *rt, const nir_graph_t *graph, const size_t *sizes,
    nir_tensor_t *frames, size_t steps, int quantized,
    size_t *workspace_bytes, char **error
) {
    size_t n = graph->node_count;
    size_t out_size = sizes[graph->output_index];
    size_t max_size = 1;
    size_t sum_sizes = 0;
    for (size_t i = 0; i < n; i++) {
        if (sizes[i] > max_size) max_size = sizes[i];
        sum_sizes += sizes[i];
    }
    /* values + li_state + syn_state + delay_buffer per node, plus
     * sum (largest incoming tensor), total, and the bound readout. */
    size_t total_floats = 4 * sum_sizes + max_size + out_size + out_size;
    float *storage = (float *)calloc(
        total_floats == 0 ? 1 : total_floats, sizeof(float)
    );
    nir_tensor_t *values = (nir_tensor_t *)calloc(n, sizeof(nir_tensor_t));
    nir_tensor_t *li_state = (nir_tensor_t *)calloc(n, sizeof(nir_tensor_t));
    nir_tensor_t *syn_state = (nir_tensor_t *)calloc(n, sizeof(nir_tensor_t));
    nir_tensor_t *delay = (nir_tensor_t *)calloc(n, sizeof(nir_tensor_t));
    int *li_primed = (int *)calloc(n == 0 ? 1 : n, sizeof(int));
    int *delay_primed = (int *)calloc(n == 0 ? 1 : n, sizeof(int));
    if (storage == NULL || values == NULL || li_state == NULL ||
        syn_state == NULL || delay == NULL || li_primed == NULL ||
        delay_primed == NULL) {
        free(storage);
        free(values);
        free(li_state);
        free(syn_state);
        free(delay);
        free(li_primed);
        free(delay_primed);
        *error = NULL;
        fprintf(stderr, "nir_bench: out of memory allocating workspace\n");
        return 0;
    }
    nir_tensor_t sum = {0};
    nir_tensor_t total = {0};
    nir_tensor_t readout = {0};
    float *cursor = storage;
    int ok = 1;
    for (size_t i = 0; i < n && ok; i++) {
        size_t shape[1] = {sizes[i]};
        ok = nir_tensor_bind(&values[i], cursor, sizes[i], shape, 1) &&
            nir_tensor_bind(
                &li_state[i], cursor + sum_sizes, sizes[i], shape, 1) &&
            nir_tensor_bind(
                &syn_state[i], cursor + 2 * sum_sizes, sizes[i], shape, 1) &&
            nir_tensor_bind(
                &delay[i], cursor + 3 * sum_sizes, sizes[i], shape, 1);
        cursor += sizes[i];
    }
    float *scratch = cursor + 3 * sum_sizes;
    size_t sum_shape[1] = {max_size};
    size_t out_shape[1] = {out_size};
    ok = ok && nir_tensor_bind(&sum, scratch, max_size, sum_shape, 1) &&
        nir_tensor_bind(&total, scratch + max_size, out_size, out_shape, 1) &&
        nir_tensor_bind(
            &readout, scratch + max_size + out_size, out_size, out_shape, 1);
    nir_runtime_workspace_t workspace = {
        .values = values,
        .li_state = li_state,
        .li_primed = li_primed,
        .syn_state = syn_state,
        .delay_buffer = delay,
        .delay_primed = delay_primed,
        .sum = &sum,
        .total = &total,
        .node_capacity = n,
    };
    if (ok) {
        if (quantized) {
            ok = nir_runtime_run_quantized_workspace(
                rt, frames, steps, &workspace, &readout, error
            );
        } else {
            ok = nir_runtime_run_workspace(
                rt, frames, steps, &workspace, &readout, error
            );
        }
    }
    if (ok) {
        *workspace_bytes = total_floats * sizeof(float) +
            2 * n * sizeof(int);
    }
    nir_tensor_free(&readout);
    nir_tensor_free(&total);
    nir_tensor_free(&sum);
    for (size_t i = 0; i < n; i++) {
        nir_tensor_free(&delay[i]);
        nir_tensor_free(&syn_state[i]);
        nir_tensor_free(&li_state[i]);
        nir_tensor_free(&values[i]);
    }
    free(delay_primed);
    free(li_primed);
    free(delay);
    free(syn_state);
    free(li_state);
    free(values);
    free(storage);
    return ok;
}

/* ---- timing ---- */

typedef struct {
    const workload_spec_t *spec;
    double p50_us;
    double p95_us;
    double mean_us;
    size_t workspace_bytes;
    double output_checksum;
} workload_result_t;

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double elapsed_us(const struct timespec *start,
                         const struct timespec *end) {
    return (double)(end->tv_sec - start->tv_sec) * 1e6 +
        (double)(end->tv_nsec - start->tv_nsec) / 1e3;
}

static int run_once(
    nir_runtime_t *rt, nir_tensor_t *frames, size_t steps, int quantized,
    nir_tensor_t *readout, char **error
) {
    if (quantized) {
        return nir_runtime_run_quantized(rt, frames, steps, readout, error);
    }
    return nir_runtime_run(rt, frames, steps, readout, error);
}

/* Run one workload end to end. Returns 0 (after printing to stderr)
 * on any graph, allocation, or run failure. */
static int run_workload(
    const workload_spec_t *spec, size_t warmup, size_t repeats,
    size_t steps, workload_result_t *result
) {
    result->spec = spec;
    strbuf_t json_text = {0};
    if (!build_workload_json(spec, &json_text)) {
        fprintf(stderr, "nir_bench: %s: out of memory building graph JSON\n",
                spec->name);
        free(json_text.data);
        return 0;
    }
    char *error = NULL;
    json_value_t *json = json_parse(json_text.data, &error);
    free(json_text.data);
    if (json == NULL) {
        fprintf(stderr, "nir_bench: %s: %s\n", spec->name,
                error != NULL ? error : "JSON parse failed");
        free(error);
        return 0;
    }
    nir_graph_t graph;
    int ok = nir_graph_load(json, &graph, &error);
    json_free(json);
    if (!ok) {
        fprintf(stderr, "nir_bench: %s: %s\n", spec->name,
                error != NULL ? error : "graph load failed");
        free(error);
        return 0;
    }
    nir_runtime_t rt;
    ok = nir_runtime_init(&rt, &graph, &error);
    if (!ok) {
        fprintf(stderr, "nir_bench: %s: %s\n", spec->name,
                error != NULL ? error : "runtime init failed");
        free(error);
        nir_graph_free(&graph);
        return 0;
    }
    nir_tensor_t *frames = (nir_tensor_t *)calloc(
        steps == 0 ? 1 : steps, sizeof(nir_tensor_t)
    );
    size_t *sizes = (size_t *)calloc(
        graph.node_count == 0 ? 1 : graph.node_count, sizeof(size_t)
    );
    double *samples = (double *)calloc(
        repeats == 0 ? 1 : repeats, sizeof(double)
    );
    if (frames == NULL || sizes == NULL || samples == NULL) {
        fprintf(stderr, "nir_bench: %s: out of memory\n", spec->name);
        free(frames);
        free(sizes);
        free(samples);
        nir_runtime_free(&rt);
        nir_graph_free(&graph);
        return 0;
    }
    lcg_t frame_lcg = {spec->frame_seed};
    size_t frame_size = 1;
    for (size_t d = 0; d < spec->frame_ndim; d++) {
        frame_size *= spec->frame_shape[d];
    }
    for (size_t t = 0; t < steps; t++) {
        frames[t] = nir_tensor_alloc(spec->frame_shape, spec->frame_ndim);
        if (frames[t].data == NULL) {
            fprintf(stderr, "nir_bench: %s: out of memory allocating frames\n",
                    spec->name);
            ok = 0;
            break;
        }
        for (size_t i = 0; i < frame_size; i++) {
            frames[t].data[i] = lcg_float(&frame_lcg, 1.0f);
        }
    }
    if (ok && !compute_node_sizes(
                   &graph, spec->frame_shape, spec->frame_ndim, sizes)) {
        fprintf(stderr, "nir_bench: %s: cannot size workspace nodes\n",
                spec->name);
        ok = 0;
    }
    if (ok) {
        ok = run_workspace_once(
            &rt, &graph, sizes, frames, steps, spec->quantized,
            &result->workspace_bytes, &error
        );
        if (!ok) {
            fprintf(stderr, "nir_bench: %s: workspace run: %s\n",
                    spec->name, error != NULL ? error : "failed");
            free(error);
            error = NULL;
        }
    }
    double checksum = 0.0;
    for (size_t w = 0; ok && w < warmup; w++) {
        nir_tensor_t readout;
        ok = run_once(&rt, frames, steps, spec->quantized, &readout, &error);
        if (ok) {
            nir_tensor_free(&readout);
        } else {
            fprintf(stderr, "nir_bench: %s: warmup run: %s\n", spec->name,
                    error != NULL ? error : "failed");
            free(error);
            error = NULL;
        }
    }
    for (size_t r = 0; ok && r < repeats; r++) {
        nir_tensor_t readout;
        struct timespec start, end;
        if (timespec_get(&start, TIME_UTC) == 0) {
            fprintf(stderr, "nir_bench: %s: timespec_get failed\n",
                    spec->name);
            ok = 0;
            break;
        }
        ok = run_once(&rt, frames, steps, spec->quantized, &readout, &error);
        timespec_get(&end, TIME_UTC);
        if (!ok) {
            fprintf(stderr, "nir_bench: %s: run: %s\n", spec->name,
                    error != NULL ? error : "failed");
            free(error);
            error = NULL;
            break;
        }
        samples[r] = elapsed_us(&start, &end);
        for (size_t i = 0; i < readout.size; i++) {
            checksum += (double)readout.data[i];
        }
        nir_tensor_free(&readout);
    }
    if (ok) {
        double total = 0.0;
        for (size_t r = 0; r < repeats; r++) total += samples[r];
        result->mean_us = total / (double)repeats;
        qsort(samples, repeats, sizeof(double), cmp_double);
        result->p50_us = samples[repeats / 2];
        size_t p95_index = (95 * repeats + 99) / 100 - 1;
        result->p95_us = samples[p95_index];
        result->output_checksum = checksum;
    }
    for (size_t t = 0; t < steps; t++) nir_tensor_free(&frames[t]);
    free(frames);
    free(sizes);
    free(samples);
    nir_runtime_free(&rt);
    nir_graph_free(&graph);
    return ok;
}

/* ---- CLI ---- */

static void print_usage(FILE *out) {
    fprintf(out,
        "Usage: nir_bench [--warmup N] [--repeats N] [--steps N] [--help]\n"
        "  --warmup N   untimed warmup runs per workload (default 3)\n"
        "  --repeats N  timed runs per workload (default 15)\n"
        "  --steps N    frames per run (default 8)\n"
        "  --help       print this usage and exit\n");
}

/* Parse a nonnegative decimal integer; the whole string must be
 * digits and the value must fit comfortably in size_t. */
static int parse_count(const char *text, size_t *out) {
    if (text == NULL || text[0] == '\0') return 0;
    unsigned long long value = 0;
    for (const char *p = text; *p != '\0'; p++) {
        if (*p < '0' || *p > '9') return 0;
        value = value * 10ull + (unsigned long long)(*p - '0');
        if (value > (unsigned long long)(SIZE_MAX / 100)) return 0;
    }
    *out = (size_t)value;
    return 1;
}

static const char *platform_name(void) {
#if defined(_WIN32)
    return "Windows";
#elif defined(__linux__)
    return "Linux";
#elif defined(__APPLE__)
    return "macOS";
#else
    return "other";
#endif
}

/* Compiler version as a JSON-safe string: quotes and backslashes removed. */
static void sanitized_compiler(char *out, size_t capacity) {
#if defined(__VERSION__)
    const char *src = __VERSION__;
#elif defined(_MSC_VER)
    char msvc_buf[32];
    snprintf(msvc_buf, sizeof(msvc_buf), "MSVC %d", (int)_MSC_VER);
    const char *src = msvc_buf;
#else
    const char *src = "unknown";
#endif
    size_t n = 0;
    for (size_t i = 0; src[i] != '\0' && n + 1 < capacity; i++) {
        if (src[i] == '"' || src[i] == '\\') continue;
        out[n++] = src[i];
    }
    out[n] = '\0';
}

int main(int argc, char **argv) {
    size_t warmup = 3;
    size_t repeats = 15;
    size_t steps = 8;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        const char *value = NULL;
        size_t *target = NULL;
        int is_warmup = 0;
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_usage(stdout);
            return 0;
        } else if (strcmp(arg, "--warmup") == 0) {
            target = &warmup;
            is_warmup = 1;
        } else if (strcmp(arg, "--repeats") == 0) {
            target = &repeats;
        } else if (strcmp(arg, "--steps") == 0) {
            target = &steps;
        } else if (strncmp(arg, "--warmup=", 9) == 0) {
            target = &warmup;
            is_warmup = 1;
            value = arg + 9;
        } else if (strncmp(arg, "--repeats=", 10) == 0) {
            target = &repeats;
            value = arg + 10;
        } else if (strncmp(arg, "--steps=", 8) == 0) {
            target = &steps;
            value = arg + 8;
        } else {
            fprintf(stderr, "nir_bench: unknown argument: %s\n", arg);
            print_usage(stderr);
            return 2;
        }
        if (value == NULL) {
            if (i + 1 >= argc) {
                fprintf(stderr, "nir_bench: missing value for %s\n", arg);
                print_usage(stderr);
                return 2;
            }
            value = argv[++i];
        }
        size_t parsed = 0;
        if (!parse_count(value, &parsed) ||
            (!is_warmup && parsed == 0)) {
            fprintf(stderr, "nir_bench: invalid value for %s: %s\n",
                    arg, value);
            print_usage(stderr);
            return 2;
        }
        *target = parsed;
    }

    size_t count = sizeof(WORKLOADS) / sizeof(WORKLOADS[0]);
    workload_result_t *results = (workload_result_t *)calloc(
        count, sizeof(workload_result_t)
    );
    if (results == NULL) {
        fprintf(stderr, "nir_bench: out of memory\n");
        return 1;
    }
    for (size_t i = 0; i < count; i++) {
        if (!run_workload(&WORKLOADS[i], warmup, repeats, steps,
                          &results[i])) {
            free(results);
            return 1;
        }
    }
    char compiler[128];
    sanitized_compiler(compiler, sizeof(compiler));
    printf("{\"tool\":\"nir_bench\",\"version\":\"%s\","
           "\"compiler\":\"%s\",\"language\":\"C11\","
           "\"platform\":\"%s %zu-bit\",\"energy_measured\":false,"
           "\"defaults\":{\"warmup\":%zu,\"repeats\":%zu,\"steps\":%zu},"
           "\"workloads\":[",
           NIR_BENCH_VERSION, compiler, platform_name(),
           sizeof(void *) * 8, warmup, repeats, steps);
    for (size_t i = 0; i < count; i++) {
        const workload_result_t *r = &results[i];
        printf("%s{\"name\":\"%s\",\"mode\":\"%s\",\"steps\":%zu,"
               "\"warmup\":%zu,\"repeats\":%zu,\"p50_us\":%.3f,"
               "\"p95_us\":%.3f,\"mean_us\":%.3f,"
               "\"workspace_bytes\":%zu,\"output_checksum\":%.9g}",
               i == 0 ? "" : ",", r->spec->name, r->spec->mode, steps,
               warmup, repeats, r->p50_us, r->p95_us, r->mean_us,
               r->workspace_bytes, r->output_checksum);
    }
    printf("]}\n");
    free(results);
    return 0;
}






