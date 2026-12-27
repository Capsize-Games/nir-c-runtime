#include "nir_c_runtime/nirbin.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The message is always data: copied verbatim, never interpreted
 * as a printf format string. Mirrors src/graph.c. */
static void set_error(char **error, const char *message) {
    if (error == NULL || *error != NULL) {
        return; /* keep the first error, or the caller doesn't want one */
    }
    size_t length = strlen(message) + 1;
    *error = (char *)malloc(length);
    if (*error != NULL) {
        memcpy(*error, message, length);
    }
}

static void set_error_arg(
    char **error, const char *prefix, const char *arg, const char *suffix
) {
    if (error == NULL || *error != NULL) {
        return; /* keep the first error, or the caller doesn't want one */
    }
    if (arg == NULL) {
        arg = "";
    }
    size_t prefix_length = strlen(prefix);
    size_t arg_length = strlen(arg);
    size_t suffix_length = strlen(suffix);
    *error = (char *)malloc(prefix_length + arg_length + suffix_length + 1);
    if (*error != NULL) {
        memcpy(*error, prefix, prefix_length);
        memcpy(*error + prefix_length, arg, arg_length);
        memcpy(
            *error + prefix_length + arg_length, suffix, suffix_length + 1
        );
    }
}

unsigned int nirbin_crc32(const unsigned char *data, size_t size) {
    uint32_t table[256];
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t entry = i;
        for (int bit = 0; bit < 8; bit++) {
            entry = (entry & 1u) != 0 ? (entry >> 1) ^ 0xEDB88320u
                                      : entry >> 1;
        }
        table[i] = entry;
    }
    uint32_t crc = 0xFFFFFFFFu;
    if (data != NULL) {
        for (size_t i = 0; i < size; i++) {
            crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
        }
    }
    return (unsigned int)(crc ^ 0xFFFFFFFFu);
}

void nirbin_free_buffer(unsigned char *buffer) {
    free(buffer);
}

/* Little-endian byte assembly/disassembly (no unaligned punning). */
static void put_u32_le(unsigned char *dst, uint32_t value) {
    dst[0] = (unsigned char)(value & 0xFFu);
    dst[1] = (unsigned char)((value >> 8) & 0xFFu);
    dst[2] = (unsigned char)((value >> 16) & 0xFFu);
    dst[3] = (unsigned char)((value >> 24) & 0xFFu);
}

static uint32_t get_u32_le(const unsigned char *src) {
    return (uint32_t)src[0] | ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
}

static int checked_product_u64(uint64_t *product, uint64_t factor) {
    if (factor != 0 && *product > UINT64_MAX / factor) return 0;
    *product *= factor;
    return 1;
}

static int valid_dim(size_t dim) {
    return dim != 0 && dim <= (size_t)NIRBIN_MAX_DIM;
}

/* ------------------------------------------------------------------ */
/* Growable write buffer                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    unsigned char *data;
    size_t size;
    size_t capacity;
    int failed;    /* out of memory */
    int too_large; /* would exceed NIRBIN_MAX_FILE_BYTES */
} writer_t;

static void writer_init(writer_t *writer) {
    memset(writer, 0, sizeof(*writer));
}

static int writer_reserve(writer_t *writer, size_t extra) {
    if (writer->failed || writer->too_large) return 0;
    if (extra > (size_t)NIRBIN_MAX_FILE_BYTES ||
        writer->size > (size_t)NIRBIN_MAX_FILE_BYTES - extra) {
        writer->too_large = 1;
        return 0;
    }
    size_t needed = writer->size + extra;
    if (needed <= writer->capacity) return 1;
    size_t capacity = writer->capacity == 0 ? 256 : writer->capacity;
    while (capacity < needed) {
        if (capacity > (size_t)NIRBIN_MAX_FILE_BYTES / 2) {
            capacity = needed;
            break;
        }
        capacity *= 2;
    }
    unsigned char *grown = (unsigned char *)realloc(writer->data, capacity);
    if (grown == NULL) {
        writer->failed = 1;
        return 0;
    }
    writer->data = grown;
    writer->capacity = capacity;
    return 1;
}

static void writer_put(writer_t *writer, const void *bytes, size_t length) {
    if (length == 0) return;
    if (!writer_reserve(writer, length)) return;
    memcpy(writer->data + writer->size, bytes, length);
    writer->size += length;
}

static void writer_u8(writer_t *writer, uint8_t value) {
    writer_put(writer, &value, 1);
}

static void writer_u16(writer_t *writer, uint16_t value) {
    unsigned char bytes[2];
    bytes[0] = (unsigned char)(value & 0xFFu);
    bytes[1] = (unsigned char)((value >> 8) & 0xFFu);
    writer_put(writer, bytes, sizeof(bytes));
}

static void writer_u32(writer_t *writer, uint32_t value) {
    unsigned char bytes[4];
    put_u32_le(bytes, value);
    writer_put(writer, bytes, sizeof(bytes));
}

static void writer_i32(writer_t *writer, int32_t value) {
    writer_u32(writer, (uint32_t)value);
}

static void writer_f32(writer_t *writer, float value) {
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    writer_u32(writer, bits);
}

/* ------------------------------------------------------------------ */
/* Serializer-side graph validation                                   */
/* ------------------------------------------------------------------ */

static int floats_finite(const float *values, uint64_t count) {
    if (count > 0 && values == NULL) return 0;
    for (uint64_t i = 0; i < count; i++) {
        if (!isfinite(values[i])) return 0;
    }
    return 1;
}

static int check_dims(const size_t *dims, size_t count, uint64_t *product) {
    uint64_t total = 1;
    for (size_t i = 0; i < count; i++) {
        if (!valid_dim(dims[i])) return 0;
        if (!checked_product_u64(&total, (uint64_t)dims[i])) return 0;
    }
    if (total > (uint64_t)SIZE_MAX / sizeof(float)) return 0;
    *product = total;
    return 1;
}

static int check_quant_scale(const int8_t *weight_i8, float scale) {
    if (weight_i8 == NULL) return 1;
    return isfinite(scale) && scale > 0.0f;
}

static int check_weighted(
    char **error, const float *weight, const float *bias, size_t bias_count,
    const int8_t *weight_i8, float scale, uint64_t count, const char *what
) {
    if (weight_i8 == NULL && weight == NULL) {
        set_error_arg(error, what, " weight is missing", "");
        return 0;
    }
    if (!check_quant_scale(weight_i8, scale)) {
        set_error_arg(error, what, " quantization scale must be a positive finite number", "");
        return 0;
    }
    if (weight != NULL && !floats_finite(weight, count)) {
        set_error_arg(error, what, " weight contains a non-finite value", "");
        return 0;
    }
    if (bias != NULL && !floats_finite(bias, (uint64_t)bias_count)) {
        set_error_arg(error, what, " bias contains a non-finite value", "");
        return 0;
    }
    return 1;
}

static int positive_pair(int a, int b) { return a > 0 && b > 0; }

static int validate_node_for_write(const nir_node_t *node, char **error) {
    uint64_t count = 0;
    switch (node->kind) {
        case NIR_NODE_INPUT:
        case NIR_NODE_OUTPUT:
        case NIR_NODE_FLATTEN:
        case NIR_NODE_DELAY:
        case NIR_NODE_RELU:
            return 1;
        case NIR_NODE_CONV2D: {
            const nir_conv2d_params_t *p = &node->params.conv2d;
            size_t dims[4] = {p->out_channels, p->in_channels,
                              p->kernel_h, p->kernel_w};
            if (!check_dims(dims, 4, &count)) {
                set_error(error, "Conv2d dimensions must be nonzero and within limits");
                return 0;
            }
            if (!positive_pair(p->stride_h, p->stride_w) ||
                !positive_pair(p->dilation_h, p->dilation_w) ||
                p->padding_h < 0 || p->padding_w < 0) {
                set_error(error, "Conv2d stride/dilation must be positive and padding nonnegative");
                return 0;
            }
            return check_weighted(error, p->weight, p->bias, p->out_channels,
                p->weight_i8, p->weight_scale, count, "Conv2d");
        }
        case NIR_NODE_CONV1D: {
            const nir_conv1d_params_t *p = &node->params.conv1d;
            size_t dims[3] = {p->out_channels, p->in_channels, p->kernel};
            if (!check_dims(dims, 3, &count)) {
                set_error(error, "Conv1d dimensions must be nonzero and within limits");
                return 0;
            }
            if (p->stride <= 0 || p->dilation <= 0 || p->padding < 0) {
                set_error(error, "Conv1d stride/dilation must be positive and padding nonnegative");
                return 0;
            }
            return check_weighted(error, p->weight, p->bias, p->out_channels,
                p->weight_i8, p->weight_scale, count, "Conv1d");
        }
        case NIR_NODE_AFFINE: {
            const nir_affine_params_t *p = &node->params.affine;
            size_t dims[2] = {p->out_features, p->in_features};
            if (!check_dims(dims, 2, &count)) {
                set_error(error, "Affine dimensions must be nonzero and within limits");
                return 0;
            }
            if (p->bias == NULL) {
                set_error(error, "Affine node is missing its required bias");
                return 0;
            }
            return check_weighted(error, p->weight, p->bias, p->out_features,
                p->weight_i8, p->weight_scale, count, "Affine");
        }
        case NIR_NODE_LINEAR: {
            const nir_linear_params_t *p = &node->params.linear;
            size_t dims[2] = {p->out_features, p->in_features};
            if (!check_dims(dims, 2, &count)) {
                set_error(error, "Linear dimensions must be nonzero and within limits");
                return 0;
            }
            return check_weighted(error, p->weight, NULL, 0, p->weight_i8,
                p->weight_scale, count, "Linear");
        }
        case NIR_NODE_AVGPOOL2D:
        case NIR_NODE_SUMPOOL2D: {
            const nir_pool2d_params_t *p = &node->params.pool2d;
            if (p->kernel_h <= 0 || p->kernel_w <= 0 ||
                !valid_dim((size_t)p->kernel_h) ||
                !valid_dim((size_t)p->kernel_w) ||
                !positive_pair(p->stride_h, p->stride_w) ||
                p->padding_h < 0 || p->padding_w < 0) {
                set_error(error, "Pool2d kernel and stride must be positive and padding nonnegative");
                return 0;
            }
            return 1;
        }
        case NIR_NODE_LI:
            if (!isfinite(node->params.li.tau) ||
                !isfinite(node->params.li.r) ||
                !isfinite(node->params.li.v_leak) ||
                node->params.li.tau <= 0.0f) {
                set_error(error, "LI tau must be positive and parameters finite");
                return 0;
            }
            return 1;
        case NIR_NODE_LIF:
            if (!isfinite(node->params.lif.tau) ||
                !isfinite(node->params.lif.r) ||
                !isfinite(node->params.lif.v_leak) ||
                !isfinite(node->params.lif.v_threshold) ||
                !isfinite(node->params.lif.v_reset) ||
                node->params.lif.tau <= 0.0f ||
                (node->params.lif.reset_mode != NIR_LIF_RESET_HARD &&
                 node->params.lif.reset_mode != NIR_LIF_RESET_SUBTRACTIVE)) {
                set_error(error, "LIF tau must be positive, parameters finite, and reset_mode known");
                return 0;
            }
            return 1;
        case NIR_NODE_IF:
            if (!isfinite(node->params.if_.r) ||
                !isfinite(node->params.if_.v_threshold) ||
                !isfinite(node->params.if_.v_reset)) {
                set_error(error, "IF parameters must be finite");
                return 0;
            }
            return 1;
        case NIR_NODE_CUBALIF:
            if (!isfinite(node->params.cuba.tau_syn) ||
                !isfinite(node->params.cuba.tau_mem) ||
                !isfinite(node->params.cuba.r) ||
                !isfinite(node->params.cuba.v_leak) ||
                !isfinite(node->params.cuba.v_threshold) ||
                !isfinite(node->params.cuba.v_reset) ||
                !isfinite(node->params.cuba.w_in) ||
                node->params.cuba.tau_syn <= 0.0f ||
                node->params.cuba.tau_mem <= 0.0f) {
                set_error(error, "CubaLIF time constants must be positive and parameters finite");
                return 0;
            }
            return 1;
        case NIR_NODE_THRESHOLD:
            if (!isfinite(node->params.threshold.threshold)) {
                set_error(error, "Threshold parameter must be finite");
                return 0;
            }
            return 1;
        case NIR_NODE_SCALE:
            if (!isfinite(node->params.scale.scale)) {
                set_error(error, "Scale parameter must be finite");
                return 0;
            }
            return 1;
        default:
            set_error(error, "nirbin cannot serialize an unknown node kind");
            return 0;
    }
}

static int validate_graph_for_write(const nir_graph_t *graph, char **error) {
    if (graph->node_count == 0 || graph->nodes == NULL) {
        set_error(error, "graph must contain at least one node");
        return 0;
    }
    if (graph->node_count > (size_t)NIRBIN_MAX_NODES) {
        set_error(error, "graph has too many nodes for nirbin");
        return 0;
    }
    if (graph->edge_count > (size_t)NIRBIN_MAX_EDGES) {
        set_error(error, "graph has too many edges for nirbin");
        return 0;
    }
    if (graph->edge_count != 0 && graph->edges == NULL) {
        set_error(error, "graph edges are missing");
        return 0;
    }
    size_t input_count = 0;
    size_t output_count = 0;
    for (size_t i = 0; i < graph->node_count; i++) {
        const nir_node_t *node = &graph->nodes[i];
        if (node->name == NULL || node->name[0] == '\0' ||
            strlen(node->name) > (size_t)NIRBIN_MAX_NAME) {
            set_error(error, "node name must be nonempty and at most 256 bytes");
            return 0;
        }
        if ((int)node->kind < 0 || node->kind > NIR_NODE_RELU) {
            set_error(error, "nirbin cannot serialize an unknown node kind");
            return 0;
        }
        for (size_t previous = 0; previous < i; previous++) {
            if (strcmp(graph->nodes[previous].name, node->name) == 0) {
                set_error_arg(error, "duplicate node name: ", node->name, "");
                return 0;
            }
        }
        if (node->kind == NIR_NODE_INPUT) input_count++;
        if (node->kind == NIR_NODE_OUTPUT) output_count++;
        if (!validate_node_for_write(node, error)) return 0;
    }
    if (input_count == 0) {
        set_error(error, "graph has no Input node; exactly one is required");
        return 0;
    }
    if (input_count > 1) {
        set_error(error, "graph has multiple Input nodes; exactly one is required");
        return 0;
    }
    if (output_count == 0) {
        set_error(error, "graph has no Output node; exactly one is required");
        return 0;
    }
    if (output_count > 1) {
        set_error(error, "graph has multiple Output nodes; exactly one is required");
        return 0;
    }
    for (size_t e = 0; e < graph->edge_count; e++) {
        if (graph->edges[e].source_index >= graph->node_count ||
            graph->edges[e].target_index >= graph->node_count) {
            set_error(error, "edge references an out-of-range node index");
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Serializer                                                         */
/* ------------------------------------------------------------------ */

static int is_weighted_kind(nir_node_kind_t kind) {
    return kind == NIR_NODE_CONV2D || kind == NIR_NODE_CONV1D ||
           kind == NIR_NODE_AFFINE || kind == NIR_NODE_LINEAR;
}

static void write_weight(
    writer_t *writer, const float *weight, const int8_t *weight_i8,
    float scale, int32_t zero_point, uint64_t count
) {
    if (weight_i8 != NULL) {
        for (uint64_t i = 0; i < count; i++) {
            writer_u8(writer, (uint8_t)weight_i8[i]);
        }
        writer_f32(writer, scale);
        writer_i32(writer, zero_point);
    } else {
        for (uint64_t i = 0; i < count; i++) {
            writer_f32(writer, weight[i]);
        }
    }
}

static void write_bias(
    writer_t *writer, const float *bias, size_t count
) {
    if (bias == NULL) return;
    for (size_t i = 0; i < count; i++) writer_f32(writer, bias[i]);
}

static uint64_t product_of(const size_t *dims, size_t count) {
    uint64_t total = 1;
    for (size_t i = 0; i < count; i++) total *= (uint64_t)dims[i];
    return total;
}

static void write_node(writer_t *writer, const nir_node_t *node) {
    uint8_t flags = 0;
    const float *bias = NULL;
    const int8_t *weight_i8 = NULL;
    uint64_t count = 0;
    switch (node->kind) {
        case NIR_NODE_CONV2D:
            bias = node->params.conv2d.bias;
            weight_i8 = node->params.conv2d.weight_i8;
            { size_t d[4] = {node->params.conv2d.out_channels,
                node->params.conv2d.in_channels, node->params.conv2d.kernel_h,
                node->params.conv2d.kernel_w}; count = product_of(d, 4); }
            break;
        case NIR_NODE_CONV1D:
            bias = node->params.conv1d.bias;
            weight_i8 = node->params.conv1d.weight_i8;
            { size_t d[3] = {node->params.conv1d.out_channels,
                node->params.conv1d.in_channels, node->params.conv1d.kernel};
              count = product_of(d, 3); }
            break;
        case NIR_NODE_AFFINE:
            bias = node->params.affine.bias;
            weight_i8 = node->params.affine.weight_i8;
            { size_t d[2] = {node->params.affine.out_features,
                node->params.affine.in_features}; count = product_of(d, 2); }
            break;
        case NIR_NODE_LINEAR:
            weight_i8 = node->params.linear.weight_i8;
            { size_t d[2] = {node->params.linear.out_features,
                node->params.linear.in_features}; count = product_of(d, 2); }
            break;
        default:
            break;
    }
    if (bias != NULL && node->kind != NIR_NODE_LINEAR) flags |= 0x01u;
    if (weight_i8 != NULL) flags |= 0x02u; /* encoding 1 = int8 */
    size_t name_len = strlen(node->name);
    writer_u8(writer, (uint8_t)node->kind);
    writer_u8(writer, flags);
    writer_u16(writer, (uint16_t)name_len);
    writer_put(writer, node->name, name_len);
    switch (node->kind) {
        case NIR_NODE_CONV2D: {
            const nir_conv2d_params_t *p = &node->params.conv2d;
            writer_u32(writer, (uint32_t)p->out_channels);
            writer_u32(writer, (uint32_t)p->in_channels);
            writer_u32(writer, (uint32_t)p->kernel_h);
            writer_u32(writer, (uint32_t)p->kernel_w);
            writer_i32(writer, p->stride_h);
            writer_i32(writer, p->stride_w);
            writer_i32(writer, p->padding_h);
            writer_i32(writer, p->padding_w);
            writer_i32(writer, p->dilation_h);
            writer_i32(writer, p->dilation_w);
            write_weight(writer, p->weight, p->weight_i8, p->weight_scale,
                p->weight_zero_point, count);
            write_bias(writer, p->bias, p->out_channels);
            break;
        }
        case NIR_NODE_CONV1D: {
            const nir_conv1d_params_t *p = &node->params.conv1d;
            writer_u32(writer, (uint32_t)p->out_channels);
            writer_u32(writer, (uint32_t)p->in_channels);
            writer_u32(writer, (uint32_t)p->kernel);
            writer_i32(writer, p->stride);
            writer_i32(writer, p->padding);
            writer_i32(writer, p->dilation);
            write_weight(writer, p->weight, p->weight_i8, p->weight_scale,
                p->weight_zero_point, count);
            write_bias(writer, p->bias, p->out_channels);
            break;
        }
        case NIR_NODE_AFFINE: {
            const nir_affine_params_t *p = &node->params.affine;
            writer_u32(writer, (uint32_t)p->out_features);
            writer_u32(writer, (uint32_t)p->in_features);
            write_weight(writer, p->weight, p->weight_i8, p->weight_scale,
                p->weight_zero_point, count);
            write_bias(writer, p->bias, p->out_features);
            break;
        }
        case NIR_NODE_LINEAR: {
            const nir_linear_params_t *p = &node->params.linear;
            writer_u32(writer, (uint32_t)p->out_features);
            writer_u32(writer, (uint32_t)p->in_features);
            write_weight(writer, p->weight, p->weight_i8, p->weight_scale,
                p->weight_zero_point, count);
            break;
        }
        case NIR_NODE_AVGPOOL2D:
        case NIR_NODE_SUMPOOL2D: {
            const nir_pool2d_params_t *p = &node->params.pool2d;
            writer_i32(writer, p->kernel_h);
            writer_i32(writer, p->kernel_w);
            writer_i32(writer, p->stride_h);
            writer_i32(writer, p->stride_w);
            writer_i32(writer, p->padding_h);
            writer_i32(writer, p->padding_w);
            break;
        }
        case NIR_NODE_LI:
            writer_f32(writer, node->params.li.tau);
            writer_f32(writer, node->params.li.r);
            writer_f32(writer, node->params.li.v_leak);
            break;
        case NIR_NODE_LIF:
            writer_f32(writer, node->params.lif.tau);
            writer_f32(writer, node->params.lif.r);
            writer_f32(writer, node->params.lif.v_leak);
            writer_f32(writer, node->params.lif.v_threshold);
            writer_f32(writer, node->params.lif.v_reset);
            writer_u8(writer, (uint8_t)node->params.lif.reset_mode);
            break;
        case NIR_NODE_IF:
            writer_f32(writer, node->params.if_.r);
            writer_f32(writer, node->params.if_.v_threshold);
            writer_f32(writer, node->params.if_.v_reset);
            break;
        case NIR_NODE_CUBALIF:
            writer_f32(writer, node->params.cuba.tau_syn);
            writer_f32(writer, node->params.cuba.tau_mem);
            writer_f32(writer, node->params.cuba.r);
            writer_f32(writer, node->params.cuba.v_leak);
            writer_f32(writer, node->params.cuba.v_threshold);
            writer_f32(writer, node->params.cuba.v_reset);
            writer_f32(writer, node->params.cuba.w_in);
            break;
        case NIR_NODE_THRESHOLD:
            writer_f32(writer, node->params.threshold.threshold);
            break;
        case NIR_NODE_SCALE:
            writer_f32(writer, node->params.scale.scale);
            break;
        default:
            break;
    }
}

int nir_graph_serialize_nirbin(
    const nir_graph_t *graph, unsigned char **out, size_t *out_size,
    char **error
) {
    if (error != NULL) *error = NULL;
    if (out == NULL || out_size == NULL) {
        set_error(error, "nirbin output arguments must not be null");
        return 0;
    }
    *out = NULL;
    *out_size = 0;
    if (graph == NULL) {
        set_error(error, "nirbin graph must not be null");
        return 0;
    }
    if (!validate_graph_for_write(graph, error)) return 0;
    writer_t writer;
    writer_init(&writer);
    unsigned char header[32];
    memset(header, 0, sizeof(header));
    memcpy(header, "NIRB", 4);
    header[4] = (unsigned char)(NIRBIN_VERSION & 0xFF);
    header[5] = (unsigned char)((NIRBIN_VERSION >> 8) & 0xFF);
    header[6] = 32;
    header[7] = 0;
    put_u32_le(header + 8, (uint32_t)graph->node_count);
    put_u32_le(header + 12, (uint32_t)graph->edge_count);
    writer_put(&writer, header, sizeof(header));
    for (size_t i = 0; i < graph->node_count; i++) {
        write_node(&writer, &graph->nodes[i]);
    }
    for (size_t e = 0; e < graph->edge_count; e++) {
        writer_u32(&writer, (uint32_t)graph->edges[e].source_index);
        writer_u32(&writer, (uint32_t)graph->edges[e].target_index);
    }
    if (writer.failed || writer.too_large ||
        writer.data == NULL || writer.size < 32) {
        free(writer.data);
        set_error(error, writer.too_large
            ? "nirbin graph exceeds the maximum file size"
            : "out of memory");
        return 0;
    }
    /* Patch header_crc (field at 24, zeroed for its own CRC), then
     * payload_crc over every preceding byte as finally written. */
    unsigned char header_for_crc[32];
    memcpy(header_for_crc, writer.data, 32);
    memset(header_for_crc + 24, 0, 4);
    uint32_t header_crc = (uint32_t)nirbin_crc32(header_for_crc, 32);
    put_u32_le(writer.data + 24, header_crc);
    uint32_t payload_crc = (uint32_t)nirbin_crc32(writer.data, writer.size);
    writer_u32(&writer, payload_crc);
    if (writer.failed || writer.too_large || writer.data == NULL) {
        free(writer.data);
        set_error(error, writer.too_large
            ? "nirbin graph exceeds the maximum file size"
            : "out of memory");
        return 0;
    }
    *out = writer.data;
    *out_size = writer.size;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Loader: bounds-checked little-endian cursor                        */
/* ------------------------------------------------------------------ */

typedef struct {
    const unsigned char *data;
    size_t size; /* readable region is [0, end) */
    size_t end;  /* excludes the trailing payload CRC */
    size_t pos;
    char **error;
} cursor_t;

static size_t cursor_remaining(const cursor_t *cursor) {
    return cursor->end - cursor->pos;
}

static int cursor_bytes(
    cursor_t *cursor, const unsigned char **out, size_t length
) {
    if (length > cursor_remaining(cursor)) {
        set_error(cursor->error, "nirbin data is truncated");
        return 0;
    }
    *out = cursor->data + cursor->pos;
    cursor->pos += length;
    return 1;
}

static int cursor_u8(cursor_t *cursor, uint8_t *value) {
    const unsigned char *bytes = NULL;
    if (!cursor_bytes(cursor, &bytes, 1)) return 0;
    *value = bytes[0];
    return 1;
}

static int cursor_u16(cursor_t *cursor, uint16_t *value) {
    const unsigned char *bytes = NULL;
    if (!cursor_bytes(cursor, &bytes, 2)) return 0;
    *value = (uint16_t)((uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8));
    return 1;
}

static int cursor_u32(cursor_t *cursor, uint32_t *value) {
    const unsigned char *bytes = NULL;
    if (!cursor_bytes(cursor, &bytes, 4)) return 0;
    *value = get_u32_le(bytes);
    return 1;
}

static int cursor_i32(cursor_t *cursor, int32_t *value) {
    uint32_t bits = 0;
    if (!cursor_u32(cursor, &bits)) return 0;
    memcpy(value, &bits, sizeof(*value));
    return 1;
}

static int cursor_f32(cursor_t *cursor, float *value) {
    uint32_t bits = 0;
    if (!cursor_u32(cursor, &bits)) return 0;
    memcpy(value, &bits, sizeof(*value));
    if (!isfinite(*value)) {
        set_error(cursor->error, "nirbin contains a non-finite float value");
        return 0;
    }
    return 1;
}

static void *alloc_count(size_t count, size_t element) {
    if (element != 0 && count > SIZE_MAX / element) return NULL;
    return malloc((count == 0 ? 1 : count) * element);
}

static int read_floats(
    cursor_t *cursor, uint64_t count, float **out, const char *what
) {
    *out = NULL;
    if (count > (uint64_t)cursor_remaining(cursor) / sizeof(float)) {
        set_error_arg(cursor->error, "nirbin ", what,
            " exceeds the remaining byte count");
        return 0;
    }
    float *values = (float *)alloc_count((size_t)count, sizeof(float));
    if (values == NULL) {
        set_error(cursor->error, "out of memory");
        return 0;
    }
    for (uint64_t i = 0; i < count; i++) {
        if (!cursor_f32(cursor, &values[i])) {
            free(values);
            return 0;
        }
    }
    *out = values;
    return 1;
}

/* Read a weight payload in its on-disk encoding. On success *out_float
 * always holds dequantized floats; encoded payloads also fill
 * out_i8, out_scale, out_zero_point (uint8 biased by -128). */
static int read_weight(
    cursor_t *cursor, uint64_t count, uint32_t encoding,
    float **out_float, int8_t **out_i8, float *out_scale,
    int32_t *out_zero_point, const char *what
) {
    *out_float = NULL;
    *out_i8 = NULL;
    *out_scale = 1.0f;
    *out_zero_point = 0;
    if (encoding == 0) {
        return read_floats(cursor, count, out_float, what);
    }
    if (count > (uint64_t)cursor_remaining(cursor)) {
        set_error_arg(cursor->error, "nirbin ", what,
            " exceeds the remaining byte count");
        return 0;
    }
    int8_t *payload = (int8_t *)alloc_count((size_t)count, sizeof(int8_t));
    float *values = (float *)alloc_count((size_t)count, sizeof(float));
    if (payload == NULL || values == NULL) {
        free(payload);
        free(values);
        set_error(cursor->error, "out of memory");
        return 0;
    }
    for (uint64_t i = 0; i < count; i++) {
        uint8_t byte = 0;
        if (!cursor_u8(cursor, &byte)) {
            free(payload);
            free(values);
            return 0;
        }
        if (encoding == 1) {
            int32_t q = byte < 128 ? (int32_t)byte : (int32_t)byte - 256;
            payload[i] = (int8_t)q;
        } else {
            payload[i] = (int8_t)((int32_t)byte - 128);
        }
    }
    float scale = 0.0f;
    int32_t zero_point = 0;
    if (!cursor_f32(cursor, &scale) || !cursor_i32(cursor, &zero_point)) {
        free(payload);
        free(values);
        if (cursor->error == NULL || *cursor->error == NULL) {
            set_error(cursor->error, "nirbin data is truncated");
        }
        return 0;
    }
    if (!(scale > 0.0f)) {
        free(payload);
        free(values);
        set_error(cursor->error,
            "nirbin quantization scale must be a positive finite number");
        return 0;
    }
    int32_t graph_zero_point = zero_point;
    if (encoding == 2) {
        if (zero_point < INT32_MIN + 128) {
            free(payload);
            free(values);
            set_error(cursor->error,
                "nirbin uint8 zero_point is out of range");
            return 0;
        }
        graph_zero_point = zero_point - 128;
    }
    for (uint64_t i = 0; i < count; i++) {
        double decoded = ((double)payload[i] - (double)graph_zero_point) *
                         (double)scale;
        values[i] = (float)decoded;
        if (!isfinite(values[i])) {
            free(payload);
            free(values);
            set_error(cursor->error,
                "nirbin dequantized weight is non-finite");
            return 0;
        }
    }
    *out_float = values;
    *out_i8 = payload;
    *out_scale = scale;
    *out_zero_point = graph_zero_point;
    return 1;
}

static int read_bias(
    cursor_t *cursor, uint64_t count, float **out, const char *what
) {
    return read_floats(cursor, count, out, what);
}

static int read_dim(cursor_t *cursor, size_t *dim) {
    uint32_t value = 0;
    if (!cursor_u32(cursor, &value)) return 0;
    if (value == 0 || value > NIRBIN_MAX_DIM) {
        set_error(cursor->error,
            "nirbin dimension is zero or exceeds the maximum dimension");
        return 0;
    }
    *dim = (size_t)value;
    return 1;
}

static int dims_product(
    cursor_t *cursor, const size_t *dims, size_t count, uint64_t *product,
    const char *what
) {
    uint64_t total = 1;
    for (size_t i = 0; i < count; i++) {
        if (!checked_product_u64(&total, (uint64_t)dims[i])) {
            set_error_arg(cursor->error, "nirbin ", what,
                " dimensions overflow");
            return 0;
        }
    }
    if (total > (uint64_t)SIZE_MAX / sizeof(float)) {
        set_error_arg(cursor->error, "nirbin ", what,
            " dimensions overflow");
        return 0;
    }
    *product = total;
    return 1;
}

static int read_positive_i32(
    cursor_t *cursor, int32_t *value, const char *what
) {
    if (!cursor_i32(cursor, value)) return 0;
    if (*value <= 0) {
        set_error_arg(cursor->error, "nirbin ", what,
            " must be positive");
        return 0;
    }
    return 1;
}

static int read_nonnegative_i32(
    cursor_t *cursor, int32_t *value, const char *what
) {
    if (!cursor_i32(cursor, value)) return 0;
    if (*value < 0) {
        set_error_arg(cursor->error, "nirbin ", what,
            " must be nonnegative");
        return 0;
    }
    return 1;
}

static int read_tau(cursor_t *cursor, float *value) {
    if (!cursor_f32(cursor, value)) return 0;
    if (*value <= 0.0f) {
        set_error(cursor->error, "nirbin tau must be positive");
        return 0;
    }
    return 1;
}

static int load_node_payload(
    cursor_t *cursor, nir_node_t *node, uint32_t encoding, int has_bias
) {
    uint64_t count = 0;
    switch (node->kind) {
        case NIR_NODE_CONV2D: {
            nir_conv2d_params_t *p = &node->params.conv2d;
            size_t dims[4];
            if (!read_dim(cursor, &dims[0]) || !read_dim(cursor, &dims[1]) ||
                !read_dim(cursor, &dims[2]) || !read_dim(cursor, &dims[3]) ||
                !dims_product(cursor, dims, 4, &count, "Conv2d weight")) {
                return 0;
            }
            p->out_channels = dims[0];
            p->in_channels = dims[1];
            p->kernel_h = dims[2];
            p->kernel_w = dims[3];
            int32_t stride_h = 0, stride_w = 0, pad_h = 0, pad_w = 0;
            int32_t dil_h = 0, dil_w = 0;
            if (!read_positive_i32(cursor, &stride_h, "Conv2d stride_h") ||
                !read_positive_i32(cursor, &stride_w, "Conv2d stride_w") ||
                !read_nonnegative_i32(cursor, &pad_h, "Conv2d padding_h") ||
                !read_nonnegative_i32(cursor, &pad_w, "Conv2d padding_w") ||
                !read_positive_i32(cursor, &dil_h, "Conv2d dilation_h") ||
                !read_positive_i32(cursor, &dil_w, "Conv2d dilation_w")) {
                return 0;
            }
            p->stride_h = stride_h;
            p->stride_w = stride_w;
            p->padding_h = pad_h;
            p->padding_w = pad_w;
            p->dilation_h = dil_h;
            p->dilation_w = dil_w;
            if (!read_weight(cursor, count, encoding, &p->weight,
                    &p->weight_i8, &p->weight_scale, &p->weight_zero_point,
                    "Conv2d weight")) {
                return 0;
            }
            if (has_bias &&
                !read_bias(cursor, dims[0], &p->bias, "Conv2d bias")) {
                return 0;
            }
            return 1;
        }
        case NIR_NODE_CONV1D: {
            nir_conv1d_params_t *p = &node->params.conv1d;
            size_t dims[3];
            if (!read_dim(cursor, &dims[0]) || !read_dim(cursor, &dims[1]) ||
                !read_dim(cursor, &dims[2]) ||
                !dims_product(cursor, dims, 3, &count, "Conv1d weight")) {
                return 0;
            }
            p->out_channels = dims[0];
            p->in_channels = dims[1];
            p->kernel = dims[2];
            int32_t stride = 0, padding = 0, dilation = 0;
            if (!read_positive_i32(cursor, &stride, "Conv1d stride") ||
                !read_nonnegative_i32(cursor, &padding, "Conv1d padding") ||
                !read_positive_i32(cursor, &dilation, "Conv1d dilation")) {
                return 0;
            }
            p->stride = stride;
            p->padding = padding;
            p->dilation = dilation;
            if (!read_weight(cursor, count, encoding, &p->weight,
                    &p->weight_i8, &p->weight_scale, &p->weight_zero_point,
                    "Conv1d weight")) {
                return 0;
            }
            if (has_bias &&
                !read_bias(cursor, dims[0], &p->bias, "Conv1d bias")) {
                return 0;
            }
            return 1;
        }
        case NIR_NODE_AFFINE: {
            nir_affine_params_t *p = &node->params.affine;
            size_t dims[2];
            if (!read_dim(cursor, &dims[0]) || !read_dim(cursor, &dims[1]) ||
                !dims_product(cursor, dims, 2, &count, "Affine weight")) {
                return 0;
            }
            p->out_features = dims[0];
            p->in_features = dims[1];
            if (!read_weight(cursor, count, encoding, &p->weight,
                    &p->weight_i8, &p->weight_scale, &p->weight_zero_point,
                    "Affine weight")) {
                return 0;
            }
            return read_bias(cursor, dims[0], &p->bias, "Affine bias");
        }
        case NIR_NODE_LINEAR: {
            nir_linear_params_t *p = &node->params.linear;
            size_t dims[2];
            if (!read_dim(cursor, &dims[0]) || !read_dim(cursor, &dims[1]) ||
                !dims_product(cursor, dims, 2, &count, "Linear weight")) {
                return 0;
            }
            p->out_features = dims[0];
            p->in_features = dims[1];
            return read_weight(cursor, count, encoding, &p->weight,
                &p->weight_i8, &p->weight_scale, &p->weight_zero_point,
                "Linear weight");
        }
        case NIR_NODE_AVGPOOL2D:
        case NIR_NODE_SUMPOOL2D: {
            nir_pool2d_params_t *p = &node->params.pool2d;
            int32_t kernel_h = 0, kernel_w = 0;
            if (!read_positive_i32(cursor, &kernel_h, "Pool2d kernel_h") ||
                !read_positive_i32(cursor, &kernel_w, "Pool2d kernel_w")) {
                return 0;
            }
            if ((uint32_t)kernel_h > NIRBIN_MAX_DIM ||
                (uint32_t)kernel_w > NIRBIN_MAX_DIM) {
                set_error(cursor->error,
                    "nirbin Pool2d kernel dimension exceeds the maximum dimension");
                return 0;
            }
            p->kernel_h = kernel_h;
            p->kernel_w = kernel_w;
            if (!read_positive_i32(cursor, &p->stride_h, "Pool2d stride_h") ||
                !read_positive_i32(cursor, &p->stride_w, "Pool2d stride_w") ||
                !read_nonnegative_i32(cursor, &p->padding_h,
                    "Pool2d padding_h") ||
                !read_nonnegative_i32(cursor, &p->padding_w,
                    "Pool2d padding_w")) {
                return 0;
            }
            return 1;
        }
        case NIR_NODE_LI:
            return read_tau(cursor, &node->params.li.tau) &&
                   cursor_f32(cursor, &node->params.li.r) &&
                   cursor_f32(cursor, &node->params.li.v_leak);
        case NIR_NODE_LIF: {
            nir_lif_params_t *p = &node->params.lif;
            uint8_t reset_mode = 0;
            if (!read_tau(cursor, &p->tau) ||
                !cursor_f32(cursor, &p->r) ||
                !cursor_f32(cursor, &p->v_leak) ||
                !cursor_f32(cursor, &p->v_threshold) ||
                !cursor_f32(cursor, &p->v_reset) ||
                !cursor_u8(cursor, &reset_mode)) {
                return 0;
            }
            if (reset_mode > 1) {
                set_error(cursor->error, "nirbin LIF reset_mode is unknown");
                return 0;
            }
            p->reset_mode = (nir_lif_reset_mode_t)reset_mode;
            return 1;
        }
        case NIR_NODE_IF:
            return cursor_f32(cursor, &node->params.if_.r) &&
                   cursor_f32(cursor, &node->params.if_.v_threshold) &&
                   cursor_f32(cursor, &node->params.if_.v_reset);
        case NIR_NODE_CUBALIF:
            return read_tau(cursor, &node->params.cuba.tau_syn) &&
                   read_tau(cursor, &node->params.cuba.tau_mem) &&
                   cursor_f32(cursor, &node->params.cuba.r) &&
                   cursor_f32(cursor, &node->params.cuba.v_leak) &&
                   cursor_f32(cursor, &node->params.cuba.v_threshold) &&
                   cursor_f32(cursor, &node->params.cuba.v_reset) &&
                   cursor_f32(cursor, &node->params.cuba.w_in);
        case NIR_NODE_THRESHOLD:
            return cursor_f32(cursor, &node->params.threshold.threshold);
        case NIR_NODE_SCALE:
            return cursor_f32(cursor, &node->params.scale.scale);
        default:
            return 1; /* Input/Output/Flatten/Delay/ReLU: empty payload */
    }
}

/* Kahn topological check ignoring edges whose target is a Delay,
 * matching compute_order() in src/runtime.c. */
static int check_acyclic(const nir_graph_t *graph, char **error) {
    size_t n = graph->node_count;
    size_t *pending = (size_t *)calloc(n == 0 ? 1 : n, sizeof(size_t));
    size_t *queue = (size_t *)malloc((n == 0 ? 1 : n) * sizeof(size_t));
    if (pending == NULL || queue == NULL) {
        free(pending);
        free(queue);
        set_error(error, "out of memory");
        return 0;
    }
    for (size_t e = 0; e < graph->edge_count; e++) {
        size_t target = graph->edges[e].target_index;
        if (graph->nodes[target].kind != NIR_NODE_DELAY) pending[target]++;
    }
    size_t head = 0, tail = 0, filled = 0;
    for (size_t i = 0; i < n; i++) {
        if (pending[i] == 0) queue[tail++] = i;
    }
    while (head < tail) {
        size_t node = queue[head++];
        filled++;
        for (size_t e = 0; e < graph->edge_count; e++) {
            if (graph->edges[e].source_index != node) continue;
            size_t child = graph->edges[e].target_index;
            if (graph->nodes[child].kind == NIR_NODE_DELAY) continue;
            if (--pending[child] == 0) queue[tail++] = child;
        }
    }
    free(pending);
    free(queue);
    if (filled != n) {
        set_error(error, "NIR graph cycle is not broken by a Delay node");
        return 0;
    }
    return 1;
}

int nir_graph_load_nirbin(
    const unsigned char *data, size_t size, nir_graph_t *out, char **error
) {
    if (error != NULL) *error = NULL;
    if (out == NULL) {
        set_error(error, "nirbin graph output must not be null");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    if (data == NULL) {
        set_error(error, "nirbin data must not be null");
        return 0;
    }
    if (size < 32) {
        set_error(error, "nirbin data is truncated");
        return 0;
    }
    if (size > (size_t)NIRBIN_MAX_FILE_BYTES) {
        set_error(error, "nirbin data exceeds the maximum file size");
        return 0;
    }
    uint16_t version = (uint16_t)((uint16_t)data[4] |
                                  ((uint16_t)data[5] << 8));
    uint16_t header_size = (uint16_t)((uint16_t)data[6] |
                                      ((uint16_t)data[7] << 8));
    uint32_t node_count = get_u32_le(data + 8);
    uint32_t edge_count = get_u32_le(data + 12);
    uint32_t flags = get_u32_le(data + 16);
    uint32_t reserved20 = get_u32_le(data + 20);
    uint32_t header_crc_stored = get_u32_le(data + 24);
    uint32_t reserved28 = get_u32_le(data + 28);
    if (memcmp(data, "NIRB", 4) != 0) {
        set_error(error, "nirbin bad magic");
        return 0;
    }
    if (version != NIRBIN_VERSION) {
        set_error(error, "nirbin unsupported version");
        return 0;
    }
    if (header_size != 32) {
        set_error(error, "nirbin unsupported header size");
        return 0;
    }
    if (flags != 0 || reserved20 != 0 || reserved28 != 0) {
        set_error(error, "nirbin header flags and reserved fields must be zero");
        return 0;
    }
    unsigned char header_for_crc[32];
    memcpy(header_for_crc, data, 32);
    memset(header_for_crc + 24, 0, 4);
    if ((uint32_t)nirbin_crc32(header_for_crc, 32) != header_crc_stored) {
        set_error(error, "nirbin header CRC mismatch");
        return 0;
    }
    if (size < 36) {
        set_error(error, "nirbin data is truncated");
        return 0;
    }
    uint32_t payload_crc_stored = get_u32_le(data + size - 4);
    if ((uint32_t)nirbin_crc32(data, size - 4) != payload_crc_stored) {
        set_error(error, "nirbin payload CRC mismatch");
        return 0;
    }
    if (node_count == 0) {
        set_error(error, "nirbin graph must contain at least one node");
        return 0;
    }
    if (node_count > NIRBIN_MAX_NODES) {
        set_error(error, "nirbin node count exceeds the maximum node count");
        return 0;
    }
    if (edge_count > NIRBIN_MAX_EDGES) {
        set_error(error, "nirbin edge count exceeds the maximum edge count");
        return 0;
    }
    /* Each node needs at least 4 record bytes and each edge 8 bytes;
     * catch counts the remaining bytes cannot possibly hold. */
    size_t payload_bytes = size - 4;
    if ((uint64_t)node_count * 4u + (uint64_t)edge_count * 8u >
        (uint64_t)(payload_bytes - 32)) {
        set_error(error, "nirbin counts exceed the remaining byte count");
        return 0;
    }
    out->nodes = (nir_node_t *)calloc(node_count, sizeof(nir_node_t));
    if (out->nodes == NULL) {
        set_error(error, "out of memory");
        return 0;
    }
    out->node_count = node_count;
    cursor_t cursor;
    cursor.data = data;
    cursor.size = size;
    cursor.end = payload_bytes;
    cursor.pos = 32;
    cursor.error = error;
    size_t input_count = 0;
    size_t output_count = 0;
    for (size_t i = 0; i < node_count; i++) {
        nir_node_t *node = &out->nodes[i];
        uint8_t kind_byte = 0, node_flags = 0;
        uint16_t name_len = 0;
        if (!cursor_u8(&cursor, &kind_byte) ||
            !cursor_u8(&cursor, &node_flags) ||
            !cursor_u16(&cursor, &name_len)) {
            nir_graph_free(out);
            return 0;
        }
        if (kind_byte > NIR_NODE_RELU) {
            set_error(error, "nirbin node kind is unknown");
            nir_graph_free(out);
            return 0;
        }
        if ((node_flags & 0xF8u) != 0) {
            set_error(error, "nirbin node flags contain reserved bits");
            nir_graph_free(out);
            return 0;
        }
        int has_bias = (node_flags & 0x01u) != 0;
        uint32_t encoding = (uint32_t)((node_flags >> 1) & 0x03u);
        node->kind = (nir_node_kind_t)kind_byte;
        if (encoding > 2) {
            set_error(error, "nirbin weight encoding is unknown");
            nir_graph_free(out);
            return 0;
        }
        if (!is_weighted_kind(node->kind) && encoding != 0) {
            set_error(error,
                "nirbin weight encoding is only valid for weighted nodes");
            nir_graph_free(out);
            return 0;
        }
        if (!is_weighted_kind(node->kind) && has_bias) {
            set_error(error, "nirbin has_bias is only valid for weighted nodes");
            nir_graph_free(out);
            return 0;
        }
        if (node->kind == NIR_NODE_LINEAR && has_bias) {
            set_error(error, "nirbin Linear node must not have a bias");
            nir_graph_free(out);
            return 0;
        }
        if (node->kind == NIR_NODE_AFFINE && !has_bias) {
            set_error(error, "nirbin Affine node is missing its required bias");
            nir_graph_free(out);
            return 0;
        }
        if (name_len == 0 || name_len > NIRBIN_MAX_NAME) {
            set_error(error, "nirbin node name is empty or too long");
            nir_graph_free(out);
            return 0;
        }
        const unsigned char *name_bytes = NULL;
        if (!cursor_bytes(&cursor, &name_bytes, name_len)) {
            nir_graph_free(out);
            return 0;
        }
        int has_nul = 0;
        for (size_t k = 0; k < name_len; k++) {
            if (name_bytes[k] == 0) has_nul = 1;
        }
        if (has_nul) {
            set_error(error, "nirbin node name contains a NUL byte");
            nir_graph_free(out);
            return 0;
        }
        node->name = (char *)malloc((size_t)name_len + 1);
        if (node->name == NULL) {
            set_error(error, "out of memory");
            nir_graph_free(out);
            return 0;
        }
        memcpy(node->name, name_bytes, name_len);
        node->name[name_len] = '\0';
        for (size_t previous = 0; previous < i; previous++) {
            if (strcmp(out->nodes[previous].name, node->name) == 0) {
                set_error_arg(error, "duplicate node name: ", node->name, "");
                nir_graph_free(out);
                return 0;
            }
        }
        if (node->kind == NIR_NODE_INPUT) {
            out->input_index = i;
            input_count++;
        } else if (node->kind == NIR_NODE_OUTPUT) {
            out->output_index = i;
            output_count++;
        }
        if (!load_node_payload(&cursor, node, encoding, has_bias)) {
            if (error != NULL && *error == NULL) {
                set_error(error, "nirbin node payload is invalid");
            }
            nir_graph_free(out);
            return 0;
        }
    }
    if (input_count == 0) {
        set_error(error, "graph has no Input node; exactly one is required");
        nir_graph_free(out);
        return 0;
    }
    if (input_count > 1) {
        set_error(error,
            "graph has multiple Input nodes; exactly one is required");
        nir_graph_free(out);
        return 0;
    }
    if (output_count == 0) {
        set_error(error, "graph has no Output node; exactly one is required");
        nir_graph_free(out);
        return 0;
    }
    if (output_count > 1) {
        set_error(error,
            "graph has multiple Output nodes; exactly one is required");
        nir_graph_free(out);
        return 0;
    }
    out->edges = (nir_edge_t *)alloc_count(edge_count, sizeof(nir_edge_t));
    if (out->edges == NULL) {
        set_error(error, "out of memory");
        nir_graph_free(out);
        return 0;
    }
    memset(out->edges, 0, (edge_count == 0 ? 1 : edge_count) *
        sizeof(nir_edge_t));
    out->edge_count = edge_count;
    for (size_t e = 0; e < edge_count; e++) {
        uint32_t source = 0, target = 0;
        if (!cursor_u32(&cursor, &source) ||
            !cursor_u32(&cursor, &target)) {
            nir_graph_free(out);
            return 0;
        }
        if (source >= node_count || target >= node_count) {
            set_error(error, "nirbin edge index is out of range");
            nir_graph_free(out);
            return 0;
        }
        out->edges[e].source_index = source;
        out->edges[e].target_index = target;
    }
    if (cursor.pos != cursor.end) {
        set_error(error, "nirbin data has trailing bytes");
        nir_graph_free(out);
        return 0;
    }
    if (!check_acyclic(out, error)) {
        nir_graph_free(out);
        return 0;
    }
    return 1;
}

int nir_graph_load_nirbin_file(
    const char *path, nir_graph_t *out, char **error
) {
    if (error != NULL) *error = NULL;
    if (out == NULL) {
        set_error(error, "nirbin graph output must not be null");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    if (path == NULL) {
        set_error(error, "nirbin file path must not be null");
        return 0;
    }
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        set_error_arg(error, "cannot open nirbin file: ", path, "");
        return 0;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        set_error_arg(error, "cannot read nirbin file: ", path, "");
        return 0;
    }
    long length = ftell(file);
    if (length < 0) {
        fclose(file);
        set_error_arg(error, "cannot read nirbin file: ", path, "");
        return 0;
    }
    if ((uint64_t)length > (uint64_t)NIRBIN_MAX_FILE_BYTES) {
        fclose(file);
        set_error(error, "nirbin file exceeds the maximum file size");
        return 0;
    }
    if (fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        set_error_arg(error, "cannot read nirbin file: ", path, "");
        return 0;
    }
    size_t size = (size_t)length;
    unsigned char *buffer =
        (unsigned char *)malloc(size == 0 ? 1 : size);
    if (buffer == NULL) {
        fclose(file);
        set_error(error, "out of memory");
        return 0;
    }
    if (size != 0 && fread(buffer, 1, size, file) != size) {
        free(buffer);
        fclose(file);
        set_error_arg(error, "cannot read nirbin file: ", path, "");
        return 0;
    }
    fclose(file);
    int ok = nir_graph_load_nirbin(buffer, size, out, error);
    free(buffer);
    return ok;
}

int nir_graph_save_nirbin(
    const nir_graph_t *graph, const char *path, char **error
) {
    if (error != NULL) *error = NULL;
    if (path == NULL) {
        set_error(error, "nirbin file path must not be null");
        return 0;
    }
    unsigned char *buffer = NULL;
    size_t size = 0;
    if (!nir_graph_serialize_nirbin(graph, &buffer, &size, error)) {
        return 0;
    }
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        nirbin_free_buffer(buffer);
        set_error_arg(error, "cannot open nirbin file for writing: ", path, "");
        return 0;
    }
    if (fwrite(buffer, 1, size, file) != size) {
        fclose(file);
        remove(path);
        nirbin_free_buffer(buffer);
        set_error(error, "failed to write nirbin file");
        return 0;
    }
    if (fclose(file) != 0) {
        remove(path);
        nirbin_free_buffer(buffer);
        set_error(error, "failed to close nirbin file");
        return 0;
    }
    nirbin_free_buffer(buffer);
    return 1;
}




