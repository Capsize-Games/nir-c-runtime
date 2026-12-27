#include "nir_c_runtime/graph.h"
#include "nir_c_runtime/json.h"
#include "nir_c_runtime/nirbin.h"
#include "test_util.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void put_u16_le(unsigned char *dst, uint16_t value) {
    dst[0] = (unsigned char)(value & 0xFFu);
    dst[1] = (unsigned char)((value >> 8) & 0xFFu);
}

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

/* Recompute both CRCs so a mutation is the only thing wrong. */
static void fix_crcs(unsigned char *buffer, size_t size) {
    memset(buffer + 24, 0, 4);
    put_u32_le(buffer + 24, nirbin_crc32(buffer, 32));
    put_u32_le(buffer + size - 4, nirbin_crc32(buffer, size - 4));
}

static unsigned char *dup_bytes(
    const unsigned char *data, size_t size
) {
    unsigned char *copy = (unsigned char *)malloc(size == 0 ? 1 : size);
    CHECK(copy != NULL);
    memcpy(copy, data, size);
    return copy;
}

static size_t find_bytes(
    const unsigned char *data, size_t size, const unsigned char *pattern,
    size_t length
) {
    if (length > size) return (size_t)-1;
    for (size_t i = 0; i + length <= size; i++) {
        if (memcmp(data + i, pattern, length) == 0) return i;
    }
    return (size_t)-1;
}

static nir_graph_t load_json_graph(const char *text) {
    char *error = NULL;
    json_value_t *json = json_parse(text, &error);
    CHECK(json != NULL);
    nir_graph_t graph;
    CHECK(nir_graph_load(json, &graph, &error));
    json_free(json);
    return graph;
}

static unsigned char *serialize_checked(
    const nir_graph_t *graph, size_t *size_out
) {
    char *error = NULL;
    unsigned char *buffer = NULL;
    size_t size = 0;
    CHECK(nir_graph_serialize_nirbin(graph, &buffer, &size, &error));
    CHECK(error == NULL);
    CHECK(buffer != NULL && size >= 36);
    *size_out = size;
    return buffer;
}

static void expect_reject(const unsigned char *data, size_t size) {
    char *error = NULL;
    nir_graph_t graph;
    CHECK(nir_graph_load_nirbin(data, size, &graph, &error) == 0);
    CHECK(error != NULL);
    free(error);
    CHECK(graph.nodes == NULL && graph.edges == NULL);
    CHECK(graph.node_count == 0 && graph.edge_count == 0);
    CHECK(graph.input_index == 0 && graph.output_index == 0);
}

static const char *ALL_KINDS_JSON =
    "{\"nodes\":["
    "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
    "{\"name\":\"conv2\",\"kind\":\"Conv2d\",\"params\":{"
    "\"weight\":{\"data\":[[[[-2]]]],\"dtype\":\"int8\","
    "\"scale\":0.5,\"zero_point\":0},"
    "\"bias\":[0.25],\"stride\":[1,1],\"padding\":[0,0],"
    "\"dilation\":[1,1]}},"
    "{\"name\":\"conv1\",\"kind\":\"Conv1d\",\"params\":{"
    "\"weight\":[[[0.5,-1.5]]],\"bias\":[2.0],"
    "\"stride\":1,\"padding\":0,\"dilation\":1}},"
    "{\"name\":\"avg\",\"kind\":\"AvgPool2d\",\"params\":{"
    "\"kernel_size\":[2,2],\"stride\":[2,2],\"padding\":[0,0]}},"
    "{\"name\":\"sump\",\"kind\":\"SumPool2d\",\"params\":{"
    "\"kernel_size\":[1,1],\"stride\":[1,1],\"padding\":[0,0]}},"
    "{\"name\":\"flatten\",\"kind\":\"Flatten\",\"params\":{}},"
    "{\"name\":\"affine\",\"kind\":\"Affine\",\"params\":{"
    "\"weight\":{\"data\":[[-2,2]],\"dtype\":\"int8\","
    "\"scale\":0.5,\"zero_point\":0},\"bias\":[1.0]}},"
    "{\"name\":\"linear\",\"kind\":\"Linear\",\"params\":{"
    "\"weight\":[[0.25,-0.75],[1.5,2.5]]}},"
    "{\"name\":\"li\",\"kind\":\"LI\",\"params\":{"
    "\"tau\":2.0,\"r\":0.5,\"v_leak\":0.25}},"
    "{\"name\":\"lif\",\"kind\":\"LIF\",\"params\":{"
    "\"tau\":1.5,\"r\":0.75,\"v_leak\":0.25,\"v_threshold\":1.0,"
    "\"v_reset\":0.0,\"reset_mode\":\"subtractive\"}},"
    "{\"name\":\"ifn\",\"kind\":\"IF\",\"params\":{"
    "\"r\":1.25,\"v_threshold\":0.5,\"v_reset\":0.25}},"
    "{\"name\":\"cuba\",\"kind\":\"CubaLIF\",\"params\":{"
    "\"tau_syn\":0.5,\"tau_mem\":2.5,\"r\":1.0,\"v_leak\":0.25,"
    "\"v_threshold\":1.0,\"v_reset\":0.0,\"w_in\":0.75}},"
    "{\"name\":\"threshold\",\"kind\":\"Threshold\",\"params\":{"
    "\"threshold\":0.5}},"
    "{\"name\":\"scale\",\"kind\":\"Scale\",\"params\":{\"scale\":2.5}},"
    "{\"name\":\"relu\",\"kind\":\"ReLU\",\"params\":{}},"
    "{\"name\":\"delay\",\"kind\":\"Delay\",\"params\":{}},"
    "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
    "\"edges\":["
    "{\"source\":\"input\",\"target\":\"conv2\"},"
    "{\"source\":\"conv2\",\"target\":\"conv1\"},"
    "{\"source\":\"conv1\",\"target\":\"avg\"},"
    "{\"source\":\"avg\",\"target\":\"sump\"},"
    "{\"source\":\"sump\",\"target\":\"flatten\"},"
    "{\"source\":\"flatten\",\"target\":\"affine\"},"
    "{\"source\":\"affine\",\"target\":\"linear\"},"
    "{\"source\":\"linear\",\"target\":\"li\"},"
    "{\"source\":\"li\",\"target\":\"lif\"},"
    "{\"source\":\"lif\",\"target\":\"ifn\"},"
    "{\"source\":\"ifn\",\"target\":\"cuba\"},"
    "{\"source\":\"cuba\",\"target\":\"threshold\"},"
    "{\"source\":\"threshold\",\"target\":\"scale\"},"
    "{\"source\":\"scale\",\"target\":\"relu\"},"
    "{\"source\":\"relu\",\"target\":\"delay\"},"
    "{\"source\":\"delay\",\"target\":\"output\"},"
    "{\"source\":\"output\",\"target\":\"delay\"}]}";

static const char *SMALL_AFFINE_JSON =
    "{\"nodes\":["
    "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
    "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{"
    "\"weight\":[[1.0]],\"bias\":[2.0]}},"
    "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
    "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
    "{\"source\":\"fc\",\"target\":\"output\"}]}";

static const char *INT8_AFFINE_JSON =
    "{\"nodes\":["
    "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
    "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{"
    "\"weight\":{\"data\":[[2,-2]],\"dtype\":\"int8\","
    "\"scale\":0.5,\"zero_point\":0},\"bias\":[0.25]}},"
    "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
    "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
    "{\"source\":\"fc\",\"target\":\"output\"}]}";

static void check_floats_equal(
    const float *a, const float *b, size_t count
) {
    if (a == NULL || b == NULL) {
        CHECK(a == NULL && b == NULL);
        return;
    }
    CHECK(memcmp(a, b, count * sizeof(float)) == 0);
}

static void check_i8_equal(
    const int8_t *a, const int8_t *b, size_t count
) {
    if (a == NULL || b == NULL) {
        CHECK(a == NULL && b == NULL);
        return;
    }
    CHECK(memcmp(a, b, count * sizeof(int8_t)) == 0);
}

static void compare_node(const nir_node_t *a, const nir_node_t *b) {
    CHECK(strcmp(a->name, b->name) == 0);
    CHECK(a->kind == b->kind);
    switch (a->kind) {
        case NIR_NODE_CONV2D: {
            const nir_conv2d_params_t *pa = &a->params.conv2d;
            const nir_conv2d_params_t *pb = &b->params.conv2d;
            CHECK(pa->out_channels == pb->out_channels);
            CHECK(pa->in_channels == pb->in_channels);
            CHECK(pa->kernel_h == pb->kernel_h);
            CHECK(pa->kernel_w == pb->kernel_w);
            CHECK(pa->stride_h == pb->stride_h);
            CHECK(pa->stride_w == pb->stride_w);
            CHECK(pa->padding_h == pb->padding_h);
            CHECK(pa->padding_w == pb->padding_w);
            CHECK(pa->dilation_h == pb->dilation_h);
            CHECK(pa->dilation_w == pb->dilation_w);
            size_t count = pa->out_channels * pa->in_channels *
                           pa->kernel_h * pa->kernel_w;
            check_floats_equal(pa->weight, pb->weight, count);
            check_floats_equal(pa->bias, pb->bias, pa->out_channels);
            check_i8_equal(pa->weight_i8, pb->weight_i8, count);
            CHECK(pa->weight_scale == pb->weight_scale);
            CHECK(pa->weight_zero_point == pb->weight_zero_point);
            break;
        }
        case NIR_NODE_CONV1D: {
            const nir_conv1d_params_t *pa = &a->params.conv1d;
            const nir_conv1d_params_t *pb = &b->params.conv1d;
            CHECK(pa->out_channels == pb->out_channels);
            CHECK(pa->in_channels == pb->in_channels);
            CHECK(pa->kernel == pb->kernel);
            CHECK(pa->stride == pb->stride);
            CHECK(pa->padding == pb->padding);
            CHECK(pa->dilation == pb->dilation);
            size_t count = pa->out_channels * pa->in_channels * pa->kernel;
            check_floats_equal(pa->weight, pb->weight, count);
            check_floats_equal(pa->bias, pb->bias, pa->out_channels);
            check_i8_equal(pa->weight_i8, pb->weight_i8, count);
            CHECK(pa->weight_scale == pb->weight_scale);
            CHECK(pa->weight_zero_point == pb->weight_zero_point);
            break;
        }
        case NIR_NODE_AFFINE: {
            const nir_affine_params_t *pa = &a->params.affine;
            const nir_affine_params_t *pb = &b->params.affine;
            CHECK(pa->out_features == pb->out_features);
            CHECK(pa->in_features == pb->in_features);
            size_t count = pa->out_features * pa->in_features;
            check_floats_equal(pa->weight, pb->weight, count);
            check_floats_equal(pa->bias, pb->bias, pa->out_features);
            check_i8_equal(pa->weight_i8, pb->weight_i8, count);
            CHECK(pa->weight_scale == pb->weight_scale);
            CHECK(pa->weight_zero_point == pb->weight_zero_point);
            break;
        }
        case NIR_NODE_LINEAR: {
            const nir_linear_params_t *pa = &a->params.linear;
            const nir_linear_params_t *pb = &b->params.linear;
            CHECK(pa->out_features == pb->out_features);
            CHECK(pa->in_features == pb->in_features);
            size_t count = pa->out_features * pa->in_features;
            check_floats_equal(pa->weight, pb->weight, count);
            check_i8_equal(pa->weight_i8, pb->weight_i8, count);
            CHECK(pa->weight_scale == pb->weight_scale);
            CHECK(pa->weight_zero_point == pb->weight_zero_point);
            break;
        }
        case NIR_NODE_AVGPOOL2D:
        case NIR_NODE_SUMPOOL2D: {
            const nir_pool2d_params_t *pa = &a->params.pool2d;
            const nir_pool2d_params_t *pb = &b->params.pool2d;
            CHECK(pa->kernel_h == pb->kernel_h);
            CHECK(pa->kernel_w == pb->kernel_w);
            CHECK(pa->stride_h == pb->stride_h);
            CHECK(pa->stride_w == pb->stride_w);
            CHECK(pa->padding_h == pb->padding_h);
            CHECK(pa->padding_w == pb->padding_w);
            break;
        }
        case NIR_NODE_LI:
            CHECK(a->params.li.tau == b->params.li.tau);
            CHECK(a->params.li.r == b->params.li.r);
            CHECK(a->params.li.v_leak == b->params.li.v_leak);
            break;
        case NIR_NODE_LIF:
            CHECK(a->params.lif.tau == b->params.lif.tau);
            CHECK(a->params.lif.r == b->params.lif.r);
            CHECK(a->params.lif.v_leak == b->params.lif.v_leak);
            CHECK(a->params.lif.v_threshold == b->params.lif.v_threshold);
            CHECK(a->params.lif.v_reset == b->params.lif.v_reset);
            CHECK(a->params.lif.reset_mode == b->params.lif.reset_mode);
            break;
        case NIR_NODE_IF:
            CHECK(a->params.if_.r == b->params.if_.r);
            CHECK(a->params.if_.v_threshold == b->params.if_.v_threshold);
            CHECK(a->params.if_.v_reset == b->params.if_.v_reset);
            break;
        case NIR_NODE_CUBALIF:
            CHECK(a->params.cuba.tau_syn == b->params.cuba.tau_syn);
            CHECK(a->params.cuba.tau_mem == b->params.cuba.tau_mem);
            CHECK(a->params.cuba.r == b->params.cuba.r);
            CHECK(a->params.cuba.v_leak == b->params.cuba.v_leak);
            CHECK(a->params.cuba.v_threshold ==
                  b->params.cuba.v_threshold);
            CHECK(a->params.cuba.v_reset == b->params.cuba.v_reset);
            CHECK(a->params.cuba.w_in == b->params.cuba.w_in);
            break;
        case NIR_NODE_THRESHOLD:
            CHECK(a->params.threshold.threshold ==
                  b->params.threshold.threshold);
            break;
        case NIR_NODE_SCALE:
            CHECK(a->params.scale.scale == b->params.scale.scale);
            break;
        default:
            break;
    }
}

static void compare_graphs(const nir_graph_t *a, const nir_graph_t *b) {
    CHECK(a->node_count == b->node_count);
    CHECK(a->edge_count == b->edge_count);
    CHECK(a->input_index == b->input_index);
    CHECK(a->output_index == b->output_index);
    for (size_t i = 0; i < a->node_count; i++) {
        compare_node(&a->nodes[i], &b->nodes[i]);
    }
    for (size_t e = 0; e < a->edge_count; e++) {
        CHECK(a->edges[e].source_index == b->edges[e].source_index);
        CHECK(a->edges[e].target_index == b->edges[e].target_index);
    }
}

static void test_crc_known_values(void) {
    CHECK(nirbin_crc32((const unsigned char *)"", 0) == 0u);
    CHECK(nirbin_crc32((const unsigned char *)"123456789", 9) ==
          0xCBF43926u);
}

static void test_round_trip_all_kinds(void) {
    nir_graph_t graph = load_json_graph(ALL_KINDS_JSON);
    CHECK(graph.node_count == 17);
    size_t size = 0;
    unsigned char *buffer = serialize_checked(&graph, &size);
    char *error = NULL;
    nir_graph_t loaded;
    CHECK(nir_graph_load_nirbin(buffer, size, &loaded, &error));
    CHECK(error == NULL);
    compare_graphs(&graph, &loaded);
    /* Spot-check the int8 envelopes survived as envelopes. */
    CHECK(loaded.nodes[1].params.conv2d.weight_i8 != NULL);
    CHECK(loaded.nodes[1].params.conv2d.weight_i8[0] == -2);
    CHECK(loaded.nodes[1].params.conv2d.weight_scale == 0.5f);
    CHECK(loaded.nodes[6].params.affine.weight_i8 != NULL);
    CHECK(loaded.nodes[6].params.affine.weight_i8[0] == -2);
    CHECK(loaded.nodes[6].params.affine.weight_i8[1] == 2);
    CHECK(loaded.nodes[7].params.linear.weight_i8 == NULL);
    nir_graph_free(&loaded);
    nirbin_free_buffer(buffer);
    nir_graph_free(&graph);
}

static void test_file_round_trip(void) {
    nir_graph_t graph = load_json_graph(SMALL_AFFINE_JSON);
    char path[1024];
    int written = snprintf(path, sizeof(path),
        "%s/nir_c_runtime_nirbin_test.bin", test_temp_dir());
    CHECK(written > 0 && (size_t)written < sizeof(path));
    remove(path);
    char *error = NULL;
    CHECK(nir_graph_save_nirbin(&graph, path, &error));
    CHECK(error == NULL);
    nir_graph_t loaded;
    CHECK(nir_graph_load_nirbin_file(path, &loaded, &error));
    CHECK(error == NULL);
    compare_graphs(&graph, &loaded);
    nir_graph_free(&loaded);
    CHECK(remove(path) == 0);
    /* Missing file: clean error, zeroed graph. */
    nir_graph_t missing;
    CHECK(nir_graph_load_nirbin_file(path, &missing, &error) == 0);
    CHECK(error != NULL);
    free(error);
    CHECK(missing.nodes == NULL && missing.node_count == 0);
    nir_graph_free(&graph);
}

static void test_uint8_disk_encoding(void) {
    nir_graph_t graph = load_json_graph(INT8_AFFINE_JSON);
    size_t size = 0;
    unsigned char *buffer = serialize_checked(&graph, &size);
    /* Affine record: header 32 + input record 9 = 41; flags at 42,
     * name at 45..46, dims at 47..54, weight bytes at 55..56,
     * scale at 57..60, zero_point at 61..64. */
    CHECK(buffer[42] == 3); /* has_bias | int8 encoding */
    CHECK(buffer[55] == 2 && buffer[56] == 254);
    CHECK(get_u32_le(buffer + 61) == 0);
    buffer[42] = 5; /* has_bias | uint8 encoding */
    buffer[55] = 130;
    buffer[56] = 126;
    put_u32_le(buffer + 61, 128);
    fix_crcs(buffer, size);
    char *error = NULL;
    nir_graph_t loaded;
    CHECK(nir_graph_load_nirbin(buffer, size, &loaded, &error));
    CHECK(error == NULL);
    const nir_affine_params_t *p = &loaded.nodes[1].params.affine;
    CHECK(p->weight_i8 != NULL);
    CHECK(p->weight_i8[0] == 2 && p->weight_i8[1] == -2);
    CHECK(p->weight_zero_point == 0);
    CHECK(p->weight_scale == 0.5f);
    CHECK(p->weight[0] == 1.0f && p->weight[1] == -1.0f);
    nir_graph_free(&loaded);
    nirbin_free_buffer(buffer);
    nir_graph_free(&graph);
}

static void test_bad_mutations(void) {
    nir_graph_t graph = load_json_graph(ALL_KINDS_JSON);
    size_t size = 0;
    unsigned char *buffer = serialize_checked(&graph, &size);

    /* Truncated at several lengths (no CRC fix-up needed). */
    size_t truncations[8] = {0, 1, 5, 31, 32, 35, size / 2, size - 1};
    for (size_t i = 0; i < 8; i++) {
        expect_reject(buffer, truncations[i]);
    }

    unsigned char *copy = NULL;

    /* Flipped magic. */
    copy = dup_bytes(buffer, size);
    copy[0] ^= 0xFFu;
    expect_reject(copy, size);
    free(copy);

    /* Version 2, with CRCs repaired so only the version is wrong. */
    copy = dup_bytes(buffer, size);
    put_u16_le(copy + 4, 2);
    fix_crcs(copy, size);
    expect_reject(copy, size);
    free(copy);

    /* Corrupt payload CRC (last byte flipped, no repair). */
    copy = dup_bytes(buffer, size);
    copy[size - 1] ^= 0xFFu;
    expect_reject(copy, size);
    free(copy);

    /* Oversized node_count header, CRCs repaired. */
    copy = dup_bytes(buffer, size);
    put_u32_le(copy + 8, NIRBIN_MAX_NODES + 1u);
    fix_crcs(copy, size);
    expect_reject(copy, size);
    free(copy);

    /* Trailing garbage byte appended. */
    unsigned char *trailing =
        (unsigned char *)malloc(size + 1);
    CHECK(trailing != NULL);
    memcpy(trailing, buffer, size);
    trailing[size] = 0xAAu;
    expect_reject(trailing, size + 1);
    free(trailing);

    /* Unknown kind in the first node record, CRCs repaired. */
    copy = dup_bytes(buffer, size);
    copy[32] = 99;
    fix_crcs(copy, size);
    expect_reject(copy, size);
    free(copy);

    /* Out-of-range edge source index, CRCs repaired. */
    copy = dup_bytes(buffer, size);
    size_t edges_offset = size - 4 - graph.edge_count * 8;
    put_u32_le(copy + edges_offset, 9999u);
    fix_crcs(copy, size);
    expect_reject(copy, size);
    free(copy);

    /* Duplicate name: second node "conv2" (5 bytes at offset 45)
     * overwritten with "input", CRCs repaired. */
    copy = dup_bytes(buffer, size);
    CHECK(memcmp(copy + 45, "conv2", 5) == 0);
    memcpy(copy + 45, "input", 5);
    fix_crcs(copy, size);
    expect_reject(copy, size);
    free(copy);

    nirbin_free_buffer(buffer);
    nir_graph_free(&graph);

    /* NaN float weight and zero dimension, on the small graph.
     * Affine record: header 32 + input record 9 = 41; dims at 47,
     * the single float weight (1.0f) follows at 55. */
    nir_graph_t small = load_json_graph(SMALL_AFFINE_JSON);
    size_t small_size = 0;
    unsigned char *small_buffer = serialize_checked(&small, &small_size);
    const unsigned char one_pattern[4] = {0x00, 0x00, 0x80, 0x3F};
    size_t weight_offset =
        find_bytes(small_buffer, small_size, one_pattern, 4);
    CHECK(weight_offset != (size_t)-1);
    CHECK(weight_offset == 55);
    CHECK(get_u32_le(small_buffer + 47) == 1);

    copy = dup_bytes(small_buffer, small_size);
    const unsigned char nan_pattern[4] = {0x00, 0x00, 0xC0, 0x7F};
    memcpy(copy + weight_offset, nan_pattern, 4);
    fix_crcs(copy, small_size);
    expect_reject(copy, small_size);
    free(copy);

    copy = dup_bytes(small_buffer, small_size);
    put_u32_le(copy + 47, 0);
    fix_crcs(copy, small_size);
    expect_reject(copy, small_size);
    free(copy);

    nirbin_free_buffer(small_buffer);
    nir_graph_free(&small);
}

static void test_cycles(void) {
    const char *cyclic =
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"a\",\"kind\":\"LI\",\"params\":{}},"
        "{\"name\":\"b\",\"kind\":\"LI\",\"params\":{}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"a\"},"
        "{\"source\":\"a\",\"target\":\"b\"},"
        "{\"source\":\"b\",\"target\":\"a\"},"
        "{\"source\":\"b\",\"target\":\"output\"}]}";
    nir_graph_t graph = load_json_graph(cyclic);
    size_t size = 0;
    unsigned char *buffer = serialize_checked(&graph, &size);
    expect_reject(buffer, size);
    nirbin_free_buffer(buffer);
    nir_graph_free(&graph);

    const char *delay_broken =
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"a\",\"kind\":\"LI\",\"params\":{}},"
        "{\"name\":\"delay\",\"kind\":\"Delay\",\"params\":{}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"a\"},"
        "{\"source\":\"a\",\"target\":\"delay\"},"
        "{\"source\":\"delay\",\"target\":\"a\"},"
        "{\"source\":\"a\",\"target\":\"output\"}]}";
    graph = load_json_graph(delay_broken);
    buffer = serialize_checked(&graph, &size);
    char *error = NULL;
    nir_graph_t loaded;
    CHECK(nir_graph_load_nirbin(buffer, size, &loaded, &error));
    CHECK(error == NULL);
    compare_graphs(&graph, &loaded);
    nir_graph_free(&loaded);
    nirbin_free_buffer(buffer);
    nir_graph_free(&graph);
}

static void test_serialize_rejects_nan(void) {
    nir_graph_t graph = load_json_graph(SMALL_AFFINE_JSON);
    graph.nodes[1].params.affine.weight[0] = NAN;
    char *error = NULL;
    unsigned char *buffer = (unsigned char *)1;
    size_t size = 12345;
    CHECK(nir_graph_serialize_nirbin(&graph, &buffer, &size, &error) == 0);
    CHECK(error != NULL);
    free(error);
    CHECK(buffer == NULL && size == 0);
    nir_graph_free(&graph);
}

int main(void) {
    test_crc_known_values();
    test_round_trip_all_kinds();
    test_file_round_trip();
    test_uint8_disk_encoding();
    test_bad_mutations();
    test_cycles();
    test_serialize_rejects_nan();
    return 0;
}
