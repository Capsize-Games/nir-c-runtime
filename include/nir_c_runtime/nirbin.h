/* Compact binary graph format ".nirbin" v1: a zero-dependency,
 * bounds-checked, little-endian serialization of a nir_graph_t.
 *
 * Layout (all integers little-endian, floats IEEE-754 binary32):
 *
 * Header, 32 bytes:
 *   0  magic "NIRB"
 *   4  u16 version (= 1)
 *   6  u16 header_size (= 32)
 *   8  u32 node_count
 *  12  u32 edge_count
 *  16  u32 flags (must be 0)
 *  20  u32 reserved (must be 0)
 *  24  u32 header_crc32 (CRC-32/IEEE of the 32 header bytes with
 *      this field zeroed)
 *  28  u32 reserved (must be 0)
 *
 * Then node_count node records, then edge_count edges, then a
 * trailing u32 payload_crc32 (CRC-32/IEEE of every preceding byte).
 *
 * Node record:
 *   u8 kind (nir_node_kind_t value, 0..16)
 *   u8 flags: bit 0 = has_bias; bits 1-2 = weight_encoding
 *       (0 = float32, 1 = int8 envelope, 2 = uint8 envelope;
 *        meaningful only for Conv2d/Conv1d/Affine/Linear)
 *   u16 name_len (1..256), followed by name_len name bytes (no NUL)
 *   payload by kind (weighted kinds start with their dims):
 *     Conv2d:  u32 out,in,kh,kw; i32 stride_h,stride_w,pad_h,pad_w,
 *              dil_h,dil_w; weight per encoding; bias f32[out] if set
 *     Conv1d:  u32 out,in,k; i32 stride,padding,dilation;
 *              weight per encoding; bias f32[out] if set
 *     Affine:  u32 out,in; weight per encoding; bias f32[out] (required)
 *     Linear:  u32 out,in; weight per encoding
 *     AvgPool2d/SumPool2d: i32 kh,kw,stride_h,stride_w,pad_h,pad_w
 *     LI:      f32 tau,r,v_leak
 *     LIF:     f32 tau,r,v_leak,v_threshold,v_reset; u8 reset_mode
 *     IF:      f32 r,v_threshold,v_reset
 *     CubaLIF: f32 tau_syn,tau_mem,r,v_leak,v_threshold,v_reset,w_in
 *     Threshold: f32 threshold
 *     Scale:   f32 scale
 *     Input/Output/Flatten/Delay/ReLU: empty
 *   Weight per encoding:
 *     float32: f32[count] row-major
 *     int8:    i8[count], f32 scale, i32 zero_point
 *     uint8:   u8[count], f32 scale, i32 zero_point
 *
 * Edge: u32 source_index, u32 target_index.
 *
 * The loader rejects (with a named error, never by reinterpretation):
 * bad magic/version/header_size/nonzero reserved or flags, header or
 * payload CRC mismatch, truncated or trailing bytes, any count or
 * dimension beyond the documented limits or the remaining byte
 * count, non-finite floats anywhere, unknown kind/encoding/
 * reset_mode, empty/overlong/duplicate node names, zero dimensions,
 * non-positive strides/dilations/taus, bias length mismatches,
 * out-of-range edge indices, and cycles not broken by a Delay node.
 */
#ifndef NIR_C_RUNTIME_NIRBIN_H
#define NIR_C_RUNTIME_NIRBIN_H

#include <stddef.h>

#include "nir_c_runtime/graph.h"

#define NIRBIN_VERSION 1
#define NIRBIN_MAX_NODES 10000u
#define NIRBIN_MAX_EDGES 100000u
#define NIRBIN_MAX_NAME 256u
#define NIRBIN_MAX_DIM 16777216u
#define NIRBIN_MAX_FILE_BYTES (512u * 1024u * 1024u)

/* Parse an in-memory .nirbin blob into `out` (zeroed first; freed
 * with nir_graph_free). Returns 0 and sets *error on any violation
 * above. Quantized envelopes populate both the dequantized float
 * weights and the weight_i8/scale/zero_point fields. */
int nir_graph_load_nirbin(
    const unsigned char *data, size_t size, nir_graph_t *out, char **error
);

/* Read `path` fully and parse it as .nirbin. */
int nir_graph_load_nirbin_file(
    const char *path, nir_graph_t *out, char **error
);

/* Serialize `graph` to a malloc'd buffer (*out, caller frees with
 * nirbin_free_buffer). Weighted nodes with a weight_i8 envelope are
 * written as int8; all others as float32. */
int nir_graph_serialize_nirbin(
    const nir_graph_t *graph, unsigned char **out, size_t *out_size,
    char **error
);

/* Serialize `graph` and write it to `path`. */
int nir_graph_save_nirbin(
    const nir_graph_t *graph, const char *path, char **error
);

/* Free a buffer returned by nir_graph_serialize_nirbin. */
void nirbin_free_buffer(unsigned char *buffer);

/* CRC-32/IEEE, exposed for tests and tooling parity checks. */
unsigned int nirbin_crc32(const unsigned char *data, size_t size);

#endif /* NIR_C_RUNTIME_NIRBIN_H */
