#!/usr/bin/env python3
"""Convert a NIR graph to the .nirbin v1 binary format.

Usage: nir2bin.py INPUT OUTPUT

INPUT may be either of:

(a) a SpikeForge graph_summary JSON document
    {"nodes": [{"name": ..., "kind": ..., "params": {...}}, ...],
     "edges": [{"source": ..., "target": ...}, ...]}

(b) a standard HDF5 .nir file with this layout:
      - root group "nodes" holding one subgroup per node, named by the
        node name; the node kind is the subgroup's "type" attribute
        (or "kind" attribute), as text or bytes;
      - each node parameter is a dataset directly inside the node's
        subgroup (read via .tolist()), using the same parameter names
        as the JSON "params" object;
      - root dataset "edges", shape (n, 2), holding source/target
        node-name strings.
    Any other layout is rejected with a named error. Reading HDF5
    requires the optional h5py package; if it is missing the tool
    exits with a clean stderr message (never a traceback).

Weights may be plain nested lists of numbers (written as float32) or
SpikeForge quantization envelopes {"data": ..., "dtype": "int8"|"uint8",
"scale": ..., "zero_point": ...}. Envelope weights keep their int8 or
uint8 encoding in the .nirbin payload. A quantized *bias* envelope has
no .nirbin bias encoding, so its values are dequantized to float32
((q - zero_point) * scale) on conversion.

All validation (finite values, rectangular nonempty weights, known
kinds, exactly one Input/Output, unique names, known edge endpoints,
and a Delay-aware cycle check) happens before the output file is
touched; the serialized bytes are written atomically via a temporary
file in the output directory plus rename, so a failed conversion
never leaves a partial output file.
"""

import binascii
import json
import math
import os
import struct
import sys
import tempfile

MAX_NODES = 10000
MAX_EDGES = 100000
MAX_NAME_BYTES = 256
MAX_DIM = 16777216
INT32_MAX = 2147483647

# nir_node_kind_t values from include/nir_c_runtime/graph.h.
KIND_IDS = {
    "Input": 0,
    "Output": 1,
    "Conv2d": 2,
    "Affine": 3,
    "Flatten": 4,
    "AvgPool2d": 5,
    "SumPool2d": 6,
    "LI": 7,
    "Threshold": 8,
    "Scale": 9,
    "Delay": 10,
    "LIF": 11,
    "IF": 12,
    "CubaLIF": 13,
    "Conv1d": 14,
    "Linear": 15,
    "ReLU": 16,
}

PARAMLESS_KINDS = {"Input", "Output", "Flatten", "Delay", "ReLU"}


class Nir2BinError(Exception):
    pass


class MissingH5pyError(Nir2BinError):
    pass


def fail(message):
    raise Nir2BinError(message)


def as_f32(value, what):
    """Return `value` normalized to a finite float32, or fail."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(f"{what} must be a number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        fail(f"{what} must be a finite number")
    if not math.isfinite(number):
        fail(f"{what} must be a finite number")
    try:
        packed = struct.pack("<f", number)
    except (OverflowError, struct.error):
        fail(f"{what} must be a finite float32 number")
    result = struct.unpack("<f", packed)[0]
    if not math.isfinite(result):
        fail(f"{what} must be a finite float32 number")
    return result


def as_int(value, what):
    """Return `value` as an int if it is integral, or fail."""
    if isinstance(value, bool):
        fail(f"{what} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    fail(f"{what} must be an integer")


def checked_dim(dim, what):
    if dim <= 0 or dim > MAX_DIM:
        fail(f"{what} dimension {dim} is zero or exceeds the maximum dimension")
    return dim


def flatten_nested(value, rank, what, leaf):
    """Validate a rectangular nested list of exactly `rank` levels.

    Returns (dims, flat_leaves) with leaves converted by `leaf`.
    """
    def walk(item, depth):
        if depth == rank:
            return (), [leaf(item)]
        if not isinstance(item, (list, tuple)) or len(item) == 0:
            fail(f"{what} must be a nonempty rectangular {rank}D array")
        sub_dims = None
        flat = []
        for child in item:
            child_dims, child_flat = walk(child, depth + 1)
            if sub_dims is None:
                sub_dims = child_dims
            elif child_dims != sub_dims:
                fail(f"{what} must be a rectangular {rank}D array")
            flat.extend(child_flat)
        return (len(item),) + sub_dims, flat

    dims, flat = walk(value, 0)
    for dim in dims:
        checked_dim(dim, what)
    return dims, flat


def parse_envelope(value, what):
    """Validate a quantization envelope dict; return its parts."""
    for key in ("data", "dtype", "scale", "zero_point"):
        if key not in value:
            fail(f"{what} quantization envelope is missing \"{key}\"")
    dtype = value["dtype"]
    if dtype not in ("int8", "uint8"):
        fail(f"{what} quantization dtype must be \"int8\" or \"uint8\"")
    scale = as_f32(value["scale"], f"{what} quantization scale")
    if scale <= 0.0:
        fail(f"{what} quantization scale must be positive")
    zero_point = as_int(value["zero_point"], f"{what} zero_point")
    if dtype == "int8" and not (-128 <= zero_point <= 127):
        fail(f"{what} int8 zero_point is out of range")
    if dtype == "uint8" and not (0 <= zero_point <= 255):
        fail(f"{what} uint8 zero_point is out of range")
    return dtype, scale, zero_point, value["data"]


def quant_leaf(dtype, what):
    low, high = (-128, 127) if dtype == "int8" else (0, 255)

    def leaf(item):
        q = as_int(item, what)
        if q < low or q > high:
            fail(f"{what} quantized value {q} is out of range for {dtype}")
        return q

    return leaf


def parse_weight(value, rank, what):
    """Return (dims, encoding, flat, scale, zero_point) for a weight."""
    if isinstance(value, dict):
        dtype, scale, zero_point, data = parse_envelope(value, what)
        dims, flat = flatten_nested(data, rank, what, quant_leaf(dtype, what))
        encoding = 1 if dtype == "int8" else 2
        return dims, encoding, flat, scale, zero_point
    dims, flat = flatten_nested(
        value, rank, what, lambda item: as_f32(item, what))
    return dims, 0, flat, 1.0, 0


def parse_bias(value, expected_count, what):
    """Return a flat list of finite float32 bias values."""
    if isinstance(value, dict):
        dtype, scale, zero_point, data = parse_envelope(value, what)
        _, flat_q = flatten_nested(
            data, 1, what, quant_leaf(dtype, what))
        # .nirbin biases are always float32: dequantize here.
        flat = [as_f32((q - zero_point) * scale, what) for q in flat_q]
    else:
        dims, flat = flatten_nested(
            value, 1, what, lambda item: as_f32(item, what))
        if dims[0] != expected_count:
            fail(f"{what} must contain one value per output channel/feature")
        return flat
    if len(flat) != expected_count:
        fail(f"{what} must contain one value per output channel/feature")
    return flat


def pack_floats(values):
    return struct.pack(f"<{len(values)}f", *values)


def pack_weight(encoding, flat, scale, zero_point):
    if encoding == 0:
        return pack_floats(flat)
    if encoding == 1:
        return (struct.pack(f"<{len(flat)}b", *flat)
                + struct.pack("<f", scale)
                + struct.pack("<i", zero_point))
    return (struct.pack(f"<{len(flat)}B", *flat)
            + struct.pack("<f", scale)
            + struct.pack("<i", zero_point))


def param_number(params, key, fallback, what):
    """Mirror parameter_number() in src/graph.c (with its fallbacks)."""
    if key not in params:
        return as_f32(fallback, what)
    if params[key] is None:
        fail(f"{what} must be a finite number")
    return as_f32(params[key], what)


def param_int_pair(params, key, what):
    if key not in params:
        fail(f"{what} is required and must be a pair of integers")
    value = params[key]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        fail(f"{what} must be a pair of integers")
    pair = []
    for item in value:
        number = as_int(item, what)
        if number < 0 or number > INT32_MAX:
            fail(f"{what} values must be nonnegative and within int32 range")
        pair.append(number)
    return pair[0], pair[1]


def param_int(params, key, what):
    if key not in params:
        fail(f"{what} is required and must be an integer")
    number = as_int(params[key], what)
    if number < 0 or number > INT32_MAX:
        fail(f"{what} must be nonnegative and within int32 range")
    return number


def check_groups(params, what):
    if "groups" in params and params["groups"] is not None:
        groups = as_int(params["groups"], f"{what} groups")
        if groups < 0:
            fail(f"{what} groups must be a nonnegative integer")
        if groups != 1:
            fail(f"{what} groups must be 1; grouped convolution is not supported")


def required_weight(params, what):
    if "weight" not in params or params["weight"] is None:
        fail(f"{what} weight is required")
    return params["weight"]


def optional_bias(params, out_count, what):
    if "bias" not in params or params["bias"] is None:
        return None
    return parse_bias(params["bias"], out_count, f"{what} bias")


def positive_tau(params, key, what):
    value = param_number(params, key, 1.0, f"{what} {key}")
    if value <= 0.0:
        fail(f"{what} {key} must be positive")
    return value


def build_conv2d(params):
    what = "Conv2d"
    dims, encoding, flat, scale, zp = parse_weight(
        required_weight(params, what), 4, f"{what} weight")
    bias = optional_bias(params, dims[0], what)
    check_groups(params, what)
    stride_h, stride_w = param_int_pair(params, "stride", f"{what} stride")
    pad_h, pad_w = param_int_pair(params, "padding", f"{what} padding")
    dil_h, dil_w = param_int_pair(params, "dilation", f"{what} dilation")
    if stride_h == 0 or stride_w == 0 or dil_h == 0 or dil_w == 0:
        fail(f"{what} stride/dilation must be positive pairs and "
             "padding a nonnegative pair")
    payload = struct.pack("<IIIIiiiiii", dims[0], dims[1], dims[2], dims[3],
                          stride_h, stride_w, pad_h, pad_w, dil_h, dil_w)
    payload += pack_weight(encoding, flat, scale, zp)
    if bias is not None:
        payload += pack_floats(bias)
    flags = (1 if bias is not None else 0) | (encoding << 1)
    return flags, payload


def build_conv1d(params):
    what = "Conv1d"
    dims, encoding, flat, scale, zp = parse_weight(
        required_weight(params, what), 3, f"{what} weight")
    bias = optional_bias(params, dims[0], what)
    if isinstance(params.get("padding"), str):
        fail(f"{what} padding must be an integer; \"same\" and \"valid\" "
             "padding are not supported")
    check_groups(params, what)
    stride = param_int(params, "stride", f"{what} stride")
    padding = param_int(params, "padding", f"{what} padding")
    dilation = param_int(params, "dilation", f"{what} dilation")
    if stride == 0 or dilation == 0:
        fail(f"{what} stride/dilation must be positive integers and "
             "padding a nonnegative integer")
    payload = struct.pack("<IIIiii", dims[0], dims[1], dims[2],
                          stride, padding, dilation)
    payload += pack_weight(encoding, flat, scale, zp)
    if bias is not None:
        payload += pack_floats(bias)
    flags = (1 if bias is not None else 0) | (encoding << 1)
    return flags, payload


def build_affine(params):
    what = "Affine"
    dims, encoding, flat, scale, zp = parse_weight(
        required_weight(params, what), 2, f"{what} weight")
    if "bias" not in params or params["bias"] is None:
        fail(f"{what} bias is required and must contain one value per "
             "output feature")
    bias = parse_bias(params["bias"], dims[0], f"{what} bias")
    payload = struct.pack("<II", dims[0], dims[1])
    payload += pack_weight(encoding, flat, scale, zp)
    payload += pack_floats(bias)
    return 1 | (encoding << 1), payload


def build_linear(params):
    what = "Linear"
    if "bias" in params and params["bias"] is not None:
        fail(f"{what} node must not have a bias")
    dims, encoding, flat, scale, zp = parse_weight(
        required_weight(params, what), 2, f"{what} weight")
    payload = struct.pack("<II", dims[0], dims[1])
    payload += pack_weight(encoding, flat, scale, zp)
    return encoding << 1, payload


def build_pool2d(params, what):
    kernel_h, kernel_w = param_int_pair(
        params, "kernel_size", f"{what} kernel_size")
    stride_h, stride_w = param_int_pair(params, "stride", f"{what} stride")
    pad_h, pad_w = param_int_pair(params, "padding", f"{what} padding")
    if (kernel_h == 0 or kernel_w == 0 or stride_h == 0 or stride_w == 0):
        fail(f"{what} kernel and stride must be positive pairs and "
             "padding a nonnegative pair")
    checked_dim(kernel_h, f"{what} kernel")
    checked_dim(kernel_w, f"{what} kernel")
    return 0, struct.pack("<iiiiii", kernel_h, kernel_w,
                          stride_h, stride_w, pad_h, pad_w)


def build_li(params):
    tau = positive_tau(params, "tau", "LI")
    return 0, struct.pack("<fff", tau,
                          param_number(params, "r", 1.0, "LI r"),
                          param_number(params, "v_leak", 0.0, "LI v_leak"))


def parse_reset_mode(params):
    if "reset_mode" not in params or params["reset_mode"] is None:
        return 0
    value = params["reset_mode"]
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    if isinstance(value, str):
        if value == "hard":
            return 0
        if value == "subtractive":
            return 1
        fail("LIF reset_mode must be \"hard\" or \"subtractive\"")
    number = as_int(value, "LIF reset_mode")
    if number in (0, 1):
        return number
    fail("LIF reset_mode must be \"hard\" or \"subtractive\"")


def build_lif(params):
    tau = positive_tau(params, "tau", "LIF")
    payload = struct.pack(
        "<fffffB", tau,
        param_number(params, "r", 1.0, "LIF r"),
        param_number(params, "v_leak", 0.0, "LIF v_leak"),
        param_number(params, "v_threshold", 1.0, "LIF v_threshold"),
        param_number(params, "v_reset", 0.0, "LIF v_reset"),
        parse_reset_mode(params))
    return 0, payload


def build_if(params):
    payload = struct.pack(
        "<fff",
        param_number(params, "r", 1.0, "IF r"),
        param_number(params, "v_threshold", 1.0, "IF v_threshold"),
        param_number(params, "v_reset", 0.0, "IF v_reset"))
    return 0, payload


def build_cuba(params):
    tau_syn = positive_tau(params, "tau_syn", "CubaLIF")
    tau_mem = positive_tau(params, "tau_mem", "CubaLIF")
    payload = struct.pack(
        "<fffffff", tau_syn, tau_mem,
        param_number(params, "r", 1.0, "CubaLIF r"),
        param_number(params, "v_leak", 0.0, "CubaLIF v_leak"),
        param_number(params, "v_threshold", 1.0, "CubaLIF v_threshold"),
        param_number(params, "v_reset", 0.0, "CubaLIF v_reset"),
        param_number(params, "w_in", 1.0, "CubaLIF w_in"))
    return 0, payload


def build_node(node):
    if not isinstance(node, dict):
        fail("each node must be an object")
    name = node.get("name")
    kind = node.get("kind")
    if not isinstance(name, str) or name == "":
        fail("node missing name or kind")
    try:
        name_bytes = name.encode("utf-8")
    except UnicodeEncodeError:
        fail("node name is not encodable as UTF-8")
    if len(name_bytes) == 0 or len(name_bytes) > MAX_NAME_BYTES:
        fail("node name must be nonempty and at most 256 bytes")
    if not isinstance(kind, str) or kind not in KIND_IDS:
        fail(f"unsupported node kind: {kind}")
    params = node.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        fail(f"node \"{name}\" params must be an object")
    if kind in PARAMLESS_KINDS:
        flags, payload = 0, b""
    elif kind == "Conv2d":
        flags, payload = build_conv2d(params)
    elif kind == "Conv1d":
        flags, payload = build_conv1d(params)
    elif kind == "Affine":
        flags, payload = build_affine(params)
    elif kind == "Linear":
        flags, payload = build_linear(params)
    elif kind in ("AvgPool2d", "SumPool2d"):
        flags, payload = build_pool2d(params, kind)
    elif kind == "LI":
        flags, payload = build_li(params)
    elif kind == "LIF":
        flags, payload = build_lif(params)
    elif kind == "IF":
        flags, payload = build_if(params)
    elif kind == "CubaLIF":
        flags, payload = build_cuba(params)
    elif kind == "Threshold":
        flags, payload = 0, struct.pack(
            "<f", param_number(params, "threshold", 1.0,
                               "Threshold threshold"))
    elif kind == "Scale":
        flags, payload = 0, struct.pack(
            "<f", param_number(params, "scale", 1.0, "Scale scale"))
    else:  # pragma: no cover - KIND_IDS is exhaustive above
        fail(f"unsupported node kind: {kind}")
    return {"name": name, "name_bytes": name_bytes, "kind": kind,
            "kind_id": KIND_IDS[kind], "flags": flags, "payload": payload}


def build_graph(document):
    if not isinstance(document, dict):
        fail("graph must be an object with \"nodes\" and \"edges\"")
    nodes_json = document.get("nodes")
    edges_json = document.get("edges")
    if not isinstance(nodes_json, list) or not isinstance(edges_json, list):
        fail("graph JSON missing \"nodes\" or \"edges\"")
    if len(nodes_json) == 0:
        fail("graph must contain at least one node")
    if len(nodes_json) > MAX_NODES:
        fail("graph has too many nodes for nirbin")
    if len(edges_json) > MAX_EDGES:
        fail("graph has too many edges for nirbin")
    nodes = [build_node(item) for item in nodes_json]
    index_by_name = {}
    for index, node in enumerate(nodes):
        if node["name"] in index_by_name:
            fail(f"duplicate node name: {node['name']}")
        index_by_name[node["name"]] = index
    kinds = [node["kind"] for node in nodes]
    if kinds.count("Input") == 0:
        fail("graph has no Input node; exactly one is required")
    if kinds.count("Input") > 1:
        fail("graph has multiple Input nodes; exactly one is required")
    if kinds.count("Output") == 0:
        fail("graph has no Output node; exactly one is required")
    if kinds.count("Output") > 1:
        fail("graph has multiple Output nodes; exactly one is required")
    edges = []
    for edge in edges_json:
        if isinstance(edge, dict):
            source = edge.get("source")
            target = edge.get("target")
        elif isinstance(edge, (list, tuple)) and len(edge) == 2:
            source, target = edge
        else:
            fail("edge source and target must be strings")
        if not isinstance(source, str) or not isinstance(target, str):
            fail("edge source and target must be strings")
        if source not in index_by_name or target not in index_by_name:
            fail("edge references an unknown node")
        edges.append((index_by_name[source], index_by_name[target]))
    # Kahn check ignoring edges whose target is a Delay node, matching
    # the runtime scheduler in src/runtime.c.
    pending = [0] * len(nodes)
    for _, target in edges:
        if nodes[target]["kind"] != "Delay":
            pending[target] += 1
    queue = [i for i in range(len(nodes)) if pending[i] == 0]
    filled = 0
    head = 0
    while head < len(queue):
        node_index = queue[head]
        head += 1
        filled += 1
        for source, target in edges:
            if source != node_index or nodes[target]["kind"] == "Delay":
                continue
            pending[target] -= 1
            if pending[target] == 0:
                queue.append(target)
    if filled != len(nodes):
        fail("NIR graph cycle is not broken by a Delay node")
    return nodes, edges


def serialize(nodes, edges):
    header = struct.pack("<4sHHIIIIII", b"NIRB", 1, 32,
                         len(nodes), len(edges), 0, 0, 0, 0)
    header_crc = binascii.crc32(header) & 0xFFFFFFFF
    header = struct.pack("<4sHHIIIIII", b"NIRB", 1, 32,
                         len(nodes), len(edges), 0, 0, header_crc, 0)
    body = bytearray()
    for node in nodes:
        body += struct.pack("<BBH", node["kind_id"], node["flags"],
                            len(node["name_bytes"]))
        body += node["name_bytes"]
        body += node["payload"]
    for source, target in edges:
        body += struct.pack("<II", source, target)
    payload_crc = binascii.crc32(header + bytes(body)) & 0xFFFFFFFF
    return header + bytes(body) + struct.pack("<I", payload_crc)


def decode_h5_text(value, what):
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            fail(f"{what} is not valid UTF-8 text")
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return decode_h5_text(value[0], what)
    # numpy scalar types without importing numpy: they expose tolist().
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return decode_h5_text(tolist(), what)
    fail(f"{what} must be a string")


def load_hdf5(path):
    try:
        import h5py
    except ImportError:
        raise MissingH5pyError(
            "HDF5 input requires the optional h5py package; "
            "install h5py or provide a JSON graph")
    try:
        handle = h5py.File(path, "r")
    except Exception as exc:
        fail(f"cannot open HDF5 input \"{path}\": {exc}")
    with handle:
        # Support both standard upstream nir.write() layout (root group
        # "node" containing "nodes" and "edges", with "type" as a scalar
        # dataset) and flat layout (root "nodes" and "edges" with attrs).
        container = handle["node"] if (
            "node" in handle and isinstance(handle["node"], h5py.Group)
            and "nodes" in handle["node"]
        ) else handle
        if "nodes" not in container or not isinstance(container["nodes"],
                                                      h5py.Group):
            fail("unexpected HDF5 layout: expected root group \"nodes\" "
                 "(or \"node/nodes\")")
        nodes_group = container["nodes"]
        nodes = []
        for name in nodes_group.keys():
            subgroup = nodes_group[name]
            if not isinstance(subgroup, h5py.Group):
                fail(f"unexpected HDF5 layout: node \"{name}\" is not a group")
            kind_value = None
            if "type" in subgroup and isinstance(subgroup["type"],
                                                 h5py.Dataset):
                kind_value = subgroup["type"][()]
            elif "type" in subgroup.attrs:
                kind_value = subgroup.attrs["type"]
            elif "kind" in subgroup.attrs:
                kind_value = subgroup.attrs["kind"]
            if kind_value is None:
                fail(f"HDF5 node \"{name}\" is missing its "
                     "\"type\"/\"kind\" dataset or attribute")
            kind = decode_h5_text(kind_value,
                                   f"HDF5 node \"{name}\" kind")
            params = {}
            for key in subgroup.keys():
                if key in ("type", "kind"):
                    continue
                item = subgroup[key]
                if isinstance(item, h5py.Group):
                    fail(f"unexpected HDF5 layout: parameter \"{key}\" of "
                         f"node \"{name}\" is a group, expected a dataset")
                if not isinstance(item, h5py.Dataset):
                    fail(f"unexpected HDF5 layout: parameter \"{key}\" of "
                         f"node \"{name}\" is not a dataset")
                val = item[()].tolist() if hasattr(item[()], "tolist") else item[()]
                if (
                    kind in ("LI", "LIF", "IF", "CubaLIF", "Threshold", "Scale")
                    and key in ("tau", "tau_mem", "tau_syn", "r", "v_leak",
                                "v_threshold", "v_reset", "scale")
                    and isinstance(val, list) and len(val) == 1
                ):
                    val = val[0]
                params[key] = val
            nodes.append({"name": name, "kind": kind, "params": params})
        if "edges" not in container:
            fail("unexpected HDF5 layout: expected dataset \"edges\"")
        edges_dataset = container["edges"]
        if not isinstance(edges_dataset, h5py.Dataset):
            fail("unexpected HDF5 layout: \"edges\" is not a dataset")
        raw_edges = edges_dataset[()].tolist() if hasattr(
            edges_dataset[()], "tolist"
        ) else edges_dataset[()]
        edges = []
        if isinstance(raw_edges, list) and len(raw_edges) == 2 and \
                all(isinstance(item, (str, bytes)) for item in raw_edges):
            raw_edges = [raw_edges]
        if not isinstance(raw_edges, list):
            fail("unexpected HDF5 layout: \"edges\" must be an (n, 2) "
                 "dataset of source/target strings")
        for pair in raw_edges:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                fail("unexpected HDF5 layout: \"edges\" must be an "
                     "(n, 2) dataset of source/target strings")
            edges.append([
                decode_h5_text(pair[0], "edge source"),
                decode_h5_text(pair[1], "edge target")])
    return {"nodes": nodes, "edges": edges}


def load_input(path):
    try:
        with open(path, "rb") as stream:
            prefix = stream.read(8192)
    except OSError as exc:
        fail(f"cannot read input \"{path}\": {exc.strerror or exc}")
    stripped = prefix.lstrip()
    if stripped.startswith(b"\x89HDF"):
        return load_hdf5(path)
    if stripped.startswith(b"{") or stripped.startswith(b"["):
        try:
            with open(path, "r", encoding="utf-8") as stream:
                return json.load(stream)
        except OSError as exc:
            fail(f"cannot read input \"{path}\": {exc.strerror or exc}")
        except (ValueError, UnicodeDecodeError) as exc:
            fail(f"invalid JSON input \"{path}\": {exc}")
    suffix = os.path.splitext(path)[1].lower()
    if suffix in (".h5", ".hdf5", ".hdf", ".nir"):
        return load_hdf5(path)
    fail(f"unrecognized input format for \"{path}\"; expected a JSON "
         "graph_summary or an HDF5 .nir file")


def write_output(path, data):
    directory = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(directory):
        fail(f"cannot write output \"{path}\": directory does not exist")
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=directory,
                                        prefix=".nir2bin-", suffix=".tmp")
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    except OSError as exc:
        fail(f"cannot write output \"{path}\": {exc.strerror or exc}")
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def main(argv):
    if len(argv) != 3:
        print("usage: nir2bin.py INPUT OUTPUT", file=sys.stderr)
        return 2
    input_path, output_path = argv[1], argv[2]
    try:
        document = load_input(input_path)
        nodes, edges = build_graph(document)
        data = serialize(nodes, edges)
        write_output(output_path, data)
    except MissingH5pyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Nir2BinError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # never leak a traceback from the CLI
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

