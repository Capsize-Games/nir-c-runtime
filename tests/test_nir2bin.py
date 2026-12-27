#!/usr/bin/env python3
"""Standalone tests for tools/nir2bin.py (no pytest required).

Run: python3 tests/test_nir2bin.py
"""

import binascii
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(REPO, "tools", "nir2bin.py")

KIND_NAMES = {
    0: "Input", 1: "Output", 2: "Conv2d", 3: "Affine", 4: "Flatten",
    5: "AvgPool2d", 6: "SumPool2d", 7: "LI", 8: "Threshold", 9: "Scale",
    10: "Delay", 11: "LIF", 12: "IF", 13: "CubaLIF", 14: "Conv1d",
    15: "Linear", 16: "ReLU",
}


def check(cond, message):
    if not cond:
        raise AssertionError(message)


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, fmt):
        size = struct.calcsize(fmt)
        values = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return values

    def floats(self, count):
        return list(self.take(f"<{count}f"))

    def weight(self, count, encoding):
        if encoding == 0:
            return {"encoding": 0, "float": self.floats(count)}
        if encoding == 1:
            raw = list(self.take(f"<{count}b"))
        else:
            raw = list(self.take(f"<{count}B"))
        (scale,) = self.take("<f")
        (zp,) = self.take("<i")
        return {"encoding": encoding, "raw": raw, "scale": scale,
                "zero_point": zp}


def parse_nirbin(data):
    """Independent .nirbin parser used to verify the converter."""
    check(len(data) >= 36, "file too short")
    magic, version, header_size, node_count, edge_count, flags, \
        reserved20, header_crc, reserved28 = struct.unpack_from(
            "<4sHHIIIIII", data, 0)
    check(magic == b"NIRB", "bad magic")
    check(version == 1, "bad version")
    check(header_size == 32, "bad header size")
    check(flags == 0 and reserved20 == 0 and reserved28 == 0,
          "header flags/reserved must be zero")
    zeroed = data[:24] + b"\x00\x00\x00\x00" + data[28:32]
    check(binascii.crc32(zeroed) & 0xFFFFFFFF == header_crc,
          "header CRC mismatch")
    (payload_crc,) = struct.unpack_from("<I", data, len(data) - 4)
    check(binascii.crc32(data[:-4]) & 0xFFFFFFFF == payload_crc,
          "payload CRC mismatch")
    reader = Reader(data)
    reader.pos = 32
    nodes = []
    for _ in range(node_count):
        kind_id, node_flags, name_len = reader.take("<BBH")
        name = data[reader.pos:reader.pos + name_len].decode("utf-8")
        reader.pos += name_len
        encoding = (node_flags >> 1) & 0x3
        has_bias = bool(node_flags & 0x1)
        kind = KIND_NAMES[kind_id]
        node = {"name": name, "kind": kind, "flags": node_flags,
                "encoding": encoding, "has_bias": has_bias}
        if kind == "Conv2d":
            dims = reader.take("<IIII")
            params = reader.take("<iiiiii")
            node.update(dims=dims, params=params)
            node["weight"] = reader.weight(
                dims[0] * dims[1] * dims[2] * dims[3], encoding)
            if has_bias:
                node["bias"] = reader.floats(dims[0])
        elif kind == "Conv1d":
            dims = reader.take("<III")
            node["dims"] = dims
            node["params"] = reader.take("<iii")
            node["weight"] = reader.weight(dims[0] * dims[1] * dims[2],
                                           encoding)
            if has_bias:
                node["bias"] = reader.floats(dims[0])
        elif kind in ("Affine", "Linear"):
            dims = reader.take("<II")
            node["dims"] = dims
            node["weight"] = reader.weight(dims[0] * dims[1], encoding)
            if has_bias:
                node["bias"] = reader.floats(dims[0])
        elif kind in ("AvgPool2d", "SumPool2d"):
            node["params"] = reader.take("<iiiiii")
        elif kind == "LI":
            node["params"] = reader.take("<fff")
        elif kind == "LIF":
            node["params"] = reader.take("<fffffB")
        elif kind == "IF":
            node["params"] = reader.take("<fff")
        elif kind == "CubaLIF":
            node["params"] = reader.take("<fffffff")
        elif kind == "Threshold":
            node["params"] = reader.take("<f")
        elif kind == "Scale":
            node["params"] = reader.take("<f")
        nodes.append(node)
    edges = []
    for _ in range(edge_count):
        edges.append(reader.take("<II"))
    check(reader.pos == len(data) - 4, "trailing or truncated bytes")
    return nodes, edges


def run_tool(input_path, output_path):
    return subprocess.run(
        [sys.executable, TOOL, input_path, output_path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        timeout=60)


def write_json(directory, name, document):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(document, stream)
    return path


def convert(directory, stem, document):
    input_path = write_json(directory, stem + ".json", document)
    output_path = os.path.join(directory, stem + ".nirbin")
    result = run_tool(input_path, output_path)
    check(result.returncode == 0,
          f"conversion failed for {stem}: {result.stderr}")
    check("Traceback" not in result.stderr, "traceback leaked")
    with open(output_path, "rb") as stream:
        return parse_nirbin(stream.read())


def affine_graph(weight=[[1.0, 2.0], [3.0, 4.0]], bias=[0.5, -0.5],
                 kind="Affine"):
    nodes = [
        {"name": "input", "kind": "Input", "params": {}},
        {"name": "fc", "kind": kind, "params": {"weight": weight}},
        {"name": "output", "kind": "Output", "params": {}},
    ]
    if kind == "Affine":
        nodes[1]["params"]["bias"] = bias
    return {"nodes": nodes, "edges": [
        {"source": "input", "target": "fc"},
        {"source": "fc", "target": "output"}]}


def all_kinds_graph():
    def node(name, kind, params=None):
        return {"name": name, "kind": kind, "params": params or {}}

    nodes = [
        node("input", "Input"),
        node("conv2", "Conv2d", {
            "weight": {"data": [[[[-2]]]], "dtype": "int8",
                       "scale": 0.5, "zero_point": 0},
            "bias": [0.25], "stride": [1, 1], "padding": [0, 0],
            "dilation": [1, 1]}),
        node("conv1", "Conv1d", {
            "weight": [[[0.5, -1.5]]], "bias": [2.0],
            "stride": 1, "padding": 0, "dilation": 1}),
        node("avg", "AvgPool2d", {
            "kernel_size": [2, 2], "stride": [2, 2], "padding": [0, 0]}),
        node("sump", "SumPool2d", {
            "kernel_size": [1, 1], "stride": [1, 1], "padding": [0, 0]}),
        node("flatten", "Flatten"),
        node("affine", "Affine", {
            "weight": {"data": [[-2, 2]], "dtype": "int8",
                       "scale": 0.5, "zero_point": 0},
            "bias": [1.0]}),
        node("linear", "Linear", {
            "weight": [[0.25, -0.75], [1.5, 2.5]]}),
        node("li", "LI", {"tau": 2.0, "r": 0.5, "v_leak": 0.25}),
        node("lif", "LIF", {"tau": 1.5, "r": 0.75, "v_leak": 0.25,
                            "v_threshold": 1.0, "v_reset": 0.0,
                            "reset_mode": "subtractive"}),
        node("ifn", "IF", {"r": 1.25, "v_threshold": 0.5, "v_reset": 0.25}),
        node("cuba", "CubaLIF", {"tau_syn": 0.5, "tau_mem": 2.5, "r": 1.0,
                                 "v_leak": 0.25, "v_threshold": 1.0,
                                 "v_reset": 0.0, "w_in": 0.75}),
        node("threshold", "Threshold", {"threshold": 0.5}),
        node("scale", "Scale", {"scale": 2.5}),
        node("relu", "ReLU"),
        node("delay", "Delay"),
        node("output", "Output"),
    ]
    names = [item["name"] for item in nodes]
    edges = [{"source": a, "target": b}
             for a, b in zip(names, names[1:])]
    edges.append({"source": "output", "target": "delay"})
    return {"nodes": nodes, "edges": edges}


def test_affine(directory):
    nodes, edges = convert(directory, "affine", affine_graph())
    check([n["name"] for n in nodes] == ["input", "fc", "output"],
          "affine node order")
    fc = nodes[1]
    check(fc["kind"] == "Affine" and fc["encoding"] == 0 and fc["has_bias"],
          "affine flags")
    check(fc["dims"] == (2, 2), "affine dims")
    check(fc["weight"]["float"] == [1.0, 2.0, 3.0, 4.0], "affine weights")
    check(fc["bias"] == [0.5, -0.5], "affine bias")
    check(edges == [(0, 1), (1, 2)], "affine edges")


def test_all_kinds(directory):
    nodes, edges = convert(directory, "allkinds", all_kinds_graph())
    check(len(nodes) == 17, "all-kinds node count")
    check({n["kind"] for n in nodes} == set(KIND_NAMES.values()),
          "all 17 kinds present")
    by_name = {n["name"]: n for n in nodes}
    check(by_name["conv2"]["encoding"] == 1, "conv2 int8 encoding")
    check(by_name["conv2"]["weight"]["raw"] == [-2], "conv2 int8 payload")
    check(by_name["conv2"]["weight"]["scale"] == 0.5, "conv2 scale")
    check(by_name["conv2"]["dims"] == (1, 1, 1, 1), "conv2 dims")
    check(by_name["affine"]["weight"]["raw"] == [-2, 2], "affine int8")
    check(by_name["linear"]["weight"]["float"] == [0.25, -0.75, 1.5, 2.5],
          "linear weights")
    check(by_name["lif"]["params"] == (1.5, 0.75, 0.25, 1.0, 0.0, 1),
          "lif params incl reset_mode")
    check(by_name["cuba"]["params"][:2] == (0.5, 2.5), "cuba taus")
    check(by_name["scale"]["params"] == (2.5,), "scale param")
    check(by_name["avg"]["params"] == (2, 2, 2, 2, 0, 0), "avg pool params")
    check(len(edges) == 17, "all-kinds edges incl Delay cycle-breaker")


def test_int8_envelope(directory):
    document = affine_graph(
        weight={"data": [[-2, 2]], "dtype": "int8",
                "scale": 0.5, "zero_point": 0},
        bias={"data": [130], "dtype": "uint8",
              "scale": 0.5, "zero_point": 128})
    # out=1 row => bias length is 1.
    nodes, _ = convert(directory, "int8env", document)
    fc = nodes[1]
    check(fc["encoding"] == 1, "int8 encoding flag")
    check(fc["weight"]["raw"] == [-2, 2], "int8 raw weights")
    check(fc["weight"]["scale"] == 0.5 and fc["weight"]["zero_point"] == 0,
          "int8 scale/zp")
    check(fc["bias"] == [1.0], "quantized bias dequantized to float32")


def test_uint8_envelope(directory):
    document = affine_graph(
        weight={"data": [[130, 126]], "dtype": "uint8",
                "scale": 0.25, "zero_point": 128},
        bias=[0.0])
    nodes, _ = convert(directory, "uint8env", document)
    fc = nodes[1]
    check(fc["encoding"] == 2, "uint8 encoding flag")
    check(fc["weight"]["raw"] == [130, 126], "uint8 raw weights")
    check(fc["weight"]["zero_point"] == 128, "uint8 zp")


def expect_failure(directory, stem, document=None, raw_path=None):
    if raw_path is None:
        input_path = write_json(directory, stem + ".json", document)
    else:
        input_path = raw_path
    output_path = os.path.join(directory, stem + ".nirbin")
    result = run_tool(input_path, output_path)
    check(result.returncode != 0, f"{stem}: expected nonzero exit")
    check(not os.path.exists(output_path),
          f"{stem}: partial output file left behind")
    check("Traceback" not in result.stderr,
          f"{stem}: traceback leaked: {result.stderr}")
    check(result.stderr.strip() != "", f"{stem}: expected stderr message")
    return result


def test_sad(directory):
    expect_failure(directory, "nan",
                   affine_graph(weight=[[float("nan"), 1.0]]))
    expect_failure(directory, "unknownkind",
                   affine_graph(kind="Bogus"))
    expect_failure(directory, "ragged",
                   affine_graph(weight=[[1.0, 2.0], [3.0]]))
    dup = affine_graph()
    dup["nodes"].append({"name": "fc", "kind": "ReLU", "params": {}})
    expect_failure(directory, "dupname", dup)
    unknown_edge = affine_graph()
    unknown_edge["edges"].append({"source": "fc", "target": "ghost"})
    expect_failure(directory, "unknownedge", unknown_edge)
    cycle = {"nodes": [
        {"name": "input", "kind": "Input", "params": {}},
        {"name": "a", "kind": "LI", "params": {}},
        {"name": "b", "kind": "LI", "params": {}},
        {"name": "output", "kind": "Output", "params": {}}],
        "edges": [{"source": "input", "target": "a"},
                  {"source": "a", "target": "b"},
                  {"source": "b", "target": "a"},
                  {"source": "b", "target": "output"}]}
    expect_failure(directory, "cycle", cycle)
    no_input = affine_graph()
    no_input["nodes"] = [n for n in no_input["nodes"]
                         if n["kind"] != "Input"]
    no_input["edges"] = no_input["edges"][:1]
    expect_failure(directory, "noinput", no_input)


def test_hdf5(directory):
    try:
        import h5py
    except ImportError:
        fake = os.path.join(directory, "fake.h5")
        with open(fake, "wb") as stream:
            stream.write(b"\x89HDF\r\n\x1a\nnot really hdf5")
        result = expect_failure(directory, "h5missing", raw_path=fake)
        check("h5py" in result.stderr.lower(),
              f"expected h5py mention, got: {result.stderr}")
        return
    import numpy as np

    path = os.path.join(directory, "graph.nir")
    with h5py.File(path, "w") as handle:
        nodes_group = handle.create_group("nodes")
        input_group = nodes_group.create_group("input")
        input_group.attrs["type"] = "Input"
        fc_group = nodes_group.create_group("fc")
        fc_group.attrs["kind"] = b"Affine"
        fc_group.create_dataset("weight",
                                data=np.array([[1.0, 2.0]], dtype="f4"))
        fc_group.create_dataset("bias",
                                data=np.array([0.5], dtype="f4"))
        output_group = nodes_group.create_group("output")
        output_group.attrs["type"] = "Output"
        dtype = h5py.string_dtype(encoding="utf-8")
        handle.create_dataset(
            "edges",
            data=np.array([["input", "fc"], ["fc", "output"]],
                          dtype=object),
            dtype=dtype)
    output_path = os.path.join(directory, "hdf5.nirbin")
    result = run_tool(path, output_path)
    check(result.returncode == 0, f"HDF5 conversion failed: {result.stderr}")
    with open(output_path, "rb") as stream:
        nodes, edges = parse_nirbin(stream.read())
    by_name = {n["name"]: n for n in nodes}
    check(by_name["fc"]["kind"] == "Affine", "HDF5 fc kind")
    check(by_name["fc"]["weight"]["float"] == [1.0, 2.0], "HDF5 weights")
    check(by_name["fc"]["bias"] == [0.5], "HDF5 bias")
    names = [n["name"] for n in nodes]
    check(edges == [(names.index("input"), names.index("fc")),
                    (names.index("fc"), names.index("output"))],
          "HDF5 edges")


def main():
    check(math.isfinite(1.0), "sanity")
    with tempfile.TemporaryDirectory() as directory:
        test_affine(directory)
        test_all_kinds(directory)
        test_int8_envelope(directory)
        test_uint8_envelope(directory)
        test_sad(directory)
        test_hdf5(directory)
    print("test_nir2bin: all tests passed")


if __name__ == "__main__":
    main()
