# nir-c-runtime

[![Status: pre-1.0](https://img.shields.io/badge/status-pre--1.0-orange.svg)](#status)
[![Discord](https://img.shields.io/badge/Discord-Join%20the%20community-5865F2?logo=discord&logoColor=white)](https://capsizegames.com/discord)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)
[![C Standard: C11](https://img.shields.io/badge/C-C11-00599C.svg)](CMakeLists.txt)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Capsize-Games/nir-c-runtime/pulls)
[![CI](https://github.com/Capsize-Games/nir-c-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/Capsize-Games/nir-c-runtime/actions/workflows/ci.yml)

A portable C11 runtime for executing [NIR](https://github.com/neuromorphs/NIR)
(Neuromorphic Intermediate Representation) graphs exported by
[spikeforge](https://github.com/Capsize-Games/spikeforge) on embedded and edge
targets where Python and PyTorch are not available. It also includes C-side
training support (BPTT, optimizers, spike encoders, IDX loading, and versioned
checkpoints) with no Python dependency at train or inference time.

## Why this exists

Spikeforge trains spiking neural networks in Python and exports trained
topologies to NIR. NIR is a portable graph format, but running exported models
on target hardware requires a C runtime rather than Python and PyTorch. This
library loads NIR graph exports and weights in dependency-light C11, aligned
with [MISRA-C](https://www.misra.org.uk/) and DO-178C-adjacent embedded
conventions.

This repository is separate from application-specific projects (such as lunar
vision). The runtime is generic to any NIR-exported spikeforge model.

## Status

Pre-1.0 (`0.8.x`). Loads `graph_summary()`-shaped NIR JSON exports and runs
inference and BPTT training for 17 node kinds: `Input`, `Output`, `Conv2d`,
`Conv1d`, `Affine`, `Linear`, `Flatten`, `AvgPool2d`, `SumPool2d`, `LI`, `LIF`,
`IF`, `CubaLIF`, `Threshold`, `Scale`, `Delay`, and `ReLU`. Any other kind
fails graph load with an explicit `unsupported node kind: <name>` error rather
than being silently reinterpreted.

`LIF` nodes default to NIR's hard reset (storing `v_reset` on spike). The graph
loader also accepts the explicit runtime extension `reset_mode: "subtractive"`,
which stores `membrane - v_threshold` immediately after a spike. BPTT uses the
configured surrogate derivative through both the spike and this subtractive
reset; hard reset keeps a zero-gradient reset branch. `nir_graph_export_summary`
preserves `reset_mode: "subtractive"`.

Reference validation: `tests/test_conv_net.c` and `tests/test_neuron_kinds.c`
compare committed fixtures against spikeforge's reference `NirInterpreter`
output (`tools/export_fixture.py` generates each graph and reference readout in
one run). `tests/test_neuron_kinds.c` runs `lif_linear`, `cuba_conv`, and
`if_net` through both the allocating runtime (`nir_runtime_run`) and the
caller-owned workspace runtime (`nir_runtime_run_workspace`), matching the
Python reference with max abs diff `0.0`. `tests/test_conv_net.c` validates the
`conv_net` fixture, and the same topology was also checked manually against a
trained 128×128, 2-channel, 11-class checkpoint (not committed here) with exact
agreement. The test suite passes under AddressSanitizer and
UndefinedBehaviorSanitizer in CI.

## Scope

### Current capabilities

- **Graph loading and weights (`json.h`, `graph.h`):** Parses
  `graph_summary()`-shaped NIR JSON exports for the 17 node kinds listed above.
  Loads full-precision float32 arrays or
  [spikeforge-targets](https://github.com/Capsize-Games/spikeforge-targets)
  per-tensor `int8`/`uint8` quantized envelopes (`data`, `dtype`, `scale`,
  `zero_point`), dequantized to float32 at graph load.
- **Graph inference (`runtime.h`, `ops.h`, `tensor.h`):** Computes a
  Delay-breaking topological schedule once in `nir_runtime_init` and runs
  fixed-timestep inference via two APIs:
  - `nir_runtime_run_workspace`: fixed-shape execution over caller-owned
    buffers bound with `nir_tensor_bind`, with no heap allocation or
    deallocation on the successful path and reusable state resettable with
    `nir_runtime_workspace_reset`.
  - `nir_runtime_run`: convenience API that allocates per-node intermediate
    tensors on each step.
  - `Conv2d` uses blocked execution with portable 4×4 output tiles.
- **Fixed-point event ABI (`fixed_event.h`):** Allocation-free, integer-only
  leaky-integrate detector (`nir_fixed_event_step`) and deterministic guard
  state/action helpers (`nir_fixed_guard_next`, `nir_fixed_guard_action`),
  verified by an 8,192-row exhaustive truth-table check
  (`tests/test_fixed_event.c`).
- **C-side training math and BPTT (`train.h`, `ops.h`, `tape.h`, `minibatch.h`,
  `loss.h`, `init.h`, `schedule.h`, `stdp_graph.h`):**
  - Named surrogate gradients (`fast_sigmoid` and `atan`, with no silent
    default) and backward ops for `Conv2d`, `Conv1d`, `Affine`, `Linear`,
    `Flatten`, `AvgPool2d`, `SumPool2d`, `Scale`, `Threshold`, `ReLU`, `LI`,
    `LIF`, `IF`, and `CubaLIF`.
  - Graph-level BPTT tape (`tape.h`) retaining per-step activations and neuron
    state, unrolling `Delay` and neuron recurrence, matching `nir_runtime_run`
    bit for bit, and finite-difference verified on smooth topologies including
    dense layers separated by `ReLU`.
  - SGD (with optional momentum and L2 weight decay) and Adam optimizers,
    softmax cross-entropy, MSE, and spike-count cross-entropy losses,
    step/cosine/exponential LR schedules mirroring PyTorch, and
    uniform/Xavier/He weight initializers.
  - Mini-batch mean loss/gradient reduction over a batch-1 loop with seeded
    Fisher-Yates epoch shuffling (`minibatch.h`).
  - Pair-based STDP (`train.h`) and a graph-bound adapter (`stdp_graph.h`)
    that updates loaded `Affine` and `Linear` node weights from recorded
    pre/post spikes.
- **Training IO, checkpoints, and driver (`rng.h`, `encode.h`, `data.h`,
  `checkpoint.h`, `driver.h`):** Deterministic `splitmix64` RNG, spike encoders
  (rate, latency, delta, random, repeat), IDX MNIST image/label loading,
  versioned JSON checkpoints (v2 persists optional per-node SGD/Adam state for
  bit-identical resume while still loading v1 weight-only files) plus weight
  accessors and `nir_graph_export_summary`, and an end-to-end training driver
  demonstrated in [examples/mnist_train.c](examples/mnist_train.c).

### Known limitations

- **Dynamic allocation and freestanding C11:** Only `nir_runtime_run_workspace`
  (on its successful execution path after initialization) and `fixed_event.h`
  are allocation-free. JSON parsing, graph loading (`nir_graph_load`), runtime
  initialization (`nir_runtime_init`), the convenience `nir_runtime_run` API,
  and all training modules allocate with `malloc`/`calloc` and depend on hosted
  C11 headers (`<stdlib.h>`, `<stdio.h>`, `<math.h>`). Full freestanding-C11
  compatibility for bare-metal MCUs is not implemented.
- **Scalar kernels (no SIMD yet):** `Conv2d` uses portable 4×4 output tiles
  without SIMD vectorization. On the 128×128, 2-channel, 11-class `conv_net`
  check above, 16 timesteps took ~148 ms in C versus ~20 ms in PyTorch on the
  same desktop machine. SIMD and target-specific kernels remain future work.
- **Tensor and convolution constraints:** `nir_tensor_t` is batch-1 only with
  at most 3 dimensions (`NIR_TENSOR_MAX_DIMS == 3`). `Conv1d` and `Conv2d`
  support `groups=1` only, and `Conv1d` requires integer padding (string
  `"same"`/`"valid"` padding is rejected).
- **Spiking-neuron BPTT truncation:** Hard-reset `LIF`, `IF`, and `CubaLIF`
  carry zero gradient through the reset branch, and `CubaLIF` does not
  propagate cross-step synaptic-current gradients. Subtractive-reset `LIF`
  propagates through the immediate reset using the configured surrogate.

### Out of scope

- **General Curlee/JOE graph execution:** Only the narrow, allocation-free
  `fixed_event.h` ABI is integrated as the reference path for
  [curlee#316](https://github.com/w4ffl35/curlee/issues/316); loading arbitrary
  NIR graphs into JOE remains future work.
- **Specific hardware targets:** This repository targets portable C11 first;
  board- or MCU-specific ports belong in separate downstream scopes.

## Training

The driver wires the tested units into one loop; no Python or PyTorch is
involved at train time:

```text
IDX MNIST (data.h) → encode (encode.h: repeat/rate)
  → tape forward (tape.h, unprimed per sample)
  → cross-entropy (train.h) → tape backward
  → minibatch mean (minibatch.h) → SGD/Adam step
  → checkpoint with optimizer state (checkpoint.h)
```

Build and run the worked example (tiny 2×2, 3-sample fixture,
4-step LI network, 20 Adam epochs):

```sh
cmake -S . -B build
cmake --build build --parallel
./build/examples/mnist_train \
  examples/mnist_tiny_graph.json \
  tests/fixtures/mnist_tiny_images.idx \
  tests/fixtures/mnist_tiny_labels.idx \
  /tmp/mnist_tiny_checkpoint.json 20
```

Expected output (deterministic from seed 7): initial loss ~2.39 at 0.000
accuracy, falling to ~1.16 at 0.667 accuracy by epoch 20, saving a v2
checkpoint with `step 40` (2 batches × 20 epochs). `tests/test_driver.c`
asserts the same run beats its initial loss by 0.5 and resumes bit-identically
from the saved checkpoint.

The training binary has no Python dependency. CI runs `mnist_train` via `ctest`
and again with Python removed from `PATH` (`PATH=/nonexistent` on Ubuntu, and
only `System32`/`SystemRoot` on Windows). The Python scripts under `tools/` are
used only to regenerate committed test fixtures (`export_fixture.py`,
`encode_golden.py`, `make_mnist_fixture.py`) or to merge C checkpoint weights
back into a `graph_summary` JSON (`patch_nir_weights.py`).

## Building and testing

Requires CMake >= 3.20 and a C11 compiler.

```sh
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

If you have `just` installed, `just setup`, `just build`, `just test`, and
`just ci` wrap the same CMake/CTest workflow.

CI runs Debug and Release builds on Ubuntu and Windows (MSVC), plus an
AddressSanitizer/UBSan pass on Ubuntu.

`tests/fixtures/` is committed and kept small for manual inspection.
Regenerate the NIR graph/IO fixtures with `tools/export_fixture.py` (requires a
Python environment with `spikeforge[nir]` installed on `PYTHONPATH`) if
reference interpreter semantics change; `tools/encode_golden.py` and
`tools/make_mnist_fixture.py` use only the Python standard library.

## Minimal example

Load a `graph_summary()`-shaped NIR JSON export and run it through the
caller-owned workspace API. Every fallible call returns `0` and sets a
caller-owned `error` message on failure (including an explicit
`unsupported node kind` error for unimplemented node kinds):

```c
#include <stdlib.h>

#include "nir_c_runtime/graph.h"
#include "nir_c_runtime/json.h"
#include "nir_c_runtime/runtime.h"
#include "nir_c_runtime/tensor.h"

char *error = NULL;
json_value_t *json = json_parse(text, &error);      /* graph JSON */
nir_graph_t graph = {0};
if (json != NULL && nir_graph_load(json, &graph, &error)) {
    nir_runtime_t rt;
    if (nir_runtime_init(&rt, &graph, &error)) {    /* schedule once */
        /* ... bind caller-owned storage into `ws` and `out` (see runtime.h) ... */
        if (nir_runtime_run_workspace(&rt, frames, num_steps, &ws, &out, &error)) {
            /* time-averaged Output in out.data[0..out.size) */
        }
        nir_runtime_free(&rt);
    }
}
free(error);
nir_graph_free(&graph);
json_free(json);
```

See [docs/usage.md](docs/usage.md) for a fuller load-and-run example and a
header/API map, and [examples/mnist_train.c](examples/mnist_train.c) for the
complete C training program.

## Related projects

- [spikeforge](https://github.com/Capsize-Games/spikeforge): trains spiking
  networks and exports the NIR graphs this runtime executes.
- [spikeforge-targets](https://github.com/Capsize-Games/spikeforge-targets):
  declares the quantization schemes whose int8/uint8 weights this runtime
  dequantizes at graph load.
- [NIR](https://github.com/neuromorphs/NIR): the Neuromorphic Intermediate
  Representation graph format both projects build on.

## Community

- Questions and discussion: [Discord](https://capsizegames.com/discord).
- Bug reports and feature ideas:
  [open an issue](https://github.com/Capsize-Games/nir-c-runtime/issues)
  (see [CONTRIBUTING.md](CONTRIBUTING.md) for setup and gates).
- Security problems: private reporting only (see [SECURITY.md](SECURITY.md)).

## Citing

If `nir-c-runtime` is useful in your research or deployment, please cite it
using [CITATION.cff](CITATION.cff) (GitHub renders a "Cite this repository"
button from it automatically). To cite the spikeforge toolkit that trains and
exports the models this runtime executes, see
[spikeforge's CITATION.cff](https://github.com/Capsize-Games/spikeforge/blob/main/CITATION.cff).

## License

BSD-3-Clause (matching spikeforge). See [LICENSE](LICENSE).
