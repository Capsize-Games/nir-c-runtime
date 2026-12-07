# Usage

Minimal load-and-run for a `graph_summary()`-shaped NIR JSON export (the
format `spikeforge.nir_bridge.exporter.graph_summary` writes). The full
worked training program is [examples/mnist_train.c](../examples/mnist_train.c);
error cleanup here is abbreviated with `goto fail` for clarity.

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nir_c_runtime/graph.h"
#include "nir_c_runtime/json.h"
#include "nir_c_runtime/runtime.h"
#include "nir_c_runtime/tensor.h"

int main(int argc, char **argv) {
    /* ... read argv[1] (graph JSON) into NUL-terminated `text` ... */
    char *text = NULL; /* filled by the caller */
    char *error = NULL;
    json_value_t *json = json_parse(text, &error);
    if (json == NULL) { fprintf(stderr, "parse: %s\n", error); goto fail; }

    nir_graph_t graph;
    memset(&graph, 0, sizeof(graph));
    if (!nir_graph_load(json, &graph, &error)) {
        fprintf(stderr, "load: %s\n", error);
        goto fail;
    }

    nir_runtime_t rt; /* must outlive the run; `graph` must outlive `rt` */
    if (!nir_runtime_init(&rt, &graph, &error)) {
        fprintf(stderr, "schedule: %s\n", error);
        goto fail;
    }

    /* `frames[0..NUM_STEPS)` are shaped as the graph Input's first consumer
     * expects; the readout is the time-averaged Output. */
    enum { NUM_STEPS = 4 };
    nir_tensor_t frames[NUM_STEPS];
    for (size_t t = 0; t < NUM_STEPS; t++) {
        frames[t] = nir_tensor_alloc(shape, ndim);
        /* ... populate frames[t].data[0..frames[t].size) ... */
    }
    nir_tensor_t readout = {0};
    if (!nir_runtime_run(&rt, frames, NUM_STEPS, &readout, &error)) {
        fprintf(stderr, "run: %s\n", error);
        goto fail;
    }
    /* ... use readout.data[0..readout.size) ... */
    for (size_t t = 0; t < NUM_STEPS; t++) {
        nir_tensor_free(&frames[t]);
    }
    nir_tensor_free(&readout);
    nir_runtime_free(&rt);
    nir_graph_free(&graph);
    json_free(json);
    free(text);
    return 0;
fail:
    free(error);
    return 1;
}
```

Every fallible call returns `0` and sets `error` to a caller-owned message
on failure, including an explicit `unsupported node kind` error for graph
kinds this runtime does not implement.

For allocation-free execution on constrained targets, bind caller-owned
storage with `nir_tensor_bind` and call `nir_runtime_run_workspace`
instead; see [runtime.h](../include/nir_c_runtime/runtime.h) and
[tests/test_workspace.c](../tests/test_workspace.c).

## Header / API map

All public headers live under `include/nir_c_runtime/`.

| Header | What it owns |
|---|---|
| `json.h` | Minimal JSON parser for graph exports (`json_parse`, `json_free`) |
| `graph.h` | Loaded NIR graph (`nir_graph_load`, `nir_graph_free`, `nir_graph_find`) |
| `tensor.h` | Dense float tensors (`nir_tensor_alloc`, `nir_tensor_bind`, `nir_tensor_clone`, `nir_tensor_copy_into`, `nir_tensor_free`) |
| `ops.h` | Per-node forward ops (`nir_op_*` and `*_into`), surrogate derivatives, and single-step backward ops |
| `runtime.h` | Inference: schedule once, run per sample (`nir_runtime_init`, `nir_runtime_run`, `nir_runtime_run_workspace`, `nir_runtime_workspace_reset`, `nir_runtime_free`) |
| `fixed_event.h` | Allocation-free, integer-only single-output event-module ABI and guard helpers |
| `train.h` | C-side training math: surrogate name resolution, cross-entropy, SGD/Adam, pair-based STDP |
| `tape.h` | Graph-level BPTT tape over per-step activations and neuron state |
| `minibatch.h` | Mean loss/gradient reduction and seeded Fisher-Yates epoch shuffling |
| `rng.h`, `encode.h`, `data.h` | Deterministic `splitmix64` RNG, spike encoders, IDX MNIST loading |
| `checkpoint.h` | Versioned JSON checkpoint save/load with optimizer state, weight accessors, and `nir_graph_export_summary` |
| `init.h`, `schedule.h`, `loss.h` | Weight initializers, LR schedules, MSE and spike-count losses |
| `driver.h` | End-to-end C training driver (see [examples/mnist_train.c](../examples/mnist_train.c)) |
| `stdp_graph.h` | Graph-bound STDP adapter for `Affine` and `Linear` nodes over recorded pre/post spikes |
