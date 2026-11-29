# Usage

Minimal load-and-run for a `graph_summary()`-shaped NIR JSON export (the
format `spikeforge.nir_bridge.exporter.graph_summary` writes). The full
worked program is `examples/mnist_train.c`; error handling here is
abbreviated with `goto fail` for clarity.

```c
#include <stdio.h>
#include <stdlib.h>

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

    /* `frames[0..num_steps)` are shaped exactly like the graph Input's
     * first consumer expects; the readout is the time-averaged Output. */
    nir_tensor_t frames = nir_tensor_alloc(shape, ndim);
    nir_tensor_t readout = {0};
    if (!nir_runtime_run(&rt, &frames, num_steps, &readout, &error)) {
        fprintf(stderr, "run: %s\n", error);
        goto fail;
    }
    /* ... use readout.data[0..readout.size) ... */
    nir_tensor_free(&readout);
    nir_runtime_free(&rt);
    nir_graph_free(&graph);
    json_free(json);
    return 0;
fail:
    free(error);
    return 1;
}
```

Every fallible call returns `0` and sets `error` to a caller-owned message
on failure — including a named "unsupported node kind" error for graph
kinds this runtime does not implement.

For allocation-free execution on constrained targets, bind caller-owned
storage with `nir_tensor_bind` and call `nir_runtime_run_workspace`
instead; see `runtime.h`.

## Header / API map

| Header | What it owns |
|---|---|
| `json.h` | Minimal JSON parser for graph exports (`json_parse`, `json_free`) |
| `graph.h` | Loaded NIR graph (`nir_graph_load`, `nir_graph_free`, `nir_graph_find`) |
| `tensor.h` | Dense float tensors (`nir_tensor_alloc/bind/clone/free`) |
| `runtime.h` | Inference: schedule once, run per sample (`nir_runtime_init/run/free`, workspace variant) |
| `fixed_event.h` | Allocation-free single-output event-module ABI |
| `train.h` | C-side training math: surrogate gradients, losses, SGD/Adam |
| `tape.h` | Graph-level BPTT tape over per-step activations and neuron state |
| `minibatch.h` | Mean loss/gradient reduction, seeded epoch shuffling |
| `rng.h`, `encode.h`, `data.h` | Seeded RNG, spike encoders, IDX MNIST loading |
| `checkpoint.h` | Versioned checkpoint save/load with optimizer state |
| `init.h`, `schedule.h`, `loss.h` | Weight initializers, LR schedules, extra losses |
| `driver.h` | End-to-end C training driver (see `examples/mnist_train.c`) |
| `stdp_graph.h` | Graph-bound STDP adapter over recorded pre/post spikes |
