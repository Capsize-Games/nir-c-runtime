/* Workspace inference parity on a stateful graph (LI + Delay):
 * allocating vs workspace execution, stepped vs chunked calls,
 * reset semantics, and negative workspace arguments. All per-step
 * sequences are compared with CHECK_NEAR at 1e-6.
 *
 * Graph (all tensors size 2):
 *   Input -> Affine(2x2 + bias) -> LI(tau=2, r=1, v_leak=0) -> Delay
 *   with Output summing LI (current) + Delay (previous LI).
 *
 * Delay-placement note: the plain chain LI->Delay->Output does NOT
 * run multi-step calls. On the first step the Delay is unprimed, so
 * sum_incoming contributes only a size-1 scalar zero and the Output
 * value is size 1; on the second step it is size 2, and the
 * run-level total accumulation rejects the shape change ("runtime
 * output shape changed" / "workspace output shape changed" --
 * verified empirically against this build). The direct LI->Output
 * edge keeps the Output size 2 on every step while the Delay still
 * carries the previous LI membrane, so LI + Delay state parity is
 * exercised exactly as intended. (test_workspace.c's Delay+LI
 * example avoids this only because its tensors are size 1, where
 * the scalar zero happens to match.)
 *
 * Chunking note: nir_runtime_run{,_workspace} return the
 * time-average over the steps of a single call, so a multi-step
 * chunk call cannot return per-step readouts. Chunk parity is
 * therefore asserted as: chunk average == mean of the per-step
 * readouts (from the stepped runs) over the same span.
 */
#include "nir_c_runtime/graph.h"
#include "nir_c_runtime/json.h"
#include "nir_c_runtime/runtime.h"
#include "test_util.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define PARITY_NODES 5
#define PARITY_STEPS 6
#define PARITY_SIZE 2

static const char *GRAPH_TEXT =
    "{\"nodes\":["
    "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
    "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{"
    "\"weight\":[[1,0.5],[-0.25,1]],\"bias\":[0.5,-1]}},"
    "{\"name\":\"li\",\"kind\":\"LI\",\"params\":{"
    "\"tau\":2,\"r\":1,\"v_leak\":0}},"
    "{\"name\":\"delay\",\"kind\":\"Delay\",\"params\":{}},"
    "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
    "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
    "{\"source\":\"fc\",\"target\":\"li\"},"
    "{\"source\":\"li\",\"target\":\"delay\"},"
    "{\"source\":\"delay\",\"target\":\"output\"},"
    "{\"source\":\"li\",\"target\":\"output\"}]}";

static const float FRAME_VALUES[PARITY_STEPS][PARITY_SIZE] = {
    {1.0f, 2.0f}, {-1.0f, 0.5f}, {0.0f, 0.0f},
    {2.0f, -1.0f}, {0.25f, 0.25f}, {-0.5f, 1.5f}
};

static void bind_vector(nir_tensor_t *tensor, float *data, size_t size) {
    size_t shape[1] = {size};
    CHECK(nir_tensor_bind(tensor, data, size, shape, 1));
}

static void make_frames(nir_tensor_t frames[PARITY_STEPS]) {
    size_t shape[1] = {PARITY_SIZE};
    for (size_t t = 0; t < PARITY_STEPS; t++) {
        frames[t] = nir_tensor_alloc(shape, 1);
        CHECK(frames[t].data != NULL);
        memcpy(frames[t].data, FRAME_VALUES[t],
               PARITY_SIZE * sizeof(float));
    }
}

static void free_frames(nir_tensor_t frames[PARITY_STEPS]) {
    for (size_t t = 0; t < PARITY_STEPS; t++) {
        nir_tensor_free(&frames[t]);
    }
}

/* Caller-owned workspace storage, bound exactly per test_workspace.c:
 * every entry bound to size-2 storage, syn_state NULL (no CubaLIF
 * node in this graph), node_capacity == node count. */
typedef struct {
    float values_data[PARITY_NODES][PARITY_SIZE];
    float li_data[PARITY_NODES][PARITY_SIZE];
    float delay_data[PARITY_NODES][PARITY_SIZE];
    float sum_data[PARITY_SIZE];
    float total_data[PARITY_SIZE];
    float readout_data[PARITY_SIZE];
    nir_tensor_t values[PARITY_NODES];
    nir_tensor_t li_state[PARITY_NODES];
    nir_tensor_t delay_buffer[PARITY_NODES];
    nir_tensor_t sum;
    nir_tensor_t total;
    nir_tensor_t readout;
    int li_primed[PARITY_NODES];
    int delay_primed[PARITY_NODES];
    nir_runtime_workspace_t ws;
} ws_storage_t;

static void ws_storage_init(ws_storage_t *s) {
    memset(s, 0, sizeof(*s));
    for (size_t i = 0; i < PARITY_NODES; i++) {
        bind_vector(&s->values[i], s->values_data[i], PARITY_SIZE);
        bind_vector(&s->li_state[i], s->li_data[i], PARITY_SIZE);
        bind_vector(&s->delay_buffer[i], s->delay_data[i], PARITY_SIZE);
    }
    bind_vector(&s->sum, s->sum_data, PARITY_SIZE);
    bind_vector(&s->total, s->total_data, PARITY_SIZE);
    bind_vector(&s->readout, s->readout_data, PARITY_SIZE);
    s->ws = (nir_runtime_workspace_t){
        .values = s->values,
        .li_state = s->li_state,
        .li_primed = s->li_primed,
        .syn_state = NULL,
        .delay_buffer = s->delay_buffer,
        .delay_primed = s->delay_primed,
        .sum = &s->sum,
        .total = &s->total,
        .node_capacity = PARITY_NODES,
    };
}

static void ws_storage_free(ws_storage_t *s) {
    nir_tensor_free(&s->readout);
    nir_tensor_free(&s->total);
    nir_tensor_free(&s->sum);
    for (size_t i = 0; i < PARITY_NODES; i++) {
        nir_tensor_free(&s->delay_buffer[i]);
        nir_tensor_free(&s->li_state[i]);
        nir_tensor_free(&s->values[i]);
    }
}

static void run_ws_ok(nir_runtime_t *rt, ws_storage_t *s,
                      const nir_tensor_t *frames, size_t count) {
    char *error = NULL;
    CHECK(nir_runtime_run_workspace(
        rt, frames, count, &s->ws, &s->readout, &error
    ));
    CHECK(error == NULL);
    CHECK(s->readout.size == PARITY_SIZE);
}

static void check_readout_near(const nir_tensor_t *readout,
                               const float expected[PARITY_SIZE]) {
    CHECK(readout->size == PARITY_SIZE);
    for (size_t i = 0; i < PARITY_SIZE; i++) {
        CHECK_NEAR(readout->data[i], expected[i], 1e-6);
    }
}

/* Mean of per-step readouts over [begin, begin+count) must match a
 * chunk call's time-averaged readout over the same span. */
static void check_chunk_mean(const nir_tensor_t *readout,
                             const float seq[PARITY_STEPS][PARITY_SIZE],
                             size_t begin, size_t count) {
    float mean[PARITY_SIZE] = {0, 0};
    for (size_t t = begin; t < begin + count; t++) {
        for (size_t i = 0; i < PARITY_SIZE; i++) {
            mean[i] += seq[t][i];
        }
    }
    for (size_t i = 0; i < PARITY_SIZE; i++) {
        mean[i] /= (float)count;
    }
    check_readout_near(readout, mean);
}

static void load_parity_graph(nir_graph_t *graph, json_value_t **json_out) {
    char *error = NULL;
    json_value_t *json = json_parse(GRAPH_TEXT, &error);
    CHECK(json != NULL && error == NULL);
    CHECK(nir_graph_load(json, graph, &error));
    CHECK(graph->node_count == PARITY_NODES);
    *json_out = json;
}

/* (a) Allocating runtime, stepped 1 frame per nir_runtime_run call;
 * state retained in the runtime across calls. */
static void run_allocating_stepped(const nir_graph_t *graph,
                                   nir_tensor_t frames[PARITY_STEPS],
                                   float seq[PARITY_STEPS][PARITY_SIZE]) {
    char *error = NULL;
    nir_runtime_t rt;
    CHECK(nir_runtime_init(&rt, graph, &error));
    for (size_t t = 0; t < PARITY_STEPS; t++) {
        nir_tensor_t readout = {0};
        CHECK(nir_runtime_run(&rt, &frames[t], 1, &readout, &error));
        CHECK(readout.size == PARITY_SIZE);
        memcpy(seq[t], readout.data, PARITY_SIZE * sizeof(float));
        nir_tensor_free(&readout);
    }
    nir_runtime_free(&rt);
}

/* (b) Workspace runtime, stepped 1 frame per call, NO reset between
 * calls: per-step readouts must match the allocating sequence. */
static void run_workspace_stepped(const nir_graph_t *graph,
                                  nir_tensor_t frames[PARITY_STEPS],
                                  float seq[PARITY_STEPS][PARITY_SIZE],
                                  ws_storage_t *keep) {
    char *error = NULL;
    nir_runtime_t rt;
    CHECK(nir_runtime_init(&rt, graph, &error));
    ws_storage_init(keep);
    for (size_t t = 0; t < PARITY_STEPS; t++) {
        run_ws_ok(&rt, keep, &frames[t], 1);
        memcpy(seq[t], keep->readout.data, PARITY_SIZE * sizeof(float));
    }
    nir_runtime_free(&rt);
    /* `keep` stays primed: the caller exercises reset on it. */
}

/* (c) Workspace chunked at `split` (chunk1 = [0,split), chunk2 =
 * [split,6), no reset between): each chunk's time-averaged readout
 * must equal the mean of the per-step readouts over that span. */
static void run_workspace_chunked(const nir_graph_t *graph,
                                  nir_tensor_t frames[PARITY_STEPS],
                                  const float seq[PARITY_STEPS][PARITY_SIZE],
                                  size_t split) {
    char *error = NULL;
    nir_runtime_t rt;
    CHECK(nir_runtime_init(&rt, graph, &error));
    ws_storage_t s;
    ws_storage_init(&s);
    run_ws_ok(&rt, &s, frames, split);
    check_chunk_mean(&s.readout, seq, 0, split);
    run_ws_ok(&rt, &s, &frames[split], PARITY_STEPS - split);
    check_chunk_mean(&s.readout, seq, split, PARITY_STEPS - split);
    ws_storage_free(&s);
    nir_runtime_free(&rt);
}

static void test_full_run_matches_stepped_mean(
    const nir_graph_t *graph, nir_tensor_t frames[PARITY_STEPS],
    const float seq[PARITY_STEPS][PARITY_SIZE]
) {
    char *error = NULL;
    nir_runtime_t rt;
    CHECK(nir_runtime_init(&rt, graph, &error));
    nir_tensor_t readout = {0};
    CHECK(nir_runtime_run(&rt, frames, PARITY_STEPS, &readout, &error));
    check_chunk_mean(&readout, seq, 0, PARITY_STEPS);
    nir_tensor_free(&readout);
    nir_runtime_free(&rt);
}

static void test_workspace_reset(const nir_graph_t *graph,
                                 nir_tensor_t frames[PARITY_STEPS],
                                 ws_storage_t *used) {
    char *error = NULL;
    size_t li = nir_graph_find(graph, "li");
    size_t delay = nir_graph_find(graph, "delay");
    CHECK(li != SIZE_MAX && delay != SIZE_MAX);
    /* The stepped run left both state flags primed. */
    CHECK(used->li_primed[li] == 1 && used->delay_primed[delay] == 1);
    nir_runtime_workspace_reset(&used->ws);
    for (size_t i = 0; i < PARITY_NODES; i++) {
        CHECK(used->li_primed[i] == 0);
        CHECK(used->delay_primed[i] == 0);
    }
    /* Rerun the first 2 frames on the reset workspace... */
    nir_runtime_t rt;
    CHECK(nir_runtime_init(&rt, graph, &error));
    run_ws_ok(&rt, used, frames, 2);
    float reset_avg[PARITY_SIZE];
    memcpy(reset_avg, used->readout.data, PARITY_SIZE * sizeof(float));
    /* ...and compare against a fresh workspace on the same span. */
    ws_storage_t fresh;
    ws_storage_init(&fresh);
    run_ws_ok(&rt, &fresh, frames, 2);
    check_readout_near(&fresh.readout, reset_avg);
    ws_storage_free(&fresh);
    nir_runtime_free(&rt);
    /* Reset is a safe no-op on a NULL workspace and on a workspace
     * whose primed arrays are NULL (early return in runtime.c). */
    nir_runtime_workspace_reset(NULL);
    nir_runtime_workspace_t empty = {0};
    nir_runtime_workspace_reset(&empty);
    nir_runtime_workspace_t half = {.li_primed = used->li_primed};
    nir_runtime_workspace_reset(&half);
    /* No-op: the rerun primed the flag and the partial reset left
     * it untouched (delay_primed == NULL short-circuits reset). */
    CHECK(used->li_primed[li] == 1);
}

static void expect_ws_fail(nir_runtime_t *rt,
                           nir_runtime_workspace_t *ws,
                           const nir_tensor_t *frames, size_t count,
                           nir_tensor_t *readout) {
    char *error = NULL;
    CHECK(!nir_runtime_run_workspace(rt, frames, count, ws, readout,
                                     &error));
    CHECK(error != NULL);
    free(error);
}

static void test_workspace_negatives(const nir_graph_t *graph) {
    char *error = NULL;
    nir_runtime_t rt;
    CHECK(nir_runtime_init(&rt, graph, &error));
    ws_storage_t s;
    ws_storage_init(&s);
    nir_tensor_t frames[PARITY_STEPS];
    make_frames(frames);

    /* NULL workspace pointer. */
    expect_ws_fail(&rt, NULL, frames, 1, &s.readout);
    /* Workspace with sum == NULL (workspace_ready). */
    nir_runtime_workspace_t mutated = s.ws;
    mutated.sum = NULL;
    expect_ws_fail(&rt, &mutated, frames, 1, &s.readout);
    /* node_capacity smaller than the graph's node count. */
    mutated = s.ws;
    mutated.node_capacity = 1;
    expect_ws_fail(&rt, &mutated, frames, 1, &s.readout);
    /* NULL readout tensor. */
    expect_ws_fail(&rt, &s.ws, frames, 1, NULL);
    /* num_steps == 0: verified in runtime.c -- both run paths reject
     * it with "no steps to run" rather than succeeding vacuously. */
    expect_ws_fail(&rt, &s.ws, frames, 0, &s.readout);
    /* Dimension-mismatch frame ({3} vs the graph's size-2 tensors):
     * the input copy exceeds the bound input entry's capacity. */
    size_t bad_shape[1] = {3};
    nir_tensor_t bad = nir_tensor_alloc(bad_shape, 1);
    CHECK(bad.data != NULL);
    expect_ws_fail(&rt, &s.ws, &bad, 1, &s.readout);
    nir_tensor_free(&bad);
    /* Unbound workspace values entry (data == NULL) for the Input
     * node: the input copy into it fails. */
    size_t input = nir_graph_find(graph, "input");
    CHECK(input != SIZE_MAX);
    mutated = s.ws;
    float *saved = mutated.values[input].data;
    mutated.values[input].data = NULL;
    expect_ws_fail(&rt, &mutated, frames, 1, &s.readout);
    mutated.values[input].data = saved;

    free_frames(frames);
    ws_storage_free(&s);
    nir_runtime_free(&rt);
}

/* NaN frame element: the runtime performs no finiteness check on
 * frame data (tensor_valid checks shape/capacity only), so NaN
 * propagates through Affine and LI by IEEE arithmetic and the
 * readout is NaN. This documents propagation as-is; it does not
 * invent a rejection the runtime does not perform. */
static void test_nan_frame_propagates(const nir_graph_t *graph) {
    char *error = NULL;
    nir_runtime_t rt;
    CHECK(nir_runtime_init(&rt, graph, &error));
    ws_storage_t s;
    ws_storage_init(&s);
    size_t shape[1] = {PARITY_SIZE};
    nir_tensor_t frame = nir_tensor_alloc(shape, 1);
    CHECK(frame.data != NULL);
    frame.data[0] = NAN;
    frame.data[1] = 1.0f;
    CHECK(nir_runtime_run_workspace(&rt, &frame, 1, &s.ws, &s.readout,
                                    &error));
    CHECK(s.readout.size == PARITY_SIZE);
    CHECK(isnan(s.readout.data[0]));
    CHECK(isnan(s.readout.data[1]));
    nir_tensor_free(&frame);
    ws_storage_free(&s);
    nir_runtime_free(&rt);
}

int main(void) {
    nir_graph_t graph;
    json_value_t *json = NULL;
    load_parity_graph(&graph, &json);
    nir_tensor_t frames[PARITY_STEPS];
    make_frames(frames);

    float seq_alloc[PARITY_STEPS][PARITY_SIZE];
    float seq_ws[PARITY_STEPS][PARITY_SIZE];
    run_allocating_stepped(&graph, frames, seq_alloc);

    ws_storage_t stepped;
    run_workspace_stepped(&graph, frames, seq_ws, &stepped);
    for (size_t t = 0; t < PARITY_STEPS; t++) {
        for (size_t i = 0; i < PARITY_SIZE; i++) {
            CHECK_NEAR(seq_ws[t][i], seq_alloc[t][i], 1e-6);
        }
    }

    run_workspace_chunked(&graph, frames, seq_ws, 2);
    run_workspace_chunked(&graph, frames, seq_ws, 3);
    test_full_run_matches_stepped_mean(&graph, frames, seq_alloc);
    test_workspace_reset(&graph, frames, &stepped);
    ws_storage_free(&stepped);

    test_workspace_negatives(&graph);
    test_nan_frame_propagates(&graph);

    free_frames(frames);
    nir_graph_free(&graph);
    json_free(json);
    return 0;
}
