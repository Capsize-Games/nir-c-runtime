/* Closed-form conformance vectors folded in from the nir-conformance
 * suite (meta.json per vector: atol 1e-6, rtol 1e-5). This runtime is
 * float32, so float64-accurate expectations are asserted with a 1e-5
 * absolute tolerance via CHECK_NEAR.
 *
 * Vectors:
 *   1. affine_with_bias   W=[[1,2,3],[0.5,-1,0.25]], b=[7,-9],
 *                         x=[1,2,3] -> [21,-9.75]
 *   2. affine_zero_bias   same W, b=[0,0] -> [14,-0.75]
 *   3. linear_no_bias     x=[2,-1] -> [5,-3,1.5], with
 *                         W=[[3,1],[-1,1],[1,0.5]] below (3x2). That W
 *                         satisfies W@x == expected exactly; the
 *                         published expected vector [5,-3,1.5] is the
 *                         contract being checked.
 *   4. li_forward_euler   20 steps of ten 1.0 then ten 0.0 under the
 *                         li-forward-euler-v0 profile
 *                         v += 0.1*((v_leak-v) + r*I), v0 = v_leak = 0,
 *                         r = 1 (i.e. v = 0.9*v_prev + 0.1*I).
 *
 * LI discretisation equivalence: this runtime's LI op is exponential
 * Euler / zero-order hold, v = v_leak + (v_prev-v_leak)*decay
 * + r*(1-decay)*I with decay = exp(-1/tau). Choosing
 * tau = -1/ln(0.9) = 9.49122142791748 gives decay = 0.9, hence
 * r*(1-decay) = 0.1 at r = 1 and v_leak = 0, which is exactly the
 * forward-Euler profile recurrence above. The profile is therefore
 * reproduced by the ZOH op at that tau, and both the op-level loop
 * and the graph-level stepped run are checked against the published
 * expected sequence.
 */
#include "nir_c_runtime/graph.h"
#include "nir_c_runtime/json.h"
#include "nir_c_runtime/ops.h"
#include "nir_c_runtime/runtime.h"
#include "test_util.h"

#include <string.h>

static const float li_expected[20] = {
    0.1f, 0.19f, 0.271f, 0.3439f, 0.40951f, 0.468559f, 0.5217031f,
    0.56953279f, 0.61257951f, 0.65132156f, 0.5861894f, 0.52757046f,
    0.47481342f, 0.42733208f, 0.38459887f, 0.34613898f, 0.31152508f,
    0.28037257f, 0.25233532f, 0.22710179f
};
#define LI_TAU_EQUIV 9.49122142791748f /* -1/ln(0.9), see header */

static void load_ok(const char *text, nir_graph_t *graph,
                    json_value_t **json_out) {
    char *error = NULL;
    json_value_t *json = json_parse(text, &error);
    CHECK(json != NULL && error == NULL);
    CHECK(nir_graph_load(json, graph, &error));
    CHECK(error == NULL);
    *json_out = json;
}

/* Run one frame through a freshly loaded graph and check the readout. */
static void check_graph_single(const char *text, const float *x,
                               size_t nx, const float *expected,
                               size_t nexp) {
    char *error = NULL;
    nir_graph_t graph;
    json_value_t *json = NULL;
    load_ok(text, &graph, &json);
    size_t shape[1] = {nx};
    nir_tensor_t frame = nir_tensor_alloc(shape, 1);
    CHECK(frame.data != NULL);
    memcpy(frame.data, x, nx * sizeof(float));
    nir_runtime_t rt;
    CHECK(nir_runtime_init(&rt, &graph, &error));
    nir_tensor_t readout = {0};
    CHECK(nir_runtime_run(&rt, &frame, 1, &readout, &error));
    CHECK(readout.size == nexp);
    for (size_t i = 0; i < nexp; i++) {
        CHECK_NEAR(readout.data[i], expected[i], 1e-5);
    }
    nir_tensor_free(&readout);
    nir_runtime_free(&rt);
    nir_tensor_free(&frame);
    nir_graph_free(&graph);
    json_free(json);
}

static void test_affine_with_bias(void) {
    const char *text =
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{"
        "\"weight\":[[1,2,3],[0.5,-1,0.25]],\"bias\":[7,-9]}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"output\"}]}";
    const float x[3] = {1.0f, 2.0f, 3.0f};
    const float expected[2] = {21.0f, -9.75f};
    check_graph_single(text, x, 3, expected, 2);
}

static void test_affine_zero_bias(void) {
    const char *text =
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{"
        "\"weight\":[[1,2,3],[0.5,-1,0.25]],\"bias\":[0,0]}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"output\"}]}";
    const float x[3] = {1.0f, 2.0f, 3.0f};
    const float expected[2] = {14.0f, -0.75f};
    check_graph_single(text, x, 3, expected, 2);
}

static void test_linear_no_bias_graph(void) {
    const char *text =
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Linear\",\"params\":{"
        "\"weight\":[[3,1],[-1,1],[1,0.5]]}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"output\"}]}";
    const float x[2] = {2.0f, -1.0f};
    /* Published expected vector is the contract; W above gives
     * W@x = [6-1, -2-1, 2-0.5] = [5,-3,1.5] exactly. */
    const float expected[3] = {5.0f, -3.0f, 1.5f};
    check_graph_single(text, x, 2, expected, 3);
}

static void test_linear_no_bias_op(void) {
    static const float weight[6] = {3, 1, -1, 1, 1, 0.5f};
    nir_linear_params_t params = {
        .out_features = 3, .in_features = 2, .weight = (float *)weight,
        .weight_i8 = NULL, .weight_scale = 1.0f,
        .weight_zero_point = 0,
    };
    size_t shape[1] = {2};
    nir_tensor_t input = nir_tensor_alloc(shape, 1);
    CHECK(input.data != NULL);
    input.data[0] = 2.0f;
    input.data[1] = -1.0f;
    nir_tensor_t out = nir_op_linear(&params, &input);
    CHECK(out.data != NULL && out.size == 3);
    const float expected[3] = {5.0f, -3.0f, 1.5f};
    for (size_t i = 0; i < 3; i++) {
        CHECK_NEAR(out.data[i], expected[i], 1e-5);
    }
    nir_tensor_free(&out);
    nir_tensor_free(&input);
}

/* Op-level LI: nir_op_li_into loop retaining the membrane. First
 * step passes v_prev == NULL (treated as zeros, i.e. v0 = 0). */
static void test_li_forward_euler_op(void) {
    nir_li_params_t params = {.tau = LI_TAU_EQUIV, .r = 1.0f, .v_leak = 0.0f};
    size_t shape[1] = {1};
    float in_data[1] = {0}, prev_data[1] = {0}, out_data[1] = {0};
    nir_tensor_t input = {0}, prev = {0}, out = {0};
    CHECK(nir_tensor_bind(&input, in_data, 1, shape, 1));
    CHECK(nir_tensor_bind(&prev, prev_data, 1, shape, 1));
    CHECK(nir_tensor_bind(&out, out_data, 1, shape, 1));
    for (size_t t = 0; t < 20; t++) {
        in_data[0] = t < 10 ? 1.0f : 0.0f;
        CHECK(nir_op_li_into(&params, &input, t == 0 ? NULL : &prev, &out));
        CHECK_NEAR(out.data[0], li_expected[t], 1e-5);
        prev_data[0] = out_data[0];
    }
    nir_tensor_free(&out);
    nir_tensor_free(&prev);
    nir_tensor_free(&input);
}

/* Graph-level LI: Input->LI->Output stepped one frame per
 * nir_runtime_run call. State is retained in the runtime across
 * calls; each 1-step readout is that step's output because the
 * runtime time-averages over the steps of a single call. */
static void test_li_forward_euler_graph(void) {
    const char *text =
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"li\",\"kind\":\"LI\",\"params\":{"
        "\"tau\":9.49122142791748,\"r\":1,\"v_leak\":0}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"li\"},"
        "{\"source\":\"li\",\"target\":\"output\"}]}";
    char *error = NULL;
    nir_graph_t graph;
    json_value_t *json = NULL;
    load_ok(text, &graph, &json);
    size_t shape[1] = {1};
    nir_tensor_t frames[20];
    for (size_t t = 0; t < 20; t++) {
        frames[t] = nir_tensor_alloc(shape, 1);
        CHECK(frames[t].data != NULL);
        frames[t].data[0] = t < 10 ? 1.0f : 0.0f;
    }
    nir_runtime_t rt;
    CHECK(nir_runtime_init(&rt, &graph, &error));
    for (size_t t = 0; t < 20; t++) {
        nir_tensor_t readout = {0};
        CHECK(nir_runtime_run(&rt, &frames[t], 1, &readout, &error));
        CHECK(readout.size == 1);
        CHECK_NEAR(readout.data[0], li_expected[t], 1e-5);
        nir_tensor_free(&readout);
    }
    nir_runtime_free(&rt);
    for (size_t t = 0; t < 20; t++) {
        nir_tensor_free(&frames[t]);
    }
    nir_graph_free(&graph);
    json_free(json);
}

/* Sad cases: each JSON graph must be rejected at load with a named
 * error and a zeroed graph (the loader's established failure shape). */
static void expect_rejected(const char *text) {
    char *error = NULL;
    json_value_t *json = json_parse(text, &error);
    CHECK(json != NULL && error == NULL);
    nir_graph_t graph;
    CHECK(!nir_graph_load(json, &graph, &error));
    CHECK(error != NULL);
    CHECK(graph.nodes == NULL && graph.node_count == 0);
    nir_graph_free(&graph);
    json_free(json);
    free(error);
}

static void test_rejected_graphs(void) {
    /* LI tau must be positive (graph.c load_li): 0 and -1 rejected. */
    expect_rejected(
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"li\",\"kind\":\"LI\",\"params\":{"
        "\"tau\":0,\"r\":1,\"v_leak\":0}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"li\"},"
        "{\"source\":\"li\",\"target\":\"output\"}]}"
    );
    expect_rejected(
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"li\",\"kind\":\"LI\",\"params\":{"
        "\"tau\":-1,\"r\":1,\"v_leak\":0}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"li\"},"
        "{\"source\":\"li\",\"target\":\"output\"}]}"
    );
    /* Affine bias must have one value per output feature (2 here). */
    expect_rejected(
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Affine\",\"params\":{"
        "\"weight\":[[1,2,3],[0.5,-1,0.25]],\"bias\":[7]}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"output\"}]}"
    );
    /* Linear weight must be nonempty rectangular (graph.c
     * load_linear rejects out_features == 0 or in_features == 0). */
    expect_rejected(
        "{\"nodes\":["
        "{\"name\":\"input\",\"kind\":\"Input\",\"params\":{}},"
        "{\"name\":\"fc\",\"kind\":\"Linear\",\"params\":{\"weight\":[]}},"
        "{\"name\":\"output\",\"kind\":\"Output\",\"params\":{}}],"
        "\"edges\":[{\"source\":\"input\",\"target\":\"fc\"},"
        "{\"source\":\"fc\",\"target\":\"output\"}]}"
    );
}

int main(void) {
    test_affine_with_bias();
    test_affine_zero_bias();
    test_linear_no_bias_graph();
    test_linear_no_bias_op();
    test_li_forward_euler_op();
    test_li_forward_euler_graph();
    test_rejected_graphs();
    return 0;
}
