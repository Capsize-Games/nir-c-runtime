/* Three-factor reward-modulated STDP (R-STDP) unit and graph tests. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nir_c_runtime/checkpoint.h"
#include "nir_c_runtime/graph.h"
#include "nir_c_runtime/json.h"
#include "nir_c_runtime/stdp_graph.h"
#include "nir_c_runtime/train.h"
#include "test_util.h"

static nir_graph_t load_fixture(const char *path) {
    nir_graph_t graph;
    memset(&graph, 0, sizeof(graph));
    char *text = read_file(path);
    char *error = NULL;
    json_value_t *json = json_parse(text, &error);
    CHECK(error == NULL);
    CHECK(nir_graph_load(json, &graph, &error));
    CHECK(error == NULL);
    json_free(json);
    free(text);
    return graph;
}

static void test_zero_reward_and_decay(void) {
    char *error = NULL;
    nir_rstdp_t s;
    CHECK(nir_rstdp_init(
        &s, 3, 2, 2.0f, 2.0f, 4.0f, 0.01f, 0.012f, 0.5f, 0.0f, 1.0f, &error
    ));
    CHECK(error == NULL);
    float init_w[] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    CHECK(nir_rstdp_set_weight(&s, init_w));

    float pre1[] = {1.0f, 0.0f, 0.0f};
    float post1[] = {0.0f, 0.0f};
    CHECK(nir_rstdp_step(&s, pre1, post1, 0.0f));
    float pre2[] = {0.0f, 0.0f, 0.0f};
    float post2[] = {1.0f, 0.0f};
    CHECK(nir_rstdp_step(&s, pre2, post2, 0.0f));

    for (size_t i = 0; i < 6; i++) CHECK(s.weight[i] == 0.5f);
    double expected_e = 0.01 * exp(-0.5);
    CHECK_NEAR(s.eligibility[0], expected_e, 1e-7);

    float zero_pre[] = {0.0f, 0.0f, 0.0f};
    float zero_post[] = {0.0f, 0.0f};
    CHECK(nir_rstdp_step_eligibility(&s, zero_pre, zero_post));
    CHECK_NEAR(s.eligibility[0], expected_e * exp(-0.25), 1e-7);

    nir_rstdp_reset_traces(&s);
    CHECK(s.eligibility[0] == 0.0f);
    CHECK(s.pre_trace[0] == 0.0f);
    nir_rstdp_free(&s);
}

static void test_graph_roundtrip_and_sign_flip(void) {
    nir_graph_t g_pos = load_fixture("fixtures/lif_linear_graph.json");
    nir_graph_t g_neg = load_fixture("fixtures/lif_linear_graph.json");
    char *error = NULL;
    nir_rstdp_graph_t b_pos, b_neg;
    CHECK(nir_rstdp_graph_bind(
        &b_pos, &g_pos, "fc2", 2.0f, 2.0f, 10.0f, 0.02f, 0.01f, 0.5f,
        -2.0f, 2.0f, &error
    ));
    CHECK(error == NULL);
    CHECK(nir_rstdp_graph_bind(
        &b_neg, &g_neg, "fc2", 2.0f, 2.0f, 10.0f, 0.02f, 0.01f, 0.5f,
        -2.0f, 2.0f, &error
    ));
    CHECK(error == NULL);

    const float *w0 = NULL;
    const float *b0 = NULL;
    size_t wn = 0, bn = 0;
    CHECK(nir_graph_get_weights(&g_pos, "fc2", &w0, &wn, &b0, &bn));
    float orig = w0[0];

    float pre1[] = {1.0f, 0.0f, 0.0f};
    float post1[] = {0.0f, 0.0f};
    float pre2[] = {0.0f, 0.0f, 0.0f};
    float post2[] = {1.0f, 0.0f};
    CHECK(nir_rstdp_graph_step_eligibility(&b_pos, pre1, post1));
    CHECK(nir_rstdp_graph_step_eligibility(&b_pos, pre2, post2));
    CHECK(nir_rstdp_graph_apply_reward(&b_pos, 1.0f));
    CHECK(nir_rstdp_graph_step_eligibility(&b_neg, pre1, post1));
    CHECK(nir_rstdp_graph_step_eligibility(&b_neg, pre2, post2));
    CHECK(nir_rstdp_graph_apply_reward(&b_neg, -1.0f));

    const float *wp = NULL, *wnp = NULL, *bp = NULL, *bnp = NULL;
    CHECK(nir_graph_get_weights(&g_pos, "fc2", &wp, &wn, &bp, &bn));
    CHECK(nir_graph_get_weights(&g_neg, "fc2", &wnp, &wn, &bnp, &bn));
    CHECK(wp[0] > orig);
    CHECK(wnp[0] < orig);
    CHECK_NEAR(wp[0] - orig, orig - wnp[0], 1e-6);

    /* Non-finite modulator rejected cleanly. */
    CHECK(!nir_rstdp_graph_apply_reward(&b_pos, (float)INFINITY));
    CHECK(!nir_rstdp_graph_step(&b_pos, pre1, post1, (float)NAN));

    nir_rstdp_graph_free(&b_pos);
    nir_rstdp_graph_free(&b_neg);
    nir_graph_free(&g_pos);
    nir_graph_free(&g_neg);
}

int main(void) {
    test_zero_reward_and_decay();
    test_graph_roundtrip_and_sign_flip();
    return 0;
}
