// nvcc -std=c++17 -arch=native -Isrc -Ivendor -Iraylib-5.5_linux_amd64/include \
//   -Xcompiler=-fopenmp -Xcompiler=-Wno-narrowing --diag-suppress=2361 \
//   tests/test_muon_padding.cu raylib-5.5_linux_amd64/lib/libraylib.a \
//   -lcublas -lcurand -lcusolver -lnccl -lnvidia-ml -lGL -o test_muon_padding
#define ENV_HEADER "../ocean/squared_continuous/squared_continuous.h"
#define PUFFER_ENV_NAME "squared_continuous"
#include "../src/pufferl.cu"

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(err));
        exit(1);
    }
}

int main() {
    Ini ini = {};
    puf_ini_load_env(&ini, PUFFER_ENV_NAME, 0, NULL);
    puf_ini_put(&ini, "base.async", "1");
    puf_ini_put(&ini, "vec.total_agents", "128");
    puf_ini_put(&ini, "policy.num_layers", "2");
    TrainContext ctx = {.world_size = 1};
    PuffeRL* p = create_pufferl(&ini, &ctx);
    Policy* pol = &p->policies[0];

    // Two logstd values leave padding before the batched recurrent matrices.
    // Identical gradients at their last elements must give identical updates.
    Float mw = pol->master_weights;
    check(cudaMemset(mw.data, 0, numel(mw.shape)*sizeof(float)));
    Prec* grads = ((MinGRUActivations*)p->train_activs.network)->wgrad_scratch;
    long last = numel(grads[0].shape) - 1;
    precision_t g = from_float(0.25f);
    for (int i = 0; i < 2; i++) {
        check(cudaMemcpy(grads[i].data + last, &g, sizeof(g), cudaMemcpyHostToDevice));
    }
    muon_step(&p->muon, mw, USE_BF16 ? pol->param.data : NULL, p->grad, 1.0f);
    rollouts(p);
    Prec* actor = ((MinGRUWeights*)p->actor_weights.network)->weights;
    precision_t tail[2];
    for (int i = 0; i < 2; i++) {
        check(cudaMemcpy(&tail[i], actor[i].data + last, sizeof(g), cudaMemcpyDeviceToHost));
    }
    close_pufferl(p);
    puf_ini_free(&ini);
    if (!(to_float(tail[0]) < 0 && to_float(tail[0]) == to_float(tail[1]))) {
        fprintf(stderr, "MinGRU tail updates: %g, %g\n", to_float(tail[0]), to_float(tail[1]));
        return 1;
    }
}
