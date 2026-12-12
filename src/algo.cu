// PufferNet model API + architecture
// Writing custom nets in 4.0+ requires a fair bit of code because you are
// responsible for defining your own activation and gradient buffers.
// You usually only ever need a custom Encoder.
typedef void (*init_weights_fn)(void* weights, ulong* seed, cudaStream_t stream);
typedef void (*reg_params_fn)(void* weights, Allocator* alloc);
typedef void (*reg_train_fn)(void* weights, void* buf, Allocator* acts, Allocator* grads, int B_TT);
typedef void (*reg_rollout_fn)(void* weights, void* buf, Allocator* alloc, int B);
typedef void* (*create_weights_fn)(void* self);
typedef Prec (*forward_fn)(void* weights, void* activations, Prec input, cudaStream_t stream);
typedef void (*encoder_backward_fn)(void* weights, void* activations,
    Prec grad, cudaStream_t stream);
typedef Prec (*decoder_backward_fn)(void* weights, void* activations,
    Float grad_logits, Float grad_logstd, Float grad_value, cudaStream_t stream);
typedef Prec (*network_forward_fn)(void* weights, Prec x,
    Prec state, void* activations, cudaStream_t stream);
typedef Prec (*network_forward_train_fn)(void* weights, Prec x,
    Prec state, Prec terminals, void* activations, int agent_off,
    cudaStream_t stream);
typedef Prec (*network_backward_fn)(void* weights,
    Prec grad, void* activations, cudaStream_t stream);

struct Encoder {
    forward_fn forward;
    encoder_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int in_dim, out_dim;
    size_t activation_size;  // sizeof(EncoderActivations) or custom override
};

struct EncoderWeights {
    Prec weight;
    int in_dim, out_dim;
};

struct EncoderActivations {
    Prec out, saved_input, wgrad_scratch;
};

struct Decoder {
    forward_fn forward;
    decoder_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int hidden_dim, output_dim;
    bool continuous;
    size_t activation_size;
};

struct DecoderWeights {
    Prec weight, logstd;
    int hidden_dim, output_dim;
    bool continuous;
};

struct DecoderActivations {
    Prec out, grad_out, saved_input, grad_input, wgrad_scratch, logstd_scratch;
};

struct Network {
    network_forward_fn forward;
    network_forward_train_fn forward_train;
    network_backward_fn backward;
    init_weights_fn init_weights;
    reg_params_fn reg_params;
    reg_train_fn reg_train;
    reg_rollout_fn reg_rollout;
    create_weights_fn create_weights;
    int hidden, num_layers, horizon;
};

// Side-stream dW (mm_tn) overlaps dX (mm_nn) on main during linear bwd.
thread_local cudaEvent_t g_main_ready = NULL;
thread_local cudaStream_t g_dw_stream = NULL;
thread_local cudaEvent_t g_dw_done = NULL;

// Concurrent streams need separate scratch buffers.
struct CublasStream {
    cudaStream_t stream;
    cublasHandle_t handle;
    void* workspace;
};
constexpr int CUBLAS_MAX_STREAMS = 8;
thread_local CublasStream g_cublas_streams[CUBLAS_MAX_STREAMS];
thread_local int g_num_cublas_streams = 0;

// Initialize on the calling thread before capturing any GEMMs on this stream.
void cublas_init_stream(cudaStream_t stream) {
    assert(g_num_cublas_streams < CUBLAS_MAX_STREAMS);
    const size_t ws_bytes = 4 * 1024 * 1024;
    CublasStream* cs = &g_cublas_streams[g_num_cublas_streams++];
    cs->stream = stream;
    cublasCreate(&cs->handle);
    cudaMalloc(&cs->workspace, ws_bytes);
    // Set the stream first: cublasSetStream resets the workspace.
    cublasSetStream(cs->handle, stream);
    cublasSetWorkspace(cs->handle, cs->workspace, ws_bytes);
    cublasSetMathMode(cs->handle, CUBLAS_DEFAULT_MATH);
}

static cublasHandle_t cublas_handle(cudaStream_t stream) {
    int i = 0;
    while (i < g_num_cublas_streams && g_cublas_streams[i].stream != stream) i++;
    assert(i < g_num_cublas_streams);
    return g_cublas_streams[i].handle;
}

void cublas_init_handle() {
    // Evaluation creates another trainer on this thread with new streams.
    g_num_cublas_streams = 0;
    cublas_init_stream(0);
    cudaStreamCreateWithFlags(&g_dw_stream, cudaStreamNonBlocking);
    cublas_init_stream(g_dw_stream);
    cudaEventCreateWithFlags(&g_dw_done, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&g_main_ready, cudaEventDisableTiming);
}

// Dense row-major GEMM: C = alpha * op_a(A) @ op_b(B) + beta * C
static void cublasGemmExDense(cublasOperation_t op_a, cublasOperation_t op_b,
        int M, int N, int K, void* A, void* B, void* C,
        cudaStream_t stream, float alpha = 1.0f, float beta = 0.0f) {
    int lda = (op_a == CUBLAS_OP_N) ? K : M;
    int ldb = (op_b == CUBLAS_OP_N) ? N : K;
    cublasGemmEx(cublas_handle(stream), op_b, op_a, N, M, K, &alpha,
        B, CUBLAS_PRECISION, ldb, A, CUBLAS_PRECISION, lda, &beta,
        C, CUBLAS_PRECISION, N, CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
}

// Strided batched row-major GEMM for Muon Newton-Schulz (beta = 0).
static void cublas_gemm_batched(cublasOperation_t op_a, cublasOperation_t op_b,
        int M, int N, int K, void* A, void* B, void* C,
        int batch, cudaStream_t stream, float alpha) {
    int lda = (op_a == CUBLAS_OP_N) ? K : M;
    int ldb = (op_b == CUBLAS_OP_N) ? N : K;
    float beta = 0.0f;
    cublasGemmStridedBatchedEx(cublas_handle(stream), op_b, op_a, N, M, K,
        &alpha, B, CUBLAS_PRECISION, ldb, (long)K*N,
        A, CUBLAS_PRECISION, lda, (long)M*K,
        &beta, C, CUBLAS_PRECISION, N, (long)M*N,
        batch, CUBLAS_COMPUTE, CUBLAS_GEMM_DEFAULT);
}

// out(...,N) = alpha * a(...,K) @ b(N,K)^T + beta * out: leading dims folded into M
void puf_mm(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int K = a->shape[ndim(a->shape)-1];
    int N = b->shape[ndim(b->shape)-2];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_T, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// out(M,N) = alpha * a(...,M)^T @ b(...,N) + beta * out: leading dims folded into K
void puf_mm_tn(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = a->shape[ndim(a->shape)-1];
    int K = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int N = b->shape[ndim(b->shape)-1];
    cublasGemmExDense(CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// out(...,N) = alpha * a(...,K) @ b(K,N) + beta * out: leading dims folded into M
void puf_mm_nn(Prec* a, Prec* b, Prec* out, cudaStream_t stream,
        float alpha = 1.0f, float beta = 0.0f) {
    int M = batch_size(a->shape) * a->shape[ndim(a->shape)-2];
    int K = a->shape[ndim(a->shape)-1];
    int N = b->shape[ndim(b->shape)-1];
    cublasGemmExDense(CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
        a->data, b->data, out->data, stream, alpha, beta);
}

// Queue dW (mm_tn) on side stream once inputs are ready on main. Per-layer
// wgrad buffers are disjoint so multiple dWs can queue; puf_dw_join before muon.
void puf_mm_tn_async_after(Prec* a, Prec* b, Prec* out, cudaStream_t main_stream) {
    cudaEventRecord(g_main_ready, main_stream);
    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
    puf_mm_tn(a, b, out, g_dw_stream);
}

void puf_dw_join(cudaStream_t consumer) {
    cudaEventRecord(g_dw_done, g_dw_stream);
    cudaStreamWaitEvent(consumer, g_dw_done, 0);
}

// Weight init (needs cast, grid_size, numel/ndim from pufferl substrate).
__global__ void uniform_scale_kernel(float* data, float bound, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = data[idx] * 2.0f * bound - bound;
    }
}

// Uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))
void puf_kaiming_init(Prec* dst,
        float gain, ulong seed, cudaStream_t stream) {
    assert(ndim(dst->shape) == 2);
    long rows = dst->shape[0], cols = dst->shape[1];
    assert(rows > 0 && cols > 0);
    long n = rows * cols;
    float bound = gain / sqrtf((float)cols);
    float* buf;
    cudaMalloc(&buf, n * sizeof(float));
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(gen, seed);
    curandGenerateUniform(gen, buf, n);
    curandDestroyGenerator(gen);
    uniform_scale_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(buf, bound, n);
    cast<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(dst->data, buf, n);
    cudaFree(buf);
}

__device__ __forceinline__ float sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float lerp(float a, float b, float w) {
    return fmaf(w, b - a, a);
}

// Rollout MinGRU step: h = (1-z)*h + z*h_tilde, highway x = s*h + (1-s)*x.
// Optional terms[b] != 0 zeros prior state (fuses zero_term_state for t > 0).
__global__ void mingru_gate(precision_t* x, precision_t* state,
        const precision_t* combined, const float* __restrict__ terms, int H, int B) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= B*H) {
        return;
    }

    int b = idx / H;
    int h = idx % H;

    int combined_base = b*3*H;
    float hidden = to_float(combined[combined_base + h]);
    float gate = to_float(combined[combined_base + H + h]);
    float proj = to_float(combined[combined_base + 2*H + h]);
    float sv = (terms != NULL && terms[b] != 0.0f) ? 0.0f : to_float(state[idx]);
    float xv = to_float(x[idx]);

    float z = sigmoid(gate);
    float h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
    float h_out = lerp(sv, h_tilde, z);
    state[idx] = from_float(h_out);

    x[idx] = from_float(lerp(xv, h_out, sigmoid(proj)));
}

#ifndef PRECISION_FLOAT
// Vectorized bfloat162 rollout gate for even H, with optional fused term reset.
__global__ void mingru_gate_v2(__nv_bfloat162* __restrict__ x,
        __nv_bfloat162* __restrict__ state,
        const __nv_bfloat162* __restrict__ combined,
        const float* __restrict__ terms, int H2, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H2) return;
    int b = idx / H2;
    int h2 = idx - b * H2;
    int cbase = b * 3 * H2;
    float2 hv = __bfloat1622float2(__ldg(&combined[cbase + h2]));
    float2 gv = __bfloat1622float2(__ldg(&combined[cbase + H2 + h2]));
    float2 pv = __bfloat1622float2(__ldg(&combined[cbase + 2 * H2 + h2]));
    float2 sv = (terms != NULL && __ldg(&terms[b]) != 0.0f)
        ? make_float2(0.0f, 0.0f) : __bfloat1622float2(state[idx]);
    float2 xv = __bfloat1622float2(x[idx]);
    float2 z = make_float2(sigmoid(gv.x), sigmoid(gv.y));
    float2 ht = make_float2(
        (hv.x >= 0.0f) ? hv.x + 0.5f : sigmoid(hv.x),
        (hv.y >= 0.0f) ? hv.y + 0.5f : sigmoid(hv.y));
    float2 ho = make_float2(lerp(sv.x, ht.x, z.x), lerp(sv.y, ht.y, z.y));
    state[idx] = __float22bfloat162_rn(ho);
    x[idx] = __float22bfloat162_rn(make_float2(
        lerp(xv.x, ho.x, sigmoid(pv.x)),
        lerp(xv.y, ho.y, sigmoid(pv.y))));
}

#endif

// Train scan buffers. Fwd caches h_prev; bwd writes grads in-place.
struct PrefixScan {
    precision_t* combined_ptr = NULL;
    precision_t* state_ptr = NULL;
    precision_t* input_ptr = NULL;      // (B, T, H) highway input
    precision_t* terminals_ptr = NULL;  // (B, T), reset before step t
    int B = 0, T = 0, H = 0;
    Prec scan_h;  // (B, T, H): h_prev in fwd, grad_input in bwd
    Prec out;
};

// Train scan: match rollout precision_t state between steps.
__global__ void mingru_scan_forward(PrefixScan scan) {
    int T_seq = scan.T, H = scan.H, B = scan.B;
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= B*H) {
        return;
    }

    int b = idx / H;
    int h = idx - b*H;
    int H3 = 3*H;
    long bHT = (long)b*H*T_seq;
    const precision_t* __restrict__ c = scan.combined_ptr + 3*bHT + h;
    const precision_t* __restrict__ input = scan.input_ptr + bHT + h;
    const precision_t* __restrict__ terms = scan.terminals_ptr
        ? scan.terminals_ptr + b*T_seq : NULL;
    precision_t* __restrict__ out = scan.out.data + bHT + h;
    precision_t* __restrict__ scan_h = scan.scan_h.data + bHT + h;

    float ht = to_float(scan.state_ptr[idx]);
    int cur = 0, toff = 0;
    for (int t = 0; t < T_seq; t++) {
        // terminal[t] and observation[t] are emitted together after prior step.
        if (terms != NULL && to_float(__ldg(&terms[t])) != 0.0f) {
            ht = 0.0f;
        }
        scan_h[cur] = from_float(ht);

        float hv = to_float(c[toff]);
        float gv = to_float(c[toff + H]);
        float pv = to_float(c[toff + 2*H]);
        float xv = to_float(input[cur]);

        float h_tilde = (hv >= 0.0f) ? hv + 0.5f : sigmoid(hv);
        ht = lerp(ht, h_tilde, sigmoid(gv));
        out[cur] = from_float(lerp(xv, ht, sigmoid(pv)));
        ht = to_float(from_float(ht));

        cur += H;
        toff += H3;
    }
}

// Linear reverse scan; writes grad_combined into combined, grad_in into scan_h.
__global__ void mingru_scan_backward(PrefixScan scan,
        const precision_t* __restrict__ grad_out) {
    int T_seq = scan.T, H = scan.H, B = scan.B;
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= B*H) {
        return;
    }

    int b = idx / H;
    int h = idx - b*H;
    int H3 = 3*H;
    long bHT = (long)b*H*T_seq;
    precision_t* __restrict__ c = scan.combined_ptr + 3*bHT + h;
    precision_t* __restrict__ sh = scan.scan_h.data + bHT + h;
    const precision_t* __restrict__ input = scan.input_ptr + bHT + h;
    const precision_t* __restrict__ gout = grad_out + bHT + h;
    const precision_t* __restrict__ terms = scan.terminals_ptr
        ? scan.terminals_ptr + b*T_seq : NULL;

    float dh = 0.0f;
    for (int t = T_seq - 1; t >= 0; --t) {
        int cur = t*H, toff = t*H3;
        float hp = to_float(sh[cur]);
        float hv = to_float(c[toff]);
        float gv = to_float(c[toff + H]);
        float pv = to_float(c[toff + 2*H]);
        float xv = to_float(input[cur]);
        float go = to_float(gout[cur]);

        float z = sigmoid(gv);
        float ht = (hv >= 0.0f) ? hv + 0.5f : sigmoid(hv);
        float h_t = lerp(hp, ht, z);
        float s = sigmoid(pv);

        sh[cur] = from_float(go*(1.0f - s));
        c[toff + 2*H] = from_float(go*(h_t - xv)*s*(1.0f - s));

        float dht = fmaf(go, s, dh);
        float d = dht*z;
        c[toff] = from_float((hv >= 0.0f) ? d : d*ht*(1.0f - ht));
        c[toff + H] = from_float(dht*(ht - hp)*z*(1.0f - z));

        // terminal[t] zeroed h_prev into step t; cut grad into pre-reset state.
        if (terms != NULL && to_float(__ldg(&terms[t])) != 0.0f) {
            dh = 0.0f;
        } else {
            dh = dht*(1.0f - z);
        }
    }
}

// Coalesced T-tile load + sequential apply. 32 h-threads apply after the load.
// Use when T is long and seq occupancy B*H is not already huge.
#define MINGRU_TILE 32

__global__ void mingru_scan_forward_row(PrefixScan scan) {
    int T_seq = scan.T, H = scan.H;
    int hx = threadIdx.x, t_local = threadIdx.y;
    int h = blockIdx.y * MINGRU_TILE + hx;
    int h_ok = h < H;
    int b = blockIdx.x, H3 = 3 * H, bHT = b * H * T_seq, cbase = 3 * bHT;
    float h_t = h_ok ? to_float(scan.state_ptr[b * H + h]) : 0.0f;
    __shared__ float sm_z[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_ht[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_s[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_x[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_term[MINGRU_TILE][MINGRU_TILE];
    for (int c = 0; c < (T_seq + MINGRU_TILE - 1) / MINGRU_TILE; c++) {
        int t = c * MINGRU_TILE + t_local;
        float z = 0.0f, h_tilde = 0.0f, s = 0.0f, x = 0.0f, term = 0.0f;
        if (t < T_seq && h_ok) {
            int off = t * H3 + h;
            float hidden = to_float(scan.combined_ptr[cbase + off]);
            float gate = to_float(scan.combined_ptr[cbase + H + off]);
            float proj = to_float(scan.combined_ptr[cbase + 2 * H + off]);
            x = to_float(scan.input_ptr[bHT + t * H + h]);
            z = sigmoid(gate);
            h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
            s = sigmoid(proj);
            term = scan.terminals_ptr != NULL &&
                to_float(scan.terminals_ptr[b * T_seq + t]) != 0.0f;
        }
        sm_z[t_local][hx] = z;
        sm_ht[t_local][hx] = h_tilde;
        sm_s[t_local][hx] = s;
        sm_x[t_local][hx] = x;
        sm_term[t_local][hx] = term;
        __syncthreads();
        if (t_local == 0 && h_ok) {
            int nloc = min(MINGRU_TILE, T_seq - c * MINGRU_TILE);
            for (int i = 0; i < nloc; i++) {
                if (sm_term[i][hx] != 0.0f) {
                    h_t = 0.0f;
                }
                int tt = c * MINGRU_TILE + i;
                scan.scan_h.data[bHT + tt * H + h] = from_float(h_t);
                h_t = lerp(h_t, sm_ht[i][hx], sm_z[i][hx]);
                float sv = sm_s[i][hx];
                scan.out.data[bHT + tt * H + h] =
                    from_float(sv * h_t + (1.0f - sv) * sm_x[i][hx]);
                h_t = to_float(from_float(h_t));
            }
        }
        __syncthreads();
    }
}

__global__ void mingru_scan_backward_row(PrefixScan scan,
        const precision_t* __restrict__ grad_out) {
    int T_seq = scan.T, H = scan.H;
    int hx = threadIdx.x, t_local = threadIdx.y;
    int h = blockIdx.y*MINGRU_TILE + hx;
    int h_ok = h < H;
    int b = blockIdx.x, H3 = 3*H, bHT = b*H*T_seq, cbase = 3*bHT;
    float dh = 0.0f;
    __shared__ float sm_z[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_ht[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_s[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_x[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_hp[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_go[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_hid[MINGRU_TILE][MINGRU_TILE];
    __shared__ float sm_term[MINGRU_TILE][MINGRU_TILE];
    for (int c = (T_seq + MINGRU_TILE - 1) / MINGRU_TILE - 1; c >= 0; c--) {
        int t = c * MINGRU_TILE + t_local;
        float z = 0.0f, h_tilde = 0.0f, s = 0.0f, x = 0.0f;
        float h_prev = 0.0f, gout = 0.0f, hidden = 0.0f, term = 0.0f;
        if (t < T_seq && h_ok) {
            int off = t * H3 + h;
            hidden = to_float(scan.combined_ptr[cbase + off]);
            float gate = to_float(scan.combined_ptr[cbase + H + off]);
            float proj = to_float(scan.combined_ptr[cbase + 2 * H + off]);
            x = to_float(scan.input_ptr[bHT + t * H + h]);
            h_prev = to_float(scan.scan_h.data[bHT + t * H + h]);
            gout = to_float(grad_out[bHT + t * H + h]);
            z = sigmoid(gate);
            h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : sigmoid(hidden);
            s = sigmoid(proj);
            term = scan.terminals_ptr != NULL &&
                to_float(scan.terminals_ptr[b * T_seq + t]) != 0.0f;
        }
        sm_z[t_local][hx] = z;
        sm_ht[t_local][hx] = h_tilde;
        sm_s[t_local][hx] = s;
        sm_x[t_local][hx] = x;
        sm_hp[t_local][hx] = h_prev;
        sm_go[t_local][hx] = gout;
        sm_hid[t_local][hx] = hidden;
        sm_term[t_local][hx] = term;
        __syncthreads();
        if (t_local == 0 && h_ok) {
            for (int i = min(MINGRU_TILE, T_seq - c * MINGRU_TILE) - 1; i >= 0; i--) {
                int tt = c * MINGRU_TILE + i;
                z = sm_z[i][hx];
                s = sm_s[i][hx];
                gout = sm_go[i][hx];
                h_tilde = sm_ht[i][hx];
                h_prev = sm_hp[i][hx];
                float h_t = lerp(h_prev, h_tilde, z);
                float dh_total = dh + gout * s;
                float d_h_tilde = dh_total * z;
                int off = tt * H3 + h;
                scan.scan_h.data[bHT + tt*H + h] =
                    from_float(gout*(1.0f - s));
                scan.combined_ptr[cbase + off] = from_float(
                    sm_hid[i][hx] >= 0.0f ? d_h_tilde
                    : d_h_tilde*h_tilde*(1.0f - h_tilde));
                scan.combined_ptr[cbase + H + off] =
                    from_float(dh_total*(h_tilde - h_prev)*z*(1.0f - z));
                scan.combined_ptr[cbase + 2*H + off] =
                    from_float(gout*(h_t - sm_x[i][hx])*s*(1.0f - s));
                dh = sm_term[i][hx] != 0.0f ? 0.0f : dh_total * (1.0f - z);
            }
        }
        __syncthreads();
    }
}

#ifndef PRECISION_FLOAT
// Software-pipelined bfloat162 sequential scan (for short T, high B*H occupancy).
template<int U>
__global__ void mingru_scan_forward_seq_v2(PrefixScan scan) {
    int T_seq = scan.T, H2 = scan.H >> 1, B = scan.B;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H2) return;
    int b = idx / H2;
    int h2 = idx - b * H2;
    int H3_2 = 3 * H2;
    long bHT2 = (long)b * H2 * T_seq;
    const __nv_bfloat162* __restrict__ c = (const __nv_bfloat162*)scan.combined_ptr + 3 * bHT2 + h2;
    const __nv_bfloat162* __restrict__ input = (const __nv_bfloat162*)scan.input_ptr + bHT2 + h2;
    const precision_t* __restrict__ terms = scan.terminals_ptr ? scan.terminals_ptr + (long)b * T_seq : NULL;
    __nv_bfloat162* __restrict__ out = (__nv_bfloat162*)scan.out.data + bHT2 + h2;
    __nv_bfloat162* __restrict__ scan_h = (__nv_bfloat162*)scan.scan_h.data + bHT2 + h2;

    float2 ht = __bfloat1622float2(((const __nv_bfloat162*)scan.state_ptr)[idx]);
    int t = 0;
    for (; t + U <= T_seq; t += U) {
        __nv_bfloat162 ch[U], cg[U], cp[U], ci[U];
        bool tm[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            int off = (t + u) * H3_2;
            ch[u] = __ldg(&c[off]);
            cg[u] = __ldg(&c[off + H2]);
            cp[u] = __ldg(&c[off + 2 * H2]);
            ci[u] = __ldg(&input[(t + u) * H2]);
            tm[u] = (terms != NULL) && (to_float(__ldg(&terms[t + u])) != 0.0f);
        }
        __nv_bfloat162 o_buf[U], sh_buf[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (tm[u]) ht = make_float2(0.0f, 0.0f);
            sh_buf[u] = __float22bfloat162_rn(ht);
            float2 hv = __bfloat1622float2(ch[u]);
            float2 gv = __bfloat1622float2(cg[u]);
            float2 pv = __bfloat1622float2(cp[u]);
            float2 xv = __bfloat1622float2(ci[u]);
            float2 h_tilde = make_float2(
                (hv.x >= 0.0f) ? hv.x + 0.5f : sigmoid(hv.x),
                (hv.y >= 0.0f) ? hv.y + 0.5f : sigmoid(hv.y));
            float2 z = make_float2(sigmoid(gv.x), sigmoid(gv.y));
            float2 s = make_float2(sigmoid(pv.x), sigmoid(pv.y));
            ht.x = lerp(ht.x, h_tilde.x, z.x);
            ht.y = lerp(ht.y, h_tilde.y, z.y);
            o_buf[u] = __float22bfloat162_rn(make_float2(lerp(xv.x, ht.x, s.x), lerp(xv.y, ht.y, s.y)));
            ht = __bfloat1622float2(__float22bfloat162_rn(ht));
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            scan_h[(t + u) * H2] = sh_buf[u];
            out[(t + u) * H2] = o_buf[u];
        }
    }
    for (; t < T_seq; ++t) {
        if (terms != NULL && to_float(__ldg(&terms[t])) != 0.0f) ht = make_float2(0.0f, 0.0f);
        scan_h[t * H2] = __float22bfloat162_rn(ht);
        int off = t * H3_2;
        float2 hv = __bfloat1622float2(__ldg(&c[off]));
        float2 gv = __bfloat1622float2(__ldg(&c[off + H2]));
        float2 pv = __bfloat1622float2(__ldg(&c[off + 2 * H2]));
        float2 xv = __bfloat1622float2(__ldg(&input[t * H2]));
        float2 h_tilde = make_float2(
            (hv.x >= 0.0f) ? hv.x + 0.5f : sigmoid(hv.x),
            (hv.y >= 0.0f) ? hv.y + 0.5f : sigmoid(hv.y));
        ht.x = lerp(ht.x, h_tilde.x, sigmoid(gv.x));
        ht.y = lerp(ht.y, h_tilde.y, sigmoid(gv.y));
        out[t * H2] = __float22bfloat162_rn(make_float2(
            lerp(xv.x, ht.x, sigmoid(pv.x)), lerp(xv.y, ht.y, sigmoid(pv.y))));
        ht = __bfloat1622float2(__float22bfloat162_rn(ht));
    }
}

// Cooperative multi-warp tiled scan (bfloat162, H % 64 == 0). Zero global memory ops in serial loop!
template<int NW, int K>
__global__ void mingru_scan_forward_tiled_v2(PrefixScan scan) {
    constexpr int TILE_T = NW * K;
    int T_seq = scan.T, H2 = scan.H >> 1;
    int hx = threadIdx.x, wy = threadIdx.y;
    int h2 = blockIdx.y * 32 + hx, b = blockIdx.x, H3_2 = 3 * H2;
    long bHT2 = (long)b * H2 * T_seq;
    const __nv_bfloat162* __restrict__ c_base = (const __nv_bfloat162*)scan.combined_ptr + 3 * bHT2 + h2;
    const __nv_bfloat162* __restrict__ in_base = (const __nv_bfloat162*)scan.input_ptr + bHT2 + h2;
    const precision_t* __restrict__ terms = scan.terminals_ptr ? scan.terminals_ptr + (long)b * T_seq : NULL;
    __nv_bfloat162* __restrict__ out_base = (__nv_bfloat162*)scan.out.data + bHT2 + h2;
    __nv_bfloat162* __restrict__ sh_base = (__nv_bfloat162*)scan.scan_h.data + bHT2 + h2;

    __shared__ float2 sm_z[TILE_T][32];
    __shared__ float2 sm_ht[TILE_T][32];
    __shared__ uint32_t sm_term_mask;

    float2 h_t = (wy == 0) ? __bfloat1622float2(((const __nv_bfloat162*)scan.state_ptr)[(long)b * H2 + h2]) : make_float2(0.0f, 0.0f);
    for (int t0 = 0; t0 < T_seq; t0 += TILE_T) {
        int nloc = min(TILE_T, T_seq - t0);
        if (wy == 0) {
            bool is_term = (hx < nloc && terms != NULL) ? (to_float(__ldg(&terms[t0 + hx])) != 0.0f) : false;
            uint32_t mask = __ballot_sync(0xffffffff, is_term);
            if (hx == 0) sm_term_mask = mask;
        }
        float2 xv_reg[K], sv_reg[K];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int i = wy * K + k, t = t0 + i;
            if (t < T_seq) {
                int off = t * H3_2;
                float2 hv = __bfloat1622float2(__ldg(&c_base[off]));
                float2 gv = __bfloat1622float2(__ldg(&c_base[off + H2]));
                float2 pv = __bfloat1622float2(__ldg(&c_base[off + 2 * H2]));
                xv_reg[k] = __bfloat1622float2(__ldg(&in_base[t * H2]));
                sv_reg[k] = make_float2(sigmoid(pv.x), sigmoid(pv.y));
                sm_z[i][hx] = make_float2(sigmoid(gv.x), sigmoid(gv.y));
                sm_ht[i][hx] = make_float2(
                    (hv.x >= 0.0f) ? (hv.x + 0.5f) : sigmoid(hv.x),
                    (hv.y >= 0.0f) ? (hv.y + 0.5f) : sigmoid(hv.y));
            }
        }
        __syncthreads();
        if (wy == 0) {
            uint32_t tmask = sm_term_mask;
            #pragma unroll
            for (int i = 0; i < TILE_T; ++i) {
                if (i < nloc) {
                    if (tmask & (1u << i)) h_t = make_float2(0.0f, 0.0f);
                    float2 hp = h_t, z = sm_z[i][hx], ht = sm_ht[i][hx];
                    float2 h_new = make_float2(lerp(hp.x, ht.x, z.x), lerp(hp.y, ht.y, z.y));
                    sm_z[i][hx] = hp; sm_ht[i][hx] = h_new;
                    h_t = __bfloat1622float2(__float22bfloat162_rn(h_new));
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int i = wy * K + k, t = t0 + i;
            if (t < T_seq) {
                sh_base[t * H2] = __float22bfloat162_rn(sm_z[i][hx]);
                float2 h_new = sm_ht[i][hx];
                out_base[t * H2] = __float22bfloat162_rn(make_float2(
                    lerp(xv_reg[k].x, h_new.x, sv_reg[k].x),
                    lerp(xv_reg[k].y, h_new.y, sv_reg[k].y)));
            }
        }
        __syncthreads();
    }
}

template<int NW, int K>
__global__ void mingru_scan_backward_tiled_v2(PrefixScan scan, const precision_t* __restrict__ grad_out) {
    constexpr int TILE_T = NW * K;
    int T_seq = scan.T, H2 = scan.H >> 1;
    int hx = threadIdx.x, wy = threadIdx.y;
    int h2 = blockIdx.y * 32 + hx, b = blockIdx.x, H3_2 = 3 * H2;
    long bHT2 = (long)b * H2 * T_seq;
    __nv_bfloat162* __restrict__ c_base = (__nv_bfloat162*)scan.combined_ptr + 3 * bHT2 + h2;
    __nv_bfloat162* __restrict__ sh_base = (__nv_bfloat162*)scan.scan_h.data + bHT2 + h2;
    const __nv_bfloat162* __restrict__ in_base = (const __nv_bfloat162*)scan.input_ptr + bHT2 + h2;
    const __nv_bfloat162* __restrict__ gout_base = (const __nv_bfloat162*)grad_out + bHT2 + h2;
    const precision_t* __restrict__ terms = scan.terminals_ptr ? scan.terminals_ptr + (long)b * T_seq : NULL;

    __shared__ float2 sm_z[TILE_T][32];
    __shared__ float2 sm_go[TILE_T][32];
    __shared__ float2 sm_s[TILE_T][32];
    __shared__ uint32_t sm_term_mask;

    float2 dh = make_float2(0.0f, 0.0f);
    int num_tiles = (T_seq + TILE_T - 1) / TILE_T;
    for (int tile = num_tiles - 1; tile >= 0; --tile) {
        int t0 = tile * TILE_T, nloc = min(TILE_T, T_seq - t0);
        if (wy == 0) {
            bool is_term = (hx < nloc && terms != NULL) ? (to_float(__ldg(&terms[t0 + hx])) != 0.0f) : false;
            uint32_t mask = __ballot_sync(0xffffffff, is_term);
            if (hx == 0) sm_term_mask = mask;
        }
        float2 hv_reg[K], ht_reg[K], hp_reg[K], z_reg[K];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int i = wy * K + k, t = t0 + i;
            if (t < T_seq) {
                int cur = t * H2, off = t * H3_2;
                float2 hp = __bfloat1622float2(sh_base[cur]), hv = __bfloat1622float2(c_base[off]);
                float2 gv = __bfloat1622float2(c_base[off + H2]), pv = __bfloat1622float2(c_base[off + 2 * H2]);
                float2 xv = __bfloat1622float2(__ldg(&in_base[cur])), go = __bfloat1622float2(__ldg(&gout_base[cur]));
                float2 z = make_float2(sigmoid(gv.x), sigmoid(gv.y));
                float2 ht = make_float2(
                    (hv.x >= 0.0f) ? (hv.x + 0.5f) : sigmoid(hv.x),
                    (hv.y >= 0.0f) ? (hv.y + 0.5f) : sigmoid(hv.y));
                float2 h_t = make_float2(lerp(hp.x, ht.x, z.x), lerp(hp.y, ht.y, z.y));
                float2 s = make_float2(sigmoid(pv.x), sigmoid(pv.y));
                sh_base[cur] = __float22bfloat162_rn(make_float2(go.x * (1.0f - s.x), go.y * (1.0f - s.y)));
                c_base[off + 2 * H2] = __float22bfloat162_rn(make_float2(
                    go.x * (h_t.x - xv.x) * s.x * (1.0f - s.x),
                    go.y * (h_t.y - xv.y) * s.y * (1.0f - s.y)));
                hv_reg[k] = hv; ht_reg[k] = ht; hp_reg[k] = hp; z_reg[k] = z;
                sm_z[i][hx] = z; sm_go[i][hx] = go; sm_s[i][hx] = s;
            }
        }
        __syncthreads();
        if (wy == 0) {
            uint32_t tmask = sm_term_mask;
            for (int i = nloc - 1; i >= 0; --i) {
                float2 z = sm_z[i][hx], go = sm_go[i][hx], s = sm_s[i][hx];
                float2 dht = make_float2(fmaf(go.x, s.x, dh.x), fmaf(go.y, s.y, dh.y));
                sm_z[i][hx] = dht;
                if (tmask & (1u << i)) dh = make_float2(0.0f, 0.0f);
                else dh = make_float2(dht.x * (1.0f - z.x), dht.y * (1.0f - z.y));
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int i = wy * K + k, t = t0 + i;
            if (t < T_seq) {
                int off = t * H3_2;
                float2 dht = sm_z[i][hx], z = z_reg[k], ht = ht_reg[k], hp = hp_reg[k], hv = hv_reg[k];
                float dx = dht.x * z.x, dy = dht.y * z.y;
                c_base[off] = __float22bfloat162_rn(make_float2(
                    (hv.x >= 0.0f) ? dx : (dx * ht.x * (1.0f - ht.x)),
                    (hv.y >= 0.0f) ? dy : (dy * ht.y * (1.0f - ht.y))));
                c_base[off + H2] = __float22bfloat162_rn(make_float2(
                    dht.x * (ht.x - hp.x) * z.x * (1.0f - z.x),
                    dht.y * (ht.y - hp.y) * z.y * (1.0f - z.y)));
            }
        }
        __syncthreads();
    }
}

// Cooperative multi-warp tiled backward scan for arbitrary H (e.g. H==32, T>=128).
// MatchRow=true matches stock mingru_scan_backward_row's exact FP32 expression (dh + gout * s).
template<int NW, int K, bool MatchRow>
__global__ void mingru_scan_backward_tiled(PrefixScan scan, const precision_t* __restrict__ grad_out) {
    constexpr int TILE_T = NW * K;
    int T_seq = scan.T, H = scan.H;
    int hx = threadIdx.x, wy = threadIdx.y;
    int h = blockIdx.y * 32 + hx;
    bool h_ok = h < H;
    int b = blockIdx.x, H3 = 3 * H;
    long bHT = (long)b * H * T_seq;
    precision_t* __restrict__ c_base = scan.combined_ptr + 3 * bHT + h;
    precision_t* __restrict__ sh_base = scan.scan_h.data + bHT + h;
    const precision_t* __restrict__ in_base = scan.input_ptr + bHT + h;
    const precision_t* __restrict__ gout_base = grad_out + bHT + h;
    const precision_t* __restrict__ terms = scan.terminals_ptr ? scan.terminals_ptr + (long)b * T_seq : NULL;

    __shared__ float sm_z[TILE_T][32];
    __shared__ float sm_go[TILE_T][32];
    __shared__ float sm_s[TILE_T][32];
    __shared__ uint32_t sm_term_mask;

    float dh = 0.0f;
    int num_tiles = (T_seq + TILE_T - 1) / TILE_T;
    for (int tile = num_tiles - 1; tile >= 0; --tile) {
        int t0 = tile * TILE_T, nloc = min(TILE_T, T_seq - t0);
        if (wy == 0) {
            bool is_term = (hx < nloc && terms != NULL) ? (to_float(__ldg(&terms[t0 + hx])) != 0.0f) : false;
            uint32_t mask = __ballot_sync(0xffffffff, is_term);
            if (hx == 0) sm_term_mask = mask;
        }
        float hv_reg[K], ht_reg[K], hp_reg[K], z_reg[K];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int i = wy * K + k, t = t0 + i;
            if (t < T_seq && h_ok) {
                int cur = t * H, off = t * H3;
                float hp = to_float(sh_base[cur]), hv = to_float(c_base[off]);
                float gv = to_float(c_base[off + H]), pv = to_float(c_base[off + 2 * H]);
                float xv = to_float(__ldg(&in_base[cur])), go = to_float(__ldg(&gout_base[cur]));
                float z = sigmoid(gv), ht = (hv >= 0.0f) ? (hv + 0.5f) : sigmoid(hv);
                float h_t = lerp(hp, ht, z), s = sigmoid(pv);
                sh_base[cur] = from_float(go * (1.0f - s));
                c_base[off + 2 * H] = from_float(go * (h_t - xv) * s * (1.0f - s));
                hv_reg[k] = hv; ht_reg[k] = ht; hp_reg[k] = hp; z_reg[k] = z;
                sm_z[i][hx] = z; sm_go[i][hx] = go; sm_s[i][hx] = s;
            }
        }
        __syncthreads();
        if (wy == 0 && h_ok) {
            uint32_t tmask = sm_term_mask;
            for (int i = nloc - 1; i >= 0; --i) {
                float z = sm_z[i][hx];
                float dht = MatchRow ? (dh + sm_go[i][hx] * sm_s[i][hx]) : fmaf(sm_go[i][hx], sm_s[i][hx], dh);
                sm_z[i][hx] = dht;
                dh = (tmask & (1u << i)) ? 0.0f : (dht * (1.0f - z));
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            int i = wy * K + k, t = t0 + i;
            if (t < T_seq && h_ok) {
                int off = t * H3;
                float dht = sm_z[i][hx], z = z_reg[k], ht = ht_reg[k], d = dht * z;
                c_base[off] = from_float((hv_reg[k] >= 0.0f) ? d : (d * ht * (1.0f - ht)));
                c_base[off + H] = from_float(dht * (ht - hp_reg[k]) * z * (1.0f - z));
            }
        }
        __syncthreads();
    }
}
#endif

__global__ void sum_rows_to_precision_kernel(precision_t* __restrict__ dst,
        const float* __restrict__ src, int R, int C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= C) {
        return;
    }
    float sum = 0.0f;
    for (int r = 0; r < R; r++) {
        sum += src[r * C + col];
    }
    dst[col] = from_float(sum);
}

__global__ void assemble_decoder_grad(
        precision_t* __restrict__ dst, const float* __restrict__ grad_logits,
        const float* __restrict__ grad_value, int B_TT, int od, int od_plus_1) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B_TT * od_plus_1) {
        return;
    }
    int row = idx / od_plus_1, col = idx % od_plus_1;
    dst[idx] = from_float((col < od) ? grad_logits[row * od + col] : grad_value[row]);
}

Prec encoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    a->saved_input = input;
    puf_mm(&input, &ew->weight, &a->out, stream);
    return a->out;
}

void encoder_backward(void* w, void* activations, Prec grad, cudaStream_t stream) {
    EncoderActivations* a = (EncoderActivations*)activations;
    // Last layer before join: nothing left on main to overlap, so sync dW.
    puf_mm_tn(&grad, &a->saved_input, &a->wgrad_scratch, stream);
}

void encoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    EncoderWeights* ew = (EncoderWeights*)w;
    Prec wt = {
        .data = ew->weight.data,
        .shape = {ew->out_dim, ew->in_dim},
    };
    puf_kaiming_init(&wt, sqrtf(2.0f), (*seed)++, stream);
}

void encoder_reg_params(void* w, Allocator* alloc) {
    EncoderWeights* ew = (EncoderWeights*)w;
    ew->weight = {.shape = {ew->out_dim, ew->in_dim}};
    alloc_register(alloc, &ew->weight);
}

void encoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    *a = (EncoderActivations){
        .out =              {.shape = {B_TT, ew->out_dim}},
        .wgrad_scratch =    {.shape = {ew->out_dim, ew->in_dim}},
    };
    alloc_register(acts, &a->out);
    alloc_register(grads, &a->wgrad_scratch);
}

void encoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    EncoderWeights* ew = (EncoderWeights*)w;
    EncoderActivations* a = (EncoderActivations*)activations;
    a->out = {.shape = {B, ew->out_dim}};
    alloc_register(alloc, &a->out);
}

void* encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    EncoderWeights* ew = (EncoderWeights*)calloc(1, sizeof(EncoderWeights));
    ew->in_dim = e->in_dim; ew->out_dim = e->out_dim;
    return ew;
}

Prec decoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    a->saved_input = input;
    puf_mm(&input, &dw->weight, &a->out, stream);
    return a->out;
}

void decoder_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    Prec wt = {
        .data = dw->weight.data,
        .shape = {dw->output_dim + 1, dw->hidden_dim},
    };
    puf_kaiming_init(&wt, 1.0f, (*seed)++, stream);
}

void decoder_reg_params(void* w, Allocator* alloc) {
    DecoderWeights* dw = (DecoderWeights*)w;
    dw->weight = {.shape = {dw->output_dim + 1, dw->hidden_dim}};
    alloc_register(alloc, &dw->weight);
    if (dw->continuous) {
        dw->logstd = {.shape = {1, dw->output_dim}};
        alloc_register(alloc,&dw->logstd);
    }
}

void decoder_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    int od1 = dw->output_dim + 1;
    *a = (DecoderActivations){
        .out =              {.shape = {B_TT, od1}},
        .grad_out =         {.shape = {B_TT, od1}},
        .grad_input =       {.shape = {B_TT, dw->hidden_dim}},
        .wgrad_scratch =    {.shape = {od1, dw->hidden_dim}},
        .logstd_scratch =   {.shape = {1, dw->output_dim}},
    };
    alloc_register(acts, &a->out);
    alloc_register(acts, &a->grad_out);
    alloc_register(acts, &a->grad_input);
    alloc_register(grads, &a->wgrad_scratch);
    if (dw->continuous) {
        alloc_register(grads, &a->logstd_scratch);
    }
}

void decoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    a->out = {.shape = {B, dw->output_dim + 1}};
    alloc_register(alloc, &a->out);
}

void* decoder_create_weights(void* self) {
    Decoder* d = (Decoder*)self;
    DecoderWeights* dw = (DecoderWeights*)calloc(1, sizeof(DecoderWeights));
    dw->hidden_dim = d->hidden_dim;
    dw->output_dim = d->output_dim;
    dw->continuous = d->continuous;
    return dw;
}

Prec decoder_backward(void* w, void* activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    DecoderWeights* dw = (DecoderWeights*)w;
    DecoderActivations* a = (DecoderActivations*)activations;
    int B_TT = a->saved_input.shape[0];
    int od = dw->output_dim, od1 = od + 1;
    assemble_decoder_grad<<<grid_size(B_TT * od1), BLOCK_SIZE, 0, stream>>>(
        a->grad_out.data, grad_logits.data, grad_value.data, B_TT, od, od1);
    // dW // dX: weight grad on side stream, dX on main (needed for residual chain).
    puf_mm_tn_async_after(&a->grad_out, &a->saved_input, &a->wgrad_scratch, stream);
    if (dw->continuous && grad_logstd.data != NULL) {
        sum_rows_to_precision_kernel<<<grid_size(dw->output_dim), BLOCK_SIZE, 0, stream>>>(
            a->logstd_scratch.data, grad_logstd.data, B_TT, dw->output_dim);
    }
    puf_mm_nn(&a->grad_out, &dw->weight, &a->grad_input, stream);
    return a->grad_input;
}

struct MinGRUActivations {
    // Rollout
    Prec combined;        // (B rollout, 3*H)
    // Training
    Prec* saved_inputs;   // (B, TT, T)[num_layers]
    PrefixScan* scan_bufs;           // [num_layers]
    Prec* combined_bufs;  // (B*TT, 3*T)[num_layers]
    Prec* wgrad_scratch;  // (3*T, T)[num_layers]
};

struct MinGRUWeights {
    int hidden, num_layers, horizon;
    Prec* weights;  // [num_layers]
};

Prec mingru_state_layer(Prec& state, int layer, int agent_off, int B) {
    long A = state.shape[1], H = state.shape[2];
    return {
        .data = state.data + ((long)layer * A + agent_off) * H,
        .shape = {B, H},
    };
}

void mingru_init_weights(void* w, ulong* seed, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    for (int i = 0; i < m->num_layers; i++) {
        Prec w2d = {
            .data = m->weights[i].data,
            .shape = {3 * m->hidden, m->hidden},
        };
        puf_kaiming_init(&w2d, 1.0f, (*seed)++, stream);
    }
}

void mingru_reg_params(void* w, Allocator* alloc) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    for (int i = 0; i < m->num_layers; i++) {
        m->weights[i] = {.shape = {3 * m->hidden, m->hidden}};
        alloc_register(alloc, &m->weights[i]);
    }
}

void mingru_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int H = m->hidden, TT = m->horizon, B = B_TT / TT;
    a->saved_inputs = (Prec*)calloc(m->num_layers, sizeof(Prec));
    a->scan_bufs = (PrefixScan*)calloc(m->num_layers, sizeof(PrefixScan));
    a->combined_bufs = (Prec*)calloc(m->num_layers, sizeof(Prec));
    a->wgrad_scratch = (Prec*)calloc(m->num_layers, sizeof(Prec));
    for (int i = 0; i < m->num_layers; i++) {
        a->scan_bufs[i] = {
            .B = B, .T = TT, .H = H,
            .scan_h =           {.shape = {B, TT, H}},
            .out =              {.shape = {B, TT, H}},
        };
        a->combined_bufs[i] = {.shape = {B_TT, 3*H}};
        a->wgrad_scratch[i] = {.shape = {3*H, H}};
        alloc_register(acts, &a->combined_bufs[i]);
        alloc_register(acts, &a->scan_bufs[i].out);
        alloc_register(acts, &a->scan_bufs[i].scan_h);
        alloc_register(grads, &a->wgrad_scratch[i]);
    }
}

void mingru_reg_rollout(void* weights, void* activations,
        Allocator* alloc, int B_inf) {
    MinGRUWeights* w = (MinGRUWeights*)weights;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int H = w->hidden;
    a->combined = {.shape = {B_inf, 3*H}};
    alloc_register(alloc, &a->combined);
}

void* mingru_create_weights(void* self) {
    Network* n = (Network*)self;
    MinGRUWeights* mw = (MinGRUWeights*)calloc(1, sizeof(MinGRUWeights));
    mw->hidden = n->hidden;
    mw->num_layers = n->num_layers;
    mw->horizon = n->horizon;
    mw->weights = (Prec*)calloc(n->num_layers, sizeof(Prec));
    return mw;
}

Prec mingru_forward_with_terms(void* w, Prec x, Prec state,
        const float* terms, void* activations, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int B = state.shape[1];
    int H = state.shape[2];
#ifndef PRECISION_FLOAT
    if ((H & 1) == 0) {
        int H2 = H >> 1;
        for (int i = 0; i < m->num_layers; i++) {
            Prec state_i = mingru_state_layer(state, i, 0, B);
            puf_mm(&x, &m->weights[i], &a->combined, stream);
            mingru_gate_v2<<<grid_size(B * H2), BLOCK_SIZE, 0, stream>>>(
                (__nv_bfloat162*)x.data, (__nv_bfloat162*)state_i.data,
                (const __nv_bfloat162*)a->combined.data, terms, H2, B);
        }
        return x;
    }
#endif
    for (int i = 0; i < m->num_layers; i++) {
        Prec state_i = mingru_state_layer(state, i, 0, B);
        puf_mm(&x, &m->weights[i], &a->combined, stream);
        mingru_gate<<<grid_size(B*H), BLOCK_SIZE, 0, stream>>>(
            x.data, state_i.data, a->combined.data, terms, H, B);
    }
    return x;
}

Prec mingru_forward(void* w, Prec x, Prec state,
        void* activations, cudaStream_t stream) {
    return mingru_forward_with_terms(w, x, state, NULL, activations, stream);
}

Prec mingru_forward_train(void* w, Prec x, Prec state, Prec terminals,
        void* activations, int agent_off, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    int B = (int)x.shape[0];
    for (int i = 0; i < m->num_layers; i++) {
        a->saved_inputs[i] = x;
        Prec state_i = mingru_state_layer(state, i, agent_off, B);
        puf_mm(&x, &m->weights[i], &a->combined_bufs[i], stream);
        PrefixScan& scan = a->scan_bufs[i];
        scan.combined_ptr = a->combined_bufs[i].data;
        scan.state_ptr = state_i.data;
        scan.input_ptr = a->saved_inputs[i].data;
        scan.terminals_ptr = terminals.data;
        bool stock_row = (scan.T >= 256 && scan.B * scan.H <= 32768)
            || (scan.T >= 128 && scan.H <= 32);
#ifndef PRECISION_FLOAT
        if (!stock_row && (scan.H & 1) == 0) {
            if (scan.T <= 64 && scan.B * scan.H >= 32768) {
                int n2 = scan.B * (scan.H >> 1);
                mingru_scan_forward_seq_v2<4><<<(n2 + 127) / 128, 128, 0, stream>>>(scan);
            } else if ((scan.H & 63) == 0) {
                int blocks_total = scan.B * (scan.H >> 6);
                if (blocks_total <= 256) {
                    mingru_scan_forward_tiled_v2<32, 1><<<dim3(scan.B, scan.H >> 6), dim3(32, 32), 0, stream>>>(scan);
                } else {
                    mingru_scan_forward_tiled_v2<16, 2><<<dim3(scan.B, scan.H >> 6), dim3(32, 16), 0, stream>>>(scan);
                }
            } else {
                int n2 = scan.B * (scan.H >> 1);
                mingru_scan_forward_seq_v2<4><<<(n2 + 127) / 128, 128, 0, stream>>>(scan);
            }
        } else if (stock_row) {
#else
        if (stock_row) {
#endif
            dim3 block(MINGRU_TILE, MINGRU_TILE);
            dim3 grid(scan.B, (scan.H + MINGRU_TILE - 1) / MINGRU_TILE);
            mingru_scan_forward_row<<<grid, block, 0, stream>>>(scan);
        } else {
            int blocks = (scan.B*scan.H + 63) / 64;
            mingru_scan_forward<<<blocks, 64, 0, stream>>>(scan);
        }
        x = scan.out;
    }
    return x;
}

Prec mingru_backward(void* w, Prec grad, void* activations, cudaStream_t stream) {
    MinGRUWeights* m = (MinGRUWeights*)w;
    MinGRUActivations* a = (MinGRUActivations*)activations;
    for (int i = m->num_layers - 1; i >= 0; i--) {
        PrefixScan& scan = a->scan_bufs[i];
        bool stock_row = (scan.T >= 256 && scan.B * scan.H <= 32768)
            || (scan.T >= 128 && scan.H <= 32);
#ifndef PRECISION_FLOAT
        if (!stock_row && (scan.H & 1) == 0) {
            if (scan.T <= 64 && scan.H < 64 && scan.B * scan.H >= 32768) {
                int blocks = (scan.B * scan.H + 63) / 64;
                mingru_scan_backward<<<blocks, 64, 0, stream>>>(scan, grad.data);
            } else if ((scan.H & 63) == 0) {
                int blocks_total = scan.B * (scan.H >> 6);
                if (blocks_total <= 256) {
                    mingru_scan_backward_tiled_v2<32, 1><<<dim3(scan.B, scan.H >> 6), dim3(32, 32), 0, stream>>>(scan, grad.data);
                } else {
                    mingru_scan_backward_tiled_v2<16, 2><<<dim3(scan.B, scan.H >> 6), dim3(32, 16), 0, stream>>>(scan, grad.data);
                }
            } else {
                int blocks = (scan.B * scan.H + 63) / 64;
                mingru_scan_backward<<<blocks, 64, 0, stream>>>(scan, grad.data);
            }
        } else if (stock_row) {
            dim3 block(32, 16);
            dim3 grid(scan.B, (scan.H + 31) / 32);
            mingru_scan_backward_tiled<16, 2, true><<<grid, block, 0, stream>>>(scan, grad.data);
        } else {
#else
        if (stock_row) {
            dim3 block(MINGRU_TILE, MINGRU_TILE);
            dim3 grid(scan.B, (scan.H + MINGRU_TILE - 1) / MINGRU_TILE);
            mingru_scan_backward_row<<<grid, block, 0, stream>>>(
                scan, grad.data);
        } else {
#endif
            int blocks = (scan.B*scan.H + 63) / 64;
            mingru_scan_backward<<<blocks, 64, 0, stream>>>(scan, grad.data);
        }
        // combined_bufs[i] holds grad_combined, scan_h holds grad_in.
        puf_mm_tn_async_after(&a->combined_bufs[i], &a->saved_inputs[i],
            &a->wgrad_scratch[i], stream);
        puf_mm_nn(&a->combined_bufs[i], &m->weights[i],
            &scan.scan_h, stream, 1.0f, 1.0f);
        grad = scan.scan_h;
    }
    return *puf_squeeze(&grad, 0);
}

struct Arch {
    Encoder encoder;
    Decoder decoder;
    Network network;
};

struct Activations {
    void* encoder;
    void* decoder;
    void* network;
};

struct Weights {
    void* encoder;
    void* decoder;
    void* network;
};

Prec arch_forward_with_terms(Arch* p, Weights& w, Activations& activations,
        Prec obs, Prec state, const float* terms, cudaStream_t stream) {
    Prec enc_out = p->encoder.forward(
        w.encoder, activations.encoder, obs, stream);
    Prec h = (terms != NULL && p->network.forward == mingru_forward)
        ? mingru_forward_with_terms(w.network, enc_out, state, terms, activations.network, stream)
        : p->network.forward(w.network, enc_out, state, activations.network, stream);
    return p->decoder.forward(w.decoder, activations.decoder, h, stream);
}

Prec arch_forward(Arch* p, Weights& w, Activations& activations,
        Prec obs, Prec state, cudaStream_t stream) {
    return arch_forward_with_terms(p, w, activations, obs, state, NULL, stream);
}

void arch_backward(Arch* p, Weights& w,
        Activations& activations, Float grad_logits,
        Float grad_logstd, Float grad_value, cudaStream_t stream) {
    int B = grad_logits.shape[0], TT = grad_logits.shape[1];
    Prec grad_h = p->decoder.backward(w.decoder,
        activations.decoder, *puf_squeeze(&grad_logits, 0),
        grad_logstd, *puf_squeeze(&grad_value, 0), stream);
    grad_h = p->network.backward(w.network,
        *puf_unsqueeze(&grad_h, 0, B, TT), activations.network, stream);
    p->encoder.backward(w.encoder, activations.encoder, grad_h, stream);
    puf_dw_join(stream); // sycn dW GEMMs before muon reads weight grads.
}

Activations arch_reg_train(Arch* p, Weights& w,
        Allocator* acts, Allocator* grads, int B_TT) {
    Activations a;
    a.encoder = calloc(1, p->encoder.activation_size);
    a.decoder = calloc(1, p->decoder.activation_size);
    a.network = calloc(1, sizeof(MinGRUActivations));
    p->encoder.reg_train(w.encoder, a.encoder, acts, grads, B_TT);
    p->decoder.reg_train(w.decoder, a.decoder, acts, grads, B_TT);
    p->network.reg_train(w.network, a.network, acts, grads, B_TT);
    return a;
}

Activations arch_reg_rollout(Arch* p, Weights& w,
        Allocator* acts, int B_inf) {
    Activations a;
    a.encoder = calloc(1, p->encoder.activation_size);
    a.decoder = calloc(1, p->decoder.activation_size);
    a.network = calloc(1, sizeof(MinGRUActivations));
    p->encoder.reg_rollout(w.encoder, a.encoder, acts, B_inf);
    p->decoder.reg_rollout(w.decoder, a.decoder, acts, B_inf);
    p->network.reg_rollout(w.network, a.network, acts, B_inf);
    return a;
}

void weights_init(Arch* p, Weights& w,
        uint64_t* seed, cudaStream_t stream) {
    p->encoder.init_weights(w.encoder, seed, stream);
    p->decoder.init_weights(w.decoder, seed, stream);
    p->network.init_weights(w.network, seed, stream);
}

Weights weights_create(Arch* p, Allocator* params) {
    Weights w;
    w.encoder = p->encoder.create_weights(&p->encoder);
    w.decoder = p->decoder.create_weights(&p->decoder);
    w.network = p->network.create_weights(&p->network);
    p->encoder.reg_params(w.encoder, params);
    p->decoder.reg_params(w.decoder, params);
    p->network.reg_params(w.network, params);
    return w;
}

// Custom architectures for specific envs. Not yet
// happy with the API, but we can't narrow it yet
// because fast, general encoder arch is an
// unsolved research problem.
#include "ocean.cu"

// Build an Arch (ops + dims) for this env. Encoder/decoder algorithms are
// fixed at compile time; hidden_size/num_layers/horizon parameterize shape.
// Arch has no heap state so this returns by value; callers store it wherever.
Arch build_arch(int input_size, int hidden_size,
        int num_layers, int decoder_output_size, bool is_continuous, int horizon) {
    Encoder encoder = {
        .forward = encoder_forward,
        .backward = encoder_backward,
        .init_weights = encoder_init_weights,
        .reg_params = encoder_reg_params,
        .reg_train = encoder_reg_train,
        .reg_rollout = encoder_reg_rollout,
        .create_weights = encoder_create_weights,
        .in_dim = input_size, .out_dim = hidden_size,
        .activation_size = sizeof(EncoderActivations),
    };
    create_custom_encoder(&encoder);
    Decoder decoder = {
        .forward = decoder_forward,
        .backward = decoder_backward,
        .init_weights = decoder_init_weights,
        .reg_params = decoder_reg_params,
        .reg_train = decoder_reg_train,
        .reg_rollout = decoder_reg_rollout,
        .create_weights = decoder_create_weights,
        .hidden_dim = hidden_size,
        .output_dim = decoder_output_size,
        .continuous = is_continuous,
        .activation_size = sizeof(DecoderActivations),
    };
    create_custom_decoder(&decoder);
    Network network = {
        .forward = mingru_forward,
        .forward_train = mingru_forward_train,
        .backward = mingru_backward,
        .init_weights = mingru_init_weights,
        .reg_params = mingru_reg_params,
        .reg_train = mingru_reg_train,
        .reg_rollout = mingru_reg_rollout,
        .create_weights = mingru_create_weights,
        .hidden = hidden_size,
        .num_layers = num_layers,
        .horizon = horizon,
    };
    return Arch{
        .encoder = encoder, .decoder = decoder, .network = network,
    };
}

__global__ void muon_sum_sq_partials(float* __restrict__ partials,
        const precision_t* __restrict__ src, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int b = blockIdx.y;
    const precision_t* s = src + (long)b*n;
    float sum = 0.0f;
    for (int i = blockIdx.x*blockDim.x + tid; i < n;
            i += blockDim.x*gridDim.x) {
        float v = to_float(s[i]);
        sum += v*v;
    }
    sdata[tid] = sum;
    block_reduce_sum(sdata, &partials[b*gridDim.x + blockIdx.x],
        tid, blockDim.x, 1);
}

__global__ void muon_sum_sq_reduce(float* __restrict__ out,
        const float* __restrict__ partials, int num_blocks) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int b = blockIdx.y;
    sdata[tid] = (tid < num_blocks) ? partials[b*num_blocks + tid] : 0.0f;
    block_reduce_sum(sdata, &out[b], tid, blockDim.x, 1);
}

// Global grad clip by L2, then Nesterov into f32 momentum buffer.
__global__ void muon_clip_nesterov(float* __restrict__ mb,
        precision_t* __restrict__ gc, const float* __restrict__ sum_sq_ptr,
        float max_norm, float eps, float mu, int n) {
    float clip_coef = fminf(max_norm / (sqrtf(*sum_sq_ptr) + eps), 1.0f);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = to_float(gc[idx]) * clip_coef;
        float m = mu * mb[idx] + g;
        mb[idx] = m;
        gc[idx] = from_float(g + mu * m);
    }
}

// dst = src / max(sqrt(sum_sq), eps)  — NS input normalize into workspace
__global__ void muon_l2_normalize(precision_t* __restrict__ dst,
        const precision_t* __restrict__ src,
        const float* __restrict__ sum_sq_ptr, float eps, int n) {
    int b = blockIdx.y;
    float inv_norm = 1.0f / fmaxf(sqrtf(sum_sq_ptr[b]), eps);
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx < n) {
        long off = (long)b*n + idx;
        dst[off] = from_float(to_float(src[off]) * inv_norm);
    }
}

// Fold a*I + b*gram into gram_buf (which holds c*gram^2).
__global__ void muon_gram_poly(precision_t* __restrict__ gram_buf,
        const precision_t* __restrict__ gram, int M, float a, float b) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int mm = M*M;
    if (idx < mm) {
        long off = (long)blockIdx.y*mm + idx;
        float v = fmaf(b, to_float(gram[off]), to_float(gram_buf[off]));
        gram_buf[off] = from_float(idx % (M + 1) == 0 ? v + a : v);
    }
}

// wb = wb*(1 - lr*wd) - lr*update; mirror to bf16 param when non-NULL.
__global__ void muon_weight_update(float* __restrict__ wb,
        precision_t* __restrict__ param,
        const precision_t* __restrict__ update,
        const float* __restrict__ lr_ptr, float wd, int n) {
    float lr = *lr_ptr;
    float wd_scale = 1.0f - lr*wd;
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx < n) {
        float w = wb[idx]*wd_scale - lr*to_float(update[idx]);
        wb[idx] = w;
        if (param != NULL) {
            param[idx] = from_float(w);
        }
    }
}

constexpr double ns_coeffs[5][3] = {
    {4.0848, -6.8946, 2.9270},
    {3.9505, -6.3029, 2.6377},
    {3.7418, -5.5913, 2.3037},
    {2.8769, -3.1427, 1.2046},
    {2.8366, -3.0525, 1.2012},
};

struct MuonBatch {
    long offset, R, C;
    int batch;
};

// Muon optimizer. Our benchmarks show this is a major
// upgrade over Adam (weight decay not needed in RL).
struct Muon {
    double momentum;
    // Scalars / scratch: raw device ptrs. Tensors: allocator.
    float* lr;
    float* grad_norm;
    float* ns_norm;
    float* norm_partials;  // max_batch * 256
    Float mb;              // flat momentum buffer (param-sized)
    Prec gram, gram_buf, x_buf;
    MuonBatch* batches;
    int num_batches;
};

void muon_init(Muon* m, Allocator* param_alloc, double momentum, Allocator* alloc) {
    m->momentum = momentum;
    cudaMalloc((void**)&m->lr, sizeof(float));
    cudaMalloc((void**)&m->grad_norm, sizeof(float));
    m->mb = {.shape = {param_alloc->total_elems}};
    alloc_register(alloc, &m->mb);
    m->batches = (MuonBatch*)calloc(param_alloc->num_regs, sizeof(MuonBatch));
    m->num_batches = 0;
    long offset = 0, max_gram = 1, max_x = 1;
    int max_batch = 1;
    for (int i = 0; i < param_alloc->num_regs; i++) {
        AllocEntry& e = param_alloc->regs[i];
        long ne = numel(e.shape);
        if (ndim(e.shape) < 2) {
            offset += ne;
            continue;
        }
        long R = e.shape[0], C = ne / R, M = min(R, C);
        // Group consecutive equal-shape 2D params for strided batched NS.
        int batch = 1;
        if ((ne*(long)sizeof(precision_t)) % 16 == 0) {
            while (i + batch < param_alloc->num_regs) {
                AllocEntry& nxt = param_alloc->regs[i + batch];
                if (ndim(nxt.shape) < 2 || nxt.shape[0] != R
                        || numel(nxt.shape) != ne) {
                    break;
                }
                batch++;
            }
        }
        m->batches[m->num_batches++] = {
            .offset = offset, .R = R, .C = C, .batch = batch};
        max_gram = max(max_gram, (long)batch*M*M);
        max_x = max(max_x, (long)batch*ne);
        max_batch = max(max_batch, batch);
        offset += (long)batch*ne;
        i += batch - 1;
    }
    cudaMalloc((void**)&m->ns_norm, max_batch*sizeof(float));
    cudaMalloc((void**)&m->norm_partials, max_batch*256*sizeof(float));
    m->gram =     {.shape = {max_gram}};
    m->gram_buf = {.shape = {max_gram}};
    m->x_buf =    {.shape = {max_x}};
    alloc_register(alloc, &m->gram);
    alloc_register(alloc, &m->gram_buf);
    alloc_register(alloc, &m->x_buf);
}

void muon_step(Muon* m, Float weights, precision_t* param, Prec grads,
        float max_grad_norm, cudaStream_t stream = 0) {
    int n_grad = numel(grads.shape);
    int sum_blocks = min(grid_size(n_grad), 256);
    muon_sum_sq_partials<<<sum_blocks, 256, 0, stream>>>(
        m->norm_partials, grads.data, n_grad);
    muon_sum_sq_reduce<<<1, 256, 0, stream>>>(
        m->grad_norm, m->norm_partials, sum_blocks);
    muon_clip_nesterov<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
        m->mb.data, grads.data, m->grad_norm,
        max_grad_norm, 1e-6f, m->momentum, n_grad);

    // Batched NS over cached 2D param runs; 1D params stay in-place.
    for (int i = 0; i < m->num_batches; i++) {
        MuonBatch b = m->batches[i];
        precision_t* gc_ptr = grads.data + b.offset;
        long R = b.R, C = b.C, ne = R*C;
        long M = min(R, C), K = max(R, C), mm = M*M;
        bool tall = R > C;
        int batch = b.batch;

        int nblk = min(grid_size(ne), 256);
        muon_sum_sq_partials<<<dim3(nblk, batch), 256, 0, stream>>>(
            m->norm_partials, gc_ptr, ne);
        muon_sum_sq_reduce<<<dim3(1, batch), 256, 0, stream>>>(
            m->ns_norm, m->norm_partials, nblk);
        muon_l2_normalize<<<dim3(grid_size(ne), batch), BLOCK_SIZE, 0,
            stream>>>(m->x_buf.data, gc_ptr, m->ns_norm, 1e-7f, ne);

        // Start in x_buf so 5 steps land in gc_ptr (step 4 applies scale).
        float scale = sqrtf(fmaxf(1.0f, (float)R / (float)C));
        for (int s = 0; s < 5; s++) {
            precision_t* src = (s % 2 == 0) ? m->x_buf.data : gc_ptr;
            precision_t* dst = (s % 2 == 0) ? gc_ptr : m->x_buf.data;
            float sc = (s == 4) ? scale : 1.0f;
            cublas_gemm_batched(
                tall ? CUBLAS_OP_T : CUBLAS_OP_N,
                tall ? CUBLAS_OP_N : CUBLAS_OP_T,
                M, M, K, src, src, m->gram.data, batch, stream, 1.0f);
            cublas_gemm_batched(CUBLAS_OP_N, CUBLAS_OP_N, M, M, M,
                m->gram.data, m->gram.data, m->gram_buf.data,
                batch, stream, ns_coeffs[s][2]);
            muon_gram_poly<<<dim3(grid_size(mm), batch), BLOCK_SIZE, 0,
                stream>>>(m->gram_buf.data, m->gram.data, M,
                ns_coeffs[s][0], ns_coeffs[s][1]);
            cublas_gemm_batched(CUBLAS_OP_N, CUBLAS_OP_N, R, C, M,
                tall ? src : m->gram_buf.data,
                tall ? m->gram_buf.data : src,
                dst, batch, stream, sc);
        }
    }
    muon_weight_update<<<grid_size(n_grad), BLOCK_SIZE, 0, stream>>>(
        weights.data, param, grads.data, m->lr, 0.0f, n_grad);
}

// Train layout is (B, T). Views are sliced each mb; scratch is allocated.
struct TrainGraph {
    Prec mb_state;       // view into train_state (L, A, H); read with agent_off
    Prec mb_obs;         // view (B, T, input_size)
    Float mb_actions;    // view (B, T, num_atns)
    Prec mb_logprobs;    // view (B, T)
    Prec mb_terminals;   // view (B, T)
    Prec mb_rewards;     // view (B, T)
    Prec mb_advantages;  // scratch
    Prec mb_values;      // view: frozen rollout V (vf-clip)
    Prec mb_returns;     // view: aliases mb_gae_v after GAE (V+A)
    Prec mb_action_mask; // view (B, T, mask_size)
    Prec mb_imp;         // scratch
    Prec mb_gae_v;       // scratch: live V in, overwritten with returns
};

void register_train_buffers(TrainGraph& bufs, Allocator* alloc, int B, int T) {
    bufs = (TrainGraph){
        .mb_advantages =    {.shape = {B, T}},
        .mb_imp =           {.shape = {B, T}},
        .mb_gae_v =         {.shape = {B, T}},
    };
    alloc_register(alloc, &bufs.mb_advantages);
    alloc_register(alloc, &bufs.mb_imp);
    alloc_register(alloc, &bufs.mb_gae_v);
}

// TODO: test whether these finite/clamp guards improve continuous-control stability
// or just hide bad logits/actions.
__device__ __forceinline__ float finite_or_clamp(float x, float lo, float hi) {
    if (isnan(x)) {
        return 0.0f;
    }
    if (isinf(x)) {
        return x > 0.0f ? hi : lo;
    }
    return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ float safe_continuous_mean(const precision_t* logits, int idx) {
    return finite_or_clamp(to_float(logits[idx]), -1.0e6f, 1.0e6f);
}

__device__ __forceinline__ float safe_continuous_logstd(const precision_t* logstd, int idx) {
    return finite_or_clamp(to_float(logstd[idx]), -20.0f, 2.0f);
}

enum LossIdx {
    LOSS_PG = 0, LOSS_VF = 1, LOSS_ENT = 2, LOSS_TOTAL = 3,
    LOSS_OLD_APPROX_KL = 4, LOSS_APPROX_KL = 5, LOSS_CLIPFRAC = 6,
    LOSS_IMP = 7,
    LOSS_N = 8, NUM_LOSSES = 9,
};

constexpr int PPO_THREADS = 256;

// Per-env from ENV_HEADER (ocean/<env>/<env>.h).
#ifndef NUM_ATNS
#error "ENV_HEADER must #define NUM_ATNS (number of action heads)"
#endif
#ifndef ACT_SIZES
#error "ENV_HEADER must #define ACT_SIZES { ... } (classes per head)"
#endif
// Exact max head width for this env build — discrete logit cache size.
constexpr int ppo_max_head_classes() {
    constexpr int s[] = ACT_SIZES;
    int m = 0;
    for (int i = 0; i < NUM_ATNS; i++) {
        if (s[i] > m) {
            m = s[i];
        }
    }
    return m > 0 ? m : 1;
}
constexpr int PPO_MAX_HEAD_A = ppo_max_head_classes();

// Fused loss function. PPO clipped loss + value + entropy
// buffers + args are quite complex. We do the entire
// forward + backwards pass for the full loss function in one kernel
struct PPOGraphArgs {
    precision_t* imp;
    const float* actions;
    const precision_t* old_logprobs;
    const precision_t* advantages;
    const precision_t* values;
    const precision_t* returns;
};

struct PPOKernelArgs {
    float* grad_logits;
    float* grad_logstd; // For continuous actions
    float* grad_values_pred;
    const precision_t* logits;
    const precision_t* logstd; // Continuous only
    const precision_t* values_pred;
    const int* act_sizes;
    const precision_t* action_mask; // (N, T, A_total); always present
    int num_atns;
    float clip_coef, vf_clip_coef, vf_coef;
    const float* ent_coef;  // device ptr — host by-value bakes into CUDA graphs
    int T_seq, A_total, N;
    bool is_continuous;
};

struct PPOBufs {
    Float grad_logits, grad_values, grad_logstd;
    Float ppo_partials;
    float* ent_coef;     // device scalar (graphs cannot bake host by-value)
};

void register_ppo_buffers(PPOBufs& bufs, Allocator* alloc, int N, int T, int A_total, bool is_continuous) {
    long total = (long)N * T;
    int ppo_grid = ((int)total + PPO_THREADS - 1) / PPO_THREADS;
    bufs = (PPOBufs){
        .grad_logits = {.shape = {N, T, A_total}},
        .grad_values = {.shape = {N, T, 1}},
        .grad_logstd = {.shape = {N, T, A_total}},
        .ppo_partials = {.shape = {ppo_grid * LOSS_N}},
        .ent_coef = NULL,
    };
    alloc_register(alloc, &bufs.grad_logits);
    alloc_register(alloc, &bufs.grad_values);
    if (is_continuous) {
        alloc_register(alloc, &bufs.grad_logstd);
    }
    alloc_register(alloc, &bufs.ppo_partials);
    cudaMalloc((void**)&bufs.ent_coef, sizeof(float));
}

// Discrete only. mask is always present (env mask or synthetic all-ones).
__device__ __forceinline__ float load_logit_masked(
        const precision_t* __restrict__ logits, int logits_base,
        int logits_offset, int a,
        const precision_t* __restrict__ mask, int mask_base) {
    float l = to_float(logits[logits_base + logits_offset + a]);
    float m = to_float(mask[mask_base + logits_offset + a]);
    if (m == 0.0f) {
        l = -1e4f;
    }
    return l;
}

// Shared by sample_logits + ppo_loss. Fills cache[0..A) (sized PPO_MAX_HEAD_A).
__device__ __forceinline__ float ppo_discrete_logsumexp(
        const precision_t* __restrict__ logits, int logits_base,
        int logits_offset, int A,
        const precision_t* __restrict__ mask, int mask_base,
        float* __restrict__ cache) {
    float max_logit = -INFINITY;
    float sum = 0.0f;
    for (int a = 0; a < A; ++a) {
        float l = load_logit_masked(
            logits, logits_base, logits_offset, a, mask, mask_base);
        cache[a] = l;
        if (l > max_logit) {
            sum *= __expf(max_logit - l);
            max_logit = l;
        }
        sum += __expf(l - max_logit);
    }
    return max_logit + __logf(sum);
}

__device__ __forceinline__ void ppo_continuous_head(
        float mean, float log_std, float action,
        float* out_logp, float* out_entropy) {
    constexpr float HALF_LOG_2PI = 0.9189385332046727f;
    constexpr float HALF_1_PLUS_LOG_2PI = 1.4189385332046727f;
    float std = __expf(log_std);
    float normalized = (action - mean) / std;
    *out_logp = -0.5f * normalized * normalized - HALF_LOG_2PI - log_std;
    *out_entropy = HALF_1_PLUS_LOG_2PI + log_std;
}

// After decoder GEMM, before GAE. One logit walk: live V, ρ, logp=logit-lse.
// logp is written into grad_logits (overwritten with grads after GAE).
__global__ void cache_imp_and_v(
        Prec dec_out,
        const float* __restrict__ actions,
        const precision_t* __restrict__ old_logprobs,
        const precision_t* __restrict__ action_mask,
        Prec logstd,
        const int* __restrict__ act_sizes,
        precision_t* __restrict__ imp_out,
        precision_t* __restrict__ value_out,
        float* __restrict__ logps,
        float* __restrict__ new_lp_out) {
    int NT = (int)dec_out.shape[0] * (int)dec_out.shape[1];
    int fused_cols = (int)dec_out.shape[2];
    int A_total = fused_cols - 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NT) {
        return;
    }
    int logits_base = idx * fused_cols;
    int at_base = idx * A_total;
    precision_t* logits = dec_out.data;
    value_out[idx] = logits[logits_base + A_total];

    float new_lp = 0.0f;
    if (logstd.data) {
        for (int h = 0; h < NUM_ATNS; ++h) {
            float lp, ent;
            ppo_continuous_head(
                safe_continuous_mean(logits, logits_base + h),
                safe_continuous_logstd(logstd.data, h),
                actions[idx * NUM_ATNS + h], &lp, &ent);
            new_lp += lp;
        }
    } else {
#ifdef PUFFER_NETHACK
        int verb = (int)actions[idx * NUM_ATNS];
#endif
        constexpr int k_act_sizes[NUM_ATNS] = ACT_SIZES;
        int logits_offset = 0;
        #pragma unroll
        for (int h = 0; h < NUM_ATNS; ++h) {
            const int A = k_act_sizes[h];
            float cache[PPO_MAX_HEAD_A];
            float lse = ppo_discrete_logsumexp(
                logits, logits_base, logits_offset, A,
                action_mask, at_base, cache);
            #pragma unroll
            for (int a = 0; a < A; ++a) {
                logps[at_base + logits_offset + a] = cache[a] - lse;
            }
#ifdef PUFFER_NETHACK
            int used = nethack_head_used(verb, h);
            if (used) {
                int act = (int)actions[idx * NUM_ATNS + h];
                if (h == 0) {
                    float mix = 1.0f;
                    new_lp += nethack_verb_train_logp(
                        action_mask + at_base + logits_offset, A,
                        cache[act] - lse, &mix);
                } else {
                    new_lp += cache[act] - lse;
                }
            }
#else
            new_lp += cache[(int)actions[idx * NUM_ATNS + h]] - lse;
#endif
            logits_offset += A;
        }
    }
    new_lp_out[idx] = new_lp;
    imp_out[idx] = from_float(__expf(new_lp - to_float(old_logprobs[idx])));
}

Prec arch_forward_train(Arch* p, Weights& w,
        Activations& activations, Prec x,
        Prec state, Prec terminals, int agent_off,
        TrainGraph& g, Prec logstd, int* act_sizes,
        float* logps, float* new_lp, cudaStream_t stream) {
    int B = x.shape[0], TT = x.shape[1];
    Prec h = p->encoder.forward(w.encoder,
        activations.encoder, *puf_squeeze(&x, 0), stream);
    h = p->network.forward_train(w.network, *puf_unsqueeze(&h, 0, B, TT),
        state, terminals, activations.network, agent_off, stream);
    Prec dec_out = p->decoder.forward(
        w.decoder, activations.decoder, *puf_squeeze(&h, 0), stream);
    Prec dec = *puf_unsqueeze(&dec_out, 0, B, TT);
    int civ_blk = (B * TT <= 16384) ? 64 : BLOCK_SIZE;
    cache_imp_and_v<<<(B * TT + civ_blk - 1) / civ_blk, civ_blk, 0, stream>>>(
        dec, g.mb_actions.data, g.mb_logprobs.data, g.mb_action_mask.data,
        logstd, act_sizes, g.mb_imp.data, g.mb_gae_v.data, logps, new_lp);
    return dec;
}

__global__ void ppo_loss_compute(
        float* __restrict__ ppo_partials,
        PPOKernelArgs a, PPOGraphArgs g) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    int total_elements = a.N * a.T_seq;
    float inv_NT = 1.0f / float(total_elements);

    __shared__ float block_losses[LOSS_N][PPO_THREADS];
    for (int c = 0; c < LOSS_N; c++) {
        block_losses[c][tid] = 0.0f;
    }

    if (idx < total_elements) {
        int nt = idx;
        int logits_base = nt * (a.A_total + 1);
        int at_base = nt * a.A_total;  // logits-grad + mask base (A_total cols)

        float adv_for_pg = to_float(g.advantages[nt]);
        float val = to_float(g.values[nt]);
        float ret = to_float(g.returns[nt]);
        float val_pred = to_float(a.values_pred[logits_base]);
        float ent_coef = *a.ent_coef;
        float d_entropy_term = inv_NT * (-ent_coef);
        float logratio = a.grad_values_pred[nt] - to_float(g.old_logprobs[nt]);
        float ratio = __expf(logratio);

        // Value loss + gradient: 0.5 * max((v-r)^2, (v_clip-r)^2).
        // When clipped term wins, v_clip is constant in val_pred → grad 0.
        float v_error = val_pred - val;
        float v_clipped = val + fmaxf(-a.vf_clip_coef, fminf(a.vf_clip_coef, v_error));
        float v_loss_unclipped = (val_pred - ret) * (val_pred - ret);
        float v_loss_clipped = (v_clipped - ret) * (v_clipped - ret);
        float v_loss = 0.5f * fmaxf(v_loss_unclipped, v_loss_clipped);
        float d_val_pred = (v_loss_clipped > v_loss_unclipped) ? 0.0f : (val_pred - ret);
        a.grad_values_pred[nt] = inv_NT * a.vf_coef * d_val_pred;
        float clip_lo = 1.0f - a.clip_coef;
        float clip_hi = 1.0f + a.clip_coef;
        float ratio_clipped = fmaxf(clip_lo, fminf(clip_hi, ratio));
        float wa = -adv_for_pg;
        float pg_loss1 = wa * ratio;
        float pg_loss2 = wa * ratio_clipped;
        float pg_loss = fmaxf(pg_loss1, pg_loss2);
        float d_ratio = wa * inv_NT;
        if (pg_loss2 > pg_loss1 && (ratio <= clip_lo || ratio >= clip_hi)) {
            d_ratio = 0.0f;
        }
        float d_new_logp = d_ratio * ratio;
        float total_entropy = 0.0f;

        if (a.is_continuous) {
            for (int h = 0; h < a.num_atns; ++h) {
                float mean = safe_continuous_mean(a.logits, logits_base + h);
                float c_logstd = safe_continuous_logstd(a.logstd, h);
                float c_action = finite_or_clamp(
                    g.actions[nt * a.num_atns + h], -1.0e6f, 1.0e6f);
                float lp, ent;
                ppo_continuous_head(mean, c_logstd, c_action, &lp, &ent);
                total_entropy += ent;
                float std = __expf(c_logstd);
                float var = std * std;
                float diff = c_action - mean;
                a.grad_logits[at_base + h] = d_new_logp * diff / var;
                a.grad_logstd[nt * a.num_atns + h] =
                    d_new_logp * (diff * diff / var - 1.0f) + d_entropy_term;
            }
        } else {
#ifdef PUFFER_NETHACK
            int verb = (int)g.actions[nt * a.num_atns];
            float verb_mix_scale = 1.0f;
#endif
            constexpr int k_act_sizes[NUM_ATNS] = ACT_SIZES;
            int logits_offset = 0;
            #pragma unroll
            for (int h = 0; h < NUM_ATNS; ++h) {
                const int A = k_act_sizes[h];
#ifdef PUFFER_NETHACK
                if (!nethack_head_used(verb, h)) {
                    for (int j = 0; j < A; ++j) {
                        a.grad_logits[at_base + logits_offset + j] = 0.0f;
                    }
                    logits_offset += A;
                    continue;
                }
#endif
                int act = (int)g.actions[nt * NUM_ATNS + h];
                float ent = 0.0f;
                if constexpr (PPO_MAX_HEAD_A <= 16) {
                    float lp_c[PPO_MAX_HEAD_A];
                    float p_c[PPO_MAX_HEAD_A];
                    #pragma unroll
                    for (int j = 0; j < A; ++j) {
                        float logp = a.grad_logits[at_base + logits_offset + j];
                        float p = __expf(logp);
                        lp_c[j] = logp;
                        p_c[j] = p;
                        ent -= p * logp;
                    }
                    total_entropy += ent;
#ifdef PUFFER_NETHACK
                    float d_logp = d_new_logp;
                    if (h == 0) {
                        nethack_verb_train_logp(
                            a.action_mask + at_base + logits_offset, A,
                            lp_c[act], &verb_mix_scale);
                        d_logp *= verb_mix_scale;
                    }
#else
                    float d_logp = d_new_logp;
#endif
                    #pragma unroll
                    for (int j = 0; j < A; ++j) {
                        float logp = lp_c[j];
                        float p = p_c[j];
                        a.grad_logits[at_base + logits_offset + j] =
                            ((j == act ? 1.0f : 0.0f) - p) * d_logp
                            + d_entropy_term * p * (-ent - logp);
                    }
                } else {
                    for (int j = 0; j < A; ++j) {
                        float logp = a.grad_logits[at_base + logits_offset + j];
                        ent -= __expf(logp) * logp;
                    }
                    total_entropy += ent;
#ifdef PUFFER_NETHACK
                    float d_logp = d_new_logp;
                    if (h == 0) {
                        nethack_verb_train_logp(
                            a.action_mask + at_base + logits_offset, A,
                            a.grad_logits[at_base + act],
                            &verb_mix_scale);
                        d_logp *= verb_mix_scale;
                    }
#else
                    float d_logp = d_new_logp;
#endif
                    for (int j = 0; j < A; ++j) {
                        float logp = a.grad_logits[at_base + logits_offset + j];
                        float p = __expf(logp);
                        a.grad_logits[at_base + logits_offset + j] =
                            ((j == act ? 1.0f : 0.0f) - p) * d_logp
                            + d_entropy_term * p * (-ent - logp);
                    }
                }
                logits_offset += A;
            }
        }

        float thread_loss = (pg_loss + a.vf_coef * v_loss
            - ent_coef * total_entropy) * inv_NT;

        block_losses[LOSS_PG][tid] = pg_loss * inv_NT;
        block_losses[LOSS_VF][tid] = v_loss * inv_NT;
        block_losses[LOSS_ENT][tid] = total_entropy * inv_NT;
        block_losses[LOSS_TOTAL][tid] = thread_loss;
        block_losses[LOSS_OLD_APPROX_KL][tid] = (-logratio) * inv_NT;
        block_losses[LOSS_APPROX_KL][tid] = ((ratio - 1.0f) - logratio) * inv_NT;
        block_losses[LOSS_CLIPFRAC][tid] =
            (fabsf(ratio - 1.0f) > a.clip_coef ? 1.0f : 0.0f) * inv_NT;
        block_losses[LOSS_IMP][tid] = ratio * inv_NT;
    }

    block_reduce_sum(&block_losses[0][0], &ppo_partials[blockIdx.x * LOSS_N],
        tid, PPO_THREADS, LOSS_N);
}

// Deterministic reduction of per-block PPO loss partials + count increment.
// 256 threads cooperatively prefetch tiles of blocks into shared memory while
// LOSS_N lanes accumulate in exact block order (bitwise-identical FP32 sum).
__global__ void ppo_loss_reduce(
        float* __restrict__ losses_acc,
        const float* __restrict__ partials,
        int num_blocks) {
    constexpr int TILE_B = 32;
    __shared__ float sm[TILE_B * LOSS_N];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int base = 0; base < num_blocks; base += TILE_B) {
        int nb = min(TILE_B, num_blocks - base);
        int ne = nb * LOSS_N;
        if (tid < ne) {
            sm[tid] = partials[base * LOSS_N + tid];
        }
        __syncthreads();
        if (tid < LOSS_N) {
            #pragma unroll 8
            for (int b = 0; b < nb; b++) {
                sum += sm[b * LOSS_N + tid];
            }
        }
        __syncthreads();
    }
    if (tid < LOSS_N) {
        losses_acc[tid] += sum;
        if (tid == 0) {
            losses_acc[LOSS_N] += 1.0f;
        }
    }
}

void ppo_loss_fwd_bwd(
        Prec& dec_out,    // (N, T, fused_cols) - fused logits+value from decoder
        Prec& logstd,     // continuous logstd or empty
        TrainGraph& graph,
        int* act_sizes, float* losses_acc,
        float clip_coef, float vf_clip_coef, float vf_coef, const float* ent_coef,
        PPOBufs& bufs, bool is_continuous,
        cudaStream_t stream) {
    int N = dec_out.shape[0], T = dec_out.shape[1], fused_cols = dec_out.shape[2];
    int A_total = fused_cols - 1;  // last column is value
    int total = N * T;
    int ppo_grid = (total + PPO_THREADS - 1) / PPO_THREADS;

    PPOGraphArgs graph_args = {
        .imp = graph.mb_imp.data,
        .actions = graph.mb_actions.data,
        .old_logprobs = graph.mb_logprobs.data,
        .advantages = graph.mb_advantages.data,
        .values = graph.mb_values.data,
        .returns = graph.mb_returns.data,
    };

    PPOKernelArgs args = {
        .grad_logits = bufs.grad_logits.data,
        .grad_logstd = is_continuous ? bufs.grad_logstd.data : NULL,
        .grad_values_pred = bufs.grad_values.data,
        .logits = dec_out.data,
        .logstd = is_continuous ? logstd.data : NULL,
        .values_pred = dec_out.data + A_total,
        .act_sizes = act_sizes,
        .action_mask = graph.mb_action_mask.data,
        .num_atns = NUM_ATNS,
        .clip_coef = clip_coef, .vf_clip_coef = vf_clip_coef,
        .vf_coef = vf_coef,
        .ent_coef = ent_coef,
        .T_seq = T, .A_total = A_total, .N = N,
        .is_continuous = is_continuous,
    };
    ppo_loss_compute<<<ppo_grid, PPO_THREADS, 0, stream>>>(
            bufs.ppo_partials.data, args, graph_args);
    ppo_loss_reduce<<<1, 256, 0, stream>>>(
        losses_acc, bufs.ppo_partials.data, ppo_grid);
}

// Puffer advantage (GAE + V-trace ρ/c clips). One thread per row.
// 16B segment I/O (H % ADV_VEC_WIDTH == 0). Bench: tests/bench_puff_advantage.cu
constexpr int ADV_VEC_WIDTH = 16 / (int)sizeof(precision_t);

// Wide load/store of one ADV_VEC_WIDTH segment into float regs.
__device__ __forceinline__ void adv_ld(const precision_t* p, float* o) {
    if constexpr (sizeof(precision_t) == sizeof(float)) {
        float4 v = *(const float4*)p;
        o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
    } else {
        uint4 u = *(const uint4*)p;
        auto* b = (const __nv_bfloat16*)&u;
        #pragma unroll
        for (int i = 0; i < 8; i++) o[i] = __bfloat162float(b[i]);
    }
}
__device__ __forceinline__ void adv_st(precision_t* p, const float* o) {
    if constexpr (sizeof(precision_t) == sizeof(float)) {
        *(float4*)p = make_float4(o[0], o[1], o[2], o[3]);
    } else {
        __nv_bfloat16 b[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) b[i] = __float2bfloat16(o[i]);
        *(uint4*)p = *(const uint4*)b;
    }
}

// GAE / full truncated IS (V-trace ρ/c): ρ̄ on δ, c̄ on λ product.
// Same R_{t+1},D_{t+1} indexing as classic puffer_advantage.
__global__ void puff_advantage(const precision_t* values,
        const precision_t* rewards, const precision_t* dones,
        const precision_t* importance, precision_t* advantages,
        precision_t* returns,
        float gamma, float lambda, float rho_clip, float c_clip,
        int num_steps, int horizon) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_steps) return;
    int off = row * horizon;
    float lastlam = 0.f;
    float next_v = to_float(values[off + horizon - 1]);
    float next_d = to_float(dones[off + horizon - 1]);
    float next_r = to_float(rewards[off + horizon - 1]);

    for (int seg = horizon / ADV_VEC_WIDTH - 1; seg >= 0; seg--) {
        int base = off + seg * ADV_VEC_WIDTH;
        float v[ADV_VEC_WIDTH], r[ADV_VEC_WIDTH], d[ADV_VEC_WIDTH], imp[ADV_VEC_WIDTH];
        float adv[ADV_VEC_WIDTH] = {};
        float ret[ADV_VEC_WIDTH];
        adv_ld(values + base, v);
        adv_ld(rewards + base, r);
        adv_ld(dones + base, d);
        if (importance) {
            adv_ld(importance + base, imp);
        } else {
            #pragma unroll
            for (int i = 0; i < ADV_VEC_WIDTH; i++) {
                imp[i] = 1.f;
            }
        }
        // Last index H-1 left 0. First seg starts at width-2.
        int i0 = (seg + 1 == horizon / ADV_VEC_WIDTH) ? ADV_VEC_WIDTH - 2 : ADV_VEC_WIDTH - 1;
        #pragma unroll
        for (int i = i0; i >= 0; i--) {
            float nnt = 1.f - next_d;
            float rho_t = fminf(imp[i], rho_clip);
            float c_t = fminf(imp[i], c_clip);
            float delta = rho_t * (next_r + gamma * next_v * nnt - v[i]);
            lastlam = delta + gamma * lambda * c_t * lastlam * nnt;
            adv[i] = lastlam;
            next_v = v[i]; next_d = d[i]; next_r = r[i];
        }
        #pragma unroll
        for (int i = 0; i < ADV_VEC_WIDTH; i++) {
            ret[i] = v[i] + adv[i];
        }
        adv_st(advantages + base, adv);
        adv_st(returns + base, ret);
    }
}
