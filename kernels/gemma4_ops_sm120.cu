// gemma4_ops_sm120.cu - Blackwell sm_120 Zero-Spill Core Ops for Gemma-4-26B-A4B + Official DFlash-2
//   - On-GPU K=6 EXL3 embed_tokens decode (trellis [V, 1067] + signs [11, 256] * 53.0/16.0)
//   - Plain Gemma4RMSNorm (eps=1e-6), fused post-attn norm + residual add + 3 pre-FFN norms (MLP, MoE, Router)
//   - Gemma4TextRouter (128E Softmax Top-8 + per_expert_scale)
//   - GeLU-tanh gated MLP + SiLU gated MLP (DFlash-2)
//   - Fused MoE Top-8 Reduce + Post-FFN Norms (1, 2, comb) + Residual Add + Tap Export + Layer Scalar
//   - On-GPU Final Logit Softcap (30*tanh(x/30)) + Top-64/Top-P/Temp Sampler + Chain-8 + DFlash-2 Verify
//   - DFlash-2 Q/K Norm + RoPE (HD=128, theta=1e6) + Ring KV Store

#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>

static __device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float((uint32_t)u << 16);
}

static __device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

static __device__ __forceinline__ float block_reduce_sum_256(float v, float* sh) {
  int lane = threadIdx.x & 31;
  int wid  = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) sh[wid] = v;
  __syncthreads();
  float s = 0.0f;
  if (wid == 0) {
    s = (lane < 8) ? sh[lane] : 0.0f;
    s = warp_reduce_sum(s);
    if (lane == 0) sh[0] = s;
  }
  __syncthreads();
  return sh[0];
}

// Exact mul1 (cb==2) weight decode matching exl3_dq.cuh and qwen4_host.cpp to 0-ULP!
static __device__ __forceinline__ float mul1_decode_f32(uint32_t st) {
  constexpr uint32_t MUL1_M  = 0x83DCD12Du;
  constexpr uint32_t MAGIC_U = 0x4B000000u;
  constexpr float    MAGIC_F = 8389118.0f;
  constexpr float    K_INV   = 0.00676727294921875f;
  constexpr float    K_RESID = -0.0018157958984375f;
  uint32_t d;
  asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(st * MUL1_M), "r"(0x01010101u), "r"(MAGIC_U));
  float raw = __uint_as_float(d) - MAGIC_F;
  return fmaf(K_INV, raw, K_RESID);
}

// ----------------------------------------------------------------------------
// 1. On-GPU K=6 EXL3 embed_tokens decode -> FP32 [M, H=2816] (11 groups x 256!)
//    signs_scaled[11, 256] is pre-multiplied by (embed_scale / 16.0f) = (53.0f / 16.0f)!
//    mode == 0: tok_ids[m] from direct array
//    mode == 1: single token from *d_tok_id (CUDA-graph capturable M=1!)
//    mode == 2: DFlash-2 draft block: m==0 -> *d_tok_id, m>=1 -> mask_id!
// Grid: (11, M, 1), Block: (128, 1, 1) -> 1 block per (group, token), 256-pt FWHT in SMEM!
// ----------------------------------------------------------------------------
extern "C" __global__ void g4_embed_k6_f32(
    const uint16_t* __restrict__ trellis,      // [V, 11 * 97 = 1067]
    const float*    __restrict__ signs_scaled, // [11, 256] (pre-scaled by 53.0f / 16.0f)
    const int32_t*  __restrict__ tok_ids,      // [M] or scalar *d_tok_id
    float*          __restrict__ out_f32,      // [M, 2816]
    int vocab,
    int mode,
    int mask_id)
{
  __shared__ float sh_buf[256];
  __shared__ uint16_t sh_ring[97];

  const int grp = blockIdx.x;   // 0..10
  const int m   = blockIdx.y;   // 0..M-1
  const int tid = threadIdx.x;  // 0..127

  int tok = (mode == 0) ? tok_ids[m] : ((mode == 1 || m == 0) ? tok_ids[0] : mask_id);
  if (tok < 0 || tok >= vocab) tok = 0;

  const uint16_t* ring = trellis + (size_t)tok * 1067ULL + (size_t)grp * 97ULL;
  if (tid < 97) sh_ring[tid] = __ldg(ring + tid);
  __syncthreads();

  const float scale = __half2float(*reinterpret_cast<const half*>(&sh_ring[0]));
  const uint16_t* strm = sh_ring + 1;

  auto get_sym = [&](uint32_t k) -> uint32_t {
    uint32_t bit = k * 6u;
    uint32_t w = bit >> 4, sh = bit & 15u;
    uint32_t win = (uint32_t)strm[w] | ((uint32_t)strm[(w + 1u == 96u) ? 0u : (w + 1u)] << 16);
    return (win >> sh) & 63u;
  };

  // Each of 128 threads decodes 2 elements: k = tid and k = tid + 128
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    uint32_t k  = (uint32_t)(tid + pass * 128);
    uint32_t km1 = (k == 0u) ? 255u : (k - 1u);
    uint32_t km2 = (k < 2u) ? (k + 254u) : (k - 2u);
    uint32_t st = (get_sym(k) | (get_sym(km1) << 6) | (get_sym(km2) << 12)) & 0xFFFFu;
    sh_buf[k] = mul1_decode_f32(st) * scale;
  }
  __syncthreads();

  // 256-point FWHT in shared memory (8 butterfly stages, 128 threads = 1 butterfly per thread!)
  #pragma unroll
  for (int h = 1; h < 256; h <<= 1) {
    int blk = tid / h;
    int off = tid - blk * h;
    int i0  = blk * (h << 1) + off;
    int i1  = i0 + h;
    float a = sh_buf[i0];
    float b = sh_buf[i1];
    __syncthreads();
    sh_buf[i0] = a + b;
    sh_buf[i1] = a - b;
    __syncthreads();
  }

  float* dst = out_f32 + (size_t)m * 2816ULL + (size_t)grp * 256ULL;
  const float* sg = signs_scaled + (size_t)grp * 256ULL;
  dst[tid]       = sh_buf[tid]       * sg[tid];
  dst[tid + 128] = sh_buf[tid + 128] * sg[tid + 128];
}

// ----------------------------------------------------------------------------
// 2. Plain Gemma4RMSNorm (FP32 -> FP16, or FP16 -> FP16)
// Grid: (M, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void g4_rmsnorm_f32_to_f16(
    const float*    __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    half*           __restrict__ out_f16,
    int H,
    float eps)
{
  __shared__ float sh[8];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xm = x + (size_t)m * H;
  float sum = 0.0f;
  for (int i = tid; i < H; i += 256) {
    float v = xm[i];
    sum = fmaf(v, v, sum);
  }
  float inv = rsqrtf(block_reduce_sum_256(sum, sh) / (float)H + eps);
  half* om = out_f16 + (size_t)m * H;
  for (int i = tid; i < H; i += 256) {
    om[i] = __float2half(xm[i] * inv * bf16_to_f32(__ldg(w_bf16 + i)));
  }
}

extern "C" __global__ void g4_rmsnorm_f16_to_f16(
    const half*     __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    half*           __restrict__ out_f16,
    int H,
    float eps)
{
  __shared__ float sh[8];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const half* xm = x + (size_t)m * H;
  float sum = 0.0f;
  for (int i = tid; i < H; i += 256) {
    float v = __half2float(xm[i]);
    sum = fmaf(v, v, sum);
  }
  float inv = rsqrtf(block_reduce_sum_256(sum, sh) / (float)H + eps);
  half* om = out_f16 + (size_t)m * H;
  for (int i = tid; i < H; i += 256) {
    om[i] = __float2half(__half2float(xm[i]) * inv * bf16_to_f32(__ldg(w_bf16 + i)));
  }
}

extern "C" __global__ void g4_add_f32(
    float*       __restrict__ dst,
    const float* __restrict__ src,
    int N)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) dst[i] += src[i];
}

// ----------------------------------------------------------------------------
// 3. FUSED Post-Attention Norm + Residual Add + Pre-FFN Norms (MLP, MoE, Router)
//    Single pass over H=2816 (11 floats/thread in registers for 256 threads!):
//      resid = resid + rmsnorm(y_attn, post_attn_ln, eps)
//      x_mlp    = rmsnorm(resid, pre_ffn_ln, eps)    -> FP16
//      x_moe    = rmsnorm(resid, pre_ffn_ln2, eps)   -> FP16
//      x_router = rmsnorm_unweighted(resid, eps) * router_scale * inv_sqrt_H -> FP16
// Grid: (M, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void g4_post_attn_and_pre_ffn_norms(
    float*          __restrict__ resid,        // [M, 2816] in/out
    const float*    __restrict__ y_attn,       // [M, 2816]
    const uint16_t* __restrict__ post_attn_ln, // [2816] BF16
    const uint16_t* __restrict__ pre_ffn_ln,   // [2816] BF16
    const uint16_t* __restrict__ pre_ffn_ln2,  // [2816] BF16
    const uint16_t* __restrict__ router_scale, // [2816] BF16
    half*           __restrict__ x_mlp,        // [M, 2816] FP16
    half*           __restrict__ x_moe,        // [M, 2816] FP16
    half*           __restrict__ x_router,     // [M, 2816] FP16
    float eps)
{
  __shared__ float sh[8];
  constexpr int H = 2816;
  constexpr float INV_H = 1.0f / 2816.0f;
  constexpr float INV_SQRT_H = 0.018844459036110227f; // 2816^-0.5

  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  float* rm = resid + (size_t)m * H;
  const float* ym = y_attn + (size_t)m * H;

  float y_reg[11];
  float sum_y = 0.0f;
  #pragma unroll
  for (int k = 0; k < 11; ++k) {
    int idx = k * 256 + tid;
    float v = ym[idx];
    y_reg[k] = v;
    sum_y = fmaf(v, v, sum_y);
  }
  float inv_y = rsqrtf(block_reduce_sum_256(sum_y, sh) * INV_H + eps);

  float h_reg[11];
  float sum_h = 0.0f;
  #pragma unroll
  for (int k = 0; k < 11; ++k) {
    int idx = k * 256 + tid;
    float h = rm[idx] + y_reg[k] * inv_y * bf16_to_f32(__ldg(post_attn_ln + idx));
    rm[idx] = h;
    h_reg[k] = h;
    sum_h = fmaf(h, h, sum_h);
  }
  float inv_h = rsqrtf(block_reduce_sum_256(sum_h, sh) * INV_H + eps);
  float inv_r = inv_h * INV_SQRT_H;

  half* om1 = x_mlp    + (size_t)m * H;
  half* om2 = x_moe    + (size_t)m * H;
  half* omr = x_router + (size_t)m * H;
  #pragma unroll
  for (int k = 0; k < 11; ++k) {
    int idx = k * 256 + tid;
    float h = h_reg[k];
    om1[idx] = __float2half(h * inv_h * bf16_to_f32(__ldg(pre_ffn_ln   + idx)));
    om2[idx] = __float2half(h * inv_h * bf16_to_f32(__ldg(pre_ffn_ln2  + idx)));
    omr[idx] = __float2half(h * inv_r * bf16_to_f32(__ldg(router_scale + idx)));
  }
}

// ----------------------------------------------------------------------------
// 4. Gemma4TextRouter: 128E Softmax Top-8 + per_expert_scale
//    x_router: FP16 [M, 2816], proj_w: FP16 [128, 2816], per_exp_scale: BF16 [128]
//    Grid: (M, 1, 1), Block: (256, 1, 1) -> 128 groups of 2 threads (1 group per expert!)
//    (Plus fast multi-CTA M=1 version below for <6 us router latency!)
// ----------------------------------------------------------------------------
extern "C" __global__ void g4_router_128_top8(
    const half*     __restrict__ x_router,      // [M, 2816]
    const half*     __restrict__ proj_w_f16,    // [128, 2816]
    const uint16_t* __restrict__ per_exp_scale, // [128] BF16
    int32_t*        __restrict__ top_ids,       // [M, 8]
    float*          __restrict__ top_w,         // [M, 8]
    int H)
{
  __shared__ float sh_logits[128];
  __shared__ int32_t sh_idx[8];
  __shared__ float   sh_val[8];

  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int ex = tid >> 1;  // 0..127
  const int sub = tid & 1;  // 0..1

  const half2* xm = reinterpret_cast<const half2*>(x_router + (size_t)m * H);
  const half2* wm = reinterpret_cast<const half2*>(proj_w_f16 + (size_t)ex * H);
  const int H2 = H >> 1;

  float acc = 0.0f;
  for (int i = sub; i < H2; i += 2) {
    float2 xv = __half22float2(xm[i]);
    float2 wv = __half22float2(wm[i]);
    acc = fmaf(xv.x, wv.x, acc);
    acc = fmaf(xv.y, wv.y, acc);
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  if (sub == 0) sh_logits[ex] = acc;
  __syncthreads();

  if (tid == 0) {
    float mx = sh_logits[0];
    for (int e = 1; e < 128; ++e) mx = fmaxf(mx, sh_logits[e]);
    float esum = 0.0f;
    for (int e = 0; e < 128; ++e) {
      float p = expf(sh_logits[e] - mx);
      sh_logits[e] = p;
      esum += p;
    }
    float inv_e = 1.0f / fmaxf(esum, 1e-30f);
    for (int e = 0; e < 128; ++e) sh_logits[e] *= inv_e;

    #pragma unroll
    for (int k = 0; k < 8; ++k) { sh_idx[k] = 0; sh_val[k] = -1.0f; }
    for (int e = 0; e < 128; ++e) {
      float p = sh_logits[e];
      if (p > sh_val[7]) {
        int pos = 7;
        while (pos > 0 && p > sh_val[pos - 1]) {
          sh_val[pos] = sh_val[pos - 1];
          sh_idx[pos] = sh_idx[pos - 1];
          --pos;
        }
        sh_val[pos] = p;
        sh_idx[pos] = e;
      }
    }
    float top_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) top_sum += sh_val[k];
    float inv_t = 1.0f / fmaxf(top_sum, 1e-30f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int e = sh_idx[k];
      top_ids[m * 8 + k] = e;
      top_w[m * 8 + k]   = (sh_val[k] * inv_t) * bf16_to_f32(per_exp_scale[e]);
    }
  }
}

// Fast Multi-CTA M=1 Router (128 CTAs x 128 threads -> saturates 36 SMs, ~5 us!)
// router_tmp: float[132] (0..127 = logits, [128] = atomic counter init 0)
extern "C" __global__ void g4_router_128_top8_m1(
    const half*     __restrict__ x_router,      // [2816]
    const half*     __restrict__ proj_w_f16,    // [128, 2816]
    const uint16_t* __restrict__ per_exp_scale, // [128] BF16
    float*          __restrict__ router_tmp,    // [132]
    int32_t*        __restrict__ top_ids,       // [8]
    float*          __restrict__ top_w)         // [8]
{
  __shared__ float sh_w[4];
  __shared__ int32_t sh_idx[8];
  __shared__ float   sh_val[8];
  const int ex  = blockIdx.x;  // 0..127
  const int tid = threadIdx.x; // 0..127
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const half2* xm = reinterpret_cast<const half2*>(x_router);
  const half2* wm = reinterpret_cast<const half2*>(proj_w_f16 + (size_t)ex * 2816ULL);
  float acc = 0.0f;
  // 2816 / 2 = 1408 half2 = 11 * 128 EXACT!
  #pragma unroll
  for (int k = 0; k < 11; ++k) {
    int i = k * 128 + tid;
    float2 xv = __half22float2(__ldg(xm + i));
    float2 wv = __half22float2(__ldg(wm + i));
    acc = fmaf(xv.x, wv.x, acc);
    acc = fmaf(xv.y, wv.y, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) sh_w[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    float s = (lane < 4) ? sh_w[lane] : 0.0f;
    s = warp_reduce_sum(s);
    if (lane == 0) {
      router_tmp[ex] = s;
      __threadfence();
      uint32_t* cnt = reinterpret_cast<uint32_t*>(router_tmp + 128);
      if (atomicAdd(cnt, 1u) == 127u) {
        *cnt = 0u;
        float mx = router_tmp[0];
        for (int e = 1; e < 128; ++e) mx = fmaxf(mx, router_tmp[e]);
        float esum = 0.0f;
        for (int e = 0; e < 128; ++e) {
          float p = expf(router_tmp[e] - mx);
          router_tmp[e] = p;
          esum += p;
        }
        float inv_e = 1.0f / fmaxf(esum, 1e-30f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { sh_idx[k] = 0; sh_val[k] = -1.0f; }
        for (int e = 0; e < 128; ++e) {
          float p = router_tmp[e] * inv_e;
          if (p > sh_val[7]) {
            int pos = 7;
            while (pos > 0 && p > sh_val[pos - 1]) {
              sh_val[pos] = sh_val[pos - 1];
              sh_idx[pos] = sh_idx[pos - 1];
              --pos;
            }
            sh_val[pos] = p;
            sh_idx[pos] = e;
          }
        }
        float top_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) top_sum += sh_val[k];
        float inv_t = 1.0f / fmaxf(top_sum, 1e-30f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          int e = sh_idx[k];
          top_ids[k] = e;
          top_w[k]   = (sh_val[k] * inv_t) * bf16_to_f32(per_exp_scale[e]);
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 5. Gated Activations: GeLU-tanh (Gemma-4, zeroes padded cols >= active_N) & SiLU (DFlash-2)
// Grid: ((M * N + 255) / 256, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void g4_gelu_tanh_mul_f16(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half*       __restrict__ out,
    int total_elems,
    int row_stride,
    int active_cols)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  int col = idx % row_stride;
  if (col >= active_cols) {
    out[idx] = __float2half(0.0f);
    return;
  }
  float g = __half2float(gate[idx]);
  float u = __half2float(up[idx]);
  float inner = 0.7978845608028654f * fmaf(0.044715f, g * g * g, g);
  float y = 0.5f * g * (1.0f + tanhf(inner)) * u;
  out[idx] = __float2half(y);
}

extern "C" __global__ void g4_silu_mul_f16(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half*       __restrict__ out,
    int total_elems)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  float g = __half2float(gate[idx]);
  float u = __half2float(up[idx]);
  out[idx] = __float2half((g / (1.0f + expf(-g))) * u);
}

// ----------------------------------------------------------------------------
// 6. FUSED End-of-Layer Combine:
//      h1     = rmsnorm(mlp_out, post_ffn_ln1, eps)
//      h2_raw = sum_{k=0..7} top_w[m, k] * moe_out[m*8 + k]
//      h2     = rmsnorm(h2_raw, post_ffn_ln2, eps)
//      resid  = resid + rmsnorm(h1 + h2, post_ffn_ln, eps)
//      if (tap_mode == 1) tap_out = clamp(resid, -65504, 65504).half()
//      resid *= layer_scalar
//      if (tap_mode == 2) tap_out = clamp(resid, -65504, 65504).half()
//    Optionally also computes next_x_attn = rmsnorm(resid, next_in_ln, eps) if next_in_ln != NULL!
// Grid: (M, 1, 1), Block: (256, 1, 1) -> 11 floats/thread in registers, ZERO extra global passes!
// ----------------------------------------------------------------------------
extern "C" __global__ void g4_ffn_combine_scalar_f32(
    float*          __restrict__ resid,        // [M, 2816] in/out
    const float*    __restrict__ mlp_out,      // [M, 2816]
    const float*    __restrict__ moe_out,      // [M, 8, 2816]
    const float*    __restrict__ top_w,        // [M, 8]
    const uint16_t* __restrict__ post_ffn_ln1, // [2816] BF16
    const uint16_t* __restrict__ post_ffn_ln2, // [2816] BF16
    const uint16_t* __restrict__ post_ffn_ln,  // [2816] BF16
    const uint16_t* __restrict__ next_in_ln,   // [2816] BF16 or NULL
    half*           __restrict__ next_x_out,   // [M, 2816] FP16 or NULL
    half*           __restrict__ tap_out,      // [M, n_taps, 2816] FP16 or NULL
    int tap_slot,
    int n_taps,
    int tap_mode,                              // 0=none, 1=before_scalar, 2=after_scalar
    float layer_scalar,
    float eps)
{
  __shared__ float sh[8];
  constexpr int H = 2816;
  constexpr float INV_H = 1.0f / 2816.0f;

  const int m = blockIdx.x;
  const int tid = threadIdx.x;

  float w[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) w[k] = top_w[m * 8 + k];

  const float* m1 = mlp_out + (size_t)m * H;
  const float* e0 = moe_out + (size_t)(m * 8 + 0) * H;
  const float* e1 = moe_out + (size_t)(m * 8 + 1) * H;
  const float* e2 = moe_out + (size_t)(m * 8 + 2) * H;
  const float* e3 = moe_out + (size_t)(m * 8 + 3) * H;
  const float* e4 = moe_out + (size_t)(m * 8 + 4) * H;
  const float* e5 = moe_out + (size_t)(m * 8 + 5) * H;
  const float* e6 = moe_out + (size_t)(m * 8 + 6) * H;
  const float* e7 = moe_out + (size_t)(m * 8 + 7) * H;

  float r1[11], r2[11];
  float s1 = 0.0f, s2 = 0.0f;
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    int i = j * 256 + tid;
    float v1 = m1[i];
    float v2 = fmaf(w[0], e0[i], fmaf(w[1], e1[i], fmaf(w[2], e2[i], fmaf(w[3], e3[i],
               fmaf(w[4], e4[i], fmaf(w[5], e5[i], fmaf(w[6], e6[i], w[7] * e7[i])))))));
    r1[j] = v1; s1 = fmaf(v1, v1, s1);
    r2[j] = v2; s2 = fmaf(v2, v2, s2);
  }
  float inv1 = rsqrtf(block_reduce_sum_256(s1, sh) * INV_H + eps);
  float inv2 = rsqrtf(block_reduce_sum_256(s2, sh) * INV_H + eps);

  float sc = 0.0f;
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    int i = j * 256 + tid;
    float h1 = r1[j] * inv1 * bf16_to_f32(__ldg(post_ffn_ln1 + i));
    float h2 = r2[j] * inv2 * bf16_to_f32(__ldg(post_ffn_ln2 + i));
    float hc = h1 + h2;
    r1[j] = hc;
    sc = fmaf(hc, hc, sc);
  }
  float invc = rsqrtf(block_reduce_sum_256(sc, sh) * INV_H + eps);

  float* rm = resid + (size_t)m * H;
  half* tm = (tap_mode != 0 && tap_out != nullptr)
      ? (tap_out + ((size_t)m * n_taps + tap_slot) * H)
      : nullptr;

  float sh_next = 0.0f;
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    int i = j * 256 + tid;
    float h = rm[i] + r1[j] * invc * bf16_to_f32(__ldg(post_ffn_ln + i));
    if (tap_mode == 1 && tm != nullptr) {
      tm[i] = __float2half(fminf(65504.0f, fmaxf(-65504.0f, h)));
    }
    h *= layer_scalar;
    rm[i] = h;
    if (tap_mode == 2 && tm != nullptr) {
      tm[i] = __float2half(fminf(65504.0f, fmaxf(-65504.0f, h)));
    }
    r1[j] = h;
    sh_next = fmaf(h, h, sh_next);
  }

  if (next_in_ln != nullptr && next_x_out != nullptr) {
    float invn = rsqrtf(block_reduce_sum_256(sh_next, sh) * INV_H + eps);
    half* om = next_x_out + (size_t)m * H;
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
      int i = j * 256 + tid;
      om[i] = __float2half(r1[j] * invn * bf16_to_f32(__ldg(next_in_ln + i)));
    }
  }
}

// ----------------------------------------------------------------------------
// 7. Argmax, Softcap+Top-64/Top-P/Temp GPU Sampler, Chain-8, & DFlash-2 Verify
// ----------------------------------------------------------------------------
extern "C" __global__ void g4_argmax_f32(
    const float* __restrict__ logits, // [M, vocab]
    int32_t*     __restrict__ out_ids, // [M]
    int vocab)
{
  __shared__ float   sh_v[256];
  __shared__ int32_t sh_i[256];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = logits + (size_t)m * vocab;
  float bv = -1e38f;
  int32_t bi = 0;
  for (int i = tid; i < vocab; i += 256) {
    float v = __ldg(row + i);
    if (v > bv) { bv = v; bi = i; }
  }
  sh_v[tid] = bv; sh_i[tid] = bi;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      float ov = sh_v[tid + s];
      int32_t oi = sh_i[tid + s];
      if (ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid])) {
        sh_v[tid] = ov; sh_i[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_ids[m] = sh_i[0];
}

// On-GPU Gemma-4 Softcap (30*tanh(x/30)) + Top-64 / Top-P / Temp Sampler
// samp_cfg: [0]=temp_bits, [1]=top_p_bits, [2]=top_k, [3]=seed, [4]=softcap_bits (30.0f)
extern "C" __global__ void g4_sample_top64_softcap_f32(
    const float*    __restrict__ logits,
    int32_t*        __restrict__ out_id,
    const uint32_t* __restrict__ samp_cfg,
    const int32_t*  __restrict__ d_pos,
    int vocab)
{
  __shared__ float   sh_v[512];
  __shared__ int32_t sh_i[512];
  __shared__ float   top_v[64];
  __shared__ int32_t top_i[64];

  const int tid = threadIdx.x;
  float v0 = -1e38f, v1 = -1e38f;
  int32_t i0 = 0, i1 = 0;

  for (int i = tid; i < vocab; i += 256) {
    float v = __ldg(logits + i);
    if (v > v0) { v1 = v0; i1 = i0; v0 = v; i0 = i; }
    else if (v > v1) { v1 = v; i1 = i; }
  }
  sh_v[tid]       = v0; sh_i[tid]       = i0;
  sh_v[tid + 256] = v1; sh_i[tid + 256] = i1;
  __syncthreads();

  if (tid == 0) {
    float temp    = __uint_as_float(samp_cfg[0]);
    float top_p   = __uint_as_float(samp_cfg[1]);
    int   top_k   = (int)samp_cfg[2];
    uint32_t seed = samp_cfg[3];
    float softcap = __uint_as_float(samp_cfg[4]);
    uint32_t pos  = (uint32_t)(*d_pos);

    if (temp <= 1e-6f) {
      float bv = -1e38f; int32_t bi = 0;
      for (int j = 0; j < 256; ++j) {
        if (sh_v[j] > bv || (sh_v[j] == bv && sh_i[j] < bi)) { bv = sh_v[j]; bi = sh_i[j]; }
      }
      out_id[0] = bi;
      return;
    }

    int K = (top_k > 0 && top_k < 64) ? top_k : 64;
    for (int k = 0; k < K; ++k) {
      float bv = -1e38f; int bj = -1;
      for (int j = 0; j < 512; ++j) {
        if (sh_v[j] > bv) { bv = sh_v[j]; bj = j; }
      }
      if (bj < 0) { K = k; break; }
      // Apply Gemma-4 final_logit_softcapping monotonically AFTER top-K selection (exact!)
      top_v[k] = (softcap > 0.0f) ? (softcap * tanhf(bv / softcap)) : bv;
      top_i[k] = sh_i[bj];
      sh_v[bj] = -1e38f;
    }

    float max_v = top_v[0];
    float inv_t = 1.0f / temp;
    float sum_p = 0.0f;
    for (int k = 0; k < K; ++k) {
      float p = expf((top_v[k] - max_v) * inv_t);
      top_v[k] = p;
      sum_p += p;
    }
    float inv_sum = 1.0f / fmaxf(sum_p, 1e-30f);
    for (int k = 0; k < K; ++k) top_v[k] *= inv_sum;

    int keep = K;
    if (top_p > 0.0f && top_p < 1.0f) {
      float cs = 0.0f;
      for (int k = 0; k < K; ++k) {
        cs += top_v[k];
        if (cs >= top_p) { keep = k + 1; break; }
      }
    }
    float keep_sum = 0.0f;
    for (int k = 0; k < keep; ++k) keep_sum += top_v[k];

    uint64_t z = ((uint64_t)seed << 32) ^ ((uint64_t)pos * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = (float)((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f) * keep_sum;

    float acc = 0.0f;
    int32_t chosen = top_i[0];
    for (int k = 0; k < keep; ++k) {
      acc += top_v[k];
      if (u <= acc) { chosen = top_i[k]; break; }
    }
    out_id[0] = chosen;
  }
}

extern "C" __global__ void g4_inc_pos_record(
    int32_t*       __restrict__ d_pos,
    const int32_t* __restrict__ d_tok,
    int32_t*       __restrict__ out_hist,
    int step)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out_hist[step] = d_tok[0];
    d_pos[0] += 1;
  }
}

// DFlash-2 On-GPU Verify Match (greedy):
//   draft_ids[0..B-1] = [anchor, d_1, ..., d_{B-1}]
//   ver_ids[0..B-1]   = argmax target logits at each position 0..B-1
//   Outputs:
//     out_n_acc[0]    = k in [1..B] (# of accepted tokens: d_1..d_{k-1} + bonus ver_ids[k-1])
//     out_toks[0..k-1]= ver_ids[0..k-1] (the k emitted tokens!)
//     d_anchor[0]     = ver_ids[k-1] (next round's anchor token!)
//     d_pos[0]       += k
extern "C" __global__ void g4_df2_verify_match(
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ ver_ids,
    int32_t*       __restrict__ out_n_acc,
    int32_t*       __restrict__ out_toks,
    int32_t*       __restrict__ d_anchor,
    int32_t*       __restrict__ d_pos,
    int B)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int n_acc = 1;
    out_toks[0] = ver_ids[0];
    for (int i = 0; i < B - 1; ++i) {
      if (ver_ids[i] == draft_ids[i + 1]) {
        out_toks[n_acc] = ver_ids[i + 1];
        n_acc++;
      } else {
        break;
      }
    }
    out_n_acc[0] = n_acc;
    d_anchor[0]  = ver_ids[n_acc - 1];
    d_pos[0]    += n_acc;
  }
}

// Chained Multi-Round DFlash-2 Verify Match Accumulator + On-GPU d_df2_pos Advance!
//   Eliminates host write_vram(d_df2_pos) AND supports R=1..4 chained DFlash-2 rounds per USB4 submit!
extern "C" __global__ void g4_df2_verify_match_accum(
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ ver_ids,
    int32_t*       __restrict__ d_round_acc, // scalar: accepted in THIS round (used by df2_kv_update!)
    int32_t*       __restrict__ d_total_acc, // scalar: cumulative accepted across chained rounds (packed before out_toks!)
    int32_t*       __restrict__ out_toks,    // [R * B] appended tokens
    int32_t*       __restrict__ d_anchor,    // scalar: updated to next anchor
    int32_t*       __restrict__ d_pos,       // scalar: advanced by n_acc
    int B,
    int is_first)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int prev = is_first ? 0 : d_total_acc[0];
    int n_acc = 1;
    out_toks[prev] = ver_ids[0];
    for (int i = 0; i < B - 1; ++i) {
      if (ver_ids[i] == draft_ids[i + 1]) {
        out_toks[prev + n_acc] = ver_ids[i + 1];
        n_acc++;
      } else {
        break;
      }
    }
    d_round_acc[0] = n_acc;
    d_total_acc[0] = prev + n_acc;
    d_anchor[0]    = ver_ids[n_acc - 1];
    d_pos[0]      += n_acc;
  }
}

extern "C" __global__ void g4_df2_advance_pos(
    int32_t*       __restrict__ d_df2_pos,
    const int32_t* __restrict__ d_round_acc)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    d_df2_pos[0] += d_round_acc[0];
  }
}

// ----------------------------------------------------------------------------
// 8. DFlash-2 Q/K Per-Head RMSNorm + NEOX RoPE (HD=128, theta=1e6) + Ring KV Store
//    (a) Context KV update: k_in [n_new, 8, 128], v_in [n_new, 8, 128] -> ring[ring_cap, 8, 128]
//        Grid: (n_new, 8, 1), Block: (64, 1, 1) (each thread = pair (d, d+64)!)
//    (b) Draft block Q/K norm+RoPE: q_in [B, 32, 128], k_in [B, 8, 128] -> in-place/out
//        Grid: (B, 40, 1), Block: (64, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void g4_df2_ctx_kv_store_f16(
    const half*     __restrict__ k_in,        // [M, 8, 128]
    const half*     __restrict__ v_in,        // [M, 8, 128]
    const uint16_t* __restrict__ k_norm_bf16, // [128]
    half*           __restrict__ k_ring,      // [ring_cap, 8, 128]
    half*           __restrict__ v_ring,      // [ring_cap, 8, 128]
    const int32_t*  __restrict__ d_pos0,      // scalar start pos in DFlash-2 KV
    const int32_t*  __restrict__ d_n_valid,   // optional: if non-null, skip m >= *d_n_valid
    int ring_cap,                             // power of 2 (2048 or 4096)
    float rope_theta,
    float eps)
{
  __shared__ float sh_w[2];
  const int m = blockIdx.x;
  if (d_n_valid != nullptr && m >= (*d_n_valid)) return;
  const int kvh = blockIdx.y; // 0..7
  const int d   = threadIdx.x; // 0..63
  const int pos = (*d_pos0) + m;

  const half* ks = k_in + ((size_t)m * 8 + kvh) * 128;
  float x0 = __half2float(ks[d]);
  float x1 = __half2float(ks[d + 64]);
  float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0) sh_w[d >> 5] = ss;
  __syncthreads();
  float tot = sh_w[0] + sh_w[1];
  float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
  x0 = x0 * inv * bf16_to_f32(__ldg(k_norm_bf16 + d));
  x1 = x1 * inv * bf16_to_f32(__ldg(k_norm_bf16 + d + 64));

  float freq = powf(rope_theta, -((float)(2 * d) / 128.0f));
  float cs, sn;
  __sincosf((float)pos * freq, &sn, &cs);
  float r0 = fmaf(x0, cs, -x1 * sn);
  float r1 = fmaf(x1, cs,  x0 * sn);

  const int slot = pos & (ring_cap - 1);
  const size_t dst_off = ((size_t)slot * 8 + kvh) * 128;
  k_ring[dst_off + d]      = __float2half(r0);
  k_ring[dst_off + d + 64] = __float2half(r1);

  const half* vs = v_in + ((size_t)m * 8 + kvh) * 128;
  v_ring[dst_off + d]      = vs[d];
  v_ring[dst_off + d + 64] = vs[d + 64];
}

extern "C" __global__ void g4_df2_qk_norm_rope_f16(
    half*           __restrict__ q_io,        // [B, 32, 128]
    half*           __restrict__ k_io,        // [B, 8, 128]
    const uint16_t* __restrict__ q_norm_bf16, // [128]
    const uint16_t* __restrict__ k_norm_bf16, // [128]
    const int32_t*  __restrict__ d_pos0,      // scalar start pos of draft block
    float rope_theta,
    float eps)
{
  __shared__ float sh_w[2];
  const int m = blockIdx.x;
  const int h = blockIdx.y; // 0..31 = Q, 32..39 = K
  const int d = threadIdx.x; // 0..63
  const int pos = (*d_pos0) + m;

  half* ptr = (h < 32)
      ? (q_io + ((size_t)m * 32 + h) * 128)
      : (k_io + ((size_t)m * 8 + (h - 32)) * 128);
  const uint16_t* w = (h < 32) ? q_norm_bf16 : k_norm_bf16;

  float x0 = __half2float(ptr[d]);
  float x1 = __half2float(ptr[d + 64]);
  float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0) sh_w[d >> 5] = ss;
  __syncthreads();
  float inv = rsqrtf((sh_w[0] + sh_w[1]) * (1.0f / 128.0f) + eps);
  x0 = x0 * inv * bf16_to_f32(__ldg(w + d));
  x1 = x1 * inv * bf16_to_f32(__ldg(w + d + 64));

  float freq = powf(rope_theta, -((float)(2 * d) / 128.0f));
  float cs, sn;
  __sincosf((float)pos * freq, &sn, &cs);
  ptr[d]      = __float2half(fmaf(x0, cs, -x1 * sn));
  ptr[d + 64] = __float2half(fmaf(x1, cs,  x0 * sn));
}

extern "C" __global__ void g4_df2_pack_draft_block(
    const int32_t* __restrict__ d_anchor,
    const int32_t* __restrict__ d_draft_tail, // [B-1] argmax from DFlash-2
    int32_t*       __restrict__ d_block_ids,  // [B]
    int B)
{
  int i = threadIdx.x;
  if (i == 0) d_block_ids[0] = d_anchor[0];
  else if (i < B) d_block_ids[i] = d_draft_tail[i - 1];
}
