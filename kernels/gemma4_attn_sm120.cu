// gemma4_attn_sm120.cu - Blackwell sm_120 Zero-Spill Attention Suite for Gemma-4-26B-A4B + DFlash-2
//   1. Gemma-4 Sliding-Window Attention (25L, NQ=16, NKV=8, HD=256, GQA=2, window=1024, sm_scale=1.0, FP16 ring)
//   2. Gemma-4 Full Attention Single-Tensor K=V Q8_0 (5L, NQ=16, NKV=2, HD=512, GQA=8, max_ctx=262K, sm_scale=1.0)
//      - 8-warp GQA-8 shared-SMEM single-tensor K=V -> 16x less KV VRAM traffic vs standard FP16 MHA!
//      - 4x128-dim per-group Q8_0 blocks -> 520 B/head-token = 1.270 GiB for full 262,144 tokens across all 5L!
//      - Exact on-the-fly 64-pair proportional RoPE (theta=1e6, factor=0.25) + pre-scaled unrotated 384 dims!
//   3. DFlash-2 Cross+Self Attention (5L, NQ=32, NKV=8, HD=128, GQA=4, sm_scale=1/sqrt(128), FP16 ring)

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

static __device__ __forceinline__ float warp_reduce_max(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// ============================================================================
// 1. GEMMA-4 SLIDING-WINDOW ATTENTION (NQ=16, NKV=8, HD=256, window=1024, sm_scale=1.0)
// ============================================================================

// Q/K RMSNorm + NEOX RoPE (HD=256, theta=1e4) + Unweighted V-Norm + FP16 Ring Store
// Grid: (M, 16 + 8, 1) = (M, 24, 1), Block: (128, 1, 1) (each thread = pair (d, d+128)!)
extern "C" __global__ void g4_swa_qkv_norm_rope_store_f16(
    const half*     __restrict__ q_in,        // [M, 16, 256]
    const half*     __restrict__ k_in,        // [M, 8, 256]
    const half*     __restrict__ v_in,        // [M, 8, 256]
    const uint16_t* __restrict__ q_norm_bf16, // [256]
    const uint16_t* __restrict__ k_norm_bf16, // [256]
    half*           __restrict__ q_out,       // [M, 16, 256]
    half*           __restrict__ k_ring,      // [2048, 8, 256] (power-of-2 ring >= 1024+B for spec-safe wrap!)
    half*           __restrict__ v_ring,      // [2048, 8, 256]
    const int32_t*  __restrict__ d_pos,       // scalar pos_base
    float rope_theta,
    float eps)
{
  __shared__ float sh_w[4];
  const int m = blockIdx.x;
  const int h = blockIdx.y;   // 0..15 = Q, 16..23 = KV (0..7)
  const int d = threadIdx.x;  // 0..127 (pair d, d+128)
  const int wid = d >> 5;
  const int lane = d & 31;
  const int pos = (*d_pos) + m;

  float freq = powf(rope_theta, -((float)(2 * d) / 256.0f));
  float cs, sn;
  __sincosf((float)pos * freq, &sn, &cs);

  if (h < 16) {
    const half* src = q_in + ((size_t)m * 16 + h) * 256;
    float x0 = __half2float(src[d]);
    float x1 = __half2float(src[d + 128]);
    float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0) sh_w[wid] = ss;
    __syncthreads();
    float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
    float inv = rsqrtf(tot * (1.0f / 256.0f) + eps);
    x0 = x0 * inv * bf16_to_f32(__ldg(q_norm_bf16 + d));
    x1 = x1 * inv * bf16_to_f32(__ldg(q_norm_bf16 + d + 128));
    half* dst = q_out + ((size_t)m * 16 + h) * 256;
    dst[d]       = __float2half(fmaf(x0, cs, -x1 * sn));
    dst[d + 128] = __float2half(fmaf(x1, cs,  x0 * sn));
  } else {
    const int kvh = h - 16;
    const int slot = pos & 2047;
    const size_t dst_off = ((size_t)slot * 8 + kvh) * 256;

    // K: RMSNorm + RoPE -> k_ring
    const half* ks = k_in + ((size_t)m * 8 + kvh) * 256;
    float x0 = __half2float(ks[d]);
    float x1 = __half2float(ks[d + 128]);
    float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0) sh_w[wid] = ss;
    __syncthreads();
    float inv_k = rsqrtf((sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]) * (1.0f / 256.0f) + eps);
    x0 = x0 * inv_k * bf16_to_f32(__ldg(k_norm_bf16 + d));
    x1 = x1 * inv_k * bf16_to_f32(__ldg(k_norm_bf16 + d + 128));
    k_ring[dst_off + d]       = __float2half(fmaf(x0, cs, -x1 * sn));
    k_ring[dst_off + d + 128] = __float2half(fmaf(x1, cs,  x0 * sn));

    // V: Unweighted RMSNorm (Gemma-4 v_norm!) -> v_ring
    const half* vs = v_in + ((size_t)m * 8 + kvh) * 256;
    float v0 = __half2float(vs[d]);
    float v1 = __half2float(vs[d + 128]);
    float sv = warp_reduce_sum(v0 * v0 + v1 * v1);
    __syncthreads();
    if (lane == 0) sh_w[wid] = sv;
    __syncthreads();
    float inv_v = rsqrtf((sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3]) * (1.0f / 256.0f) + eps);
    v_ring[dst_off + d]       = __float2half(v0 * inv_v);
    v_ring[dst_off + d + 128] = __float2half(v1 * inv_v);
  }
}

// Sliding-Window Split-KV Attention (NQ=16, NKV=8, GQA=2, HD=256, sm_scale=1.0, window=1024)
// 2 warps (64 threads) per (split, kvh, m) -> both Q heads in the KV group share K/V in L1!
// Grid: (n_splits, 8, M), Block: (64, 1, 1) -> each lane owns 8 dims (float4 = 256/32)!
// When n_splits == 1, writes directly to out_f16; when n_splits > 1, writes partial_o / partial_ml!
extern "C" __global__ void g4_swa_attn_split_f16(
    const half*    __restrict__ q_in,       // [M, 16, 256]
    const half*    __restrict__ k_ring,     // [2048, 8, 256]
    const half*    __restrict__ v_ring,     // [2048, 8, 256]
    half*          __restrict__ out_f16,    // [M, 16, 256] (used when n_splits==1)
    float*         __restrict__ partial_o,  // [M, 16, n_splits, 256] (used when n_splits>1)
    float*         __restrict__ partial_ml, // [M, 16, n_splits, 2]
    const int32_t* __restrict__ d_pos,
    int n_splits)
{
  const int sp  = blockIdx.x;
  const int kvh = blockIdx.y; // 0..7
  const int m   = blockIdx.z; // 0..M-1
  const int wid = threadIdx.x >> 5; // 0..1 (GQA=2!)
  const int lane = threadIdx.x & 31;
  const int qh  = kvh * 2 + wid;

  const int pos_q = (*d_pos) + m;
  const int t_start = (pos_q >= 1023) ? (pos_q - 1023) : 0;
  const int t_total = pos_q - t_start + 1; // 1..1024

  const int chunk = (t_total + n_splits - 1) / n_splits;
  const int s0 = t_start + sp * chunk;
  const int s1 = min(pos_q + 1, s0 + chunk);

  // Load 8 Q dims per lane (4 x half2, 16 bytes coalesced!)
  const uint4 qv = *reinterpret_cast<const uint4*>(q_in + ((size_t)m * 16 + qh) * 256 + lane * 8);
  const half2 q0 = *reinterpret_cast<const half2*>(&qv.x);
  const half2 q1 = *reinterpret_cast<const half2*>(&qv.y);
  const half2 q2 = *reinterpret_cast<const half2*>(&qv.z);
  const half2 q3 = *reinterpret_cast<const half2*>(&qv.w);
  const float qf0 = __low2float(q0), qf1 = __high2float(q0);
  const float qf2 = __low2float(q1), qf3 = __high2float(q1);
  const float qf4 = __low2float(q2), qf5 = __high2float(q2);
  const float qf6 = __low2float(q3), qf7 = __high2float(q3);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
  float m_max = -1e38f;
  float l_sum = 0.0f;

  for (int t = s0; t < s1; ++t) {
    const int slot = t & 2047;
    const size_t off = ((size_t)slot * 8 + kvh) * 256 + lane * 8;
    const uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_ring + off));
    const half2 k0 = *reinterpret_cast<const half2*>(&kv.x);
    const half2 k1 = *reinterpret_cast<const half2*>(&kv.y);
    const half2 k2 = *reinterpret_cast<const half2*>(&kv.z);
    const half2 k3 = *reinterpret_cast<const half2*>(&kv.w);

    float dot = qf0 * __low2float(k0)  + qf1 * __high2float(k0)
              + qf2 * __low2float(k1)  + qf3 * __high2float(k1)
              + qf4 * __low2float(k2)  + qf5 * __high2float(k2)
              + qf6 * __low2float(k3)  + qf7 * __high2float(k3);
    // sm_scale == 1.0f for Gemma-4!
    float score = warp_reduce_sum(dot);

    float m_new = fmaxf(m_max, score);
    float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
    float p     = expf(score - m_new);
    l_sum = fmaf(l_sum, alpha, p);
    m_max = m_new;

    const uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_ring + off));
    const half2 v0 = *reinterpret_cast<const half2*>(&vv.x);
    const half2 v1 = *reinterpret_cast<const half2*>(&vv.y);
    const half2 v2 = *reinterpret_cast<const half2*>(&vv.z);
    const half2 v3 = *reinterpret_cast<const half2*>(&vv.w);

    acc0 = fmaf(acc0, alpha, p * __low2float(v0));
    acc1 = fmaf(acc1, alpha, p * __high2float(v0));
    acc2 = fmaf(acc2, alpha, p * __low2float(v1));
    acc3 = fmaf(acc3, alpha, p * __high2float(v1));
    acc4 = fmaf(acc4, alpha, p * __low2float(v2));
    acc5 = fmaf(acc5, alpha, p * __high2float(v2));
    acc6 = fmaf(acc6, alpha, p * __low2float(v3));
    acc7 = fmaf(acc7, alpha, p * __high2float(v3));
  }

  if (n_splits == 1) {
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint4 outv;
    *reinterpret_cast<half2*>(&outv.x) = __floats2half2_rn(acc0 * inv_l, acc1 * inv_l);
    *reinterpret_cast<half2*>(&outv.y) = __floats2half2_rn(acc2 * inv_l, acc3 * inv_l);
    *reinterpret_cast<half2*>(&outv.z) = __floats2half2_rn(acc4 * inv_l, acc5 * inv_l);
    *reinterpret_cast<half2*>(&outv.w) = __floats2half2_rn(acc6 * inv_l, acc7 * inv_l);
    *reinterpret_cast<uint4*>(out_f16 + ((size_t)m * 16 + qh) * 256 + lane * 8) = outv;
  } else {
    const size_t idx = ((size_t)m * 16 + qh) * n_splits + sp;
    float* po = partial_o + idx * 256 + lane * 8;
    *reinterpret_cast<float4*>(po)     = make_float4(acc0, acc1, acc2, acc3);
    *reinterpret_cast<float4*>(po + 4) = make_float4(acc4, acc5, acc6, acc7);
    if (lane == 0) {
      partial_ml[idx * 2 + 0] = m_max;
      partial_ml[idx * 2 + 1] = l_sum;
    }
  }
}

// ============================================================================
// 2. GEMMA-4 FULL ATTENTION (5L, NQ=16, NKV=2, HD=512, GQA=8, K=V Single-Tensor Q8_0!)
// ============================================================================

// Q RMSNorm + Proportional RoPE (HD=512, factor=0.25, theta=1e6) + Single-Tensor K=V Q8_0 Store
//   - Q: rotates ONLY pairs (d, d+256) for d in 0..63 with inv_freq[d] = 1 / 1e6^(2*d/512.0)
//   - K=V: unweighted v_norm on k_in[M, 2, 512] -> quantizes into 4x128-dim Q8_0 blocks:
//       kv_q: int8[max_ctx, 2, 512], kv_s: half[max_ctx, 2, 4]
// Grid: (M, 16 + 2, 1) = (M, 18, 1), Block: (256, 1, 1) (each thread = pair (d, d+256)!)
extern "C" __global__ void g4_full_qk_norm_rope_store_q8(
    const half*     __restrict__ q_in,        // [M, 16, 512]
    const half*     __restrict__ k_in,        // [M, 2, 512] (K == V!)
    const uint16_t* __restrict__ q_norm_bf16, // [512]
    half*           __restrict__ q_out,       // [M, 16, 512]
    int8_t*         __restrict__ kv_q,        // [max_ctx, 2, 512]
    half*           __restrict__ kv_s,        // [max_ctx, 2, 4] (4 x 128-dim Q8_0 scales!)
    const int32_t*  __restrict__ d_pos,
    float rope_theta,
    float eps)
{
  __shared__ float sh_w[8];
  const int m = blockIdx.x;
  const int h = blockIdx.y;   // 0..15 = Q, 16..17 = KV (0..1)
  const int d = threadIdx.x;  // 0..255 (pair d, d+256)
  const int wid = d >> 5;
  const int lane = d & 31;
  const int pos = (*d_pos) + m;

  if (h < 16) {
    const half* src = q_in + ((size_t)m * 16 + h) * 512;
    float x0 = __half2float(src[d]);
    float x1 = __half2float(src[d + 256]);
    float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0) sh_w[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (wid == 0) {
      tot = (lane < 8) ? sh_w[lane] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (lane == 0) sh_w[0] = tot;
    }
    __syncthreads();
    float inv = rsqrtf(sh_w[0] * (1.0f / 512.0f) + eps);
    x0 = x0 * inv * bf16_to_f32(__ldg(q_norm_bf16 + d));
    x1 = x1 * inv * bf16_to_f32(__ldg(q_norm_bf16 + d + 256));

    half* dst = q_out + ((size_t)m * 16 + h) * 512;
    if (d < 64) {
      float freq = powf(rope_theta, -((float)(2 * d) / 512.0f));
      float cs, sn;
      __sincosf((float)pos * freq, &sn, &cs);
      dst[d]       = __float2half(fmaf(x0, cs, -x1 * sn));
      dst[d + 256] = __float2half(fmaf(x1, cs,  x0 * sn));
    } else {
      dst[d]       = __float2half(x0);
      dst[d + 256] = __float2half(x1);
    }
  } else {
    // K=V: unweighted v_norm -> 4 x 128-dim Q8_0 blocks!
    // Thread t in 0..255 loads contiguous indices (t*2, t*2+1) so each 64-thread group = 128-dim block!
    const int kvh = h - 16;
    const half* ks = k_in + ((size_t)m * 2 + kvh) * 512;
    const int idx0 = d * 2;
    float v0 = __half2float(ks[idx0]);
    float v1 = __half2float(ks[idx0 + 1]);
    float ss = warp_reduce_sum(v0 * v0 + v1 * v1);
    if (lane == 0) sh_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
      float tot = (lane < 8) ? sh_w[lane] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (lane == 0) sh_w[0] = tot;
    }
    __syncthreads();
    float inv = rsqrtf(sh_w[0] * (1.0f / 512.0f) + eps);
    v0 *= inv;
    v1 *= inv;

    // 4 blocks of 128 dims = 4 pairs of warps: block g = d >> 6 (warps 2g and 2g+1)
    float am = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
    __syncthreads();
    if (lane == 0) sh_w[wid] = am;
    __syncthreads();
    const int blk = d >> 6; // 0..3
    float bmax = fmaxf(sh_w[blk * 2], sh_w[blk * 2 + 1]);
    float sc = (bmax > 1e-10f) ? (bmax * (1.0f / 127.0f)) : 1e-10f;
    float inv_sc = 1.0f / sc;

    const size_t q_off = ((size_t)pos * 2 + kvh) * 512;
    kv_q[q_off + idx0]     = (int8_t)max(-127, min(127, __float2int_rn(v0 * inv_sc)));
    kv_q[q_off + idx0 + 1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * inv_sc)));
    if ((d & 63) == 0) {
      kv_s[((size_t)pos * 2 + kvh) * 4 + blk] = __float2half(sc);
    }
  }
}

// 8-Warp GQA-8 Shared-SMEM Single-Tensor K=V Q8_0 Full Attention (HD=512, sm_scale=1.0)
//   - 1 CTA = 8 warps = 256 threads = ALL 8 Q-heads for 1 KV head!
//   - Cooperatively loads BK=8 tokens (4096 B = 16 B/thread coalesced int4!) into SMEM!
//   - Lane layout inside each warp (32 lanes, 16 dims/lane):
//       Block 0 (0..127):   dims 4*lane .. 4*lane+3       (lanes 0..15 = ROTATED 0..63, lanes 16..31 = unrot)
//       Block 1 (128..255): dims 128 + 4*lane .. +3       (all unrotated!)
//       Block 2 (256..383): dims 256 + 4*lane .. +3       (lanes 0..15 = PARTNER 256..319, lanes 16..31 = unrot)
//       Block 3 (384..511): dims 384 + 4*lane .. +3       (all unrotated!)
//   - ZERO lane shuffles for proportional RoPE! Lanes 0..15 hold BOTH (d, d+256) in their OWN registers!
//   - Unrotated Q dims are pre-multiplied by k_norm[d] ONCE before the KV loop!
// Grid: (n_splits, 2, M), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2)
void g4_full_kv_attn_q8_split(
    const half*     __restrict__ q_in,        // [M, 16, 512]
    const int8_t*   __restrict__ kv_q,        // [max_ctx, 2, 512]
    const half*     __restrict__ kv_s,        // [max_ctx, 2, 4]
    const uint16_t* __restrict__ k_norm_bf16, // [512]
    half*           __restrict__ out_f16,     // [M, 16, 512] (used when n_splits==1)
    float*          __restrict__ partial_o,   // [M, 16, n_splits, 512]
    float*          __restrict__ partial_ml,  // [M, 16, n_splits, 2]
    const int32_t*  __restrict__ d_pos,
    float rope_theta,
    int n_splits)
{
  constexpr int BK = 8;
  __shared__ int8_t sh_u[BK][512];
  __shared__ float  sh_s[BK][4];
  __shared__ float  sh_kn[512];
  __shared__ float  sh_invf[64];

  const int sp   = blockIdx.x;
  const int kvh  = blockIdx.y; // 0..1
  const int m    = blockIdx.z; // 0..M-1
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7 (GQA=8 Q-heads!)
  const int lane = tid & 31;
  const int qh   = kvh * 8 + wid;

  // Cooperatively load k_norm[512] and proportional inv_freq[64] into SMEM
  sh_kn[tid]       = bf16_to_f32(__ldg(k_norm_bf16 + tid));
  sh_kn[tid + 256] = bf16_to_f32(__ldg(k_norm_bf16 + tid + 256));
  if (tid < 64) {
    sh_invf[tid] = powf(rope_theta, -((float)(2 * tid) / 512.0f));
  }
  __syncthreads();

  const int pos_q = (*d_pos) + m;
  const int t_total = pos_q + 1;
  const int chunk = (t_total + n_splits - 1) / n_splits;
  const int s0 = sp * chunk;
  const int s1 = min(t_total, s0 + chunk);

  // Load 16 Q dims for this Q-head (4 x uint2 = 4 blocks x 4 halfs)
  const half* qrow = q_in + ((size_t)m * 16 + qh) * 512;
  float q[16];
  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    int base = b * 128 + lane * 4;
    uint2 qv = *reinterpret_cast<const uint2*>(qrow + base);
    half2 h0 = *reinterpret_cast<const half2*>(&qv.x);
    half2 h1 = *reinterpret_cast<const half2*>(&qv.y);
    float f0 = __low2float(h0), f1 = __high2float(h0);
    float f2 = __low2float(h1), f3 = __high2float(h1);
    // Pre-multiply unrotated dims by k_norm ONCE! (Only b==0 and b==2 for lane<16 are rotated!)
    bool is_rot = (lane < 16) && (b == 0 || b == 2);
    if (!is_rot) {
      f0 *= sh_kn[base + 0]; f1 *= sh_kn[base + 1];
      f2 *= sh_kn[base + 2]; f3 *= sh_kn[base + 3];
    }
    q[b * 4 + 0] = f0; q[b * 4 + 1] = f1;
    q[b * 4 + 2] = f2; q[b * 4 + 3] = f3;
  }

  // Lanes 0..15 cache their 4 rotated inv_freq + 8 rotated k_norm values in registers
  float invf[4], kn0[4], kn2[4];
  if (lane < 16) {
    int d0 = lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      invf[i] = sh_invf[d0 + i];
      kn0[i]  = sh_kn[d0 + i];
      kn2[i]  = sh_kn[256 + d0 + i];
    }
  }

  float acc[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
  float m_max = -1e38f;
  float l_sum = 0.0f;

  // Tile over BK=8 tokens: 256 threads load 8 * 512 B = 16 B/thread in ONE coalesced int4!
  const int ld_tok = tid >> 5;       // 0..7
  const int ld_off = (tid & 31) * 16; // 0..496 step 16

  for (int tb = s0; tb < s1; tb += BK) {
    const int n_t = min(BK, s1 - tb);
    if (ld_tok < n_t) {
      const int t = tb + ld_tok;
      const size_t q_off = ((size_t)t * 2 + kvh) * 512 + ld_off;
      *reinterpret_cast<int4*>(&sh_u[ld_tok][ld_off]) = __ldg(reinterpret_cast<const int4*>(kv_q + q_off));
      if ((tid & 31) < 4) {
        sh_s[ld_tok][tid & 31] = __half2float(__ldg(kv_s + ((size_t)t * 2 + kvh) * 4 + (tid & 31)));
      }
    }
    __syncthreads();

    for (int j = 0; j < n_t; ++j) {
      const int t = tb + j;
      const float sc0 = sh_s[j][0], sc1 = sh_s[j][1], sc2 = sh_s[j][2], sc3 = sh_s[j][3];
      const char4 c0 = *reinterpret_cast<const char4*>(&sh_u[j][0   + lane * 4]);
      const char4 c1 = *reinterpret_cast<const char4*>(&sh_u[j][128 + lane * 4]);
      const char4 c2 = *reinterpret_cast<const char4*>(&sh_u[j][256 + lane * 4]);
      const char4 c3 = *reinterpret_cast<const char4*>(&sh_u[j][384 + lane * 4]);

      const float v0  = (float)c0.x * sc0, v1  = (float)c0.y * sc0, v2  = (float)c0.z * sc0, v3  = (float)c0.w * sc0;
      const float v4  = (float)c1.x * sc1, v5  = (float)c1.y * sc1, v6  = (float)c1.z * sc1, v7  = (float)c1.w * sc1;
      const float v8  = (float)c2.x * sc2, v9  = (float)c2.y * sc2, v10 = (float)c2.z * sc2, v11 = (float)c2.w * sc2;
      const float v12 = (float)c3.x * sc3, v13 = (float)c3.y * sc3, v14 = (float)c3.z * sc3, v15 = (float)c3.w * sc3;

      float dot = fmaf(q[4],  v4,  fmaf(q[5],  v5,  fmaf(q[6],  v6,  q[7]  * v7)))
                + fmaf(q[12], v12, fmaf(q[13], v13, fmaf(q[14], v14, q[15] * v15)));

      if (lane < 16) {
        const float tf = (float)t;
        float cs0, sn0, cs1, sn1, cs2, sn2, cs3, sn3;
        __sincosf(tf * invf[0], &sn0, &cs0);
        __sincosf(tf * invf[1], &sn1, &cs1);
        __sincosf(tf * invf[2], &sn2, &cs2);
        __sincosf(tf * invf[3], &sn3, &cs3);

        float ka0 = v0 * kn0[0], kb0 = v8  * kn2[0];
        float ka1 = v1 * kn0[1], kb1 = v9  * kn2[1];
        float ka2 = v2 * kn0[2], kb2 = v10 * kn2[2];
        float ka3 = v3 * kn0[3], kb3 = v11 * kn2[3];

        dot = fmaf(q[0],  fmaf(ka0, cs0, -kb0 * sn0), dot);
        dot = fmaf(q[8],  fmaf(kb0, cs0,  ka0 * sn0), dot);
        dot = fmaf(q[1],  fmaf(ka1, cs1, -kb1 * sn1), dot);
        dot = fmaf(q[9],  fmaf(kb1, cs1,  ka1 * sn1), dot);
        dot = fmaf(q[2],  fmaf(ka2, cs2, -kb2 * sn2), dot);
        dot = fmaf(q[10], fmaf(kb2, cs2,  ka2 * sn2), dot);
        dot = fmaf(q[3],  fmaf(ka3, cs3, -kb3 * sn3), dot);
        dot = fmaf(q[11], fmaf(kb3, cs3,  ka3 * sn3), dot);
      } else {
        dot = fmaf(q[0], v0, fmaf(q[1], v1, fmaf(q[2],  v2,  fmaf(q[3],  v3,  dot))));
        dot = fmaf(q[8], v8, fmaf(q[9], v9, fmaf(q[10], v10, fmaf(q[11], v11, dot))));
      }

      // sm_scale == 1.0f for Gemma-4!
      float score = warp_reduce_sum(dot);
      float m_new = fmaxf(m_max, score);
      float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
      float p     = expf(score - m_new);
      l_sum = fmaf(l_sum, alpha, p);
      m_max = m_new;

      acc[0]  = fmaf(acc[0],  alpha, p * v0);  acc[1]  = fmaf(acc[1],  alpha, p * v1);
      acc[2]  = fmaf(acc[2],  alpha, p * v2);  acc[3]  = fmaf(acc[3],  alpha, p * v3);
      acc[4]  = fmaf(acc[4],  alpha, p * v4);  acc[5]  = fmaf(acc[5],  alpha, p * v5);
      acc[6]  = fmaf(acc[6],  alpha, p * v6);  acc[7]  = fmaf(acc[7],  alpha, p * v7);
      acc[8]  = fmaf(acc[8],  alpha, p * v8);  acc[9]  = fmaf(acc[9],  alpha, p * v9);
      acc[10] = fmaf(acc[10], alpha, p * v10); acc[11] = fmaf(acc[11], alpha, p * v11);
      acc[12] = fmaf(acc[12], alpha, p * v12); acc[13] = fmaf(acc[13], alpha, p * v13);
      acc[14] = fmaf(acc[14], alpha, p * v14); acc[15] = fmaf(acc[15], alpha, p * v15);
    }
    __syncthreads();
  }

  if (n_splits == 1) {
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    half* dst = out_f16 + ((size_t)m * 16 + qh) * 512;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint2 ov;
      *reinterpret_cast<half2*>(&ov.x) = __floats2half2_rn(acc[b * 4 + 0] * inv_l, acc[b * 4 + 1] * inv_l);
      *reinterpret_cast<half2*>(&ov.y) = __floats2half2_rn(acc[b * 4 + 2] * inv_l, acc[b * 4 + 3] * inv_l);
      *reinterpret_cast<uint2*>(dst + b * 128 + lane * 4) = ov;
    }
  } else {
    const size_t idx = ((size_t)m * 16 + qh) * n_splits + sp;
    float* po = partial_o + idx * 512;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      *reinterpret_cast<float4*>(po + b * 128 + lane * 4) =
          make_float4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3]);
    }
    if (lane == 0) {
      partial_ml[idx * 2 + 0] = m_max;
      partial_ml[idx * 2 + 1] = l_sum;
    }
  }
}

// Generic Split-KV Reduce for BOTH SWA (HD=256) and Full (HD=512)
// Grid: (16, M, 1), Block: (256, 1, 1) -> handles HD=256 (1 elem/thr) and HD=512 (2 elems/thr)!
extern "C" __global__ void g4_attn_split_reduce_f16(
    const float* __restrict__ partial_o,  // [M, 16, n_splits, HD]
    const float* __restrict__ partial_ml, // [M, 16, n_splits, 2]
    half*        __restrict__ out_f16,    // [M, 16, HD]
    int n_splits,
    int HD)
{
  __shared__ float sh_m[64];
  __shared__ float sh_l[64];
  const int qh = blockIdx.x;
  const int m  = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t base_idx = ((size_t)m * 16 + qh) * n_splits;

  if (tid < n_splits) {
    sh_m[tid] = partial_ml[(base_idx + tid) * 2 + 0];
    sh_l[tid] = partial_ml[(base_idx + tid) * 2 + 1];
  }
  __syncthreads();

  float gmax = -1e38f;
  for (int s = 0; s < n_splits; ++s) {
    if (sh_l[s] > 0.0f) gmax = fmaxf(gmax, sh_m[s]);
  }
  float gsum = 0.0f;
  for (int s = 0; s < n_splits; ++s) {
    if (sh_l[s] > 0.0f) gsum += sh_l[s] * expf(sh_m[s] - gmax);
  }
  float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

  half* dst = out_f16 + ((size_t)m * 16 + qh) * HD;
  for (int d = tid; d < HD; d += 256) {
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
      if (sh_l[s] > 0.0f) {
        acc = fmaf(partial_o[(base_idx + s) * HD + d], expf(sh_m[s] - gmax), acc);
      }
    }
    dst[d] = __float2half(acc * inv_g);
  }
}

// ============================================================================
// 3. DFLASH-2 CROSS+SELF ATTENTION (5L, NQ=32, NKV=8, HD=128, GQA=4, sm_scale=1/sqrt(128))
//    4 warps (128 threads) per (kvh, m) -> all 4 Q heads in KV group share ctx+noise K/V!
//    - Layers 0..3 (is_causal=1, swa_win=2048): attends ctx[max(0, pos_q-2047)..ctx_len-1] + noise[0..m]
//    - Layer 4     (is_causal=0, ring_cap=4096): attends ctx[max(0, ctx_len-4096)..ctx_len-1] + noise[0..B-1]
// Grid: (8, B, 1), Block: (128, 1, 1) (each lane owns 4 dims = uint2 of 128!)
// ============================================================================
extern "C" __global__ void g4_df2_attn_f16(
    const half*    __restrict__ q_in,      // [B, 32, 128]
    const half*    __restrict__ k_ctx_ring,// [ring_cap, 8, 128]
    const half*    __restrict__ v_ctx_ring,// [ring_cap, 8, 128]
    const half*    __restrict__ k_noise,   // [B, 8, 128]
    const half*    __restrict__ v_noise,   // [B, 8, 128]
    half*          __restrict__ out_f16,   // [B, 32, 128]
    const int32_t* __restrict__ d_ctx_len, // scalar current DFlash-2 context len
    int B,
    int ring_cap,
    int swa_win,   // 2048 for SWA layers, 0 for full layer (capped by ring_cap)
    int is_causal) // 1 for layers 0..3 (window_right=0), 0 for layer 4 (bidirectional!)
{
  constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)
  const int kvh  = blockIdx.x;        // 0..7
  const int m    = blockIdx.y;        // 0..B-1
  const int wid  = threadIdx.x >> 5;  // 0..3 (GQA=4!)
  const int lane = threadIdx.x & 31;  // 0..31 (4 dims/lane)
  const int qh   = kvh * 4 + wid;

  const uint2 qv = *reinterpret_cast<const uint2*>(q_in + ((size_t)m * 32 + qh) * 128 + lane * 4);
  const half2 q0 = *reinterpret_cast<const half2*>(&qv.x);
  const half2 q1 = *reinterpret_cast<const half2*>(&qv.y);
  const float qf0 = __low2float(q0), qf1 = __high2float(q0);
  const float qf2 = __low2float(q1), qf3 = __high2float(q1);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float m_max = -1e38f;
  float l_sum = 0.0f;

  const int ctx_len = *d_ctx_len;
  const int pos_q   = ctx_len + m;
  int c_start = (ctx_len > ring_cap) ? (ctx_len - ring_cap) : 0;
  if (swa_win > 0) {
    int w_start = pos_q - (swa_win - 1);
    if (w_start > c_start) c_start = w_start;
  }

  // 1. Attend over cached context K/V in ring buffer
  const int mask = ring_cap - 1;
  for (int t = c_start; t < ctx_len; ++t) {
    const size_t off = ((size_t)(t & mask) * 8 + kvh) * 128 + lane * 4;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_ctx_ring + off));
    const half2 k0 = *reinterpret_cast<const half2*>(&kv.x);
    const half2 k1 = *reinterpret_cast<const half2*>(&kv.y);
    float dot = qf0 * __low2float(k0) + qf1 * __high2float(k0)
              + qf2 * __low2float(k1) + qf3 * __high2float(k1);
    float score = warp_reduce_sum(dot) * SCALE;
    float m_new = fmaxf(m_max, score);
    float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
    float p     = expf(score - m_new);
    l_sum = fmaf(l_sum, alpha, p);
    m_max = m_new;

    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_ctx_ring + off));
    const half2 v0 = *reinterpret_cast<const half2*>(&vv.x);
    const half2 v1 = *reinterpret_cast<const half2*>(&vv.y);
    acc0 = fmaf(acc0, alpha, p * __low2float(v0));
    acc1 = fmaf(acc1, alpha, p * __high2float(v0));
    acc2 = fmaf(acc2, alpha, p * __low2float(v1));
    acc3 = fmaf(acc3, alpha, p * __high2float(v1));
  }

  // 2. Attend over noise block K/V (causal: 0..m, bidirectional: 0..B-1)
  const int k_end = is_causal ? (m + 1) : B;
  for (int j = 0; j < k_end; ++j) {
    const size_t off = ((size_t)j * 8 + kvh) * 128 + lane * 4;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_noise + off));
    const half2 k0 = *reinterpret_cast<const half2*>(&kv.x);
    const half2 k1 = *reinterpret_cast<const half2*>(&kv.y);
    float dot = qf0 * __low2float(k0) + qf1 * __high2float(k0)
              + qf2 * __low2float(k1) + qf3 * __high2float(k1);
    float score = warp_reduce_sum(dot) * SCALE;
    float m_new = fmaxf(m_max, score);
    float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
    float p     = expf(score - m_new);
    l_sum = fmaf(l_sum, alpha, p);
    m_max = m_new;

    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_noise + off));
    const half2 v0 = *reinterpret_cast<const half2*>(&vv.x);
    const half2 v1 = *reinterpret_cast<const half2*>(&vv.y);
    acc0 = fmaf(acc0, alpha, p * __low2float(v0));
    acc1 = fmaf(acc1, alpha, p * __high2float(v0));
    acc2 = fmaf(acc2, alpha, p * __low2float(v1));
    acc3 = fmaf(acc3, alpha, p * __high2float(v1));
  }

  float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  uint2 ov;
  *reinterpret_cast<half2*>(&ov.x) = __floats2half2_rn(acc0 * inv_l, acc1 * inv_l);
  *reinterpret_cast<half2*>(&ov.y) = __floats2half2_rn(acc2 * inv_l, acc3 * inv_l);
  *reinterpret_cast<uint2*>(out_f16 + ((size_t)m * 32 + qh) * 128 + lane * 4) = ov;
}

// ============================================================================
// 4. TENSOR-CORE FLASH-ATTENTION-2 PREFILL KERNELS (mma.m16n8k16.f32.f16.f16.f32!)
//    16x less KV traffic + 100+ TFLOPS Blackwell Tensor Cores for M=64/128 prefill!
// ============================================================================
static __device__ __forceinline__ void mma_m16n8k16_f32(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& c0, float& c1, float& c2, float& c3)
{
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 4a. SWA Tensor-Core Prefill (25L, NQ=16, NKV=8, HD=256, window=1024, sm_scale=1.0, FP16 2048-ring)
//     Grid: (16, ceil(M/16), 1), Block: (128, 1, 1) (4 warps: BQ=16, BK=32, 27.6 KB static SMEM!)
extern "C" __global__ __launch_bounds__(128, 3)
void g4_swa_prefill_tc_f16(
    const half*    __restrict__ q_in,    // [M, 16, 256]
    const half*    __restrict__ k_ring,  // [2048, 8, 256]
    const half*    __restrict__ v_ring,  // [2048, 8, 256]
    half*          __restrict__ out_f16, // [M, 16, 256]
    const int32_t* __restrict__ d_pos,
    int M)
{
  constexpr int BQ = 16;
  constexpr int BK = 32;
  constexpr int HD = 256;
  constexpr int STRIDE = 264; // +8 half padding -> bank-conflict-free!

  __shared__ half  sh_q[BQ][STRIDE];
  __shared__ half  sh_kv[BK][STRIDE];
  __shared__ float sh_s[BQ][BK];
  __shared__ half  sh_p[BQ][BK];
  __shared__ float sh_m[BQ];
  __shared__ float sh_l[BQ];
  __shared__ float sh_alpha[BQ];

  const int qh   = blockIdx.x;  // 0..15
  const int kvh  = qh >> 1;     // 0..7
  const int m0   = blockIdx.y * BQ;
  const int bm   = min(BQ, M - m0);
  if (bm <= 0) return;

  const int tid  = threadIdx.x; // 0..127
  const int wid  = tid >> 5;    // 0..3
  const int lane = tid & 31;
  const int gid  = lane >> 2;   // 0..7
  const int t4   = lane & 3;    // 0..3

  // Load Q[bm, 256] -> sh_q[16, 264] (128 threads x 4 uint4 = 16 rows x 32 uint4 = 512 uint4!)
  for (int idx = tid; idx < BQ * (HD / 8); idx += 128) {
    int r = idx >> 5;
    int c8 = (idx & 31) << 3;
    uint4 v = (r < bm)
        ? __ldg(reinterpret_cast<const uint4*>(q_in + ((size_t)(m0 + r) * 16 + qh) * HD + c8))
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh_q[r][c8]) = v;
  }
  if (tid < BQ) {
    sh_m[tid] = -1e38f;
    sh_l[tid] = 0.0f;
  }
  __syncthreads();

  const int pos0    = (*d_pos) + m0;
  const int pos_end = pos0 + bm - 1;
  const int t_start = (pos0 >= 1023) ? (pos0 - 1023) : 0;

  // Each warp owns 64 output dims (8 x m16n8k16 tiles, 32 FP32 regs -> 0 spill!)
  float o[8][4];
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }

  for (int tb = t_start; tb <= pos_end; tb += BK) {
    const int n_k = min(BK, pos_end - tb + 1);

    // 1. Load K[n_k, 256] -> sh_kv[32, 264]
    for (int idx = tid; idx < BK * (HD / 8); idx += 128) {
      int r = idx >> 5;
      int c8 = (idx & 31) << 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (r < n_k) {
        int slot = (tb + r) & 2047;
        v = __ldg(reinterpret_cast<const uint4*>(k_ring + ((size_t)slot * 8 + kvh) * HD + c8));
      }
      *reinterpret_cast<uint4*>(&sh_kv[r][c8]) = v;
    }
    __syncthreads();

    // 2. S[16, 32] = Q @ K^T (warp wid owns 8 keys: wid*8 .. wid*8+7!)
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int k_row = wid * 8 + gid;
    for (int dk = 0; dk < HD; dk += 16) {
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][dk + t4 * 2]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][dk + t4 * 2]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][dk + t4 * 2 + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][dk + t4 * 2 + 8]);
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv[k_row][dk + t4 * 2]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv[k_row][dk + t4 * 2 + 8]);
      mma_m16n8k16_f32(a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
    }
    sh_s[gid][wid * 8 + t4 * 2 + 0]     = s0;
    sh_s[gid][wid * 8 + t4 * 2 + 1]     = s1;
    sh_s[gid + 8][wid * 8 + t4 * 2 + 0] = s2;
    sh_s[gid + 8][wid * 8 + t4 * 2 + 1] = s3;
    __syncthreads();

    // 3. Causal + SWA-1024 mask + online softmax (4 warps x 4 rows/warp = 16 rows, 32 lanes = 32 keys!)
    for (int r = wid; r < BQ; r += 4) {
      int q_pos = pos0 + r;
      int k_pos = tb + lane;
      bool valid = (r < bm) && (lane < n_k) && (k_pos <= q_pos) && (k_pos >= q_pos - 1023);
      float sc = valid ? sh_s[r][lane] : -1e38f;
      float rmax = warp_reduce_max(sc);
      float m_old = sh_m[r];
      float m_new = fmaxf(m_old, rmax);
      float alpha = (sh_l[r] > 0.0f && m_new > -1e30f) ? expf(m_old - m_new) : 0.0f;
      float p = valid ? expf(sc - m_new) : 0.0f;
      float psum = warp_reduce_sum(p);
      sh_p[r][lane] = __float2half(p);
      if (lane == 0) {
        sh_alpha[r] = alpha;
        sh_m[r] = m_new;
        sh_l[r] = fmaf(sh_l[r], alpha, psum);
      }
    }
    __syncthreads();

    // 4. Load V[n_k, 256] -> sh_kv[32, 264] (reuses K buffer!)
    for (int idx = tid; idx < BK * (HD / 8); idx += 128) {
      int r = idx >> 5;
      int c8 = (idx & 31) << 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (r < n_k) {
        int slot = (tb + r) & 2047;
        v = __ldg(reinterpret_cast<const uint4*>(v_ring + ((size_t)slot * 8 + kvh) * HD + c8));
      }
      *reinterpret_cast<uint4*>(&sh_kv[r][c8]) = v;
    }
    __syncthreads();

    // 5. Rescale O and accumulate O += P[16, 32] @ V[32, 64] (2 k16 steps!)
    const float a_r0 = sh_alpha[gid];
    const float a_r1 = sh_alpha[gid + 8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o[nt][0] *= a_r0; o[nt][1] *= a_r0;
      o[nt][2] *= a_r1; o[nt][3] *= a_r1;
    }
    const int c_base = wid * 64;
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][kk + t4 * 2]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kk + t4 * 2]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][kk + t4 * 2 + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kk + t4 * 2 + 8]);
      const int k0 = kk + t4 * 2;
      const int k1 = k0 + 8;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        int col = c_base + nt * 8 + gid;
        half2 h0 = __halves2half2(sh_kv[k0][col], sh_kv[k0 + 1][col]);
        half2 h1 = __halves2half2(sh_kv[k1][col], sh_kv[k1 + 1][col]);
        mma_m16n8k16_f32(a0, a1, a2, a3,
                         *reinterpret_cast<const uint32_t*>(&h0),
                         *reinterpret_cast<const uint32_t*>(&h1),
                         o[nt][0], o[nt][1], o[nt][2], o[nt][3]);
      }
    }
    __syncthreads();
  }

  // Final normalize & write FP16 out_f16[bm, 16, 256]
  const float inv0 = (sh_l[gid] > 0.0f)     ? (1.0f / sh_l[gid])     : 0.0f;
  const float inv1 = (sh_l[gid + 8] > 0.0f) ? (1.0f / sh_l[gid + 8]) : 0.0f;
  const int c_base = wid * 64;
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int col = c_base + nt * 8 + t4 * 2;
    if (gid < bm) {
      *reinterpret_cast<half2*>(out_f16 + ((size_t)(m0 + gid) * 16 + qh) * HD + col) =
          __floats2half2_rn(o[nt][0] * inv0, o[nt][1] * inv0);
    }
    if (gid + 8 < bm) {
      *reinterpret_cast<half2*>(out_f16 + ((size_t)(m0 + gid + 8) * 16 + qh) * HD + col) =
          __floats2half2_rn(o[nt][2] * inv1, o[nt][3] * inv1);
    }
  }
}

// 4b. Full-Attention Single-Tensor K=V Q8_0 Tensor-Core Prefill (5L, NQ=16, NKV=2, HD=512, sm_scale=1.0)
//     Grid: (16, ceil(M/16), 1), Block: (256, 1, 1) (8 warps: BQ=16, BK=16, 44.7 KB static SMEM, 0 spill!)
//     - Pre-scales unrotated Q dims (64..255, 320..511) by k_norm ONCE -> directly multiplies sh_kv (V)!
//     - Computes proportional RoPE ONLY on 64 pairs (128 dims -> sh_krot[16][136]) ONCE per 16-token KV tile!
extern "C" __global__ __launch_bounds__(256, 1)
void g4_full_prefill_tc_q8(
    const half*     __restrict__ q_in,        // [M, 16, 512]
    const int8_t*   __restrict__ kv_q,        // [max_ctx, 2, 512]
    const half*     __restrict__ kv_s,        // [max_ctx, 2, 4]
    const uint16_t* __restrict__ k_norm_bf16, // [512]
    half*           __restrict__ out_f16,     // [M, 16, 512]
    const int32_t*  __restrict__ d_pos,
    float rope_theta,
    int M)
{
  constexpr int BQ = 16;
  constexpr int BK = 16;
  constexpr int HD = 512;
  constexpr int S_HD = 520;  // +8 half padding
  constexpr int S_ROT = 136; // +8 half padding

  __shared__ half  sh_q[BQ][S_HD];       // 16,640 B
  __shared__ half  sh_kv[BK][S_HD];      // 16,640 B (dequantized V in FP16)
  __shared__ half  sh_krot[BK][S_ROT];   //  4,352 B (rotated K dims 0..63 and 256..319)
  __shared__ float sh_kn[HD];            //  2,048 B
  __shared__ float sh_invf[64];          //    256 B
  __shared__ float sh_sp[4][BQ][BK];     //  4,096 B (4-way split-K partials of S[16][16])
  __shared__ half  sh_p[BQ][BK];         //    512 B
  __shared__ float sh_m[BQ];             //     64 B
  __shared__ float sh_l[BQ];             //     64 B
  __shared__ float sh_alpha[BQ];         //     64 B

  const int qh   = blockIdx.x;  // 0..15
  const int kvh  = qh >> 3;     // 0..1 (GQA=8)
  const int m0   = blockIdx.y * BQ;
  const int bm   = min(BQ, M - m0);
  if (bm <= 0) return;

  const int tid  = threadIdx.x; // 0..255
  const int wid  = tid >> 5;    // 0..7
  const int lane = tid & 31;
  const int gid  = lane >> 2;   // 0..7
  const int t4   = lane & 3;    // 0..3

  // Load k_norm[512] & inv_freq[64]
  sh_kn[tid]       = bf16_to_f32(__ldg(k_norm_bf16 + tid));
  sh_kn[tid + 256] = bf16_to_f32(__ldg(k_norm_bf16 + tid + 256));
  if (tid < 64) {
    sh_invf[tid] = powf(rope_theta, -((float)(2 * tid) / 512.0f));
  }
  if (tid < BQ) {
    sh_m[tid] = -1e38f;
    sh_l[tid] = 0.0f;
  }
  __syncthreads();

  // Load Q[bm, 512] -> sh_q[16, 520], pre-scaling UNROTATED dims (64..255, 320..511) by k_norm ONCE!
  for (int idx = tid; idx < BQ * (HD / 2); idx += 256) {
    int r = idx >> 8;
    int c2 = (idx & 255) << 1;
    half2 hv = make_half2(__float2half(0.0f), __float2half(0.0f));
    if (r < bm) {
      hv = __ldg(reinterpret_cast<const half2*>(q_in + ((size_t)(m0 + r) * 16 + qh) * HD + c2));
      bool is_rot = (c2 < 64) || (c2 >= 256 && c2 < 320);
      if (!is_rot) {
        hv = __floats2half2_rn(__low2float(hv) * sh_kn[c2], __high2float(hv) * sh_kn[c2 + 1]);
      }
    }
    *reinterpret_cast<half2*>(&sh_q[r][c2]) = hv;
  }
  __syncthreads();

  const int pos0    = (*d_pos) + m0;
  const int pos_end = pos0 + bm - 1;

  // Each of 8 warps owns 64 output dims (8 x m16n8k16 tiles, 32 FP32 regs -> 0 spill!)
  float o[8][4];
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }

  const int w_k = wid & 3;  // 0..3 (128 dims each for QK^T)
  const int w_n = wid >> 2; // 0..1 (keys 0..7 vs 8..15)

  for (int tb = 0; tb <= pos_end; tb += BK) {
    const int n_k = min(BK, pos_end - tb + 1);

    // 1. Dequantize BK=16 tokens of Q8_0 K=V -> sh_kv[16][520] (256 threads x 32 elems = 16*512!)
    //    Also compute rotated K dims (0..63, 256..319) -> sh_krot[16][136] in the SAME pass!
    for (int t_loc = wid; t_loc < BK; t_loc += 8) {
      if (t_loc < n_k) {
        const int t = tb + t_loc;
        const size_t q_off = ((size_t)t * 2 + kvh) * 512;
        const size_t s_off = ((size_t)t * 2 + kvh) * 4;
        const float sc0 = __half2float(__ldg(kv_s + s_off + 0));
        const float sc1 = __half2float(__ldg(kv_s + s_off + 1));
        const float sc2 = __half2float(__ldg(kv_s + s_off + 2));
        const float sc3 = __half2float(__ldg(kv_s + s_off + 3));
        const char4 c0 = __ldg(reinterpret_cast<const char4*>(kv_q + q_off + 0   + lane * 4));
        const char4 c1 = __ldg(reinterpret_cast<const char4*>(kv_q + q_off + 128 + lane * 4));
        const char4 c2 = __ldg(reinterpret_cast<const char4*>(kv_q + q_off + 256 + lane * 4));
        const char4 c3 = __ldg(reinterpret_cast<const char4*>(kv_q + q_off + 384 + lane * 4));

        float v0  = (float)c0.x * sc0, v1  = (float)c0.y * sc0, v2  = (float)c0.z * sc0, v3  = (float)c0.w * sc0;
        float v4  = (float)c1.x * sc1, v5  = (float)c1.y * sc1, v6  = (float)c1.z * sc1, v7  = (float)c1.w * sc1;
        float v8  = (float)c2.x * sc2, v9  = (float)c2.y * sc2, v10 = (float)c2.z * sc2, v11 = (float)c2.w * sc2;
        float v12 = (float)c3.x * sc3, v13 = (float)c3.y * sc3, v14 = (float)c3.z * sc3, v15 = (float)c3.w * sc3;

        *reinterpret_cast<half2*>(&sh_kv[t_loc][0   + lane * 4 + 0]) = __floats2half2_rn(v0,  v1);
        *reinterpret_cast<half2*>(&sh_kv[t_loc][0   + lane * 4 + 2]) = __floats2half2_rn(v2,  v3);
        *reinterpret_cast<half2*>(&sh_kv[t_loc][128 + lane * 4 + 0]) = __floats2half2_rn(v4,  v5);
        *reinterpret_cast<half2*>(&sh_kv[t_loc][128 + lane * 4 + 2]) = __floats2half2_rn(v6,  v7);
        *reinterpret_cast<half2*>(&sh_kv[t_loc][256 + lane * 4 + 0]) = __floats2half2_rn(v8,  v9);
        *reinterpret_cast<half2*>(&sh_kv[t_loc][256 + lane * 4 + 2]) = __floats2half2_rn(v10, v11);
        *reinterpret_cast<half2*>(&sh_kv[t_loc][384 + lane * 4 + 0]) = __floats2half2_rn(v12, v13);
        *reinterpret_cast<half2*>(&sh_kv[t_loc][384 + lane * 4 + 2]) = __floats2half2_rn(v14, v15);

        if (lane < 16) {
          const int d0 = lane * 4;
          const float tf = (float)t;
          float cs0, sn0, cs1, sn1, cs2, sn2, cs3, sn3;
          __sincosf(tf * sh_invf[d0 + 0], &sn0, &cs0);
          __sincosf(tf * sh_invf[d0 + 1], &sn1, &cs1);
          __sincosf(tf * sh_invf[d0 + 2], &sn2, &cs2);
          __sincosf(tf * sh_invf[d0 + 3], &sn3, &cs3);
          float ka0 = v0 * sh_kn[d0 + 0], kb0 = v8  * sh_kn[256 + d0 + 0];
          float ka1 = v1 * sh_kn[d0 + 1], kb1 = v9  * sh_kn[256 + d0 + 1];
          float ka2 = v2 * sh_kn[d0 + 2], kb2 = v10 * sh_kn[256 + d0 + 2];
          float ka3 = v3 * sh_kn[d0 + 3], kb3 = v11 * sh_kn[256 + d0 + 3];
          *reinterpret_cast<half2*>(&sh_krot[t_loc][d0 + 0])      = __floats2half2_rn(fmaf(ka0, cs0, -kb0 * sn0), fmaf(ka1, cs1, -kb1 * sn1));
          *reinterpret_cast<half2*>(&sh_krot[t_loc][d0 + 2])      = __floats2half2_rn(fmaf(ka2, cs2, -kb2 * sn2), fmaf(ka3, cs3, -kb3 * sn3));
          *reinterpret_cast<half2*>(&sh_krot[t_loc][64 + d0 + 0]) = __floats2half2_rn(fmaf(kb0, cs0,  ka0 * sn0), fmaf(kb1, cs1,  ka1 * sn1));
          *reinterpret_cast<half2*>(&sh_krot[t_loc][64 + d0 + 2]) = __floats2half2_rn(fmaf(kb2, cs2,  ka2 * sn2), fmaf(kb3, cs3,  ka3 * sn3));
        }
      } else {
        *reinterpret_cast<uint2*>(&sh_kv[t_loc][0   + lane * 4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sh_kv[t_loc][128 + lane * 4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sh_kv[t_loc][256 + lane * 4]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sh_kv[t_loc][384 + lane * 4]) = make_uint2(0u, 0u);
        if (lane < 16) {
          *reinterpret_cast<uint2*>(&sh_krot[t_loc][lane * 4])      = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(&sh_krot[t_loc][64 + lane * 4]) = make_uint2(0u, 0u);
        }
      }
    }
    __syncthreads();

    // 2. S[16, 16] = Q @ K^T across ALL 8 warps (w_k in 0..3 splits 512->4x128, w_n in 0..1 splits 16->2x8!)
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int k_row = w_n * 8 + gid;
    const int d_start = w_k * 128;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      int dk = d_start + step * 16;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][dk + t4 * 2]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][dk + t4 * 2]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][dk + t4 * 2 + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][dk + t4 * 2 + 8]);
      uint32_t b0, b1;
      if (w_k == 0 && step < 4) {
        int rk = step * 16;
        b0 = *reinterpret_cast<const uint32_t*>(&sh_krot[k_row][rk + t4 * 2]);
        b1 = *reinterpret_cast<const uint32_t*>(&sh_krot[k_row][rk + t4 * 2 + 8]);
      } else if (w_k == 2 && step < 4) {
        int rk = 64 + step * 16;
        b0 = *reinterpret_cast<const uint32_t*>(&sh_krot[k_row][rk + t4 * 2]);
        b1 = *reinterpret_cast<const uint32_t*>(&sh_krot[k_row][rk + t4 * 2 + 8]);
      } else {
        b0 = *reinterpret_cast<const uint32_t*>(&sh_kv[k_row][dk + t4 * 2]);
        b1 = *reinterpret_cast<const uint32_t*>(&sh_kv[k_row][dk + t4 * 2 + 8]);
      }
      mma_m16n8k16_f32(a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
    }
    sh_sp[w_k][gid][w_n * 8 + t4 * 2 + 0]     = s0;
    sh_sp[w_k][gid][w_n * 8 + t4 * 2 + 1]     = s1;
    sh_sp[w_k][gid + 8][w_n * 8 + t4 * 2 + 0] = s2;
    sh_sp[w_k][gid + 8][w_n * 8 + t4 * 2 + 1] = s3;
    __syncthreads();

    // 3. Reduce 4 partials + causal mask + online softmax (8 warps x 2 rows/warp = 16 rows!)
    for (int r = wid; r < BQ; r += 8) {
      int q_pos = pos0 + r;
      int k_pos = tb + lane;
      bool valid = (r < bm) && (lane < n_k) && (k_pos <= q_pos);
      float sc = valid ? (sh_sp[0][r][lane] + sh_sp[1][r][lane] + sh_sp[2][r][lane] + sh_sp[3][r][lane]) : -1e38f;
      float rmax = warp_reduce_max(sc);
      float m_old = sh_m[r];
      float m_new = fmaxf(m_old, rmax);
      float alpha = (sh_l[r] > 0.0f && m_new > -1e30f) ? expf(m_old - m_new) : 0.0f;
      float p = valid ? expf(sc - m_new) : 0.0f;
      float psum = warp_reduce_sum(p);
      if (lane < BK) sh_p[r][lane] = __float2half(p);
      if (lane == 0) {
        sh_alpha[r] = alpha;
        sh_m[r] = m_new;
        sh_l[r] = fmaf(sh_l[r], alpha, psum);
      }
    }
    __syncthreads();

    // 4. Rescale O and accumulate O += P[16, 16] @ V[16, 64] (8 warps x 64 dims = 512 dims!)
    const float a_r0 = sh_alpha[gid];
    const float a_r1 = sh_alpha[gid + 8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o[nt][0] *= a_r0; o[nt][1] *= a_r0;
      o[nt][2] *= a_r1; o[nt][3] *= a_r1;
    }
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][t4 * 2]);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][t4 * 2]);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][t4 * 2 + 8]);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][t4 * 2 + 8]);
    const int k0 = t4 * 2;
    const int k1 = k0 + 8;
    const int c_base = wid * 64;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int col = c_base + nt * 8 + gid;
      half2 h0 = __halves2half2(sh_kv[k0][col], sh_kv[k0 + 1][col]);
      half2 h1 = __halves2half2(sh_kv[k1][col], sh_kv[k1 + 1][col]);
      mma_m16n8k16_f32(a0, a1, a2, a3,
                       *reinterpret_cast<const uint32_t*>(&h0),
                       *reinterpret_cast<const uint32_t*>(&h1),
                       o[nt][0], o[nt][1], o[nt][2], o[nt][3]);
    }
    __syncthreads();
  }

  // Final normalize & write FP16 out_f16[bm, 16, 512]
  const float inv0 = (sh_l[gid] > 0.0f)     ? (1.0f / sh_l[gid])     : 0.0f;
  const float inv1 = (sh_l[gid + 8] > 0.0f) ? (1.0f / sh_l[gid + 8]) : 0.0f;
  const int c_base = wid * 64;
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int col = c_base + nt * 8 + t4 * 2;
    if (gid < bm) {
      *reinterpret_cast<half2*>(out_f16 + ((size_t)(m0 + gid) * 16 + qh) * HD + col) =
          __floats2half2_rn(o[nt][0] * inv0, o[nt][1] * inv0);
    }
    if (gid + 8 < bm) {
      *reinterpret_cast<half2*>(out_f16 + ((size_t)(m0 + gid + 8) * 16 + qh) * HD + col) =
          __floats2half2_rn(o[nt][2] * inv1, o[nt][3] * inv1);
    }
  }
}
