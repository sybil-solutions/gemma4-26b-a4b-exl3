#!/usr/bin/env python3
"""
Standalone Zero-PyTorch Numerical Smoke Test for Gemma-4-26B-A4B + DFlash-2 sm_120 Cubins.
Runs on EITHER native Linux/WSL2 CUDA (`--backend cuda --device N`) OR macOS USB4 (`--backend usb`).
Verifies EVERY custom Gemma-4 & DFlash-2 kernel against exact FP64 NumPy references, plus
cross-checks 3.5-bit MoE GEMV (including fused GeLU-tanh Down) vs 3.5-bit Grouped MoE MMA!
"""
import argparse, math, os, struct, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gpu_backend import create_backend, resolve_cubin_dir


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    return ((u32 + 0x7fff + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.uint32) << 16).view(np.float32)


def mul1_decode_cpu(st: np.ndarray) -> np.ndarray:
    m = (st.astype(np.uint64) * 0x83DCD12D) & 0xFFFFFFFF
    s = ((m & 0xFF) + ((m >> 8) & 0xFF) + ((m >> 16) & 0xFF) + ((m >> 24) & 0xFF)).astype(np.float64)
    # exact MAGIC_F = 8389118.0 - 8388608.0 = 510.0
    raw = s - 510.0
    return 0.00676727294921875 * raw + (-0.0018157958984375)


def fwht256_cpu(x: np.ndarray) -> np.ndarray:
    a = x.astype(np.float64).copy()
    h = 1
    while h < 256:
        for i in range(0, 256, h * 2):
            u = a[i:i + h].copy()
            v = a[i + h:i + 2 * h].copy()
            a[i:i + h] = u + v
            a[i + h:i + 2 * h] = u - v
        h <<= 1
    return a


def run_suite(ctx, ModuleCls, cubin_dir):
    m_ops  = ModuleCls(ctx, open(os.path.join(cubin_dir, "gemma4_ops_sm120.cubin"), "rb").read())
    m_attn = ModuleCls(ctx, open(os.path.join(cubin_dir, "gemma4_attn_sm120.cubin"), "rb").read())
    m_mgv  = ModuleCls(ctx, open(os.path.join(cubin_dir, "qwen36_moe_gemv_sm120.cubin"), "rb").read())
    m_mgg  = ModuleCls(ctx, open(os.path.join(cubin_dir, "qwen36_moe_grouped_sm120.cubin"), "rb").read())

    rng = np.random.default_rng(42)
    passed = 0
    H = 2816
    EPS = 1e-6

    # --- Test 1: On-GPU K=6 EXL3 embed_tokens decode (mode=0 & mode=2 DFlash block!) ---
    V = 32
    trellis = rng.integers(0, 65536, size=(V, 1067), dtype=np.uint16)
    scales_f16 = rng.uniform(0.01, 0.2, size=(V, 11)).astype(np.float16)
    for g in range(11):
        trellis[:, g * 97] = scales_f16.view(np.uint16)[:, g]
    signs = rng.choice([-1.0, 1.0], size=(11, 256)).astype(np.float32) * (53.0 / 16.0)
    tids = np.array([0, 7, 19, 31], dtype=np.int32)

    d_tr = ctx.malloc(trellis.nbytes); ctx.write_vram(d_tr, trellis.tobytes())
    d_sg = ctx.malloc(signs.nbytes); ctx.write_vram(d_sg, signs.tobytes())
    d_ti = ctx.malloc(tids.nbytes); ctx.write_vram(d_ti, tids.tobytes())
    d_em = ctx.malloc(4 * H * 4)

    fn_emb = m_ops.kernels["g4_embed_k6_f32"]
    ctx.launch(fn_emb, (11, 4, 1), (128, 1, 1), 0,
               struct.pack("<QQQQiii", d_tr, d_sg, d_ti, d_em, V, 0, 4))
    ctx.synchronize()
    got_em = np.frombuffer(ctx.read_vram(d_em, 4 * H * 4), dtype=np.float32).reshape(4, H)

    ref_em = np.zeros((4, H), dtype=np.float64)
    for mi, tok in enumerate(tids):
        row = trellis[tok]
        for g in range(11):
            ring = row[g * 97:(g + 1) * 97]
            sc = float(ring[0:1].view(np.float16)[0])
            strm = ring[1:].astype(np.uint32)
            syms = np.empty(256, dtype=np.uint32)
            for k in range(256):
                bit = k * 6
                w, sh = bit >> 4, bit & 15
                win = int(strm[w]) | (int(strm[0 if w + 1 == 96 else w + 1]) << 16)
                syms[k] = (win >> sh) & 63
            km1 = np.roll(syms, 1)
            km2 = np.roll(syms, 2)
            st = (syms | (km1 << 6) | (km2 << 12)) & 0xFFFF
            vals = mul1_decode_cpu(st) * sc
            ref_em[mi, g * 256:(g + 1) * 256] = fwht256_cpu(vals) * signs[g]
    err1 = float(np.max(np.abs(got_em - ref_em)))
    assert err1 < 5e-4, f"Embed K=6 mismatch: {err1}"
    print(f"[PASS 1/12] On-GPU K=6 EXL3 embed_tokens decode (max_err={err1:.6f})")
    passed += 1

    # --- Test 2: Fused Post-Attn Norm + Residual + 3 Pre-FFN Norms (MLP, MoE, Router) ---
    M = 3
    resid = rng.standard_normal((M, H)).astype(np.float32)
    y_at  = rng.standard_normal((M, H)).astype(np.float32)
    w_pa  = f32_to_bf16_u16(rng.uniform(0.5, 5.0, size=(H,)).astype(np.float32))
    w_p1  = f32_to_bf16_u16(rng.uniform(0.5, 5.0, size=(H,)).astype(np.float32))
    w_p2  = f32_to_bf16_u16(rng.uniform(0.5, 5.0, size=(H,)).astype(np.float32))
    w_rs  = f32_to_bf16_u16(rng.uniform(25.0, 35.0, size=(H,)).astype(np.float32))

    d_res = ctx.malloc(resid.nbytes); ctx.write_vram(d_res, resid.tobytes())
    d_yat = ctx.malloc(y_at.nbytes);  ctx.write_vram(d_yat, y_at.tobytes())
    d_wpa = ctx.malloc(w_pa.nbytes);  ctx.write_vram(d_wpa, w_pa.tobytes())
    d_wp1 = ctx.malloc(w_p1.nbytes);  ctx.write_vram(d_wp1, w_p1.tobytes())
    d_wp2 = ctx.malloc(w_p2.nbytes);  ctx.write_vram(d_wp2, w_p2.tobytes())
    d_wrs = ctx.malloc(w_rs.nbytes);  ctx.write_vram(d_wrs, w_rs.tobytes())
    d_xm1 = ctx.malloc(M * H * 2)
    d_xm2 = ctx.malloc(M * H * 2)
    d_xrt = ctx.malloc(M * H * 2)

    ctx.launch(m_ops.kernels["g4_post_attn_and_pre_ffn_norms"], (M, 1, 1), (256, 1, 1), 0,
               struct.pack("<QQQQQQQQQf", d_res, d_yat, d_wpa, d_wp1, d_wp2, d_wrs, d_xm1, d_xm2, d_xrt, EPS))
    ctx.synchronize()

    def rms_ref(x, w_bf16=None):
        xf = x.astype(np.float64)
        inv = 1.0 / np.sqrt(np.mean(xf ** 2, axis=-1, keepdims=True) + EPS)
        return xf * inv * (bf16_u16_to_f32(w_bf16)[None, :] if w_bf16 is not None else 1.0)

    ref_res = resid.astype(np.float64) + rms_ref(y_at, w_pa)
    ref_x1  = rms_ref(ref_res, w_p1)
    ref_x2  = rms_ref(ref_res, w_p2)
    ref_xr  = rms_ref(ref_res, w_rs) * (H ** -0.5)

    got_res = np.frombuffer(ctx.read_vram(d_res, resid.nbytes), dtype=np.float32).reshape(M, H)
    got_x1  = np.frombuffer(ctx.read_vram(d_xm1, M * H * 2), dtype=np.float16).reshape(M, H).astype(np.float64)
    got_x2  = np.frombuffer(ctx.read_vram(d_xm2, M * H * 2), dtype=np.float16).reshape(M, H).astype(np.float64)
    got_xr  = np.frombuffer(ctx.read_vram(d_xrt, M * H * 2), dtype=np.float16).reshape(M, H).astype(np.float64)
    e2 = max(
        float(np.max(np.abs(got_res - ref_res))),
        float(np.max(np.abs(got_x1 - ref_x1))),
        float(np.max(np.abs(got_x2 - ref_x2))),
        float(np.max(np.abs(got_xr - ref_xr))),
    )
    assert e2 < 3e-2, f"Fused post-attn/pre-ffn norms err {e2}"
    print(f"[PASS 2/12] Fused Post-Attn + 3 Pre-FFN Norms (max_err={e2:.5f})")
    passed += 1

    # --- Test 3: Gemma4TextRouter (Batch + Fast Multi-CTA M=1) ---
    xr = (rng.standard_normal((M, H)) * 0.2).astype(np.float16)
    pw = (rng.standard_normal((128, H)) * 0.05).astype(np.float16)
    pes = f32_to_bf16_u16(rng.uniform(0.95, 1.05, size=(128,)).astype(np.float32))

    d_xr  = ctx.malloc(xr.nbytes); ctx.write_vram(d_xr, xr.tobytes())
    d_pw  = ctx.malloc(pw.nbytes); ctx.write_vram(d_pw, pw.tobytes())
    d_pes = ctx.malloc(pes.nbytes); ctx.write_vram(d_pes, pes.tobytes())
    d_ids = ctx.malloc(M * 8 * 4)
    d_ws  = ctx.malloc(M * 8 * 4)
    d_tmp = ctx.malloc(132 * 4); ctx.write_vram(d_tmp, bytes(132 * 4))
    d_id1 = ctx.malloc(8 * 4)
    d_ws1 = ctx.malloc(8 * 4)

    ctx.launch(m_ops.kernels["g4_router_128_top8"], (M, 1, 1), (256, 1, 1), 0,
               struct.pack("<QQQQQi", d_xr, d_pw, d_pes, d_ids, d_ws, H))
    ctx.launch(m_ops.kernels["g4_router_128_top8_m1"], (128, 1, 1), (128, 1, 1), 0,
               struct.pack("<QQQQQQ", d_xr, d_pw, d_pes, d_tmp, d_id1, d_ws1))
    ctx.synchronize()

    got_ids = np.frombuffer(ctx.read_vram(d_ids, M * 8 * 4), dtype=np.int32).reshape(M, 8)
    got_ws  = np.frombuffer(ctx.read_vram(d_ws, M * 8 * 4), dtype=np.float32).reshape(M, 8)
    got_id1 = np.frombuffer(ctx.read_vram(d_id1, 8 * 4), dtype=np.int32)
    got_ws1 = np.frombuffer(ctx.read_vram(d_ws1, 8 * 4), dtype=np.float32)

    lg = xr.astype(np.float64) @ pw.astype(np.float64).T
    lg -= lg.max(axis=-1, keepdims=True)
    pr = np.exp(lg); pr /= pr.sum(axis=-1, keepdims=True)
    ref_ids = np.argsort(-pr, axis=-1)[:, :8]
    ref_ws  = np.take_along_axis(pr, ref_ids, axis=-1)
    ref_ws  = (ref_ws / ref_ws.sum(axis=-1, keepdims=True)) * bf16_u16_to_f32(pes)[ref_ids]
    assert np.array_equal(got_ids, ref_ids), f"Router batch ids mismatch"
    assert np.array_equal(got_id1, ref_ids[0]), f"Router M=1 ids mismatch"
    e3 = max(float(np.max(np.abs(got_ws - ref_ws))), float(np.max(np.abs(got_ws1 - ref_ws[0]))))
    assert e3 < 2e-4, f"Router weights err {e3}"
    print(f"[PASS 3/12] Gemma4 128E Top-8 Router (batch + 128-CTA M=1 exact ids, w_err={e3:.6f})")
    passed += 1

    # --- Test 4: Fused End-of-Layer Combine (MLP+MoE post-norms + resid + tap + scalar + next_in_ln) ---
    mlp_o = rng.standard_normal((M, H)).astype(np.float32)
    moe_o = rng.standard_normal((M, 8, H)).astype(np.float32)
    tw_r  = rng.uniform(0.05, 0.25, size=(M, 8)).astype(np.float32)
    w_f1  = f32_to_bf16_u16(rng.uniform(0.5, 2.0, size=(H,)).astype(np.float32))
    w_f2  = f32_to_bf16_u16(rng.uniform(0.5, 2.0, size=(H,)).astype(np.float32))
    w_fc  = f32_to_bf16_u16(rng.uniform(0.5, 2.0, size=(H,)).astype(np.float32))
    w_nx  = f32_to_bf16_u16(rng.uniform(0.5, 2.0, size=(H,)).astype(np.float32))
    l_sc  = 0.65234375

    d_res2 = ctx.malloc(resid.nbytes); ctx.write_vram(d_res2, resid.tobytes())
    d_mlpo = ctx.malloc(mlp_o.nbytes); ctx.write_vram(d_mlpo, mlp_o.tobytes())
    d_moeo = ctx.malloc(moe_o.nbytes); ctx.write_vram(d_moeo, moe_o.tobytes())
    d_twr  = ctx.malloc(tw_r.nbytes);  ctx.write_vram(d_twr, tw_r.tobytes())
    d_wf1  = ctx.malloc(w_f1.nbytes);  ctx.write_vram(d_wf1, w_f1.tobytes())
    d_wf2  = ctx.malloc(w_f2.nbytes);  ctx.write_vram(d_wf2, w_f2.tobytes())
    d_wfc  = ctx.malloc(w_fc.nbytes);  ctx.write_vram(d_wfc, w_fc.tobytes())
    d_wnx  = ctx.malloc(w_nx.nbytes);  ctx.write_vram(d_wnx, w_nx.tobytes())
    d_nxo  = ctx.malloc(M * H * 2)
    d_tap  = ctx.malloc(M * 6 * H * 2)

    ctx.launch(m_ops.kernels["g4_ffn_combine_scalar_f32"], (M, 1, 1), (256, 1, 1), 0,
               struct.pack("<QQQQQQQQQQiiiff",
                           d_res2, d_mlpo, d_moeo, d_twr, d_wf1, d_wf2, d_wfc, d_wnx, d_nxo, d_tap,
                           2, 6, 1, l_sc, EPS))
    ctx.synchronize()

    h1_ref = rms_ref(mlp_o, w_f1)
    h2_raw = np.sum(tw_r[:, :, None].astype(np.float64) * moe_o.astype(np.float64), axis=1)
    h2_ref = rms_ref(h2_raw, w_f2)
    res_pre_sc = resid.astype(np.float64) + rms_ref(h1_ref + h2_ref, w_fc)
    res_post_sc = res_pre_sc * l_sc
    nx_ref = rms_ref(res_post_sc, w_nx)

    got_res2 = np.frombuffer(ctx.read_vram(d_res2, resid.nbytes), dtype=np.float32).reshape(M, H)
    got_nxo  = np.frombuffer(ctx.read_vram(d_nxo, M * H * 2), dtype=np.float16).reshape(M, H).astype(np.float64)
    got_tap  = np.frombuffer(ctx.read_vram(d_tap, M * 6 * H * 2), dtype=np.float16).reshape(M, 6, H)[:, 2, :].astype(np.float64)
    e4 = max(
        float(np.max(np.abs(got_res2 - res_post_sc))),
        float(np.max(np.abs(got_nxo - nx_ref))),
        float(np.max(np.abs(got_tap - res_pre_sc))),
    )
    assert e4 < 2e-2, f"FFN combine+scalar err {e4}"
    print(f"[PASS 4/12] Fused FFN Combine + Tap + LayerScalar + NextNorm (max_err={e4:.5f})")
    passed += 1

    # --- Test 5: Gemma-4 Sliding-Window Attention (NQ=16, NKV=8, HD=256, window=1024, sm_scale=1.0, v_norm!) ---
    SEQ_S = 20
    q_s = (rng.standard_normal((SEQ_S, 16, 256)) * 0.4).astype(np.float16)
    k_s = (rng.standard_normal((SEQ_S, 8, 256)) * 0.4).astype(np.float16)
    v_s = (rng.standard_normal((SEQ_S, 8, 256)) * 0.4).astype(np.float16)
    qn_s = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32))
    kn_s = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32))

    d_qs = ctx.malloc(q_s.nbytes); ctx.write_vram(d_qs, q_s.tobytes())
    d_ks = ctx.malloc(k_s.nbytes); ctx.write_vram(d_ks, k_s.tobytes())
    d_vs = ctx.malloc(v_s.nbytes); ctx.write_vram(d_vs, v_s.tobytes())
    d_qns = ctx.malloc(qn_s.nbytes); ctx.write_vram(d_qns, qn_s.tobytes())
    d_kns = ctx.malloc(kn_s.nbytes); ctx.write_vram(d_kns, kn_s.tobytes())
    d_qso = ctx.malloc(q_s.nbytes)
    d_kr  = ctx.malloc(2048 * 8 * 256 * 2)
    d_vr  = ctx.malloc(2048 * 8 * 256 * 2)
    d_ao  = ctx.malloc(q_s.nbytes)
    d_po  = ctx.malloc(SEQ_S * 16 * 4 * 512 * 4)
    d_pml = ctx.malloc(SEQ_S * 16 * 4 * 2 * 4)
    d_pos = ctx.malloc(4); ctx.write_vram(d_pos, struct.pack("<i", 0))

    ctx.launch(m_attn.kernels["g4_swa_qkv_norm_rope_store_f16"], (SEQ_S, 24, 1), (128, 1, 1), 0,
               struct.pack("<QQQQQQQQQff", d_qs, d_ks, d_vs, d_qns, d_kns, d_qso, d_kr, d_vr, d_pos, 10000.0, EPS))
    ctx.launch(m_attn.kernels["g4_swa_attn_split_f16"], (4, 8, SEQ_S), (64, 1, 1), 0,
               struct.pack("<QQQQQQQi", d_qso, d_kr, d_vr, d_ao, d_po, d_pml, d_pos, 4))
    ctx.launch(m_attn.kernels["g4_attn_split_reduce_f16"], (16, SEQ_S, 1), (256, 1, 1), 0,
               struct.pack("<QQQii", d_po, d_pml, d_ao, 4, 256))
    ctx.synchronize()
    got_swa = np.frombuffer(ctx.read_vram(d_ao, q_s.nbytes), dtype=np.float16).reshape(SEQ_S, 16, 256).astype(np.float64)

    def rope_neox(x, pos_arr, theta, hd):
        d = np.arange(hd // 2, dtype=np.float64)
        invf = theta ** (-(2.0 * d / hd))
        ang = pos_arr[:, None] * invf[None, :]
        cs, sn = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        x0, x1 = x[:, :, :hd // 2], x[:, :, hd // 2:]
        return np.concatenate([x0 * cs - x1 * sn, x1 * cs + x0 * sn], axis=-1)

    def hnorm(x, w=None):
        xf = x.astype(np.float64)
        inv = 1.0 / np.sqrt(np.mean(xf ** 2, axis=-1, keepdims=True) + EPS)
        return xf * inv * (bf16_u16_to_f32(w)[None, None, :] if w is not None else 1.0)

    pos_s = np.arange(SEQ_S, dtype=np.float64)
    Qsr = rope_neox(hnorm(q_s, qn_s), pos_s, 10000.0, 256).astype(np.float16).astype(np.float64)
    Ksr = rope_neox(hnorm(k_s, kn_s), pos_s, 10000.0, 256).astype(np.float16).astype(np.float64)
    Vsr = hnorm(v_s, None).astype(np.float16).astype(np.float64)
    O_swa_ref = np.zeros_like(Qsr)
    for qh in range(16):
        kvh = qh // 2
        S = Qsr[:, qh, :] @ Ksr[:, kvh, :].T  # sm_scale = 1.0!
        S[np.triu(np.ones((SEQ_S, SEQ_S), dtype=bool), k=1)] = -1e30
        S -= S.max(axis=-1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=-1, keepdims=True)
        O_swa_ref[:, qh, :] = P @ Vsr[:, kvh, :]
    e5 = float(np.max(np.abs(got_swa - O_swa_ref)))
    assert e5 < 6e-3, f"SWA Attn err {e5}"
    print(f"[PASS 5/12] Gemma4 SWA Attention (HD=256, v_norm, sm_scale=1.0, split=4, err={e5:.5f})")
    passed += 1

    # --- Test 6: Gemma-4 Full Attention Single-Tensor K=V Q8_0 (HD=512, GQA=8, Proportional RoPE 0.25!) ---
    SEQ_F = 37
    q_f = (rng.standard_normal((SEQ_F, 16, 512)) * 0.25).astype(np.float16)
    k_f = (rng.standard_normal((SEQ_F, 2, 512)) * 0.25).astype(np.float16)
    qn_f = f32_to_bf16_u16(rng.uniform(0.3, 1.2, size=(512,)).astype(np.float32))
    kn_f = f32_to_bf16_u16(rng.uniform(0.3, 1.2, size=(512,)).astype(np.float32))

    d_qf  = ctx.malloc(q_f.nbytes); ctx.write_vram(d_qf, q_f.tobytes())
    d_kf  = ctx.malloc(k_f.nbytes); ctx.write_vram(d_kf, k_f.tobytes())
    d_qnf = ctx.malloc(qn_f.nbytes); ctx.write_vram(d_qnf, qn_f.tobytes())
    d_knf = ctx.malloc(kn_f.nbytes); ctx.write_vram(d_knf, kn_f.tobytes())
    d_qfo = ctx.malloc(q_f.nbytes)
    d_kvq = ctx.malloc(64 * 2 * 512)
    d_kvs = ctx.malloc(64 * 2 * 4 * 2)
    d_afo = ctx.malloc(q_f.nbytes)
    d_pof = ctx.malloc(SEQ_F * 16 * 4 * 512 * 4)
    d_mlf = ctx.malloc(SEQ_F * 16 * 4 * 2 * 4)
    ctx.write_vram(d_pos, struct.pack("<i", 0))

    ctx.launch(m_attn.kernels["g4_full_qk_norm_rope_store_q8"], (SEQ_F, 18, 1), (256, 1, 1), 0,
               struct.pack("<QQQQQQQff", d_qf, d_kf, d_qnf, d_qfo, d_kvq, d_kvs, d_pos, 1e6, EPS))
    ctx.launch(m_attn.kernels["g4_full_kv_attn_q8_split"], (4, 2, SEQ_F), (256, 1, 1), 0,
               struct.pack("<QQQQQQQQfi", d_qfo, d_kvq, d_kvs, d_knf, d_afo, d_pof, d_mlf, d_pos, 1e6, 4))
    ctx.launch(m_attn.kernels["g4_attn_split_reduce_f16"], (16, SEQ_F, 1), (256, 1, 1), 0,
               struct.pack("<QQQii", d_pof, d_mlf, d_afo, 4, 512))
    ctx.synchronize()
    got_full = np.frombuffer(ctx.read_vram(d_afo, q_f.nbytes), dtype=np.float16).reshape(SEQ_F, 16, 512).astype(np.float64)

    def rope_prop512(x, pos_arr, theta=1e6):
        out = x.copy()
        d = np.arange(64, dtype=np.float64)
        invf = theta ** (-(2.0 * d / 512.0))
        ang = pos_arr[:, None] * invf[None, :]
        cs, sn = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        x0, x1 = x[:, :, :64], x[:, :, 256:320]
        out[:, :, :64]     = x0 * cs - x1 * sn
        out[:, :, 256:320] = x1 * cs + x0 * sn
        return out

    pos_f = np.arange(SEQ_F, dtype=np.float64)
    Qfr = rope_prop512(hnorm(q_f, qn_f), pos_f)
    Vfr = hnorm(k_f, None)
    Kfr = rope_prop512(Vfr * bf16_u16_to_f32(kn_f)[None, None, :], pos_f)
    O_full_ref = np.zeros_like(Qfr)
    for qh in range(16):
        kvh = qh // 8
        S = Qfr[:, qh, :] @ Kfr[:, kvh, :].T  # sm_scale = 1.0!
        S[np.triu(np.ones((SEQ_F, SEQ_F), dtype=bool), k=1)] = -1e30
        S -= S.max(axis=-1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=-1, keepdims=True)
        O_full_ref[:, qh, :] = P @ Vfr[:, kvh, :]
    # Read back exact stored Q, kv_q, kv_s to verify BOTH store accuracy AND exact attention math!
    got_qfo = np.frombuffer(ctx.read_vram(d_qfo, q_f.nbytes), dtype=np.float16).reshape(SEQ_F, 16, 512).astype(np.float64)
    got_kvq = np.frombuffer(ctx.read_vram(d_kvq, SEQ_F * 2 * 512), dtype=np.int8).reshape(SEQ_F, 2, 512)
    got_kvs = np.frombuffer(ctx.read_vram(d_kvs, SEQ_F * 2 * 4 * 2), dtype=np.float16).reshape(SEQ_F, 2, 4).astype(np.float64)
    Vfr_deq = (got_kvq.reshape(SEQ_F, 2, 4, 128).astype(np.float64) * got_kvs[:, :, :, None]).reshape(SEQ_F, 2, 512)
    e6_q  = float(np.max(np.abs(got_qfo - Qfr.astype(np.float16).astype(np.float64))))
    e6_vq = float(np.max(np.abs(Vfr_deq - Vfr)))
    Kfr_deq = rope_prop512(Vfr_deq * bf16_u16_to_f32(kn_f)[None, None, :], pos_f)
    O_full_deq_ref = np.zeros_like(Qfr)
    for qh in range(16):
        kvh = qh // 8
        S = got_qfo[:, qh, :] @ Kfr_deq[:, kvh, :].T
        S[np.triu(np.ones((SEQ_F, SEQ_F), dtype=bool), k=1)] = -1e30
        S -= S.max(axis=-1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=-1, keepdims=True)
        O_full_deq_ref[:, qh, :] = P @ Vfr_deq[:, kvh, :]
    e6 = float(np.max(np.abs(got_full - O_full_deq_ref)))
    assert e6_q < 3e-3 and e6_vq < 3e-2 and e6 < 5e-3, f"Full K=V Q8_0 err: q={e6_q}, vq={e6_vq}, attn={e6}"
    print(f"[PASS 6/12] Gemma4 Full Single-Tensor K=V Q8_0 Attn (q_err={e6_q:.5f}, v_q8_err={e6_vq:.5f}, attn_err={e6:.5f})")
    passed += 1

    # --- Test 7: DFlash-2 Cross+Self Attention (Causal SWA + Bidirectional Full!) ---
    CTX_L, BLK = 19, 8
    RING = 64
    q_d = (rng.standard_normal((BLK, 32, 128)) * 0.4).astype(np.float16)
    kn_d = (rng.standard_normal((BLK, 8, 128)) * 0.4).astype(np.float16)
    vn_d = (rng.standard_normal((BLK, 8, 128)) * 0.4).astype(np.float16)
    kc_d = (rng.standard_normal((CTX_L, 8, 128)) * 0.4).astype(np.float16)
    vc_d = (rng.standard_normal((CTX_L, 8, 128)) * 0.4).astype(np.float16)
    qnd = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32))
    knd = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32))

    d_qd = ctx.malloc(q_d.nbytes); ctx.write_vram(d_qd, q_d.tobytes())
    d_knd_in = ctx.malloc(kn_d.nbytes); ctx.write_vram(d_knd_in, kn_d.tobytes())
    d_vnd_in = ctx.malloc(vn_d.nbytes); ctx.write_vram(d_vnd_in, vn_d.tobytes())
    d_kcd_in = ctx.malloc(kc_d.nbytes); ctx.write_vram(d_kcd_in, kc_d.tobytes())
    d_vcd_in = ctx.malloc(vc_d.nbytes); ctx.write_vram(d_vcd_in, vc_d.tobytes())
    d_qnw = ctx.malloc(qnd.nbytes); ctx.write_vram(d_qnw, qnd.tobytes())
    d_knw = ctx.malloc(knd.nbytes); ctx.write_vram(d_knw, knd.tobytes())
    d_kcr = ctx.malloc(RING * 8 * 128 * 2)
    d_vcr = ctx.malloc(RING * 8 * 128 * 2)
    d_do  = ctx.malloc(q_d.nbytes)
    d_p0  = ctx.malloc(4); ctx.write_vram(d_p0, struct.pack("<i", 0))
    d_cl  = ctx.malloc(4); ctx.write_vram(d_cl, struct.pack("<i", CTX_L))

    ctx.launch(m_ops.kernels["g4_df2_ctx_kv_store_f16"], (CTX_L, 8, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQQQiff", d_kcd_in, d_vcd_in, d_knw, d_kcr, d_vcr, d_p0, 0, RING, 1e6, EPS))
    ctx.launch(m_ops.kernels["g4_df2_qk_norm_rope_f16"], (BLK, 40, 1), (64, 1, 1), 0,
               struct.pack("<QQQQQff", d_qd, d_knd_in, d_qnw, d_knw, d_cl, 1e6, EPS))
    # Bidirectional (layer 4)
    ctx.launch(m_attn.kernels["g4_df2_attn_f16"], (8, BLK, 1), (128, 1, 1), 0,
               struct.pack("<QQQQQQQiiii", d_qd, d_kcr, d_vcr, d_knd_in, d_vnd_in, d_do, d_cl, BLK, RING, 0, 0))
    ctx.synchronize()
    got_df_bi = np.frombuffer(ctx.read_vram(d_do, q_d.nbytes), dtype=np.float16).reshape(BLK, 32, 128).astype(np.float64)
    # Causal (layers 0..3)
    ctx.launch(m_attn.kernels["g4_df2_attn_f16"], (8, BLK, 1), (128, 1, 1), 0,
               struct.pack("<QQQQQQQiiii", d_qd, d_kcr, d_vcr, d_knd_in, d_vnd_in, d_do, d_cl, BLK, RING, 2048, 1))
    ctx.synchronize()
    got_df_ca = np.frombuffer(ctx.read_vram(d_do, q_d.nbytes), dtype=np.float16).reshape(BLK, 32, 128).astype(np.float64)

    Qdr = rope_neox(hnorm(q_d, qnd), np.arange(CTX_L, CTX_L + BLK, dtype=np.float64), 1e6, 128)
    Kcr = rope_neox(hnorm(kc_d, knd), np.arange(CTX_L, dtype=np.float64), 1e6, 128)
    Knr = rope_neox(hnorm(kn_d, knd), np.arange(CTX_L, CTX_L + BLK, dtype=np.float64), 1e6, 128)
    Kall = np.concatenate([Kcr, Knr], axis=0)
    Vall = np.concatenate([vc_d.astype(np.float64), vn_d.astype(np.float64)], axis=0)
    O_bi_ref = np.zeros_like(Qdr)
    O_ca_ref = np.zeros_like(Qdr)
    for qh in range(32):
        kvh = qh // 4
        S = (Qdr[:, qh, :] @ Kall[:, kvh, :].T) / math.sqrt(128.0)
        Sb = S - S.max(axis=-1, keepdims=True)
        Pb = np.exp(Sb); Pb /= Pb.sum(axis=-1, keepdims=True)
        O_bi_ref[:, qh, :] = Pb @ Vall[:, kvh, :]
        Sc = S.copy()
        for mi in range(BLK):
            Sc[mi, CTX_L + mi + 1:] = -1e30
        Sc -= Sc.max(axis=-1, keepdims=True)
        Pc = np.exp(Sc); Pc /= Pc.sum(axis=-1, keepdims=True)
        O_ca_ref[:, qh, :] = Pc @ Vall[:, kvh, :]
    e7 = max(float(np.max(np.abs(got_df_bi - O_bi_ref))), float(np.max(np.abs(got_df_ca - O_ca_ref))))
    assert e7 < 5e-3, f"DFlash-2 Attn err {e7}"
    print(f"[PASS 7/12] DFlash-2 Cross+Self Attn (causal SWA + bidir Full, err={e7:.5f})")
    passed += 1

    # --- Test 8: 3.5-bit EXL3 MoE GEMV vs Grouped MoE MMA Cross-Verification (+ Fused GeLU-Down!) ---
    K_e, N_e, E_cnt = 768, 2816, 4
    Ag = (rng.standard_normal((8, K_e)) * 0.5).astype(np.float16)
    Au = (rng.standard_normal((8, K_e)) * 0.5).astype(np.float16)
    # 3.5-bit trellis: [E, K/16, N/16, 56] uint16
    B_35 = rng.integers(0, 65536, size=(E_cnt, K_e // 16, N_e // 16, 56), dtype=np.uint16)
    suh_e = (rng.choice([-1.0, 1.0], size=(E_cnt, K_e)) * 0.1).astype(np.float16)
    svh_e = (rng.choice([-1.0, 1.0], size=(E_cnt, N_e)) * 0.1).astype(np.float16)
    t_ids = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32)

    d_Ag  = ctx.malloc(Ag.nbytes); ctx.write_vram(d_Ag, Ag.tobytes())
    d_Au  = ctx.malloc(Au.nbytes); ctx.write_vram(d_Au, Au.tobytes())
    d_Am  = ctx.malloc(Ag.nbytes)
    d_B35 = ctx.malloc(B_35.nbytes); ctx.write_vram(d_B35, B_35.tobytes())
    d_suh = ctx.malloc(suh_e.nbytes); ctx.write_vram(d_suh, suh_e.tobytes())
    d_svh = ctx.malloc(svh_e.nbytes); ctx.write_vram(d_svh, svh_e.tobytes())
    d_tid = ctx.malloc(t_ids.nbytes); ctx.write_vram(d_tid, t_ids.tobytes())
    d_C_gemv = ctx.malloc(8 * N_e * 4)
    d_C_fus  = ctx.malloc(8 * N_e * 4)
    d_C_mma  = ctx.malloc(8 * N_e * 4)
    d_ws_g   = ctx.malloc(4 * 1024 * 1024); ctx.write_vram(d_ws_g, bytes(8192 * 4))
    d_grp    = ctx.malloc(8192)
    d_locks  = ctx.malloc(16 * 1024 * 1024); ctx.write_vram(d_locks, bytes(256 * 1024))

    # 1) Apply g4_gelu_tanh_mul_f16 (active_cols=704) -> d_Am
    ctx.launch(m_ops.kernels["g4_gelu_tanh_mul_f16"], ((8 * K_e + 255) // 256, 1, 1), (256, 1, 1), 0,
               struct.pack("<QQQiii", d_Ag, d_Au, d_Am, 8 * K_e, K_e, 704))
    # 2) Run 3.5-bit M=1 MoE GEMV on d_Am (ks=2)
    stride_u16 = (K_e // 16) * (N_e // 16) * 56
    smem_35 = ((K_e // 128 + 1) // 2) * 512 + 3584
    fn_mgv35 = m_mgv.kernels["_ZN15q36_moe_gemv_ns22q36_moe_gemv_m1_kernelILi3ELb1ELb1EEEvPK6__halfPKtPvPKiS3_S3_Pimiiiii"]
    ctx.launch(fn_mgv35, (8 * (N_e // 128) * 2, 1, 1), (128, 1, 1), smem_35,
               struct.pack("<QQQQQQQQiiiii", d_Am, d_B35, d_C_gemv, d_tid, d_suh, d_svh, d_ws_g,
                           stride_u16, 8, 1, K_e, N_e, 2))
    # 3) Run Fused GeLU-tanh + 3.5-bit MoE Down GEMV directly on (d_Ag, d_Au) (ks=2)
    ctx.launch(m_mgv.kernels["g4_moe_gemv_m1_gelu_down_35b_f32"], (8 * (N_e // 128) * 2, 1, 1), (128, 1, 1), smem_35,
               struct.pack("<QQQQQQQQQiiiii", d_Ag, d_Au, d_B35, d_C_fus, d_tid, d_suh, d_svh, d_ws_g,
                           stride_u16, 8, K_e, 704, N_e, 2))
    # 4) Run 3.5-bit Grouped MoE MMA on d_Am (reference dq_dispatch_pre<3,2,true>!)
    ctx.launch(m_mgg.kernels["q36_moe_group_slots_256"], (1, 1, 1), (256, 1, 1), 0,
               struct.pack("<QQi", d_tid, d_grp, 8))
    fn_mma35 = m_mgg.kernels["_Z31qwen4_moe_grouped_splitk_kernelILi3ELb1ELb1ELi2ELi128ELi4ELi3ELi128ELi4EEvPK6__halfPKtPvPKiiiiimPiS2_S2_"]
    # smem for bits=3, half_k=true, TN=128, KSTEP=4, STG=3:
    # A = 16*128*2 = 4096, B_stage = 4 * 8 * 56 * 2 = 3584, 3 stages = 10752 + 4096 = 14848 -> use 24576
    ctx.launch(fn_mma35, (4 * (N_e // 128), 1, 2), (128, 1, 1), 24576,
               struct.pack("<QQQQiiiiQQQQ",
                           d_Am, d_B35, d_C_mma, d_grp, 8, 1, K_e, N_e, stride_u16, d_locks, d_suh, d_svh))
    ctx.synchronize()

    c_gemv = np.frombuffer(ctx.read_vram(d_C_gemv, 8 * N_e * 4), dtype=np.float32).reshape(8, N_e)
    c_fus  = np.frombuffer(ctx.read_vram(d_C_fus,  8 * N_e * 4), dtype=np.float32).reshape(8, N_e)
    c_mma  = np.frombuffer(ctx.read_vram(d_C_mma,  8 * N_e * 4), dtype=np.float32).reshape(8, N_e)
    e8_gm = float(np.max(np.abs(c_gemv - c_mma)))
    e8_fm = float(np.max(np.abs(c_fus  - c_gemv)))
    assert e8_gm < 2e-2 and e8_fm < 5e-3, f"3.5-bit MoE GEMV vs MMA mismatch: gm={e8_gm}, fm={e8_fm}"
    print(f"[PASS 8/12] 3.5-bit EXL3 MoE GEMV == Grouped MMA == Fused GeLU-Down (gm={e8_gm:.5f}, fm={e8_fm:.5f})")
    passed += 1

    # --- Test 9: Softcap + Top-64/Top-P/Temp GPU Sampler + DFlash-2 Verify Match ---
    V_s = 16384
    logits = (rng.standard_normal(V_s) * 2.0).astype(np.float32)
    logits[1234] = 80.0
    logits[5678] = 79.5
    d_lg  = ctx.malloc(logits.nbytes); ctx.write_vram(d_lg, logits.tobytes())
    d_oid = ctx.malloc(4)
    d_cfg = ctx.malloc(20)
    # Greedy (temp=0)
    ctx.write_vram(d_cfg, struct.pack("<ffIIf", 0.0, 0.95, 64, 42, 30.0))
    ctx.launch(m_ops.kernels["g4_sample_top64_softcap_f32"], (1, 1, 1), (256, 1, 1), 0,
               struct.pack("<QQQQi", d_lg, d_oid, d_cfg, d_pos, V_s))
    ctx.synchronize()
    got_g = struct.unpack("<i", ctx.read_vram(d_oid, 4))[0]
    assert got_g == 1234, f"Greedy sampler got {got_g}"
    # Stochastic (temp=0.8, softcap=30 -> 30*tanh(80/30)=29.71 vs 29.70 -> both 1234 & 5678 sampled!)
    ctx.write_vram(d_cfg, struct.pack("<ffIIf", 0.8, 0.95, 64, 1337, 30.0))
    hits = set()
    for p in range(20):
        ctx.write_vram(d_pos, struct.pack("<i", p))
        ctx.launch(m_ops.kernels["g4_sample_top64_softcap_f32"], (1, 1, 1), (256, 1, 1), 0,
                   struct.pack("<QQQQi", d_lg, d_oid, d_cfg, d_pos, V_s))
        ctx.synchronize()
        hits.add(struct.unpack("<i", ctx.read_vram(d_oid, 4))[0])
    assert 1234 in hits and 5678 in hits, f"Softcap stochastic sampler failed to sample top-2: {hits}"
    # DFlash-2 Verify Match
    dr_ids = np.array([10, 20, 30, 40, 50, 60], dtype=np.int32)
    vr_ids = np.array([20, 30, 99, 50, 60, 70], dtype=np.int32) # accept 20, 30 + bonus 99 -> n_acc=3!
    d_dr = ctx.malloc(24); ctx.write_vram(d_dr, dr_ids.tobytes())
    d_vr = ctx.malloc(24); ctx.write_vram(d_vr, vr_ids.tobytes())
    d_na = ctx.malloc(4); d_ot = ctx.malloc(24); d_an = ctx.malloc(4)
    ctx.write_vram(d_pos, struct.pack("<i", 100))
    ctx.launch(m_ops.kernels["g4_df2_verify_match"], (1, 1, 1), (1, 1, 1), 0,
               struct.pack("<QQQQQQi", d_dr, d_vr, d_na, d_ot, d_an, d_pos, 6))
    ctx.synchronize()
    na = struct.unpack("<i", ctx.read_vram(d_na, 4))[0]
    ot = np.frombuffer(ctx.read_vram(d_ot, 12), dtype=np.int32).tolist()
    an = struct.unpack("<i", ctx.read_vram(d_an, 4))[0]
    np_ = struct.unpack("<i", ctx.read_vram(d_pos, 4))[0]
    assert na == 3 and ot == [20, 30, 99] and an == 99 and np_ == 103, f"Verify match bad: {na} {ot} {an} {np_}"
    print(f"[PASS 9/12] Softcap Top-64/Top-P/Temp GPU Sampler + DFlash-2 Verify Match")
    passed += 1

    # --- Test 10: CUDA Graph Capture & Replay ---
    ctx.write_vram(d_pos, struct.pack("<i", 0))
    ctx.write_vram(d_oid, struct.pack("<i", 777))
    d_hist = ctx.malloc(16)
    recs = [
        (m_ops.kernels["g4_inc_pos_record"], (1, 1, 1), (1, 1, 1), 0,
         struct.pack("<QQQi", d_pos, d_oid, d_hist, step))
        for step in range(4)
    ]
    g = ctx.graph_instantiate(recs)
    ctx.graph_launch(g)
    ctx.synchronize()
    got_p = struct.unpack("<i", ctx.read_vram(d_pos, 4))[0]
    got_h = np.frombuffer(ctx.read_vram(d_hist, 16), dtype=np.int32).tolist()
    assert got_p == 4 and got_h == [777, 777, 777, 777], f"Graph replay bad: {got_p} {got_h}"
    print(f"[PASS 10/12] CUDA Graph Capture & Replay (pos={got_p})")
    passed += 1

    # --- Test 11: Tensor-Core FlashAttention-2 Prefill (SWA HD=256 + Full Single-Tensor K=V Q8_0 HD=512) ---
    M_pf = 32
    pos0_pf = 96
    # SWA TC Prefill vs scalar SWA decode over 32 tokens starting at pos=96
    q_s = (rng.standard_normal((M_pf, 16, 256)) * 0.5).astype(np.float16)
    k_s = (rng.standard_normal((M_pf, 8, 256)) * 0.5).astype(np.float16)
    v_s = (rng.standard_normal((M_pf, 8, 256)) * 0.5).astype(np.float16)
    qn_s = (rng.uniform(0.5, 1.5, 256)).astype(np.float32)
    kn_s = (rng.uniform(0.08, 0.2, 256)).astype(np.float32)
    d_qs  = ctx.malloc(q_s.nbytes); ctx.write_vram(d_qs, q_s.tobytes())
    d_ks  = ctx.malloc(k_s.nbytes); ctx.write_vram(d_ks, k_s.tobytes())
    d_vs  = ctx.malloc(v_s.nbytes); ctx.write_vram(d_vs, v_s.tobytes())
    d_qrs = ctx.malloc(q_s.nbytes)
    d_qns = ctx.malloc(256 * 2); ctx.write_vram(d_qns, f32_to_bf16_u16(qn_s).tobytes())
    d_kns = ctx.malloc(256 * 2); ctx.write_vram(d_kns, f32_to_bf16_u16(kn_s).tobytes())
    d_kr_s = ctx.malloc(2048 * 8 * 256 * 2)
    d_vr_s = ctx.malloc(2048 * 8 * 256 * 2)
    # Fill 0..pos0_pf-1 with valid random KV too
    k_pre = (rng.standard_normal((pos0_pf, 8, 256)) * 0.5).astype(np.float16)
    v_pre = (rng.standard_normal((pos0_pf, 8, 256)) * 0.5).astype(np.float16)
    ctx.write_vram(d_kr_s, k_pre.tobytes())
    ctx.write_vram(d_vr_s, v_pre.tobytes())
    ctx.write_vram(d_pos, struct.pack("<i", pos0_pf))
    d_o_tc = ctx.malloc(q_s.nbytes)
    d_o_sc = ctx.malloc(q_s.nbytes)
    ctx.launch(m_attn.kernels["g4_swa_qkv_norm_rope_store_f16"], (M_pf, 24, 1), (128, 1, 1), 0,
               struct.pack("<QQQQQQQQQff", d_qs, d_ks, d_vs, d_qns, d_kns, d_qrs, d_kr_s, d_vr_s, d_pos, 10000.0, 1e-6))
    ctx.launch(m_attn.kernels["g4_swa_prefill_tc_f16"], (16, M_pf // 16, 1), (128, 1, 1), 0,
               struct.pack("<QQQQQi", d_qrs, d_kr_s, d_vr_s, d_o_tc, d_pos, M_pf))
    ctx.launch(m_attn.kernels["g4_swa_attn_split_f16"], (1, 8, M_pf), (64, 1, 1), 0,
               struct.pack("<QQQQQQQi", d_qrs, d_kr_s, d_vr_s, d_o_sc, 0, 0, d_pos, 1))
    ctx.synchronize()
    o_tc = np.frombuffer(ctx.read_vram(d_o_tc, q_s.nbytes), dtype=np.float16).astype(np.float32)
    o_sc = np.frombuffer(ctx.read_vram(d_o_sc, q_s.nbytes), dtype=np.float16).astype(np.float32)
    err_swa_tc = float(np.max(np.abs(o_tc - o_sc)))

    # Full Single-Tensor K=V Q8_0 TC Prefill vs scalar Full decode over 32 tokens starting at pos=96
    q_f = (rng.standard_normal((M_pf, 16, 512)) * 0.5).astype(np.float16)
    k_f = (rng.standard_normal((M_pf, 2, 512)) * 0.5).astype(np.float16)
    qn_f = (rng.uniform(0.5, 1.5, 512)).astype(np.float32)
    kn_f = (rng.uniform(0.04, 0.1, 512)).astype(np.float32)
    d_qf  = ctx.malloc(q_f.nbytes); ctx.write_vram(d_qf, q_f.tobytes())
    d_kf  = ctx.malloc(k_f.nbytes); ctx.write_vram(d_kf, k_f.tobytes())
    d_qrf = ctx.malloc(q_f.nbytes)
    d_qnf = ctx.malloc(512 * 2); ctx.write_vram(d_qnf, f32_to_bf16_u16(qn_f).tobytes())
    d_knf = ctx.malloc(512 * 2); ctx.write_vram(d_knf, f32_to_bf16_u16(kn_f).tobytes())
    d_kvq = ctx.malloc(256 * 2 * 512)
    d_kvs = ctx.malloc(256 * 2 * 4 * 2)
    # Seed 0..pos0_pf-1 with valid Q8_0 entries
    kvq_pre = rng.integers(-120, 120, size=(pos0_pf, 2, 512), dtype=np.int8)
    kvs_pre = rng.uniform(0.005, 0.02, size=(pos0_pf, 2, 4)).astype(np.float16)
    ctx.write_vram(d_kvq, kvq_pre.tobytes())
    ctx.write_vram(d_kvs, kvs_pre.tobytes())
    d_of_tc = ctx.malloc(q_f.nbytes)
    d_of_sc = ctx.malloc(q_f.nbytes)
    ctx.launch(m_attn.kernels["g4_full_qk_norm_rope_store_q8"], (M_pf, 18, 1), (256, 1, 1), 0,
               struct.pack("<QQQQQQQff", d_qf, d_kf, d_qnf, d_qrf, d_kvq, d_kvs, d_pos, 1000000.0, 1e-6))
    ctx.launch(m_attn.kernels["g4_full_prefill_tc_q8"], (16, M_pf // 16, 1), (256, 1, 1), 0,
               struct.pack("<QQQQQQfi", d_qrf, d_kvq, d_kvs, d_knf, d_of_tc, d_pos, 1000000.0, M_pf))
    ctx.launch(m_attn.kernels["g4_full_kv_attn_q8_split"], (1, 2, M_pf), (256, 1, 1), 0,
               struct.pack("<QQQQQQQQfi", d_qrf, d_kvq, d_kvs, d_knf, d_of_sc, 0, 0, d_pos, 1000000.0, 1))
    ctx.synchronize()
    of_tc = np.frombuffer(ctx.read_vram(d_of_tc, q_f.nbytes), dtype=np.float16).astype(np.float32)
    of_sc = np.frombuffer(ctx.read_vram(d_of_sc, q_f.nbytes), dtype=np.float16).astype(np.float32)
    err_full_tc = float(np.max(np.abs(of_tc - of_sc)))
    assert err_swa_tc < 3e-3 and err_full_tc < 3e-3, f"TC Prefill mismatch: swa={err_swa_tc}, full={err_full_tc}"
    print(f"[PASS 11/12] Tensor-Core FlashAttention-2 Prefill (SWA err={err_swa_tc:.5f}, Full-Q8 err={err_full_tc:.5f})")
    passed += 1

    # --- Test 12: Fused Singleton GeLU-Down + Chained DFlash-2 Verify Accum + On-GPU d_df2_pos Advance ---
    # 12a: Singleton GeLU-Down vs M=1 Fused GeLU-Down on 4 unique experts
    sng_meta = np.zeros(260, dtype=np.int32)
    sng_meta[0] = 4
    for i in range(4):
        sng_meta[1 + i] = i
        sng_meta[129 + i] = int(t_ids[i])
    d_sng = ctx.malloc(sng_meta.nbytes); ctx.write_vram(d_sng, sng_meta.tobytes())
    d_C_sng = ctx.malloc(8 * N_e * 4)
    ctx.launch(m_mgv.kernels["g4_moe_gemv_single_gelu_down_35b_f32"], (4 * (N_e // 128), 1, 1), (128, 1, 1),
               (K_e // 128) * 512 + 3584,
               struct.pack("<QQQQQQQQQiiiii", d_Ag, d_Au, d_B35, d_C_sng, d_sng, d_suh, d_svh, d_ws_g,
                           stride_u16, 4, K_e, 704, N_e, 1))
    ctx.synchronize()
    c_sng = np.frombuffer(ctx.read_vram(d_C_sng, 4 * N_e * 4), dtype=np.float32).reshape(4, N_e)
    e12_sng = float(np.max(np.abs(c_sng - c_fus[:4])))
    assert e12_sng < 1e-4, f"Singleton fused GeLU-down mismatch: {e12_sng}"
    # 12b: 2 chained rounds of g4_df2_verify_match_accum + g4_df2_advance_pos
    d_racc = ctx.malloc(4); d_tacc = ctx.malloc(4 + 64 * 4); d_dfp = ctx.malloc(4)
    ctx.write_vram(d_pos, struct.pack("<i", 50))
    ctx.write_vram(d_dfp, struct.pack("<i", 50))
    ctx.launch(m_ops.kernels["g4_df2_verify_match_accum"], (1, 1, 1), (1, 1, 1), 0,
               struct.pack("<QQQQQQQii", d_dr, d_vr, d_racc, d_tacc, d_tacc + 4, d_an, d_pos, 6, 1))
    ctx.launch(m_ops.kernels["g4_df2_advance_pos"], (1, 1, 1), (1, 1, 1), 0, struct.pack("<QQ", d_dfp, d_racc))
    ctx.launch(m_ops.kernels["g4_df2_verify_match_accum"], (1, 1, 1), (1, 1, 1), 0,
               struct.pack("<QQQQQQQii", d_dr, d_vr, d_racc, d_tacc, d_tacc + 4, d_an, d_pos, 6, 0))
    ctx.launch(m_ops.kernels["g4_df2_advance_pos"], (1, 1, 1), (1, 1, 1), 0, struct.pack("<QQ", d_dfp, d_racc))
    ctx.synchronize()
    arr12 = np.frombuffer(ctx.read_vram(d_tacc, 28), dtype=np.int32).tolist()
    dfp12 = struct.unpack("<i", ctx.read_vram(d_dfp, 4))[0]
    pos12 = struct.unpack("<i", ctx.read_vram(d_pos, 4))[0]
    assert arr12 == [6, 20, 30, 99, 20, 30, 99] and dfp12 == 56 and pos12 == 56, f"Chained verify bad: {arr12} {dfp12} {pos12}"
    print(f"[PASS 12/12] Fused Singleton GeLU-Down (err={e12_sng:.5f}) + Chained DFlash-2 Verify & On-GPU Pos Advance")
    passed += 1

    print(f"\nALL {passed}/12 GEMMA-4 + DFLASH-2 SM_120 NUMERICAL SMOKE TESTS PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "usb"])
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    ctx, ModCls, cc, bname = create_backend(args.backend, args.device)
    cubin_dir = resolve_cubin_dir(cc)
    print(f"Running Gemma-4 sm_120 smoke suite on backend={bname} cc={cc} cubins={cubin_dir}")
    run_suite(ctx, ModCls, cubin_dir)


if __name__ == "__main__":
    main()
