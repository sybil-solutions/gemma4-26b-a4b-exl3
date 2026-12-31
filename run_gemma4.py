#!/usr/bin/env python3
"""
run_gemma4.py - Standalone Zero-PyTorch Dual-Backend Engine for Google Gemma-4-26B-A4B-it (EXL3 3.50bpw)
                + Official oneiron-dev DFlash-2 EXL3 Drafter (154 MiB, 3.0bpw)
Works on BOTH:
  - Native Linux / WSL2 NVIDIA Blackwell GPUs (`--backend cuda`, via libcuda.so.1)
  - macOS Apple Silicon + USB4 RTX 5060 Ti 16GB (`--backend usb`, via Chestnut/tinygrad USB4)

Architecture (google/gemma-4-26B-A4B-it text_config):
  - 30 layers: 25 Sliding-Window Attention (window=1024, NQ=16, NKV=8, HD=256, FP16 spec-safe 2048 ring)
               + 5 Full Attention (L5,11,17,23,29: NQ=16, NKV=2, HD=512, GQA=8, K=V single-tensor Q8_0 up to 256K!)
  - Parallel Shared Dense MLP (5-bit, I=2112 padded 2176, GeLU-tanh) + 128E Top-8 Sparse MoE (3.5-bit, I=704 padded 768)
  - On-GPU K=6 EXL3 embed_tokens (* 53.0 BF16 embed_scale), 6-bit EXL3 lm_head (softcap 30.0)
  - Official DFlash-2 drafter (5L, H=2816, I=5632, NQ=32, NKV=8, HD=128, 3-bit EXL3, 6 target taps)
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import gpu_backend


def align256(n: int) -> int:
  return (n + 255) & ~255


def default_model_dir() -> Path:
  env = os.environ.get("GEMMA4_MODEL_DIR")
  if env:
    return Path(env).expanduser()
  for p in (
    Path.home() / "models/gemma-4-26b-a4b-it-exl3-3.50bpw",
    Path("/mnt/llm_models/gemma-4-26b-a4b-it-exl3-3.50bpw"),
  ):
    if p.exists():
      return p
  return Path.home() / "models/gemma-4-26b-a4b-it-exl3-3.50bpw"


def default_dflash_dir() -> Path:
  env = os.environ.get("GEMMA4_DFLASH_DIR")
  if env:
    return Path(env).expanduser()
  for p in (
    Path.home() / "models/gemma-4-26b-a4b-it-dflash2-exl3",
    Path("/mnt/llm_models/gemma-4-26b-a4b-it-dflash2-exl3"),
  ):
    if p.exists():
      return p
  return Path.home() / "models/gemma-4-26b-a4b-it-dflash2-exl3"


def exl3_smem_bytes(tn: int, bits: int, half_k: bool = False, stages: int = 0) -> int:
  if stages <= 0:
    stages = 3 if (bits <= 5 or half_k) else 2
  tile_u16 = 16 * bits + (8 if half_k else 0)
  sh_a = 2 * 16 * 128 * 2
  sh_b = stages * 4 * (tn // 16) * tile_u16 * 2
  epi = 16 * tn * 4
  return max(sh_a + sh_b, epi)


def exl3_prehad_m128_smem_bytes(bits: int) -> int:
  sh_a = 3 * 128 * 8 * 16
  sh_b = 3 * 4 * 8 * (16 * bits) * 2
  return max(sh_a + sh_b, 16 * 128 * 4)


def exl3_prehad_m64_smem_bytes(bits: int) -> int:
  sh_a = 3 * 64 * 8 * 16
  sh_b = 3 * 4 * 8 * (16 * bits) * 2
  return max(sh_a + sh_b, 16 * 128 * 4)


def exl3_prehad_m16_smem_bytes(tn: int, bits: int) -> int:
  sh_a = 3 * 16 * 8 * 16
  sh_b = 3 * 4 * (tn // 16) * (16 * bits) * 2
  return max(sh_a + sh_b, 16 * tn * 4)


class SafetensorsDir:
  def __init__(self, model_dir: Path):
    self.dir = Path(model_dir)
    self.files: dict[str, tuple] = {}
    self.index: dict[str, tuple] = {}
    idx_p = self.dir / "model.safetensors.index.json"
    if idx_p.exists():
      shards = sorted(set(json.loads(idx_p.read_text())["weight_map"].values()))
    else:
      shards = sorted(p.name for p in self.dir.glob("*.safetensors"))
    for sn in shards:
      f = open(self.dir / sn, "rb")
      mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
      hlen = struct.unpack("<Q", mm[:8])[0]
      hdr = json.loads(mm[8:8 + hlen])
      base = 8 + hlen
      self.files[sn] = (f, mm, base)
      for k, v in hdr.items():
        if k == "__metadata__":
          continue
        s0, s1 = v["data_offsets"]
        self.index[k] = (sn, v["dtype"], v["shape"], base + s0, base + s1)

  def has(self, key: str) -> bool:
    return key in self.index

  def info(self, key: str):
    return self.index[key]

  def read_raw(self, key: str) -> bytes:
    sn, _, _, o0, o1 = self.index[key]
    _, mm, _ = self.files[sn]
    return mm[o0:o1]

  def read_into(self, key: str, dst: memoryview):
    sn, _, _, o0, o1 = self.index[key]
    _, mm, _ = self.files[sn]
    dst[:o1 - o0] = mm[o0:o1]

  def read_f32(self, key: str) -> np.ndarray:
    sn, dt, sh, o0, o1 = self.index[key]
    _, mm, _ = self.files[sn]
    raw = mm[o0:o1]
    if dt == "BF16":
      u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
      return u.view(np.float32).reshape(sh)
    if dt == "F16":
      return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(sh)
    if dt == "F32":
      return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
    raise ValueError(f"Unsupported dtype {dt} for {key}")

  def close(self):
    for f, mm, _ in self.files.values():
      mm.close()
      f.close()
    self.files.clear()


# ---------------------------------------------------------------------------
# Gemma-4-26B-A4B + Official DFlash-2 Standalone Dual-Backend Engine
# ---------------------------------------------------------------------------
class Gemma4Engine:
  def __init__(
    self,
    model_dir: Path | str | None = None,
    dflash_dir: Path | str | None = None,
    max_ctx: int = 262144,
    prefill_chunk: int = 128,
    spec_mode: str = "dflash2",
    df2_block: int = 6,
    df2_tap_mode: int = 2,
    df2_chain: int = 3,
    chain_steps: int = 8,
    swa_splits: int = 4,
    full_splits: int = 8,
    backend: str = "auto",
    device_id: int = 0,
    verbose: bool = True,
  ):
    t0 = time.perf_counter()
    self.model_dir = Path(model_dir) if model_dir else default_model_dir()
    self.cfg = json.loads((self.model_dir / "config.json").read_text())
    self.tcfg = self.cfg["text_config"]

    self.NL          = int(self.tcfg["num_hidden_layers"])         # 30
    self.H           = int(self.tcfg["hidden_size"])               # 2816
    self.V           = int(self.tcfg["vocab_size"])                # 262144
    self.NQ          = int(self.tcfg["num_attention_heads"])       # 16
    self.NKV_SWA     = int(self.tcfg["num_key_value_heads"])       # 8
    self.HD_SWA      = int(self.tcfg["head_dim"])                  # 256
    self.SWA_WIN     = int(self.tcfg["sliding_window"])            # 1024
    self.SWA_RING    = 2048                                        # spec-safe power-of-2 ring >= 1024+B!
    self.NKV_FULL    = int(self.tcfg["num_global_key_value_heads"])# 2
    self.HD_FULL     = int(self.tcfg["global_head_dim"])           # 512
    self.I_MLP_ACT   = int(self.tcfg["intermediate_size"])         # 2112
    self.I_MLP_PAD   = 2176
    self.E           = int(self.tcfg["num_experts"])               # 128
    self.TOP_K       = int(self.tcfg["top_k_experts"])             # 8
    self.I_MOE_ACT   = int(self.tcfg["moe_intermediate_size"])     # 704
    self.I_MOE_PAD   = 768
    self.RMS_EPS     = float(self.tcfg.get("rms_norm_eps", 1e-6))
    self.SOFTCAP     = float(self.tcfg.get("final_logit_softcapping", 30.0))
    self.ROPE_SWA    = float(self.tcfg["rope_parameters"]["sliding_attention"]["rope_theta"])  # 10000.0
    self.ROPE_FULL   = float(self.tcfg["rope_parameters"]["full_attention"]["rope_theta"])     # 1000000.0
    # Exact float(bf16(sqrt(2816))) == 53.0
    u_sc = np.array([math.sqrt(self.H)], dtype=np.float32).view(np.uint32)[0]
    bf_sc = ((int(u_sc) + 0x7fff + ((int(u_sc) >> 16) & 1)) >> 16)
    self.EMBED_SCALE = float(np.array([bf_sc << 16], dtype=np.uint32).view(np.float32)[0])

    self.layer_types = list(self.tcfg["layer_types"])
    self.full_layers = [l for l, t in enumerate(self.layer_types) if t == "full_attention"]
    self.swa_layers  = [l for l, t in enumerate(self.layer_types) if t == "sliding_attention"]
    self.full_idx    = {l: i for i, l in enumerate(self.full_layers)}
    self.swa_idx     = {l: i for i, l in enumerate(self.swa_layers)}
    self.N_FULL      = len(self.full_layers)  # 5
    self.N_SWA       = len(self.swa_layers)   # 25

    self.max_ctx       = min(int(max_ctx), int(self.tcfg.get("max_position_embeddings", 262144)))
    self.prefill_chunk = int(prefill_chunk)
    assert self.prefill_chunk in (64, 128), "prefill_chunk must be 64 or 128"
    self.swa_splits    = int(swa_splits)
    self.full_splits   = int(full_splits)
    self.chain_steps   = max(1, min(8, int(chain_steps)))
    self.verbose       = verbose

    # DFlash-2 config
    self.dflash_dir = Path(dflash_dir) if dflash_dir else default_dflash_dir()
    self.spec_mode  = spec_mode.lower()  # "dflash2", "chain", "off"
    self.has_df2    = (self.spec_mode == "dflash2") and (self.dflash_dir / "model.safetensors").exists()
    if self.spec_mode == "dflash2" and not self.has_df2:
      if verbose:
        print(f"[Gemma-4-26B-A4B] DFlash-2 dir not found at {self.dflash_dir}; falling back to chain", flush=True)
      self.spec_mode = "chain"

    self.DF2_NL = 5
    self.DF2_I  = 5632
    self.DF2_NQ = 32
    self.DF2_NKV = 8
    self.DF2_HD = 128
    self.DF2_THETA = 1000000.0
    self.DF2_MASK_ID = 4
    self.DF2_SWA = 2048
    self.DF2_FULL_RING = 4096
    self.DF2_TAPS = {1: 0, 6: 1, 11: 2, 17: 3, 22: 4, 27: 5}
    self.DF2_N_TAPS = 6
    self.DF2_LAYER_TYPES = ["sliding_attention"] * 4 + ["full_attention"]
    if self.has_df2 and (self.dflash_dir / "config.json").exists():
      dc = json.loads((self.dflash_dir / "config.json").read_text())
      dsub = dc.get("dflash_config", {})
      self.DF2_MASK_ID = int(dsub.get("mask_token_id", 4))
      tids = dsub.get("target_layer_ids", [1, 6, 11, 17, 22, 27])
      shift = int(dsub.get("tap_shift", 0))
      self.DF2_TAPS = {int(lid) + shift: idx for idx, lid in enumerate(tids)}
      self.DF2_N_TAPS = len(tids)
      self.DF2_LAYER_TYPES = list(dc.get("layer_types", self.DF2_LAYER_TYPES))
    self.df2_block    = max(2, min(16, int(df2_block)))
    self.df2_tap_mode = int(df2_tap_mode)  # 1 = before layer_scalar, 2 = after layer_scalar (highest al!)
    self.df2_chain    = max(1, min(4, int(df2_chain)))

    # Tunable kernel parameters (empirically tuned on RTX 5060 Ti 16GB!)
    self.use_gemv          = True
    self.use_gemv_lmhead   = False
    self.use_fused_multi   = True
    self.use_fused_gelu_dn = True
    self.moe_hybrid_verify = True
    self.moe_m1_ks_gu      = 3
    self.moe_m1_ks_dn      = 1
    self.moe_sng_ks_gu     = 2
    self.moe_sng_ks_dn     = 1
    self.moe_mma_ks_gu     = 1
    self.moe_mma_ks_dn     = 1
    self.moe_mma_dn_tn     = 256

    # Tokenizer & EOS ids
    _tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
    self.tok = _tok.compile() if hasattr(_tok, "compile") else _tok
    eos_cfg = self.cfg.get("eos_token_id", [1, 106])
    self.eos_ids = set(int(x) for x in (eos_cfg if isinstance(eos_cfg, list) else [eos_cfg]))
    self.eos_ids.update({1, 106})
    self.bos_id = int(self.tcfg.get("bos_token_id", 2))

    # Open GPU backend
    self.ctx, self.ModCls, self.cc, self.backend_name = gpu_backend.create_backend(
      backend=backend, device_id=device_id
    )
    self.cubin_dir = gpu_backend.resolve_cubin_dir(self.cc)
    self._load_kernels()

    self.vram_target = 0
    self.vram_df2 = 0
    self.vram_kv = 0
    self.vram_scratch = 0
    self._alloc_list: list[int] = []
    self._load_target_weights()
    self._load_df2_weights()
    self._alloc_kv_and_scratch()

    self.graphs: dict = {}
    self.cur_pos = 0
    self.df2_ctx_len = 0
    self.reset_state()

    dt = time.perf_counter() - t0
    tot = (self.vram_target + self.vram_df2 + self.vram_kv + self.vram_scratch) / 1073741824
    if self.verbose:
      print(
        f"[Gemma-4-26B-A4B] Ready in {dt:.1f}s | VRAM {tot:.3f} GiB "
        f"(target {self.vram_target/1073741824:.3f} + df2 {self.vram_df2/1073741824:.3f} + "
        f"{self.max_ctx//1024}K Q8-K=V+SWA {self.vram_kv/1073741824:.3f} + "
        f"scratch {self.vram_scratch/1048576:.1f} MiB) | spec={self.spec_mode} "
        f"(B={self.df2_block}, tap_mode={self.df2_tap_mode}, taps={sorted(self.DF2_TAPS)})",
        flush=True,
      )

  # --------------------------------------------------------------------------
  # Kernel Loading
  # --------------------------------------------------------------------------
  def _load_kernels(self):
    ModCls, d = self.ModCls, self.cubin_dir
    m_ops  = ModCls(self.ctx, (d / "gemma4_ops_sm120.cubin").read_bytes())
    m_attn = ModCls(self.ctx, (d / "gemma4_attn_sm120.cubin").read_bytes())
    m_mgv  = ModCls(self.ctx, (d / "qwen36_moe_gemv_sm120.cubin").read_bytes())
    m_mgg  = ModCls(self.ctx, (d / "qwen36_moe_grouped_sm120.cubin").read_bytes())
    m_sk   = ModCls(self.ctx, (d / "exl3_splitk_sm120.cubin").read_bytes())
    m_gemv = ModCls(self.ctx, (d / "exl3_gemv_fp32_sm120.cubin").read_bytes())
    self._mods = (m_ops, m_attn, m_mgv, m_mgg, m_sk, m_gemv)

    ko = m_ops.kernels
    self.k_embed_k6        = ko["g4_embed_k6_f32"]
    self.k_rmsnorm         = ko["g4_rmsnorm_f32_to_f16"]
    self.k_rmsnorm_f16     = ko["g4_rmsnorm_f16_to_f16"]
    self.k_add_f32         = ko["g4_add_f32"]
    self.k_post_attn_norms = ko["g4_post_attn_and_pre_ffn_norms"]
    self.k_router          = ko["g4_router_128_top8"]
    self.k_router_m1       = ko["g4_router_128_top8_m1"]
    self.k_gelu_mul        = ko["g4_gelu_tanh_mul_f16"]
    self.k_silu_mul        = ko["g4_silu_mul_f16"]
    self.k_ffn_combine     = ko["g4_ffn_combine_scalar_f32"]
    self.k_argmax          = ko["g4_argmax_f32"]
    self.k_sample_top64    = ko["g4_sample_top64_softcap_f32"]
    self.k_inc_pos_rec     = ko["g4_inc_pos_record"]
    self.k_df2_verify      = ko["g4_df2_verify_match"]
    self.k_df2_verify_acc  = ko["g4_df2_verify_match_accum"]
    self.k_df2_adv_pos     = ko["g4_df2_advance_pos"]
    self.k_df2_ctx_kv      = ko["g4_df2_ctx_kv_store_f16"]
    self.k_df2_qk_rope     = ko["g4_df2_qk_norm_rope_f16"]
    self.k_df2_pack_blk    = ko["g4_df2_pack_draft_block"]

    ka = m_attn.kernels
    self.k_swa_qkv_store   = ka["g4_swa_qkv_norm_rope_store_f16"]
    self.k_swa_attn        = ka["g4_swa_attn_split_f16"]
    self.k_swa_prefill_tc  = ka["g4_swa_prefill_tc_f16"]
    self.k_full_qk_store   = ka["g4_full_qk_norm_rope_store_q8"]
    self.k_full_attn       = ka["g4_full_kv_attn_q8_split"]
    self.k_full_prefill_tc = ka["g4_full_prefill_tc_q8"]
    self.k_attn_reduce     = ka["g4_attn_split_reduce_f16"]
    self.k_df2_attn        = ka["g4_df2_attn_f16"]

    self.k_had128          = m_mgg.kernels["q36_had128_suh_f16"]
    self.k_had128_multi    = m_mgg.kernels["q36_had128_suh_multi_f16"]
    self.k_moe_grp_all     = m_mgg.kernels["q36_moe_group_slots_256"]
    self.k_moe_grp_split   = m_mgv.kernels["q36_moe_group_slots_256_split"]
    self.k_moe_m1_geludn   = m_mgv.kernels["g4_moe_gemv_m1_gelu_down_35b_f32"]
    self.k_moe_sng_geludn  = m_mgv.kernels["g4_moe_gemv_single_gelu_down_35b_f32"]

    self.moe_gemv_m1, self.moe_gemv_sng = {}, {}
    self.moe_gemv_m1_du, self.moe_gemv_sng_du = {}, {}
    pat_mm1    = re.compile(r"q36_moe_gemv_m1_kernelILi(\d+)ELb(\d+)ELb(\d+)E")
    pat_msng   = re.compile(r"q36_moe_gemv_single_kernelILi(\d+)ELb(\d+)ELb(\d+)E")
    pat_mm1_du = re.compile(r"q36_moe_gemv_m1_gu_dual_kernelILi(\d+)ELb(\d+)ELb(\d+)E")
    pat_sng_du = re.compile(r"q36_moe_gemv_single_gu_dual_kernelILi(\d+)ELb(\d+)ELb(\d+)E")
    for nm, k in m_mgv.kernels.items():
      for pat, dst in (
        (pat_mm1, self.moe_gemv_m1), (pat_msng, self.moe_gemv_sng),
        (pat_mm1_du, self.moe_gemv_m1_du), (pat_sng_du, self.moe_gemv_sng_du),
      ):
        m = pat.search(nm)
        if m:
          dst[(int(m.group(1)), bool(int(m.group(2))), bool(int(m.group(3))))] = k

    self.moe_grouped, self.moe_grouped_du = {}, {}
    self.exl3_pm128, self.exl3_pm64, self.exl3_pm16, self.exl3_pm16_multi, self.exl3_m16 = {}, {}, {}, {}, {}
    pat_mg   = re.compile(r"qwen4_moe_grouped_splitk_kernelILi(\d+)ELb(\d+)ELb(\d+)ELi2ELi(\d+)E")
    pat_mgdu = re.compile(r"q36_moe_grouped_gu_dual_kernelILi(\d+)ELb(\d+)ELb0ELi2ELi(\d+)E")
    pat_p128 = re.compile(r"q36_dense_prehad_m128_kernelILi(\d+)ELb0ELb(\d+)E")
    pat_p64  = re.compile(r"q36_dense_prehad_m64_2cta_kernelILi(\d+)ELb0ELb(\d+)E")
    pat_p16  = re.compile(r"q36_dense_prehad_m16_splitk_kernelILi(\d+)ELb0ELb(\d+)ELi2ELi(\d+)E")
    pat_pmul = re.compile(r"q36_dense_prehad_m16_multi_kernelILi(\d+)ELb(\d+)E")
    pat_m16  = re.compile(r"qwen4_dense_mtile_splitk_kernelILi(\d+)ELb0ELb(\d+)E")
    for nm, k in m_mgg.kernels.items():
      m = pat_mg.search(nm)
      if m: self.moe_grouped[(int(m.group(1)), bool(int(m.group(2))), bool(int(m.group(3))), int(m.group(4)))] = k
      m = pat_mgdu.search(nm)
      if m: self.moe_grouped_du[(int(m.group(1)), bool(int(m.group(2))), int(m.group(3)))] = k
      m = pat_p128.search(nm)
      if m: self.exl3_pm128[(int(m.group(1)), bool(int(m.group(2))))] = k
      m = pat_p64.search(nm)
      if m: self.exl3_pm64[(int(m.group(1)), bool(int(m.group(2))))] = k
      m = pat_p16.search(nm)
      if m: self.exl3_pm16[(int(m.group(1)), bool(int(m.group(2))), int(m.group(3)))] = k
      m = pat_pmul.search(nm)
      if m: self.exl3_pm16_multi[(int(m.group(1)), bool(int(m.group(2))))] = k
      m = pat_m16.search(nm)
      if m: self.exl3_m16[(int(m.group(1)), bool(int(m.group(2))))] = k

    self.exl3_sk = {}
    pat_sk = re.compile(r"exl3_gemm_splitk_kernelILi(\d+)ELb(\d+)ELb(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E")
    for nm, k in m_sk.kernels.items():
      m = pat_sk.search(nm)
      if m:
        self.exl3_sk[(int(m.group(1)), bool(int(m.group(2))), bool(int(m.group(3))), int(m.group(5)), int(m.group(8)))] = k

    self.exl3_gemv = {}
    pat_g1 = re.compile(r"exl3_gemv_fp32_kernelILi(\d+)ELb(\d+)E")
    pat_gm = re.compile(r"exl3_gemv_fp32_kernel_mILi(\d+)ELi(\d+)ELb(\d+)E")
    for nm, k in m_gemv.kernels.items():
      m = pat_g1.search(nm)
      if m: self.exl3_gemv[(int(m.group(1)), 1, bool(int(m.group(2))))] = k
      m = pat_gm.search(nm)
      if m: self.exl3_gemv[(int(m.group(1)), int(m.group(2)), bool(int(m.group(3))))] = k

  # --------------------------------------------------------------------------
  # Target Weight Loader (12.515 GiB text-only, batched small-tensor arena for fast USB4 load!)
  # --------------------------------------------------------------------------
  def _alloc_upload(self, raw: bytes | memoryview, bucket: str = "target") -> int:
    nb = len(raw)
    va = self.ctx.malloc(align256(nb))
    self._alloc_list.append(va)
    if bucket == "target":
      self.vram_target += align256(nb)
    elif bucket == "df2":
      self.vram_df2 += align256(nb)
    self.ctx.write_vram(va, raw, ordered=False)
    return va

  def _load_target_weights(self):
    st = SafetensorsDir(self.model_dir)
    # Batch ALL small tensors (<= 2 MiB: norms, suh, svh, router) into 12 MiB chunks that pack cleanly
    # into the 14 MiB slack of tgcu's 256 MiB slabs after 2x 121 MiB MoE stacks -> ZERO fragmentation!
    cur_buf = bytearray()
    cur_refs: list[tuple] = []
    ARENA_MAX = 12 * 1024 * 1024

    def flush_arena():
      nonlocal cur_buf, cur_refs
      if not cur_buf:
        return
      va = self._alloc_upload(memoryview(cur_buf), "target")
      for container, key, off in cur_refs:
        container[key] = va + off
      cur_buf = bytearray()
      cur_refs = []

    def stage_small(raw: bytes, container, key):
      nonlocal cur_buf, cur_refs
      nb = align256(len(raw))
      if len(cur_buf) + nb > ARENA_MAX:
        flush_arena()
      off = len(cur_buf)
      cur_buf.extend(raw)
      if nb > len(raw):
        cur_buf.extend(b"\x00" * (nb - len(raw)))
      cur_refs.append((container, key, off))

    def load_exl3_batched(prefix: str):
      _, _, sh_tr, _, _ = st.info(f"{prefix}.trellis")
      K = sh_tr[0] * 16
      N = sh_tr[1] * 16
      bits = sh_tr[2] // 16
      half_k = (sh_tr[2] % 16) == 8
      slot = [0, 0, 0, K, N, bits, half_k]
      tr_raw = st.read_raw(f"{prefix}.trellis")
      if len(tr_raw) <= 2 * 1024 * 1024:
        stage_small(tr_raw, slot, 0)
      else:
        slot[0] = self._alloc_upload(tr_raw, "target")
      stage_small(st.read_raw(f"{prefix}.suh"), slot, 1)
      stage_small(st.read_raw(f"{prefix}.svh"), slot, 2)
      return slot

    # 1. On-GPU K=6 EXL3 embed_tokens (pre-multiply signs by EMBED_SCALE / 16.0f!)
    self.d_emb_trellis = self._alloc_upload(st.read_raw("model.language_model.embed_tokens.trellis"), "target")
    signs_f32 = st.read_f32("model.language_model.embed_tokens.signs") * np.float32(self.EMBED_SCALE / 16.0)
    top_refs = [0, 0]
    stage_small(signs_f32.astype(np.float32).tobytes(), top_refs, 0)
    stage_small(st.read_raw("model.language_model.norm.weight"), top_refs, 1)

    # 2. Final 6-bit lm_head
    w_lmh_slot = load_exl3_batched("lm_head")

    # 3. Reusable host staging buffer for 128 experts per projection (121.0 MiB)
    max_tr_b = self.E * (self.H // 16) * (self.I_MOE_PAD // 16) * 56 * 2
    stage_tr = bytearray(max_tr_b)
    stage_su = bytearray(self.E * self.H * 2)
    stage_sv = bytearray(self.E * self.H * 2)
    mv_tr, mv_su, mv_sv = memoryview(stage_tr), memoryview(stage_su), memoryview(stage_sv)

    def load_moe_stack(lp: str, proj: str):
      k0 = f"{lp}.experts.0.{proj}.trellis"
      _, _, sh, o0, o1 = st.info(k0)
      K = sh[0] * 16
      N = sh[1] * 16
      bits = sh[2] // 16
      half_k = (sh[2] % 16) == 8
      tr_one = o1 - o0
      su_one = K * 2
      sv_one = N * 2
      for e in range(self.E):
        ep = f"{lp}.experts.{e}.{proj}"
        st.read_into(f"{ep}.trellis", mv_tr[e * tr_one:(e + 1) * tr_one])
        st.read_into(f"{ep}.suh",     mv_su[e * su_one:(e + 1) * su_one])
        st.read_into(f"{ep}.svh",     mv_sv[e * sv_one:(e + 1) * sv_one])
      va_tr = self._alloc_upload(mv_tr[:self.E * tr_one], "target")
      slot = [va_tr, 0, 0, K, N, bits, half_k, tr_one // 2]
      stage_small(bytes(mv_su[:self.E * su_one]), slot, 1)
      stage_small(bytes(mv_sv[:self.E * sv_one]), slot, 2)
      return slot

    self.layers = []
    for l in range(self.NL):
      lp = f"model.language_model.layers.{l}"
      is_full = (self.layer_types[l] == "full_attention")
      ld: dict = {
        "is_full":       is_full,
        "layer_scalar":  float(st.read_f32(f"{lp}.layer_scalar").reshape(-1)[0]),
        "q_proj":        load_exl3_batched(f"{lp}.self_attn.q_proj"),
        "k_proj":        load_exl3_batched(f"{lp}.self_attn.k_proj"),
        "o_proj":        load_exl3_batched(f"{lp}.self_attn.o_proj"),
        "mlp_gate":      load_exl3_batched(f"{lp}.mlp.gate_proj"),
        "mlp_up":        load_exl3_batched(f"{lp}.mlp.up_proj"),
        "mlp_down":      load_exl3_batched(f"{lp}.mlp.down_proj"),
        "moe_gate":      load_moe_stack(lp, "gate_proj"),
        "moe_up":        load_moe_stack(lp, "up_proj"),
        "moe_down":      load_moe_stack(lp, "down_proj"),
      }
      for kname, skey in (
        ("in_ln",         f"{lp}.input_layernorm.weight"),
        ("post_attn_ln",  f"{lp}.post_attention_layernorm.weight"),
        ("pre_ffn_ln",    f"{lp}.pre_feedforward_layernorm.weight"),
        ("post_ffn_ln1",  f"{lp}.post_feedforward_layernorm_1.weight"),
        ("pre_ffn_ln2",   f"{lp}.pre_feedforward_layernorm_2.weight"),
        ("post_ffn_ln2",  f"{lp}.post_feedforward_layernorm_2.weight"),
        ("post_ffn_ln",   f"{lp}.post_feedforward_layernorm.weight"),
        ("q_norm",        f"{lp}.self_attn.q_norm.weight"),
        ("k_norm",        f"{lp}.self_attn.k_norm.weight"),
        ("router_proj",   f"{lp}.router.proj.weight"),
        ("router_scale",  f"{lp}.router.scale"),
        ("per_exp_scale", f"{lp}.router.per_expert_scale"),
      ):
        stage_small(st.read_raw(skey), ld, kname)
      if not is_full:
        ld["v_proj"] = load_exl3_batched(f"{lp}.self_attn.v_proj")
      self.layers.append(ld)

    flush_arena()
    self.d_emb_signs = top_refs[0]
    self.d_norm = top_refs[1]
    self.w_lm_head = tuple(w_lmh_slot)
    for ld in self.layers:
      for k in ("q_proj", "k_proj", "v_proj", "o_proj", "mlp_gate", "mlp_up", "mlp_down", "moe_gate", "moe_up", "moe_down"):
        if k in ld:
          ld[k] = tuple(ld[k])

    self.ctx.synchronize()
    st.close()

  # --------------------------------------------------------------------------
  # Official DFlash-2 Loader (154 MiB, pure 3-bit EXL3, single-upload arena!)
  # --------------------------------------------------------------------------
  def _load_df2_weights(self):
    if not self.has_df2:
      self.df2 = None
      return
    st = SafetensorsDir(self.dflash_dir)
    buf = bytearray()
    refs: list[tuple] = []

    def stage(raw: bytes, container, key):
      nb = align256(len(raw))
      off = len(buf)
      buf.extend(raw)
      if nb > len(raw):
        buf.extend(b"\x00" * (nb - len(raw)))
      refs.append((container, key, off))

    def load_p(prefix: str):
      _, _, sh_tr, _, _ = st.info(f"{prefix}.trellis")
      K, N = sh_tr[0] * 16, sh_tr[1] * 16
      bits, half_k = sh_tr[2] // 16, (sh_tr[2] % 16) == 8
      slot = [0, 0, 0, K, N, bits, half_k]
      stage(st.read_raw(f"{prefix}.trellis"), slot, 0)
      stage(st.read_raw(f"{prefix}.suh"), slot, 1)
      stage(st.read_raw(f"{prefix}.svh"), slot, 2)
      return slot

    self.df2 = {"fc": load_p("fc"), "layers": []}
    stage(st.read_raw("hidden_norm.weight"), self.df2, "hidden_norm")
    stage(st.read_raw("norm.weight"), self.df2, "norm")
    for l in range(self.DF2_NL):
      lp = f"layers.{l}"
      is_swa = (self.DF2_LAYER_TYPES[l] == "sliding_attention")
      dl = {
        "is_swa":    is_swa,
        "ring_cap":  self.DF2_SWA if is_swa else self.DF2_FULL_RING,
        "swa_win":   self.DF2_SWA if is_swa else 0,
        "is_causal": 1 if is_swa else 0,
        "q_proj":    load_p(f"{lp}.self_attn.q_proj"),
        "k_proj":    load_p(f"{lp}.self_attn.k_proj"),
        "v_proj":    load_p(f"{lp}.self_attn.v_proj"),
        "o_proj":    load_p(f"{lp}.self_attn.o_proj"),
        "gate":      load_p(f"{lp}.mlp.gate_proj"),
        "up":        load_p(f"{lp}.mlp.up_proj"),
        "down":      load_p(f"{lp}.mlp.down_proj"),
      }
      for kn, sk in (
        ("in_ln",  f"{lp}.input_layernorm.weight"),
        ("pa_ln",  f"{lp}.post_attention_layernorm.weight"),
        ("q_norm", f"{lp}.self_attn.q_norm.weight"),
        ("k_norm", f"{lp}.self_attn.k_norm.weight"),
      ):
        stage(st.read_raw(sk), dl, kn)
      self.df2["layers"].append(dl)

    va = self._alloc_upload(memoryview(buf), "df2")
    for container, key, off in refs:
      container[key] = va + off
    self.df2["fc"] = tuple(self.df2["fc"])
    for dl in self.df2["layers"]:
      for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate", "up", "down"):
        dl[k] = tuple(dl[k])
    self.ctx.synchronize()
    st.close()

  # --------------------------------------------------------------------------
  # KV Caches (25x SWA FP16 2048-ring + 5x Full Single-Tensor K=V Q8_0 256K + DFlash-2 Ring)
  # --------------------------------------------------------------------------
  def _alloc_kv_and_scratch(self):
    def alloc_kv(nb: int) -> int:
      va = self.ctx.malloc(align256(nb))
      self._alloc_list.append(va)
      self.vram_kv += align256(nb)
      return va

    # 25 Sliding-Window layers (spec-safe 2048 FP16 ring: 25 * 2 * 2048 * 8 * 256 * 2 = 400 MiB)
    swa_one = self.SWA_RING * self.NKV_SWA * self.HD_SWA * 2
    self.swa_kv = [{"k": alloc_kv(swa_one), "v": alloc_kv(swa_one)} for _ in range(self.N_SWA)]

    # 5 Full-Attention layers (Single-Tensor K=V Q8_0: 5 * max_ctx * 2 * (512 + 4*2) = 1.270 GiB @ 256K!)
    full_q = self.max_ctx * self.NKV_FULL * self.HD_FULL
    full_s = self.max_ctx * self.NKV_FULL * 4 * 2
    self.full_kv = [{"q": alloc_kv(full_q), "s": alloc_kv(full_s)} for _ in range(self.N_FULL)]

    # DFlash-2 KV rings (4x 2048 + 1x 4096 FP16 = 48 MiB)
    self.df2_kv = []
    if self.has_df2:
      for l in range(self.DF2_NL):
        rc = self.df2["layers"][l]["ring_cap"]
        nb = rc * self.DF2_NKV * self.DF2_HD * 2
        self.df2_kv.append({"k": alloc_kv(nb), "v": alloc_kv(nb)})

    # Scratch pool
    M = max(self.prefill_chunk, 128)
    s_tot, s_off = 0, {}
    def res(name: str, nb: int):
      nonlocal s_tot
      s_off[name] = s_tot
      s_tot += align256(nb)

    res("resid",      M * self.H * 4)
    res("x_norm",     M * self.H * 2)
    res("x_mlp",      M * self.H * 2)
    res("x_moe",      M * self.H * 2)
    res("x_router",   M * self.H * 2)
    res("y_attn",     M * self.H * 4)
    res("mlp_g",      M * self.I_MLP_PAD * 2)
    res("mlp_u",      M * self.I_MLP_PAD * 2)
    res("mlp_m",      M * self.I_MLP_PAD * 2)
    res("mlp_out",    M * self.H * 4)
    res("attn_q",     M * self.NQ * self.HD_FULL * 2)      # max(4096, 8192)
    res("attn_qr",    M * self.NQ * self.HD_FULL * 2)
    res("attn_k",     M * self.NKV_SWA * self.HD_SWA * 2)  # max(2048, 1024)
    res("attn_v",     M * self.NKV_SWA * self.HD_SWA * 2)
    res("attn_o",     M * self.NQ * self.HD_FULL * 2)
    max_sp_rows = max(16 * max(self.swa_splits, self.full_splits), 32)
    res("attn_po",    max_sp_rows * self.NQ * self.HD_FULL * 4)
    res("attn_pml",   max_sp_rows * self.NQ * 2 * 4)

    res("top_ids",    M * self.TOP_K * 4)
    res("top_w",      M * self.TOP_K * 4)
    res("router_tmp", 132 * 4)
    res("moe_g",      M * self.TOP_K * self.I_MOE_PAD * 2)
    res("moe_u",      M * self.TOP_K * self.I_MOE_PAD * 2)
    res("moe_m",      M * self.TOP_K * self.I_MOE_PAD * 2)
    res("moe_out",    M * self.TOP_K * self.H * 4)
    res("grp_meta",   8192)
    res("sng_meta",   2048)

    res("x_had",      M * max(self.NQ * self.HD_FULL, self.DF2_N_TAPS * self.H) * 2)
    res("x_had_1",    16 * (self.NQ * self.HD_FULL) * 2)
    res("x_had_2",    16 * (self.NQ * self.HD_FULL) * 2)
    res("locks",      32 * 1024 * 1024)
    res("gemv_ws",    16 * 1024 * 1024)

    res("logits",     16 * self.V * 4)
    res("tok_ids",    M * 4)
    res("ver_ids",    16 * 4)
    res("d_n_acc",    4 + 64 * 4) # [0]=total_acc, [1..64]=out_hist (supports up to 4 chained rounds of B=16!)
    res("d_round_acc",4)
    res("d_pos",      4)
    res("d_tok",      4)
    res("d_df2_pos",  4)
    res("samp_cfg",   20)

    # DFlash-2 scratch
    res("df2_taps",   M * self.DF2_N_TAPS * self.H * 2)
    res("df2_ctx_h",  M * self.H * 2)
    res("df2_res",    16 * self.H * 4)
    res("df2_x",      16 * self.H * 2)
    res("df2_q",      16 * self.DF2_NQ * self.DF2_HD * 2)
    res("df2_k",      M * self.DF2_NKV * self.DF2_HD * 2)
    res("df2_v",      M * self.DF2_NKV * self.DF2_HD * 2)
    res("df2_o",      16 * self.DF2_NQ * self.DF2_HD * 2)
    res("df2_y",      16 * self.H * 4)
    res("df2_g",      16 * self.DF2_I * 2)
    res("df2_u",      16 * self.DF2_I * 2)
    res("df2_m",      16 * self.DF2_I * 2)
    res("df2_tail",   16 * 4)
    res("df2_blk",    16 * 4)

    self.vram_scratch = s_tot
    self.d_scratch = self.ctx.malloc(s_tot)
    self._alloc_list.append(self.d_scratch)
    self.s = {k: self.d_scratch + o for k, o in s_off.items()}
    # Pack out_hist immediately at d_n_acc + 4 (both fit inside align256(4)=256 bytes!)
    self.s["out_hist"] = self.s["d_n_acc"] + 4

    # Zero persistent counters / locks once
    self.ctx.write_vram(self.s["locks"], bytes(512 * 1024))
    self.ctx.write_vram(self.s["gemv_ws"], bytes(8192 * 4))
    self.ctx.write_vram(self.s["router_tmp"], bytes(132 * 4))
    self.ctx.synchronize()

  def reset_state(self):
    self.cur_pos = 0
    self.df2_ctx_len = 0
    self.ctx.write_vram(self.s["d_pos"], struct.pack("<i", 0))
    self.ctx.write_vram(self.s["d_df2_pos"], struct.pack("<i", 0))
    self.ctx.synchronize()

  def invalidate_graphs(self):
    self.graphs.clear()

  # --------------------------------------------------------------------------
  # Linear Dispatchers (Dense 3/5/6/7-bit + 128E Top-8 3.5-bit MoE)
  # --------------------------------------------------------------------------
  def _exl3_dense(self, proj, d_A: int, d_C: int, M: int, fp32_out: bool, ksplit: int = 0):
    va_tr, va_su, va_sv, K, N, bits, half_k = proj

    # 1. Prefill M >= 64
    if (not half_k) and M >= 64 and (bits, fp32_out) in self.exl3_pm128:
      d_Ah = self.s["x_had"]
      self.ctx.launch(self.k_had128, (K // 128, (M + 1) // 2, 1), (32, 1, 1), 0,
                      struct.pack("<QQQii", d_A, va_su, d_Ah, M, K))
      if M >= 128 and N >= 1024:
        k = self.exl3_pm128[(bits, fp32_out)]
        smem = exl3_prehad_m128_smem_bytes(bits)
        self.ctx.launch(k, ((N // 128) * ((M + 127) // 128), 1, 1), (256, 1, 1), smem,
                        struct.pack("<QQQiii4xQ", d_Ah, va_tr, d_C, M, K, N, va_sv))
      else:
        k = self.exl3_pm64[(bits, fp32_out)]
        smem = exl3_prehad_m64_smem_bytes(bits)
        self.ctx.launch(k, ((N // 128) * ((M + 63) // 64), 1, 1), (256, 1, 1), smem,
                        struct.pack("<QQQiii4xQ", d_Ah, va_tr, d_C, M, K, N, va_sv))
      return

    # 2. Mid-batch M > 16
    if (not half_k) and M > 16 and (bits, fp32_out) in self.exl3_m16:
      k = self.exl3_m16[(bits, fp32_out)]
      smem = exl3_smem_bytes(128, bits)
      self.ctx.launch(k, ((N // 128) * ((M + 15) // 16), 1, 1), (128, 1, 1), smem,
                      struct.pack("<QQQiii4xQQQ", d_A, va_tr, d_C, M, K, N, self.s["locks"], va_su, va_sv))
      return

    # 3. M == 1: Blackwell FP32 GEMV
    allow_m1 = (not half_k) and self.use_gemv and M == 1 and (N <= 50000 or self.use_gemv_lmhead) and ((bits, 1, fp32_out) in self.exl3_gemv)
    if allow_m1:
      kfp = self.exl3_gemv[(bits, 1, fp32_out)]
      nb128, kc = N // 128, K // 128
      if N > 50000:
        ks = 1
      elif ksplit > 0:
        ks = ksplit
      elif N >= 4096:
        ks = 4
      else:
        ks = max(1, min(kc, (72 + nb128 - 1) // max(1, nb128)))
      ks = min(ks, kc)
      extra = (256 * 4) if bits <= 4 else (4 * 4 * (2 * 8 * bits) * 4)
      while ks < kc and (((kc + ks - 1) // ks) * 128 * 4 + extra) > 46080:
        ks += 1
      mkc = (kc + ks - 1) // ks
      sm = mkc * 128 * 4 + extra
      ws_ok = (ks == 1) or ((ks * N * 4) < (15 * 1024 * 1024))
      if sm <= 48128 and ws_ok:
        self.ctx.launch(kfp, (nb128 * ks, 1, 1), (128, 1, 1), sm,
                        struct.pack("<QQQQQQQiii", d_A, va_tr, d_C, va_su, 0, va_sv, self.s["gemv_ws"], K, N, ks))
        return

    # 4. M <= 16: Pre-Hadamarded Split-K MMA
    tn = 256 if (N % 256 == 0 and N >= 4096 and (bits, fp32_out, 256) in self.exl3_pm16) else 128
    if (not half_k) and (bits, fp32_out, tn) in self.exl3_pm16:
      d_Ah = self.s["x_had"]
      self.ctx.launch(self.k_had128, (K // 128, (M + 1) // 2, 1), (32, 1, 1), 0,
                      struct.pack("<QQQii", d_A, va_su, d_Ah, M, K))
      k = self.exl3_pm16[(bits, fp32_out, tn)]
      ntiles, kc = N // tn, K // 128
      if ksplit > 0:
        ks = ksplit
      elif N > 50000:
        ks = 1
      elif N >= 4096:
        ks = min(kc, 4)
      else:
        ks = max(1, min(kc, (72 + ntiles - 1) // ntiles))
      smem = exl3_prehad_m16_smem_bytes(tn, bits)
      self.ctx.launch(k, (ntiles, 1, ks), (128, 1, 1), smem,
                      struct.pack("<QQQiii4xQQ", d_Ah, va_tr, d_C, M, K, N, self.s["locks"], va_sv))
      return

    tn = 128
    k = self.exl3_sk[(bits, half_k, fp32_out, tn, 128)]
    ntiles, kc = N // tn, K // 128
    ks = ksplit if ksplit > 0 else (1 if N > 50000 else min(kc, 4))
    smem = exl3_smem_bytes(tn, bits, half_k)
    self.ctx.launch(k, (ntiles, 1, ks), (128, 1, 1), smem,
                    struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, self.s["locks"], va_su, 0, va_sv))

  def _exl3_dense_multi(self, projs_and_outs: list, d_A: int, M: int, fp32_out: bool):
    if (not self.use_fused_multi) or M > 16 or (M == 1 and self.use_gemv):
      for proj, d_C in projs_and_outs:
        self._exl3_dense(proj, d_A, d_C, M, fp32_out=fp32_out)
      return
    bits = projs_and_outs[0][0][5]
    K    = projs_and_outs[0][0][3]
    if (bits, fp32_out) not in self.exl3_pm16_multi:
      for proj, d_C in projs_and_outs:
        self._exl3_dense(proj, d_A, d_C, M, fp32_out=fp32_out)
      return
    s = self.s
    n_mats = len(projs_and_outs)
    ah_bufs = (s["x_had"], s["x_had_1"], s["x_had_2"])
    p0, c0 = projs_and_outs[0]
    p1, c1 = projs_and_outs[1]
    p2, c2 = projs_and_outs[2] if n_mats == 3 else (p1, c1)
    n0, n1, n2 = p0[4], p1[4], (p2[4] if n_mats == 3 else 0)
    tot_tiles = (n0 + n1 + n2) // 128
    kc = K // 128
    ks = 1 if tot_tiles >= 72 else max(1, min(kc, (72 + tot_tiles - 1) // tot_tiles))
    self.ctx.launch(self.k_had128_multi, (K // 128, (M + 1) // 2, n_mats), (32, 1, 1), 0,
                    struct.pack("<QQQQQQQii", d_A, p0[1], ah_bufs[0], p1[1], ah_bufs[1], p2[1], ah_bufs[2], M, K))
    k = self.exl3_pm16_multi[(bits, fp32_out)]
    smem = exl3_prehad_m16_smem_bytes(128, bits)
    self.ctx.launch(k, (tot_tiles, 1, ks), (128, 1, 1), smem,
                    struct.pack("<QQQQi4xQQQQi4xQQQQiii4xQ",
                                ah_bufs[0], p0[0], c0, p0[2], n0,
                                ah_bufs[1], p1[0], c1, p1[2], n1,
                                ah_bufs[2], p2[0], c2, p2[2], n2,
                                M, K, s["locks"]))

  def _emit_moe_layer(self, ld: dict, M: int):
    s = self.s
    moe_g, moe_u, moe_d = ld["moe_gate"], ld["moe_up"], ld["moe_down"]
    va_trg, va_sug, va_svg, K_gu, N_gu, bits, half_k, stride_gu = moe_g
    va_tru, va_suu, va_svu = moe_u[0], moe_u[1], moe_u[2]
    va_trd, va_sud, va_svd, K_dn, N_dn, _, _, stride_dn = moe_d
    sm_extra = 3584 if half_k else 3072

    if M == 1 and self.use_gemv:
      # M=1 Ultra-Fast Dual Gate+Up GEMV
      ks_gu = min(K_gu // 128, self.moe_m1_ks_gu)
      mkc_gu = ((K_gu // 128) + ks_gu - 1) // ks_gu
      k_du = self.moe_gemv_m1_du[(bits, half_k, False)]
      self.ctx.launch(
        k_du, (self.TOP_K * (N_gu // 128) * ks_gu, 2, 1), (128, 1, 1), mkc_gu * 512 + sm_extra,
        struct.pack("<QQQQQQQQQQQQiiii",
                    s["x_moe"], va_trg, va_tru, s["moe_g"], s["moe_u"], s["top_ids"],
                    va_sug, va_suu, va_svg, va_svu, s["gemv_ws"], stride_gu,
                    self.TOP_K, K_gu, N_gu, ks_gu),
      )
      ks_dn = min(K_dn // 128, self.moe_m1_ks_dn)
      mkc_dn = ((K_dn // 128) + ks_dn - 1) // ks_dn
      if self.use_fused_gelu_dn and half_k and bits == 3:
        # Fused GeLU-tanh + 3.5-bit MoE Down (0 extra barrier!)
        self.ctx.launch(
          self.k_moe_m1_geludn, (self.TOP_K * (N_dn // 128) * ks_dn, 1, 1), (128, 1, 1), mkc_dn * 512 + sm_extra,
          struct.pack("<QQQQQQQQQiiiii",
                      s["moe_g"], s["moe_u"], va_trd, s["moe_out"], s["top_ids"],
                      va_sud, va_svd, s["gemv_ws"], stride_dn,
                      self.TOP_K, K_dn, self.I_MOE_ACT, N_dn, ks_dn),
        )
      else:
        tot = self.TOP_K * N_gu
        self.ctx.launch(self.k_gelu_mul, ((tot + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQiii", s["moe_g"], s["moe_u"], s["moe_m"], tot, N_gu, self.I_MOE_ACT))
        k_dn = self.moe_gemv_m1[(bits, half_k, True)]
        self.ctx.launch(
          k_dn, (self.TOP_K * (N_dn // 128) * ks_dn, 1, 1), (128, 1, 1), mkc_dn * 512 + sm_extra,
          struct.pack("<QQQQQQQQiiiii",
                      s["moe_m"], va_trd, s["moe_out"], s["top_ids"], va_sud, va_svd, s["gemv_ws"],
                      stride_dn, self.TOP_K, 1, K_dn, N_dn, ks_dn),
        )
      return

    n_slots = M * self.TOP_K
    use_hyb = self.moe_hybrid_verify and (2 <= M <= 16)
    if use_hyb:
      self.ctx.launch(self.k_moe_grp_split, (1, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", s["top_ids"], s["sng_meta"], s["grp_meta"], n_slots))
      max_sng = min(n_slots, self.E)
      max_mul = min(n_slots // 2, self.E)
      # Singletons (cnt == 1) via coalesced 3.5-bit FP32 GEMV
      ks_sgu = min(K_gu // 128, self.moe_sng_ks_gu)
      mkc_sgu = ((K_gu // 128) + ks_sgu - 1) // ks_sgu
      self.ctx.launch(
        self.moe_gemv_sng_du[(bits, half_k, False)],
        (max_sng * (N_gu // 128) * ks_sgu, 2, 1), (128, 1, 1), mkc_sgu * 512 + sm_extra,
        struct.pack("<QQQQQQQQQQQQiiiii",
                    s["x_moe"], va_trg, va_tru, s["moe_g"], s["moe_u"], s["sng_meta"],
                    va_sug, va_suu, va_svg, va_svu, s["gemv_ws"], stride_gu,
                    max_sng, self.TOP_K, K_gu, N_gu, ks_sgu),
      )
      # Multi-token experts (cnt >= 2) via Grouped 3.5-bit Dual MMA (grid.x = 2*max_mul*(N/128), grid.y=1!)
      if max_mul > 0:
        smem_gu = exl3_smem_bytes(128, bits, half_k, stages=3)
        self.ctx.launch(
          self.moe_grouped_du[(bits, half_k, 128)],
          (2 * max_mul * (N_gu // 128), 1, self.moe_mma_ks_gu), (128, 1, 1), smem_gu,
          struct.pack("<QQQQQQiii4xQQQQQQ",
                      s["x_moe"], va_trg, va_tru, s["moe_g"], s["moe_u"], s["grp_meta"],
                      self.TOP_K, K_gu, N_gu, stride_gu, s["locks"], va_sug, va_suu, va_svg, va_svu),
        )
      # Down: singletons (fused GeLU-Down!) + multi-token (grouped MMA tn=256!)
      ks_sdn = min(K_dn // 128, self.moe_sng_ks_dn)
      mkc_sdn = ((K_dn // 128) + ks_sdn - 1) // ks_sdn
      if self.use_fused_gelu_dn and half_k and bits == 3:
        self.ctx.launch(
          self.k_moe_sng_geludn,
          (max_sng * (N_dn // 128) * ks_sdn, 1, 1), (128, 1, 1), mkc_sdn * 512 + sm_extra,
          struct.pack("<QQQQQQQQQiiiii",
                      s["moe_g"], s["moe_u"], va_trd, s["moe_out"], s["sng_meta"],
                      va_sud, va_svd, s["gemv_ws"], stride_dn,
                      max_sng, K_dn, self.I_MOE_ACT, N_dn, ks_sdn),
        )
      else:
        tot = n_slots * N_gu
        self.ctx.launch(self.k_gelu_mul, ((tot + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQiii", s["moe_g"], s["moe_u"], s["moe_m"], tot, N_gu, self.I_MOE_ACT))
        self.ctx.launch(
          self.moe_gemv_sng[(bits, half_k, True)],
          (max_sng * (N_dn // 128) * ks_sdn, 1, 1), (128, 1, 1), mkc_sdn * 512 + sm_extra,
          struct.pack("<QQQQQQQQiiiiii",
                      s["moe_m"], va_trd, s["moe_out"], s["sng_meta"], va_sud, va_svd, s["gemv_ws"],
                      stride_dn, max_sng, self.TOP_K, 1, K_dn, N_dn, ks_sdn),
        )
      if max_mul > 0:
        if self.use_fused_gelu_dn and half_k and bits == 3:
          tot = n_slots * N_gu
          self.ctx.launch(self.k_gelu_mul, ((tot + 255) // 256, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQiii", s["moe_g"], s["moe_u"], s["moe_m"], tot, N_gu, self.I_MOE_ACT))
        tn = self.moe_mma_dn_tn
        smem_dn = exl3_smem_bytes(tn, bits, half_k, stages=3)
        self.ctx.launch(
          self.moe_grouped[(bits, half_k, True, tn)],
          (max_mul * (N_dn // tn), 1, self.moe_mma_ks_dn), (128, 1, 1), smem_dn,
          struct.pack("<QQQQiiiiQQQQ",
                      s["moe_m"], va_trd, s["moe_out"], s["grp_meta"],
                      self.TOP_K, 1, K_dn, N_dn, stride_dn, s["locks"], va_sud, va_svd),
        )
      return

    # Pure Grouped MMA (Prefill M > 16 or when hybrid disabled)
    self.ctx.launch(self.k_moe_grp_all, (1, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQi", s["top_ids"], s["grp_meta"], n_slots))
    max_grps = min(self.E + (n_slots // 16), 384)
    smem_gu = exl3_smem_bytes(128, bits, half_k, stages=3)
    ks_gu = 1 if M >= 32 else self.moe_mma_ks_gu
    self.ctx.launch(
      self.moe_grouped_du[(bits, half_k, 128)],
      (2 * max_grps * (N_gu // 128), 1, ks_gu), (128, 1, 1), smem_gu,
      struct.pack("<QQQQQQiii4xQQQQQQ",
                  s["x_moe"], va_trg, va_tru, s["moe_g"], s["moe_u"], s["grp_meta"],
                  self.TOP_K, K_gu, N_gu, stride_gu, s["locks"], va_sug, va_suu, va_svg, va_svu),
    )
    tot = n_slots * N_gu
    self.ctx.launch(self.k_gelu_mul, ((tot + 255) // 256, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQiii", s["moe_g"], s["moe_u"], s["moe_m"], tot, N_gu, self.I_MOE_ACT))
    tn = 256 if (M >= 64 and N_dn % 256 == 0) else self.moe_mma_dn_tn
    smem_dn = exl3_smem_bytes(tn, bits, half_k, stages=3)
    ks_dn = 1 if M >= 32 else self.moe_mma_ks_dn
    self.ctx.launch(
      self.moe_grouped[(bits, half_k, True, tn)],
      (max_grps * (N_dn // tn), 1, ks_dn), (128, 1, 1), smem_dn,
      struct.pack("<QQQQiiiiQQQQ",
                  s["moe_m"], va_trd, s["moe_out"], s["grp_meta"],
                  self.TOP_K, 1, K_dn, N_dn, stride_dn, s["locks"], va_sud, va_svd),
    )

  # --------------------------------------------------------------------------
  # Target Forward Emit (M tokens; supports embed mode 0/1, optional taps & lm_head)
  # --------------------------------------------------------------------------
  def _emit_target_forward(self, M: int, d_tok_src: int, embed_mode: int, capture_taps: bool, compute_logits: bool):
    s = self.s
    # 1. On-GPU K=6 EXL3 embed_tokens decode -> resid [M, 2816]
    self.ctx.launch(
      self.k_embed_k6, (11, M, 1), (128, 1, 1), 0,
      struct.pack("<QQQQiii", self.d_emb_trellis, self.d_emb_signs, d_tok_src, s["resid"],
                  self.V, embed_mode, self.DF2_MASK_ID),
    )
    # First layer input RMSNorm -> x_norm [M, 2816]
    self.ctx.launch(
      self.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
      struct.pack("<QQQif", s["resid"], self.layers[0]["in_ln"], s["x_norm"], self.H, self.RMS_EPS),
    )

    swa_sp = self.swa_splits if M <= 16 else 1
    full_sp = self.full_splits if M == 1 else (min(self.full_splits, 8) if M <= 16 else 1)

    for l in range(self.NL):
      ld = self.layers[l]
      # --- Attention Sublayer ---
      if not ld["is_full"]:
        # Sliding-Window (25 layers: q, k, v -> 7-bit)
        self._exl3_dense_multi(
          [(ld["q_proj"], s["attn_q"]), (ld["k_proj"], s["attn_k"]), (ld["v_proj"], s["attn_v"])],
          s["x_norm"], M, fp32_out=False,
        )
        skv = self.swa_kv[self.swa_idx[l]]
        self.ctx.launch(
          self.k_swa_qkv_store, (M, 24, 1), (128, 1, 1), 0,
          struct.pack("<QQQQQQQQQff",
                      s["attn_q"], s["attn_k"], s["attn_v"], ld["q_norm"], ld["k_norm"],
                      s["attn_qr"], skv["k"], skv["v"], s["d_pos"], self.ROPE_SWA, self.RMS_EPS),
        )
        if M >= 16:
          self.ctx.launch(
            self.k_swa_prefill_tc, (self.NQ, (M + 15) // 16, 1), (128, 1, 1), 0,
            struct.pack("<QQQQQi", s["attn_qr"], skv["k"], skv["v"], s["attn_o"], s["d_pos"], M),
          )
        else:
          self.ctx.launch(
            self.k_swa_attn, (swa_sp, self.NKV_SWA, M), (64, 1, 1), 0,
            struct.pack("<QQQQQQQi",
                        s["attn_qr"], skv["k"], skv["v"], s["attn_o"], s["attn_po"], s["attn_pml"],
                        s["d_pos"], swa_sp),
          )
          if swa_sp > 1:
            self.ctx.launch(
              self.k_attn_reduce, (self.NQ, M, 1), (256, 1, 1), 0,
              struct.pack("<QQQii", s["attn_po"], s["attn_pml"], s["attn_o"], swa_sp, self.HD_SWA),
            )
      else:
        # Full Attention (5 layers: q, k=v -> 7-bit, Single-Tensor K=V Q8_0!)
        self._exl3_dense_multi(
          [(ld["q_proj"], s["attn_q"]), (ld["k_proj"], s["attn_k"])],
          s["x_norm"], M, fp32_out=False,
        )
        fkv = self.full_kv[self.full_idx[l]]
        self.ctx.launch(
          self.k_full_qk_store, (M, 18, 1), (256, 1, 1), 0,
          struct.pack("<QQQQQQQff",
                      s["attn_q"], s["attn_k"], ld["q_norm"], s["attn_qr"],
                      fkv["q"], fkv["s"], s["d_pos"], self.ROPE_FULL, self.RMS_EPS),
        )
        if M >= 16:
          self.ctx.launch(
            self.k_full_prefill_tc, (self.NQ, (M + 15) // 16, 1), (256, 1, 1), 0,
            struct.pack("<QQQQQQfi",
                        s["attn_qr"], fkv["q"], fkv["s"], ld["k_norm"],
                        s["attn_o"], s["d_pos"], self.ROPE_FULL, M),
          )
        else:
          self.ctx.launch(
            self.k_full_attn, (full_sp, self.NKV_FULL, M), (256, 1, 1), 0,
            struct.pack("<QQQQQQQQfi",
                        s["attn_qr"], fkv["q"], fkv["s"], ld["k_norm"],
                        s["attn_o"], s["attn_po"], s["attn_pml"], s["d_pos"], self.ROPE_FULL, full_sp),
          )
          if full_sp > 1:
            self.ctx.launch(
              self.k_attn_reduce, (self.NQ, M, 1), (256, 1, 1), 0,
              struct.pack("<QQQii", s["attn_po"], s["attn_pml"], s["attn_o"], full_sp, self.HD_FULL),
            )

      self._exl3_dense(ld["o_proj"], s["attn_o"], s["y_attn"], M, fp32_out=True)

      # Fused post-attn norm + residual add + pre-FFN norms (MLP, MoE, Router)
      self.ctx.launch(
        self.k_post_attn_norms, (M, 1, 1), (256, 1, 1), 0,
        struct.pack("<QQQQQQQQQf",
                    s["resid"], s["y_attn"], ld["post_attn_ln"],
                    ld["pre_ffn_ln"], ld["pre_ffn_ln2"], ld["router_scale"],
                    s["x_mlp"], s["x_moe"], s["x_router"], self.RMS_EPS),
      )

      # --- Branch 1: Shared Dense MLP (5-bit, I=2112 padded 2176) ---
      self._exl3_dense_multi(
        [(ld["mlp_gate"], s["mlp_g"]), (ld["mlp_up"], s["mlp_u"])],
        s["x_mlp"], M, fp32_out=False,
      )
      tot_m = M * self.I_MLP_PAD
      self.ctx.launch(
        self.k_gelu_mul, ((tot_m + 255) // 256, 1, 1), (256, 1, 1), 0,
        struct.pack("<QQQiii", s["mlp_g"], s["mlp_u"], s["mlp_m"], tot_m, self.I_MLP_PAD, self.I_MLP_ACT),
      )
      self._exl3_dense(ld["mlp_down"], s["mlp_m"], s["mlp_out"], M, fp32_out=True)

      # --- Branch 2: 128E Top-8 Router + 3.5-bit Sparse MoE ---
      if M == 1:
        self.ctx.launch(
          self.k_router_m1, (128, 1, 1), (128, 1, 1), 0,
          struct.pack("<QQQQQQ", s["x_router"], ld["router_proj"], ld["per_exp_scale"],
                      s["router_tmp"], s["top_ids"], s["top_w"]),
        )
      else:
        self.ctx.launch(
          self.k_router, (M, 1, 1), (256, 1, 1), 0,
          struct.pack("<QQQQQi", s["x_router"], ld["router_proj"], ld["per_exp_scale"],
                      s["top_ids"], s["top_w"], self.H),
        )
      self._emit_moe_layer(ld, M)

      # --- Fused End-of-Layer Combine + Tap Export + Layer Scalar + Next Input Norm ---
      tap_slot = self.DF2_TAPS.get(l, -1)
      tap_mode = self.df2_tap_mode if (capture_taps and tap_slot >= 0) else 0
      next_ln = self.layers[l + 1]["in_ln"] if (l + 1 < self.NL) else (self.d_norm if compute_logits else 0)
      next_x  = s["x_norm"] if next_ln else 0
      self.ctx.launch(
        self.k_ffn_combine, (M, 1, 1), (256, 1, 1), 0,
        struct.pack("<QQQQQQQQQQiiiff",
                    s["resid"], s["mlp_out"], s["moe_out"], s["top_w"],
                    ld["post_ffn_ln1"], ld["post_ffn_ln2"], ld["post_ffn_ln"],
                    next_ln, next_x, s["df2_taps"] if tap_mode else 0,
                    max(0, tap_slot), self.DF2_N_TAPS, tap_mode, ld["layer_scalar"], self.RMS_EPS),
      )

    if compute_logits:
      # x_norm already holds final rmsnorm(resid, d_norm)!
      self._exl3_dense(self.w_lm_head, s["x_norm"], s["logits"], M, fp32_out=True)

  # --------------------------------------------------------------------------
  # DFlash-2 Context-KV Update & Draft Block Emit
  # --------------------------------------------------------------------------
  def _emit_df2_kv_update(self, M: int, d_n_valid: int = 0):
    s = self.s
    df = self.df2
    self._exl3_dense(df["fc"], s["df2_taps"], s["df2_ctx_h"], M, fp32_out=False)
    self.ctx.launch(
      self.k_rmsnorm_f16, (M, 1, 1), (256, 1, 1), 0,
      struct.pack("<QQQif", s["df2_ctx_h"], df["hidden_norm"], s["df2_ctx_h"], self.H, self.RMS_EPS),
    )
    for l in range(self.DF2_NL):
      dl = df["layers"][l]
      dkv = self.df2_kv[l]
      self._exl3_dense_multi([(dl["k_proj"], s["df2_k"]), (dl["v_proj"], s["df2_v"])],
                             s["df2_ctx_h"], M, fp32_out=False)
      self.ctx.launch(
        self.k_df2_ctx_kv, (M, self.DF2_NKV, 1), (64, 1, 1), 0,
        struct.pack("<QQQQQQQiff",
                    s["df2_k"], s["df2_v"], dl["k_norm"], dkv["k"], dkv["v"],
                    s["d_df2_pos"], d_n_valid, dl["ring_cap"], self.DF2_THETA, self.RMS_EPS),
      )

  def _emit_df2_draft_block(self, B: int):
    s = self.s
    df = self.df2
    # Input = [anchor=*d_tok, MASK_ID x (B-1)] via target's K=6 EXL3 embed_tokens (* 53.0)!
    self.ctx.launch(
      self.k_embed_k6, (11, B, 1), (128, 1, 1), 0,
      struct.pack("<QQQQiii", self.d_emb_trellis, self.d_emb_signs, s["d_tok"], s["df2_res"],
                  self.V, 2, self.DF2_MASK_ID),
    )
    for l in range(self.DF2_NL):
      dl = df["layers"][l]
      dkv = self.df2_kv[l]
      self.ctx.launch(
        self.k_rmsnorm, (B, 1, 1), (256, 1, 1), 0,
        struct.pack("<QQQif", s["df2_res"], dl["in_ln"], s["df2_x"], self.H, self.RMS_EPS),
      )
      self._exl3_dense_multi(
        [(dl["q_proj"], s["df2_q"]), (dl["k_proj"], s["df2_k"]), (dl["v_proj"], s["df2_v"])],
        s["df2_x"], B, fp32_out=False,
      )
      self.ctx.launch(
        self.k_df2_qk_rope, (B, 40, 1), (64, 1, 1), 0,
        struct.pack("<QQQQQff", s["df2_q"], s["df2_k"], dl["q_norm"], dl["k_norm"],
                    s["d_df2_pos"], self.DF2_THETA, self.RMS_EPS),
      )
      self.ctx.launch(
        self.k_df2_attn, (self.DF2_NKV, B, 1), (128, 1, 1), 0,
        struct.pack("<QQQQQQQiiii",
                    s["df2_q"], dkv["k"], dkv["v"], s["df2_k"], s["df2_v"], s["df2_o"],
                    s["d_df2_pos"], B, dl["ring_cap"], dl["swa_win"], dl["is_causal"]),
      )
      self._exl3_dense(dl["o_proj"], s["df2_o"], s["df2_y"], B, fp32_out=True)
      self.ctx.launch(self.k_add_f32, ((B * self.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQi", s["df2_res"], s["df2_y"], B * self.H))

      self.ctx.launch(
        self.k_rmsnorm, (B, 1, 1), (256, 1, 1), 0,
        struct.pack("<QQQif", s["df2_res"], dl["pa_ln"], s["df2_x"], self.H, self.RMS_EPS),
      )
      self._exl3_dense_multi([(dl["gate"], s["df2_g"]), (dl["up"], s["df2_u"])],
                             s["df2_x"], B, fp32_out=False)
      tot = B * self.DF2_I
      self.ctx.launch(self.k_silu_mul, ((tot + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQQi", s["df2_g"], s["df2_u"], s["df2_m"], tot))
      self._exl3_dense(dl["down"], s["df2_m"], s["df2_y"], B, fp32_out=True)
      self.ctx.launch(self.k_add_f32, ((B * self.H + 255) // 256, 1, 1), (256, 1, 1), 0,
                      struct.pack("<QQi", s["df2_res"], s["df2_y"], B * self.H))

    # Project positions 1..B-1 through target's 6-bit lm_head -> argmax -> df2_blk [anchor, d_1..d_{B-1}]!
    n_dr = B - 1
    self.ctx.launch(
      self.k_rmsnorm, (n_dr, 1, 1), (256, 1, 1), 0,
      struct.pack("<QQQif", s["df2_res"] + self.H * 4, df["norm"], s["df2_x"], self.H, self.RMS_EPS),
    )
    self._exl3_dense(self.w_lm_head, s["df2_x"], s["logits"], n_dr, fp32_out=True)
    self.ctx.launch(self.k_argmax, (n_dr, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQi", s["logits"], s["df2_tail"], self.V))
    self.ctx.launch(self.k_df2_pack_blk, (1, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQi", s["d_tok"], s["df2_tail"], s["df2_blk"], B))

  # --------------------------------------------------------------------------
  # Graph Builders (M=1, Chain-N, DFlash-2 Full Round!)
  # --------------------------------------------------------------------------
  def _capture_graph(self, fn):
    self.ctx.flush()
    self.ctx.pending = []
    fn()
    recs = self.ctx.pending
    self.ctx.pending = []
    return self.ctx.graph_instantiate(recs)

  def _launch_and_read(self, g, d2h_va: int, d2h_n: int) -> bytes:
    self.ctx.graph_launch(g)
    if hasattr(self.ctx, "sem_va") and hasattr(self.ctx, "ace"):
      self.ctx.ace.d2h_arm(d2h_va, d2h_n, self.ctx.sem_va, self.ctx.sem_value)
      return self.ctx.ace.d2h_collect(timeout=20000)
    self.ctx.synchronize()
    return self.ctx.read_vram(d2h_va, d2h_n, ordered=False)

  def _build_m1_graph(self, sample_gpu: bool, capture_taps: bool):
    key = ("m1", sample_gpu, capture_taps, self.swa_splits, self.full_splits, self.use_fused_gelu_dn)
    if key in self.graphs:
      return self.graphs[key]
    s = self.s
    def _emit():
      self._emit_target_forward(1, s["d_tok"], embed_mode=1, capture_taps=capture_taps, compute_logits=True)
      if sample_gpu:
        self.ctx.launch(self.k_sample_top64, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQi", s["logits"], s["d_tok"], s["samp_cfg"], s["d_pos"], self.V))
      else:
        self.ctx.launch(self.k_argmax, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQi", s["logits"], s["d_tok"], self.V))
      self.ctx.launch(self.k_inc_pos_rec, (1, 1, 1), (1, 1, 1), 0,
                      struct.pack("<QQQi", s["d_pos"], s["d_tok"], s["out_hist"], 0))
    g = self._capture_graph(_emit)
    self.graphs[key] = g
    return g

  def _build_chain_graph(self, steps: int, sample_gpu: bool):
    key = ("chain", steps, sample_gpu, self.swa_splits, self.full_splits, self.use_fused_gelu_dn)
    if key in self.graphs:
      return self.graphs[key]
    s = self.s
    def _emit():
      for st_i in range(steps):
        self._emit_target_forward(1, s["d_tok"], embed_mode=1, capture_taps=False, compute_logits=True)
        if sample_gpu:
          self.ctx.launch(self.k_sample_top64, (1, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQi", s["logits"], s["d_tok"], s["samp_cfg"], s["d_pos"], self.V))
        else:
          self.ctx.launch(self.k_argmax, (1, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQi", s["logits"], s["d_tok"], self.V))
        self.ctx.launch(self.k_inc_pos_rec, (1, 1, 1), (1, 1, 1), 0,
                        struct.pack("<QQQi", s["d_pos"], s["d_tok"], s["out_hist"], st_i))
    g = self._capture_graph(_emit)
    self.graphs[key] = g
    return g

  def _build_df2_round_graph(self, B: int, R: int = 1):
    key = ("df2_round", B, R, self.df2_tap_mode, self.swa_splits, self.full_splits,
           self.moe_hybrid_verify, self.moe_sng_ks_gu, self.moe_sng_ks_dn, self.moe_mma_ks_gu,
           self.moe_mma_ks_dn, self.moe_mma_dn_tn)
    if key in self.graphs:
      return self.graphs[key]
    s = self.s
    def _emit():
      for r in range(R):
        # 1. DFlash-2 Draft B-1 tokens -> df2_blk [anchor, d_1..d_{B-1}] (reads d_df2_pos on-GPU!)
        self._emit_df2_draft_block(B)
        # 2. Target Verify B tokens (with tap capture!) -> ver_ids [B]
        self._emit_target_forward(B, s["df2_blk"], embed_mode=0, capture_taps=True, compute_logits=True)
        self.ctx.launch(self.k_argmax, (B, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQi", s["logits"], s["ver_ids"], self.V))
        # 3. On-GPU Verify Match Accumulator -> d_round_acc, d_n_acc (cumulative!), out_hist, d_tok, d_pos += n_acc
        self.ctx.launch(self.k_df2_verify_acc, (1, 1, 1), (1, 1, 1), 0,
                        struct.pack("<QQQQQQQii", s["df2_blk"], s["ver_ids"], s["d_round_acc"],
                                    s["d_n_acc"], s["out_hist"], s["d_tok"], s["d_pos"], B, 1 if r == 0 else 0))
        # 4. Update DFlash-2 Context KV for d_round_acc accepted tokens, then advance d_df2_pos ON-GPU!
        self._emit_df2_kv_update(B, d_n_valid=s["d_round_acc"])
        self.ctx.launch(self.k_df2_adv_pos, (1, 1, 1), (1, 1, 1), 0,
                        struct.pack("<QQ", s["d_df2_pos"], s["d_round_acc"]))
    g = self._capture_graph(_emit)
    self.graphs[key] = g
    return g

  def _build_prefill_graph(self, chunk_size: int, capture_df2: bool):
    key = ("pf", chunk_size, capture_df2, self.df2_tap_mode)
    if key in self.graphs:
      return self.graphs[key]
    s = self.s
    def _emit():
      self._emit_target_forward(chunk_size, s["tok_ids"], embed_mode=0, capture_taps=capture_df2, compute_logits=False)
      if capture_df2:
        self._emit_df2_kv_update(chunk_size, d_n_valid=0)
    g = self._capture_graph(_emit)
    self.graphs[key] = g
    return g

  # --------------------------------------------------------------------------
  # Prefill + Streaming Generation
  # --------------------------------------------------------------------------
  def prefill(self, token_ids: list[int], capture_df2: bool = False) -> int:
    self.reset_state()
    n = len(token_ids)
    assert 1 <= n < self.max_ctx, f"Prompt length {n} out of range (max_ctx={self.max_ctx})"
    s = self.s
    g_pf_full = self._build_prefill_graph(self.prefill_chunk, capture_df2) if (n - 1) >= self.prefill_chunk else None
    pos = 0
    while pos < n:
      rem = n - pos
      if rem > self.prefill_chunk:
        c = self.prefill_chunk
        last = False
      elif rem > 1:
        c = min(self.prefill_chunk, rem - 1)
        last = False
      else:
        c = 1
        last = True
      chunk = np.asarray(token_ids[pos:pos + c], dtype=np.int32)
      self.ctx.write_vram(s["tok_ids"], chunk.tobytes(), ordered=False)
      self.ctx.write_vram(s["d_pos"], struct.pack("<i", pos), ordered=False)
      if capture_df2:
        self.ctx.write_vram(s["d_df2_pos"], struct.pack("<i", pos), ordered=False)
      if (not last) and c == self.prefill_chunk and g_pf_full is not None:
        self.ctx.graph_launch(g_pf_full)
      else:
        self._emit_target_forward(c, s["tok_ids"], embed_mode=0, capture_taps=capture_df2, compute_logits=last)
        if capture_df2:
          self._emit_df2_kv_update(c, d_n_valid=0)
        if last:
          self.ctx.launch(self.k_argmax, (1, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQi", s["logits"], s["d_tok"], self.V))
      self.ctx.synchronize()
      pos += c

    self.cur_pos = n
    self.df2_ctx_len = n if capture_df2 else 0
    self.ctx.write_vram(s["d_pos"], struct.pack("<i", self.cur_pos))
    self.ctx.write_vram(s["d_df2_pos"], struct.pack("<i", self.df2_ctx_len))
    first_tok = struct.unpack("<i", self.ctx.read_vram(s["d_tok"], 4))[0]
    return first_tok

  def _sample_from_logits_cpu(self, logits: np.ndarray, temperature: float, top_k: int, top_p: float,
                              rep_pen: float, seen: list[int], rng: np.random.Generator) -> int:
    x = logits.astype(np.float32, copy=True)
    if self.SOFTCAP > 0:
      x = self.SOFTCAP * np.tanh(x / self.SOFTCAP)
    if rep_pen != 1.0 and seen:
      uniq = np.unique(np.asarray(seen[-256:], dtype=np.int32))
      vals = x[uniq]
      x[uniq] = np.where(vals > 0, vals / rep_pen, vals * rep_pen)
    if temperature <= 1e-6:
      return int(np.argmax(x))
    k = min(max(1, top_k), x.size) if top_k > 0 else 64
    idx = np.argpartition(x, -k)[-k:]
    vals = x[idx]
    order = np.argsort(-vals)
    idx, vals = idx[order], vals[order]
    vals = (vals - vals[0]) / temperature
    probs = np.exp(vals)
    probs /= probs.sum()
    if 0.0 < top_p < 1.0:
      cs = np.cumsum(probs)
      keep = int(np.searchsorted(cs, top_p)) + 1
      idx, probs = idx[:keep], probs[:keep]
      probs /= probs.sum()
    return int(rng.choice(idx, p=probs))

  def generate_stream(
    self,
    prompt_ids: list[int],
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 64,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    spec_override: str | None = None,
    seed: int | None = None,
    stats_out: dict | None = None,
  ) -> Iterator[int]:
    mode = (spec_override or self.spec_mode).lower()
    greedy = (temperature <= 1e-6) and (abs(repetition_penalty - 1.0) < 1e-6)
    gpu_sample = (abs(repetition_penalty - 1.0) < 1e-6)
    use_df2 = (mode == "dflash2") and self.has_df2 and greedy
    use_chain = (mode in ("chain", "dflash2")) and (not use_df2) and gpu_sample and (self.chain_steps > 1)

    t_pf0 = time.perf_counter()
    first_tok = self.prefill(prompt_ids, capture_df2=use_df2)
    t_pf = time.perf_counter() - t_pf0

    s = self.s
    if not greedy:
      rng = np.random.default_rng(seed if seed is not None else int(time.time_ns() & 0xFFFFFFFF))
      if gpu_sample:
        sd = int(rng.integers(1, 0xFFFFFFFF))
        self.ctx.write_vram(s["samp_cfg"], struct.pack("<ffIIf", float(temperature), float(top_p),
                                                       int(top_k), sd, float(self.SOFTCAP)))
        self.ctx.launch(self.k_sample_top64, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQi", s["logits"], s["d_tok"], s["samp_cfg"], s["d_pos"], self.V))
        self.ctx.synchronize()
        first_tok = struct.unpack("<i", self.ctx.read_vram(s["d_tok"], 4))[0]
      else:
        lg = np.frombuffer(self.ctx.read_vram(s["logits"], self.V * 4), dtype=np.float32)
        first_tok = self._sample_from_logits_cpu(lg, temperature, top_k, top_p, repetition_penalty, prompt_ids, rng)
        self.ctx.write_vram(s["d_tok"], struct.pack("<i", first_tok))

    emitted = [first_tok]
    yield first_tok
    if len(emitted) >= max_tokens or first_tok in self.eos_ids:
      if stats_out is not None:
        stats_out.update({"pf_tps": len(prompt_ids) / max(t_pf, 1e-9), "dec_tps": 0.0, "avg_al": 1.0,
                          "pf_s": t_pf, "dec_s": 0.0, "n_gen": len(emitted)})
      return

    t_dec0 = time.perf_counter()
    rounds = 0
    total_acc = 0

    if use_df2:
      B = self.df2_block
      R = self.df2_chain
      g_round1 = self._build_df2_round_graph(B, R=1)
      g_roundR = self._build_df2_round_graph(B, R=R) if R > 1 else g_round1
      while len(emitted) < max_tokens and self.cur_pos + B < self.max_ctx:
        rem = max_tokens - len(emitted)
        use_r = R if (R > 1 and rem >= R * B and self.cur_pos + R * B < self.max_ctx) else 1
        g_run = g_roundR if use_r > 1 else g_round1
        raw = self._launch_and_read(g_run, s["d_n_acc"], (1 + use_r * B) * 4)
        arr = np.frombuffer(raw, dtype=np.int32)
        n_acc = int(arr[0])
        toks = arr[1:1 + n_acc].tolist()
        self.cur_pos += n_acc
        self.df2_ctx_len += n_acc
        rounds += use_r
        total_acc += n_acc
        stop = False
        for t in toks:
          emitted.append(t)
          yield t
          if len(emitted) >= max_tokens or t in self.eos_ids:
            stop = True
            break
        if stop:
          break

    elif use_chain:
      cs = self.chain_steps
      g_chain = self._build_chain_graph(cs, sample_gpu=(not greedy))
      g_m1    = self._build_m1_graph(sample_gpu=(not greedy), capture_taps=False)
      while len(emitted) < max_tokens and self.cur_pos + 1 < self.max_ctx:
        rem = min(max_tokens - len(emitted), self.max_ctx - 1 - self.cur_pos)
        if rem >= cs:
          raw = self._launch_and_read(g_chain, s["out_hist"], cs * 4)
          toks = np.frombuffer(raw, dtype=np.int32).tolist()
          self.cur_pos += cs
          rounds += cs
          total_acc += cs
          stop = False
          for t in toks:
            emitted.append(t)
            yield t
            if len(emitted) >= max_tokens or t in self.eos_ids:
              stop = True
              break
          if stop:
            break
        else:
          raw = self._launch_and_read(g_m1, s["out_hist"], 4)
          t = struct.unpack("<i", raw)[0]
          self.cur_pos += 1
          rounds += 1
          total_acc += 1
          emitted.append(t)
          yield t
          if t in self.eos_ids:
            break

    else:
      # Plain M=1 (either GPU argmax/sampler or CPU rep-pen fallback)
      g_m1 = self._build_m1_graph(sample_gpu=(not greedy and gpu_sample), capture_taps=False)
      seen = list(prompt_ids) + emitted
      while len(emitted) < max_tokens and self.cur_pos + 1 < self.max_ctx:
        if gpu_sample:
          raw = self._launch_and_read(g_m1, s["out_hist"], 4)
          t = struct.unpack("<i", raw)[0]
        else:
          self._emit_target_forward(1, s["d_tok"], embed_mode=1, capture_taps=False, compute_logits=True)
          self.ctx.synchronize()
          lg = np.frombuffer(self.ctx.read_vram(s["logits"], self.V * 4), dtype=np.float32)
          t = self._sample_from_logits_cpu(lg, temperature, top_k, top_p, repetition_penalty, seen, rng)
          self.ctx.write_vram(s["d_tok"], struct.pack("<i", t))
          self.ctx.write_vram(s["d_pos"], struct.pack("<i", self.cur_pos + 1))
          seen.append(t)
        self.cur_pos += 1
        rounds += 1
        total_acc += 1
        emitted.append(t)
        yield t
        if t in self.eos_ids:
          break

    t_dec = time.perf_counter() - t_dec0
    n_dec = max(0, len(emitted) - 1)
    if stats_out is not None:
      stats_out.update({
        "pf_tps":  len(prompt_ids) / max(t_pf, 1e-9),
        "dec_tps": n_dec / max(t_dec, 1e-9),
        "avg_al":  total_acc / max(rounds, 1),
        "pf_s":    t_pf,
        "dec_s":   t_dec,
        "n_gen":   len(emitted),
      })

  def format_chat(self, user_prompt: str, enable_thinking: bool = False) -> list[int]:
    if enable_thinking:
      text = f"<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n{user_prompt}<turn|>\n<|turn>model\n"
    else:
      text = f"<bos><|turn>user\n{user_prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    return self.tok.encode(text, add_special_tokens=False).ids


# ---------------------------------------------------------------------------
# CLI Benchmark, Parity, Sweep & Long-Context NIAH
# ---------------------------------------------------------------------------
PROMPTS_4DOM = [
  ("Code",  "Write a clean, well-commented Python implementation of a lock-free ring buffer and a red-black tree insert routine."),
  ("Math",  "Prove step by step that there are infinitely many primes congruent to 3 mod 4, then compute the sum of the first 20 terms of 1/(n*(n+2))."),
  ("Prose", "Write a detailed historical essay explaining how the printing press transformed European science, law, and cartography during the 16th century."),
  ("Mixed", "Explain GPU memory coalescing, shared-memory bank conflicts, and warp divergence on NVIDIA Blackwell with a concrete CUDA kernel example."),
]


def run_cli():
  ap = argparse.ArgumentParser(description="Gemma-4-26B-A4B + Official DFlash-2 Dual-Backend Engine")
  ap.add_argument("--model-dir", type=str, default=None)
  ap.add_argument("--dflash-dir", type=str, default=None)
  ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "usb"])
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--max-ctx", type=int, default=262144)
  ap.add_argument("--spec", default="dflash2", choices=["dflash2", "chain", "off"])
  ap.add_argument("--df2-block", type=int, default=6)
  ap.add_argument("--tap-mode", type=int, default=2)
  ap.add_argument("--df2-chain", type=int, default=3)
  ap.add_argument("--prompt", type=str, default=None)
  ap.add_argument("--max-tokens", type=int, default=256)
  ap.add_argument("--think", action="store_true")
  ap.add_argument("--parity", action="store_true")
  ap.add_argument("--sweep-df2", action="store_true")
  ap.add_argument("--bench", action="store_true")
  ap.add_argument("--niah", type=int, default=0)
  args = ap.parse_args()

  eng = Gemma4Engine(
    model_dir=args.model_dir,
    dflash_dir=args.dflash_dir,
    max_ctx=args.max_ctx,
    spec_mode=args.spec,
    df2_block=args.df2_block,
    df2_tap_mode=args.tap_mode,
    df2_chain=args.df2_chain,
    backend=args.backend,
    device_id=args.device,
  )

  if args.prompt:
    ids = eng.format_chat(args.prompt, enable_thinking=args.think)
    st = {}
    out = list(eng.generate_stream(ids, max_tokens=args.max_tokens, stats_out=st))
    print(eng.tok.decode(out, skip_special_tokens=False))
    print(f"\n[stats] prompt={len(ids)}t pf={st['pf_tps']:.1f} tok/s | gen={st['n_gen']}t dec={st['dec_tps']:.1f} tok/s | avg_al={st['avg_al']:.2f}", flush=True)
    return

  if args.parity:
    print("\n=== PARITY CHECK (M=1 vs Chain-8 vs DFlash-2, 256 tokens x 4 domains) ===", flush=True)
    for name, p in PROMPTS_4DOM:
      ids = eng.format_chat(p, enable_thinking=False)
      st0, stc, std = {}, {}, {}
      r0 = list(eng.generate_stream(ids, max_tokens=256, spec_override="off", stats_out=st0))
      rc = list(eng.generate_stream(ids, max_tokens=256, spec_override="chain", stats_out=stc))
      rd = list(eng.generate_stream(ids, max_tokens=256, spec_override="dflash2", stats_out=std))
      m_c = sum(1 for a, b in zip(r0, rc) if a == b)
      m_d = sum(1 for a, b in zip(r0, rd) if a == b)
      first_diff = next((i for i, (a, b) in enumerate(zip(r0, rd)) if a != b), len(r0))
      print(
        f"  {name:5s}: M1={st0['dec_tps']:5.1f} tok/s | Chain8={stc['dec_tps']:5.1f} ({m_c}/{len(r0)}) | "
        f"DF2(B={eng.df2_block})={std['dec_tps']:5.1f} (al={std['avg_al']:.2f}, match={m_d}/{len(r0)}, 1st_diff={first_diff})",
        flush=True,
      )
      if name == "Math":
        print("  Sample output:", repr(eng.tok.decode(r0[:80], skip_special_tokens=True)), flush=True)
    return

  if args.sweep_df2:
    print("\n=== DFLASH-2 SWEEP (tap_mode in {1, 2} x B in {4, 6, 8, 12, 16}) ===", flush=True)
    for tm in (1, 2):
      for B in (4, 6, 8, 12, 16):
        eng.df2_tap_mode = tm
        eng.df2_block = B
        eng.invalidate_graphs()
        tps_l, al_l = [], []
        for name, p in PROMPTS_4DOM:
          ids = eng.format_chat(p, enable_thinking=False)
          st = {}
          list(eng.generate_stream(ids, max_tokens=256, spec_override="dflash2", stats_out=st))
          tps_l.append(st["dec_tps"])
          al_l.append(st["avg_al"])
        print(
          f"  tap_mode={tm} B={B:2d}: avg={np.mean(tps_l):6.1f} tok/s (al={np.mean(al_l):.2f}) | "
          + " ".join(f"{PROMPTS_4DOM[i][0]}={tps_l[i]:.1f}({al_l[i]:.2f})" for i in range(4)),
          flush=True,
        )
    return

  if args.bench:
    print("\n=== 4-DOMAIN + 1K SUSTAINED + COLD PREFILL BENCHMARK ===", flush=True)
    tps_l, al_l = [], []
    for name, p in PROMPTS_4DOM:
      ids = eng.format_chat(p, enable_thinking=False)
      st = {}
      out = list(eng.generate_stream(ids, max_tokens=256, stats_out=st))
      tps_l.append(st["dec_tps"]); al_l.append(st["avg_al"])
      print(f"  {name:5s}: {st['dec_tps']:6.1f} tok/s (al={st['avg_al']:.2f}, gen={len(out)}t)", flush=True)
    print(f"  4-DOM AVG: {np.mean(tps_l):.1f} tok/s (avg_al={np.mean(al_l):.2f})", flush=True)
    ids1k = eng.format_chat(PROMPTS_4DOM[0][1], enable_thinking=False)
    st1k = {}
    out1k = list(eng.generate_stream(ids1k, max_tokens=1024, stats_out=st1k))
    print(f"  1K Sustained: {st1k['dec_tps']:.1f} tok/s (al={st1k['avg_al']:.2f}, gen={len(out1k)}t)", flush=True)

    print("\n--- Cold Prefill Curve ---", flush=True)
    base_fill = "The quick archival ledger entry records telemetry sample number "
    for target_len in (4096, 16384, 32768, 65536, 131072):
      if target_len >= eng.max_ctx - 64:
        continue
      toks = []
      idx = 0
      while len(toks) < target_len:
        toks.extend(eng.tok.encode(f"{base_fill}{idx} at sector {idx % 97}. ", add_special_tokens=False).ids)
        idx += 1
      toks = [eng.bos_id] + toks[:target_len - 1]
      t0 = time.perf_counter()
      eng.prefill(toks, capture_df2=False)
      dt = time.perf_counter() - t0
      print(f"  PF {len(toks):6d}t: {len(toks)/dt:7.1f} tok/s ({dt:.2f}s)", flush=True)
    return

  if args.niah > 0:
    N = args.niah
    needle = "The secret expedition passkey is OBSIDIAN-LANTERN-9427."
    print(f"\n=== UNIQUE-FILLER Q8 NIAH @ {N:,} TOKENS ===", flush=True)
    adjs = ["amber", "cobalt", "granite", "velvet", "copper", "silver", "cedar", "quartz", "ochre", "slate", "indigo", "maritime"]
    nouns = ["chronicle", "manifest", "barometer", "astrolabe", "sextant", "ledger", "compass", "almanac", "beacon", "archive", "meridian", "cipher"]
    prefix = eng.tok.encode("<bos><|turn>user\nRead the following unique log records carefully and remember any secret passkey.\n", add_special_tokens=False).ids
    suffix = eng.tok.encode("\nQuestion: What is the exact secret expedition passkey mentioned in the log? Reply with the passkey only.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", add_special_tokens=False).ids
    needle_ids = eng.tok.encode(f"\n{needle}\n", add_special_tokens=False).ids
    body = []
    i = 0
    target_body = N - len(prefix) - len(suffix) - len(needle_ids)
    while len(body) < target_body:
      line = f"Log #{i:06d}: The {adjs[i % 12]} {nouns[(i // 12) % 12]} recorded elevation {(i * 37) % 9973}m near waypoint {(i * 13) % 811}.\n"
      body.extend(eng.tok.encode(line, add_special_tokens=False).ids)
      i += 1
    body = body[:target_body]
    mid = len(body) // 2
    prompt_ids = prefix + body[:mid] + needle_ids + body[mid:] + suffix
    st = {}
    out = list(eng.generate_stream(prompt_ids, max_tokens=48, stats_out=st))
    ans = eng.tok.decode(out, skip_special_tokens=True).strip()
    ok = "OBSIDIAN-LANTERN-9427" in ans
    print(f"  Prompt={len(prompt_ids):,}t | PF={st['pf_tps']:.1f} tok/s ({st['pf_s']:.1f}s) | Dec={st['dec_tps']:.1f} tok/s (al={st['avg_al']:.2f})", flush=True)
    print(f"  Answer={ans!r} | PASS={ok}", flush=True)


if __name__ == "__main__":
  run_cli()
