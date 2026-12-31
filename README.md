# gemma4-26b-a4b-exl3

Standalone **zero-PyTorch**, dual-backend (`--backend cuda` native Linux/WSL2 NVIDIA driver API + `--backend usb` macOS Apple Silicon over Chestnut ASM2464 USB4) inference engine and OpenAI-compatible server for **Google Gemma-4-26B-A4B-it (EXL3 3.50bpw)** with the **official `oneiron-dev` DFlash-2 EXL3 drafter (154 MiB)** and **full native 262,144-token context** in **14.48 GiB VRAM** on a single **16 GB NVIDIA RTX 5060 Ti** (`GB206`, `sm_120`, 432.7 GB/s GDDR7).

## Highlights

- **148.5 tok/s** 4-domain greedy decode average with Official DFlash-2 (`B=6, R=3`, `al=2.98`) — **179.3 tok/s** Math, **168.4 tok/s** Code, **125.0 tok/s** Mixed, **121.1 tok/s** Prose.
- **195.5 tok/s** 1K sustained Math (`al=4.09`, **2.01×** over M=1) and **187.8 tok/s** 1K sustained Code (`al=3.92`).
- **106.6 tok/s** lossless pure-target Chain-8 (`1024/1024` bit-identical to M=1; **8.76 ms** GPU step = **99.5% of 432.7 GB/s GDDR7 roofline**).
- **1,566.3 tok/s @ 4K**, **1,343.5 tok/s @ 16K**, **1,100.7 tok/s @ 32K** cold prefill using custom zero-spill `mma.m16n8k16.f32` Tensor-Core FlashAttention-2 kernels for both SWA (`HD=256`) and Full Single-Tensor `K=V` Q8_0 (`HD=512`).
- **Full 262,144-token context in 14.48 GiB VRAM** (`1.07 GiB` free on a 16 GB GPU!) via Gemma-4's `attention_k_eq_v` **Single-Tensor `K=V` Q8_0** cache (1.270 GiB for all 5 global layers at 256K) + spec-safe 2048-ring FP16 SWA cache (400 MiB for all 25 sliding layers).
- **200,000-token Unique-Filler Q8_0 NIAH: PASS** (`OBSIDIAN-LANTERN-9427` retrieved verbatim).
- **Zero PyTorch, zero stack frames, zero register spills** across all 6 precompiled `sm_120` cubins (auto-recompiles via `nvcc` on other CUDA architectures).
- Full OpenAI server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/health`) with native Gemma-4 `<|channel>thought<channel|>` reasoning extraction, `<|tool_call>call:fn{...}<tool_call|>` tool calling, and on-GPU Softcap (`30*tanh(x/30)`) + Top-64 / Top-P / Temp sampler.

---

## VRAM Breakdown (Single RTX 5060 Ti 16 GB, Full 256K Context)

| Component | Precision / Format | VRAM |
|---|---|---:|
| Target Text Weights (`gemma-4-26B-A4B-it` EXL3 3.50bpw) | 7b Attn, 5b Shared MLP, 3.5b 128E MoE, K=6 Embed, 6b LM-Head | 12.515 GiB |
| Official DFlash-2 Drafter (`oneiron-dev/gemma-4-26B-A4B-it-DFlash2-EXL3`) | 5L (4× SWA-2048 + 1× Full), 3.0bpw `mul1` | 0.151 GiB |
| 25× SWA KV Cache (window 1024, spec-safe 2048 ring) | FP16 (`NKV=8, HD=256`) | 0.391 GiB |
| 5× Full Global KV Cache (262,144 tokens, Single-Tensor `K=V`) | Q8_0 (4×128-dim blocks, `NKV=2, HD=512`) | 1.270 GiB |
| DFlash-2 Context KV Ring (4× 2048 + 1× 4096) | FP16 (`NKV=8, HD=128`) | 0.047 GiB |
| Scratch + Split-K Workspaces + Graph Buffers | FP32 / FP16 | 0.107 GiB |
| **Total Allocated** | **1.07 GiB Free Headroom on 16 GB** | **14.480 GiB** |

---

## Speed-Climb Progression (Live on RTX 5060 Ti 16 GB over USB4)

| Wave | Optimization | M=1 / Chain-8 | DF2 4-Dom Avg | 1K Math | PF 4K | PF 16K |
|---|---|---:|---:|---:|---:|---:|
| **Wave 0** | Initial 3.5-bit MoE GEMV + Grouped MMA + DFlash-2 `B=8, tap=1, R=1` | 95.8 / 104.5 | 120.7 (`al=3.04`) | — | 1,221.9 | 805.5 |
| **Wave 1** | `tap_mode=2` (post-`layer_scalar`), `lm_head` via `pm16 tn=256`, `ks_gu=3, ks_dn=1`, `hyb=1 ks_s=2 ks_m=1 tn=256`, `swa_sp=4, full_sp=8` | 97.3 / 106.6 | 131.2 (`B=8`) / 140.7 (`B=6`) | — | 1,221.9 | 805.5 |
| **Wave 2** | Fused Singleton 3.5-bit GeLU-Down (`g4_moe_gemv_single_gelu_down_35b_f32`), on-GPU `d_df2_pos` advance, Chained 3-Round DFlash-2 Graph (`B=6, R=3`) | **97.3 / 106.6** | **148.5** (`al=2.98`) | **195.5** (`al=4.09`) | 1,221.9 | 805.5 |
| **Wave 3** | Zero-spill `mma.m16n8k16.f32` Tensor-Core FlashAttention-2 Prefill (`g4_swa_prefill_tc_f16` + `g4_full_prefill_tc_q8`) + Graph-Captured 128t Prefill Chunks | **97.3 / 106.6** | **148.5** (`Code 168.4 / Math 179.3`) | **195.5** (Code **187.8**) | **1,566.3** | **1,343.5** |

### Detailed Benchmarks

| Benchmark (RTX 5060 Ti 16 GB USB4, 256K KV Allocated) | Result |
|---|---|
| Greedy 4-Domain Avg (`DFlash-2 B=6, R=3`) | **148.5 tok/s** (`al=2.98`, `20.07 ms/round`) |
| — Code / Math / Mixed / Prose (256t each) | **168.4** (`3.41`) / **179.3** (`3.57`) / **125.0** (`2.51`) / **121.1** (`2.42`) tok/s |
| 1K Sustained Decode (`Code` / `Math`, 1024t) | **187.8 tok/s** (`al=3.92`) / **195.5 tok/s** (`al=4.09`) |
| Lossless Pure-Target `Chain-8` (4-Domain Avg) | **106.6 tok/s** (`1024/1024` exact match vs M=1 `97.3 tok/s`) |
| Cold Prefill (`4K` / `16K` / `32K` / `64K` / `128K`) | **1,566.3** / **1,343.5** / **1,100.7** / **774.8** / **493.1** tok/s |
| Unique-Filler Q8_0 Single-Tensor `K=V` NIAH @ **200,000 tokens** | **PASS** (`OBSIDIAN-LANTERN-9427`, `PF 353.1 tok/s`) |
| Native Linux CUDA Smoke Suite (`tests/smoke_cuda.py`, RTX PRO 6000 `sm_120`) | **12/12 PASS** (0 stack, 0 spill across all 6 cubins) |

---

## Weights

Download the EXL3 3.50bpw target checkpoint and official 3.0bpw DFlash-2 EXL3 drafter:

```bash
huggingface-cli download superbolt-labs/gemma-4-26B-A4B-it-EXL3 --revision 3.50bpw \
  --local-dir ~/models/gemma-4-26b-a4b-it-exl3-3.50bpw

huggingface-cli download oneiron-dev/gemma-4-26B-A4B-it-DFlash2-EXL3 \
  --local-dir ~/models/gemma-4-26b-a4b-it-dflash2-exl3
```

## Quickstart

### 1. Native Linux / WSL2 NVIDIA GPU (`--backend cuda`)

Requires only Python 3.10+, `numpy`, `tokenizers`, and an installed NVIDIA driver (`libcuda.so.1`). **No PyTorch required.** Precompiled `sm_120` (Blackwell) cubins are bundled; non-`sm_120` GPUs automatically compile cubins via `nvcc` on first run.

```bash
pip install -r requirements.txt

# Verify all 12 CUDA kernel numerical tests
python3 tests/smoke_cuda.py --backend cuda --device 0

# Interactive CLI / Benchmark
python3 run_gemma4.py --backend cuda --prompt "Explain Blackwell Tensor Cores concisely."
python3 run_gemma4.py --backend cuda --bench

# OpenAI-compatible server (262K KV + DFlash-2 + reasoning + tool calling)
python3 serve.py --backend cuda --host 0.0.0.0 --port 8080
```

### 2. macOS Apple Silicon + USB4 NVIDIA GPU (`--backend usb`)

Uses bare-metal tinygrad Chestnut ASM2464 USB4 transport (zero NVIDIA macOS kernel drivers):

```bash
./start_gemma4.sh
```

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (EXL3 trellis dequantization primitives derived from ExLlamaV3).
