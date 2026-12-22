# ![FlashUniQ](assets/flashuniq-banner.webp)

**Zero-calibration universal 2D codebook quantization (`VQ2D_K256 + H₁₆`) for Apple Silicon Metal (`llama.cpp`).** *(Optional experimental 2-Stage MIPS LM Head included.)*

Convert any GGUF model (`BF16`, `Q8`, `Q4_K_XL`, `NVFP4`) in **7–30 seconds** with **zero calibration dataset / imatrix** and run it faster and smaller on Mac.

> **Highlight (Qwen4-35B-A3B):** Starting from an already heavily quantized Unsloth `UD-Q4_K_XL` model, FlashUniQ cut its size by another **14%**, accelerated inference by **~28%**, and kept the exact same aggregate benchmark score (**89.00% → 89.00%**) — with **no manual calibration**.

![FlashUniQ Architecture Pipeline](assets/pipeline.svg)

---

## Benchmarks (Apple M5 Pro, 64 GB Unified Memory)

Tested across **7 models, 5 distinct architecture families** (Gated-Attention 16:1 GQA Dense, Hybrid Gated-DeltaNet MoE, Dense SWA/Shared-KV, 2× Looped Dense 3B, 3× Looped NVFP4 MoE), and **4 source precisions** (`BF16`, `UD-Q8_K_XL`, `UD-Q4_K_XL`, native `NVFP4`).

![Cross-Architecture Speedup and Accuracy](assets/benchmarks.svg)

### 1. Cross-Architecture Speed, Size & Accuracy

Accuracy is evaluated on the Unsloth 4-benchmark suite (**MMLU-Pro, GSM8K, MATH-500, CRUXEval-O**; 300 Q for Qwen4, 160 Q for all others, greedy decoding).

| Model | Architecture | Source Quant | Size (Before → After) | Convert Time | Single-Stream Speedup | Unsloth Accuracy (Before → After) |
|---|---|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5 (30B)** | Gated-Attn 16:1 GQA Dense (202k) | `BF16` *(51/52 GPU)* | 55.73 → **16.34 GB** (−70.7%) | **41.7s** | **+359.7%** *(4.60×, w/ MIPS)* | **90.00% → 90.00%** *(+0.00 pp; beats UD-Q4 88.75%)* |
| **Qwen4-35B-A3B** | Hybrid Gated-DeltaNet MoE (248k) | `UD-Q4_K_XL` | 36.24 → **31.18 GB** (−14.0%) | ~40s | **+28.4%** *(w/ MTP)* | **89.00% → 89.00%** *(+0.00 pp)* |
| **Gemma 4 31B** | Dense SWA/Full + Shared KV (262k) | `UD-Q4_K_XL` | 18.82 → **16.90 GB** (−10.2%) | ~25s | **+1.2% / +5.5%** *(steady/cold)* | **88.12% → 88.12%** *(+0.00 pp)* |
| **Gemma 4 31B Q8** | Dense SWA/Full + Shared KV (262k) | `UD-Q8_K_XL` | 35.02 → **18.41 GB** (−47.4%) | ~25s | **+71.0%** *(1.71×, w/ MIPS)* | **89.38% → 88.12%** *(−1.25 pp, ties UD-Q4)* |
| **Gemma 4 12B** | Dense SWA/Full + Shared KV (262k) | `BF16` | 23.83 → **7.22 GB** (−69.7%) | **9.0s** | **+142.4%** *(2.42×, w/ MIPS)* | **86.25% → 83.75%** *(−2.50 pp)* |
| **Nanbeige4.3-3B** | 2× Looped Dense 3B (166k untied) | `BF16` | 8.34 → **2.84 GB** (−66.0%) | **7.0s** | **+154.2%** *(2.54×; +3.2% vs Q4_K_M)* | **65.62% → 61.88%** *(exact tie w/ official Q4_K_M)* |
| **Inkling-2-Mini** | 3× Looped Sparse MoE (201k, NVFP4) | `UD-Q4_K_XL` | 17.63 → **15.92 GB** (−9.7%) | 29.5s | **+6.6%** *(+2.8% batched)* | **81.88% → 81.88%** *(+0.00 pp)* |

### 2. Multi-Token Prediction (MTP) & Batched Serving (`BS = 2..16` Hardware MMA)

With fused in-register $H_{16}$ activation rotation inside `direct_bs2` (`BS = 2`) and Apple Silicon `simdgroup_half8x8` hardware MMA (`BS = 3..16`), FlashUniQ accelerates both speculative MTP verification and concurrent multi-slot serving — outperforming calibrated upstream `Q4_K` checkpoints at `-np 8` and `-np 12`:

| Model | Workload / Config | Upstream Reference | **FlashUniQ** | Gain / Notes |
|---|---|---:|---:|---|
| **Gemma 4 12B** | Single-stream (`MIPS=0, MTP=0`) | 5.96 tok/s (`BF16`) | **31.41 tok/s** | 7.22 GB, pure 1-tok coding prompt |
| **Gemma 4 12B** | **MTP + `ngram-mod` (`BS=4, MIPS=0`)** | ~25–30 tok/s (`BF16 + MTP`) | **64.50 tok/s** | **>2.1×** `BF16 + MTP` (up +27.5% w/ VQ2D MMA) |
| **Qwen4-35B-A3B** | **Built-in MTP (`N=90` / coding `BS=4`)** | 55.86 tok/s (`UD-Q4_K_XL`) | **71.71 / 81.54 tok/s** | **+28.4%** 30-prompt suite; up to **81.5 tok/s** w/ MMA |
| **Muse Glimmer 1.5 (30B)** | **Concurrent Batched (`-np 8`)** | 83.29 tok/s (`UD-Q4_K_XL`) | **94.17 tok/s** | **+13.1% vs `UD-Q4_K_XL`** (+39.5% w/ VQ2D MMA) |
| **Nanbeige4.3-3B** | **Concurrent Batched (`-np 12`)** | 262.89 tok/s (`Q4_K_M`) | **292.42 tok/s** | **+11.2% vs `Q4_K_M`** (+17.7% w/ VQ2D MMA) |

> **Tip for MTP & Batched Serving:** Keep `MIPS_LM_HEAD=0` (default) when running speculative verification (`MTP` / `ngram-mod`) or concurrent batches (`-np 2+`), where Metal's tiled MMA / `mul_mm` amortizes the LM head across tokens.

### Context Window Note
* **Benchmarked windows:** Single-stream speed tests ran at `2k–8k` context (`15k–30k` during batched 160-Q evaluations), and long-context serving was verified up to **`128k`** (`-c 128000 --kv-unified`) in OpenCode.
* **Scaling behavior:** FlashUniQ works identically at higher context windows (`128k+`), but the **relative speedup percentage decreases at very long filled contexts** as KV-cache attention bandwidth grows relative to weight-loading bandwidth.

---

## How It Works

1. **Hadamard Rotation (`H₁₆`):** Rotates every 16-weight block offline to flatten outliers into an isotropic Gaussian — orthogonal, zero extra storage.
2. **Universal 1 KB 2D Codebook (`VQ2D_K256`, 4.25 bpw):** Pairs weights in 2D and maps them via an `O(1)` Voronoi grid to a single fixed 256-entry codebook (`converter/C256.npy`) shared across all models. At inference, Metal loads the 1 KB codebook once per threadgroup into 32-bank SRAM and executes zero-barrier native FMA (`BS = 1..2`, up to **245 GB/s**) and fused `simdgroup_half8x8` hardware MMA (`BS = 3..16`).
3. **Automatic Sensitive-Tensor Sparing:** Norms, biases, convs, routers, `attn_k/v`, loop control gates, embeddings, and LM heads are spared (or quantized to lossless `Q8_0` when converting from `BF16`/`F16`).
4. **Optional 2-Stage MIPS LM Head (`MIPS=0` by default):** Experimental secondary kernel described below.

## Optional: 2-Stage MIPS LM Head (Experimental)

FlashUniQ also includes an opt-in **2-Stage Maximum Inner Product Search (MIPS) LM Head** (`MIPS=1` / `MIPS_LM_HEAD=1`). At model load time (<50 ms), it builds a 2-bit sketch of large `Q8_0`/`Q6_K`/`Q5_K` LM heads (`vocab ≥ 100k`) on the GPU, runs a fast Stage-1 scan keeping the **Top-2** rows from every 256-row strided bucket (`≤0.8%` of vocab, scale-invariant), and evaluates exact Stage-2 dot products only on those candidates.

* **Status:** Secondary / experimental feature — **disabled by default (`MIPS=0`)** and requires further testing before general use.
* **Measured upside:** +3.5% to +10% on pure single-stream greedy decode (`MTP=0`).
* **Known caveats:** Only validated on greedy (`temp=0`) single-stream decoding. Non-candidate tokens are masked to `-1e9`, so it can clip tail tokens under sampling (`temp > 0` / `top_k` / `top_p`), invalidates full-vocab perplexity/logprobs, and is **slower** than stock `mul_mm` during MTP speculative decoding.

---

## Quickstart (Apple Silicon Mac)

### Prerequisites
* macOS on Apple Silicon (M1–M5), Xcode Command Line Tools (`clang`), `cmake`, Python 3.10+
* A local `llama.cpp` or Unsloth `llama.cpp` (`~/.unsloth/llama.cpp`) installation

### 1. Clone & Build the Patched Metal Backend
```bash
git clone https://github.com/mohdyaser/FlashUniQ.git
cd FlashUniQ
pip install -r converter/requirements.txt

# Patches a local copy of llama.cpp (leaves your original install untouched)
./metal/build_metal.sh ~/.unsloth/llama.cpp
```

### 2. Quantize Any GGUF Model (~7–30 Seconds)
```bash
# Dry-run to inspect which tensors will be converted vs spared
python3 converter/flashuniq_convert.py \
  --src /path/to/model.gguf \
  --dst /path/to/model-flashuniq.gguf \
  --inspect

# Convert from BF16 / F16 / Q8 / UD-Q4_K_XL
python3 converter/flashuniq_convert.py \
  --src /path/to/model.gguf \
  --dst /path/to/model-flashuniq.gguf

# Tip: For native NVFP4 / Q4 models where you only want to compress Q8/FP layers:
python3 converter/flashuniq_convert.py \
  --src /path/to/model-UD-Q4_K_XL.gguf \
  --dst /path/to/model-flashuniq.gguf \
  --no-convert-q4
```

### 3. Run on Mac (`llama-server`)
```bash
# Standard decode (VQLUT_KERNEL=2, MIPS=0 enabled by default)
CTX_SIZE=8192 PORT=8080 ./scripts/run_mac.sh /path/to/model-flashuniq.gguf

# Optional experimental 2-stage MIPS LM head (single-stream greedy only)
MIPS=1 CTX_SIZE=8192 PORT=8080 ./scripts/run_mac.sh /path/to/model-flashuniq.gguf

# Long context + MTP speculative decoding (e.g. Gemma 4 12B at 128k context)
CTX_SIZE=128000 ./scripts/run_mac.sh /path/to/gemma12b-flashuniq.gguf \
  --kv-unified --jinja \
  --model-draft /path/to/mtp-gemma-4-12b-it.gguf \
  --spec-type ngram-mod,draft-mtp --spec-draft-n-max 3 \
  --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

Or run `llama-server` directly:
```bash
DYLD_LIBRARY_PATH="$PWD/llama-build/bin:$HOME/.unsloth/llama.cpp/build/bin" \
VQLUT_KERNEL=2 MIPS_LM_HEAD=0 \
"$HOME/.unsloth/llama.cpp/llama-server" \
  -m /path/to/model-flashuniq.gguf -ngl 999 -fa on -c 8192 --port 8080
```

---

## Current Scope & Limitations
* **Apple Silicon Metal only** (CUDA/Vulkan ports are future work; includes a CPU dequantizer fallback in `ggml-quants.c`).
* Tensors with inner dimension `ne00 % 256 != 0` (e.g., `ffn_down_exps` with `ne00=1152` on Inkling-2-Mini) are automatically left untouched.
* Native zero-barrier SRAM FMA (`BS = 1..2`) and fused `simdgroup_half8x8` hardware MMA (`BS = 3..16`) kernels cover single-stream decode, MTP speculative verification, and concurrent batches up to `-np 16`; larger prefill/batch tiles (`BS >= 17`) route automatically to Metal's `mul_mm` path.
* Uses `GGML_TYPE_IQ4_XS` as the GGUF wire slot for `VQ2D_K256` (136 B / 256 weights = 4.25 bpw), so FlashUniQ GGUFs require the patched `libggml-metal` / `libggml-base`.

## License
[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) — see [`the-shop/mitnc`](https://github.com/the-shop/mitnc).
