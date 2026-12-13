# ergo-run-note

> **Credits.** Built on [NVIDIA FLARE / Helios](https://github.com/NVIDIA/hyperflare-inference),
> [Local Inference Lab](https://github.com/local-inference-lab)'s `b12x` /
> [FlashInfer](https://github.com/local-inference-lab/flashinfer) and
> [hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes),
> and Amazon's [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) +
> [Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark) checkpoints.
> The optimizations used here are submitted upstream in
> [flashinfer#210](https://github.com/local-inference-lab/flashinfer/pull/210),
> [hyperflare-recipes#138](https://github.com/local-inference-lab/hyperflare-recipes/pull/138),
> [hyperflare-recipes#370](https://github.com/local-inference-lab/hyperflare-recipes/pull/370), and
> [hyperflare-inference#923](https://github.com/NVIDIA/hyperflare-inference/pull/923).

End-to-end instructions for exporting and serving **Amazon-FMR/Ergo** (`1.1T` total / `55B` active MXFP4 MoE, 64 layers, 1M context) with **TP8-Attention + EP8-MoE (`--expert-parallel`)**, **native FP8 expert scales (`--expert-scale-compression native`, or lossless CSF for larger KV pool)**, **EP8 sparse MoE autotuning**, **pipelined prefill `attention.reduce ∥ o_proj / MoE` overlap**, **MXFP8 dense projections (`--mxfp8-projections`)**, **8k prefill chunking (`--prefill-chunk-size 8192`)**, **Ergo-dspark MXFP8/FP8 speculative decoding** (with shared BF16 draft head, **per-layer scaled FP8 E4M3 draft KV cache**, and `--speculative-graph-budget 96 --speculative-token-capacity 192`), and **FP8 ring prefill DMA (`B12X_PCIE_DMA_FP8=ring`)** on **8× 96 GB Blackwell PCIe GPUs** using **NVIDIA FLARE** at up to **`C=32` concurrency**.

> **Skip the ~5-hour export — download the prepared SM120 core directly:**
>
> - **Prepared FLARE package**: [mitomtuna/Ergo-MXFP4-FLARE](https://huggingface.co/mitomtuna/Ergo-MXFP4-FLARE) (`~575 GiB`, 554 files, SM120 TP8-Attn + EP8-MoE + native scales + MXFP8-Proj + `fp8_ring` + 8k pipelined `attn-reduce ∥ MoE` prefill + EP8 sparse MoE tuning + DSpark w/ scaled FP8 draft KV, **`C=32`**, `b96/cap192`, `144` graphs/rank, signed with `local-development` publisher)
> - Download with `hf download mitomtuna/Ergo-MXFP4-FLARE --local-dir ./ergo-flare`, build the Rust `flare` CLI binary (`flare-cli/Cargo.toml`, ~60s — from `NVIDIA/hyperflare-inference` `v0.7.4` / `1204b6d1` + [PR #923](https://github.com/NVIDIA/hyperflare-inference/pull/923) for `TaggedJson` tool-call repair/fallback + `strict: true` schema support), and jump straight to [Step 5 — Serve with `flare run`](#step-5--serve-with-flare-run).

---

## Measured performance (8× RTX PRO 6000 Blackwell, PCIe Gen5 x16)

![Ergo MXFP4 Inference Benchmark on FLARE](docs/bench-ergo-mxfp4.png)

Measured live with `llm-decode-bench v0.9.2` (`C=1..32`, `0 / 64k / 128k` context, 30s/cell, `MTP_DRAFT_TOKENS=8`, `MTP_VERIF_BUDGET=192` (`128` on prior builds), `MTP_ADAPTIVE_ALPHA=1.0`, `--lossless-kv-compression off`, `1,048,576` max context) across five generations on the same 8 GPUs:

| Metric | Pure-TP8 + CSF | Dec 9: EP8 + CSF + MXFP8-Proj (8k, `C=16`) | Dec 13 CSF: + Scaled FP8 Draft KV (`#370`, `C=32`, `b64/cap128`) | **Dec 13 Max-Lossless: Native + `b96/cap192` + `attn∥MoE` + EP8 Tune (`#138@944ab18`, `C=32`)** | vs Dec 13 CSF | vs Pure-TP8 |
|---|---:|---:|---:|---:|---:|---:|
| **GPU KV Cache Pool** | `143.1 GiB` (`2,867,200` tok) | `177.9 GiB` (`3,563,520` tok) | `171.7 GiB` (`4,243,456` tok) | **`143.5 GiB` (`3,538,944` tok)** | `-16.6%` (`-704k`) | **+23.4% (+672k)** |
| **Cold Prefill 32k** (client / server) | `2,450 / 2,456 tok/s` (`13.37s`) | `8,584 / 8,667 tok/s` (`3.82s`) | `8,502 / 8,602 tok/s` (`3.85s`) | **`9,375 / 9,469 tok/s` (`3.50s`, N=3)** | **+10.3%** | **3.83×** |
| **Cold Prefill 64k** (client / server) | `2,505 / 2,513 tok/s` (`26.16s`) | `8,286 / 8,366 tok/s` (`7.91s`) | `7,659 / 7,729 tok/s` (`8.56s`) | **`8,961 / 9,053 tok/s` (`7.31s`, N=2)** | **+17.0%** | **3.58×** |
| **Cold Prefill 128k** (client / server) | `2,421 / 2,433 tok/s` (`54.13s`) | `7,646 / 7,747 tok/s` (`17.14s`) | `7,566 / 7,663 tok/s` (`17.32s`) | **`8,209 / 8,322 tok/s` (`15.97s`, N=1)** | **+8.5%** | **3.39×** |
| **Decode `C=1` (`0 / 64k / 128k`)** | `118.4 / 116.5 / 117.1 tok/s` | `143.1 / 143.0 / 134.7 tok/s` | `134.9 / 125.6 / 129.5 tok/s` | **`142.7 / 132.7 / 117.0* tok/s`** | `+5.8% / +5.7% / -9.7%*` | **+20.5% / +13.9% / flat** |
| **Decode `C=8` (`0 / 64k / 128k`)** | `318.5 / 316.5 / 312.8 tok/s` | `439.7 / 432.6 / 421.6 tok/s` | `429.6 / 437.6 / 423.6 tok/s` | **`448.2 / 485.9 / 426.2 tok/s`** | **+4.3% / +11.0% / +0.6%** | **+40.7% / +53.5% / +36.3%** |
| **Decode `C=16` (`0 / 64k / 128k`)** | `433.0 / 435.3 / 422.6 tok/s` | `645.6 / 592.4 / 574.2 tok/s` | `627.8 / 598.1 / 593.5 tok/s` | **`644.3 / 614.3 / 630.0 tok/s`** | **+2.6% / +2.7% / +6.2%** | **+48.8% / +41.1% / +49.1%** |
| **Decode `C=32` (`0 / 64k / 128k`)** | *n/a (`C=16`)* | *n/a (`C=16`)* | `898.9 / 839.0 / ø tok/s` | **`915.9 / 926.2 / ø tok/s`** | **+1.9% / +10.4%** | **2.14× peak** |

> `ø` at `C=32, 128k`: capacity-limited (`32 × (128k + 8k) = 4.46M > 3.54M` GPU KV pool; `132 GiB` host RAM + `200 GiB` disk prefix cache handles overflow). *`*` At `128k C=1`, random-prompt acceptance was `2.01` vs `2.25`, while actual GPU step latency improved `-1.0%` (`17.19 ms` vs `17.37 ms`).* On structured code generation (1,024-token Red-Black Tree), the Max-Lossless `C=32` serve hits **`187.9 tok/s`**, **`80.3%` depth-1 draft acceptance** (`3.67 tok/round`), `0` errors.

### What drove the Dec 13 Max-Lossless upgrade (`9.4k tok/s` prefill, `926 tok/s` peak decode, zero fidelity loss)

- **Pipelined prefill `attention.reduce ∥ o_proj / MoE chunk 0` ([hyperflare-recipes#138](https://github.com/local-inference-lab/hyperflare-recipes/pull/138) @ `944ab18`)**: Overlaps `attention.reduce[0]` with `o_proj[1]` + window commit and `attention.reduce[1]` with `post_attention[0]` + MoE router + MoE chunk 0 compute on all 63 pipelined MoE layers (~`1.5 ms/layer` hidden per 8k chunk), pushing standalone cold prefill to **`9,375 / 8,961 / 8,209 tok/s`** client (**`9,469 / 9,053 / 8,322 tok/s`** GPU; **`+8.5% to +17.0%`** over Dec 13 CSF and **3.39–3.83×** over Pure-TP8).
- **EP8 sparse MoE autotuning (`tuning_route_experts=128`, `#138@944ab18`)**: Fixes `ExpertBenchmarkInputs` generating dense local routes (`16/16` instead of `16/128` global masked), eliminating `b12x` mis-tuning (`grouped/m128` vs `grouped/m16` at `T=9..16`).
- **Native FP8 expert scales (`--expert-scale-compression native`) + `--speculative-graph-budget 96 --speculative-token-capacity 192` (`MTP_VERIF_BUDGET=192`, `144` graphs/rank)**: Removes CSF scale-decompression overhead (`-0.9 to -4.1 ms/round` across `T=5..192`) and eliminates `C=16`/`C=32` bucket coarsening (`-7.3% / -7.7% / -20.0%` GPU step latency at `C=16`, lifting `C=32 @ 64k` to **`926.2 tok/s`**). *(Prefer maximum VRAM KV pool? Swap `--expert-scale-compression csf` + default `b64/cap128` to trade ~8–10% peak speed for `4.24M` GPU KV tokens instead of `3.54M`.)*
- **FP8 E4M3 DSpark draft KV cache with per-layer static V scaling ([hyperflare-recipes#370](https://github.com/local-inference-lab/hyperflare-recipes/pull/370))**: Cuts per-page KV footprint from `53.6 KiB` to `43.5 KiB` (`-18.9%`), enabling **`C=32`** with **`3,538,944` GPU KV tokens** even under native scales + `144` graphs/rank (or **`4,243,456`** with CSF + `b64/cap128`). Crucial real-weight detail: `Amazon-FMR/Ergo-dspark`'s `v_proj` weights have RMS `2.99 → 23.93` (producing draft `V` activations up to `±80,000`), which clips `78–98%` of `V` to `±448` under unscaled FP8; per-layer power-of-2 static `v_scale`/`v_descale` (`[128, 256, 256, 1024, 2048]`) drops clipping to **`0.00%`** (`cos = 0.9927`, live depth-1 acceptance **`80.3%`**).
- **FLARE `v0.7.4` (`1204b6d1`) + [PR #923](https://github.com/NVIDIA/hyperflare-inference/pull/923)**: Adds `#979` offload-aware GDSF VRAM eviction, `#963` gated background D2H quantum + ancestor-safe queue retry promotion, `#958` shutdown drain disk-row preservation, `#744` Orbit blob dedup, plus PR `#923` `TaggedJson` `strict: true` tool grammar and non-strict JSON repair/fallback.
- **Earlier Dec 9 foundations (retained)**: FLARE `#849` pool compaction + ELF64 CUDA stack sizing, `#851` prefill tail chaining, FlashInfer `#239` `tp8_island2_rsag` decode AllReduce + `#437` `_FusedMoeState.__b12x_dependencies__`, `--mxfp8-projections` (`Logit cos = 0.997596`, `KL_mean = 0.006631`, `Top-1 = 96.48%`, `Top-5 = 100.00%`), `--prefill-chunk-size 8192`, and shared BF16 draft head (`+2.1 GiB` saved).

Live long-context & reasoning quality checks (measured on the Dec 3 `EP8 + CSF + fp8_ring` serve):

- **Estonia 118k-token multi-hop retrieval** (`~117,895` prompt tok, `N=30`, `C=8`): **`30/30` (100.0% EXACT)**
- **LAVD Context Consistency Test** (`48,302` chars, `N=10`, `C=10`): **`10/10` (100.0% EXACT)** (`90.7 tok/s` per request, avg `13,075` output tok)
- **Hotel Lights Reasoning** (`N=30`, `C=30`): **`29/30` (96.7% EXACT)** (avg `27,477` output tok)

---

## Requirements

- **GPUs**: 8× SM120 Blackwell GPUs with ≥ 96 GiB VRAM each (tested on 8× RTX PRO 6000 Blackwell on PCIe Gen5 x16; resident fixed core footprint at `C=32`, `native`, `b96/cap192` is `74.42 GiB/GPU` / `76.21 GiB` loaded, leaving `143.5 GiB` = `3,538,944` tokens for GPU KV cache; with `--expert-scale-compression csf` + `b64/cap128` it leaves `171.7 GiB` = `4,243,456` tokens)
- **Host RAM**: ≥ 256 GiB recommended for export + host prefix cache (tested with 128 GiB host prefix cache)
- **Disk**: **~1.3 TB** fast NVMe free during export (`~583 GiB` source checkpoint + `~6.5 GiB` drafter + `~575 GiB` exported FLARE core + `~10–15 GiB` kernel/forward caches)
- **Software**: Linux x86_64, CUDA 13.2 driver/toolkit, Python 3.12, [`uv`](https://docs.astral.sh/uv/), Rust toolchain `>= 1.88` (for building the `flare` binary and `flare-heliopause`)

---

## Exact component revisions

Every piece must match — mixing an older `flare` runtime binary or letting `uv sync` overwrite your FlashInfer PR checkout with upstream `main` is the #1 reason reproductions fail.

| Component | Repository | Branch / Commit | Why it matters |
|---|---|---|---|
| **FLARE + Ignition** | `NVIDIA/hyperflare-inference` ([PR #923](https://github.com/NVIDIA/hyperflare-inference/pull/923)) | `v0.7.4` (`1204b6d1`) + `tunamitom/flare-local-inference` `pr/tagged-json-strict-and-repair` | `#979` GDSF VRAM eviction, `#963` gated D2H quantum, `#849` pool compaction + ELF64 CUDA stack sizing, `#851` prefill tail chaining, MTP-only default; **PR #923** adds `TaggedJson` `strict: true` tool grammar + non-strict brace/control-char repair & non-fatal fallback |
| **FlashInfer (`b12x`)** | `tunamitom/flashinfer` ([PR #210](https://github.com/local-inference-lab/flashinfer/pull/210)) | `pr/ergo-mxfp4-relu2-opt` @ `3419181be` | Rebased on `main` (incl. `#437` `_FusedMoeState.__b12x_dependencies__`, `#239` `tp8_island2_rsag` AllReduce, `#232` narrow-M MXFP8, `#259` 64-bit paged split attn) + MXFP4 CSF for `relu2`, materialized 2-phase `W4A8_MX` `relu2` routes, DSpark verify (`T=9..72`) tuning |
| **Recipes (EP8 + Pipeline + MXFP8)** | `tunamitom/hyperflare-recipes` ([PR #138](https://github.com/local-inference-lab/hyperflare-recipes/pull/138)) | `pr/ergo-perf-and-ep` @ `944ab18` | `--expert-parallel`, native/CSF expert scales, `--mxfp8-projections`, pipelined `attn-reduce ∥ o_proj / MoE` + `MoE ∥ DMA` prefill, EP8 sparse MoE autotuning (`tuning_route_experts=128`), DSpark quant |
| **Recipes (FP8 Draft KV)** | `tunamitom/hyperflare-recipes` ([PR #370](https://github.com/local-inference-lab/hyperflare-recipes/pull/370)) | `pr/ergo-fp8-dspark-kv` @ `ffa7b54` | FP8 E4M3 DSpark draft KV cache with per-layer power-of-2 static `v_scale`/`v_descale` (`+19.1%` KV tokens, enables `C=32` with `0.00%` V clipping) |
| **Target Weights** | `Amazon-FMR/Ergo` | `5700ec7df58ec686f71aff5705e640c03aa530f9` | 65 safetensors shards (`583.10 GiB`, 77 files) |
| **Draft Weights** | `Amazon-FMR/Ergo-dspark` | `main` (`model.safetensors` = `6,476,228,114` B, SHA256 `810d1b73...`) | **Separate repo!** Must be placed/symlinked at `<ERGO_MODEL_DIR>/dspark` |

> **Host-specific note.** Our local host additionally carries a small `bf16_gemv` patch (`B12X_TC_GEMV_PRIVATE_FLAGS=1`) for our PCIe switch setup; stock PR #210 (`3419181be`) works without it.

---

## Step 1 — Download both checkpoints (`Ergo` + `Ergo-dspark`)

**Gotcha #1:** `Amazon-FMR/Ergo` does **not** bundle the speculative drafter. You must download `Amazon-FMR/Ergo-dspark` separately and place (or symlink) it at `<ERGO_MODEL_DIR>/dspark`:

```bash
export MODEL_DIR=/opt/models/ergo
export DSPARK_DIR=/opt/models/ergo-dspark

pip install -U "huggingface_hub[cli]"

# 1. Main model (~583 GiB, 77 files)
hf download Amazon-FMR/Ergo \
  --revision 5700ec7df58ec686f71aff5705e640c03aa530f9 \
  --local-dir "$MODEL_DIR"

# 2. Separate DSpark speculative drafter (~6.5 GiB)
hf download Amazon-FMR/Ergo-dspark \
  --local-dir "$DSPARK_DIR"

# 3. Link drafter into $MODEL_DIR/dspark (where the Ergo recipe discovers it)
ln -sfn "$DSPARK_DIR" "$MODEL_DIR/dspark"

# Verify drafter files
ls -lh "$MODEL_DIR/dspark/config.json" "$MODEL_DIR/dspark/model.safetensors"
# Expected model.safetensors size: 6476228114 bytes
```

---

## Step 2 — Build the export environment and `flare` runtime binary

**Gotcha #2:** Do **not** blindly run `uv sync` inside `hyperflare-recipes` and stop there — its `pyproject.toml` / `uv.lock` pins upstream `flashinfer` and `ignition`, which will **overwrite** your PR branches. Install dependencies first, then overlay all three repos as editable installs (`--no-deps`) and verify their import paths.

```bash
mkdir -p ~/ergo-build && cd ~/ergo-build

# 1. Clone exact revisions
git clone -b pr/tagged-json-strict-and-repair https://github.com/tunamitom/flare-local-inference.git hyperflare-inference
# (or upstream NVIDIA/hyperflare-inference @ v0.7.4 / 1204b6d1 if you don't need PR #923)

git clone -b pr/ergo-mxfp4-relu2-opt https://github.com/tunamitom/flashinfer.git
git -C flashinfer checkout 3419181be

git clone -b pr/ergo-perf-and-ep https://github.com/tunamitom/hyperflare-recipes.git
git -C hyperflare-recipes checkout 944ab18
# Cherry-pick PR #370 (scaled FP8 E4M3 DSpark draft KV cache, enables C=32):
git -C hyperflare-recipes fetch origin pr/ergo-fp8-dspark-kv
git -C hyperflare-recipes cherry-pick ffa7b54

# 2. Create Python 3.12 venv and install base dependencies (PyTorch 2.14.1+cu132, Triton 3.8, etc.)
uv venv --python 3.12 ~/ergo-build/venv
source ~/ergo-build/venv/bin/activate

# Install ignition[prepare] dependencies + build native flare-heliopause extension
uv pip install -e "./hyperflare-inference[prepare]"

# 3. Overlay our exact FlashInfer PR #210 + Recipes PR #138 checkouts WITHOUT overwriting deps
uv pip install --no-deps --no-build-isolation -e ./flashinfer -e ./hyperflare-recipes

# 4. MANDATORY sanity check — confirm all three import from ~/ergo-build/*
python - <<'PY'
import torch, triton, flashinfer, hyperflare_recipes, ignition
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "triton:", triton.__version__)
print("ignition:", ignition.__file__)
print("flashinfer:", flashinfer.__file__)
print("recipes:", hyperflare_recipes.__file__)
assert "ergo-build/hyperflare-inference" in ignition.__file__
assert "ergo-build/flashinfer" in flashinfer.__file__
assert "ergo-build/hyperflare-recipes" in hyperflare_recipes.__file__
print("ALL 3 REPOS VERIFIED!")
PY

# 5. Build the matching Rust `flare` CLI binary (~60s)
#    (For agentic tool calling on Ergo, build from PR #923 branch
#     `tunamitom/flare-local-inference` `pr/tagged-json-strict-and-repair`
#     to get TaggedJson brace/control-char repair, non-fatal fallback, and `strict: true` tool grammar.)
cargo build --release --manifest-path ~/ergo-build/hyperflare-inference/flare-cli/Cargo.toml
ls -lh ~/ergo-build/hyperflare-inference/flare-cli/target/release/flare
```

---

## Step 3 — Configure FLARE cache directories

Create `~/.config/flare/config.toml` pointing to a fast NVMe filesystem with plenty of space:

```bash
mkdir -p ~/.config/flare /core/flare/{cores,kernels,staging}
cat <<'EOF' > ~/.config/flare/config.toml
[paths]
core_cache = "/core/flare/cores"
kernel_cache = "/core/flare/kernels"
export_staging = "/core/flare/staging"
EOF
```

`ignition export` will automatically create a local development Ed25519 signing key and `~/.config/flare/development-publisher.json` (`local-development` namespace) on first run.

---

## Step 4 — Export the native FLARE core

### Critical OS limits (**Gotcha #3**)

Linux's default soft `ulimit -n` (`1024`) **will crash** 8-GPU `ignition export` hours later during the final packaging phase (`native_stage.retain_sources()` → `RuntimeError: Too many open files (os error 24)`). Low `memlock` limits also crash multi-rank `io_uring` with `Cannot allocate memory`.

Always raise both limits (and fail-fast check `ulimit -n >= 65536`) before launching:

```bash
sudo prlimit --pid=$$ --memlock=unlimited --nofile=1048576:1048576 || ulimit -n 524288
[ "$(ulimit -n)" -ge 65536 ] || { echo "FATAL: ulimit -n too low ($(ulimit -n))"; exit 1; }
```

### Exact export command (**Gotcha #4 — export-time `B12X_PCIE_DMA_FP8=ring`**)

FLARE captures static CUDA graphs at **export time** and replays them in Rust without Python. That means `B12X_PCIE_DMA_FP8=ring` **must be set during `ignition export`**, not at serve time. Note that we omit `--draft-head-quantization` so DSpark shares the already-resident exact BF16 `weights.head` (`+264 MiB/rank` saved, exact BF16 draft logits, faster draft), and FLARE defaults to MTP-only graphs (`144` graphs/rank at `C=32` with `--speculative-graph-budget 96 --speculative-token-capacity 192`).

Run detached (`tmux` or `systemd-run`) — a cold first export takes **~4.5–5.5 hours** on 8× RTX PRO 6000:

```bash
# Optional: put this in a detached systemd-run unit or tmux session so disconnects don't kill it.
# See scripts/export-ergo.sh in this repo for a ready-to-run wrapper with preflights.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7   # adjust to your 8 Blackwell GPUs
export B12X_PCIE_DMA_FP8=ring                 # 0.50x wire FP8 ring prefill DMA (set 0 for lossless BF16)

~/ergo-build/venv/bin/ignition export /opt/models/ergo \
  --config ~/.config/flare/config.toml \
  --gpus 0,1,2,3,4,5,6,7 \
  --expert-parallel \
  --expert-scale-compression native \
  --mxfp8-projections \
  --draft-body-quantization mxfp8 \
  --markov-head-quantization fp8 \
  --max-concurrency 32 \
  --speculative-graph-budget 96 \
  --speculative-token-capacity 192 \
  --prefill-chunk-size 8192 \
  --autotune-effort default \
  --compile-workers 32 \
  --lock-gpu-clocks \
  --verbose
```

> **Speed vs KV capacity knob:** `--expert-scale-compression native` + `--speculative-graph-budget 96 --speculative-token-capacity 192` maximizes lossless decode/prefill speed (`926.2 tok/s` at `C=32, 64k`, `9,375 tok/s` 32k prefill, `3.54M` GPU KV tokens). Swap to `--expert-scale-compression csf` and omit the two `--speculative-*` overrides (`b64/cap128`) if you prefer `4.24M` GPU KV tokens (`+704k` tokens) at ~`839–899 tok/s` peak decode.

> **Note on `--lock-gpu-clocks`:** Requires passwordless `sudo nvidia-smi -lgc/-rgc` (or drop `--lock-gpu-clocks` if you don't have sudo). If an export is interrupted mid-run, reset clocks with `sudo nvidia-smi -rgc`.

> **Fast re-export with a different prefill DMA codec (~20–30 min!):** Both `b12x` tuning and compiled+frozen `.bin` forwards in `kernel_cache/forwards/` are **100% reused** across `B12X_PCIE_DMA_FP8` modes (because `DmaAllReduce` is an opaque custom op dispatched dynamically at graph capture time). Once you have completed one export, exporting a second core with `B12X_PCIE_DMA_FP8=0` (lossless BF16) or `B12X_PCIE_DMA_FP8=mx_a2a` takes only **~20–30 minutes**!

When export finishes, it prints the exported core path, e.g.:
```
Exported cache entry: /core/flare/cores/models/ergo/gb202-tp8-YYYYMMDDHHMM
```
Hardlink or copy it to a clean path alongside `development-publisher.json`:
```bash
CORE_SRC="/core/flare/cores/models/ergo/gb202-tp8-YYYYMMDDHHMM"   # from export output
cp -al "$CORE_SRC" /core/ergo-tp8-ep8-native-mxfp8-8k
cp -f ~/.config/flare/development-publisher.json /core/ergo-tp8-ep8-native-mxfp8-8k/publisher.json
```

---

## Compressed prefill DMA (`B12X_PCIE_DMA_FP8`) & `--mxfp8-projections`: KLD & bandwidth study

`B12X_PCIE_DMA_FP8` applies **only** to prefill `DmaAllReduce` (never to decode `OneshotAllReduce`). On 8× RTX PRO 6000 PCIe Gen5 x16 with EP8's `2048`-token (`64 MiB`) chunk size:

- **Lossless BF16 (`B12X_PCIE_DMA_FP8=0`)**: `2.474 ms` (`27.12 GB/s` algbw / `47.46 GB/s` busbw)
- **Compressed `0.50×` ring (`B12X_PCIE_DMA_FP8=ring`)**: `1.211 ms` (`55.42 GB/s` algbw / `97.0 GB/s` busbw on `36048656e`), overlapped with both `o_proj[1]` / MoE chunk 0 (`#138@944ab18`) and EP8 MoE+shared compute (`1.49 ms`) for chunks 0–2 of an `8192`-tok prefill chunk → **`9,375 / 8,961 / 8,209 tok/s`** live prefill

We simulated all 7 `b12x` compressed DMA codecs across **all 64 real layers** of `Amazon-FMR/Ergo` (EP8 8-rank split on both Attention and MoE+shared prefill AllReduces, 228-token mixed math/Python/systems prompt, exact BF16 reference `NLL = 1.55284`, `PPL = 4.7249`):

| `B12X_PCIE_DMA_FP8=` | Wire | KL (mean) | KL (max) | Top-1 | Top-5 | ΔPPL | Logit cos |
|---|---:|---:|---:|---:|---:|---:|---:|
| `i8_ring` (per-128-elem INT8 ring) | `0.50×` | `0.009086` | `0.142854` | `95.61%` | `100.00%` | `+0.07812` | `0.999485` |
| `mx_ring` (32-elem UE8M0 E4M3 ring) | `0.50×` | `0.010831` | `0.134519` | `97.37%` | `100.00%` | `-0.00843` | `0.999065` |
| **`ring` (`fp8_ring`, per-128-elem E4M3 ring)** *(recommended / served)* | **`0.50×`** | **`0.007143`** | **`0.059715`** | **`97.37%`** | **`100.00%`** | **`+0.02257`** | **`0.999255`** |
| `i8_a2a` (INT8 all-to-all RS+AG) | `0.50×` | `0.006350` | `0.093231` | `97.37%` | `100.00%` | `-0.03252` | `0.999765` |
| `mx_a2a` (MXFP8 all-to-all RS+AG) | `0.50×` | `0.005925` | `0.029765` | `96.49%` | `100.00%` | `-0.01788` | `0.999359` |
| `i8_ag` (BF16 RS + INT8 AG) | `0.75×` | `0.005877` | `0.049923` | `98.25%` | `100.00%` | `+0.02239` | `0.999363` |
| `mx_ag` (BF16 RS + MXFP8 AG) | `0.75×` | `0.006266` | `0.075813` | `98.25%` | `100.00%` | `-0.03391` | `0.999357` |

**`--mxfp8-projections` 64-layer real-weight fidelity check** (142-token math + code + JSON tool-call prompt, BF16 reference `PPL = 6.6803`):
- `Logit cosine = 0.997596` · `KL(BF16 || MXFP8) = 0.006631` mean / `0.0609` max · `Top-1 = 96.48%` · `Top-5 = 100.00%` · `PPL = 6.6094` (`ΔPPL = -0.0709`).
- Saves `+2.2 GiB/GPU` (`+17.6 GiB` total) for KV cache and speeds up `qkv` up to `1.49×`, `o_proj` up to `2.09×`, and `shared_mlp` up to `1.36×` during prefill.

---

## Step 5 — Serve with `flare run`

First extract your local-development publisher fingerprint from `publisher.json` (created by `ignition export`):

```bash
export PKG_DIR=/core/ergo-tp8-ep8-native-mxfp8-8k
export FLARE_BIN=~/ergo-build/hyperflare-inference/flare-cli/target/release/flare

KEY_FP="$(python3 - "$PKG_DIR/publisher.json" <<'PY'
import hashlib, json, sys
pubs = json.load(open(sys.argv[1]))
p = next(x for x in pubs if x.get("namespace") == "local-development")
print(hashlib.sha256(bytes(p["public_key"])).hexdigest())
PY
)"
echo "Local publisher fingerprint: $KEY_FP"
```

Then start the server (raise `nofile` & `memlock` first, or pass `--ulimit nofile=1048576:1048576 --ulimit memlock=-1:-1` under Docker):

```bash
sudo prlimit --pid=$$ --memlock=unlimited --nofile=1048576:1048576 || ulimit -n 524288
mkdir -p ~/ergo-state

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
"$FLARE_BIN" run "$PKG_DIR/model.safetensors" \
  --offline \
  --gpus 0,1,2,3,4,5,6,7 \
  --publisher-keys "$PKG_DIR/publisher.json" \
  --trust-store ~/ergo-state/trust.json \
  --dangerously-approve-key "$KEY_FP" \
  --dangerously-accept-publisher local-development \
  --max-concurrency 32 \
  --kv-cache-limit memory \
  --lossless-kv-compression off \
  --prefix-cache-memory 128G \
  --prefix-cache-disk-limit 0 \
  --mtp-draft-tokens 8 \
  --mtp-max-verification-token-budget 192 \
  --mtp-adaptive-verification \
  --mtp-adaptive-verification-alpha 1.0 \
  --bypass-performance-check \
  --host 0.0.0.0 --port 8001 \
  --served-model-name ergo
```

> **Flags notes:**
> - **`--lossless-kv-compression off`**: Recommended on multi-GPU PCIe EP8 cores — GPU lossless KV compression reserves a Green Context SM partition that contends with concurrent `DmaAllReduce` during pipelined prefill.
> - `--bypass-performance-check` is only needed on hosts where PCIe Resizable BAR (`EnableResizableBar=0`) is disabled.
> - **Dual-socket NUMA co-tenancy:** If you co-host another RAM-heavy FLARE service on the same machine, explicitly pin each service to its own NUMA node (`--cpuset-cpus` + `--cpuset-mems`, e.g., Ergo on NUMA 1, second service on NUMA 0).

Verify it is healthy:

```bash
curl -s http://127.0.0.1:8001/health
# {"status":"ok"}

curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ergo","messages":[{"role":"user","content":"Reply with OK 2+2=4"}],"max_tokens":64,"temperature":0}'
```

---

## Common pitfalls checklist

1. **`Ergo-dspark` missing**: Must be downloaded separately from `Amazon-FMR/Ergo-dspark` and placed/symlinked at `<MODEL_DIR>/dspark`.
2. **`uv sync` clobbered PR #210**: Always verify `flashinfer.__file__`, `hyperflare_recipes.__file__`, and `ignition.__file__` point to your 3 checked-out PR repos before exporting.
3. **Stale `flare` binary or `invalid tagged JSON tool call` crashes**: Build `flare` with `cargo build --release --manifest-path flare-cli/Cargo.toml` (not `flare/Cargo.toml`, which builds only `libflare.rlib`). Use `NVIDIA/hyperflare-inference` `v0.7.4` (`1204b6d1`) or newer, and include [NVIDIA/hyperflare-inference#923](https://github.com/NVIDIA/hyperflare-inference/pull/923) for long-context agentic tool-calling resilience + `strict: true` tool schema support.
4. **Setting `B12X_PCIE_DMA_FP8=ring` at serve time**: Has no effect at serve time — it **must** be set during `ignition export`.
5. **Passing `--draft-head-quantization mxfp8`**: Unnecessary on Ergo — omitting it shares the already-resident BF16 `weights.head` (`+264 MiB/GPU` saved, exact BF16 draft logits, faster C=16 draft).
6. **`Too many open files (os error 24)` at end of export**: Raise `ulimit -n 1048576` (`>= 65536`) and `memlock=unlimited` before running `ignition export`.
7. **`Cannot allocate memory` from `io_uring`**: Raise `memlock=unlimited` (`--ulimit memlock=-1:-1` in Docker / `LimitMEMLOCK=infinity` in systemd).
8. **Slow 2nd export fear**: Changing `B12X_PCIE_DMA_FP8` (`0` vs `ring` vs `mx_a2a`) reuses ~100% of `b12x` tuning and frozen forwards, completing in **~20–30 minutes**.
