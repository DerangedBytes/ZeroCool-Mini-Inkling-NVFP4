# Zero-Cool-Mini (Inkling 2 Mini NVFP4) — Metal 4 NAX Optimization Recipe for Unsloth Studio

A self-contained, model-scoped Metal 4 NAX optimization recipe for **`Blackfrost-Research/Zero-Cool-Mini`** (Inkling 2 Mini looped-transformer NVFP4) running on **Unsloth Studio** on **Apple Silicon (M5 Max / Metal 4 NAX)**.

Unlocks **~6× faster cold long-context prefill** and **2×–3.2× faster long-context decode** (up to **500K context**), enables native **Q8 KV quantization** for `AttentionSinkKVCache` (47% less KV memory + multi-turn APC prefix caching at 250K–300K), and eliminates unbounded BF16 drafter KV copies — with zero changes to any other model you load in Unsloth Studio.

---

## Verified Benchmark Results (Apple M5 Max, 128 GB, Unsloth Studio `:9390`)

### Cold Prefill & Needle/Ordered-Lot Qualification (`cached_tokens == 0`, 100% PASS)

| Context Depth | Stock Unsloth | Prior `fast` Band-NAX | This Recipe (`final`) | Gain vs `fast` | Decode on Rung | Quality |
|---|---:|---:|---:|---:|---:|---|
| **100K** (`100,345`) | ~300 tok/s | 1,611.10 tok/s | **2,075.42 tok/s** (48.4 s) | **+28.8%** | **61.33 tok/s** | PASS |
| **150K** (`150,349`) | ~280 tok/s | 1,390.85 tok/s | **1,732.53 tok/s** (86.8 s) | **+24.6%** | **57.77 tok/s** | PASS |
| **250K** (`250,336`) | ~240 tok/s | 1,142.22 tok/s | **1,361.96 tok/s** (183.8 s) | **+19.2%** | **66.94 tok/s** | PASS |
| **302K** (`301,818`) | ~220 tok/s | 1,027.13 tok/s | **1,238.62 tok/s** (243.7 s) | **+20.6%** | **79.77 tok/s** | PASS |
| **500K** (`500,346`) | ~180 tok/s | 781.04 tok/s | **896.26 tok/s** (558.3 s) | **+14.8%** | **55.89 tok/s** | PASS |

### Sustained Multi-Turn Real-Work Decode (Visible Tokens Only — Prose, Runnable Python + Sandboxed Tests, Code Revision, KQL/Sigma)

| Context Depth | Unoptimized BF16 Baseline | This Recipe (`final`) | Peak Turn | Multi-Turn APC Cache | Quality |
|---|---:|---:|---:|---|---|
| **250K** (4 turns) | 24.26 tok/s med | **49.47 tok/s med** (**52.46** wtd) | **72.38 tok/s** | `cached=246K–252K` (TTFT `193 s → 13–18 s`) | **4/4 PASS** |
| **300K** (4 turns) | ~20–24 tok/s | **40.74 tok/s med** (**42.74** wtd) | **64.58 tok/s** | `cached=300,000` | **4/4 PASS** |
| **490K** (~500K) | 17.55 tok/s | **41.48 tok/s med** (**43.31** eng) | **43.74 tok/s** | 2.47× faster vs BF16 500K | **PASS** |

### Live End-to-End Agentic Coding + Vision Stress Test (`Checkpoint v1.0`)

Real multi-turn agentic session building an interactive 3-star-system, 30-planet Three.js galaxy explorer from scratch with procedural shaders, camera fly-to navigation, and **9 autonomous screenshot/vision self-correction cycles** (same prompt that ran **3+ hours** and failed on stock Unsloth Studio):

| Metric | Stock Unsloth Studio | Pre-Upgrade (`D8/D9` v0) | **Checkpoint v1.0 (`final`)** |
|---|---|---|---|
| **Task Outcome** | Failed after >3 hours | Halted mid-task (`#34` tool leak) | **Completed cleanly in ~27 min (`55 / 55` turns)** |
| **Server Errors / Tool Leaks / Loops** | N/A | 0 errors · 1 tool leak · 0 loops | **0 errors · 0 tool leaks · 0 loops** |
| **Max Context / Total Output Tokens** | — | `107,245` ctx · `67,581` out tok | **`115,847` ctx · `77,536` out tok** |
| **Cold Turn #1 Prefill (`27.6K` ctx)** | ~300 tok/s (~92 s) | `2,580.5 tok/s` (`12.24 s`) | **`2,568.1 tok/s` (`12.32 s`)** |
| **Vision-Interleaved Text Resumes** | Cold every turn | 3 cycles: `14.5 s`, `44.9 s`, `53.9 s` (`113.3 s`) | **9 cycles: `0.79–1.36 s` (`8.74 s` total — `>6 min` saved!)** |
| **Total Prefill Wait / Decode Share** | — | `184.6 s` (`11.7%` pf / `88.3%` dec) | **`89.3 s` (`5.5%` pf / `94.5%` pure decode!)** |
| **Median Follow-Up Prefill Wait** | — | `1.03 s` (max `53.86 s`) | **`0.85 s`** (sub-second past `100K` ctx) |
| **Monolithic Code-Gen Turn** | — | `18,619` tok @ `38.97 tok/s` | **`40,127` tok @ `53.89 tok/s` (+38% sustained)** |
| **Decode `tok/s` (Med / Mean / Peak)** | ~20 tok/s | `48.84` / `55.45` / `112.45` | **`48.31` / `53.24` / `99.24`** (`99.24 tok/s` @ `104.6K` ctx!) |
| **System Peak RAM (128 GB M5 Max)** | ~75–80 GB | ~53–56 GB | **~53–56 GB** (worker RSS `10.62 GB`, `64–91%` free) |

#### Context-Bucket Breakdown (Checkpoint v1.0 Live Coding + Vision Run)

| Context Bucket | Main Turns | Median Prefill Wait | Median Decode | Peak Decode |
|---|---:|---:|---:|---:|
| **`0K–40K`** | 10 | `0.81 s` | `50.92 tok/s` | **`91.09 tok/s`** |
| **`40K–80K`** | 5 | `0.71 s` | **`65.04 tok/s`** | **`89.65 tok/s`** |
| **`80K–100K`** | 18 | `1.01 s` | `54.39 tok/s` | **`94.04 tok/s`** |
| **`100K–116K`** | 12 | `1.04 s` | `44.41 tok/s` | **`99.24 tok/s`** |

---

## Requirements

- **Hardware:** Apple Silicon Mac with **Metal 4 NAX** (tested on M5 Max 40-core GPU, 128 GB unified memory; ≥64 GB recommended for 250K–500K context).
- **Software:** [Unsloth Studio](https://unsloth.ai) running locally (default `http://127.0.0.1:9390`) with `Blackfrost-Research/Zero-Cool-Mini` downloaded.
- **Dependencies:** Python 3.10+ stdlib only (`recipe.py` requires zero pip installs).

---

## Quickstart

### 1. Install & Load (one command)
Make sure Unsloth Studio is running on port `9390`, then run:

```bash
python3 recipe.py load
```

This will:
1. Install the self-contained Metal 4 NAX kernels into Unsloth Studio's `studio/backend/core/inference/` directory.
2. Idempotently add a 4-line model-scoped hook to `mlx_inference.py` (with an automatic `.zc_stock_bak` backup; zero effect on any other model).
3. Load `Blackfrost-Research/Zero-Cool-Mini` with the verified optimal settings (`524,032` ctx, `n_batch=6000`, `n_ubatch=6000`, `n_parallel=3`, `speculative_type=dspark`, `mlx_kv_quant="8"`).
4. Run live GPU numerical parity self-tests on activation and confirm `hook_activation: "active"`.

### 2. Optional: Pure Lossless BF16 Profile (No Q8 KV)
If you prefer 100% lossless BF16 KV cache (keeping all Metal 4 NAX prefill/decode kernels, BF16 LM head, and lossless DSpark 8K drafter window):

```bash
python3 recipe.py load --profile lossless-bf16 --force-reload
```

### 3. Monitor Live Agent / Harness Traffic (Read-Only)
Watch real-time prefill speed, decode speed, TTFT, and APC prompt-cache hits while running an external agent/harness:

```bash
python3 recipe.py monitor --log live-telemetry.jsonl
```

### 4. Status, Unload, and Clean Uninstall (Rollback to Stock)
```bash
python3 recipe.py status      # Check active worker PID, profile, and verified flags
python3 recipe.py unload      # Cleanly unload Zero-Cool-Mini (refuses if requests are active)
python3 recipe.py uninstall   # Remove all recipe files and restore stock mlx_inference.py
```

---

## What's Inside the Recipe (`profiles/final.json`)

| Lever | Component | What It Does | Impact |
|---|---|---|---|
| **Band-NAX Prefill** | `kernels/_zc_band_nax.py` | Metal 4 NAX fused banded full & sliding-window prefill attention with integrated attention sink | Core 5× prefill jump over dense mask SDPA |
| **`P1_bf16_bias`** | `kernels/_zc_visible_band.py` | Direct BF16 transposed relative bias (`r_t @ proj`), bit-exact (`0.0` err) | +1.5% prefill, saves ~75 GB/chunk |
| **`P3_prefill_kernels`** | `kernels/_zc_visible_band.py` | General-length `prepare_attention_heads`, channel-coalesced tiled `ShortConvolution`, compiled `gate_out`, fused `MessageController` | +9.6% prefill |
| **`P5_attn_res_dconv`** | `kernels/_zc_visible_band.py` | Single-pass fused `AttentionResidual` (cached normalized blocks, `7.1e-7` vs FP64) + tiled `DynamicShortConvolution` (`0.0` err) | +3.9% prefill |
| **`D1_decode_attn`** | `kernels/_zc_decode_kernels.py` | Metal 4 NAX Split-K GQA decode/verify on the 8 full-attention visits (`4.71 ms → 2.16 ms` BF16 @ 250K, zero dense mask) | −35 ms/round lossless |
| **`D2_bf16_lm_head`** | `kernels/_zc_decode_kernels.py` | Vectorized 64-bit BF16-weight FP32-accumulating LM head + fused softcap + vocab trim | 2.2× faster @ `L=1`, frees **1.85 GB** RAM |
| **`D3_q8_kv`** | `kernels/_zc_decode_kernels.py` | Group-32 symmetric INT8 + FP16-scale `AgyQ8AttentionSinkKVCache` + zero-copy two-buffer append (`flushes=0`) + 2-warp cooperative Q8 NAX Split-K (`1.97 ms` @ 250K, `3.64 ms` @ 500K) + 1-pass 128-bit dequant before BF16 NAX prefill + full `AgyQ8BatchKVCache` `merge`/`extract` for `parallel_slots > 1` | **−47% KV RAM**, unlocks 250K–300K APC caching, **3.2×–4.4×** faster long-context attention, verified `B=3` concurrent batching |
| **`D7_dspark_window`** | `kernels/_zc_visible_band.py` | Bounds `inkling2_dspark`'s full-attention draft `KVCache()` to an 8K sliding window (100% lossless via full-context target verification) | Eliminates ~30 ms/round 490K drafter KV copy (**+53% @ 490K**, **+29% cold 250K**) |
| **`D8_apc_replay_prefix`** | `kernels/_zc_visible_band.py` | Model-scoped APC replay-prefix reuse on `VLMPromptSnapshotStore._lookup` (`0 < n < len(token_ids)`) + **vision-call APC protection** on `_vlm_batch_row_cache` (lets separate image/vision tool calls prefill cold on the same Q8 KV layout without calling `store.clear()` / `retain_key()` and wiping unrelated 30K–190K text snapshots) | **4.04× faster cumulative multi-turn TTFT** (`17.26 s → 4.27 s`, peak **5.69×**); **67× faster text resume after `B=2` vision calls** (`23.47 s → 0.35 s` at 55K ctx, `cached=55,124/55,145`) |
| **`D9_sampling_defaults`** | `kernels/_zc_visible_band.py` | Aligns Studio's generic `0.7 / 0.0` fallback with Zero-Cool-Mini's `generation_config.json` (`temperature: 1.0`) + gentle **`presence_penalty: 0.1`** with **all 60 special/tool control tokens (`id >= 199998`) exempt**, `history_only` preserved across `_row_logits_processors`, and **1-token trimmed speculative history** in `unsloth_zoo` `_Row` (eliminating 100K–190K prompt copies × 6–16 verify positions/step) | Eliminates 120K+ thinking repetition attractors (`max_rep=1`), never penalizes tool/message delimiters, and removes long-context penalty copy overhead (**`47.06 tok/s`** at 55K ctx) |
| **`D10_inkling_tool_healing`** | `kernels/_zc_visible_band.py` | Hardens `InklingMessageNormalizer._consume()` so `<|content_invoke_tool_json|>` emitted in `"text"` state (e.g. accidentally preceded by `<|content_text|>`) transitions cleanly to `"tool"` state, preserves `<|end_message|>` for `StreamToolCallHealer`, and strips `<|message_model|><name>` between parallel calls (verified by activation self-test) | Prevents mid-task raw `<|content_invoke_tool_json|>` / `<|message_model|>` leaks on multi-tool parallel turns |

---

## Memory, Power & Telemetry Notes

- **~25 GB lower peak RAM & lower power on Apple Silicon:** Combining Q8 KV + Q8 APC snapshots (`D3_q8_kv`), an 8K bounded drafter KV (`D7_dspark_window`), and fused in-register/SRAM Metal 4 NAX kernels (`P3` / `D1`, avoiding multi-GB intermediate BF16 attention/dequant scratch pools) drops typical live agent memory from **~75–80 GB** down to **~53–56 GB** on a 128 GB M5 Max while running **100% on Metal GPU / NAX**. Moving half the KV bytes across unified memory and executing attention on high ops/watt NAX matrix units also noticeably reduces sustained power draw.
- **Why Studio's `prompt_tok_per_sec` looks `< 1,000 tok/s` on APC-cached follow-up turns:** On cold / large-delta prefills (`18K–100K` tokens), the NAX prefill kernels run at **1,700–2,580 tok/s**. On incremental `D8` APC-cached follow-up turns, only `20–900` *new* tokens are prefilled while `30K–190K` tokens come straight from cache; because Studio divides only the tiny uncached delta by total turn prefill latency (`~0.15–1.0 s`, dominated by fixed template/restore + 8-layer KV read), `prompt_tok_per_sec` can display `70–950 tok/s` even though the entire 100K-token turn is ready in **< 1 second** (effective `>100,000 tok/s`).

---

## Troubleshooting & Safety Notes

- **Unsloth Studio updates:** If an Unsloth Studio update overwrites `mlx_inference.py`, simply re-run `python3 recipe.py load --force-reload` to re-apply the hook cleanly.
- **Activation self-tests:** On every load, `_zc_visible_band.py` runs GPU numerical parity checks before patching attention/LM-head modules and writes a proof JSON to `~/.unsloth/studio/recipes/zero-cool-mini/worker-<pid>.json`. If an unsupported model shape or runtime incompatibility is detected, it refuses to patch rather than silently corrupting outputs.
- **Custom Studio path or port:** Pass `--studio-root /path/to/unsloth_studio` or `--port <PORT>` to any subcommand.

---

## Licenses

- Recipe scripts and Phase 1/2 optimization kernels: **MIT License** (see [LICENSE](LICENSE)).
- Third-party kernel primitives (MLX Steel NAX, vLLM Inkling 2 DSpark references): see [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).
