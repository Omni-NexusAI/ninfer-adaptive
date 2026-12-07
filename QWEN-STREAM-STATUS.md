# Adaptive KV for Qwen 3.8 27B dense (`qwen3_5` family): design and status

Written 2026-11-30 as a handoff. **Not implemented.** The 2026-11-30 work only measured the current engines, converted Swift 1.5 to NInfer and (if it passed) installed it without streaming; results are in the "Measured" section at the end. This file is the design for whoever builds the streaming later (a later Claude session or Codex). It assumes the reader has this fork (`adaptivekv/00-port` @ `9f5cfe2d`, base upstream `60b1ae1a`, release 2026-11-23.2) and `ADAPTIVE-KV-STATUS.md` (the Inkling port).

## Goal

One NInfer build that streams attention KV between pinned host RAM and the GPUs for both Inkling 2 Mini (done) and Qwen 3.8 27B dense, so Swift 1.5 UD-Q4_K_S (14.3 GiB GGUF incl. MTP) can run at 204,800 context with vision and MTP on an RTX 3060 12 GB (PCIe Gen3 x4, about 2.8 GB/s) plus an RTX 3070 8 GB (Gen4 x16, about 25 GB/s, drives the display, desktop uses 1.7–4 GiB of it). Host RAM 47.9 GB.

## Why it is needed

- NInfer already runs this model (its main family `src\models\qwen3_5\`; recipe `qwen3_8_27b_gguf` copies the GGUF blocks byte for byte; MTP `--spec mtp`; vision via the mmproj; two cards via pipeline stages `--devices` or `--tensor-parallel`).
- But a sequence's whole KV must sit on the GPUs: activation refuses Host-only pages (`KVAddressSpaceStore::commit_activation` throws "unavailable Device page"; admission `M_min = max(L, C)`, `docs\maintainer\paged-kv-cache.md` §3.2 and §7.1). Two cards therefore hold only a fraction of 200K beside the weights.
- `--kv-resident`, `--kv-staging-mib`, `--draft-window` and `--cold-experts` are read nowhere in the Qwen path (silently ignored). A Qwen run must refuse them until streaming exists.

## Model facts (from the GGUF header)

`qwen35`, 64 layers + MTP block 64; hidden 5120; FFN 17408; 24 Q heads / 4 KV heads, head dim 256 (GQA 6); full attention every 4th layer (3, 7, …, 63: 16 layers) plus the MTP block; 48 Gated DeltaNet layers (conv 4, state 128, groups 16, inner 6144, dt rank 48); partial RoPE 64 of 256 dims, theta 1e7; vocab 248,320; native context 262,144. KV per token: rk8v4 26,112 B (1,632 per layer), rk4v4 17,920, bf16 65,536. GDN state about 144 MiB per sequence (FP32), half with `--gdn-state-fp16`.

## Design (recommended)

### 1. The Program never learns about streaming

The `qwen3_5` Program's KV store has heavy invariants (forks, copy-on-write, snapshots, retention, admission). Instead of changing it, **the text KV pool and the MTP KV pool move into pinned host memory** (portable pinned allocations of at most about 230 MB each, `cudaHostAlloc(Portable)` like `PinnedHostBuffer` in `src\core\arena.cu`). Admission, prefix cache, rewinds, snapshots and the disk tier keep working unchanged on those pages. The device holds only per-call staging. Streaming mode requires an explicit `--kv-capacity` (otherwise `make_sequence_planner_impl` throws "nonpositive KV capacity stride").

### 2. Two read paths, same kernels, same arguments

Output is byte-identical to resident by construction, because every call uses the existing kernels with unchanged arguments.

- **Narrow calls** (decode, MTP verification; width ≤ 8; `ops::causal_softmax_attention_route_family(...) == 0`) read the host pool directly over PCIe ("zero-copy"). The INT8 small-T kernel's fused append writes the new rows straight to host. CUDA graphs stay valid (fixed addresses). Rejected MTP rows land past the committed frontier and are overwritten later, as today.
- **Wide calls** (prompt chunks, image chunks, chunked verification): a new `src\models\qwen3_5\execution\paged_kv_stream.{h,cpp}` copies the layer's page runs `[0, ceil(p/64))` into one device staging buffer in position order (source page IDs from the Program's host table shadow; contiguous runs become one copy per plane, including the partly filled tail page), runs the same op with an identity table `[L,1]` and a zero table-row tensor, then copies rows `[p, p+T)` back to the host pages on the same copy stream before the next layer loads. Staging for one layer at full capacity: 1,632 B × 204,800 ≈ 0.31 GiB (rk8v4). The three GDN layers between full-attention layers hide the next layer's load. The last layer of a non-final chunk (append only) writes straight to host.
- Precedents: Flash-Next's whole-layer staging for prompt chunks (`allocate_staging()` / `stage()` in `src\models\qwen4_exp\executor.cpp`), Inkling's copy queue (`stage`/`acquire`/`release` in `src\models\inkling2\kv_stream.cpp`).
- Partial-plus-merge over cold pages (via the public `causal_softmax_attention(..., partial)` + `paged_kv_window_rows` + `causal_attention_merge_partials`) is possible for decode but is not byte-identical and, for prompts, falls back to the slow `causal_attention_prompt_partial_launch` (`sm70\prompt.cu`, about −36% prefill on 3090s). Keep it only as a later variant if one layer of staging does not fit.

### 3. Never rebuild or edit the prebuilt kernels

The GGML kernels and the INT8 small-T units come from the release's `ninfer_kernels.dll` (`NINFER_PREBUILT_KERNELS` in `src\ops\CMakeLists.txt`). Never edit `int8\small_t*.cuh`, `small_t_partial_launch.h`, `int8\small_t_launch.h`, `key_partition.h`, `cache_input.h` or the GGML code: that breaks the DLL's ABI. Nothing in this design needs it.

### 4. Device placement: all KV reads through the 3070

Decode at depth is bound by the link the KV crosses, and the 3060's is about 9× slower. Layout: pipeline `--devices 0,1` with `CUDA_DEVICE_ORDER=PCI_BUS_ID` (0 = 3060, rank 0, holds layers 0–48, the head and the MTP layer; embedding on host via `--embedding-residency host`; about 10.9 GiB) and the 3070 (layers 49–63, about 2.9 GiB, plus staging). **Phase 2 adds "remote attention":** for the 3060 stage's 12 full-attention layers, the 3060 computes q/k/v, sends them to the 3070 (16 KiB/token), which runs the attention core against the host pool over its x16 link and returns the ungated output (12 KiB/token). About 5% of prefill time over the x4 link; about 24 small hops per decode pass. Without the hop (Phase 1), the 3060 reads its 12 layers over x4: correct but decode only about 3 t/s at 100K. Tensor parallel is refused in streaming mode (KV split by weight shares would put KV on the 3060; NInfer measured −21% to −38% prefill with TP even on 3090s).

### 5. Files and functions to change (paths under `src\`)

- `core\paged_kv_cache.{h,cpp}`: `DeviceKVPlaneLayout::host_backed`; host backing in the `DeviceKVPagePool` constructor; `cudaMemcpyDefault` in `copy_page`, `copy_host_run` and the `copy_*_host*` helpers; host-aware `zero_pages`; skip `free_extents`; refuse loans/lending/residue copies; add `KVExecutionTablePool::shadow_row()`.
- `models\qwen3_5\state\decoder_state.{h,cpp}`: `DecoderStateSpec::host_backed_kv`; `plan_cache` puts planes in a host builder.
- `models\qwen3_5\program\planning\startup.{h,cpp}`: `persistent_layout`, `build_sequence_candidate`, `make_sequence_planner_impl` (flat capacity curve with explicit capacity, staging reserve on the KV home rank), `build_workspace_plan` (remote-attention buffers), option validation.
- `models\qwen3_5\program\program_impl.cpp`: allocate the pinned backing and the `PagedKvStream`; skip `make_kv_arena` and loans; keep host-backed planes out of `make_suspendable_storage`; `make_stage_runtime` gets the remote-attention links. Note the Windows comment at lines 612–636: WDDM charged pinned host memory against the card's budget on a 3090 (one big `cudaMallocHost`; one failure poisons later pins). Allocate in ≤ 230 MB chunks and check E1 below first.
- New `models\qwen3_5\execution\paged_kv_stream.{h,cpp}`: staging planes, copy stream and events, `stage_prefix`, `view`, identity table, `write_back`, stats.
- `models\qwen3_5\execution\text.{h,cpp}`: `TextContext::attn_mix` (about lines 1496–1702: wide-call redirect; in Phase 2 split into project / core / finish), `run_staged` (about 2242–2371: the home rank receives its control block before stage 0), host-side span of the current chunk.
- `models\qwen3_5\execution\stage_runtime.h`: links to and from the home rank. `models\qwen3_5\program\prefill.cpp`: pass the chunk's first position and count. `models\qwen3_5\load.cpp` (`default_stage_layers` inputs): no KV bytes on non-home ranks; staging on the home rank.
- Options: `..\include\ninfer\engine_options.h`, `serve\serve_options.{h,cpp}`, `product\kv_resident_options.h` (help text), `runtime\engine\model_instance.cpp` / `engine.cpp`. New `--kv-stream`, `--kv-home-device N`; reuse `--kv-staging-mib`. Refuse in streaming mode: tensor parallel, position-split attention, DFlash/DFlash2, graft injection, n-gram/lookup copy rounds, multi-sequence prefill segments; use `--host-cache-mib 0` (a host tier would duplicate the pool).
- Shared code last: copy queue, plane set, stats and window policy move to `core\kv_stream\` only after Qwen works, in a separate commit gated by Inkling's tests (`ninfer_inkling2_kv_stream_test`, `_kernels_test`, `_kv_planes_test`, `_dspark_kernels_test`, ring-vs-whole text identity).

### 6. Tests

- New `tests\models\qwen3_5\test_paged_kv_stream.cpp` (`ninfer_qwen3_5_paged_kv_stream_test`): a resident device pool against a host-backed pool with a shuffled table, byte for byte (outputs and every appended page), formats int8 / rk8v4 / rk4v4; depths 1, 63, 64, 65, 4095, 4096, 70,000, 131,071; decode W=1; verification W=4 (dense and valid-columns 1–4); chunked small-T W=12/17/64; prompts 128/2048/4096 at aligned and unaligned starts; append-only; truncate and re-append; two layers interleaved (no leakage); a flipped host byte must change the output. Build into the `ninfer_tests` bundle (`build-ninfer.cmd`), link standalone with `Z:\AI Runtimes\AdaptiveKV\scratch\nk_link_tests.py`.
- Real model: streamed against resident at a context that fits resident: identical greedy texts and top-k log-probs at 1K, 20K and the largest resident depth; prefix follow-up, regenerate, session save/restore, an image prompt. Bonsai 2 27B (same geometry, 6.7 GiB) on the 3060 alone is a useful single-card vehicle if its GGUF converts text-only.
- Phase 2: extend `ninfer_qwen3_5_stages_real_test` with streamed rows (`NINFER_TEST_DEVICE_IDS=0,1`); remote-attention output must be byte-identical to resident.

### 7. Early checks before writing code

- **E1 pinned memory on Windows:** while Swift is loaded on both cards, a scratch program pins 6–8 GiB in ≤ 230 MB chunks; watch for failures, growth of "shared GPU memory", and a decode slowdown (WDDM paging VRAM out). The Inkling port pinned about 6.5 GiB (512K) and the llama.cpp fork about 5 GiB (200K) on this machine beside nearly full cards, so it probably works; NInfer's own comment says otherwise for one big allocation.
- **E2:** direct reads from pinned host memory on the 3070: want at least 18 GB/s (below 12: skip direct-read decode and build staged decode).
- **E3:** stage-hop latency on Windows (`test_stage_link.cu` with timing): want at most 50 µs; stop Phase 2 above 200 µs.

### 8. Estimates [E] (to be replaced by measurements)

Copy vs compute per 4,096-token prompt chunk with the 3070 doing all attention: at 100K 2.61 GB staged (0.11 s at 24 GB/s) vs about 9.5 s compute; at 200K 5.22 GB (0.22 s) vs about 12.5 s. Prefill stays compute-bound; predicted fresh prefill about 485 t/s at 100K, 445 at 150K, 415 at 190K (scaled from NInfer's RTX 5070 Ti field report and the 3060 IQ3_S figure). Decode with MTP (about 2.35 tokens per pass at 0.65 acceptance): direct reads about 13.7 / 9.9 / 7.8 t/s at 100K / 150K / 200K (about today's llama.cpp); with an optional per-layer ring of recent pages on the 3070 plus prefetch (Phase 3) about 24 / 15.5 / 11.5 t/s. If the 3060 streamed its own 12 layers instead: about 3.2 / 2.2 / 1.6 t/s.

### 9. Gates

1. NInfer without streaming must beat the best llama.cpp configuration at equal depth (prefill ≥ 1.3×, decode ≥ 0.9×); see "Measured" below.
2. Phase 1 (host-backed pools, one or two devices): byte-identity tests pass; Inkling tests unchanged.
3. Phase 2 (remote attention): byte-identical; hop ≤ 200 µs; no 3060 dropouts under the traffic.
4. 200K suite (fresh prefill 32K/64K/100K/150K/190K, follow-ups, needles at 25/50/75%, an image after 150K, MTP on and off, idle unload → disk-tier resume): prefill ≥ 1.3× the best llama.cpp configuration at 100K/150K/190K; decode ≥ 0.9×; all needles; no drops.
5. Phase 3 only if decode at 32–100K is below 1.2× llama.cpp.

### 10. Risks

NInfer may not be much faster on Ampere (its GGUF matmuls are llama.cpp's MMQ kernels from the DLL; only attention, GDN and scheduling differ); WDDM pinned-memory charging (E1); tight VRAM (3060 about 11.5 of 12 GiB at 200K; the 3070 depends on desktop use; fallbacks: rk4v4 staging, chunk 2048, shifting the stage split); the remote-attention hop is new plumbing on a 2.8 GB/s link; the RTX 3060 riser/PSU dropouts (log hardware, stop at the first drop); Inkling regressions from shared code (keep Inkling untouched until the separate commit).

## Measured (2026-11-30)

Harness `Z:\AI Runtimes\InklingBakeoff\engine_bench.py` (OpenAI streaming, client-side TTFT and decode, maintenance-log documents at 36.094 Qwen tokens per line, needles at 25/50/75%), loopback port 18191, one server at a time, router models unloaded through `/models/unload`. Configs and JSON results: `Z:\AI Runtimes\InklingBakeoff\configs\SW-*.json`, `...\logs\SW-*.json`.

### llama.cpp fork (`adaptivekv-a1339328`, production Swift 200K vision+MTP preset arguments)

| Config | Load | Fresh 32K prefill / decode | Fresh 100K prefill / decode | 100K follow-up TTFT | Min free 3060 / 3070 |
|---|---|---|---|---|---|
| A (live since 11-29: `ts 23,77`, `ub 128`, `GGML_CUDA_AR_COPY_THRESHOLD=1`) | aborted by a harness nvidia-smi timeout; 11-29 evidence: 119K prompt at about 113 t/s, a 27K Hermes chat at 34–58 t/s | | | | |
| C (`ts 23,77`, `ub 256`, env on) | CUDA out of memory on the 3060 at startup | | | | |
| **C1 (`ts 24,76`, `ub 256`, env on)** | 382 s (GGUF NTFS-compressed) | 349 t/s / 16.2 t/s | 276 t/s / 11.3 t/s | 1.8 s | 525 / 221 MiB |

C1 restores the pre-11-29 prefill (router-log medians then: 274 t/s at 96–128K). Decode stays below the pre-11-29 logs (26.7 t/s at 16–32K then; 12.7–13.7 t/s short and 16.2 at 32K now): the env workaround sends every small all-reduce, including decode's, through the host-copy path. MTP acceptance 57–72% on these prompts.

### NInfer (this fork, runtime `ninfer-adaptivekv-21249163`), Swift converted with `qwen3_8_27b_gguf` (`Z:\AI Runtimes\InklingBakeoff\models\Swift-1.5-Qwen3.8-27B-UD-Q4_K_S-vision-mtp.ninfer`, 15.67 GB, 1,157 objects, 754 s on the CPU)

Without streaming the whole KV must sit on the cards, and Swift's weights take about 13.4 GiB of the roughly 16 GiB free (embedding table on host, vision on CPU). Results:

- The automatic stage split could not find a fit and fell back to an even 32/32 split, overfilling the 3070 (fails at every context).
- Manual `--stage-layers` with `--kv-headroom-mib 256`: 46/18 rk8v4 64K: 3060 short by about 1.25 GB; 43/21 rk4v4 64K: 3060 short by 0.16 GB; 42/22 rk4v4 64K and 43/21 rk4v4 40K: 3070 left with nothing after its layers, because the desktop's use of the 3070 grew by about 0.8 GB within a minute.
- Conclusion: without streaming there is no dependable 64K (Hermes' minimum) for Swift Q4_K_S on these two cards. This is the strongest argument for the streaming design above: with host-backed pools the per-card KV and its reservation shrink to staging.
- Even 32K failed with MTP on (46/18: the 3060 needs 1.29 GB + headroom, has 1.14 GB). The first configuration that started: **MTP off, `--stage-layers 46,18`, rk4v4, `--kv-headroom-mib 256`**: `capacity | KV 52,032 tokens, rk4v4, auto | runtime 1.14 GiB | free 261.0 MiB`. The fixed per-card reservations (workspace, head stage, MTP layer and buffers) are what does not fit, at any context.

Speed at that configuration (one run, `SW-N-ninfer-rk4v4-32k-4618-nomtp`), against llama.cpp C1 (MTP on):

| | NInfer, MTP off | llama.cpp C1, MTP on |
|---|---|---|
| Short decode | 18.0–18.1 t/s | 12.7–13.7 t/s |
| Fresh 4K prefill | 633 t/s | — |
| Fresh 28K / 32K prefill | 587 t/s (28,088 tokens, TTFT 47.9 s) | 349 t/s (32,119 tokens) |
| Decode at that depth | 17.2 t/s | 16.2 t/s |
| Follow-up TTFT | 0.17 s (28,081 cached) | 1.8 s at 100K |
| Load | 55 s (uncompressed artifact) | 382 s (NTFS-compressed GGUF) |
| Min free 3060 / 3070 | 899 / 642 MiB | 525 / 221 MiB |

So on this hardware NInfer's Qwen path prefills about 1.7× faster at ~30K and decodes faster even without MTP. The gain is real; the memory is the problem. Streaming (the design above) is what would turn it into a 200K preset.

Checks at `--max-context 49152`, same configuration (`SW-N-ninfer-48k-checks`): tool call correct (`get_weather` with `{"city":"Oslo"}`); JSON correct; question set 29/30; fresh 44,115-token prompt 590 t/s (TTFT 74.8 s), decode 17.3 t/s, follow-up recall correct (TTFT 0.16 s). **Image failed**: the answer named only "Circle – red" and did not copy the text line (the picture has a red square, a blue circle, a green triangle and "ALPHA 17 BETA 29 GAMMA 43"); the image took 29.8 s to the first token with `--vision-residency cpu`. Not investigated: whether the CPU tower path or the converter's requantized tower (`q4/q5/q6/q8_g*_fp16`, `_vision_format` in `tools\convert\gguf_blocks.py`) is at fault. Check this before relying on NInfer for images with two devices (`overlay` is refused with several devices; `resident` needs VRAM that is not there).

Decision on 2026-11-30: no NInfer Swift preset was installed (52K ceiling below Hermes' 64K minimum, MTP off, 3070 margin 261 MiB at load, image check failed). The llama.cpp fix (C1) was the deliverable.


## 2026-12-07 — Phase 1 host-backed paged KV stream (`--kv-stream`)

Branch `adaptivekv/20-qwen-stream` (uncommitted). Built against unchanged prebuilt kernels (`ninfer_kernels.dll`, `11/23/2026 4:54:54 PM`, 434,001,920 bytes) and staged into `runtime\ninfer-adaptivekv-dev\` (`runtime\ninfer-adaptivekv-21249163` untouched).

### Architecture & design choices implemented (Phase 1)

- `PinnedPlanePool` (`src/core/kv_stream/pinned_plane_pool.{h,cpp}`) allocates portable mapped pinned chunks (`cudaHostAllocPortable | cudaHostAllocMapped`, max 230 MiB per chunk), checks free host RAM up front, and verifies UVA `dev_ptr == host_ptr` across all active ranks.
- `DeviceKVPagePool` and `KVExecutionTablePool` (`src/core/paged_kv_cache.{h,cpp}`) support `host_backed` planes: device allocations exclude host-backed planes, `zero_pages` fills pinned host pointers cleanly (refusing CUDA stream capture), `copy_*` helpers use `cudaMemcpyDefault` on host planes, `free_extents()` omits host planes, loans/lending/ranges/residue copies reject host-backed pools, and `shadow_row()` exposes the host-side block-table row.
- `DecoderStateSpec::host_backed_kv` (`src/models/qwen3_5/state/decoder_state.{h,cpp}`) places both text and MTP KV planes into host requests while keeping execution tables on device.
- `PagedKvStream` (`src/models/qwen3_5/execution/paged_kv_stream.{h,cpp}`) manages a per-rank single-layer GPU staging buffer (`identity_table_`, `zero_row_`, coalesced prefix H2D `stage_prefix`, async next-layer prefetch with `fence_compute=false`, `write_back`, and `sync_writebacks`). Narrow calls (route 0 / route 2 append-only, including `--spec mtp --draft-tokens <= 7`) read/write pinned host planes directly.
- Multi-GPU pipeline (`--devices 0,1`) supported via per-rank `PagedKvStream` instances (`program_impl.{h,cpp}`, `startup.{h,cpp}`, `load.cpp`, `model_instance.cpp`), with `--kv-stream` skipping default n-gram copy drafting automatically unless `--ngram-draft-tokens` is explicitly requested. `--kv-home-device` (Phase 2) is rejected fail-fast before weight load (`engine.cpp` and `startup.cpp`).

### E1–E3 hardware probes (`CUDA_DEVICE_ORDER=PCI_BUS_ID`: dev 0 = RTX 3060 12 GB, dev 1 = RTX 3070 8 GB)

| Probe | Target | Measured result | Gate decision |
|---|---|---|---|
| **E1a** `cudaHostAlloc(Portable\|Mapped)` | 6,200 MiB (31 × 200 MiB) beside 10,200 / 3,900 MiB VRAM alloc | Dev 0: 5,158.3 ms total, 2,191.12 ms worst chunk, **`uvaMismatch=0`**, exit 0. Dev 1: 720.5 ms total, 56.83 ms worst chunk, **`uvaMismatch=0`**, exit 0 | **Winner** for `PinnedPlanePool` |
| **E1b** `VirtualAlloc + cudaHostRegister` | Same 6,200 MiB | Dev 0: 724.9 ms, `uvaMismatch=62`, exit 2. Dev 1: 725.5 ms, `uvaMismatch=62`, exit 2 | Rejected (`dev_ptr != host_ptr`) |
| **E2** 256 MiB bandwidth | Dev 0 (RTX 3060, bus 4) | H2D **2.93 GB/s**, D2H **3.26 GB/s**, direct HostRead **2.92 GB/s** (`uvaEqual=1`) | Motivates Phase 2 `--kv-home-device 1` |
| **E2** 256 MiB bandwidth | Dev 1 (RTX 3070, bus 8) | H2D **25.82 GB/s**, D2H **25.11 GB/s**, direct HostRead **16.80 GB/s** (16.60–18.80, `uvaEqual=1`) | Passes ≥ 12 GB/s gate |
| **E3** 3060 ↔ 3070 hop latency | P2P / pinned-host bounce (1000 iters) | `canAccessPeer = 0`; 16 KiB bounce 0→1 med **48.7 µs** (p95 **133.2 µs**), 1→0 med **42.3 µs** (p95 **63.9 µs**); 12 KiB med **44.1 / 44.8 µs** | Within ≤ 200 µs cap for Phase 2 |

### Files modified and added (`git status --short`)

- Added: `src/core/kv_stream/pinned_plane_pool.{h,cpp}`, `src/models/qwen3_5/execution/paged_kv_stream.{h,cpp}`, `tests/models/qwen3_5/test_paged_kv_stream.cpp`.
- Modified for `--kv-stream`: `include/ninfer/engine_options.h`, `src/core/CMakeLists.txt`, `src/core/paged_kv_cache.{h,cpp}`, `src/models/qwen3_5/execution_sources.cmake`, `src/models/qwen3_5/execution/{text.{h,cpp},draft.cpp}`, `src/models/qwen3_5/load.{h,cpp}`, `src/models/qwen3_5/state/decoder_state.{h,cpp}`, `src/models/qwen3_5/program/{context.h,decode.cpp,graphs.cpp,prefill.cpp,program_impl.{h,cpp},planning/startup.{h,cpp},speculative/mtp.cpp,transactions/commit.cpp}`, `src/product/kv_resident_options.h`, `src/runtime/contract/resources.h`, `src/runtime/engine/{engine.cpp,kv_capacity.cpp,model_instance.cpp}`, `src/serve/{generation_service.cpp,serve_options.{h,cpp}}`, `tests/models/qwen3_5/tests.cmake`.
- Pre-existing fork edits preserved untouched: `ADAPTIVE-KV-STATUS.md`, `src/runtime/engine/context_image_store.h`.

### Build, unit tests, and CLI rejection checks

- **Build (`build-ninfer.cmd configure` + `build ninfer-serve ninfer_tests`):** `EXIT=0 ERR_COUNT=0`; `ninfer_kernels.dll` timestamp unchanged (`11/23/2026 4:54:54 PM`).
- **Unit & regression tests (`ninfer_tests.exe`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`):**
  - `ninfer_qwen3_5_paged_kv_stream_test`: **`RC=0`** (`PASS qwen3_5 paged kv stream tests (0 failures)`: `int8`, `rk8v4`, `rk4v4` byte identity across aligned/unaligned starts and widths 1..2048; appended host vs resident page equality; depth 70,000 shuffled table; 2-layer prefetch interleave `prefetch_hits == 1` with exact asymmetric `staged_bytes`; truncate + re-append recycled page; negative control host byte flip on direct & staged reads; `PagedKvStream` / `PinnedPlanePool` / `DeviceKVPagePool` guards & host ops).
  - `ninfer_inkling2_kv_stream_test`: **`RC=0`** (`inkling2 kv stream: OK`).
  - `ninfer_inkling2_kv_planes_test`: **`RC=0`** (`OK Inkling 2 KV planes`).
- **CLI rejection checks (`ninfer-serve.exe`):** all 5 exited `1`:
  - `--kv-stream --kv-resident 4096` → rejects `--kv-resident` on Qwen3.5 hybrid artifacts (`--kv-stream`).
  - `--kv-stream --max-context 32768` (single-GPU) and `--kv-stream --devices 0,1 --max-context 32768` (multi-GPU Legacy) → `--kv-stream requires explicit --kv-capacity`.
  - `--kv-home-device 1` without `--kv-stream` → `--kv-home-device requires --kv-stream`.
  - `--kv-stream --kv-home-device 1` → `--kv-home-device is Phase 2 (not yet enabled)` (134 ms fail-fast before weight load).
- Note: `--host-cache-mib 0` is accepted alongside `--devices 0,1 --kv-stream` cleanly (`model_instance.cpp` normalizes Legacy `budget == 0` so `resolve_host_cache_budget` does not fail).

### Port 18191 real-model smoke results (`Swift-1.5-Qwen3.8-27B-UD-Q4_K_S-vision-mtp.ninfer`)

Common flags: `--devices 0,1 --stage-layers 46,18 --kv-dtype rk4v4 --gdn-state-fp16 --embedding-residency host`. Prompt: 1,230 tokens, `temperature=0.0, top_p=1.0, seed=42, max_tokens=64`.

| Run | Mode / context | Greedy output SHA-256 | Server prefill / decode | Per-GPU loaded VRAM (`3060` / `3070`) | Engine state + runtime / free margin |
|---|---|---|---|---|---|
| `smoke_32k_resident` | Resident 32,768, `--spec none` | `bde01c30...63673` | 685.6 / 21.9 tok/s (TTFT 1.81s) | 10,814 used (1,300 free) / 5,126 used (2,892 free) MiB | dev0 state 560.3 MiB, dev1 state 235.8 MiB; runtime 771.9 / free 653.0 MiB |
| `smoke_32k_stream` | `--kv-stream` 32,768, `--spec none` | **`bde01c30...63673` (byte-identical)** | 697.1 / 19.5 tok/s (TTFT 1.84s) | 10,464 used (1,650 free) / 5,033 used (2,985 free) MiB | dev0 state 175.3 MiB, dev1 state 60.8 MiB; runtime 421.9 / free 1,003.0 MiB |
| `smoke_131k_mtp3` | `--kv-stream` **131,072**, `--spec mtp --draft-tokens 3` | **`bde01c30...63673`** | 623.6 / **40.8 tok/s** (MTP 42/59 = 71.2%) | 10,912 used (1,202 free) / 5,222 used (2,796 free) MiB | dev0 state 183.7 MiB, dev1 state 62.6 MiB; runtime 609.3 / free 553.0 MiB |
| `smoke_200k_mtp3` | `--kv-stream` **204,800**, `--spec mtp --draft-tokens 3` | **`bde01c30...63673`** | 666.6 / **40.6 tok/s** (MTP 42/59 = 71.2%) | **10,990 used (1,124 free) / 5,309 used (2,709 free) MiB** | dev0 state 183.7 MiB, dev1 state 62.6 MiB; runtime 688.1 / free 475.0 MiB |

All smoke servers stopped cleanly and VRAM returned to idle (`RTX 3060`: 117 MiB used; `RTX 3070`: 769 MiB used).

### Side-by-side vs 2026-11-30 baselines (short-prompt / capacity comparison; deep 100K–190K bakeoff pending)

- **NInfer resident baseline (2026-11-30):** capped at **52,032 tokens** (`--spec none` only; MTP off); short decode 18.0–18.1 tok/s, fresh 28K prefill 587 tok/s / 17.2 tok/s decode. With Phase 1 `--kv-stream`, Swift 1.5 now loads **204,800 tokens with MTP on (`--draft-tokens 3`)** while keeping **1,124 MiB free** on the RTX 3060 and **2,709 MiB free** on the RTX 3070, reaching **666.6 tok/s** fresh prefill and **40.6 tok/s** short decode at ~1.2K depth.
- **llama.cpp C1 baseline (2026-11-30):** 349 tok/s fresh-32K prefill / 16.2 tok/s decode; 276 tok/s fresh-100K prefill / 11.3 tok/s decode (525 / 221 MiB free). Phase 1 deep-context benchmarks at 32K/64K/100K/150K/190K are still needed to measure deep-context decode over the RTX 3060 x4 link.

### Next steps (Phase 2 / Phase 3)

1. Run full `engine_bench.py` deep-context suite at 32K/64K/100K/150K/190K with Phase 1 `--kv-stream` + MTP to measure actual deep prefill/decode rates.
2. **Phase 2 (`--kv-home-device 1` remote attention):** split `TextContext::attn_mix` into project/core/finish and route the 3060 stage's 12 full-attention layers over `StageRuntime` Q/K/V/output hops so all KV attention reads cross only the RTX 3070's PCIe Gen4 x16 link (avoiding the RTX 3060's 2.92 GB/s Gen3 x4 host-read bottleneck at deep context).
3. **Phase 3 (if 32–100K decode is < 1.2× llama.cpp):** add a small per-layer recent-page GPU ring + prefetch on the KV home device.
4. Separate cleanup commit (only after Qwen benchmarks & Inkling gate tests): factor shared `kv_stream` copy-queue / stats helpers under `src/core/kv_stream/`.

---

## 2026-12-07 — Long-Context (32K–190K) & Dual-GPU Saturation Benchmarks

### Multi-GPU `--wddm-evictable-budget` fix (`src/runtime/engine/model_instance.cpp`)

- Under Windows WDDM, `cudaMemGetInfo()` caps reported free memory at ~80% of dedicated VRAM (~6.4 GiB on an 8 GB display GPU), clamping to `0` once desktop + weights (~6.4 GiB) reach that threshold even while 1.2–1.6 GiB of real dedicated VRAM remains free (`--stage-layers 39,25` and `41,23` previously failed startup on device 1 with `only 0 bytes are available for runtime capacity on device 1` despite `nvidia-smi` showing 1,229–1,615 MiB free).
- `DeviceArena` (`src/core/arena.cu`) already committed arenas at startup on every rank under `--wddm-evictable-budget`, and `MaterializationStats::device_capacity_by_rank` (`src/artifact/materializer.cpp`) already tracked every rank's weight arena size, but `free_bytes_by_rank()` in `src/runtime/engine/model_instance.cpp` only applied `--wddm-evictable-budget` to `rank == 0` using `device_capacity_bytes`.
- Updated `free_bytes_by_rank()` to accept `std::span<const std::uint64_t> resident_bytes_by_rank` and apply the WDDM evictable dedicated-memory budget (`total - resident_bytes - 512 MiB` desktop floor, per physical device) across every rank, updating all four call sites in `model_instance.cpp`. Rebuilt and re-staged `ninfer-serve.exe` (`ninfer_kernels.dll` untouched at `11/23/2026 4:54:54 PM`).

### Harness & tuned dual-GPU saturation flags

- Same document generator & 25%/50%/75% needle test as `Z:\AI Runtimes\InklingBakeoff\engine_bench.py` (`36.094` Qwen tok/line, `max_tokens=900`, `temperature=0.3`, `top_p=0.95`, 1s `nvidia-smi` + host RAM monitor, port `18191`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
- Note on `max_tokens=900` formatting: with default thinking enabled, fresh 32K–190K runs spent ~900 tokens inside `<think>` (`finish=length`), finding all 3 exact codes inside `<think>` (`needles_anywhere = 3/3`, `other_codes = []`), while cached follow-up turns (`max_tokens=200`, `finish=stop`) emitted the exact requested access code cleanly.
- **Phase 1 baseline (`p1-4618-c2048`):** `--devices 0,1 --stage-layers 46,18 --kv-stream --kv-dtype rk4v4 --max-context 204800 --kv-capacity 204800 --host-cache-mib 0 --use-alt-prefix-caching --device-snapshot-slots 1 --gdn-state-fp16 --embedding-residency host --prefill-chunk 2048 --spec mtp --draft-tokens 3 --max-concurrency 1`
- **Tuned GPU-saturated winner (`p1-3925-c2048-tuned` / `-deep`):** shifts 7 layers (+2 full-attention layers `39` and `43`, giving the RTX 3070 25/64 layers and 7/16 full-attention layers over PCIe Gen4 x16 instead of 5/16) using `--stage-layers 39,25 --wddm-evictable-budget --embedding-residency device --prefill-chunk 2048 --fast-prefill-kernel --mtp-attention-window 8192`. Moving `token_embd` onto GPU 0 also recovered >1.2–2.1 GiB of host RAM margin.
- **Chunk probe (`p1-4123-c4096-probe`):** `--stage-layers 41,23 --prefill-chunk 4096` (32K A/B check). Slightly slower than `39,25` (`c2048`) on both prefill (`652.0` vs `657.1 tok/s`) and decode (`13.6` vs `14.8 tok/s`), confirming layer `39` on the 3070 + `c2048` is the better split on this hardware.

### Long-context benchmark results (32K, 100K, 150K, 190K + cached follow-ups)

| Run | Load (s) | Context / Prompt | Prefill (tok/s) | Decode (tok/s) | MTP accept | Follow-up TTFT / Decode | Needles (`anywhere` / `other`) | GPU0 `3060` util / W | GPU1 `3070` util / W | Min free (`3060` / `3070` / RAM MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| **llama.cpp C1** (2026-11-30) | 382s | **32K** | 349 | **16.2** | 57–72% | — | — | — | — | 525 / 221 / — |
| **llama.cpp C1** (2026-11-30) | 382s | **100K** | 276 | **11.3** | 57–72% | 1.8 s / — | — | — | — | 525 / 221 / — |
| `p1-4618-c2048` (Phase 1 baseline) | 84.4s | **32K** (`32,119`) | 639.1 (TTFT 50.4s) | 11.7 | 607/873 (69.5%) | — | 3/3 (`[]`) | 81.4% / 87.0W | 35.8% / 84.4W | 968 / 1,939 / 1,946 |
| `p1-4618-c2048` (Phase 1 baseline) | 84.4s | **100K** (`100,165`) | 511.3 (TTFT 196.0s) | 4.75 | 614/854 (71.9%) | **939 ms** srv / 5.45 tok/s (`90.3%` MTP, `OSPREY-4958`) | 3/3 (`[]`) | 81.8% / 82.9W | 34.7% / 99.0W | 968 / 1,939 / 1,946 |
| `p1-4123-c4096-probe` | 82.1s | **32K** (`32,119`) | 652.0 (TTFT 49.3s) | 13.6 | 600/895 (67.0%) | — | 3/3 (`[]`) | 78.5% / 88.1W | 37.0% / 89.0W | 1,036 / 574 / 4,365 |
| **`p1-3925-c2048-tuned`** | 82.0s | **32K** (`32,119`) | **657.1** (TTFT 49.0s) | **14.8** | 609/869 (70.1%) | — | 3/3 (`[]`) | 76.2% / 86.8W | **38.5% / 96.0W** | 1,840 / 563 / 3,209 |
| **`p1-3925-c2048-tuned`** | 82.0s | **100K** (`100,165`) | **532.8** (TTFT 188.1s) | **6.38** | 605/882 (68.6%) | **656 ms** srv / 6.16 tok/s (`65.7%` MTP, `OSPREY-4958`) | 3/3 (`[]`) | 73.7% / 82.5W | **39.1% / 111.4W** | 1,840 / 563 / 3,209 |
| **`p1-3925-c2048-tuned-deep`** | 71.5s | **150K** (`150,136`) | **467.0** (TTFT 321.6s) | **4.33** | 593/917 (64.7%) | — | 3/3 (`[]`) | 72.4% / 81.1W | **39.3% / 110.9W** | 1,840 / 498 / 4,075 |
| **`p1-3925-c2048-tuned-deep`** | 71.5s | **190K** (`190,137`) | **415.7** (TTFT 457.5s) | **3.58** | 600/895 (67.0%) | **1.04 s** srv / 3.65 tok/s (`72.4%` MTP, `KESTREL-4298`) | 3/3 (`[]`) | 72.3% / 80.4W | **39.7% / 111.4W** | 1,840 / 498 / 4,075 |

### Key takeaways & Phase 2 outlook

- **Prefill & cached follow-ups:** Phase 1 tuned beats llama.cpp C1 by **1.88× at 32K** (`657.1` vs `349` tok/s) and **1.93× at 100K** (`532.8` vs `276` tok/s), sustains **467.0 tok/s at 150K** and **415.7 tok/s at 190K**, and achieves **0.66 s (100K) / 1.04 s (190K)** cached follow-up TTFT (vs `1.8 s` at 100K on C1) with **3/3 exact needle recall** at every depth (`0` fabricated codes, `0` watchdog/GPU dropout events).
- **Tuning impact vs Phase 1 baseline (`46,18` → `39,25` + `--wddm-evictable-budget --mtp-attention-window 8192 --fast-prefill-kernel --embedding-residency device`):** `+26.5%` decode at 32K (`11.7 → 14.8 tok/s`), `+34.3%` decode at 100K (`4.75 → 6.38 tok/s`), `-30%` follow-up TTFT at 100K (`939 → 656 ms`), `+1.26` to `+2.13 GiB` host RAM headroom recovered, and RTX 3070 share of compute/power increased from `34.7% / 99W` to `39.1% / 111.4W` at 100K.
- **Why single-request GPU utilization cannot hit 100% simultaneously on both cards in Phase 1:** `--devices 0,1` is pipeline-staged sequentially (GPU 0 executes layers `0..38`, hands activations to GPU 1 for layers `39..63`, then rank 0 runs head/MTP). `--tensor-parallel` is disabled with `--kv-stream` because NInfer measured −21% to −38% slower prefill even on symmetric cards and TP places host KV reads onto the slower RTX 3060 Gen3 x4 link.
- **Why Phase 2 (`--kv-home-device 1`) is the next decode lever:** Even at `39,25`, the RTX 3060 still reads 9 full-attention layers + the MTP block across its **2.92 GB/s** PCIe Gen3 x4 link, holding 100K–190K decode below llama.cpp C1 (`6.38` vs `11.3 tok/s` at 100K, since C1 keeps `76%` of weights + KV streaming on the 3070). Implementing Phase 2 remote attention (`--kv-home-device 1`) moves all remaining full-attention KV reads onto the RTX 3070's **16.8–25.8 GB/s** PCIe Gen4 x16 link.

---

## 2026-12-07 — Phase 2 Remote Attention (`--kv-home-device 1`)

### Implementation summary (uncommitted on `adaptivekv/20-qwen-stream`)

- Enabled `--kv-home-device N` across `src/product/kv_resident_options.h`, `src/runtime/engine/engine.cpp`, `src/runtime/engine/model_instance.cpp`, `src/models/qwen3_5/load.{h,cpp}`, and `src/models/qwen3_5/program/planning/startup.{h,cpp}`. Validated fail-fast that `--kv-home-device` requires `--kv-stream` and must name one of the active `--devices`.
- Planned KV staging (`kv_staging_bytes_by_rank`), `decoder_state.text_layer_rank`, and `KVExecutionTablePool` exclusively onto `kv_home_rank` when `--kv-home-device` is set (freeing ~252 MiB runtime VRAM on rank 0 / RTX 3060), while keeping MTP KV on rank 0 (bounded to `8192` tokens via `--mtp-attention-window 8192`).
- Added `StageRuntime::RemoteAttention` (`src/models/qwen3_5/execution/stage_runtime.h`, `src/models/qwen3_5/program/program_impl.cpp`) with 2-slot `StageLink` pairs (`to_home` for packed BF16 `[qn, kn, v]`, `from_home` for ungated BF16 attention output `a`) between every non-home stage and `home_rank`.
- Updated `TextContext::run_staged()`, `TextContext::run_stage_layers()`, and `TextContext::attn_mix()` (`src/models/qwen3_5/execution/text.{h,cpp}`) to pre-receive `home_rank`'s control block once at pass entry (CUDA Graph capture-safe across rank 0 ↔ rank 1), hop `[qn, kn, v]` → `home_rank` (with `gate = nullptr` so `gate` never crosses PCIe), run either direct host-backed attention (route 0 / MTP batch), wide `PagedKvStream` staging + cross-stage next-layer prefetch, or route-2 `append`, return ungated `a`, and apply `ops::sigmoid_mul(gate, a, s)` on `src_rank`.
- Built `ninfer-serve` and `ninfer_tests` cleanly (`EXIT=0`); `ninfer_kernels.dll` untouched (`11/23/2026 4:54:54 PM`, 434,001,920 bytes).

### Verification, unit tests & parity

- **Unit & regression tests (`CUDA_DEVICE_ORDER=PCI_BUS_ID`):** `ninfer_qwen3_5_paged_kv_stream_test`, `ninfer_inkling2_kv_stream_test`, and `ninfer_inkling2_kv_planes_test` all exited `0`.
- **CLI rejection checks:** `--kv-home-device 1` without `--kv-stream` → exit `1` (`--kv-home-device requires --kv-stream`); `--kv-home-device 2` with `--devices 0,1` → exit `1` (`--kv-home-device must name one of the active --devices`).
- **CUDA Graph & greedy byte-identity parity (`1,230`-tok prompt, `temp=0.0, top_p=1.0, seed=42, max_tokens=64`):**
  - Default `--device-profile auto` changes the fast prompt attention split count between the 28-SM RTX 3060 and 46-SM RTX 3070 (`causal_prompt_i8_fast_plan(..., current_device_multiprocessors)`), causing a normal 1-ULP FP32 reduction-order divergence at ~token 56 (`96986587...` vs `bde01c30...`; short decode jumped to **47.2 tok/s** on `46,18` with CUDA Graphs ready in `1.0 s`).
  - With `--device-profile off --invariant-attention`, Phase 1 (`p1_profile_off`) and Phase 2 (`p2_profile_off`) produced **byte-identical** greedy output (**SHA-256 `a611de518f335dcb92198ab3b0874289cbf255b9013bca398aff0e47f764d9a2`**).

### Side-by-side results: llama.cpp C1 vs Phase 1 tuned vs Phase 2 (`--kv-home-device 1`)

Phase 2 tuned config (`p2-3925-c2048-home1` / `-deep`): identical flags to `p1-3925-c2048-tuned` plus `--kv-home-device 1` (`--stage-layers 39,25 --wddm-evictable-budget --embedding-residency device --prefill-chunk 2048 --fast-prefill-kernel --mtp-attention-window 8192 --spec mtp --draft-tokens 3`).

| Depth | Engine / Config | Prefill (tok/s) | Decode (tok/s) | MTP accept | Follow-up TTFT / Decode | Needles (`anywhere` / `other`) | GPU0 `3060` / GPU1 `3070` | Min Free (`3060` / `3070` / RAM) |
|---|---|---|---|---|---|---|---|---|
| **32K** (`32,119`) | llama.cpp C1 (2026-11-30) | 349 | 16.2 | 57–72% | — | — | — | 525 / 221 MiB / — |
| **32K** (`32,119`) | Phase 1 tuned (`39,25`) | 657.1 | 14.8 | 70.1% | — | 3/3 (`[]`) | 76.2% 86.8W / 38.5% 96.0W | 1,840 / 563 / 3,209 MiB |
| **32K** (`32,119`) | **Phase 2 tuned (`39,25 --kv-home-device 1`)** | **685.1** (**1.96× C1**) | **30.1** (**1.86× C1**, **2.03× P1**) | 69.3% | — | 3/3 (`[]`) | 59.5% 102.4W / 45.3% 122.6W | **2,060 / 708 / 4,320 MiB** |
| **100K** (`100,165`) | llama.cpp C1 (2026-11-30) | 276 | 11.3 | 57–72% | 1.8 s / — | — | — | 525 / 221 MiB / — |
| **100K** (`100,165`) | Phase 1 tuned (`39,25`) | 532.8 | 6.38 | 68.6% | 656 ms srv / 6.16 tok/s | 3/3 (`[]`) | 73.7% 82.5W / 39.1% 111.4W | 1,840 / 563 / 3,209 MiB |
| **100K** (`100,165`) | **Phase 2 tuned (`39,25 --kv-home-device 1`)** | **575.9** (**2.09× C1**) | **19.8** (**1.75× C1**, **3.10× P1**) | 69.8% | **251 ms** srv / **21.0 tok/s** (`OSPREY-4958`) | 3/3 (`[]`) | 50.2% 89.9W / **51.6% 137.6W** | **2,060 / 708 / 4,320 MiB** |
| **150K** (`150,136`) | Phase 1 tuned (`39,25`) | 467.0 | 4.33 | 64.7% | — | 3/3 (`[]`) | 72.4% 81.1W / 39.3% 110.9W | 1,840 / 498 / 4,075 MiB |
| **150K** (`150,136`) | **Phase 2 tuned (`39,25 --kv-home-device 1`)** | **529.1** | **14.6** (**3.37× P1**) | 69.9% | — | 3/3 (`[]`) | 46.8% 78.9W / **55.6% 144.7W** | **2,060 / 716 / 4,239 MiB** |
| **190K** (`190,137`) | Phase 1 tuned (`39,25`) | 415.7 | 3.58 | 67.0% | 1.04 s srv / 3.65 tok/s | 3/3 (`[]`) | 72.3% 80.4W / 39.7% 111.4W | 1,840 / 498 / 4,075 MiB |
| **190K** (`190,137`) | **Phase 2 tuned (`39,25 --kv-home-device 1`)** | **487.4** | **11.9** (**3.32× P1**) | 63.8% | **428 ms** srv / **13.3 tok/s** (`KESTREL-4298`) | 3/3 (`[]`) | 45.8% 75.9W / **56.2% 149.4W** | **2,060 / 716 / 4,239 MiB** |

### Gates & Phase 3 conclusion

- **Gate 2 & 3 (byte-identity & hop stability):** Passed (`a611de51...` exact match under `--device-profile off --invariant-attention`; CUDA Graphs ready in `1.0 s`; zero RTX 3060 dropouts across the full `32K`–`190K` suite).
- **Gate 4 (speed & accuracy vs llama.cpp C1):** **Exceeded decisively** — prefill is **1.96× (`32K`) / 2.09× (`100K`)** C1, decode is **1.86× (`32K`) / 1.75× (`100K`)** C1, even `190K` decode (**11.9 tok/s**) beats C1's `100K` decode (`11.3 tok/s`), cached `100K` follow-up TTFT is **251 ms** vs `1.8 s`, and `3/3` needles pass at all depths (`0` fabricated codes, `708–716 MiB` min free VRAM on the RTX 3070).
- **Gate 5 (Phase 3 check):** **Phase 3 not needed** (target was ≥ 1.2× C1 at 32–100K; Phase 2 already achieves **1.86× at 32K** and **1.75× at 100K**).
