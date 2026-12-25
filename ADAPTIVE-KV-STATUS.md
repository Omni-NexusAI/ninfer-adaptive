# Adaptive KV in NInfer (Inkling 2 Mini): status

Last change 2026-11-24, 23:00 (presets installed: see the project handoff). Committed locally 2026-11-25 (9f5cfe2d), not pushed. Base: NInfer-all `60b1ae1a` (release 2026-11-23.2).

## Where things are
- Source, build tree input: `Z:\AI Runtimes\AdaptiveKV\src\ninfer-adaptivekv` (branch `adaptivekv/00-port`), same changes in `...\ninfer-adaptivekv-dev`. Pristine: `Z:\AI Runtimes\InklingBakeoff\engines\ninfer-src`.
- Build: `Z:\AI Runtimes\AdaptiveKV\build-ninfer.cmd configure|build <targets>` (portable MSVC 14.44 in `Z:\AI Runtimes\toolchains`, CUDA 13.3, Windows SDK 19041, sm86 only).
  The GGML and INT8 small-T kernels come from the release's own `ninfer_kernels.dll` (same commit) through a generated import library; everything else is compiled here.
- Runtimes: `Z:\AI Runtimes\AdaptiveKV\runtime\ninfer-base-60b1ae1a` (unmodified), `...\ninfer-adaptivekv-dev` (port), `...\ninfer-tests` (kernel tests, linked by `scratch\nk_link_tests.py`).
- Models: `Z:\AI Runtimes\InklingBakeoff\models\*.ninfer`. New: `...merged-UD-Q4_K_M-by-use.ninfer` (Q4, LoRA merged in place, experts ordered from least to most used).
  New GGUF: `Z:\AI Models\Inkling-2-Mini-GGUF\Inkling-2-Mini-Uncensored-merged-UD-Q4_K_M.gguf` (sha256 126d0c53...). `downloads\permuted\*.gguf` are intermediates that can be rebuilt with `permute_experts.py`.
- Runs: `make_configs_ak.py`, `run_batch.ps1` in the bake-off folder; results in its `logs`.

## What was added
- `src/models/inkling2/kv_stream.{h,cpp}`: history of the 8 full-attention visits in pinned host memory (blocks of 4096 positions, written through), a device ring of the newest positions,
  staging slots filled ahead by a copy stream. Nothing is streamed while the context fits in the ring. One sequence; `--kv-dtype int8|rk8v4|rk4v4`.
- Kernels: fixed-size splits (2048 keys), launches over part of the splits, a resumable far field. A part reads the same tiles and codes as the whole and merges in the same order.
- `--kv-resident N`, `--kv-staging-mib`, `--draft-window N` (the drafter's full layer over its newest N positions; output text does not depend on it), `--cold-experts N` (with `--tensor-parallel`:
  each layer's first N experts in pinned host memory, read in place by the first device), `--prefill-chunk` honoured down to 512, `--api-key-env NAME`.
- Layout: `--devices 1,0` = RTX 3070 (Gen4 x16) as main card with all attention; the RTX 3060 (Gen3 x4) computes experts only.
- Decode with streamed blocks runs as graph segments between the streamed attentions (compiled, NOT yet run).
- `src\ninfer-router-adapter`: program a llama.cpp router preset can name as `engine`; starts ninfer-serve from a profile.

## Verified
- `ninfer_inkling2_kv_stream_test` on the RTX 3070: streamed and resident attention bit-identical (decode, verification, prompt chunks, rewinds far behind the ring, three KV formats), and a damaged host block is detected.
- The engine's own Inkling kernel, KV-plane and drafter tests pass on the changed build.
- IQ3 merged, 40,960 context, drafter off, rk8v4: 18 of 18 texts identical between a 40,960-position ring (nothing streamed) and a 12,288-position ring (streamed), including a 20,504-token document.
  Decode at 20K: 48.2 t/s unstreamed, 26.8 t/s streamed with the eager path (before graph segments).
- Router adapter with a stand-in server and the live router executable on a loopback test port: listing, auto-load, key check, context, unload, reload, exit.

## Interrupted
- 2026-11-23 17:15: the RTX 3060 dropped off the bus at the first drafter request of `AK1-iq3-ring-dspark` ("GPU is lost"; about 40 W; GPU health logger agrees). CUDA is unusable on both cards until a reboot.

- 2026-11-23 23:43: dropped again at the same point (3070 main, drafter on, first request, nothing streamed). Cause not established; treat drafter runs in the `--devices 1,0` layout as the trigger until shown otherwise.
- After the graph segments: `AK1-iq3-ring-none` 33.3 t/s at 20K (26.8 before, 48.2 unstreamed), 18 of 18 texts identical.
- Built, not run: rank 0's small exchanges copy with a kernel (`StageLinkOptions::kernel_*_bytes`), because Windows queues all of a card's copies behind one another.

## Order after the next reboot
Drafter-off runs first (IQ3 and Q4 at 128K, maximum context), then `AK1h-*` (drafter and streaming on the 3070 alone), drafter runs in the two-card layout last.

## Next (in order)
1. `AK1-iq3-ring-none` (graph segments: speed and same texts as `AK1-iq3-whole-none`), then `AK1-iq3-whole-dspark`, `AK1-iq3-ring-dspark`, `AK1-iq3-off-none`.
2. Q4 at 128K: `AK2-q4-128k-none-fit`, `AK2-q4-128k-dspark-fit`, then the full runs; compare with cold experts only (`-res48k` and larger rings).
3. NLL of the Q4 in-place merge with the stock release; Q4 question set.
4. Maximum context: `AK3-*` (262K, 524K, 1,048,320) for IQ3 and Q4.
5. Router profile and preset with the real engine on a loopback test port.

## Update 2026-11-24 (supersedes the three sections above: Interrupted, Order, Next)
All queued runs are done. Not committed, not pushed.
- Streaming with the drafter (IQ3, 3070 alone, 41K): 18 of 18 texts identical between streamed/unstreamed and drafter on/off. About 60% of drafts accepted.
- Q4 (`...by-use2.ninfer`) at 128K: drafter off 577 t/s prefill and 13.5 decode at 120K; drafter on 567 and 19.1 at 128K (follow-up 20.6). All codes recalled.
- Q4 ladder, drafter off: 160K 554-577 / 9.7-17.6 (ring 12K-90K), 200K 530-534 / 7.6-12.8, 256K 486-491 / 5.3-8.0, 320K 438 / 4.4, 384K 418 / 3.8, 448K 334 / 2.8, 512K 300 / 2.4 (first token 28 min).
- Q4 ladder, drafter on (26 cold experts, ring 25K-29K): 128K 567 / 19.1, 160K 536 / 16.1, 200K 503 / 12.5, 256K 458 / 9.7, 320K 416 / 8.2. The drafter-off figures above come from different rings; level with the large rings at 160K and 200K.
- IQ3 ladder, drafter off (ring 12K, the smallest; the 3060 kept 2.2 GiB unused): 160K 509 / 9.0, 200K 475 / 6.7, 256K 449 / 5.5, 320K 412 / 4.4, 384K 379 / 3.3, 448K 351 / 2.9, 500K 330 / 2.7.
  The user capped tests at 500K. Every planted code was recalled at every depth of every ladder; single run per step.
- The `--devices 1,0` drafter runs that dropped the 3060 on 2026-11-23 were IQ3. Q4 drafter runs in the same layout ran five steps without a drop. The IQ3 drafter run in the two-card layout was NOT repeated; cause of the drops unknown.
- Router: `ninfer-router-adapter` with the real engine and the live router executable on loopback 18192: load, chat, streaming, tool call, wrong key 401, model swap (Q4 128K, IQ3 128K, Q4 256K),
  idle unload (VRAM returned, process kept), reload, manual unload, clean exit. Not tested: Hermes, laptop, real router on 8080.
- Quality: Q4 in-place merge NLL 1.608634 (+0.18% vs Q4 base); question set 29/30 (a weak spot of Q4, shown by 12-seed repeats on the stock release and llama.cpp).
- Staged, not installed: `launchers\inkling` in the project (adapter, three profiles, preset snippet, README). IQ3 128K uses the bake-off layout without streaming.
- Superseded files the user may delete: `models\Inkling-2-Mini-Uncensored-merged.ninfer`, `...-by-use.ninfer`, the Q5_0down GGUF; `downloads\permuted\iq3m-by-use.gguf` is an unused intermediate.

## 2026-11-27: checkpoint at the start of a long last message

`NINFER_CHECKPOINT_AT_MESSAGE_START=1` (`src/runtime/engine/context_image_store.h`, `MessageCheckpoint::at`) puts the message checkpoint at the start of a long last message instead of 512 tokens before its end. Use it for clients that rebuild the end of the last message each turn; Agent Zero does this with its `[EXTRAS]` block. Measured on Q4 200K: a 142K-token Agent Zero-shaped turn reused 118,754 tokens (long anchor) and gave its first token in 98 s; before the change it reused none and took 5 min. Packaged runtime: `runtime/ninfer-adaptivekv-21249163`. Uncommitted.
