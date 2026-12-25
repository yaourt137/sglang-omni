# PersonaPlex realtime Mimi Encode — CUDA Graph results and batching compatibility

**Decision.** Preserve the serial Graph implementation as a tested reference. For an implementation built on [#5047](https://github.com/sgl-project/sglang-omni/pull/5047), capture batches inside its row-based encoder. This keeps one owner for each session's state. Performance of the combination remains unmeasured.

The serial prototype improved mean repeat median lag at C1 by 6.63 ms (18.0%). It also reduced C2 encoder service p50 from 11.275 to 2.707 ms. Repeated C2 and C4 runs crossed the deadline threshold in both directions. The data support a latency improvement on the tested inputs. A reproducible capacity increase remains open.

## What ran

Use the [baseline](issue-1.md) server, image, recorder and model revisions with the separate [serial Graph patch](mimi-serial-reference.patch). The session flag is `--mimi_encode.factory.enable_cuda_graph true`, default false. The encoder scheduler runs serially with `max_concurrency=1` even when multiple sessions are open. Each session gets an independent slot. One fixed 80 ms frame uses a captured graph with input shape [1, 1, 1920]. Other widths run eagerly against that slot. Reuse resets encoder, transformer and downsample state. The capture backend must support replay for the selected device.

Serving runs used H100 80 GB HBM3, MPS off, seed 7, 16 session slots, eight OpenMP threads, GPU-local binding configured and LM memory fraction 0.7. The C1 and multi-call measurements use different input subsets. The [formal sweep](issue-1.md) keeps its original eager configuration throughout.

## Independent codec and submission controls

A 12.29725 s waveform supplied 154 frames including a padded tail. The same-container comparisons ran eager, Graph, eager with three repetitions and no profiler. Only complete frame wall time is reported below. Warmup and capture preceded timing. The speedup compares each Graph median to the mean of its two surrounding eager medians.

| Host | Eager before p50 (ms) | Graph p50 (ms) | Eager after p50 (ms) | Paired speedup |
|---|---:|---:|---:|---:|
| Modal | 6.716–6.991 | 1.882–1.888 | 6.912–7.419 | 3.62–3.82× |
| RunPod | 6.574–6.677 | 2.167–2.173 | 6.650–6.687 | 3.04–3.08× |

All 30 streams, including the resident and transfer controls, produced identical full-stream code hashes across 4,620 timed frame evaluations. Final offsets reached 308, beyond the 252-position attention ring. A separate control using 512 additions on a fixed device tensor reduced median completion time from 2.123 to 0.515 ms on Modal and 1.779 to 0.602 ms on RunPod. This control isolates repeated submissions from the codec workload.

## Real-time serving at one call

On one Modal H100, each phase started a fresh service and repeated the same eight calls twice. All 48 calls completed with 7,752 units and zero misses. The mean of four eager p50s was 36.81 ms. The mean of two Graph p50s was 30.18 ms.

| Phase | Unit lag p50 per repeat (ms) | p99 per repeat (ms) | Device peak (MiB) |
|---|---|---|---:|
| Eager before | 37.26 / 36.87 | 46.49 / 50.21 | 58,663 |
| Graph | 30.00 / 30.36 | 38.19 / 37.25 | 59,835 |
| Eager after | 36.68 / 36.43 | 43.84 / 49.95 | 58,613 |

![Six serving repetitions on the same host](serving-comparison.png)

## Concurrency and repeatability

Each short observation below covers 16 calls, 2,566 units and no pacing violations. The first GPU ran eager discovery, Graph discovery, Graph confirmation and eager confirmation. The second ran the two Graph repeats before the eager repeats. The table aligns corresponding repeat numbers. It preserves the order within each mode. These are unprofiled observations. The pass allowance is 25 misses.

| GPU | Workload | Eager misses | Graph misses | Eager rate | Graph rate |
|---|---|---:|---:|---:|---:|
| A | C2 discovery | 208 | 30 | 8.106% | 1.169% |
| A | C2 confirmation 1 | 37 | 34 | 1.442% | 1.325% |
| A | C2 confirmation 2 | 22 | 7 | 0.857% | 0.273% |
| A | C4 discovery | 1,927 | 42 | 75.097% | 1.637% |
| B | C4 repeat 1 | 186 | 189 | 7.249% | 7.366% |
| B | C4 repeat 2 | 372 | 21 | 14.497% | 0.818% |

Both modes passed once at C2. Graph passed once at C4. All misses in the four C2 confirmation runs fell in the first 13 units of each call. C4 repeat 1 had a Graph first-audio p90 of about 1.08 s. Startup behavior and the allocation both matter when interpreting the best run.

The four-call C2 long comparison used 18,000 units per mode. Graph missed 41 (0.228%) with valid pacing. Eager completed all protocols, but one call exceeded the 80 ms input tolerance at 86.705 ms. Formal scoring penalized that entire call, giving 5,214 misses (28.97%). Raw latency alone gives 882 (4.90%). The invalid eager run prevents a qualified paired long-call speedup estimate. The later full eager baseline kept all 16 calls and used a different workload.

## Stage timing and memory

Each separate C2 event profile covered 16 calls and 2,566 units. There were zero incomplete stage timings. Encoder service p50 fell 76.0%. LM service remained the largest median. The queue metric here starts at queue entry. [#5403](https://github.com/sgl-project/sglang-omni/issues/5403) separately measured waiting before LM scheduler request construction.

| Stage | Service p50, eager / Graph (ms) | Queue p95, eager / Graph (ms) |
|---|---:|---:|
| Preprocessing | 0.756 / 0.803 | 0.983 / 1.121 |
| Mimi Encode | 11.275 / 2.707 | 10.784 / 2.626 |
| LM | 23.574 / 22.420 | 3.615 / 3.618 |
| Code2Wav | 2.652 / 2.650 | 0.709 / 0.720 |

Each slot count used a fresh process. Figures subtract the loaded model allocation. Graph setup includes warmup and capture. The 16-slot increase was 932 MiB of reserved memory. In the serving experiment the whole-device peak rose by 1,172–1,222 MiB. These measurements have different scopes.

| Slots | Allocated, eager / Graph (MiB) | Reserved, eager / Graph (MiB) | Setup, eager / Graph (s) |
|---:|---:|---:|---:|
| 1 | 7.927 / 39.935 | 8 / 100 | 0.014 / 0.614 |
| 4 | 31.709 / 63.740 | 32 / 292 | 0.012 / 0.750 |
| 16 | 126.836 / 158.961 | 128 / 1,060 | 0.024 / 1.474 |

![Incremental allocation, reservation and setup by slot count](slots.png)

The original validation recorded 48 passing CPU tests and a CUDA test covering two interleaved streams, ring wraparound, two-frame eager fallback followed by replay, exhaustion and slot reuse. All 126 stepwise code checks in the fresh-process measurements matched. This verifies the tested streaming codes. End-to-end dialogue quality remains a separate evaluation.

## Compatibility with #5047

A local application check passed on the measured source `be967415d` and on main `c28e1c51a`. Against [#5047 at e04a532b5](https://github.com/sgl-project/sglang-omni/pull/5047/commits/e04a532b52be291440c2ccf43f3d97a3b4c660fe), the patch fails in `session_hooks.py` and `stages.py`. The current main application check establishes textual compatibility only. Performance and correctness numbers above belong to the measured source.

| Interface | Tested serial Graph | #5047 | Integration choice |
|---|---|---|---|
| Scheduler | Single append, serial encoder | Batched session hooks grouped by waveform width | Keep `append_batch` and its grouping |
| State | A distinct state and captured graph per slot | One state with a row per session | Keep one slot map, row reset and release path |
| Encode | Static waveform, fixed slot | Select rows, encode and store updated rows | Use static waveform and row-index buffers per captured batch size |
| Warmup | Capture once per slot | Warm each batch size on the serving thread | Coordinate warmup and capture before accepting calls |
| Fallback | Non-frame widths run eagerly | Different widths and empty end-of-input handled separately | Preserve voice, empty end and multi-frame handling |

The narrowest integration point is `MimiEncodeHooks.encode_rows`. Keep the device state in the batching implementation. Copy the active slot indices and waveform into stable buffers before replay. Capture row selection, encoding and state writeback together for a supported batch size. Preserve output order before buffer reuse. Uncaptured sizes and other widths can use the existing eager row path. Confirm stream ordering, capture support and memory measurements before choosing the size set.

For a follow-up, first compare batched eager with batched Graph on identical PCM and changing row permutations. Check mixed offsets, ring wrap, slot reuse after cancellation, empty end, multi-frame fallback and unaffected inactive rows. Then compare C1, C2 and C4 on one GPU with alternating modes, both staggered and close sends, identical warmup and separate profiling. Report reserve growth, startup and unprofiled misses alongside service time. The 2 ms gather window in #5403 changed batching and timing, so keep that parameter fixed in the first comparison.
