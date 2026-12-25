# PersonaPlex P0-2 and runtime profiling in #5403

[Issue #5403](https://github.com/sgl-project/sglang-omni/issues/5403) reports a different C2 pass/fail outcome for a newer server. Both studies show that the tested host and workload matter. The evidence supports investigating queueing and input timing together.

## Comparable measurements

These are Modal H100 results. MPS was off for the short C1 and C2 rows and the long C2 row. The 32-call extracts use the first four IDs in each of our four FDB scenarios, both tracks. We rescored the original traces and verified that those 32 transmitted PCM hashes matched across our own runs. The external report gives the same call and unit totals for its short sweep. It provides no complete list of per-call hashes, so exact cross-study input identity remains open.

| Observation | #5403 | Original eager study |
|---|---:|---:|
| Short C1, 32 calls | 0 / 5,176 | 0 / 5,176 extracted from 996 calls |
| Short C2, 32 calls | 13 / 5,176 (0.25%) | 2,991 / 5,176 (57.79%) in the standalone pilot |
| Short C2, 32 calls, lag p50 / p90 / p99 | 40.8 / 60.4 / 69.4 ms | 84.7 / 112.3 / 1,704.1 ms extracted from 996 calls |
| Long C2, 360 s | 3 / 9,000 (0.033%) | 1,620 / 72,000 (2.25%) |
| Long C2, 360 s, MPS auto | 0% | 742 / 72,000 (1.0306%) and 712 / 72,000 (0.9889%) |

In our full short C2 off run, 76,078 of 169,544 units missed (44.87%). Restricting that run to the original 32 calls gives 2,730 of 5,176 (52.74%). The surrounding calls, order and warmup remain those of the full run. The original pilot used a separate allocation. The gap persists under both ways of selecting 32 calls from our evidence. On a separate 16-call eager control with CPU binding configured, C2 confirmation runs missed 37 and 22 of 2,566 units (1.44% and 0.86%). A pass occurred on the older server as well. In the CPU sampling section, #5403 also reports 39.88% at C2 off on another host in a separate unprofiled run. Pooling these hosts would hide the variation.

At C4, #5403 reports 10.99% on short calls and 17,736 / 18,000 (98.53%) on four long calls on a second host with MPS off. Our C4 result is 28,425 / 72,000 (39.48%) on 16 long calls with MPS auto. All exceed 1%. These measurements vary in workload, MPS or host. Our short off sweep stopped at C2.

## What changed

- Shared model revision `fdaf4090`, benchmark client `fb9204cac`, PyTorch 2.14.1+cu130, 24 kHz audio, 80 ms deadline, session variant, 16 slots, memory fraction 0.7 and seed 7.
- Our server used `be967415d` and SGLang 0.5.22. The server in #5403 used `2495fb2e9` and SGLang 1.0.0. Its history includes [incremental caller history in #3103](https://github.com/sgl-project/sglang-omni/pull/3103) and the [SGLang upgrade in #5019](https://github.com/sgl-project/sglang-omni/pull/5019). No controlled run isolates either change.
- Our C1 coverage combines disjoint pairs across allocations. The long C2 auto repeat and C4 each used a fresh host. Neither study resolves the same-host long sweep for the newer revision.

## What the profiles add

In #5403, Mimi Encode queue p50 rose from 0.13 ms at C1 to 10.34 ms at C4. Wait before the LM scheduler built the request rose from 0.12 to 10.66 ms, before the ordinary LM queue metric starts. At C4 the LM averaged 1.32 new sequences per logged step. These stage measurements use smaller profiled samples than the formal sweep.

In our two long C2 auto runs, close client send phases accounted for 1,370 of 1,454 late units. The later side of each close pair had 19.76–24.29 ms higher median lag for the call. The C4 queue medians in #5403 and the C2 client lag differences come from different populations. Adding the stage medians would not explain a specific end-to-end difference. Testing this link requires aligned client and stage timestamps.

[PR #5047](https://github.com/sgl-project/sglang-omni/pull/5047) batches Mimi Encode across sessions. On the separate short C4 subset in #5403, misses fell from 36.71% to 2.30%, with different client offsets. Their synchronized 2 ms collection window reduced median time from WebSocket receive to LM dispatch by 6.60 ms. Our optional encoder Graph experiment kept serial encoding and reduced C2 encoder service p50 from 11.28 to 2.71 ms on 16 calls. These are complementary mechanisms. The combined effect remains unmeasured.

The [matched host study](profiling.md) adds evidence of variation in CUDA submission time. The [encoder report](mimi-graph.md) separates Graph latency, memory and correctness results from the full sweep.

## Smallest useful comparison

Obtain the 32 input IDs and PCM hashes used in #5403, then alternate the two pinned server environments on one H100 with the same client, MPS off, host CPU settings and warmup. Start with short C2 and preserve the launch order and send offsets. Score without profiling, then capture queue and scheduler timings separately on close and staggered inputs. A difference between these environments would still combine server and dependency changes. Isolate those components only if the difference reproduces.

Local evidence is in `diagnostic-32.json` (input hashes, call counts and lag quantiles), `../baseline.json`, `../REPORT.txt` and `../../personaplex-p02-capacity/REPORT.txt`.
