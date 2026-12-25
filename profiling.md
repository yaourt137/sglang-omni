# PersonaPlex on H100 — host overhead and concurrent session timing

The same 154-unit input produced matching kernel inventories on two H100 hosts. The encoding worker spent 1,194 ms in CUDA kernel launch calls on one host and 462 ms on the other. In separate 360-second runs on Modal, client sends close together within the 80 ms cycle coincided with a persistent lag difference between sessions. These observations motivate two separate checks in [P0-3](https://github.com/sgl-project/sglang-omni/issues/3083) — host submission time and queueing between concurrent streams.

## Measurements

| Question | Input and measurement | What it measures |
|---|---|---|
| Does changing storage or CPU settings recover C1? | Four fixed FDB pairs, eight calls and 1,292 units per repeat, MPS off | Client timing under each setting |
| Where does wall time differ? | Same eight calls with session events, one local-storage profile per host | Stage queue and service times |
| Does GPU work change? | One matched 12.29725 s clip, 154 units with Torch tracing | Kernel inventories, device intervals and CPU launch APIs |
| Which sessions fall behind? | Two complete C2 auto runs with 16 calls of 360 s each | Input phase and client lag over time |

The [capacity report](issue-1.md) gives the full unprofiled sweep. This study used the same eager server `be967415d`, recorder `fb9204cac`, model `fdaf4090`, SGLang 0.5.22 and PyTorch 2.14.1+cu130. The matched C1 hosts used drivers 595.112.07 on RunPod and 620.70.06 on Modal. Both used H100 80 GB HBM3. Probes, profiles and configuration changes are separate observations.

## C1 varied across hosts and repeated calls

RunPod completed 24 eight-call repeats, including four event profiles. All 31,008 units arrived. Modal completed six repeats, including one event profile, with all 7,752 units on time. Input hashes matched. The table summarizes repeats with event profiling disabled.

| Host and configuration | Repeats | Unit lag p50 range (ms) | Miss rate range |
|---|---:|---:|---:|
| RunPod, volume | 3 | 71.59–93.17 | 40.63–84.67% |
| RunPod, local output | 3 | 46.91–81.91 | 16.33–65.71% |
| RunPod, volume again | 2 | 82.67–85.16 | 75.62–80.42% |
| RunPod, local with one thread | 3 | 79.67–136.18 | 46.21–81.42% |
| RunPod, local with eight unbound threads | 3 | 92.86–179.98 | 86.07–87.62% |
| RunPod, local with eight threads restored | 6 | 79.90–81.35 | 49.07–60.84% |
| Modal, local output | 3 | 36.37–37.59 | 0% |
| Modal, local with eight threads restored | 2 | 37.43–38.19 | 0% |

Moving output off the network volume changed individual runs, with substantial drift within settings. The model cache stayed local. No RunPod setting in this sequence met the 1% target. The cgroup recorded two additional throttling events totaling 70.9 ms during sampling. The phases ran sequentially on one host per environment. Provider, CPU, driver and instance remain confounded.

### Event profiles on local storage

| Median wall time (ms) | RunPod | Modal |
|---|---:|---:|
| Client unit lag | 78.813 | 38.824 |
| Ready to admitted | 0.481 | 0.253 |
| Admitted to finished | 75.293 | 37.865 |
| Preprocessing service | 0.616 | 0.463 |
| Mimi Encode service | 28.991 | 9.463 |
| LM service | 36.555 | 20.868 |
| Code2Wav service | 2.710 | 2.535 |

The largest service differences occur in Mimi Encode and the LM. Each stage median describes its own distribution. The three process exports per host were complete for both compared profiles.

### Matched Torch traces

| Worker | Kernels per host | RunPod kernel union per unit | Modal kernel union per unit |
|---|---:|---:|---:|
| Preprocessing and encoding | 129,557 | 1.980 ms | 1.971 ms |
| LM and audio decoding | 313,628 | 10.179 ms | 10.167 ms |

For each worker the histogram of kernel names and counts matched. The encoding worker recorded 124,167 `cudaLaunchKernel` calls per host. Total API time was 1,194.255 ms on RunPod and 461.628 ms on Modal, a 2.59× difference. Kernel union merges overlapping device intervals within each worker. Launch durations can overlap device execution. These metrics cannot be added to reconstruct unit lag.

Torch tracing raised admitted-to-finished p50 to 99.30 and 47.96 ms respectively. The paired traces support investigating CPU dispatch and CUDA submission. They leave the contributions of hardware, serving activity and the driver unresolved. A later isolated RunPod encoder reached about 6.6 ms with the same driver on another CPU. Two Modal allocations also differed, at about 12–14 ms and 7 ms. The [isolated encoder study](mimi-graph.md) provides the controls.

## C2 showed a persistent difference within pairs

On two Modal allocations, the long MPS auto runs missed 742 and 712 of 72,000 units. The eight overlap/clean pairs repeated in the same order. Overlap always launched first. The first session to complete an input send varied. Each pair shared at least 359.83 s of input.

For each packet index, subtract the two client send completion timestamps in milliseconds. Wrap the difference to [−40, 40), take its absolute value and compute the median across 4,500 packets. This measures separation on the recurring cycle. For example, a 78 ms start offset puts one stream roughly 2 ms ahead of the next packet on the other stream.

| Median gap | Pair observations | Late / total | Miss rate |
|---|---:|---:|---:|
| Below 5 ms | 8 | 1,370 / 72,000 | 1.903% |
| At least 5 ms | 8 | 84 / 72,000 | 0.117% |

The 5 ms cutoff was selected after examining the traces. At cutoffs of 1, 2, 5, 10 and 15 ms, the respective groups contain 5, 7, 8, 9 and 10 pair observations and account for 911, 1,071, 1,370, 1,419 and 1,437 misses. Seven of eight input pairs had more misses in the run with the smaller gap. The exception was `user_interruption/1`.

Using only the first ten seconds gave the same grouping. During the remaining 350 s the groups missed 1,272 and 69 units out of 70,000 each. In every close pair, the later sender within the cycle had a higher median lag in each of 36 ten-second windows. Its whole-call median lag exceeded its partner's by 19.76–24.29 ms. The recurring phase order can differ from session launch order. Client send timestamps do not reveal GPU execution order.

![Pair miss rates and ten-second median lag differences for both C2 runs](long-c2-timing.png)

## C4 had a distinct multi-second tail

The full C4 auto observation missed 28,425 of 72,000 units. Each group of four covered one scenario and returned 18,000 units. The nearest-peer distance for a call is the smallest of its three pairwise median gaps.

| Scenario | Nearest peer range (ms) | Miss rate |
|---|---:|---:|
| User interruption | 0.09–3.19 | 55.17% |
| User backchannel | 0.10–0.42 | 61.70% |
| Talking to other | 7.06–20.64 | 8.76% |
| Background speech | 6.01–8.80 | 32.29% |

The 5 ms split separates the first two scenarios from the last two exactly, so content and run order could explain differences here. All 775 lags above three seconds occurred in the final group, between input units 375 and 674 (about 30–54 s). Another 8,621 deadline misses occurred in the last two minutes across all groups. Maximum client loop lag was 21.67 ms, maximum input deviation 17.86 ms. The traces locate the stall but leave its cause open.

## Relationship to upstream profiling

[#5403](https://github.com/sgl-project/sglang-omni/issues/5403) measured queueing before Mimi Encode and a separate wait before LM scheduler request construction. Its server and workload differ. Our C2 lag differences cannot be reconstructed by adding its C4 stage medians. The [comparison](comparison-5403.md) lists matched settings and the short-call subset replay.

A controlled follow-up could hold the host, server and inputs fixed, alternate close and staggered arrivals and reverse launch order. Record send completion, WebSocket receipt, encode queue entry and departure, LM dispatch, request construction and completion on aligned clocks. Score separate unprofiled repetitions. The most useful test is whether reversing the within-cycle order moves the sustained latency penalty to the other call.
