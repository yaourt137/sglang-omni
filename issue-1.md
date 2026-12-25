# PersonaPlex P0-2 serving baseline on H100 with 498 FDB pairs and 360-second calls

For [P0-2 of #3083](https://github.com/sgl-project/sglang-omni/issues/3083), the original eager server passed both workloads at one call on Modal. With two long calls and MPS auto, one full run passed and one failed. Four long calls missed 39.48% of deadlines. On the measured RunPod instance both workloads exceeded the deadline target at one call.

## Workload and scoring

Each short level covers the 498 available FDB v1.5 pairs across user interruption, user backchannel, talking to other and background speech (200, 98, 100 and 100). The backchannel archive contains IDs 1–98. Each pair supplies overlap and clean inputs, giving 996 calls per level. Each long level uses IDs 1 and 2 per scenario, repeats each source waveform to 360 seconds before resampling and covers 16 calls of 4,500 units each.

The client sends 80 ms packets. Unit lag runs from completion of the last required input send to receipt of `sglang.unit.done`. The final padded unit waits for input end. First audio uses input readiness of the first audio-bearing unit. A pass requires zero failed sessions, admission denials and pacing violations, with at most 1% of units later than 80 ms. All twelve rows below had zero failures, denials and pacing violations, and every expected unit arrived.

Each workload ran with MPS off at increasing concurrency (1, 2, 4, 8, 16, …) until its first valid failure. MPS auto repeated that level. Two extra Modal observations tested long-call variability at C2 and capacity at C4. Across the 12 observations, the client recorded 5,092 calls and 1,351,720 input-bearing units, including repeated workloads. Each row has its own verdict. Probes and profiled runs are separate.

## Modal H100 80 GB

| Input | MPS | C | Mean open | Late / expected | Miss rate | Unit lag p50 / p90 / p99 (ms) | First audio p50 / p90 / p99 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| FDB | off | 1 | split | 17 / 169,544 | 0.0100% | 38.9 / 50.8 / 58.7 | 54.3 / 67.8 / 78.7 |
| FDB | off | 2 | 1.969 | 76,078 / 169,544 | 44.8721% | 69.1 / 110.3 / 195.5 | 108.9 / 118.8 / 155.4 |
| FDB | auto | 2 | 1.969 | 89,683 / 169,544 | 52.8966% | 84.1 / 170.0 / 916.3 | 104.6 / 116.4 / 170.4 |
| 360 s | off | 1 | split | 71 / 72,000 | 0.0986% | 49.0 / 57.1 / 63.9 | 72.1 / 127.0 / 150.2 |
| 360 s | off | 2 | 1.995 | 1,620 / 72,000 | 2.2500% | 43.1 / 63.7 / 218.6 | 66.9 / 939.0 / 1642.4 |
| 360 s | auto | 2 | 1.995 | 742 / 72,000 | 1.0306% | 44.1 / 68.4 / 80.2 | 83.6 / 214.0 / 403.7 |
| 360 s repeat | auto | 2 | 1.995 | 712 / 72,000 | 0.9889% | 39.0 / 64.2 / 79.9 | 92.3 / 559.0 / 947.5 |
| 360 s extra | auto | 4 | 3.986 | 28,425 / 72,000 | 39.4792% | 75.4 / 111.5 / 3041.5 | 156.4 / 1229.1 / 1230.1 |

Both C1 rows pool disjoint pairs across two allocations following interruptions. Short segments contributed 884 and 112 calls with mean open counts of 0.987 and 0.991. Long segments contributed eight calls each. The first long segment contains gaps from excluded calls, and the second averaged 0.997 open calls. Percentiles pool the underlying observations. This design gives full workload coverage across allocations. Each initial C2 off/auto comparison used one GPU for that workload.

The largest absolute input deviations were 15.75, 53.43 and 38.65 ms for the three short rows, and 48.51, 16.83, 7.52, 8.93 and 17.86 ms for the five long rows in table order. The C2 off and auto comparisons use the same inputs. Both supplemental long observations ran on fresh allocations.

The long C2 allowance is 720 misses. The initial auto run exceeded it by 22, and the repeat on a fresh allocation passed by eight. The repeat establishes one passing run at C2. The results support C1 across both workloads. At C4, all 775 lags above three seconds occurred about 30–54 seconds into the four background speech calls. All four scenario groups exceeded 1%.

## RunPod H100 80 GB SXM

| Input | MPS | C | Mean open | Late / expected | Miss rate | Unit lag p50 / p90 / p99 (ms) | First audio p50 / p90 / p99 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| FDB | off | 1 | 0.974 | 154,092 / 169,544 | 90.8861% | 151.8 / 500.8 / 1057.0 | 119.0 / 123.9 / 132.4 |
| FDB | auto | 1 | 0.974 | 158,542 / 169,544 | 93.5108% | 241.1 / 745.5 / 1390.8 | 121.0 / 125.6 / 133.1 |
| 360 s | off | 1 | 0.997 | 62,189 / 72,000 | 86.3736% | 288.1 / 3417.3 / 6719.4 | 123.9 / 128.1 / 137.7 |
| 360 s | auto | 1 | 0.997 | 66,547 / 72,000 | 92.4264% | 717.8 / 4616.2 / 8814.9 | 124.7 / 128.9 / 135.2 |

Maximum input deviations in table order were 5.17, 4.98, 5.63 and 5.00 ms. Both modes ran on one GPU, off first, with a single service per mode across the two workloads. Results characterize the tested allocations. CPU, driver, host and process history varied across environments.

## Startup and memory

The client sent the same clip after readiness and again immediately. The table reports first audio for those two calls and the whole-device memory peak sampled at 100 ms intervals. Modal C1 probes cover the resumed segments. Later processes can reuse caches.

| Environment | Workload | C | MPS | Cold / warm (ms) | Peak MiB |
|---|---|---:|---|---:|---:|
| Modal | FDB | 1 | off | 10964.3 / 74.6 | 58663 |
| Modal | FDB | 2 | off | 2271.4 / 71.6 | 58623 |
| Modal | FDB | 2 | auto | 2126.8 / 75.9 | 58678 |
| Modal | 360 s | 1 | off | 9478.9 / 66.6 | 58667 |
| Modal | 360 s | 2 | off | 1170.3 / 55.7 | 58627 |
| Modal | 360 s | 2 | auto | 1157.2 / 57.7 | 58682 |
| Modal | 360 s repeat | 2 | auto | 7649.1 / 50.3 | 58732 |
| Modal | 360 s extra | 4 | auto | 9041.5 / 65.0 | 58760 |
| RunPod | Both | 1 | off | 8581.6 / 129.0 | 59185 |
| RunPod | Both | 1 | auto | 624.2 / 123.7 | 59190 |

## Reproduction

- Server [be967415d](https://github.com/sgl-project/sglang-omni/pull/3399), original eager Mimi encoder. Overlay only `benchmarks/duplex/oracle.py` and `benchmarks/duplex/v15_runner.py` from [fb9204cac](https://github.com/sgl-project/sglang-omni/pull/3481/commits/fb9204cac2a4b0b4007419b6b96d5ad4ba622f36).
- Image `lmsysorg/sglang@sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e`, SGLang 0.5.22, PyTorch 2.14.1+cu130. Modal requested eight CPU cores and 32 GiB. Driver 620.70.10 for both long C2 auto runs, 620.70.06 for the first long C1 allocation and C4, 595.112.07 for RunPod.
- Model `nvidia/personaplex-7b-v1` at `fdaf4090a61cb315c138a1faee287ffd6c716309`. Input bundle SHA-256 `341032bed507049e7b8b2bdb623222c7d7a077e8de95d180c00d724aaa2cb876`. Offline replay checked transmitted PCM against the reference hashes.
- Set `CHECKPOINT` to the pinned local model snapshot and `MPS` to `off` or `auto`. Use localhost with mono PCM16 at 24 kHz.

```bash
OMP_NUM_THREADS=8 python -m sglang_omni.cli serve \
  --model-path "$CHECKPOINT" --variant session --enable-realtime --port 8000 \
  --max_sessions 16 --lm.engine.mem_fraction_static 0.7 --sampling.seed 7 --mps "$MPS"
```

Probe the same clip twice in each new process. Set `FDB_ROOT` to the prepared FDB directory and `PROBES` to a fresh output directory.

```bash
for phase in cold warm
do
  python -m benchmarks.eval.benchmark_duplex \
    --url ws://localhost:8000/v1/realtime --profile personaplex \
    --server-revision be967415da712799707e8988a0dbdd2291e17bd1 \
    --model nvidia/personaplex-7b-v1 --model-revision fdaf4090a61cb315c138a1faee287ffd6c716309 \
    --audio "$FDB_ROOT/user_backchannel/1/input.wav" --timeout 120 --output "$PROBES/$phase"
done
```

Run each level with the appropriate prepared dataset directory, concurrency and a fresh output path.

```bash
python -m benchmarks.eval.benchmark_duplex_serving sweep \
  --dataset v1.5 --concurrency "$LEVEL" --output "$OUT" -- \
  --url ws://localhost:8000/v1/realtime --profile personaplex \
  --server-revision be967415da712799707e8988a0dbdd2291e17bd1 \
  --model nvidia/personaplex-7b-v1 --model-revision fdaf4090a61cb315c138a1faee287ffd6c716309 \
  --dataset-root "$DATASET_ROOT" --dataset-revision full-fdb-498-pairs-and-long-8-pairs-see-plan-and-input-hashes \
  --timeout 600
```

[Runtime profiling in #5403](https://github.com/sgl-project/sglang-omni/issues/5403) uses the same benchmark client with a newer server and a 32-call short workload. It provides stage measurements for investigating the effect of send timing and batching. The earlier pilot covered 32 short calls and two long calls per level. The tables above report the expanded workloads.
