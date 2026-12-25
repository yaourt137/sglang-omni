# PersonaPlex full-duplex serving on H100

Measurements for [P0-2 of the roadmap](https://github.com/sgl-project/sglang-omni/issues/3083), collected with server `be967415d` and recorder `fb9204cac`. The benchmark revision is pinned independently of subsequent PR updates.

- [Full eager sweep and reproduction steps](issue-1.md) · [Per-level results](levels.csv) · [Input hashes](inputs.csv)
- [Host and timing profiles](profiling.md) · [Comparison with upstream profiling](comparison-5403.md) · [32-call subset](diagnostic-32.json)
- [Encoder Graph measurements and batching compatibility](mimi-graph.md) · [Serial prototype on the measured revision](mimi-serial-reference.patch)

The 12 observations include repeated workloads. The two Modal C1 rows pool disjoint inputs after interruptions. Their startup and peak values describe the resumed allocation. Input hashes cover transmitted PCM. Each 360-second input repeats the corresponding source track and is trimmed at the source sample rate before conversion. Each trial uses its own verdict.
