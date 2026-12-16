# Qwen3 MoE on four Ascend A3 cards (eight ranks)

Follow-up to [SGLang PR #39603](https://github.com/sgl-project/sglang/pull/39603#issuecomment-7736592919), measured on 2026-12-16.

**On four A3 cards, pure TP had the lowest median latency through 4,096 Prefill tokens and at all eight Decode sizes.** Several Decode results were close to DeepEP, including 1.0321 vs 1.0332 ms at 128 tokens. At 8,192 Prefill tokens DeepEP was 4.2% lower than TP, with overlapping run ranges. At 16,384 and 32,768 tokens both EP backends beat TP in all three runs. At 32,768 tokens, DeepEP reduced median latency by **20.85%** and `ascend_ops` by **18.46%** relative to TP. These findings apply to the isolated MoE block. End-to-end serving on four cards remains unmeasured.

## Layer-0 MoE latency

Each cell shows the median across three launches in milliseconds, followed by the
minimum and maximum launch medians in brackets. An EP/TP latency ratio below 1
favors that EP backend. The range shows observed variation across the launches.

| Phase | Global tokens | TP (ms) | DeepEP (ms) | `ascend_ops` (ms) | DeepEP / TP | `ascend_ops` / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 128 | 1.0063 [0.9681, 1.1186] | 1.7466 [1.6490, 1.8578] | 2.3571 [2.1684, 2.3627] | 1.736 | 2.342 |
| Prefill | 512 | 1.0292 [1.0192, 1.0814] | 1.7085 [1.6907, 1.7674] | 2.1886 [2.1500, 2.2836] | 1.660 | 2.127 |
| Prefill | 2,048 | 1.2871 [1.2817, 1.4345] | 1.8767 [1.7981, 2.0971] | 2.2862 [2.2543, 2.3354] | 1.458 | 1.776 |
| Prefill | 4,096 | 1.4909 [1.4391, 1.5015] | 1.9629 [1.9002, 1.9633] | 2.4437 [2.4373, 2.4642] | 1.317 | 1.639 |
| Prefill | 8,192 | 2.4912 [2.4543, 2.5267] | 2.3873 [2.3268, 2.4598] | 2.6988 [2.6781, 2.7714] | 0.958 | 1.083 |
| Prefill | 16,384 | 4.1355 [4.1084, 4.1650] | 3.4086 [3.3972, 3.5604] | 3.7868 [3.7476, 3.8086] | 0.824 | 0.916 |
| Prefill | 32,768 | 7.2939 [7.2116, 7.3159] | 5.7731 [5.7461, 5.8356] | 5.9472 [5.8890, 5.9620] | 0.791 | 0.815 |
| Decode | 1 | 1.0281 [0.9437, 1.0515] | 1.0756 [0.9532, 1.1919] | 1.4027 [1.3502, 1.4209] | 1.046 | 1.364 |
| Decode | 8 | 0.9979 [0.9910, 1.0544] | 1.0405 [1.0328, 1.0477] | 1.5928 [1.5279, 1.5964] | 1.043 | 1.596 |
| Decode | 32 | 0.9992 [0.9614, 1.0075] | 1.0811 [1.0299, 1.1622] | 1.5924 [1.5292, 1.6739] | 1.082 | 1.594 |
| Decode | 64 | 1.0089 [0.9334, 1.1402] | 1.0545 [0.9830, 1.2473] | 1.6085 [1.5917, 1.6412] | 1.045 | 1.594 |
| Decode | 128 | 1.0321 [1.0125, 1.1379] | 1.0332 [0.9887, 1.0589] | 1.5581 [1.5540, 1.5960] | 1.001 | 1.510 |
| Decode | 256 | 1.0256 [1.0177, 1.0286] | 1.0428 [1.0410, 1.0558] | 1.5790 [1.5380, 1.6101] | 1.017 | 1.540 |
| Decode | 512 | 1.0364 [1.0342, 1.0601] | 1.1739 [1.0559, 1.2439] | 1.6217 [1.5833, 1.6232] | 1.133 | 1.565 |
| Decode | 1,001 | 1.0829 [1.0469, 1.1253] | 1.1075 [1.1048, 1.2593] | 1.6584 [1.6530, 1.6692] | 1.023 | 1.531 |

The two EP paths achieved the same maximum normalized error of 0.007353.
All 90 EP comparisons passed. Each of the 45 TP checks also produced identical
replicas. At the two longest Prefill sizes, the slowest EP run for each backend
was still faster than the fastest TP run. At 8,192 tokens the ranges overlap,
so that point gives limited evidence for a precise crossover. The timing data
includes communication and expert computation together. It cannot isolate
which component caused the change in relative latency.

## What each run measures

One node hosted four Ascend A3 cards with two `Ascend910_9382` chips per card.
The eight ranks each used one chip. `npu-smi info -t topo` reported SIO within
a card and HCCS_SW across cards. The benchmark uses BF16, eager execution and
`torch.inference_mode()`. The workload is SGLang's `Qwen3MoeSparseMoeBlock`
at layer 0 of [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39).
It loads the actual router and the three projections for each of 128 experts
(385 tensors, top-8 routing, hidden size 2048, expert intermediate size 768).
The hidden states are **synthetic**, generated on CPU with seed 20260922 from a
normal distribution with standard deviation 0.5, then cast to BF16.

Each configuration processes the same global input. Pure TP uses TP=8, EP=1,
replicated inputs and a sharded intermediate dimension. The standalone block
enables `reduce_results` to include the TP output all-reduce. Both EP configurations
use TP=8, EP=8 (MoE TP=1), 16 experts per rank and disjoint contiguous input rows.
Remainders go to the first ranks. At N=1 seven source ranks are empty. An untimed
forward on every rank records the dispatch path. DeepEP selected normal for
Prefill and low latency for Decode. `ascend_ops` used AllToAllV and MC2,
respectively. Both EP paths had a Decode dispatch capacity of 128 tokens per
rank, sufficient for the largest local slice of 126. The MC2 implementation
pads internally to that capacity.

Each data point uses 10 warm-ups and 30 timed forwards after an untimed
correctness check. The interval covers gating, top-k, communication, expert
execution and reduction or combine. Broadcasting and slicing inputs,
correctness checks and output handling are outside the interval. The rank
barrier precedes the timed NPU events and device synchronization follows them.
For each iteration we take the maximum event duration over eight ranks.
We report the median of 30 such values, then the median over three independent
torchrun launches per backend. The launch order rotates each round.

The first TP launch supplies the reference for every phase and size. All eight
TP output hashes must match within each launch. EP ranks compare their complete
local output to the corresponding slice of the reference, including uneven or
empty slices. The normalized error is the global maximum absolute difference
divided by the global maximum absolute TP output. We check all outputs are finite,
require a nonzero reference peak and retain the 0.02 threshold from the original study.
The `accuracy` records refer to the untimed check at each point.

## Environment and reproduction

The runtime is from the `lmsysorg/sglang:cann9.2.0-a3-B064` image.
The local Docker image ID was `sha256:a5fba1f9e23e360cb33f5cac62095243c2d7c1b3b2ad16c22e52527ba6a8bd06`.
There was no registry digest available. The runtime checkout reported
[SGLang 3517fa1b93](https://github.com/sgl-project/sglang/commit/3517fa1b93c1e731a5845e1121305d9caa76c9c0).
The image contains packaging changes. The Git diff hash and exact package
versions are in each JSON record. The run used Python 3.12.15, SGLang 0.5.21,
torch 2.13.0+cpu, torch-npu 2.13.0, CANN 9.2.0, driver 25.5.0,
sgl-kernel-npu 2026.11.0.post4, DeepEP 1.0.0+cann.9.2.0.b237 and
Transformers 5.19.0. The earlier two-rank measurements in the parent directory
used a different software stack. Comparing absolute timings across those studies
would change both topology and software.

To repeat the run, use an A3 container exposing exactly eight chips, 8 GiB
shared memory and working HCCL. Put this directory at `/workspace` with a
writable, empty `out` and `refs` for a new run. Mount the host driver version file at
`/workspace/driver-version.info` if the standard location is unavailable.
Place `config.json`, `model.safetensors.index.json` and
`model-00001-of-00016.safetensors` from the pinned checkpoint in
`/workspace/model`. The first shard contains all the required layer-0 MoE
weights. Its SHA-256 is `454e77b346a61bfb201d54df60e15158838cf930617ee135113556204f2802b5`.

```bash
cd /workspace
mkdir -p refs out
bash bench/run.sh \
  a3-none-1 a3-deepep-1 a3-ascend_ops-1 \
  a3-deepep-2 a3-ascend_ops-2 a3-none-2 \
  a3-ascend_ops-3 a3-none-3 a3-deepep-3
```

To check the published measurements on CPU, run `python3 verify.py` in this
directory. The output should match [summary.json](summary.json).
The [nine raw records](out) include per-rank `[device_ms, wall_ms]` samples,
phase paths, reference peaks, per-rank errors, input and weight hashes.
Device UUIDs are replaced consistently by chip labels. The original model
weights and output tensors are excluded.
