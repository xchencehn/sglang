"""Reproduce the four-card review comparison on a single A3 host."""

import json
import statistics
import sys
from pathlib import Path

import torch
import torch.distributed as dist

from bench_moe_tp_ep import (
    build_block,
    deepep_mode_record,
    environment_metadata,
    finalize_weights,
    load_real_weights,
    make_forward_batch,
    time_forward,
)
from environment import rank_mapping, version_record
from workload import make_input, tensor_hash

MODEL = "/workspace/model"
SEED = 20260922
PREFILL = [128, 512, 2048, 4096, 8192, 16384, 32768]
DECODE = [8, 32, 64, 128, 256, 512, 1001, 1]


def gather(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def check(output, counts, name, reference, in_hash, w_hash, backend, save):
    """Match every output element in rank order, outside event timing."""
    y = output.detach().cpu().contiguous()
    rank = dist.get_rank()
    assert tuple(y.shape) == (counts[rank], 2048)
    assert y.dtype == torch.bfloat16 and torch.isfinite(y).all().item()
    metadata = (in_hash, w_hash)
    assert len(set(gather(metadata))) == 1
    path = Path("refs") / f"{reference}-{name}.pt"
    if backend == "none":
        hashes = gather(tensor_hash(y))
        assert len(set(hashes)) == 1, hashes
        if save and rank == 0:
            torch.save(dict(y=y, metadata=metadata), path)
    dist.barrier()
    ref = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert metadata == ref["metadata"]
    tp = ref["y"]
    assert len(tp) == (counts[0] if backend == "none" else sum(counts))
    start = 0 if backend == "none" else sum(counts[:rank])
    target = tp[start : start + len(y)]
    error = (y.float() - target.float()).abs().max().item() if y.numel() else 0.0
    peak = target.abs().max().item() if target.numel() else 0.0
    pairs = gather((error, peak))
    max_err, max_ref = map(max, zip(*pairs))
    assert max_ref > 0
    ratio = max_err / max_ref
    assert ratio <= 0.02, (name, pairs, ratio)
    return dict(
        input_sha256=in_hash,
        max_abs=max_err,
        tp_amax=max_ref,
        normalized=ratio,
        local_error_peak=pairs,
        tp_replicas_equal=True if backend == "none" else None,
        output_sha256=gather(tensor_hash(y)),
    )


def trace_one(block, hidden, fb, backend):
    """Observe the selected Python dispatcher on an untimed forward."""
    seen = set()

    def trace(frame, event, arg):
        if event == "call":
            code = frame.f_code
            filename = code.co_filename
            if filename.endswith(("/ascend_ops.py", "/deepep.py", "/qwen3_moe.py")):
                seen.add(Path(filename).stem + "." + code.co_name)

    sys.setprofile(trace)
    try:
        y = block(hidden, fb)
    finally:
        sys.setprofile(None)
    torch.npu.synchronize()
    mode = None
    if backend == "deepep":
        mode = deepep_mode_record(block, backend, "auto")["resolved"]
        assert any(x.startswith("deepep.dispatch") for x in seen), seen
    elif backend == "ascend_ops":
        assert "ascend_ops.dispatch" in seen, seen
        mode = sorted(x for x in seen if x.startswith("ascend_ops._dispatch_"))
        assert mode
    else:
        assert "qwen3_moe.forward_normal" in seen, seen
    paths = gather(dict(mode=mode, calls=sorted(seen)))
    assert all(x["mode"] == mode for x in paths), paths
    return y, paths


def main():
    task = sys.argv[1]
    group, backend, run = task.split("-")
    smoke = group.startswith("test")
    warmup, iters = (2, 3) if smoke else (10, 30)
    ep = 1 if backend == "none" else 8
    block, cfg, sa = build_block(MODEL, ep, backend, "auto")
    rank = dist.get_rank()
    assert dist.get_world_size() == 8
    assert rank == torch.npu.current_device()
    assert (block.tp_size, block.ep_size) == (8 // ep, ep)
    if backend == "none":
        assert block.experts.reduce_results
    load_real_weights(block, cfg, MODEL)
    w_hash = block.benchmark_weight_sha256
    assert len(set(gather(w_hash))) == 1
    finalize_weights(block)
    meta = environment_metadata()
    if meta["hardware"]["driver"] is None:
        meta["hardware"]["driver"] = version_record([Path("/workspace/driver-version.info")])
    assert meta["hardware"]["driver"] and meta["hardware"]["cann"]
    placement = rank_mapping(meta["hardware"])
    assert [p["device"]["logical_id"] for p in placement] == list(range(8))
    assert len({p["device"]["uuid"] for p in placement}) == 8
    if rank == 0:
        print("READY", task, w_hash, flush=True)
    record = dict(
        task=task,
        metadata=meta,
        placement=placement,
        backend=backend,
        moe_tp=block.tp_size,
        ep=block.ep_size,
        weight_sha256=w_hash,
        warmup=warmup,
        iterations=iters,
        seed=SEED,
        cases=[],
    )
    cases = [
        ("prefill", [128] if smoke else PREFILL),
        ("decode", [8] if smoke else DECODE),
    ]
    with torch.inference_mode():
        for phase, sizes in cases:
            for n in sizes:
                key = f"{phase}-{n}"
                hidden, counts, in_hash = make_input(
                    n, cfg.hidden_size, backend, SEED, torch.device("npu")
                )
                fb = make_forward_batch(len(hidden), is_extend=(phase == "prefill"))
                y, paths = trace_one(block, hidden, fb, backend)
                acc = check(y, counts, key, group, in_hash, w_hash, backend, run == "1")
                del y
                samples, ranks = time_forward(block, hidden, fb, warmup, iters)
                median = statistics.median(s[0] for s in samples)
                row = dict(
                    phase=phase,
                    n=n,
                    counts=counts,
                    paths=paths,
                    accuracy=acc,
                    samples=samples,
                    ranks=ranks,
                    median_ms=median,
                )
                record["cases"].append(row)
                if rank == 0:
                    print(
                        "RESULT", task, key, paths[0]["mode"], acc["normalized"], median,
                        flush=True,
                    )
                    tmp = Path("out") / f"{task}.partial"
                    tmp.write_text(json.dumps(record, allow_nan=False))
                del hidden, fb
    dist.barrier()
    if rank == 0:
        tmp.rename(tmp.with_suffix(".json"))
        print("FINISHED", task, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
