"""Validate the archived, redacted 8-rank event traces using the standard library."""

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKENDS = ["none", "deepep", "ascend_ops"]
SIZES = {
    "prefill": [128, 512, 2048, 4096, 8192, 16384, 32768],
    "decode": [1, 8, 32, 64, 128, 256, 512, 1001],
}
KEYS = [(p, n) for p, ns in SIZES.items() for n in ns]


def check_case(row, backend):
    phase, n = row["phase"], row["n"]
    tp = backend == "none"
    q, r = divmod(n, 8)
    counts = [n] * 8 if tp else [q + (rank < r) for rank in range(8)]
    assert row["counts"] == counts
    assert len(row["paths"]) == 8
    for path in row["paths"]:
        if tp:
            assert "qwen3_moe.forward_normal" in path["calls"]
        elif backend == "deepep":
            assert path["mode"] == ("normal" if phase == "prefill" else "low_latency")
            assert {"deepep.dispatch", "deepep.combine"} <= set(path["calls"])
        else:
            op = "alltoallv" if phase == "prefill" else "mc2"
            for action in ("dispatch", "combine"):
                assert f"ascend_ops._{action}_{op}" in path["calls"]

    acc = row["accuracy"]
    assert len(acc["output_sha256"]) == 8
    if tp:
        assert acc["tp_replicas_equal"] and len(set(acc["output_sha256"])) == 1
    assert len(acc["local_error_peak"]) == 8
    err, ref = map(max, zip(*acc["local_error_peak"]))
    assert ref == acc["tp_amax"] > 0 and err == acc["max_abs"]
    assert 0 <= err / ref == acc["normalized"] <= 0.02

    ranks = row["ranks"]
    assert len(ranks) == 8 and all(len(r) == 30 for r in ranks)
    for rank in ranks:
        for pair in rank:
            assert len(pair) == 2 and all(math.isfinite(t) and t > 0 for t in pair)
    maxima = [list(map(max, zip(*samples))) for samples in zip(*ranks)]
    assert maxima == row["samples"]
    assert statistics.median(x[0] for x in maxima) == row["median_ms"]


def key(row):
    return row["phase"], row["n"]


def validate(raw):
    records = {}
    inputs, peaks = {}, {}
    ref = raw[0]
    meta = ref["metadata"]
    for name, sha in meta["scripts_sha256"].items():
        assert hashlib.sha256((ROOT / "bench" / name).read_bytes()).hexdigest() == sha
    assert meta["environment"]["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"] == "128"
    assert len({x["device"]["uuid"] for x in ref["placement"]}) == 8
    for d in raw:
        backend = d["backend"]
        assert d["metadata"] == meta and d["placement"] == ref["placement"]
        assert d["weight_sha256"] == ref["weight_sha256"] and d["seed"] == 20260922
        assert (d["warmup"], d["iterations"]) == (10, 30)
        assert (d["moe_tp"], d["ep"]) == ((8, 1) if backend == "none" else (1, 8))
        assert sorted(map(key, d["cases"])) == sorted(KEYS)
        assert d["task"] not in records
        records[d["task"]] = {}
        for row in d["cases"]:
            check_case(row, backend)
            k = key(row)
            a = row["accuracy"]
            assert inputs.setdefault(k, a["input_sha256"]) == a["input_sha256"]
            assert peaks.setdefault(k, a["tp_amax"]) == a["tp_amax"]
            records[d["task"]][k] = row
    return records


def summarize(records):
    assert len(records) == 9
    result = []
    for phase, n in KEYS:
        entry = dict(phase=phase, n=n)
        for b in BACKENDS:
            rows = [records[f"a3-{b}-{r}"][phase, n] for r in (1, 2, 3)]
            values = [row["median_ms"] for row in rows]
            entry[b] = dict(
                run_medians_ms=values,
                median_ms=statistics.median(values),
                worst_normalized=max(row["accuracy"]["normalized"] for row in rows),
            )
        for b in BACKENDS[1:]:
            entry[b]["over_tp"] = entry[b]["median_ms"] / entry["none"]["median_ms"]
        result.append(entry)
    return result


def main():
    if not __debug__:
        raise RuntimeError("Checks require an interpreter without -O")
    raw = []
    for b in BACKENDS:
        for r in (1, 2, 3):
            name = f"a3-{b}-{r}"
            d = json.loads((ROOT / "out" / f"{name}.json").read_text())
            assert d["backend"] == b and d["task"] == name
            raw.append(d)
    results = summarize(validate(raw))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
