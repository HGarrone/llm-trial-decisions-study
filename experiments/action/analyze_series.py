import argparse
import json

import numpy as np


def last_n(runs, n=30) -> np.ndarray:
    """Per-series success rate over the last n attempts."""
    out = []
    for series in runs:
        attempts = series[-n:] if len(series) >= n else series
        if not attempts:
            out.append(0.0)
            continue
        out.append(float(np.mean([int(a["success"]) for a in attempts])))
    return np.array(out, dtype=float)


def paired(a, b, rng, n_boot=4000) -> dict:
    """Paired comparison of two per-series arrays."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    m = diff.shape[0]
    idx = rng.integers(0, m, size=(n_boot, m))
    means = diff[idx].mean(axis=1)
    std = means.std(ddof=1)
    return {
        "mean": float(diff.mean()),
        "U": float(2.0 * std),
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
    }


def median_or_none(values):
    """Return median of non-None values and the non-None count."""
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None, 0
    return float(np.median(nums)), len(nums)


def _last30_u(vals):
    idx = np.random.default_rng(0).integers(0, vals.size, size=(4000, vals.size))
    means = vals[idx].mean(axis=1)
    return float(2.0 * means.std(ddof=1))


def table(data, ref, base, extra_once=None) -> str:
    """Build one markdown summary table for a series.py JSON file."""
    raw = data.get("raw", {})
    summary = data.get("summary", {})
    headers = [
        "method",
        "last 30 (%) ± U",
        f"vs {ref} (points) ± U, better/worse",
        f"vs {base} (points) ± U, better/worse",
        "first success: median (series reached)",
        "lock-in: median (series locked)",
        "ms/decision ± U",
        "wall s",
    ]
    if extra_once is not None:
        headers.append("one-off s")

    def cell_last30(name):
        vals = last_n(raw[name])
        return f"{100.0 * vals.mean():.1f}% ± {100.0 * _last30_u(vals):.1f}"

    def cell_vs(name, other):
        if other is None or other not in raw or name == other:
            return "—"
        p = paired(last_n(raw[name]), last_n(raw[other]), np.random.default_rng(0))
        mean = p["mean"] * 100.0
        u = p["U"] * 100.0
        return f"{mean:+.1f} ± {u:.1f}, {p['better']}/{p['worse']}"

    rows = []
    for name in raw:
        info = summary.get(name, {})
        first = info.get("first_success")
        lock = info.get("lock_in")
        if first is None:
            first_cell = "—"
        else:
            med, cnt = median_or_none(first)
            first_cell = "—" if med is None else f"{med:.1f} ({cnt})"
        if lock is None:
            lock_cell = "—"
        else:
            med, cnt = median_or_none(lock)
            lock_cell = "—" if med is None else f"{med:.1f} ({cnt})"

        ms = info.get("ms")
        ms_u = info.get("ms_U")
        ms_cell = "—" if ms is None else f"{float(ms):.2f} ± {float(ms_u):.2f}"

        wall = info.get("wall_s")
        wall_cell = "—" if wall is None else f"{float(wall):.2f}"

        row = [
            name,
            cell_last30(name),
            cell_vs(name, ref),
            cell_vs(name, base),
            first_cell,
            lock_cell,
            ms_cell,
            wall_cell,
        ]
        if extra_once is not None:
            sec = extra_once.get(name)
            row.append("—" if sec is None else f"{float(sec):.2f}")
        rows.append(row)

    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    """Parse arguments and print the markdown table."""
    parser = argparse.ArgumentParser(description="Summarize series.py JSON output.")
    parser.add_argument("path")
    parser.add_argument("--ref", default="forecast-plan-told")
    parser.add_argument("--base", default="linucb")
    parser.add_argument("--once", default="")
    args = parser.parse_args()

    with open(args.path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    extra_once = None
    if args.once.strip():
        extra_once = {}
        for item in args.once.split(","):
            item = item.strip()
            if not item:
                continue
            name, sec = item.split("=", 1)
            extra_once[name.strip()] = float(sec.strip())

    print(table(data, args.ref, args.base, extra_once))


if __name__ == "__main__":
    main()
