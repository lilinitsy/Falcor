#!/usr/bin/env python3

"""Validate the RTXDI spatial-reuse KL-divergence map.

Loads ``rtxdi_kl_divergence_map.csv`` (columns
``x,y,kl,neighbour_x,neighbour_y,count_p,count_q``) and asserts:

  * ``kl`` is a real KL divergence between two empirical distributions, so it must be
    >= 0 everywhere (a negative value indicates a bug in the histogram/KL computation).

Prints summary statistics. Exits nonzero on any violation. A ``--selftest`` mode
synthesizes a plausible fixture so the tooling can be exercised without the renderer.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


COLUMNS = ["x", "y", "kl", "neighbour_x", "neighbour_y", "count_p", "count_q"]


def load_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def column(rows, field, dtype=float):
    return np.array([dtype(r[field]) for r in rows], dtype=dtype)


def infer_extent(rows):
    width = max(int(row["x"]) for row in rows) + 1
    height = max(int(row["y"]) for row in rows) + 1
    return width, height


def write_fixture(path, bad=False, seed=0):
    rng = np.random.default_rng(seed)
    width = height = 512
    rows = []

    def add_block(x0, x1, y0, y1, kl_mean, kl_std):
        for y in range(y0, y1):
            for x in range(x0, x1):
                count_p = int(rng.integers(16, 256))
                count_q = int(rng.integers(16, 256))
                kl = rng.normal(kl_mean, kl_std)
                if not bad:
                    kl = abs(kl)  # real KL is non-negative
                nx = min(width - 1, x + int(rng.integers(-8, 9)))
                ny = min(height - 1, y + int(rng.integers(-8, 9)))
                rows.append({
                    "x": x, "y": y, "kl": round(float(kl), 6),
                    "neighbour_x": max(0, nx), "neighbour_y": max(0, ny),
                    "count_p": count_p, "count_q": count_q,
                })

    add_block(40, 220, 40, 220, kl_mean=(-0.5 if bad else 0.02), kl_std=(0.2 if bad else 0.05))
    add_block(300, 480, 300, 480, kl_mean=0.8, kl_std=0.25)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return width, height, len(rows)


def validate(rows, epsilon):
    messages = []
    ok = True

    kl = column(rows, "kl")
    count_p = column(rows, "count_p", dtype=np.int64)
    count_q = column(rows, "count_q", dtype=np.int64)
    width, height = infer_extent(rows)

    neg_mask = kl < -epsilon
    neg_frac = float(neg_mask.mean())

    messages.append("=== RTXDI KL-divergence map validation ===")
    messages.append(f"rows (covered pixels): {len(rows)}")
    messages.append(f"extent: {width}x{height}")
    messages.append(f"epsilon (negativity tolerance): {epsilon:g}")
    messages.append("")
    messages.append(f"  kl       min={kl.min():.6g}  mean={kl.mean():.6g}  "
                    f"median={np.median(kl):.6g}  max={kl.max():.6g}  std={kl.std():.6g}")
    messages.append(f"  count_p  min={count_p.min()}  mean={count_p.mean():.1f}  max={count_p.max()}")
    messages.append(f"  count_q  min={count_q.min()}  mean={count_q.mean():.1f}  max={count_q.max()}")
    messages.append(f"  frac kl < -{epsilon:g}: {neg_frac:.6g}")
    messages.append("")

    # A real KL between two normalized empirical distributions is always >= 0.
    if neg_frac > 0.0:
        ok = False
        n_neg = int(neg_mask.sum())
        messages.append(f"[FAIL] {n_neg} pixel(s) ({neg_frac:.4%}) have kl < -{epsilon:g}; a real KL "
                        "between empirical distributions must be >= 0 (check the histogram/KL math).")
        worst = np.argsort(kl)[:5]
        messages.append("       worst offenders (x, y, kl):")
        for i in worst:
            if kl[i] < -epsilon:
                messages.append(f"         ({rows[i]['x']}, {rows[i]['y']}) kl={kl[i]:.6g}")
    else:
        messages.append(f"[PASS] all kl >= -{epsilon:g} (min={kl.min():.6g}).")

    messages.append("")
    messages.append("RESULT: " + ("PASS" if ok else "FAIL"))
    return ok, messages


def main():
    parser = argparse.ArgumentParser(
        description="Validate rtxdi_kl_divergence_map.csv (per-pixel KL divergence map)."
    )
    parser.add_argument("csv", type=Path, nargs="?", default=None, help="Path to rtxdi_kl_divergence_map.csv.")
    parser.add_argument("--epsilon", type=float, default=1e-6, help="Tolerance for negative kl before flagging a violation.")
    parser.add_argument("--selftest", action="store_true", help="Generate a synthetic fixture CSV (use --csv as output path), then validate it.")
    parser.add_argument("--bad", action="store_true", help="With --selftest, force a deliberately bad fixture (negative kl).")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for --selftest.")
    args = parser.parse_args()

    if args.selftest:
        out = args.csv or Path("rtxdi_kl_divergence_map.csv")
        width, height, n = write_fixture(out, bad=args.bad, seed=args.seed)
        print(f"[selftest] wrote {'BAD ' if args.bad else ''}fixture {out} ({n} rows, {width}x{height})")
        csv_path = out
    else:
        if args.csv is None:
            parser.error("csv path is required unless --selftest is given.")
        csv_path = args.csv

    rows = load_rows(csv_path)
    if not rows:
        print("No rows found in CSV.", file=sys.stderr)
        sys.exit(2)

    ok, messages = validate(rows, args.epsilon)
    print("\n".join(messages))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
