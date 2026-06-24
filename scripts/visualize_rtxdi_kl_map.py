#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIELDS = ("kl", "count_p", "count_q")


def load_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def infer_extent(rows):
    width = max(int(row["x"]) for row in rows) + 1
    height = max(int(row["y"]) for row in rows) + 1
    return width, height


def make_image(rows, field, width, height):
    image = np.full((height, width), np.nan, dtype=np.float32)
    for row in rows:
        image[int(row["y"]), int(row["x"])] = float(row[field])
    return image


def save_heatmap(image, title, output_path, cmap, percentile):
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        raise RuntimeError(f"No finite values to plot for {title}.")
    vmax = np.percentile(finite, percentile)
    if vmax <= 0:
        vmax = float(finite.max()) or 1.0

    plt.figure(figsize=(10, 6))
    plt.imshow(image, origin="upper", cmap=cmap, vmin=0.0, vmax=vmax)
    plt.title(title)
    plt.colorbar(label=title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_histogram(rows, output_path, percentile):
    kl = np.array([float(r["kl"]) for r in rows], dtype=np.float64)
    hi = np.percentile(kl, percentile)
    if hi <= 0:
        hi = float(kl.max()) or 1.0
    bins = np.linspace(0.0, hi, 80)

    plt.figure(figsize=(10, 6))
    plt.hist(kl, bins=bins, color="tab:blue",
             label=f"kl  (mean={kl.mean():.4g}, median={np.median(kl):.4g})")
    plt.title("Per-pixel KL divergence  D_KL(pixel || replacing neighbour)")
    plt.xlabel("KL divergence (nats)")
    plt.ylabel("pixel count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualise the RTXDI spatial-reuse KL-divergence per-pixel map CSV."
    )
    parser.add_argument("csv", type=Path, help="Path to rtxdi_kl_divergence_map.csv.")
    parser.add_argument("--field", default="kl", help=f"CSV field to drive the primary heatmap. One of {FIELDS}.")
    parser.add_argument("--cmap", default="viridis", help="Matplotlib colour map for the heatmaps.")
    parser.add_argument("--percentile", type=float, default=99.0, help="Upper percentile used for colour/axis scaling.")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path for the primary field heatmap. The coverage and histogram plots are written alongside it.")
    args = parser.parse_args()

    rows = load_rows(args.csv)
    if not rows:
        raise RuntimeError("No rows found in CSV.")
    if args.field not in FIELDS:
        raise SystemExit(f"--field must be one of {FIELDS}, got {args.field!r}.")

    width, height = infer_extent(rows)

    primary_out = args.output or args.csv.with_name(f"{args.csv.stem}_{args.field}.png")
    count_out = args.csv.with_name(f"{args.csv.stem}_count.png")
    hist_out = args.csv.with_name(f"{args.csv.stem}_hist.png")

    # 1. primary field (KL by default) heatmap
    primary = make_image(rows, args.field, width, height)
    save_heatmap(primary, args.field, primary_out, args.cmap, args.percentile)

    # 2. coverage map (how many of the pixel's own samples backed its distribution p)
    count_img = make_image(rows, "count_p", width, height)
    save_heatmap(count_img, "count_p", count_out, "magma", args.percentile)

    # 3. histogram of KL
    save_histogram(rows, hist_out, args.percentile)

    finite = primary[np.isfinite(primary)]
    print(f"Wrote {primary_out}")
    print(f"Wrote {count_out}")
    print(f"Wrote {hist_out}")
    print(f"Extent: {width}x{height}")
    print(f"Rows (covered pixels): {len(rows)}")
    print(f"{args.field}: min={finite.min():.6g}, mean={finite.mean():.6g}, max={finite.max():.6g}")


if __name__ == "__main__":
    main()
