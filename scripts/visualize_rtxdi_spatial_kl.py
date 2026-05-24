#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def load_rows(path, frame, iteration):
    rows = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if frame is not None and int(row["frame"]) != frame:
                continue
            if iteration is not None and int(row["iteration"]) != iteration:
                continue
            rows.append(row)
    return rows


def infer_extent(rows):
    width = max(int(row["x"]) for row in rows) + 1
    height = max(int(row["y"]) for row in rows) + 1
    return width, height


def make_image(rows, field, width, height):
    image = np.full((height, width), np.nan, dtype=np.float32)
    for row in rows:
        x = int(row["x"])
        y = int(row["y"])
        image[y, x] = float(row[field])
    return image


def save_heatmap(image, title, output_path, cmap, percentile):
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        raise RuntimeError(f"No finite values to plot for {title}.")

    norm = None
    vmin = 0
    vmax = np.percentile(finite, percentile)
    if finite.min() < 0 and finite.max() > 0:
        limit = np.percentile(np.abs(finite), percentile)
        if limit <= 0:
            limit = float(np.abs(finite).max())
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        vmin = None
        vmax = None
    elif vmax <= 0:
        vmin = float(finite.min())
        vmax = float(finite.max())

    plt.figure(figsize=(10, 6))
    plt.imshow(image, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax, norm=norm)
    plt.title(title)
    plt.colorbar(label=title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualise RTXDI spatial reuse pointwise log-density KL analysis CSV output.")
    parser.add_argument("csv", type=Path, help="Path to rtxdi_pointwise_log_density_kl.csv.")
    parser.add_argument("--frame", type=int, default=None, help="Frame index to visualise. Defaults to all rows.")
    parser.add_argument("--iteration", type=int, default=None, help="Spatial iteration to visualise. Defaults to all rows.")
    parser.add_argument("--field", default="pointwise_log_density_kl", help="CSV field to visualise.")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--cmap", default="coolwarm", help="Matplotlib colour map.")
    parser.add_argument("--percentile", type=float, default=99.0, help="Upper percentile used for colour scaling.")
    args = parser.parse_args()

    rows = load_rows(args.csv, args.frame, args.iteration)
    if not rows:
        raise RuntimeError("No matching rows found.")

    width, height = infer_extent(rows)
    image = make_image(rows, args.field, width, height)

    suffix = args.field
    if args.frame is not None:
        suffix += f"_frame{args.frame}"
    if args.iteration is not None:
        suffix += f"_iter{args.iteration}"

    output_path = args.output or args.csv.with_name(f"{args.csv.stem}_{suffix}.png")
    save_heatmap(image, args.field, output_path, args.cmap, args.percentile)

    finite = image[np.isfinite(image)]
    print(f"Wrote {output_path}")
    print(f"Rows: {len(rows)}")
    print(f"{args.field}: min={finite.min():.6g}, mean={finite.mean():.6g}, max={finite.max():.6g}")


if __name__ == "__main__":
    main()
