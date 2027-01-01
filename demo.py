"""Run a synthetic benchmark and, optionally, a local PDF figure comparison."""
import argparse
import csv
import io
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tifffile

from pla import analyze, gray8, measure, save_json, save_png, segment
import sim


def montage(path, panels, columns, title):
    rows = len(panels)//columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns*3.6, rows*3.75+.55),
                             layout="constrained", facecolor="#f4f7fa")
    fig.suptitle(title, fontsize=16, color="#12324a", weight="bold")
    for ax, (label, a) in zip(axes.flat, panels):
        ax.imshow(a, cmap="gray", interpolation="nearest")
        ax.set_title(label, fontsize=11, color="#18374a")
        ax.set_axis_off()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def synthetic(out):
    truth, raw, p = sim.simulate()
    config = dict(cutoff=.24, band=(.1, .19), modulation=.8, wiener=.01)
    recon, estimates = sim.reconstruct(raw, **config)
    stages, _ = analyze(recon, out)
    tifffile.imwrite(out/"raw.tif", raw.astype("float32"), photometric="minisblack")
    tifffile.imwrite(out/"sim.tif", recon.astype("float32"))
    wide = raw.mean(axis=0)
    errors = np.array([[e["px"], e["py"]] for e in estimates])-p
    phases = np.array([e["phase_rad"] for e in estimates])
    phase_err = np.angle(np.exp(1j*(phases-sim.PHASES-.31)))
    scores = dict(mean_rmse=np.sqrt(np.mean((wide-truth)**2)),
                  sim_rmse=np.sqrt(np.mean((recon-truth)**2)),
                  max_carrier_error=float(np.max(np.linalg.norm(errors, axis=1))),
                  max_phase_error_rad=float(np.max(abs(phase_err))),
                  mask_dice=dice(stages["mask"]>0, truth>.5))
    print("Synthetic", scores)
    save_json(out/"benchmark.json", dict(config=config, scores=scores, estimates=estimates))
    montage(out/"overview.png", [("Known target", truth), ("15-frame mean", wide),
            ("Reconstruction", recon), ("PLA mask", stages["mask"])], 4,
            "Simulated SHG-SIM   /   3 orientations × 5 phases")


def dice(a, b):
    return float(2*np.count_nonzero(a & b)/(a.sum()+b.sum()))


def figure(doc, page, size):
    for ref in doc[page-1].get_images():
        if ref[2:4] == size:
            return np.array(Image.open(io.BytesIO(doc.extract_image(ref[0])["image"])).convert("RGB"))
    raise ValueError(f"Expected the supplied PDF layout on page {page}")


def fig3(doc, out):
    a = figure(doc, 5, (2050, 2127))
    ref = a[1704:2094, 693:1141].mean(axis=2) > 127
    signal = cv2.resize(a[1701:2094, 75:498, 1], ref.shape[::-1], interpolation=cv2.INTER_LINEAR)
    stages, stats = analyze(signal, out)
    # Register for scoring ONLY, after running PLA. The two illustrations
    # have different crop extents. No reference enters the segmentation.
    matrix = np.eye(2, 3, dtype=np.float32)
    for kernel in (19, 11, 5, 3):
        _, matrix = cv2.findTransformECC(ref.astype(np.uint8)*255, signal, matrix,
                                         cv2.MOTION_AFFINE, (3, 150, 1e-6), None, kernel)

    def warp(mask):
        return cv2.warpAffine(mask, matrix, ref.shape[::-1],
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0

    valid = warp(np.ones_like(signal))
    pred = warp(stages["mask"])
    sensitivity = {}
    for scale in (.5, .75, 1., 1.25):
        m = segment(signal, threshold=stats["threshold"]*scale)[0]["mask"]
        sensitivity[str(scale)] = dice(warp(m), ref & valid)
    agreement = dict(dice_before_registration=dice(stages["mask"]>0, ref),
                     affine_ref_to_signal=matrix.tolist(), overlap=float(valid.mean()),
                     dice=dice(pred, ref & valid),
                     iou=float((pred & ref).sum()/((pred | ref) & valid).sum()),
                     dice_by_threshold_factor=sensitivity,
                     reference_fraction=float(ref[valid].mean()),
                     predicted_fraction=float(pred[valid].mean()))
    print("Fig. 3", agreement)
    save_json(out/"agreement.json", agreement)
    save_png(out/"reference.png", ref.astype(np.uint8)*255)
    overlay = np.zeros((*ref.shape, 3), np.uint8)
    overlay[ref & pred] = [238, 242, 248]
    overlay[ref & ~pred] = [66, 160, 255]
    overlay[pred & ~ref] = [255, 125, 58]
    overlay[~valid] = [53, 59, 66]
    montage(out/"comparison.png", [("Input · green channel", signal),
            (f"Binary · Otsu {stats['threshold']:.0f}", stages["binary"]),
            ("Canny + closing", stages["closed"]), ("PLA foreground · aligned", pred),
            ("Published illustration", ref), ("Blue = reference only   /   Orange = PLA only", overlay)],
            3, f"Figure 3   /   Registered overlap     ·     Dice {agreement['dice']:.3f}")


def regions(panel, key, top):
    # Coordinates read from the yellow dashed lines in the supplied Figure 5.
    if key == "d":
        left = [(850, -3), (910, 28), (960, 51), (1030, 72), (1110, 89), (1275, 116)]
        right = [(666, 226), (855, 237), (910, 249), (996, 282), (1090, 272), (1275, 289)]
        labels = [(0, 667, 119, 744), (130, 681, 205, 745), (260, 775, 325, 837),
                  (275, 670, 590, 755), (513, 1229, 616, 1259)]
    else:
        left = [(211, -3), (280, 30), (350, 59), (435, 80), (540, 101), (655, 121)]
        right = [(25, 252), (225, 263), (280, 275), (380, 309), (490, 299), (655, 315)]
        labels = [(0, 25, 115, 89), (165, 34, 240, 102), (275, 34, 345, 102),
                  (447, 34, 615, 119), (503, 620, 618, 648)]
    y, x = np.ogrid[top:top+panel.shape[0], :panel.shape[1]]
    l = np.interp(y, *zip(*left))
    r = np.interp(y, *zip(*right))
    valid = ((y < left[0][0]) | (abs(x-l)>9)) & (abs(x-r)>9)
    for x1, y1, x2, y2 in labels:
        valid[y1-top:y2-top, x1:x2] = False
    valid &= cv2.dilate((panel[..., 0] > 85).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    return np.where(valid, 1 + (x >= l).astype(int) + (x >= r), 0).astype(np.uint8)


def fig5(doc, out):
    a = figure(doc, 8, (2050, 1314))
    panels, summary = [], {}
    for key, top, bottom, bar in [("c", 25, 652, 92), ("d", 666, 1273, 88)]:
        panel = a[top:bottom, 757:1380]
        label = regions(panel, key, top)
        # Exclude white/yellow annotations and suppress their JPEG fringes.
        g = cv2.subtract(panel[..., 1], panel[..., 0])
        g[label == 0] = 0
        _, stats = analyze(g, out/key, roi=label>0, pixel_um=10/bar)
        save_png(out/key/"regions.png", label)
        mask = np.zeros_like(g)
        colors = np.array([[0, 0, 0], [65, 169, 245], [243, 153, 64], [65, 211, 156]], np.uint8)
        for i in range(1, 4):
            name = key+str(i)
            steps, result = analyze(g, out/name, pixel_um=10/bar, roi=label==i, threshold=stats["threshold"])
            mask |= steps["mask"]
            sensitivity = {}
            for factor in (.8, 1., 1.2):
                t = min(255, factor*stats["threshold"])
                m = segment(g, threshold=t, roi=label==i)[0]["mask"]
                sensitivity[str(factor)] = measure(m, 10/bar, label==i)[1]["mean"]
            summary[name] = dict(**result, mean_by_threshold_factor=sensitivity)
            print(name, result["n"], result["mean"], result["fraction"], sensitivity)
        view = colors[label]
        view[mask==0] //= 6
        panels.extend([(f"Figure 5 · {key}1–{key}3", panel), ("Cleaned SHG signal", g),
                       ("Interior / boundary / normal", view)])
    save_json(out/"regions.json", summary)
    with (out/"comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["region", "paper_mean_unit_unspecified", "contour_count",
                         "estimated_mean_um2", "threshold", "mean_80pct_threshold_um2",
                         "mean_120pct_threshold_um2", "foreground_fraction"])
        paper = dict(c1=.3944, c2=.4728, c3=1.110, d1=.0222, d2=.1911, d3=.5288)
        for name, row in summary.items():
            sweep = row["mean_by_threshold_factor"]
            writer.writerow([name, paper[name], row["n"], row["mean"], row["threshold"],
                             sweep["0.8"], sweep["1.2"], row["fraction"]])
    montage(out/"comparison.png", panels, 3, "Figure 5   /   Approximate regions from printed panels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    synthetic(args.out/"synthetic")
    if args.pdf:
        import pymupdf
        with pymupdf.open(args.pdf) as doc:
            fig3(doc, args.out/"fig3")
            fig5(doc, args.out/"fig5")
