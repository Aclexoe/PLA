"""PLA segmentation, measurement and CLI. Bright fibers on dark background."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.stats import ttest_ind

import sim


def gray8(image):
    a = np.asarray(image, float)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Expected a finite 2D grayscale image")
    span = np.ptp(a)
    if span == 0:
        return np.zeros(a.shape, np.uint8)
    return np.rint((a - a.min()) * (255 / span)).astype(np.uint8)


def segment(image, threshold=None, canny=(50, 150), roi=None):
    """Recover binary foreground components supported by closed Canny edges."""
    a = gray8(image)
    if not (0 <= canny[0] < canny[1]) or (threshold is not None and not 0 <= threshold <= 255):
        raise ValueError("Invalid Canny or binary threshold")
    valid = np.ones(a.shape, bool) if roi is None else np.asarray(roi, bool)
    if valid.shape != a.shape or not valid.any():
        raise ValueError("ROI must match image and contain valid pixels")
    if threshold is None:
        threshold = cv2.threshold(a[valid], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    binary = ((a > threshold) & valid).astype(np.uint8)*255
    # Pad to avoid OpenCV border artifacts at the sides of the image.
    padded = np.pad(binary, 3)
    edges = cv2.Canny(padded, *canny)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def close(mask):
        return cv2.erode(cv2.dilate(mask, disk), disk)

    refined = close(edges)
    # Closing acts on edges only. Reconstruct the supported binary components
    # without bridging parallel fibers or turning background holes into fibers.
    count, labels = cv2.connectedComponents(binary)
    supported = np.zeros(count, np.uint8)
    near_edge = cv2.dilate(refined, disk)[3:-3, 3:-3] > 0
    supported[labels[near_edge]] = 255
    supported[0] = 0
    mask = supported[labels]
    return dict(gray=a, binary=binary, canny=edges[3:-3, 3:-3],
                closed=refined[3:-3, 3:-3], mask=mask), float(threshold)


def describe(values):
    v = np.asarray(values, float)
    sd = float(v.std(ddof=1)) if len(v) > 1 else None
    return dict(n=len(v), total=float(v.sum()), mean=float(v.mean()) if len(v) else None,
                sd=sd, sem=sd/np.sqrt(len(v)) if sd is not None else None)


def compare(group_a, group_b):
    """Independent replicate summaries only. Two-sided unpaired Student t-test."""
    a, b = (np.asarray(g, float) for g in (group_a, group_b))
    if any(g.ndim != 1 or len(g) < 2 or not np.isfinite(g).all() for g in (a, b)):
        raise ValueError("Provide at least two finite independent values per group")
    if a.var()+b.var() == 0:
        raise ValueError("Both groups have zero variance")
    result = ttest_ind(a, b, equal_var=True, alternative="two-sided")
    return dict(t=float(result.statistic), p=float(result.pvalue))


def measure(mask, pixel_um=None, roi=None, min_px2=0):
    """Polygon areas in pixel-center coordinates, external minus hole contours."""
    if pixel_um is not None and not (0 < pixel_um < np.inf):
        raise ValueError("pixel_um must be positive")
    if not 0 <= min_px2 < np.inf:
        raise ValueError("Invalid area cutoff")
    valid = np.ones(mask.shape, bool) if roi is None else np.asarray(roi, bool)
    if valid.shape != mask.shape or not valid.any():
        raise ValueError("Invalid ROI")
    m = ((mask != 0) & valid).astype(np.uint8)
    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    if hierarchy is not None:
        links = hierarchy[0]
        for i, (_, _, child, parent) in enumerate(links):
            if parent != -1:
                continue
            area = cv2.contourArea(contours[i])
            while child != -1:
                area -= cv2.contourArea(contours[child])
                child = links[child, 0]
            if area <= 0 or area < min_px2:
                continue
            x, y, w, h = cv2.boundingRect(contours[i])
            rows.append(dict(id=len(rows)+1, x=x, y=y, width=w, height=h,
                             area_px2=area, area_um2=None if pixel_um is None else area*pixel_um**2))
    unit = "px2" if pixel_um is None else "um2"
    summary = describe([row["area_"+unit] for row in rows])
    summary.update(unit=unit, pixel_um=pixel_um, min_px2=min_px2,
                   foreground_px=int(m.sum()), valid_px=int(valid.sum()),
                   fraction=float(m.sum()/valid.sum()))
    return rows, summary


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def save_png(path, a):
    cv2.imencode(".png", a)[1].tofile(path)


def analyze(image, out, *, pixel_um=None, roi=None, threshold=None, canny=(50, 150), min_px2=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stages, t = segment(image, threshold, canny, roi)
    rows, stats = measure(stages["mask"], pixel_um, roi, min_px2)
    stats.update(threshold=t, canny=list(canny))
    for key, a in stages.items():
        save_png(out/(key+".png"), a)
    with (out/"areas.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames="id x y width height area_px2 area_um2".split())
        writer.writeheader()
        writer.writerows(rows)
    save_json(out/"summary.json", stats)
    return stages, stats


def read_image(path, channel=None):
    if path.suffix.lower() in (".tif", ".tiff"):
        a = tifffile.imread(path)
    else:
        a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError("Cannot decode image")
        if a.ndim == 3:
            a = a[:, :, :3][:, :, ::-1]
    if a.ndim == 3 and a.shape[-1] in (3, 4) and channel:
        return a[..., "rgb".index(channel)]
    if a.ndim != 2:
        raise ValueError("Use --channel r/g/b for RGB or --raw for a SIM stack")
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--raw", action="store_true", help="15-frame TIFF, orientation-major")
    p.add_argument("--channel", choices=list("rgb"))
    p.add_argument("--roi", type=Path, help="nonzero grayscale pixels are included")
    p.add_argument("--pixel-um", type=float)
    p.add_argument("--threshold", type=float, help="0-255 after normalization, default Otsu")
    p.add_argument("--canny", nargs=2, type=float, default=(50, 150))
    p.add_argument("--min-px2", type=float, default=0)
    p.add_argument("--cutoff", type=float, help="OTF cutoff, cycles/pixel")
    p.add_argument("--band", nargs=2, type=float, help="carrier search band, cycles/pixel")
    p.add_argument("--modulation", type=float, default=.8)
    p.add_argument("--wiener", type=float, default=.01)
    args = p.parse_args()
    if args.raw:
        if args.cutoff is None or args.band is None or args.channel:
            p.error("Raw mode needs --cutoff and --band and a grayscale TIFF")
        config = dict(cutoff=args.cutoff, band=args.band, modulation=args.modulation,
                      wiener=args.wiener)
        image, estimates = sim.reconstruct(tifffile.imread(args.image), **config)
        args.out.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(args.out/"sim.tif", image.astype("float32"))
        save_json(args.out/"parameters.json", dict(**config, estimates=estimates))
    else:
        image = read_image(args.image, args.channel)
    _, stats = analyze(image, args.out, pixel_um=args.pixel_um,
                       roi=read_image(args.roi) if args.roi else None,
                       threshold=args.threshold, canny=args.canny, min_px2=args.min_px2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
