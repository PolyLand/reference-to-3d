"""Optional OpenCV probes for repeat spacing, transverse features and foreground masks.
As in OpenCV, the first pixel centre is at (0, 0). Rectangles are integer xywh.
Only the annulus probe recentres a copy, exclusively to test periodicity.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

try:
    import cv2 as cv

    if not hasattr(cv, "warpPolar"):
        raise ImportError
except ImportError as exc:
    raise ImportError("Use ordinary Python with OpenCV 4, e.g. opencv-python-headless") from exc


def _vec(x, n):
    v = np.asarray(x, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"Expected {n} finite coordinates")
    return v


def _ints(x, n):
    v = _vec(x, n)
    if np.any(v != np.floor(v)):
        raise ValueError("Expected integers")
    return tuple(int(i) for i in v)


def load_image(path, reduction=1):
    """No EXIF rotation, auto crop, contrast stretch or fitted registration."""
    raw = Path(path).read_bytes()
    im = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_UNCHANGED)
    if im is None or im.dtype != np.uint8:
        raise ValueError(f"{path}: an 8-bit image is required")
    if im.ndim == 2:
        im = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        a = im[:, :, 3:].astype(np.uint16)
        im = 255 - (((255 - im[:, :, :3]).astype(np.uint16) * a + 127) // 255).astype(np.uint8)
    if im.shape[2] != 3:
        raise ValueError("Expected a grey, RGB or RGBA image")
    h, w = im.shape[:2]
    if type(reduction) is not int or reduction < 1 or h % reduction or w % reduction:
        raise ValueError("Reduction must be an explicit integer divisor of both dimensions")
    if reduction > 1:
        im = cv.resize(im, (w // reduction, h // reduction), interpolation=cv.INTER_AREA)
    return im, hashlib.sha256(raw).hexdigest()


def _peak(g, low, high):
    f = cv.dft(np.ascontiguousarray(g, np.float32), flags=cv.DFT_ROWS | cv.DFT_COMPLEX_OUTPUT)
    power = np.mean(np.sum(f**2, axis=2), axis=0)[low : high + 1]
    i, j = np.argsort(power)[::-1][:2]
    return dict(
        top=int(low + i),
        second=int(low + j),
        ratio=float(power[i] / max(power[j], 1e-8)),
        share=float(power[i] / max(power.sum(), 1e-8)),
    )


def _lag(g, low, high):
    """Autocorrelation of the unwrapped tangential gradient, independent of its intensity peak."""
    width = g.shape[1]
    q = cv.copyMakeBorder(g, 0, 0, 1, 1, cv.BORDER_WRAP)
    slope = cv.Sobel(q, cv.CV_32F, 1, 0)[:, 1:-1]
    cc = cv.matchTemplate(np.tile(slope, (1, 2)), slope, cv.TM_CCORR_NORMED)[0]
    left, right = math.floor(width / high), math.ceil(width / low)
    # A double or triple turn of the pattern can align slightly better on a pixel grid.
    # Take the first local maximum within 5% of the highest one, independently of the FFT.
    peaks = cv.dilate(cc[None, :], np.ones((1, 3), np.uint8))[0]
    i = np.arange(left, right + 1)
    hits = i[(cc[i] == peaks[i]) & (cc[i] >= 0.95 * cc[i].max())]
    if len(hits) == 0:
        return 0.0, 0.0
    j = int(hits[0])
    return width / j, float(cc[j])


def _spots(image, spec, centre, rectifier, band):
    """Count isolated dots in the original sensor grid, never across the polar seam."""
    levels = spec["thresholds"]
    bounds = _ints(spec["area_px"], 2)
    sign = spec["polarity"]
    if (
        len(levels) < 3
        or len(set(levels)) != len(levels)
        or not all(type(t) is int and 0 < t < 255 for t in levels)
        or not 0 < bounds[0] <= bounds[1]
        or sign not in ("dark", "bright")
    ):
        raise ValueError("Specify dark/bright, area bounds and >=3 distinct thresholds")
    h, w = image.shape[:2]
    support = np.linalg.norm(np.linalg.inv(rectifier), axis=1) + 2
    x, y = np.maximum(np.floor(centre - support).astype(int), 0)
    right, bottom = np.minimum(np.ceil(centre + support).astype(int), [w, h])
    gray = cv.cvtColor(image[y:bottom, x:right], cv.COLOR_BGR2GRAY)
    yy, xx = np.indices(gray.shape, dtype=np.float32)
    uv = np.stack([xx + x - centre[0], yy + y - centre[1]], axis=2) @ rectifier.T
    rr = np.linalg.norm(uv, axis=2)
    annulus = ((rr >= band[0]) & (rr <= band[1])).astype(np.uint8)
    border = annulus - cv.erode(annulus, np.ones((3, 3), np.uint8))
    reports = []
    previous = None
    stable = True
    for level in sorted(levels, reverse=sign == "bright"):
        mask = cv.inRange(gray, 0, level) if sign == "dark" else cv.inRange(gray, level, 255)
        _, labels, stats, centres = cv.connectedComponentsWithStats(mask & annulus)
        keep = (stats[:, 4] >= bounds[0]) & (stats[:, 4] <= bounds[1])
        keep[np.unique(labels[border > 0])] = False
        keep[0] = False
        ids = np.flatnonzero(keep)
        if previous is not None:
            # A stricter threshold's island must survive in exactly one distinct looser island.
            links = np.unique(labels[previous])
            stable = stable and len(reports[-1]["centres"]) == len(ids) and np.array_equal(links, ids)
        previous = keep[labels]
        reports.append(dict(level=level, centres=(centres[ids] + [x, y]).tolist()))
    count = len(reports[0]["centres"])
    return dict(
        visible_spots=count if stable and count else None,
        status="stable_components" if stable and count else "uncertain_components",
        levels=reports,
    )


def ring(image, p):
    """Inspect full, approximately frontal repeat patterns. A cycle is not a physical part count."""
    pts = np.asarray(p["outline"], np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 8 or not np.isfinite(pts).all():
        raise ValueError("Give at least 8 distributed points on one complete outer ellipse")
    h, w = image.shape[:2]
    if np.any(pts < 0) or np.any(pts > [w - 1, h - 1]):
        raise ValueError("Outline outside image")
    (cx, cy), (a, b), deg = cv.fitEllipse(pts)
    low, high = _ints(p.get("cycles", [8, 30]), 2)
    inner, outer = _vec(p.get("band", [0.625, 0.89]), 2)
    if not (3 <= low and low + 4 <= high <= 90 and 0.1 < inner < outer <= 1 and outer - inner >= 0.06):
        raise ValueError("Use a broad cycle range and a nonempty radial band within (0,1]")
    if not np.isfinite([cx, cy, a, b, deg]).all() or min(a, b) < 16 or max(a, b) > 2 * max(w, h):
        raise ValueError("Degenerate or undersampled ellipse")
    # Apply a symmetric affine correction to the ellipse for the count diagnostic alone.
    rot = cv.getRotationMatrix2D((0.0, 0.0), deg, 1.0)[:, :2]
    unit = (pts - [cx, cy]) @ rot.T * [2 / a, 2 / b]
    angles = np.sort(np.arctan2(unit[:, 1], unit[:, 0]))
    if (
        np.diff(np.r_[angles, angles[0] + 2 * math.pi]).max() > 1.7
        or np.percentile(np.abs(np.linalg.norm(unit, axis=1) - 1), 90) > 0.12
    ):
        raise ValueError("Partial or inconsistent ellipse, supply a complete outline")
    axis_ratio = min(a, b) / max(a, b)
    center = np.array([cx, cy])
    r = min(400, round(6 * (a + b) / 4))
    c = r + 2
    scale = rot.T @ np.diag([2 * r / a, 2 * r / b]) @ rot
    mat = np.c_[scale, c - scale @ center]
    square = cv.warpAffine(
        image, mat, (2 * c + 1, 2 * c + 1), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101
    )
    gray = cv.cvtColor(square, cv.COLOR_BGR2GRAY)
    # Find the centre from the broad rim, suppressing the marks of an odd repeat pattern.
    gray = cv.GaussianBlur(gray, (0, 0), max(1.0, r * 0.05))
    margin = round(c * 0.28)
    rev = cv.flip(gray, -1)[margin:-margin, margin:-margin]
    cc = cv.matchTemplate(gray, rev, cv.TM_CCOEFF_NORMED)
    _, symmetry, _, pos = cv.minMaxLoc(cc)
    shift = (np.array(pos) - margin) / 2
    adj = np.linalg.solve(scale, shift)
    # Flat patches have undefined centres. Do not report the first cell as a measured shift.
    flat = np.std(gray) < 1.0
    if flat:
        shift = np.zeros(2)
        adj = np.zeros(2)
    full = cv.warpPolar(
        square,
        (r, 720),
        tuple(c + shift),
        float(r),
        cv.WARP_POLAR_LINEAR | cv.WARP_FILL_OUTLIERS | cv.INTER_LINEAR,
    )
    zoom = full.transpose(1, 0, 2).copy()
    g = cv.cvtColor(zoom, cv.COLOR_BGR2GRAY).astype(np.float32)
    u, v = round(inner * r), round(outer * r)
    band = g[u:v]
    intensity = _peak(band, low, high)
    grad = cv.magnitude(cv.Sobel(g, cv.CV_32F, 1, 0), cv.Sobel(g, cv.CV_32F, 0, 1))
    magnitude = _peak(grad[u:v], low, high)
    lag, corr = _lag(band, low, high)
    top = intensity["top"]
    pitch = math.pi * min(a, b) * (inner + outer) / (2 * top)
    warnings = []
    # Conservative triage defaults, not estimates of statistical confidence.
    if p.get("complete") is not True:
        warnings.append("arc_not_confirmed_complete")
    if axis_ratio < 0.70 or pitch < 4.0:
        warnings.append("oblique_or_undersampled")
    if flat or float(np.mean(np.std(band, axis=1))) < 2.5:
        warnings.append("weak_angular_contrast")
    if symmetry < 0.60 or np.linalg.norm(shift) > 0.12 * r:
        warnings.append("uncertain_centre")
    support = np.linalg.norm(np.linalg.inv(scale), axis=1) * (v + 1)
    if (
        np.any(center + adj - support < 1)
        or np.any(center + adj + support > [w - 2, h - 2])
        or v + np.max(np.abs(shift)) > r
    ):
        warnings.append("clipped_band")
    if (
        intensity["ratio"] < 1.5
        or intensity["share"] < 0.16
        or magnitude["top"] != top
        or magnitude["ratio"] < 1.4
    ):
        warnings.append("competing_peaks")
    if corr < 0.30 or abs(lag - top) > 0.70:
        warnings.append("spacing_disagrees")
    result = dict(
        periods=None if warnings else top,
        reasons=warnings,
        intensity=intensity,
        gradient=magnitude,
        lag_cycles=lag,
        lag_correlation=corr,
        axis_ratio=axis_ratio,
        pitch_at_minor_axis_px=pitch,
        symmetry=symmetry,
        centre_adjustment_px=None if flat else adj.tolist(),
        raw_ellipse=[[cx, cy], [a, b], deg],
        radial_rows=[u, v],
    )
    result["spots"] = dict(visible_spots=None, status="periodicity_only")
    if "spots" in p:
        if "clipped_band" in warnings or "arc_not_confirmed_complete" in warnings:
            result["spots"]["status"] = "incomplete_ring"
        else:
            marks = _spots(image, p["spots"], center + adj, scale / r, (inner, outer))
            count = marks["visible_spots"]
            if count is not None and result["periods"] is not None and count != result["periods"]:
                marks["status"] = "period_count_conflict"
            result["spots"] = marks
    return result, zoom[u:v].copy()


def strip(image, p):
    """Signed luminance profile along a fixed direction, averaged across a narrow strip."""
    a, b = _vec(p["start"], 2), _vec(p["end"], 2)
    width = float(p["width"])
    length = float(np.linalg.norm(b - a))
    h, w = image.shape[:2]
    if not 4 <= length <= math.hypot(h, w) or not 1 <= width <= min(w, h):
        raise ValueError("Invalid strip length or width")
    axis = (b - a) / length
    normal = np.array([axis[1], -axis[0]])
    # Four samples per source pixel keep the trace smooth. They do not add resolution.
    t = np.linspace(0, length, round(length * 4) + 1)
    cross = np.linspace(-width / 2, width / 2, round(width * 4) + 1)
    if t.size * cross.size > 6_000_000:
        raise ValueError("Strip is too large for a local inspection")
    grid = a + t[:, None, None] * axis + cross[None, :, None] * normal
    if np.any(grid < 1) or np.any(grid > [w - 2, h - 2]):
        raise ValueError("Strip outside interpolation-safe image area")
    patch = cv.remap(image, grid.astype(np.float32), None, cv.INTER_CUBIC)
    z = cv.cvtColor(patch, cv.COLOR_BGR2GRAY).astype(np.float32)
    q = cv.GaussianBlur(z, (0, 0), 1.5)
    signal = cv.reduce(q, 1, cv.REDUCE_AVG).ravel()
    deriv = cv.Sobel(q, cv.CV_32F, 0, 1, scale=1.0 / (8 * t[1]))
    slope = cv.reduce(deriv, 1, cv.REDUCE_AVG).ravel()
    margin = min(4, len(t) // 6)
    i = margin + int(np.argmin(slope[margin:-margin]))
    j = margin + int(np.argmax(slope[margin:-margin]))
    status = []
    if -slope[i] < 6 or float(np.ptp(signal)) < 12:
        status.append("weak_falling_edge")
    if min(i, len(t) - 1 - i) * t[1] < 1:
        status.append("window_edge")
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(
        -slope,
        distance=2 / t[1],
        height=max(6.0, -0.82 * slope[i]),
        prominence=max(4.0, -0.25 * slope[i]),
    )
    if len(peaks) > 1:
        status.append("competing_falling_edges")
    # Do not return an apparent location on a constant, clipped or low-contrast strip.
    d = float(t[i]) if not status else None
    return dict(
        fall_px=d,
        rise_strength=float(max(0.0, slope[j])),
        fall_strength=float(max(0.0, -slope[i])),
        reasons=status,
        peaks_px=t[peaks].tolist(),
        falling_point=None if d is None else (a + d * axis).tolist(),
        length_px=length,
        mean_gray=signal.tolist(),
        derivative=slope.tolist(),
    ), patch


def blobs(image, p):
    """Suggest isolated spot centres. Presence or absence is not a physical part count."""
    x, y, w, h = _ints(p["roi"], 4)
    low, high = _vec(p["area_px"], 2)
    polarity = p["polarity"]
    dist = float(p["min_dist_px"])
    repeats = p.get("min_repeat", 6)
    if min(w, h) < 3 or min(x, y) < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
        raise ValueError("Blob ROI outside image or too small")
    if not (
        0 < low < high <= w * h
        and 0 < dist <= max(w, h)
        and polarity in ("dark", "bright")
        and type(repeats) is int
        and 2 <= repeats <= 22
    ):
        raise ValueError("Specify polarity, increasing area bounds, spacing and 2..22 repeatability")
    config = cv.SimpleBlobDetector_Params()
    config.minThreshold = 20
    config.maxThreshold = 240
    config.thresholdStep = 10
    config.minRepeatability = repeats
    config.minDistBetweenBlobs = dist
    config.filterByColor = True
    config.blobColor = 0 if polarity == "dark" else 255
    config.filterByArea = True
    config.minArea = low
    config.maxArea = high
    config.filterByCircularity = True
    config.minCircularity = 0.55
    config.filterByConvexity = True
    config.minConvexity = 0.75
    config.filterByInertia = True
    config.minInertiaRatio = 0.25
    crop = image[y : y + h, x : x + w]
    keys = cv.SimpleBlobDetector_create(config).detect(cv.cvtColor(crop, cv.COLOR_BGR2GRAY))
    centres = [[x + k.pt[0], y + k.pt[1]] for k in keys]
    viz = cv.drawKeypoints(crop, keys, None, (39, 253, 209), cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return dict(
        status="proposals_only" if keys else "no_candidates",
        centres=centres,
        diameters_px=[k.size for k in keys],
    ), viz


def hsv(image, p):
    x, y, w, h = _ints(p["roi"], 4)
    if min(w, h) < 1 or min(x, y) < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
        raise ValueError("Colour ROI outside image")
    region = cv.cvtColor(image[y : y + h, x : x + w], cv.COLOR_BGR2HSV)
    mask = np.zeros((h, w), np.uint8)
    if not p["ranges"]:
        raise ValueError("Specify inclusive HSV intervals")
    for low, high in p["ranges"]:
        a, b = _ints(low, 3), _ints(high, 3)
        if any(i < 0 or i > j or j > k for i, j, k in zip(a, b, [179, 255, 255])):
            raise ValueError("Use H in 0..179, S and V in 0..255. Split wraparound into two ranges")
        mask |= cv.inRange(region, a, b)
    min_size = p.get("min_area", 1)
    if type(min_size) is not int or min_size < 1:
        raise ValueError("min_area must be a positive pixel count")
    n, labels, stats, centers = cv.connectedComponentsWithStats(mask)
    ids = sorted((i for i in range(1, n) if stats[i, 4] >= min_size), key=lambda i: -stats[i, 4])
    mask = np.isin(labels, ids).astype(np.uint8) * 255
    out = dict(
        foreground_px=cv.countNonZero(mask),
        components=len(ids),
        major_axis_from_vertical_deg=None,
        reasons=[],
    )
    if not ids:
        out["reasons"].append("no_foreground")
        return out, mask
    i = ids[0]
    left, top, rw, rh, area = map(int, stats[i])
    out.update(
        largest_px=area, centre=(centers[i] + [x, y]).tolist(), largest_box=[x + left, y + top, rw, rh]
    )
    if left == 0 or top == 0 or left + rw == w or top + rh == h:
        out["reasons"].append("largest_component_clipped")
    if area < 20 or area < 0.7 * out["foreground_px"]:
        out["reasons"].append("small_or_competing_components")
    if not out["reasons"]:
        xy = cv.findNonZero((labels == i).astype(np.uint8)).reshape(-1, 2).astype(np.float32)
        _, axes, ev = cv.PCACompute2(xy, mean=None)
        ratio = float(ev[0, 0] / max(1.0e-8, ev[1, 0]))
        out["elongation_variance_ratio"] = ratio
        if ratio >= 4:
            dx, dy = axes[0]
            out["major_axis_from_vertical_deg"] = (math.degrees(math.atan2(dx, dy)) + 90) % 180 - 90
        else:
            out["reasons"].append("no_clear_axis")
    return out, mask


def _safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", value):
        raise ValueError("Use a short alphanumeric identifier with optional '-' or '_'")
    return value


def inspect(job, base, out):
    images, info, rows = {}, {}, []
    if not job["images"] or not job["probes"]:
        raise ValueError("Provide at least one image and one probe")
    for item in job["images"]:
        key = _safe_id(item["id"])
        if key.lower() in {k.lower() for k in images}:
            raise ValueError("Duplicate image id")
        im, sha = load_image(base / item["path"], item.get("reduction", 1))
        if images and im.shape != next(iter(images.values())).shape:
            raise ValueError(
                "Use a common locked grid. Set explicit integer reduction for supersampling"
            )
        images[key] = im
        info[key] = dict(shape_wh=list(im.shape[1::-1]), sha256=sha)
    ids = set()
    results = []
    for i, p in enumerate(job["probes"]):
        name = _safe_id(p["id"])
        if name.lower() in ids:
            raise ValueError("Duplicate probe id")
        ids.add(name.lower())
        kind = p["type"]
        fn = {"strip": strip, "ring": ring, "hsv": hsv, "blobs": blobs}[kind]
        selected = p.get("images", list(images))
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Probe requires distinct image ids")
        row = dict(id=name, type=kind, readings={})
        masks = {}
        for j, key in enumerate(selected):
            data, tile = fn(images[key], p)
            fname = f"{i:02d}-{name}-{j:02d}-{key}.png"
            row["readings"][key] = dict(data, tile=fname)
            results.append((fname, tile))
            if kind == "hsv":
                masks[key] = tile
        if masks and len(selected) > 1:
            # Reuse the skill's fixed-grid mask comparison, including the empty-union convention.
            from compare_masks import compare
            from PIL import Image

            ref = Image.fromarray(masks[selected[0]])
            keep = Image.new("L", ref.size, 255)
            row["mask_reference"] = selected[0]
            row["mask_comparisons"] = {}
            for key in selected[1:]:
                val, _ = compare(ref, Image.fromarray(masks[key]), keep)
                a, b = (row["readings"][k]["major_axis_from_vertical_deg"] for k in (selected[0], key))
                val["axis_delta_deg"] = None if a is None or b is None else (b - a + 90) % 180 - 90
                row["mask_comparisons"][key] = val
        rows.append(row)
    report = dict(
        opencv=cv.__version__,
        numpy=np.__version__,
        coordinates="OpenCV (0,0) at centre of upper-left pixel",
        source=job,
        images=info,
        probes=rows,
    )
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    # No input path can become an output, including via an alias or a symlink.
    out.mkdir(parents=True, exist_ok=False)
    for name, tile in results:
        cv.imencode(".png", tile)[1].tofile(out / name)
    (out / "measurements.json").write_text(payload + "\n", encoding="utf8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", type=Path)
    ap.add_argument("out", type=Path, help="New output directory")
    args = ap.parse_args()
    try:
        job = json.loads(args.job.read_text(encoding="utf-8-sig"))
        inspect(job, args.job.parent, args.out)
    except (ValueError, KeyError, TypeError, OSError, cv.error) as exc:
        ap.error(str(exc))
    print(args.out / "measurements.json")


if __name__ == "__main__":
    main()
