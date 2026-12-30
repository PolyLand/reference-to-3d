"""Propose local correspondences in overlapping photographs. Never transform or rescore an image."""

import argparse
import json
from pathlib import Path

import numpy as np
from vision_check import _ints, cv, load_image


def extract(bgr, roi=None):
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    keys, desc = cv.SIFT_create(contrastThreshold=0.024).detectAndCompute(gray, None)
    if roi is not None:
        x, y, w, h = _ints(roi, 4)
        if min(x, y) < 0 or min(w, h) < 1 or x + w > gray.shape[1] or y + h > gray.shape[0]:
            raise ValueError("ROI must lie inside each image")
    if desc is None:
        return np.empty((0, 2)), np.empty((0, 128), np.float32)
    xy = np.asarray([k.pt for k in keys], dtype=np.float64)
    if roi is not None:
        u, v = xy.T
        use = (u > x) & (u < x + w) & (v > y) & (v < y + h)
        xy, desc = xy[use], desc[use]
    # RootSIFT keeps the descriptor convention explicit.
    return xy, np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1.0))


def propose(a, b, seed=118):
    x, da = a
    y, db = b
    if min(len(x), len(y)) < 12:
        return []
    matcher = cv.BFMatcher(cv.NORM_L2)
    nn = matcher.knnMatch(da, db, k=2)
    rev = matcher.match(db, da)
    good = [
        (m.queryIdx, m.trainIdx, float(m.distance / n.distance))
        for m, n in nn
        if m.distance < 0.80 * n.distance and rev[m.trainIdx].trainIdx == m.queryIdx
    ]
    if len(good) < 12:
        return []
    i, j, _ = zip(*good)
    cv.setRNGSeed(seed)
    F, inlier = cv.findFundamentalMat(x[list(i)], y[list(j)], cv.USAC_MAGSAC, 1.4, 0.999, 2000)
    if F is None or inlier is None or not np.isfinite(F).all():
        return []
    return [p for p, keep in zip(good, inlier.ravel()) if keep]


def camera(c):
    K = np.eye(3)
    K[0, 0] = K[1, 1] = float(c["focal_px"])
    K[:2, 2] = c["center_px"]
    r = np.array([c["right"], np.negative(c["up"]), np.negative(c["near"])], float)
    t = -r @ c["eye"]
    if (
        not np.isfinite(np.r_[K.ravel(), r.ravel(), t]).all()
        or K[0, 0] <= 0
        or not np.allclose(r @ r.T, np.eye(3), atol=1e-5)
        or np.linalg.det(r) < 0
    ):
        raise ValueError("Invalid calibrated perspective view")
    return K, r, t


def epipolar_error(views, x, y):
    """Maximum of the two point-to-line distances, using supplied cameras only."""
    K, r, t = camera(views[0])
    L, s, u = camera(views[1])
    rel = s @ r.T
    a, b, c = u - rel @ t
    if np.linalg.norm([a, b, c]) < 1e-9:
        raise ValueError("No stereo baseline")
    cross = np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])
    F = np.linalg.inv(L.T) @ cross @ rel @ np.linalg.inv(K)
    x, y = np.asarray(x, float).reshape(-1, 2), np.asarray(y, float).reshape(-1, 2)
    la = cv.computeCorrespondEpilines(y[:, None, :], 2, F).reshape(-1, 3)
    lb = cv.computeCorrespondEpilines(x[:, None, :], 1, F).reshape(-1, 3)
    d = np.maximum(np.abs((x * la[:, :2]).sum(1) + la[:, 2]), np.abs((y * lb[:, :2]).sum(1) + lb[:, 2]))
    valid = np.minimum(np.linalg.norm(la[:, :2], axis=1), np.linalg.norm(lb[:, :2], axis=1)) > 0.5
    return np.where(valid, d, np.inf)


def audit(x, y, pairs, views=None, limit=2.0):
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Positive locked-camera tolerance required")
    rows = [dict(left=x[i].tolist(), right=y[j].tolist(), ratio=q) for i, j, q in pairs]
    report = dict(status="proposals_only", n=len(rows), pairs=rows)
    if not rows:
        report["status"] = "insufficient_matches"
        return report
    if views is None:
        return report
    d = epipolar_error(views, [q["left"] for q in rows], [q["right"] for q in rows])
    for v, row in zip(d, rows):
        row.update(epipolar_px=float(v) if np.isfinite(v) else None, within=bool(v <= limit))
    n = int(np.count_nonzero(d <= limit))
    report.update(within=n, limit_px=limit)
    if n < 12 or n / len(rows) < 0.75:
        report["status"] = "conflict_or_sparse"
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("left", type=Path)
    ap.add_argument("right", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument(
        "--cameras", type=Path, help="turntable.py report with views in the input pixel frames"
    )
    ap.add_argument("--ids", nargs=2, help="Two names from cameras.views")
    ap.add_argument("--limit", type=float, default=2.0)
    args = ap.parse_args()
    if bool(args.cameras) != bool(args.ids):
        ap.error("Give --cameras and --ids together")
    try:
        views = None
        if args.cameras:
            cams = json.loads(args.cameras.read_text(encoding="utf-8-sig"))["views"]
            views = [cams[k] for k in args.ids]
        (left, lsha), (right, rsha) = [load_image(p) for p in (args.left, args.right)]
        a, b = extract(left, args.roi), extract(right, args.roi)
        out = audit(a[0], b[0], propose(a, b), views, args.limit)
        out.update(
            sha256=[lsha, rsha],
            opencv=cv.__version__,
            roi=args.roi,
            views=args.ids,
            coordinates="OpenCV (0,0) at centre of upper-left pixel",
        )
        encoded = json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2)
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(encoded + "\n")
        print(out["status"], out["n"], out.get("within"))
    except (ValueError, KeyError, TypeError, OSError, cv.error) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
