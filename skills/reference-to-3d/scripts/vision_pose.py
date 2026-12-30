"""Try an extrinsic-only camera change against a held-out image. No scene or calibration is updated."""

import argparse
import json
from pathlib import Path

import numpy as np
from vision_pairs import camera, cv


def pose_only(view, xyz, xy, fit, tolerance=2.5):
    X, pixels = np.asarray(xyz, float), np.asarray(xy, float)
    fit = np.asarray(fit, bool)
    if (
        X.shape != (len(pixels), 3)
        or pixels.shape != (len(X), 2)
        or fit.shape != (len(X),)
        or not np.isfinite(X).all()
        or not np.isfinite(pixels).all()
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Invalid correspondences or tolerance")
    obj, img = X[fit], pixels[fit]
    if len(obj) < 8 or len(np.unique(obj, axis=0)) < 8 or np.linalg.matrix_rank(img - img.mean(0)) < 2:
        raise ValueError("Use at least eight distinct, spatially distributed control points")
    K, rotation, t = camera(view)
    r = cv.Rodrigues(rotation)[0]
    cv.setRNGSeed(241)
    ok, r2, t2, inside = cv.solvePnPRansac(
        obj,
        img,
        K,
        None,
        r.copy(),
        t[:, None].copy(),
        True,
        iterationsCount=500,
        reprojectionError=tolerance,
        confidence=0.999,
        flags=cv.SOLVEPNP_ITERATIVE,
    )
    if not ok or inside is None or len(inside) < max(6, 0.5 * len(obj)):
        raise ValueError("Unstable camera fit. Check identities, coverage and distortion")
    idx = inside.ravel()
    if len(np.unique(obj[idx], axis=0)) < 6 or np.linalg.matrix_rank(img[idx] - img[idx].mean(0)) < 2:
        raise ValueError("Insufficient spread in inliers")
    r2, t2 = cv.solvePnPRefineLM(obj[idx], img[idx], K, None, r2, t2)
    mat = cv.Rodrigues(r2)[0]
    if np.min((X @ mat.T + t2.reshape(3))[:, 2]) <= 0 or np.min((X @ rotation.T + t)[:, 2]) <= 0:
        raise ValueError("A point is behind the camera")
    a = cv.projectPoints(X, r, t, K, None)[0].reshape(-1, 2)
    b = cv.projectPoints(X, r2, t2, K, None)[0].reshape(-1, 2)
    if not np.isfinite(b).all():
        raise ValueError("Non-finite camera solution")
    return dict(
        locked=a,
        trial=b,
        K=K,
        rotation=mat,
        translation=t2.reshape(3),
        inliers=np.flatnonzero(fit)[idx],
        angle_deg=float(np.rad2deg(np.linalg.norm(cv.Rodrigues(mat @ rotation.T)[0]))),
    )


def _error(delta):
    e = np.linalg.norm(delta, axis=1)
    return dict(
        n=len(e),
        median_px=float(np.median(e)),
        p90_px=float(np.percentile(e, 90)),
        mean_px=float(np.mean(e)),
        median_delta_px=np.median(delta, axis=0).tolist(),
    )


def inspect(solution, split):
    v = split["view"]
    if v not in solution["holdout"]:
        raise ValueError("Re-run turntable.py with this view held out")
    groups = ("fit", "check", "near", "target")
    if any(not isinstance(split.get(k), list) or not split[k] for k in groups):
        raise ValueError("Provide four nonempty groups of landmark IDs")
    ids = [k for g in groups for k in split[g]]
    if len(set(ids)) != len(ids):
        raise ValueError("Fitting and checking groups must be disjoint")
    rows = [solution["points"][k] for k in ids]
    obs = [p["observations"][v] for p in rows]
    if not all(q["split"] == "holdout" for q in obs):
        raise ValueError("Points must be triangulated independently of this view")
    pixels = np.array([q["predicted_px"] for q in obs], float)
    # turntable.py exports predictions and unsigned errors; require original observations separately.
    xy = np.array([split["observed"][k] for k in ids], float)
    X = np.array([p["xyz"] for p in rows], float)
    labels = np.array([g for g in groups for _ in split[g]])
    res = pose_only(solution["views"][v], X, xy, labels == "fit", split.get("tolerance_px", 2.5))
    if not np.allclose(res["locked"], pixels, rtol=0, atol=1e-4):
        raise ValueError("Locked projections disagree. Check pixel conventions and camera axes")
    if not np.allclose(
        np.linalg.norm(pixels - xy, axis=1), [p["error_px"] for p in obs], rtol=0, atol=1e-4
    ):
        raise ValueError("Observations disagree with the frozen report")
    metrics = {
        g: {key: _error((res[key] - xy)[labels == g]) for key in ("locked", "trial")} for g in groups
    }
    # Match the pixel-level consistency tolerance above. Ignore solver round-off at a perfect fit.
    numeric_tolerance_px = 1.0e-4
    worsened = [
        g
        for g in groups
        if g != "fit"
        and any(
            metrics[g]["trial"][k] > metrics[g]["locked"][k] + numeric_tolerance_px
            for k in ("median_px", "p90_px")
        )
    ]
    return dict(
        view=v,
        opencv=cv.__version__,
        purpose="diagnostic_only",
        numeric_tolerance_px=numeric_tolerance_px,
        groups=metrics,
        held_groups_with_regression=worsened,
        angle_deg=res["angle_deg"],
        inliers=[ids[n] for n in res["inliers"]],
        points={
            k: dict(
                group=str(labels[i]),
                observed=xy[i].tolist(),
                locked=res["locked"][i].tolist(),
                trial=res["trial"][i].tolist(),
            )
            for i, k in enumerate(ids)
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("solution", type=Path, help="turntable.py result")
    ap.add_argument("split", type=Path, help="JSON with view, fit, check, near, target and observed")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    try:
        out = inspect(
            *(json.loads(p.read_text(encoding="utf-8-sig")) for p in (args.solution, args.split))
        )
        payload = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(payload + "\n")
    except (KeyError, TypeError, ValueError, OSError, cv.error) as exc:
        ap.error(str(exc))
    print(out["purpose"], out["held_groups_with_regression"])


if __name__ == "__main__":
    main()
