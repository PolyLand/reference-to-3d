"""Optional perspective calibration and point triangulation for registered stills.

Inputs are named pixel observations, never image matching. Pixel origin is top left,
x right, y down. Camera near is the local +Z axis pointing *toward* the camera.
No registration or similarity fit is performed on check views.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def _number(x, name, positive=False):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or (positive and x <= 0):
        raise ValueError(f"Invalid {name}")
    return float(x)


def _vector(p, n, name):
    a = np.asarray(p, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {n} finite coordinates for {name}")
    return a


def camera(c):
    """Parse one camera. Columns in world space are right, up and near."""
    eye = _vector(c["eye"], 3, "eye")
    r = np.array([_vector(c[k], 3, k) for k in ("right", "up", "near")])
    if not np.allclose(r @ r.T, np.eye(3), atol=2e-5) or np.linalg.det(r) < .9999:
        raise ValueError("Expected a right-handed orthonormal camera frame")
    return (eye, r * np.array([[1], [-1], [-1]]),
            _vector(c["center_px"], 2, "center_px"), _number(c["focal_px"], "focal_px", True))


def orbit_camera(azimuth_deg, elevation_deg, focal_px, center_px, radius, target):
    """Z up. At azimuth zero the camera is on the -Y side, looking toward +Y."""
    a, e = np.deg2rad([azimuth_deg, elevation_deg])
    x = np.array([np.cos(a), np.sin(a), 0.])
    z = np.array([np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)])
    return dict(eye=(target + z*radius).tolist(), right=x.tolist(), up=np.cross(z, x).tolist(),
                near=z.tolist(), center_px=list(center_px), focal_px=float(focal_px))


def _arrays(cameras):
    return tuple(np.asarray(row) for row in zip(*(camera(c) for c in cameras.values())))


def _rays(cams, view, pix):
    eye, axes, center, f = cams
    uv = (pix - center[view]) / f[view, None]
    rays = np.einsum("ij,ijk->ik", np.c_[uv, np.ones(len(view))], axes[view])
    return eye[view], rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _project(cams, view, xyz):
    eye, axes, center, f = cams
    q = np.einsum("ijk,ik->ij", axes[view], xyz - eye[view])
    if np.any(q[:, 2] <= 0):
        raise ValueError("Point on or behind a camera")
    return center[view] + f[view, None] * q[:, :2] / q[:, 2, None]


def _linear(eyes, rays, groups, count):
    # Least squares distance to a set of 3D lines; one independent 3x3 system per track.
    h = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    a = np.zeros((count, 3, 3))
    b = np.zeros((count, 3))
    np.add.at(a, groups, h)
    np.add.at(b, groups, np.einsum("ijk,ik->ij", h, eyes))
    return np.linalg.solve(a, b[..., None])[..., 0]


def _baseline(eyes, rays):
    # Antiparallel rays do not determine depth either.
    i, j = np.triu_indices(len(eyes), 1)
    usable = np.linalg.norm(eyes[i] - eyes[j], axis=1) > 1e-10
    if not usable.any():
        return 0.
    dots = np.sum(rays[i] * rays[j], axis=1)
    return float(np.rad2deg(np.arccos(np.clip(np.min(np.abs(dots[usable])), 0, 1))))


def _orbit(views, spec, training, min_angle, noise):
    z = _number(spec["elevation_deg"], "elevation_deg")
    if abs(z) >= 89:
        raise ValueError("Expected a non-polar turntable")
    f = _number(spec["focal_px"], "focal_px", True)
    radius = _number(spec.get("radius", 1.), "radius", True)
    target = _vector(spec.get("target", [0, 0, 0]), 3, "target")
    params = spec.get("fit", [])
    if (not isinstance(params, list) or len(params) != len(set(params))
            or set(params) - {"focal_px", "elevation_deg"}):
        raise ValueError("fit accepts focal_px and/or elevation_deg")
    centers = [_vector(v.get("center_px", spec.get("center_px")), 2, "center_px") for v in views.values()]
    angle = [_number(v["azimuth_deg"], "azimuth_deg") for v in views.values()]
    if len(set(round(a % 360, 7) for a in angle)) != len(angle):
        raise ValueError("Duplicate angle; discard duplicate end frames")
    # The azimuth, per-view principal point, common optical target and radius fix
    # the gauge. Only explicitly named optical parameters can be refined.
    def decode(q):
        values = dict(zip(params, q))
        return z + np.rad2deg(values.get("elevation_deg", 0.)), f * np.exp(values.get("focal_px", 0.))

    def make(q):
        elev, focal = decode(q)
        return {k: orbit_camera(a, elev, focal, c, radius, target)
                for k, a, c in zip(views, angle, centers)}

    start = np.zeros(len(params))
    if not params:
        return make(start), dict(fit=[], elevation_deg=z, focal_px=f)
    initial = _arrays(make(start))
    keep = [(v, p) for v, p in training.values()
            if len(v) >= 3 and _baseline(*_rays(initial, v, p)) >= min_angle]
    if len(keep) < 6:
        raise ValueError("Need at least six well-spaced tracks with three training views for optical refinement")
    ids = np.repeat(np.arange(len(keep)), [len(v) for v, _ in keep])
    view, pix = [np.concatenate(x) for x in zip(*keep)]
    if len(set(view)) < 4 or np.linalg.matrix_rank(pix-pix.mean(0)) < 2:
        raise ValueError("Insufficient camera coverage or collinear image observations")

    def residual(q):
        cams = _arrays(make(q))
        eyes, rays = _rays(cams, view, pix)
        xyz = _linear(eyes, rays, ids, len(keep))
        return (_project(cams, view, xyz[ids]) - pix).ravel()

    bounds = {"focal_px": (-np.log(4), np.log(4)),
              "elevation_deg": tuple(np.deg2rad(np.array([-88., 88.])-z))}
    fit = least_squares(residual, start, loss="soft_l1", f_scale=noise,
                        bounds=np.array([bounds[k] for k in params]).T, x_scale="jac")
    if not fit.success or np.any(fit.active_mask):
        raise ValueError("Optical solution failed or reached its search limits; check framing and angle labels")
    sv = np.linalg.svd(fit.jac, compute_uv=False)
    if sv[-1] < 1e-5 or sv[-1]/sv[0] < 1e-6:
        raise ValueError("Optical parameters are not independently constrained")
    # Pixel sensitivity of the nonlinear profile; not a statistical confidence interval.
    sensitivity = np.linalg.norm(np.linalg.pinv(fit.jac), axis=1) * noise
    elev, focal = decode(fit.x)
    return make(fit.x), dict(fit=params, tracks_used=len(keep), elevation_deg=elev,
                             focal_px=focal, local_sensitivity=dict(zip(params, sensitivity.tolist())))


def summary(errors):
    if not errors:
        return {"count": 0}
    return dict(count=len(errors), median_px=float(np.median(errors)),
                p90_px=float(np.percentile(errors, 90)), max_px=float(max(errors)))


def solve(job):
    if job.get("mode") not in ("turntable", "calibrated"):
        raise ValueError("Choose turntable or calibrated perspective views; drawings need a separate workflow")
    views, tracks = job["views"], job.get("tracks")
    if isinstance(views, dict) and any("points" in v for v in views.values()):
        if "tracks" in job:
            raise ValueError("Supply tracks or per-view points, not both")
        tracks = {}
        for label, view in views.items():
            if not isinstance(view.get("points", {}), dict):
                raise ValueError("Expected a map of point IDs to pixels per view")
            for key, pixel in view.get("points", {}).items():
                tracks.setdefault(key, {})[label] = pixel
        views = {k: {field: v for field, v in row.items() if field != "points"}
                 for k, row in views.items()}
    if not isinstance(views, dict) or len(views) < 2 or not isinstance(tracks, dict) or not tracks:
        raise ValueError("Supply named views and nonempty pixel tracks")
    if not all(isinstance(k, str) and k for k in [*views, *tracks]):
        raise ValueError("Use nonempty string IDs for views and tracks")
    index = {name: i for i, name in enumerate(views)}
    held = job.get("holdout", [])
    if not isinstance(held, list) or set(held)-set(views) or len(set(held)) != len(held):
        raise ValueError("holdout must be a list of distinct view names")
    if len(views)-len(held) < 2:
        raise ValueError("Fewer than two training views")
    min_angle = _number(job.get("min_angle_deg", 5.), "min_angle_deg", True)
    if min_angle >= 90:
        raise ValueError("min_angle_deg must be below 90")
    noise = _number(job.get("noise_px", 1.5), "noise_px", True)
    data, train = {}, {}
    for key, records in tracks.items():
        if not isinstance(records, dict) or set(records)-set(views):
            raise ValueError(f"{key}: expected a map of known view IDs to pixel pairs")
        data[key] = {v: _vector(p, 2, "pixel") for v, p in records.items()}
        use = [v for v in records if v not in held]
        train[key] = (np.array([index[v] for v in use], dtype=int),
                      np.array([data[key][v] for v in use]).reshape(-1, 2))

    if job["mode"] == "turntable":
        views, profile = _orbit(views, job["orbit"], train, min_angle, noise)
    else:
        if "orbit" in job:
            raise ValueError("Do not mix locked cameras and optical estimation")
        profile = {"fit": []}
    cams = _arrays(views)
    results, rejected = {}, {}
    samples = {"train": [], "holdout": []}
    for key, (v, xy) in train.items():
        if len(v) < 2:
            rejected[key] = "fewer than two training views"
            continue
        eye, rays = _rays(cams, v, xy)
        angle = _baseline(eye, rays)
        if angle < min_angle:
            rejected[key] = "insufficient parallax"
            continue
        try:
            p0 = _linear(eye, rays, np.zeros(len(v), dtype=int), 1)[0]
            fit = least_squares(lambda x: (_project(cams, v, x) - xy).ravel(), p0,
                                loss="soft_l1", f_scale=noise)
            if not fit.success:
                rejected[key] = "triangulation did not converge"
                continue
            ids = np.array([index[j] for j in data[key]], dtype=int)
            predicted = _project(cams, ids, fit.x)
        except (ValueError, np.linalg.LinAlgError) as exc:
            rejected[key] = str(exc)
            continue
        residuals = {}
        for (j, obs), proj in zip(data[key].items(), predicted):
            value = float(np.linalg.norm(proj - obs))
            split = "holdout" if j in held else "train"
            samples[split].append(value)
            residuals[j] = dict(split=split, predicted_px=proj.tolist(), error_px=value)
        worst = max(residuals, key=lambda j: residuals[j]["error_px"])
        results[key] = dict(xyz=fit.x.tolist(), max_ray_angle_deg=angle, worst_view=worst,
                            max_error_px=residuals[worst]["error_px"], observations=residuals)
    if not results:
        raise ValueError(f"No triangulable tracks: {rejected}")
    report = dict(views=views, mode=job["mode"], calibration=profile,
                  frame="input coordinates" if job["mode"] == "calibrated" else "Z up, azimuth 0 from -Y",
                  points=results, rejected=rejected, holdout=held,
                  errors={k: summary(v) for k, v in samples.items()})
    warnings = []
    if (job["mode"] == "turntable" and
            profile["elevation_deg"] * job["orbit"]["elevation_deg"] < 0):
        warnings.append("Elevation changed sign; check vertical pixel convention and turn direction against an upright feature")
    if held and not samples["holdout"]:
        warnings.append("No usable holdout observations")
    report["warnings"] = warnings
    scale = job.get("scale")
    factor, unit = 1., "coordinate"
    if scale is not None:
        if (not isinstance(scale.get("pair"), list) or len(scale["pair"]) != 2
                or not all(isinstance(x, str) for x in scale["pair"])):
            raise ValueError("scale.pair must be a list of two point IDs")
        a, b = scale["pair"]
        if a not in results or b not in results or a == b:
            raise ValueError("Two distinct, reconstructed scale endpoints are required")
        dist = np.linalg.norm(np.subtract(results[a]["xyz"], results[b]["xyz"]))
        if dist < 1e-10 or not isinstance(scale["unit"], str) or not scale["unit"].strip():
            raise ValueError("Degenerate scale or missing units")
        factor = _number(scale["distance"], "distance", True)/dist
        unit = scale["unit"]
        report["scale"] = dict(pair=[a, b], unit=unit, units_per_coordinate=float(factor))
    report["measurements"] = []
    for pair in job.get("measure", []):
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(x, str) for x in pair):
            raise ValueError("measure expects a list of point ID pairs")
        a, b = pair
        if a == b or a not in results or b not in results:
            raise ValueError(f"Cannot measure {pair}; need two distinct reconstructed endpoints")
        length = np.linalg.norm(np.subtract(results[a]["xyz"], results[b]["xyz"]))
        report["measurements"].append(dict(pair=pair, distance=float(length*factor), unit=unit))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    if args.job.resolve() == args.out.resolve():
        ap.error("Output must differ from input")
    try:
        result = solve(json.loads(args.job.read_text(encoding="utf-8-sig")))
    except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as ex:
        ap.error(str(ex))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(errors=result["errors"], rejected=len(result["rejected"]),
                          measurements=result["measurements"], warnings=result["warnings"])))


if __name__ == "__main__":
    main()
