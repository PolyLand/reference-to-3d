"""Measure visible annotated spans against registered linework or a rendered alpha boundary."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from compare_traces import sample_by_length, segments


def read_edges(path, source, threshold):
    with Image.open(path) as image:
        if source == "alpha":
            if "A" not in image.getbands() and "transparency" not in image.info:
                raise ValueError(f"{path}: expected an alpha channel")
            inside = np.asarray(image.convert("RGBA").getchannel("A")) >= threshold
            # A crop through solid material is not a physical edge. Extract before applying any ROI.
            return inside & ~ndimage.binary_erosion(inside, border_value=1)
        paper = Image.new("RGBA", image.size, "white")
        paper.alpha_composite(image.convert("RGBA"))
        return np.asarray(paper.convert("L")) <= threshold


def measure(data, edges, step):
    height, width = edges.shape
    if not isinstance(data, dict) or data.get("image_size") != [width, height]:
        raise ValueError(f"reference image_size must match candidate grid {[width, height]}")
    traces = data.get("traces")
    if not isinstance(traces, list) or not traces:
        raise ValueError("supply at least one visible reference trace")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("sampling step must be finite and positive")

    @lru_cache(maxsize=1)
    def distance_in(roi):
        x, y, w, h = roi
        ink = edges[y:y+h, x:x+w]
        return ndimage.distance_transform_edt(~ink) if ink.any() else None

    seen, results = set(), []
    for trace in traces:
        name = trace["id"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("trace ids must be nonempty and unique")
        seen.add(name)
        roi = trace.get("roi", [0, 0, width, height])
        if not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi):
            raise ValueError(f"{name}: roi must contain four integers [x, y, width, height]")
        x, y, w, h = roi
        if min(x, y) < 0 or min(w, h) < 1 or x+w > width or y+h > height:
            raise ValueError(f"{name}: roi lies outside the image or is empty")
        points = np.asarray(trace["reference"], dtype=float)
        curve = segments(points, closed=False)
        if points.shape[1] != 2 or np.any(points < [x, y]) or np.any(points > [x+w-1, y+h-1]):
            raise ValueError(f"{name}: trace must use 2D pixel centres inside its roi")
        field = distance_in(tuple(roi))
        row = dict(id=name, roi=roi, reference_length_px=float(curve[2].sum()))
        if field is None:
            row.update(status="no_candidate_edge", mean_px=None, p90_px=None, max_sampled_px=None)
        else:
            samples = sample_by_length(curve, step)
            coords = [samples[:, 1] - y, samples[:, 0] - x]
            d = ndimage.map_coordinates(field, coords, order=1, prefilter=False, mode="nearest")
            row.update(status="measured", samples=len(d), mean_px=float(d.mean()),
                       p90_px=float(np.quantile(d, .9)), max_sampled_px=float(d.max()))
        results.append(row)
    return dict(image_size=[width, height], units="source_px", direction="reference_to_candidate",
                step_px=step, traces=results)


def overlay(data, edges):
    height, width = edges.shape
    reference = Image.new("1", (width, height))
    draw = ImageDraw.Draw(reference)
    for trace in data["traces"]:
        vertices = np.floor(np.asarray(trace["reference"]) + .5).astype(int)
        draw.line([tuple(point) for point in vertices], fill=1)
    layers = edges.astype(np.uint8) + 2 * np.asarray(reference, dtype=np.uint8)
    colors = np.array([[250, 250, 247], [44, 111, 151], [222, 108, 42], [41, 46, 48]], dtype=np.uint8)
    return Image.fromarray(colors[layers])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("annotations", type=Path, help="JSON with image_size and named visible reference polylines")
    cli.add_argument("candidate", type=Path, help="Registered PNG on the same pixel grid")
    cli.add_argument("--edge-source", choices=("ink", "alpha"), default="ink",
                     help="Dark strokes on white or boundaries of opaque foreground")
    cli.add_argument("--threshold", type=int, help="8-bit threshold (default 224 for ink, 128 for alpha)")
    cli.add_argument("--step", type=float, default=.5, help="Target arclength spacing in source pixels")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--overlay", type=Path, help="Save a PNG of candidate, reference and coincident pixels")
    args = cli.parse_args()
    try:
        if args.threshold is None:
            args.threshold = 224 if args.edge_source == "ink" else 128
        if not 1 <= args.threshold <= 254:
            raise ValueError("threshold must lie in [1, 254]")
        inputs = {args.annotations.resolve(), args.candidate.resolve()}
        outputs = [p.resolve() for p in (args.out, args.overlay) if p]
        if inputs.intersection(outputs) or len(set(outputs)) != len(outputs):
            raise ValueError("outputs must be distinct from inputs and from one another")
        data = json.loads(args.annotations.read_text(encoding="utf-8"))
        edges = read_edges(args.candidate, args.edge_source, args.threshold)
        result = measure(data, edges, args.step)
        result.update(reference=str(args.annotations), candidate=str(args.candidate),
                      edge_source=args.edge_source, threshold=args.threshold)
        report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.overlay:
            args.overlay.parent.mkdir(parents=True, exist_ok=True)
            overlay(data, edges).save(args.overlay, format="PNG")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report + "\n", encoding="utf-8")
        else:
            print(report)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        cli.exit(2, f"{cli.prog}: {exc}\n")


if __name__ == "__main__":
    main()
