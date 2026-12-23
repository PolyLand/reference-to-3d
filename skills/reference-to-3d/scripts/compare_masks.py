"""Compare foreground masks already registered to one camera and pixel grid. Requires Pillow."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw


def read_mask(path, channel, threshold):
    with Image.open(path) as source:
        alpha = None
        if "A" in source.getbands() or "transparency" in source.info:
            alpha = source.convert("RGBA").getchannel("A")
        if channel == "alpha":
            if alpha is None:
                raise ValueError(f"{path}: missing alpha channel")
            plane = alpha
        elif channel == "auto" and alpha is not None and alpha.getextrema()[0] < 255:
            plane = alpha
            channel = "alpha"
        else:
            if channel == "auto":
                red, green, blue = source.convert("RGB").split()
                if ImageChops.difference(red, green).getbbox() or ImageChops.difference(red, blue).getbbox():
                    raise ValueError(f"{path}: supply a segmented mask or explicitly select luma")
            plane = source.convert("L")
            channel = "luma"
        return plane.point([0 if i < threshold else 255 for i in range(256)]), channel


def count(mask):
    return mask.histogram()[255]


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def compare(reference, candidate, include):
    ref = ImageChops.darker(reference, include)
    test = ImageChops.darker(candidate, include)
    common = ImageChops.darker(ref, test)
    missing = ImageChops.subtract(ref, test)
    extra = ImageChops.subtract(test, ref)
    same, lost, added = map(count, (common, missing, extra))
    union = same + lost + added
    return {
        "image_size": list(ref.size),
        "included_pixels": count(include),
        "reference_bbox_xyxy": ref.getbbox(),
        "candidate_bbox_xyxy": test.getbbox(),
        "intersection_pixels": same,
        "reference_only_pixels": lost,
        "candidate_only_pixels": added,
        "union_pixels": union,
        "iou": fraction(same, union),
        "foreground_precision": fraction(same, same + added),
        "foreground_recall": fraction(same, same + lost),
    }, (common, missing, extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    for side in ("reference", "candidate"):
        parser.add_argument(f"--{side}-channel", choices=("auto", "alpha", "luma"), default="auto")
    parser.add_argument("--threshold", type=int, default=128, help="Foreground cutoff, inclusive (1–255)")
    parser.add_argument("--include-mask", type=Path, help="Grayscale mask, white means score this pixel")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--overlay", type=Path, help="Write a lossless colour overlay PNG")
    parser.add_argument("--json", type=Path, help="Also write the printed report to a UTF-8 JSON file")
    args = parser.parse_args()
    try:
        if not 1 <= args.threshold <= 255:
            raise ValueError("threshold must be in [1, 255]")
        sources = {p.resolve() for p in (args.reference, args.candidate, args.include_mask) if p}
        outputs = [p.resolve() for p in (args.overlay, args.json) if p]
        if sources.intersection(outputs) or len(outputs) != len(set(outputs)):
            raise ValueError("output paths must be distinct from the inputs and each other")
        ref, ref_channel = read_mask(args.reference, args.reference_channel, args.threshold)
        test, test_channel = read_mask(args.candidate, args.candidate_channel, args.threshold)
        if ref.size != test.size:
            raise ValueError(f"pixel grids differ: reference {ref.size}, candidate {test.size}")
        include = Image.new("L", ref.size, 255)
        if args.include_mask:
            include, _ = read_mask(args.include_mask, "luma", args.threshold)
            if include.size != ref.size:
                raise ValueError("include-mask dimensions differ from the reference")
        if args.roi:
            x, y, w, h = args.roi
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > ref.width or y + h > ref.height:
                raise ValueError("ROI must be a positive rectangle inside the original image")
            box = Image.new("L", ref.size)
            ImageDraw.Draw(box).rectangle((x, y, x + w - 1, y + h - 1), fill=255)
            include = ImageChops.darker(include, box)
        if not include.getbbox():
            raise ValueError("no pixels are included in the requested region")
        report, layers = compare(ref, test, include)
        report.update(reference=str(args.reference), candidate=str(args.candidate),
                      channels=[ref_channel, test_channel], threshold=args.threshold,
                      roi_xywh=args.roi, include_mask=str(args.include_mask) if args.include_mask else None)
        if args.overlay:
            overlay = Image.new("RGB", ref.size, "#a8a8a2")
            overlay.paste("#eeeae2", mask=include)
            for color, mask in zip(("#38413e", "#e67630", "#2993bb"), layers):
                overlay.paste(color, mask=mask)
            args.overlay.parent.mkdir(parents=True, exist_ok=True)
            overlay.save(args.overlay, format="PNG")
        result = json.dumps(report, ensure_ascii=False, indent=2)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(result + "\n", encoding="utf-8")
        print(result)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
