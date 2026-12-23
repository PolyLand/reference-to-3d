"""Measure two controlled cast-shadow pairs on a registered receiving surface (8-bit PNG)."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def read_luma(path):
    with Image.open(path) as im:
        if im.mode not in ('RGB', 'RGBA', 'L'):
            raise ValueError(f"{path}: supply opaque 8-bit L, RGB or RGBA renders")
        alpha = np.asarray(im.convert('RGBA').getchannel('A')) == 255
        rgb = np.asarray(im.convert('RGB'), dtype=np.float32)
    return rgb @ np.array([.2126, .7152, .0722], dtype=np.float32), alpha


def compare(pairs, mask_path, erode, delta):
    if erode < 0 or not np.isfinite(delta) or not 0 < delta <= 255:
        raise ValueError("Use a nonnegative erosion radius and a positive difference up to 255")
    with Image.open(mask_path) as im:
        mask = np.asarray(im.convert('L')) > 127
    images = []
    for path in pairs:
        level, opaque = read_luma(path)
        if level.shape != mask.shape:
            raise ValueError("Mask and all four renders must have identical pixel grids")
        mask &= opaque
        images.append(level)
    if erode:
        # Black padding also removes uncertain neighbours at the frame border.
        padded = np.pad(mask, erode, constant_values=False)
        img = Image.fromarray(padded.astype(np.uint8) * 255)
        mask = np.asarray(img.filter(ImageFilter.MinFilter(2 * erode + 1)))[erode:-erode, erode:-erode] > 0
    n = int(mask.sum())
    if not n:
        raise ValueError("No opaque receiving pixels survive masking and erosion")
    fields, records = [], []
    for cast, control in zip(images[::2], images[1::2]):
        loss = control - cast
        shade = mask & (loss >= delta)
        fields.append(shade)
        count = int(shade.sum())
        records.append(dict(darkened_px=count, darkened_fraction=count/n,
                            median_loss_on_darkened=float(np.median(loss[shade])) if count else None))
    a, b = fields
    union = int((a | b).sum())
    report = dict(measure='8-bit display luma difference (control minus cast)',
                  receiving_pixels=n, erosion_px=erode, delta=delta, lights=records,
                  both_lights_px=int((a & b).sum()), either_light_px=union,
                  overlap_iou=float((a & b).sum()/union) if union else None)
    overlay = np.zeros((*mask.shape, 3), np.uint8)
    overlay[mask] = [76, 76, 76]
    overlay[a] = [246, 162, 66]
    overlay[b] = [75, 178, 230]
    overlay[a & b] = [241, 237, 217]
    return report, Image.fromarray(overlay)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a', nargs=2, type=Path, required=True, metavar=('CAST', 'CONTROL'))
    p.add_argument('--b', nargs=2, type=Path, required=True, metavar=('CAST', 'CONTROL'))
    p.add_argument('--receiver', type=Path, required=True, help='Opaque binary PNG, white on receiver')
    p.add_argument('--erode', type=int, default=1, help='Mask erosion radius in input pixels')
    p.add_argument('--delta', type=float, required=True, help='Minimum positive luma loss on a 0–255 scale')
    p.add_argument('--out', type=Path)
    p.add_argument('--overlay', type=Path)
    args = p.parse_args()
    try:
        report, overlay = compare([*args.a, *args.b], args.receiver, args.erode, args.delta)
    except ValueError as err:
        p.error(str(err))
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n', encoding='utf-8')
    else:
        print(text)
    if args.overlay:
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(args.overlay)


if __name__ == '__main__':
    main()
