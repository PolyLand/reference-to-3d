"""Compare matched open spans or closed outlines in a shared 2D/3D coordinate frame."""
import argparse
import json
from pathlib import Path

import numpy as np


def segments(points, closed):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] not in (2, 3) or not np.isfinite(p).all():
        raise ValueError("Expected finite 2D or 3D points")
    if closed and len(np.unique(p, axis=0)) < 3:
        raise ValueError("A closed trace needs at least three distinct points")
    if closed:
        p = np.concatenate([p, p[:1]])
    delta = np.diff(p, axis=0)
    length = np.linalg.norm(delta, axis=1)
    valid = length > 0
    if valid.sum() < (3 if closed else 1):
        raise ValueError("Too few distinct points for this trace")
    return p[:-1][valid], delta[valid], length[valid]


def sample_by_length(source, step):
    starts, vectors, lengths = source
    ends = np.cumsum(lengths)
    total = ends[-1]
    count = max(2, int(np.ceil(total / step)))
    if count > 1_000_000:
        raise ValueError("Too many samples; use a larger step in the declared units")
    # Midpoints give nearly exact length weighting, independent of vertex density.
    at = (np.arange(count) + .5) * total / count
    idx = np.searchsorted(ends, at)
    t = (at - (ends - lengths)[idx]) / lengths[idx]
    return starts[idx] + t[:, None] * vectors[idx]


def directed(source, target, step):
    sample = sample_by_length(source, step)
    count = len(sample)
    origin, direction, size = target
    dists = np.empty(count)
    chunk = max(1, min(1024, 120_000 // len(size)))
    for i in range(0, count, chunk):
        rel = sample[i:i+chunk, None, :] - origin
        pos = np.clip(np.einsum('ijk,jk->ij', rel, direction) / size**2, 0, 1)
        residual = rel - pos[:, :, None] * direction
        dists[i:i+chunk] = np.sqrt(np.einsum('ijk,ijk->ij', residual, residual).min(axis=1))
    return dict(samples=count, mean=float(dists.mean()), p90=float(np.quantile(dists, .9)),
                max_sampled=float(dists.max()))


def ends_of(curve):
    starts, vectors, _ = curve
    return np.array([starts[0], starts[-1] + vectors[-1]])


def measure(data, step):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    if not isinstance(data.get('units'), str) or not data['units'].strip():
        raise ValueError("Specify coordinate units")
    rows = data.get('traces')
    if not isinstance(rows, list) or not rows:
        raise ValueError("Specify a nonempty traces list")
    seen, results = set(), []
    for row in rows:
        name = row['id']
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("Trace ids must be nonempty and unique")
        seen.add(name)
        closed = row.get('closed', False)
        if not isinstance(closed, bool):
            raise ValueError(f"{name}: closed must be a boolean")
        ref, model = (segments(row[k], closed) if row[k] is not None else None
                      for k in ('reference', 'candidate'))
        if ref is None and model is None:
            raise ValueError(f"{name}: both sides are absent")
        result = dict(id=name, closed=closed)
        if ref is None or model is None:
            result['status'] = 'extra_candidate' if ref is None else 'missing_candidate'
        else:
            if ref[0].shape[1] != model[0].shape[1]:
                raise ValueError(f"{name}: coordinate dimensions differ")
            result.update(status='compared', reference_length=float(ref[2].sum()),
                          candidate_length=float(model[2].sum()),
                          reference_to_candidate=directed(ref, model, step),
                          candidate_to_reference=directed(model, ref, step))
            if not closed:
                a, b = ends_of(ref), ends_of(model)
                alternatives = [np.linalg.norm(a - ends, axis=1) for ends in (b, b[::-1])]
                errors = min(alternatives, key=lambda pair: pair.sum())
                result['endpoint_errors'] = errors.tolist()
        results.append(result)
    return dict(units=data['units'], step=step, traces=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--step', type=float, required=True, help='Sampling interval in input units')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    try:
        result = measure(json.loads(args.input.read_text(encoding='utf-8')), args.step)
    except (KeyError, ValueError, TypeError) as err:
        p.error(str(err))
    report = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + '\n', encoding='utf-8')
    else:
        print(report)


if __name__ == '__main__':
    main()
