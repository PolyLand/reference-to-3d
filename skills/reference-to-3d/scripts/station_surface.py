"""Ruled patches from independently drawn sections. NumPy only, including in Blender.

All distances and vectors passed to one operation must be in the same space.
The triangulation used for placement is the triangulation returned by mesh().
"""
from dataclasses import dataclass

import numpy as np


def _points(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected N finite xyz coordinates")
    return p


def _unit(x):
    x = np.asarray(x, dtype=float)
    d = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(d).all() or np.any(d <= 1e-12):
        raise ValueError("Zero-length direction or degenerate triangle")
    return x / d


def resample(path, count):
    """Sample one open polyline at equal distances. Split at matched corners first."""
    p = _points(path)
    if len(p) < 2 or not isinstance(count, (int, np.integer)) or count < 2:
        raise ValueError("Need at least two input and output points")
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if np.any(np.diff(d) <= 1e-12):
        raise ValueError("Adjacent section points coincide")
    t = np.linspace(0., d[-1], count)
    return np.column_stack([np.interp(t, d, column) for column in p.T])


@dataclass(frozen=True)
class Seat:
    point: np.ndarray
    axes: np.ndarray  # columns: local X, Y, outward Z
    triangle: int

    def place(self, local, offset=0.):
        """Map a rigid fitting with its mounting origin at (0,0,0)."""
        if not np.isfinite(offset):
            raise ValueError("Non-finite seat offset")
        return _points(local) @ self.axes.T + self.point + offset * self.axes[:, 2]


def _seat(p, x, n, face):
    n = _unit(n)
    x = _unit(np.asarray(x, dtype=float))
    if x.shape != (3,) or abs(n @ x) > 1 - 1e-8:
        raise ValueError("Choose a reading direction tangent to this patch")
    y = _unit(np.cross(n, x))
    return Seat(p.copy(), np.column_stack((np.cross(y, n), y, n)), int(face))


def _normals(vertices, triangles):
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    return _unit(np.cross(b - a, c - a))


def _parameter(k, n):
    x = np.linspace(0., 1., n) if k is None else np.asarray(k, dtype=float)
    if x.shape != (n,) or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("Supply strictly increasing finite station coordinates")
    return x.copy()


def _interval(q, x):
    if not (x[0] <= q <= x[-1]):
        raise ValueError("Requested mounting point outside this patch")
    i = min(np.searchsorted(x, q, side="right") - 1, len(x) - 2)
    return i, (q - x[i]) / (x[i + 1] - x[i])


class Patch:
    """One rectangular chart, with matched landmarks and the same winding on every row.

    U steps between independent sections, V along them. Increasing U cross V
    defines the initial outside. Use outward to choose the other side once.
    """

    def __init__(self, sections, *, u=None, v=None, outward=None):
        grid = np.asarray(sections, dtype=float)
        if grid.ndim != 3 or min(grid.shape[:2]) < 2 or grid.shape[2] != 3:
            raise ValueError("Need two or more matched open sections, shape (m,n,3)")
        m, n, _ = grid.shape
        self.u, self.v = _parameter(u, m), _parameter(v, n)
        self.xyz = _points(grid.reshape(-1, 3)).copy()
        k = np.arange(m*n).reshape(m, n)[:-1, :-1].ravel()
        self.tri = np.stack((np.c_[k, k+n, k+n+1], np.c_[k, k+n+1, k+1]), axis=1).reshape(-1, 3)
        normals = _normals(self.xyz, self.tri)
        if np.any(np.sum(normals[::2] * normals[1::2], axis=1) <= 0):
            raise ValueError("Folded cell: check section order or add intermediate stations")
        # Two successive sections may double back across an edge without folding
        # either individual cell. Test the triangles actually sharing that edge.
        a, b = [x.reshape(m-1, n-1, 3) for x in (normals[::2], normals[1::2])]
        if (np.any(np.sum(a[:-1] * b[1:], axis=-1) <= 0)
                or np.any(np.sum(b[:, :-1] * a[:, 1:], axis=-1) <= 0)):
            raise ValueError("Reversed sections or sharp fold: split into separate charts")
        if outward is not None:
            # Choose the centre in both axes. A flat-array midpoint can be on
            # the very first end of an arch when the number of spans is even.
            i = 2 * (((m-1)//2) * (n-1) + (n-1)//2)
            hint = _unit(outward)
            if hint.shape != (3,) or abs(normals[i] @ hint) < 1e-6:
                raise ValueError("Ambiguous outward direction at the central reference triangle")
            if normals[i] @ hint < 0:
                self.tri = self.tri[:, [0, 2, 1]]
                normals *= -1
        self.normals = normals

    def seat(self, u, v, *, heading=None):
        """Barycentric point on the actual triangle. Use +U as the default reading axis."""
        i, a = _interval(u, self.u)
        j, b = _interval(v, self.v)
        n = self.v.size
        base = i*n + j
        p, q, r, s = self.xyz[base + np.array([0, n, n+1, 1])]
        which = 2 * (i*(n-1) + j)
        if a >= b:
            point = (1-a)*p + (a-b)*q + b*r
            x = q - p
        else:
            which += 1
            point = (1-b)*p + a*r + (b-a)*s
            x = r - s
        return _seat(point, x if heading is None else heading, self.normals[which], which)

    def mesh(self, thickness=0.):
        """Open skin, or closed shell offset along averaged vertex normals.

        The offset is measured at vertices. Inspect corners and opposing walls in
        the DCC; this is not a constant-gauge offset or a self-intersection solver.
        """
        if not np.isfinite(thickness) or thickness < 0:
            raise ValueError("Thickness must be finite and non-negative")
        if thickness == 0:
            return self.xyz.copy(), self.tri.copy()
        n = len(self.xyz)
        normal = np.zeros_like(self.xyz)
        edges = {}
        for j in range(3):
            np.add.at(normal, self.tri[:, j], self.normals)
            for a, b in self.tri[:, [j, (j+1) % 3]]:
                key = (min(a, b), max(a, b))
                if key in edges:
                    del edges[key]
                else:
                    edges[key] = (a, b)
        inner = self.xyz - thickness * _unit(normal)
        if np.any(np.sum(_normals(inner, self.tri) * self.normals, axis=-1) <= 0):
            raise ValueError("Inverted inner face: reduce thickness or split the patch")
        walls = [[(b, a, a+n), (b, a+n, b+n)] for a, b in edges.values()]
        xyz = np.vstack((self.xyz, inner))
        tri = np.vstack((self.tri, self.tri[:, ::-1]+n, np.reshape(walls, (-1, 3))))
        _normals(xyz, tri)
        return xyz, tri


def ray_seat(vertices, triangles, start, direction, *, reach, heading, min_cos=.1, normal_hint=None):
    """First hit on one named carrier's *evaluated* triangles, in a common frame.

    Reject grazing or back-side contact without looking through it to another
    wall. A miss is an error, never an implicit snap to an arbitrary object.
    At a shared crease, pass normal_hint to select a side explicitly. It never
    changes the nearest depth or allows a back-facing first contact.
    """
    xyz, tri = _points(vertices), np.asarray(triangles)
    if (tri.ndim != 2 or tri.shape[1] != 3 or not len(tri) or tri.dtype.kind not in "ui"
            or tri.min() < 0 or tri.max() >= len(xyz)):
        raise ValueError("Expected integer triangle indices into vertices")
    p = np.asarray(start, dtype=float)
    d = _unit(direction)
    if p.shape != (3,) or not np.isfinite(p).all() or d.shape != (3,):
        raise ValueError("Expected one finite origin and direction")
    if not np.isfinite(reach) or reach <= 0 or not 0 < min_cos <= 1:
        raise ValueError("Choose positive reach and 0 < min_cos <= 1")
    a, b, c = xyz[tri].transpose(1, 0, 2)
    e, f, r = b-a, c-a, p-a
    h, q = np.cross(d, f), np.cross(r, e)
    dot = lambda x, y: np.sum(x*y, axis=-1)
    det = dot(e, h)
    valid = abs(det) > 1e-12 * np.linalg.norm(e, axis=1) * np.linalg.norm(f, axis=1)
    inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
    u, v, t = dot(r, h)*inv, dot(q, d)*inv, dot(q, f)*inv
    valid &= (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9) & (t >= 0) & (t <= reach)
    if not np.any(valid):
        raise ValueError("No hit inside the specified reach")
    depth = t[valid].min()
    eps = 128 * np.finfo(float).eps * max(1., abs(depth), abs(p).max(), abs(xyz).max())
    tied = np.flatnonzero(valid & (t <= depth+eps))
    normals = _unit(np.cross(e[tied], f[tied]))
    if np.any(-normals @ d < min_cos):
        raise ValueError("First hit is back-facing or grazing; verify the intended seat")
    if len(tied) > 1 and normal_hint is not None:
        hint = _unit(normal_hint)
        if hint.shape != (3,):
            raise ValueError("Expected one xyz normal hint")
        # Chord distance keeps angular resolution near zero, where dot products
        # may round to exactly 1 for subtly different candidate normals.
        score = np.linalg.norm(normals - hint, axis=1)
        select = score <= score.min()+1e-10
        normals, tied = normals[select], tied[select]
    if np.max(np.ptp(normals, axis=0)) > 1e-6:
        raise ValueError("Ambiguous shared edge: specify a distinct normal_hint or move off the crease")
    # Equivalent coplanar triangles may be listed in either order.
    index = np.lexsort(normals.T)[0]
    return _seat(p+depth*d, heading, normals[index], tied[index])


def bridge_seat(first, second, *, spacing, tolerance):
    """One rigid frame for pins at local (0,0,0) and (spacing,0,0).

    Fix the first base, use the chord for X and the projected mean normal for Z.
    No rescaling. For seats on a curved sheet, inspect both rims and back walls.
    """
    if not np.isfinite([spacing, tolerance]).all() or spacing <= 0 or tolerance < 0:
        raise ValueError("Choose positive spacing and non-negative installation tolerance")
    chord = second.point - first.point
    if abs(np.linalg.norm(chord) - spacing) > tolerance:
        raise ValueError("Pin spacing mismatch: move a seat or revise the carrier")
    x = _unit(chord)
    a, b = first.axes[:, 2], second.axes[:, 2]
    if a @ b <= 0:
        raise ValueError("Pin seats face incompatible sides")
    z = _unit(a+b - x * (x @ (a+b)))
    if min(a @ z, b @ z) <= 0:
        raise ValueError("Common mounting normal points away from a seat")
    return _seat(first.point, x, z, first.triangle)
