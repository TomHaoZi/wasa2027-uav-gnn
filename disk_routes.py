"""Shortest horizontal leg lengths outside pairwise disjoint closed disks.

The disk boundary is traversable. This module concerns the kinematic model
only. It supplies neither turn-rate nor inter-vehicle constraints.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from realistic_env import RealisticUAVWSNEnv


def _normals(direction: np.ndarray, cosine: float) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors with the requested dot product against a unit vector."""
    along = np.clip(cosine, -1.0, 1.0)
    lateral = np.sqrt(max(0, 1 - along**2)) * np.array([-direction[1], direction[0]])
    return along * direction + lateral, along * direction - lateral


def disk_distances(points: np.ndarray, centers: np.ndarray, radius: float) -> np.ndarray:
    """Return all waypoint distances using a tangent visibility graph.

    Include visible direct segments, both point-to-circle tangents, all
    feasible common tangents, and arcs between cyclically consecutive contacts.
    Non-overlap ensures every circular arc is clear of every other disk.
    """
    points = np.asarray(points, dtype=float)
    centers = np.asarray(centers, dtype=float).reshape(-1, 2)
    count = len(points)
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("positive finite disk radius required")
    if not (np.isfinite(points).all() and np.isfinite(centers).all()):
        raise ValueError("nonfinite geometry")
    tol = 1e-7
    positions = list(points)
    contacts = [[] for _ in centers]
    lines = list(zip(*np.triu_indices(count, k=1)))

    def contact(c, normal):
        idx = len(positions)
        positions.append(centers[c] + radius * normal)
        contacts[c].append((float(np.arctan2(normal[1], normal[0])), idx))
        return idx

    for c, center in enumerate(centers):
        for i, pt in enumerate(points):
            vec = pt - center
            dist = np.linalg.norm(vec)
            if dist < radius - tol:
                raise ValueError("a waypoint is inside a disk")
            for normal in _normals(vec / dist, radius / dist):
                lines.append((i, contact(c, normal)))
        for other in range(c):
            vec = centers[other] - center
            dist = np.linalg.norm(vec)
            if dist <= 2 * radius:
                raise ValueError("the tangent graph requires disjoint disks")
            for sign in (1, -1):
                for normal in _normals(vec / dist, radius * (1 - sign) / dist):
                    lines.append((contact(c, normal), contact(other, sign * normal)))

    # Cull even tangent edges when they run through a third disk.
    xy = np.asarray(positions)
    left, right = np.array(lines, dtype=int).reshape(-1, 2).T
    p = xy[left]
    delta = xy[right] - p
    lengths = np.linalg.norm(delta, axis=1)
    visible = np.ones(len(lines), dtype=bool)
    for center in centers:
        t = ((center - p) * delta).sum(axis=1) / np.maximum(lengths**2, 1e-24)
        nearest = p + t.clip(0, 1)[:, None] * delta
        visible &= np.linalg.norm(nearest - center, axis=1) >= radius - tol
    edges = [(int(a), int(b), d) for a, b, d in zip(left[visible], right[visible], lengths[visible])]
    for boundary in contacts:
        boundary.sort()
        for (ang, a), (end, b) in zip(boundary, boundary[1:] + boundary[:1]):
            edges.append((a, b, radius * ((end - ang) % (2 * np.pi))))

    if count <= 1:
        return np.zeros((count, count))
    # Every contact has a separate vertex. Keep zero-length edges (e.g.
    # a projected waypoint touching its own disk) explicitly in the CSR.
    a, b, lengths = zip(*edges)
    graph = csr_matrix((lengths, (a, b)), shape=(len(xy), len(xy)))
    paths = dijkstra(graph, directed=False, indices=np.arange(count))[:, :count]
    if not np.all(np.isfinite(paths)):
        raise ArithmeticError("disconnected tangent graph")
    direct = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    return np.maximum(direct, (paths + paths.T) / 2)


class TangentRouteEnv(RealisticUAVWSNEnv):
    """Use the archived urban scene and radio model with joint disk distances."""

    def __init__(self, cfg, rcfg, scene, depot):
        super().__init__(cfg, rcfg, scene)
        points = np.vstack([depot, scene["hover_pos"]])
        self.index = {tuple(p): i for i, p in enumerate(points)}
        self.distances = disk_distances(points, scene["nfz_centers"], scene["r_eff"])

    def _nfz_leg_length(self, p1, p2):
        return float(self.distances[self.index[tuple(p1)], self.index[tuple(p2)]])
