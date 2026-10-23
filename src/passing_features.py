"""Geometry primitives for defensive compactness."""
import numpy as np


def convex_hull_area(points):
    """Monotone-chain hull and shoelace area in m²; degenerate hulls have area 0."""
    points = sorted(set(map(tuple, points)))
    if len(points) < 3:
        return np.nan
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    halves = []
    for ordered in (points, points[::-1]):
        half = []
        for p in ordered:
            while len(half) >= 2 and cross(half[-2], half[-1], p) <= 0:
                half.pop()
            half.append(p)
        halves.append(half[:-1])
    hull = halves[0] + halves[1]
    return abs(sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(hull, hull[1:]+hull[:1]))) / 2
