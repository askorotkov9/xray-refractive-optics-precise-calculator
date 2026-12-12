from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from core.models import Setup
from core.physics import Element, Formulas


@dataclass
class RayPath:
    points: List[Tuple[float, float]]  # (z, y)
    weight: float


def trace_paraxial_rays(
    setup: Setup,
    elements: List[Element],
    n_rays: int = 15,
) -> List[RayPath]:
    """Trace weighted paraxial rays through the optical system for visualization."""
    src = setup.source
    z_end = max(setup.detector_pos, (elements[-1].z + 10.0) if elements else 65.0)
    if not elements:
        rays: List[RayPath] = []
        for i in range(n_rays):
            frac = -1.0 + 2.0 * i / max(1, n_rays - 1)
            angle = frac * src.wy_fwhm
            y0 = frac * src.sy_fwhm * 0.5
            w = math.exp(-2.0 * frac**2)
            rays.append(RayPath(points=[(0.0, y0), (z_end, y0 + angle * z_end)], weight=w))
        return rays

    rays = []
    for i in range(n_rays):
        frac = -1.0 + 2.0 * i / max(1, n_rays - 1)
        angle = frac * src.wy_fwhm
        y = frac * src.sy_fwhm * 0.5
        z = 0.0
        weight = math.exp(-2.0 * frac**2)
        pts = [(z, y)]

        for el in elements:
            dz = el.z - z
            y += angle * dz
            z = el.z
            pts.append((z, y))
            if abs(y) > el.A * 0.5:
                weight = 0.0
                break
            F = Formulas.F_single_lens(el.R, el.delta, el.p)
            angle -= y / F
            weight *= math.exp(-el.mu * (y**2) / el.R)

        if weight > 0.0:
            y_end = y + angle * (z_end - z)
            pts.append((z_end, y_end))
            rays.append(RayPath(points=pts, weight=weight))

    return rays
