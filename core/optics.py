from __future__ import annotations

from functools import lru_cache
from typing import Tuple

from xraydb import xray_delta_beta

FALLBACK_DENSITIES = {
    "Be": 1.848,
    "Al": 2.70,
    "Si": 2.33,
    "Ni": 8.90,
}


@lru_cache(maxsize=256)
def get_optical_constants(material: str, energy_ev: float) -> Tuple[float, float, float]:
    """Return (delta, beta, mu_per_m) for a material at energy_ev."""
    density = FALLBACK_DENSITIES.get(material, 1.848)
    delta, beta, atlen_cm = xray_delta_beta(material, density, energy_ev)
    mu = 1.0 / (atlen_cm * 1e-2)
    return float(delta), float(beta), float(mu)
