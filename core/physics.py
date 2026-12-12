from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.models import FWHM_TO_SIGMA, Lens, Setup, Transfocator
from core.optics import get_optical_constants


class Formulas:
    @staticmethod
    def F_single_lens(R: float, delta: float, p: float, N: int = 1) -> float:
        return R / (2 * N * delta) + p / 6.0

    @staticmethod
    def F_system(F1: float, F2: float, distance: float) -> float:
        denom = 1.0 / F1 + 1.0 / F2 - distance / (F1 * F2)
        return float("inf") if denom == 0 else 1.0 / denom

    @staticmethod
    def L2(F: float, L1: float) -> float:
        if L1 == F or F == 0 or L1 == 0:
            return float("inf")
        denom = 1.0 / F - 1.0 / L1
        return float("inf") if denom == 0 else 1.0 / denom

    @staticmethod
    def magnification(L1: float, L2: float) -> float:
        return abs(L2 / L1) if L1 != 0 else float("inf")

    @staticmethod
    def Aeff_single_lens(F: float, delta: float, mu: float) -> float:
        sigma_aeff = math.sqrt(F * delta / mu)
        return FWHM_TO_SIGMA * sigma_aeff

    @staticmethod
    def Aeff_system(Aeff_prev: float, Aeff_curr: float) -> float:
        if Aeff_prev == float("inf"):
            return Aeff_curr
        return math.sqrt(1.0 / (1.0 / Aeff_prev**2 + 1.0 / Aeff_curr**2))

    @staticmethod
    def diff_lim(L2: float, A: float, Aeff: float, lamda: float) -> float:
        sigma = Aeff / FWHM_TO_SIGMA
        A0 = 6.0 * sigma
        w = 1.0 / (1.0 + (A / A0) ** 6)
        a = Aeff / A
        k = a + (1.0 / 6.0) * math.exp(-a) * w + 0.442 * (1.0 - w)
        return abs(k * lamda * L2 / Aeff)

    @staticmethod
    def sf(M: float, s: float, diff_lim: float) -> float:
        return math.sqrt((M * s) ** 2 + diff_lim**2)

    @staticmethod
    def sfp_first_lens(L1: float, divergence: float, source_size: float) -> float:
        return math.sqrt((L1 * divergence) ** 2 + source_size**2)

    @staticmethod
    def sfp_next_lens(L2_prev: float, Al_prev: float, dist_from_prev: float) -> float:
        if L2_prev == 0:
            return float("inf")
        return Al_prev * abs(dist_from_prev - L2_prev) / L2_prev

    @staticmethod
    def Al(A: float, sfp_val: float, Aeff: float) -> float:
        if A > sfp_val:
            return math.sqrt(1.0 / (1.0 / sfp_val**2 + 1.0 / Aeff**2))
        return A

    @staticmethod
    def transmission(A: float, Alx: float, Aly: float, sfpx: float, sfpy: float, mu: float, d: float) -> float:
        const = math.sqrt(math.log(2.0))
        erf_alx = math.erf(A * const / Alx)
        erf_aly = math.erf(A * const / Aly)
        erf_sfpx = math.erf(A * const / sfpx)
        erf_sfpy = math.erf(A * const / sfpy)
        return math.exp(-mu * d) * (Alx * Aly) / (sfpx * sfpy) * (erf_alx * erf_aly) / (erf_sfpx * erf_sfpy)

    @staticmethod
    def beamsize_at_distance(Al: float, L2: float, L: float, sf: float) -> float:
        sg = Al * L / L2
        return math.sqrt(sf**2 + sg**2)

    @staticmethod
    def dof(L2: float, sf: float, Al: float) -> float:
        k = 0.1
        return 2.0 * L2 * (1.0 + k) * sf / Al

    @staticmethod
    def symmetry_dist(L2: float, sfy: float, sfx: float, alx: float, aly: float, k: float = 0.01) -> float:
        try:
            num = ((1.0 + k) * sfy) ** 2 - sfx**2
            den = alx**2 - ((1.0 + k) * aly) ** 2
            return L2 * math.sqrt(num / den)
        except (ZeroDivisionError, ValueError):
            return 0.0


@dataclass
class Element:
    tf_id: str
    tf_name: str
    tf_type: str
    block_index: int
    lens_index_in_block: int
    lens_index_in_tf: int
    z: float
    R: float
    A: float
    d: float
    p: float
    material: str
    delta: float
    beta: float
    mu: float


@dataclass
class LensResult:
    tf_id: str
    tf_name: str
    tf_type: str
    block_index: int
    lens_index_in_block: int
    lens_index_in_tf: int
    index: int
    position: float
    material: str
    R: float
    delta: float
    beta: float
    mu: float
    L1: float
    L2: float
    F: float
    F_system: float
    sx_fwhm: float
    sy_fwhm: float
    sfpx: float
    sfpy: float
    alx: float
    aly: float
    slx: float
    sly: float
    diff_lim: float
    sfx: float
    sfy: float
    T: float
    T_tf: float
    T_total: float
    M: float
    M_total: float
    NA: float
    Aeff: float
    Aeff_total: float
    dof_x: float = 0.0
    dof_y: float = 0.0
    symmetry_dist: float = 0.0
    symm_beam_size_x: float = 0.0
    symm_beam_size_y: float = 0.0


@dataclass
class CalculationSummary:
    focus_position: float = 0.0
    F_system: float = 0.0
    sfx: float = 0.0
    sfy: float = 0.0
    T_total: float = 1.0
    M_total: float = 1.0
    gain_total: float = 1.0
    dof_x: float = 0.0
    dof_y: float = 0.0
    symmetry_dist: float = 0.0
    detector_size_x: float = 0.0
    detector_size_y: float = 0.0


@dataclass
class CalculationResult:
    elements: List[Element] = field(default_factory=list)
    results: List[LensResult] = field(default_factory=list)
    summary: CalculationSummary = field(default_factory=CalculationSummary)


def flatten_setup(setup: Setup) -> List[Element]:
    elements: List[Element] = []
    energy = setup.source.energy_ev

    for tf in setup.transfocators:
        if not tf.enabled:
            continue
        z_start = tf.start_position()
        lens_in_tf = 0

        if tf.tf_type == "air":
            for b_idx, block in enumerate(tf.blocks, start=1):
                for l_idx, lens in enumerate(block.lenses, start=1):
                    lens_in_tf += 1
                    if not lens.active:
                        continue
                    z = z_start + (lens_in_tf - 1) * tf.p
                    delta, beta, mu = get_optical_constants(lens.material, energy)
                    elements.append(
                        Element(
                            tf_id=tf.id,
                            tf_name=tf.name,
                            tf_type=tf.tf_type,
                            block_index=b_idx,
                            lens_index_in_block=l_idx,
                            lens_index_in_tf=lens_in_tf,
                            z=z,
                            R=lens.R,
                            A=lens.A,
                            d=lens.d,
                            p=tf.p,
                            material=lens.material,
                            delta=delta,
                            beta=beta,
                            mu=mu,
                        )
                    )
        else:
            for b_idx, block in enumerate(tf.blocks, start=1):
                n_lenses = len(block.lenses)
                b_start = z_start + (b_idx - 1) * (tf.block_length + tf.block_gap)
                step = tf.block_length / (n_lenses + 1) if n_lenses > 0 else tf.block_length
                for l_idx, lens in enumerate(block.lenses, start=1):
                    lens_in_tf += 1
                    if not lens.active:
                        continue
                    z = b_start + l_idx * step
                    delta, beta, mu = get_optical_constants(lens.material, energy)
                    elements.append(
                        Element(
                            tf_id=tf.id,
                            tf_name=tf.name,
                            tf_type=tf.tf_type,
                            block_index=b_idx,
                            lens_index_in_block=l_idx,
                            lens_index_in_tf=lens_in_tf,
                            z=z,
                            R=lens.R,
                            A=lens.A,
                            d=lens.d,
                            p=block.p,
                            material=lens.material,
                            delta=delta,
                            beta=beta,
                            mu=mu,
                        )
                    )

    elements.sort(key=lambda e: e.z)
    return elements


def calculate(setup: Setup) -> CalculationResult:
    elements = flatten_setup(setup)
    if not elements:
        src = setup.source
        det_x = math.sqrt((setup.detector_pos * src.wx_fwhm) ** 2 + src.sx_fwhm**2)
        det_y = math.sqrt((setup.detector_pos * src.wy_fwhm) ** 2 + src.sy_fwhm**2)
        return CalculationResult(
            elements=[],
            results=[],
            summary=CalculationSummary(detector_size_x=det_x, detector_size_y=det_y),
        )

    src = setup.source
    lamda = src.wavelength
    sx, sy = src.sx_fwhm, src.sy_fwhm
    wx, wy = src.wx_fwhm, src.wy_fwhm

    results: List[LensResult] = []
    L2_prev = 0.0
    Alx_prev = 0.0
    Aly_prev = 0.0
    Aeff_prev_total = float("inf")
    M_total = 1.0
    T_total = 1.0
    T_tf = 1.0
    prev_tf_id: Optional[str] = None
    F_system = 0.0

    for idx, el in enumerate(elements, start=1):
        if el.tf_id != prev_tf_id:
            T_tf = 1.0
            prev_tf_id = el.tf_id

        t = el.z if idx == 1 else (el.z - elements[idx - 2].z)
        is_first = idx == 1
        L1 = t if is_first else (t - L2_prev)

        F = Formulas.F_single_lens(el.R, el.delta, el.p)
        L2 = Formulas.L2(F, L1)
        M = Formulas.magnification(L1, L2)
        Aeff = Formulas.Aeff_single_lens(F, el.delta, el.mu)
        Aeff_sys = Formulas.Aeff_system(Aeff_prev_total, Aeff)

        if is_first:
            sfpx = Formulas.sfp_first_lens(L1, wx, sx) if wx else el.A
            sfpy = Formulas.sfp_first_lens(L1, wy, sy) if wy else el.A
            F_system = F
        else:
            sfpx = Formulas.sfp_next_lens(L2_prev, Alx_prev, t)
            sfpy = Formulas.sfp_next_lens(L2_prev, Aly_prev, t)
            F_system = Formulas.F_system(F_system, F, t)

        alx = Formulas.Al(el.A, sfpx, Aeff)
        aly = Formulas.Al(el.A, sfpy, Aeff)
        diff_lim = Formulas.diff_lim(L2, el.A, Aeff, lamda)
        sfx = Formulas.sf(M, sx, diff_lim)
        sfy = Formulas.sf(M, sy, diff_lim)
        slx = M * sx
        sly = M * sy

        T = Formulas.transmission(el.A, alx, aly, sfpx, sfpy, el.mu, el.d)
        NA = Aeff / (2.0 * F)

        T_tf *= T
        T_total *= T
        M_total *= M

        results.append(
            LensResult(
                tf_id=el.tf_id,
                tf_name=el.tf_name,
                tf_type=el.tf_type,
                block_index=el.block_index,
                lens_index_in_block=el.lens_index_in_block,
                lens_index_in_tf=el.lens_index_in_tf,
                index=idx,
                position=el.z,
                material=el.material,
                R=el.R,
                delta=el.delta,
                beta=el.beta,
                mu=el.mu,
                L1=L1,
                L2=L2,
                F=F,
                F_system=F_system,
                sx_fwhm=sx,
                sy_fwhm=sy,
                sfpx=sfpx,
                sfpy=sfpy,
                alx=alx,
                aly=aly,
                slx=slx,
                sly=sly,
                diff_lim=diff_lim,
                sfx=sfx,
                sfy=sfy,
                T=T,
                T_tf=T_tf,
                T_total=T_total,
                M=M,
                M_total=M_total,
                NA=NA,
                Aeff=Aeff,
                Aeff_total=Aeff_sys,
            )
        )

        L2_prev = L2
        Alx_prev = alx
        Aly_prev = aly
        Aeff_prev_total = Aeff_sys

    last = results[-1]
    last.dof_x = Formulas.dof(last.L2, last.sfx, last.alx)
    last.dof_y = Formulas.dof(last.L2, last.sfy, last.aly)
    last.symmetry_dist = Formulas.symmetry_dist(last.L2, last.sfy, last.sfx, last.alx, last.aly, k=0.01)
    if last.symmetry_dist > 0:
        last.symm_beam_size_x = Formulas.beamsize_at_distance(last.alx, last.L2, last.symmetry_dist, last.sfx)
        last.symm_beam_size_y = Formulas.beamsize_at_distance(last.aly, last.L2, last.symmetry_dist, last.sfy)

    focus_pos = last.position + last.L2
    sb_x = math.sqrt((focus_pos * wx) ** 2 + sx**2)
    sb_y = math.sqrt((focus_pos * wy) ** 2 + sy**2)
    gain_total = min(T_total * (sb_x * sb_y) / (last.sfx * last.sfy), 1e10) if (last.sfx > 0 and last.sfy > 0) else 0.0

    dist_to_det = abs(setup.detector_pos - focus_pos)
    det_x = Formulas.beamsize_at_distance(last.alx, last.L2, dist_to_det, last.sfx)
    det_y = Formulas.beamsize_at_distance(last.aly, last.L2, dist_to_det, last.sfy)

    summary = CalculationSummary(
        focus_position=focus_pos,
        F_system=last.F_system,
        sfx=last.sfx,
        sfy=last.sfy,
        T_total=T_total,
        M_total=M_total,
        gain_total=gain_total,
        dof_x=last.dof_x,
        dof_y=last.dof_y,
        symmetry_dist=last.symmetry_dist,
        detector_size_x=det_x,
        detector_size_y=det_y,
    )
    return CalculationResult(elements=elements, results=results, summary=summary)
