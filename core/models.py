from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

FWHM_TO_SIGMA = 2.35482

LENS_PRESETS: Dict[str, Dict[str, Any]] = {
    "R50": {"R": 50e-6, "A": 440e-6, "d": 30e-6, "material": "Be"},
    "R100": {"R": 100e-6, "A": 600e-6, "d": 30e-6, "material": "Be"},
    "R200": {"R": 200e-6, "A": 800e-6, "d": 30e-6, "material": "Be"},
    "R500": {"R": 500e-6, "A": 1400e-6, "d": 30e-6, "material": "Be"},
}

MATERIALS = ["Be", "Al", "Si", "Ni"]


@dataclass
class SourceParams:
    energy_ev: float = 10300.0
    sx_fwhm: float = 32.9 * FWHM_TO_SIGMA * 1e-6
    sy_fwhm: float = 5.9 * FWHM_TO_SIGMA * 1e-6
    wx_fwhm: float = 9.4 * FWHM_TO_SIGMA * 1e-6
    wy_fwhm: float = 11.0 * FWHM_TO_SIGMA * 1e-6

    @property
    def wavelength(self) -> float:
        return (12398.4 / self.energy_ev) * 1e-10


@dataclass
class Lens:
    R: float = 500e-6
    A: float = 1400e-6
    d: float = 30e-6
    material: str = "Be"
    active: bool = True

    @classmethod
    def from_preset(cls, preset_name: str, material: Optional[str] = None, active: bool = True) -> "Lens":
        base = LENS_PRESETS.get(preset_name, LENS_PRESETS["R500"])
        return cls(
            R=base["R"],
            A=base["A"],
            d=base["d"],
            material=material or base["material"],
            active=active,
        )


@dataclass
class Block:
    preset: str = "R500"
    p: float = 1e-3
    u: float = 0.0
    lenses: List[Lens] = field(default_factory=list)

    @classmethod
    def create(cls, preset: str, count: int, p: float = 1e-3, u: float = 0.0, material: Optional[str] = None) -> "Block":
        return cls(
            preset=preset,
            p=p,
            u=u,
            lenses=[Lens.from_preset(preset, material=material) for _ in range(count)],
        )


@dataclass
class Transfocator:
    id: str
    name: str
    tf_type: str  # "vacuum" or "air"
    position: float  # meters from source
    anchor: str = "center"  # "start", "center", "end"
    block_length: float = 0.01  # m (for vacuum blocks)
    block_gap: float = 0.002  # m
    p: float = 1e-3  # m (lens pitch)
    u: float = 0.0  # m
    enabled: bool = True
    blocks: List[Block] = field(default_factory=list)

    def total_length(self) -> float:
        if not self.blocks:
            return 0.0
        if self.tf_type == "air":
            n = sum(len(b.lenses) for b in self.blocks)
            return max(0, n - 1) * self.p
        n_blocks = len(self.blocks)
        return n_blocks * self.block_length + max(0, n_blocks - 1) * self.block_gap

    def start_position(self) -> float:
        length = self.total_length()
        if self.anchor == "center":
            return self.position - length / 2.0
        if self.anchor == "end":
            return self.position - length
        return self.position


@dataclass
class Setup:
    source: SourceParams = field(default_factory=SourceParams)
    transfocators: List[Transfocator] = field(default_factory=list)
    detector_pos: float = 65.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Setup":
        src = SourceParams(**data.get("source", {}))
        tfs: List[Transfocator] = []
        for tf_d in data.get("transfocators", []):
            blocks: List[Block] = []
            for b_d in tf_d.get("blocks", []):
                lenses = [Lens(**l_d) for l_d in b_d.get("lenses", [])]
                blocks.append(Block(preset=b_d.get("preset", "R500"), p=b_d.get("p", 1e-3), u=b_d.get("u", 0.0), lenses=lenses))
            tfs.append(
                Transfocator(
                    id=tf_d["id"],
                    name=tf_d["name"],
                    tf_type=tf_d["tf_type"],
                    position=tf_d["position"],
                    anchor=tf_d.get("anchor", "center"),
                    block_length=tf_d.get("block_length", 0.01),
                    block_gap=tf_d.get("block_gap", 0.002),
                    p=tf_d.get("p", 1e-3),
                    u=tf_d.get("u", 0.0),
                    enabled=tf_d.get("enabled", True),
                    blocks=blocks,
                )
            )
        return cls(source=src, transfocators=tfs, detector_pos=data.get("detector_pos", 65.0))

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "Setup":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def create_default_setup() -> Setup:
    tf1 = Transfocator(
        id="tf1",
        name="TF1 (Vacuum)",
        tf_type="vacuum",
        position=30.0,
        anchor="center",
        blocks=[Block.create("R500", 5) for _ in range(4)],
    )
    return Setup(source=SourceParams(), transfocators=[tf1], detector_pos=65.0)
