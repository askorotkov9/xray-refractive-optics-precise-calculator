from __future__ import annotations

from typing import Dict, List, Tuple

from core.models import FWHM_TO_SIGMA, SourceParams
from ui.qt import QtCore, QtWidgets


class SourceEditorDialog(QtWidgets.QDialog):
    def __init__(self, source: SourceParams, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Source Parameters")
        self._source = source
        self._is_sigma = False

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        self.unit_combo = QtWidgets.QComboBox()
        self.unit_combo.addItems(["FWHM", "Sigma (σ)"])
        self.unit_combo.currentIndexChanged.connect(self._on_unit_changed)
        form.addRow("Input unit:", self.unit_combo)

        self.sx_spin = self._make_spin(0.01, 10000.0, 2)
        self.sy_spin = self._make_spin(0.01, 10000.0, 2)
        self.wx_spin = self._make_spin(0.01, 10000.0, 2)
        self.wy_spin = self._make_spin(0.01, 10000.0, 2)

        form.addRow("Source size X (µm):", self.sx_spin)
        form.addRow("Source size Y (µm):", self.sy_spin)
        form.addRow("Divergence X (µrad):", self.wx_spin)
        form.addRow("Divergence Y (µrad):", self.wy_spin)
        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._load_values()

    @staticmethod
    def _make_spin(lo: float, hi: float, dec: int) -> QtWidgets.QDoubleSpinBox:
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        return s

    def _load_values(self) -> None:
        factor = FWHM_TO_SIGMA if self._is_sigma else 1.0
        for spin, val in (
            (self.sx_spin, self._source.sx_fwhm * 1e6 / factor),
            (self.sy_spin, self._source.sy_fwhm * 1e6 / factor),
            (self.wx_spin, self._source.wx_fwhm * 1e6 / factor),
            (self.wy_spin, self._source.wy_fwhm * 1e6 / factor),
        ):
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)

    def _on_unit_changed(self, idx: int) -> None:
        self._save_to_source()
        self._is_sigma = idx == 1
        self._load_values()

    def _save_to_source(self) -> None:
        factor = FWHM_TO_SIGMA if self._is_sigma else 1.0
        self._source.sx_fwhm = self.sx_spin.value() * factor * 1e-6
        self._source.sy_fwhm = self.sy_spin.value() * factor * 1e-6
        self._source.wx_fwhm = self.wx_spin.value() * factor * 1e-6
        self._source.wy_fwhm = self.wy_spin.value() * factor * 1e-6

    def accept(self) -> None:
        self._save_to_source()
        super().accept()


class ColumnSettingsDialog(QtWidgets.QDialog):
    def __init__(self, columns: List[Tuple[str, str]], visible: Dict[str, bool], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Visible Table Columns")
        self.resize(320, 420)
        self._checks: Dict[str, QtWidgets.QCheckBox] = {}

        layout = QtWidgets.QVBoxLayout(self)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        container = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(container)

        for key, label in columns:
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(visible.get(key, True))
            self._checks[key] = cb
            vbox.addWidget(cb)
        vbox.addStretch(1)
        scroll.setWidget(container)
        layout.addWidget(scroll)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_visibility(self) -> Dict[str, bool]:
        return {k: cb.isChecked() for k, cb in self._checks.items()}
