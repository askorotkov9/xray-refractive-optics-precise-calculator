from __future__ import annotations

import csv
import uuid
from typing import Dict, List, Tuple

from core.beam_trace import RayPath, trace_paraxial_rays
from core.models import Block, Setup, Transfocator, create_default_setup
from core.physics import CalculationResult, LensResult, calculate
from ui.dialogs import ColumnSettingsDialog, SourceEditorDialog
from ui.qt import QtCore, QtGui, QtWidgets
from ui.tf_editor import TFEditorDialog

TABLE_COLUMNS: List[Tuple[str, str, object]] = [
    ("index", "#", str),
    ("tf_name", "TF", str),
    ("block_index", "Block", lambda x: f"Block {x}"),
    ("lens_index_in_block", "Lens", str),
    ("position", "Pos (m)", lambda x: f"{x:.4f}"),
    ("material", "Mat", str),
    ("R", "R (µm)", lambda x: f"{x * 1e6:.0f}"),
    ("L1", "L1 (m)", lambda x: f"{x:.4f}"),
    ("L2", "L2 (m)", lambda x: "∞" if x == float("inf") else f"{x:.4f}"),
    ("F", "F (m)", lambda x: f"{x:.4f}"),
    ("F_system", "F sys (m)", lambda x: f"{x:.4f}"),
    ("sfpx", "Sfp X (µm)", lambda x: f"{x * 1e6:.2f}"),
    ("sfpy", "Sfp Y (µm)", lambda x: f"{x * 1e6:.2f}"),
    ("diff_lim", "Diff Lim (µm)", lambda x: f"{x * 1e6:.2f}"),
    ("sfx", "Focus X (µm)", lambda x: f"{x * 1e6:.2f}"),
    ("sfy", "Focus Y (µm)", lambda x: f"{x * 1e6:.2f}"),
    ("T", "T (%)", lambda x: f"{x * 100:.1f}"),
    ("T_tf", "T TF (%)", lambda x: f"{x * 100:.1f}"),
    ("T_total", "T total (%)", lambda x: f"{x * 100:.1f}"),
    ("M_total", "M total", lambda x: f"{x:.3e}"),
    ("NA", "NA", lambda x: f"{x:.3e}"),
    ("Aeff_total", "Aeff total (µm)", lambda x: f"{x * 1e6:.2f}"),
]


class BeamlineView(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(180)
        self._setup: Setup | None = None
        self._calc: CalculationResult | None = None
        self._rays: List[RayPath] = []

    def update_data(self, setup: Setup, calc: CalculationResult) -> None:
        self._setup = setup
        self._calc = calc
        self._rays = trace_paraxial_rays(setup, calc.elements, n_rays=15)
        self.update()

    def paintEvent(self, event) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor("#181a1f"))
        if not self._setup or not self._calc:
            return

        w, h = self.width(), self.height()
        margin = 30
        z_max = max(self._setup.detector_pos, self._calc.summary.focus_position, 10.0) * 1.05
        max_y = max((abs(y) for r in self._rays for _, y in r.points), default=1e-3)
        max_y = max(max_y, 1e-4)

        def to_px(z: float, y: float) -> QtCore.QPointF:
            x = margin + (z / z_max) * (w - 2 * margin)
            py = h / 2.0 - (y / max_y) * (h * 0.38)
            return QtCore.QPointF(x, py)

        # Optical axis
        p.setPen(QtGui.QPen(QtGui.QColor("#3e4451"), 1, QtCore.Qt.DashLine))
        p.drawLine(margin, h // 2, w - margin, h // 2)

        # Rays
        for ray in self._rays:
            alpha = max(30, min(230, int(230 * ray.weight)))
            p.setPen(QtGui.QPen(QtGui.QColor(97, 175, 239, alpha), 1.2))
            for i in range(len(ray.points) - 1):
                p.drawLine(to_px(*ray.points[i]), to_px(*ray.points[i + 1]))

        # Lenses
        p.setPen(QtGui.QPen(QtGui.QColor("#e5c07b"), 2))
        for el in self._calc.elements:
            pt1 = to_px(el.z, el.A * 0.5)
            pt2 = to_px(el.z, -el.A * 0.5)
            p.drawLine(pt1, pt2)

        # Detector
        det_x = to_px(self._setup.detector_pos, 0).x()
        p.setPen(QtGui.QPen(QtGui.QColor("#98c379"), 2))
        p.drawLine(int(det_x), 15, int(det_x), h - 15)
        p.drawText(int(det_x) + 4, 24, f"Det {self._setup.detector_pos:.1f}m")

        # Focus
        if self._calc.results:
            fx = to_px(self._calc.summary.focus_position, 0).x()
            p.setPen(QtGui.QPen(QtGui.QColor("#e06c75"), 2, QtCore.Qt.DotLine))
            p.drawLine(int(fx), 15, int(fx), h - 15)
            p.drawText(int(fx) + 4, h - 12, f"Focus {self._calc.summary.focus_position:.2f}m")


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("X-Ray Refractive Optics Calculator")
        self.resize(1200, 760)
        self._setup = create_default_setup()
        self._editors: Dict[str, TFEditorDialog] = {}
        self._settings = QtCore.QSettings("XOptics", "RefractiveCalculator")
        self._col_visible: Dict[str, bool] = {
            k: self._settings.value(f"col/{k}", True, type=bool) for k, _, _ in TABLE_COLUMNS
        }

        self._build_ui()
        self._refresh_tf_list()
        self._recalculate()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        # Toolbar
        tb = QtWidgets.QHBoxLayout()
        self.energy_spin = QtWidgets.QDoubleSpinBox()
        self.energy_spin.setRange(1000.0, 200000.0)
        self.energy_spin.setDecimals(1)
        self.energy_spin.setValue(self._setup.source.energy_ev)
        self.energy_spin.valueChanged.connect(self._on_energy_changed)

        self.det_spin = QtWidgets.QDoubleSpinBox()
        self.det_spin.setRange(0.1, 500.0)
        self.det_spin.setDecimals(2)
        self.det_spin.setValue(self._setup.detector_pos)
        self.det_spin.valueChanged.connect(self._on_det_changed)

        tb.addWidget(QtWidgets.QLabel("Energy (eV):"))
        tb.addWidget(self.energy_spin)
        tb.addWidget(QtWidgets.QLabel("Detector (m):"))
        tb.addWidget(self.det_spin)

        for label, fn in (
            ("Source...", self._edit_source),
            ("+ Vacuum TF", lambda: self._add_tf("vacuum")),
            ("+ Air TF", lambda: self._add_tf("air")),
            ("Save JSON", self._save_json),
            ("Load JSON", self._load_json),
            ("Export CSV", self._export_csv),
            ("Columns...", self._edit_columns),
        ):
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(fn)
            tb.addWidget(btn)
        tb.addStretch(1)
        root.addLayout(tb)

        # Middle splitter: TF list (left) + Beamline & Table (right)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        left_panel = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        left_layout.addWidget(QtWidgets.QLabel("Transfocators"))
        self.tf_list = QtWidgets.QListWidget()
        self.tf_list.itemDoubleClicked.connect(self._edit_selected_tf)
        self.tf_list.itemChanged.connect(self._on_tf_item_changed)
        left_layout.addWidget(self.tf_list)

        tf_btns = QtWidgets.QHBoxLayout()
        edit_btn = QtWidgets.QPushButton("Edit TF")
        edit_btn.clicked.connect(self._edit_selected_tf)
        rem_btn = QtWidgets.QPushButton("Remove")
        rem_btn.clicked.connect(self._remove_selected_tf)
        tf_btns.addWidget(edit_btn)
        tf_btns.addWidget(rem_btn)
        left_layout.addLayout(tf_btns)
        splitter.addWidget(left_panel)

        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_panel)
        self.beam_view = BeamlineView()
        right_layout.addWidget(self.beam_view, 1)

        self.summary_label = QtWidgets.QLabel()
        self.summary_label.setStyleSheet("font-weight: bold; padding: 4px;")
        right_layout.addWidget(self.summary_label)

        self.table = QtWidgets.QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels([lbl for _, lbl, _ in TABLE_COLUMNS])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self._apply_column_visibility()
        right_layout.addWidget(self.table, 2)

        splitter.addWidget(right_panel)
        splitter.setSizes([240, 960])
        root.addWidget(splitter, 1)

    def _on_energy_changed(self, val: float) -> None:
        self._setup.source.energy_ev = val
        self._recalculate()

    def _on_det_changed(self, val: float) -> None:
        self._setup.detector_pos = val
        self._recalculate()

    def _edit_source(self) -> None:
        dlg = SourceEditorDialog(self._setup.source, self)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            self._recalculate()

    def _add_tf(self, tf_type: str) -> None:
        idx = len(self._setup.transfocators) + 1
        tf = Transfocator(
            id=str(uuid.uuid4())[:8],
            name=f"TF{idx} ({tf_type.capitalize()})",
            tf_type=tf_type,
            position=30.0 + (idx - 1) * 2.0,
            blocks=[Block.create("R500", 5) for _ in range(2)],
        )
        self._setup.transfocators.append(tf)
        self._refresh_tf_list()
        self._recalculate()

    def _remove_selected_tf(self) -> None:
        row = self.tf_list.currentRow()
        if 0 <= row < len(self._setup.transfocators):
            tf = self._setup.transfocators.pop(row)
            if tf.id in self._editors:
                self._editors.pop(tf.id).close()
            self._refresh_tf_list()
            self._recalculate()

    def _edit_selected_tf(self) -> None:
        row = self.tf_list.currentRow()
        if not (0 <= row < len(self._setup.transfocators)):
            return
        tf = self._setup.transfocators[row]
        if tf.id in self._editors:
            self._editors[tf.id].raise_()
            self._editors[tf.id].activateWindow()
            return
        dlg = TFEditorDialog(tf, self._setup.source.energy_ev, self)
        dlg.applied.connect(self._on_tf_applied)
        dlg.finished.connect(lambda _: self._editors.pop(tf.id, None))
        self._editors[tf.id] = dlg
        dlg.show()

    def _on_tf_applied(self, updated_tf: Transfocator) -> None:
        for i, tf in enumerate(self._setup.transfocators):
            if tf.id == updated_tf.id:
                self._setup.transfocators[i] = updated_tf
                break
        self._refresh_tf_list()
        self._recalculate()

    def _on_tf_item_changed(self, item: QtWidgets.QListWidgetItem) -> None:
        row = self.tf_list.row(item)
        if 0 <= row < len(self._setup.transfocators):
            self._setup.transfocators[row].enabled = item.checkState() == QtCore.Qt.Checked
            self._recalculate()

    def _refresh_tf_list(self) -> None:
        self.tf_list.blockSignals(True)
        self.tf_list.clear()
        for tf in self._setup.transfocators:
            n_act = sum(1 for b in tf.blocks for l in b.lenses if l.active)
            n_tot = sum(len(b.lenses) for b in tf.blocks)
            item = QtWidgets.QListWidgetItem(f"{tf.name} @ {tf.position:.2f}m [{n_act}/{n_tot}]")
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked if tf.enabled else QtCore.Qt.Unchecked)
            self.tf_list.addItem(item)
        self.tf_list.blockSignals(False)

    def _recalculate(self) -> None:
        calc = calculate(self._setup)
        self._last_calc = calc
        self.beam_view.update_data(self._setup, calc)
        s = calc.summary
        self.summary_label.setText(
            f"Focus: {s.focus_position:.4f} m | F_sys: {s.F_system:.4f} m | "
            f"Spot: {s.sfx * 1e6:.2f} × {s.sfy * 1e6:.2f} µm | "
            f"T: {s.T_total * 100:.2f}% | Gain: {s.gain_total:.2e} | "
            f"Det ({self._setup.detector_pos:.1f}m): {s.detector_size_x * 1e6:.1f} × {s.detector_size_y * 1e6:.1f} µm"
        )
        self._populate_table(calc.results)

    def _populate_table(self, results: List[LensResult]) -> None:
        self.table.setRowCount(len(results))
        for r_idx, res in enumerate(results):
            for c_idx, (key, _, fmt) in enumerate(TABLE_COLUMNS):
                val = getattr(res, key)
                self.table.setItem(r_idx, c_idx, QtWidgets.QTableWidgetItem(fmt(val)))

    def _edit_columns(self) -> None:
        cols = [(k, lbl) for k, lbl, _ in TABLE_COLUMNS]
        dlg = ColumnSettingsDialog(cols, self._col_visible, self)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            self._col_visible = dlg.get_visibility()
            for k, v in self._col_visible.items():
                self._settings.setValue(f"col/{k}", v)
            self._apply_column_visibility()

    def _apply_column_visibility(self) -> None:
        for c_idx, (key, _, _) in enumerate(TABLE_COLUMNS):
            self.table.setColumnHidden(c_idx, not self._col_visible.get(key, True))

    def _save_json(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Setup", "", "JSON (*.json)")
        if path:
            self._setup.save_json(path)

    def _load_json(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load Setup", "", "JSON (*.json)")
        if path:
            self._setup = Setup.load_json(path)
            self.energy_spin.setValue(self._setup.source.energy_ev)
            self.det_spin.setValue(self._setup.detector_pos)
            self._refresh_tf_list()
            self._recalculate()

    def _export_csv(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export CSV", "", "CSV (*.csv)")
        if not path or not hasattr(self, "_last_calc"):
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([lbl for _, lbl, _ in TABLE_COLUMNS])
            for res in self._last_calc.results:
                writer.writerow([fmt(getattr(res, key)) for key, _, fmt in TABLE_COLUMNS])
