from __future__ import annotations

import copy
from typing import List, Optional, Set, Tuple

from core.models import LENS_PRESETS, MATERIALS, Block, Lens, Transfocator
from core.optics import get_optical_constants
from core.physics import Formulas
from ui.qt import QtCore, QtGui, QtWidgets, Signal


class LensSchematicWidget(QtWidgets.QWidget):
    selectionChanged = Signal()
    toggledActive = Signal()

    def __init__(self, tf: Transfocator, parent=None):
        super().__init__(parent)
        self._tf = tf
        self.selected: Set[Tuple[int, int]] = set()
        self._last_clicked: Optional[Tuple[int, int]] = None
        self._lens_rects: List[Tuple[QtCore.QRectF, int, int]] = []
        self._block_rects: List[Tuple[QtCore.QRectF, int]] = []
        self._drag_origin: Optional[QtCore.QPoint] = None
        self._drag_rect: Optional[QtCore.QRect] = None
        self.setMinimumHeight(200)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)

    def set_tf(self, tf: Transfocator) -> None:
        self._tf = tf
        self.update()

    def all_keys(self) -> List[Tuple[int, int]]:
        return [(bi, li) for bi, b in enumerate(self._tf.blocks) for li in range(len(b.lenses))]

    def paintEvent(self, event) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(), QtGui.QColor("#1e222a"))

        self._lens_rects.clear()
        self._block_rects.clear()

        blocks = self._tf.blocks
        if not blocks:
            painter.setPen(QtGui.QColor("#888"))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "No blocks in this TF")
            return

        w, h = self.width(), self.height()
        margin_x, top_y = 20, 36
        usable_w = max(100, w - 2 * margin_x)
        total_lenses = sum(max(1, len(b.lenses)) for b in blocks)
        gap_px = 12
        total_gap = gap_px * max(0, len(blocks) - 1)
        slot_w = max(14.0, (usable_w - total_gap) / max(1, total_lenses))
        lens_h = max(60.0, h - top_y - 30)

        # Optical axis
        axis_y = top_y + lens_h / 2.0
        painter.setPen(QtGui.QPen(QtGui.QColor("#4b5263"), 1, QtCore.Qt.DashLine))
        painter.drawLine(int(margin_x), int(axis_y), int(w - margin_x), int(axis_y))

        x = float(margin_x)
        for bi, block in enumerate(blocks):
            n = max(1, len(block.lenses))
            bw = n * slot_w
            b_rect = QtCore.QRectF(x, 8, bw, 22)
            self._block_rects.append((b_rect, bi))
            painter.setPen(QtGui.QColor("#abb2bf"))
            painter.drawText(b_rect, QtCore.Qt.AlignCenter, f"Block {bi + 1}")

            for li, lens in enumerate(block.lenses):
                lx = x + li * slot_w + 2
                lw = max(8.0, slot_w - 4)
                rect = QtCore.QRectF(lx, top_y, lw, lens_h)
                self._lens_rects.append((rect, bi, li))

                is_sel = (bi, li) in self.selected
                if lens.active:
                    fill = QtGui.QColor("#61afef") if not is_sel else QtGui.QColor("#e5c07b")
                else:
                    fill = QtGui.QColor("#3e4451") if not is_sel else QtGui.QColor("#c678dd")

                border = QtGui.QColor("#ffffff") if is_sel else QtGui.QColor("#282c34")
                painter.setPen(QtGui.QPen(border, 2 if is_sel else 1))
                painter.setBrush(fill)
                painter.drawRoundedRect(rect, 3, 3)

                painter.setPen(QtGui.QColor("#1e222a") if lens.active else QtGui.QColor("#999"))
                painter.drawText(rect, QtCore.Qt.AlignCenter, f"{int(lens.R * 1e6)}")

            x += bw + gap_px

        if self._drag_rect is not None:
            painter.setPen(QtGui.QPen(QtGui.QColor("#61afef"), 1, QtCore.Qt.DashLine))
            painter.setBrush(QtGui.QColor(97, 175, 239, 40))
            painter.drawRect(self._drag_rect)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.pos()
        mods = event.modifiers()

        for rect, bi in self._block_rects:
            if rect.contains(pos):
                keys = {(bi, li) for li in range(len(self._tf.blocks[bi].lenses))}
                if mods & QtCore.Qt.ControlModifier:
                    self.selected ^= keys
                else:
                    self.selected = keys
                self.selectionChanged.emit()
                self.update()
                return

        hit = self._hit_lens(pos)
        if hit is not None:
            if mods & QtCore.Qt.ShiftModifier and self._last_clicked is not None:
                all_k = self.all_keys()
                i1, i2 = all_k.index(self._last_clicked), all_k.index(hit)
                lo, hi = min(i1, i2), max(i1, i2)
                self.selected |= set(all_k[lo : hi + 1])
            elif mods & QtCore.Qt.ControlModifier:
                if hit in self.selected:
                    self.selected.remove(hit)
                else:
                    self.selected.add(hit)
            else:
                self.selected = {hit}
            self._last_clicked = hit
            self.selectionChanged.emit()
            self.update()
            return

        self._drag_origin = pos
        self._drag_rect = QtCore.QRect(pos, pos)
        if not (mods & QtCore.Qt.ControlModifier):
            self.selected.clear()
            self.selectionChanged.emit()
        self.update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_origin is not None:
            self._drag_rect = QtCore.QRect(self._drag_origin, event.pos()).normalized()
            self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_rect is not None:
            r = QtCore.QRectF(self._drag_rect)
            for rect, bi, li in self._lens_rects:
                if r.intersects(rect):
                    self.selected.add((bi, li))
            self._drag_origin = None
            self._drag_rect = None
            self.selectionChanged.emit()
            self.update()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        hit = self._hit_lens(event.pos())
        if hit is not None:
            bi, li = hit
            lens = self._tf.blocks[bi].lenses[li]
            lens.active = not lens.active
            self.toggledActive.emit()
            self.update()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == QtCore.Qt.Key_Space and self.selected:
            for bi, li in self.selected:
                lens = self._tf.blocks[bi].lenses[li]
                lens.active = not lens.active
            self.toggledActive.emit()
            self.update()
        else:
            super().keyPressEvent(event)

    def _hit_lens(self, pos: QtCore.QPoint) -> Optional[Tuple[int, int]]:
        for rect, bi, li in self._lens_rects:
            if rect.contains(pos):
                return (bi, li)
        return None


class TFEditorDialog(QtWidgets.QDialog):
    applied = Signal(object)

    def __init__(self, tf: Transfocator, energy_ev: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Edit TF — {tf.name}")
        self.resize(860, 480)
        self._tf = copy.deepcopy(tf)
        self._energy_ev = energy_ev

        main_layout = QtWidgets.QVBoxLayout(self)

        # Top bar: TF properties + bulk actions
        top_bar = QtWidgets.QHBoxLayout()
        self.name_edit = QtWidgets.QLineEdit(self._tf.name)
        self.pos_spin = QtWidgets.QDoubleSpinBox()
        self.pos_spin.setRange(0.1, 500.0)
        self.pos_spin.setDecimals(4)
        self.pos_spin.setValue(self._tf.position)
        self.anchor_combo = QtWidgets.QComboBox()
        self.anchor_combo.addItems(["start", "center", "end"])
        self.anchor_combo.setCurrentText(self._tf.anchor)

        top_bar.addWidget(QtWidgets.QLabel("Name:"))
        top_bar.addWidget(self.name_edit)
        top_bar.addWidget(QtWidgets.QLabel("Pos (m):"))
        top_bar.addWidget(self.pos_spin)
        top_bar.addWidget(QtWidgets.QLabel("Anchor:"))
        top_bar.addWidget(self.anchor_combo)
        main_layout.addLayout(top_bar)

        # Middle: Schematic + Inspector
        mid = QtWidgets.QHBoxLayout()
        left_box = QtWidgets.QVBoxLayout()
        self.schematic = LensSchematicWidget(self._tf)
        self.schematic.selectionChanged.connect(self._sync_inspector)
        self.schematic.toggledActive.connect(self._on_changed)
        left_box.addWidget(self.schematic, 1)

        bulk_bar = QtWidgets.QHBoxLayout()
        for label, fn in (
            ("In", lambda: self._set_selected_active(True)),
            ("Out", lambda: self._set_selected_active(False)),
            ("Toggle", self._toggle_selected),
            ("Invert All", self._invert_all),
        ):
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(fn)
            bulk_bar.addWidget(btn)

        bulk_bar.addWidget(QtWidgets.QLabel("First N:"))
        self.first_n_spin = QtWidgets.QSpinBox()
        total_n = sum(len(b.lenses) for b in self._tf.blocks)
        self.first_n_spin.setRange(0, max(0, total_n))
        self.first_n_spin.setValue(sum(1 for b in self._tf.blocks for l in b.lenses if l.active))
        self.first_n_spin.valueChanged.connect(self._apply_first_n)
        bulk_bar.addWidget(self.first_n_spin)
        left_box.addLayout(bulk_bar)
        mid.addLayout(left_box, 3)

        # Right inspector
        insp_group = QtWidgets.QGroupBox("Selected Lenses")
        insp_form = QtWidgets.QFormLayout(insp_group)

        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.addItems(["—"] + list(LENS_PRESETS.keys()))
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        insp_form.addRow("Preset:", self.preset_combo)

        self.r_edit = QtWidgets.QLineEdit()
        self.a_edit = QtWidgets.QLineEdit()
        self.d_edit = QtWidgets.QLineEdit()
        self.mat_combo = QtWidgets.QComboBox()
        self.mat_combo.addItems(["—"] + MATERIALS)
        self.active_check = QtWidgets.QCheckBox("In beam")
        self.active_check.setTristate(True)

        self.r_edit.editingFinished.connect(self._apply_inspector)
        self.a_edit.editingFinished.connect(self._apply_inspector)
        self.d_edit.editingFinished.connect(self._apply_inspector)
        self.mat_combo.currentTextChanged.connect(self._apply_inspector)
        self.active_check.stateChanged.connect(self._apply_inspector)

        insp_form.addRow("R (µm):", self.r_edit)
        insp_form.addRow("A (µm):", self.a_edit)
        insp_form.addRow("d (µm):", self.d_edit)
        insp_form.addRow("Material:", self.mat_combo)
        insp_form.addRow("State:", self.active_check)

        add_block_btn = QtWidgets.QPushButton("+ Add Block (5x R500)")
        add_block_btn.clicked.connect(self._add_block)
        insp_form.addRow(add_block_btn)

        mid.addWidget(insp_group, 1)
        main_layout.addLayout(mid, 1)

        # Bottom: F_stack + Apply/OK/Cancel
        bottom = QtWidgets.QHBoxLayout()
        self.f_label = QtWidgets.QLabel("F_stack: —")
        bottom.addWidget(self.f_label)
        bottom.addStretch(1)

        btn_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Apply | QtWidgets.QDialogButtonBox.Cancel
        )
        btn_box.accepted.connect(self._on_ok)
        btn_box.rejected.connect(self.reject)
        btn_box.button(QtWidgets.QDialogButtonBox.Apply).clicked.connect(self._on_apply)
        bottom.addWidget(btn_box)
        main_layout.addLayout(bottom)

        self._sync_inspector()
        self._update_f_stack()

    def _selected_lenses(self) -> List[Lens]:
        return [self._tf.blocks[bi].lenses[li] for bi, li in sorted(self.schematic.selected)]

    def _sync_inspector(self) -> None:
        lenses = self._selected_lenses()
        for w in (self.r_edit, self.a_edit, self.d_edit, self.mat_combo, self.active_check, self.preset_combo):
            w.blockSignals(True)

        if not lenses:
            self.r_edit.setText("")
            self.a_edit.setText("")
            self.d_edit.setText("")
            self.mat_combo.setCurrentText("—")
            self.active_check.setCheckState(QtCore.Qt.Unchecked)
        else:
            rs = {round(l.R * 1e6, 3) for l in lenses}
            as_ = {round(l.A * 1e6, 3) for l in lenses}
            ds = {round(l.d * 1e6, 3) for l in lenses}
            mats = {l.material for l in lenses}
            acts = {l.active for l in lenses}

            self.r_edit.setText(str(next(iter(rs))) if len(rs) == 1 else "—")
            self.a_edit.setText(str(next(iter(as_))) if len(as_) == 1 else "—")
            self.d_edit.setText(str(next(iter(ds))) if len(ds) == 1 else "—")
            self.mat_combo.setCurrentText(next(iter(mats)) if len(mats) == 1 else "—")
            if len(acts) == 1:
                self.active_check.setCheckState(QtCore.Qt.Checked if next(iter(acts)) else QtCore.Qt.Unchecked)
            else:
                self.active_check.setCheckState(QtCore.Qt.PartiallyChecked)
            self.preset_combo.setCurrentText("—")

        for w in (self.r_edit, self.a_edit, self.d_edit, self.mat_combo, self.active_check, self.preset_combo):
            w.blockSignals(False)

    def _apply_inspector(self) -> None:
        lenses = self._selected_lenses()
        if not lenses:
            return
        for edit, attr in ((self.r_edit, "R"), (self.a_edit, "A"), (self.d_edit, "d")):
            txt = edit.text().strip()
            if txt and txt != "—":
                try:
                    val = float(txt) * 1e-6
                    for l in lenses:
                        setattr(l, attr, val)
                except ValueError:
                    pass
        mat = self.mat_combo.currentText()
        if mat != "—":
            for l in lenses:
                l.material = mat
        state = self.active_check.checkState()
        if state != QtCore.Qt.PartiallyChecked:
            act = state == QtCore.Qt.Checked
            for l in lenses:
                l.active = act
        self._on_changed()

    def _apply_preset(self, name: str) -> None:
        if name == "—" or name not in LENS_PRESETS:
            return
        p = LENS_PRESETS[name]
        for l in self._selected_lenses():
            l.R = p["R"]
            l.A = p["A"]
            l.d = p["d"]
            l.material = p["material"]
        self._sync_inspector()
        self._on_changed()

    def _set_selected_active(self, active: bool) -> None:
        for l in self._selected_lenses():
            l.active = active
        self._sync_inspector()
        self._on_changed()

    def _toggle_selected(self) -> None:
        for l in self._selected_lenses():
            l.active = not l.active
        self._sync_inspector()
        self._on_changed()

    def _invert_all(self) -> None:
        for b in self._tf.blocks:
            for l in b.lenses:
                l.active = not l.active
        self._sync_inspector()
        self._on_changed()

    def _apply_first_n(self, n: int) -> None:
        count = 0
        for b in self._tf.blocks:
            for l in b.lenses:
                l.active = count < n
                count += 1
        self._sync_inspector()
        self._on_changed()

    def _add_block(self) -> None:
        self._tf.blocks.append(Block.create("R500", 5))
        total_n = sum(len(b.lenses) for b in self._tf.blocks)
        self.first_n_spin.setMaximum(total_n)
        self._on_changed()

    def _on_changed(self) -> None:
        self.schematic.update()
        self._update_f_stack()

    def _update_f_stack(self) -> None:
        inv_f = 0.0
        for b in self._tf.blocks:
            for l in b.lenses:
                if l.active:
                    delta, _, _ = get_optical_constants(l.material, self._energy_ev)
                    f = Formulas.F_single_lens(l.R, delta, b.p)
                    if f > 0:
                        inv_f += 1.0 / f
        if inv_f > 0:
            self.f_label.setText(f"F_stack ≈ {1.0 / inv_f:.4f} m")
        else:
            self.f_label.setText("F_stack: ∞ (no active lenses)")

    def _commit(self) -> None:
        self._tf.name = self.name_edit.text().strip() or self._tf.name
        self._tf.position = self.pos_spin.value()
        self._tf.anchor = self.anchor_combo.currentText()
        self.applied.emit(copy.deepcopy(self._tf))

    def _on_apply(self) -> None:
        self._commit()

    def _on_ok(self) -> None:
        self._commit()
        self.accept()
