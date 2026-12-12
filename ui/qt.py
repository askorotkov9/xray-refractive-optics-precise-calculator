from __future__ import annotations

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Signal
    QT_BINDING = "PySide6"
except ImportError:
    from PyQt5 import QtCore, QtGui, QtWidgets
    from PyQt5.QtCore import pyqtSignal as Signal
    QT_BINDING = "PyQt5"

__all__ = ["QtCore", "QtGui", "QtWidgets", "Signal", "QT_BINDING"]
