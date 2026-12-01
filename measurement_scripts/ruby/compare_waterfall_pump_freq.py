"""
Compare 1-4 pump-frequency waterfall measurements (same sweep conditions) in a small GUI.

Tabs:
  1. Images   - one color plot (VNA freq vs pump freq) per file, all visible at once.
  2. Slices   - one line plot per file, slices at chosen pump frequencies (shared controls).
  3. Compare  - single axes, one trace per file, all at one pump frequency set by a slider.

Every axes lives in its own matplotlib Figure, so each can be saved on its own as a
GraF file, or all of a tab's plots can be saved together.

Usage:
    python compare_waterfall_pump_freq.py a.HDF5 [b.HDF5 [c.HDF5 [d.HDF5]]] [--labels A B C D]
"""
import sys, os
import argparse
import numpy as np
from scipy.ndimage import uniform_filter1d
from matplotlib import cm
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PyQt6 import QtCore, QtWidgets
import graf
from stardust.tome import tome_to_dict
from stardust.units import lin_to_dB

MAX_FILES = 4
MAX_SLICES = 12


# ----------------------------------------------------------------------------- data

class Dataset:
    def __init__(self, filename, label=None, smooth=False, xmax=None, lower_mask=None, upper_mask=None):
        self.filename = filename
        self.label = label or os.path.splitext(os.path.basename(filename))[0]
        d = tome_to_dict(filename)['all_data']

        vna = np.array(d['vna_freq'], dtype=float)
        self.pump = np.array(d['pump_freq'], dtype=float)
        base_dB = lin_to_dB(np.abs(np.array(d['baseline_vna_s21'])))
        gain = np.array([lin_to_dB(np.abs(x)) - base_dB for x in d['vna_s21']], dtype=float)
        if smooth:
            gain = uniform_filter1d(gain, size=5, axis=1, mode='nearest')

        if lower_mask is not None:
            gain[gain < lower_mask] = np.nan
        if upper_mask is not None:
            gain[gain > upper_mask] = np.nan

        # Normalize to a (n_pump, n_freq) frequency array in GHz
        if vna.ndim == 1:
            vna = np.tile(vna, (len(self.pump), 1))
        self.vna_ghz = vna / 1e9
        self.gain = gain
        self.xmax = xmax

        # Sort by pump frequency so nearest-lookups are well-behaved
        order = np.argsort(self.pump)
        self.pump, self.vna_ghz, self.gain = self.pump[order], self.vna_ghz[order], self.gain[order]

    def nearest(self, fp_ghz):
        return int(np.argmin(np.abs(self.pump - fp_ghz)))

    def clim(self):
        g = self.gain
        if self.xmax is not None:
            g = g[:, self.vna_ghz[0] <= self.xmax]
        if g.size == 0 or np.all(np.isnan(g)):
            return -5, 20
        return float(np.nanmin(g)), float(np.nanmax(g))


def sum_datasets(a, b):
    """Synthesize a dataset whose gain (dB) is a.gain + b.gain. If b is on a different
    pump/VNA grid than a, b is linearly interpolated onto a's grid."""
    out = Dataset.__new__(Dataset)
    out.filename = f"{a.filename}+{b.filename}"
    out.label = f"{a.label} + {b.label}"
    out.pump, out.vna_ghz, out.xmax = a.pump.copy(), a.vna_ghz.copy(), a.xmax
    if a.gain.shape == b.gain.shape and np.allclose(a.pump, b.pump) and np.allclose(a.vna_ghz, b.vna_ghz):
        gb = b.gain
    else:
        print(f"Warning: '{b.label}' is on a different grid than '{a.label}'; interpolating.")
        from scipy.interpolate import RegularGridInterpolator
        f = RegularGridInterpolator((b.pump, b.vna_ghz[0]), b.gain, bounds_error=False, fill_value=np.nan)
        P, F = np.meshgrid(a.pump, a.vna_ghz[0], indexing='ij')
        gb = f(np.stack([P, F], axis=-1))
    out.gain = a.gain + gb
    return out


# ----------------------------------------------------------------------------- widgets

class PlotPanel(QtWidgets.QWidget):
    """One Figure + canvas + 'Save GraF' button. Owns exactly one axes."""

    def __init__(self, name, parent=None):
        super().__init__(parent)
        self.name = name
        self.fig = Figure(figsize=(5, 4), layout='constrained')
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumSize(250, 200)
        btn = QtWidgets.QPushButton("Save GraF...")
        btn.clicked.connect(self.save_dialog)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(btn)

    def save_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save GraF", f"{self.name}.graf", "GraF files (*.graf)")
        if path:
            self.save(path)

    def save(self, path):
        if not path.lower().endswith(".graf"):
            path += ".graf"
        graf.save_graf(self.fig, path, description=self.name)


class YLock(QtWidgets.QWidget):
    """'Lock Y axes' checkbox + min/max boxes + Fit button.

    The boxes default to (and, until edited by hand, track) the extremes of all plots.
    Pressing Fit discards manual limits. `on_toggle` is called to redraw when the lock or
    Fit changes; `on_limits` is called to re-apply limits when a box is edited."""

    def __init__(self, on_toggle, on_limits, text="Lock Y axes", lo_text="Y min:", hi_text="max:", parent=None):
        super().__init__(parent)
        self.on_toggle, self.on_limits = on_toggle, on_limits
        self.manual = False
        self._setting = False
        self.check = QtWidgets.QCheckBox(text)
        self.lo, self.hi = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for sb in (self.lo, self.hi):
            sb.setRange(-1e6, 1e6)
            sb.setDecimals(3)
            sb.setEnabled(False)
            sb.valueChanged.connect(self._edited)
        self.fit_btn = QtWidgets.QPushButton("Fit")
        self.fit_btn.setEnabled(False)
        self.fit_btn.clicked.connect(self._fit)
        self.check.toggled.connect(self._toggled)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        for w in (self.check, QtWidgets.QLabel(lo_text), self.lo, QtWidgets.QLabel(hi_text), self.hi, self.fit_btn):
            lay.addWidget(w)

    def locked(self):
        return self.check.isChecked()

    def limits(self):
        return (self.lo.value(), self.hi.value()) if self.locked() else None

    def set_fit(self, lo, hi):
        """Record the extremes of the current plots; shown unless the user set limits by hand."""
        if self.manual:
            return
        self._setting = True
        self.lo.setValue(lo)
        self.hi.setValue(hi)
        self._setting = False

    def _edited(self):
        if not self._setting:
            self.manual = True
            if self.locked():
                self.on_limits()

    def _fit(self):
        self.manual = False
        self.on_toggle()

    def _toggled(self, on):
        for w in (self.lo, self.hi, self.fit_btn):
            w.setEnabled(on)
        self.on_toggle()


def fit_and_lock(ylock, panels):
    """Call right after drawing fresh (autoscaled) axes: record extremes, then apply the lock."""
    lims = [p.ax.get_ylim() for p in panels]
    ylock.set_fit(min(min(l) for l in lims), max(max(l) for l in lims))
    apply_lock(ylock, panels)


def apply_lock(ylock, panels):
    lim = ylock.limits()
    for p in panels:
        if lim is not None:
            p.ax.set_ylim(*lim)
        p.canvas.draw_idle()


def save_all(parent, panels):
    folder = QtWidgets.QFileDialog.getExistingDirectory(parent, "Save all GraF files to folder")
    if not folder:
        return
    for p in panels:
        p.save(os.path.join(folder, f"{p.name}.graf"))
    QtWidgets.QMessageBox.information(parent, "Saved", f"Saved {len(panels)} file(s) to:\n{folder}")


def make_grid(panels):
    w = QtWidgets.QWidget()
    g = QtWidgets.QGridLayout(w)
    cols = len(panels) if len(panels) <= 2 else (2 if len(panels) <= 4 else 3)
    for i, p in enumerate(panels):
        g.addWidget(p, i // cols, i % cols)
    return w


def safe_name(s):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


# ----------------------------------------------------------------------------- tabs

class ImageTab(QtWidgets.QWidget):
    def __init__(self, datasets):
        super().__init__()
        self.ds = datasets
        self.panels = [PlotPanel(f"{safe_name(d.label)}_image") for d in datasets]

        self.meshes = []
        self.clock = YLock(self.redraw, self.apply_clim, "Lock color scale", "Min (dB):", "Max (dB):")
        save_btn = QtWidgets.QPushButton("Save all GraF...")
        save_btn.clicked.connect(lambda: save_all(self, self.panels))
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(self.clock)
        bar.addStretch(1)
        bar.addWidget(save_btn)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(make_grid(self.panels), 1)
        self.redraw()

    def redraw(self):
        clims = [d.clim() for d in self.ds]
        self.meshes = []
        for d, p, (lo, hi) in zip(self.ds, self.panels, clims):
            p.fig.clear()
            p.ax = p.fig.add_subplot(111)
            mesh = p.ax.pcolormesh(d.vna_ghz[0], d.pump, d.gain, vmin=lo, vmax=hi)
            self.meshes.append(mesh)
            p.fig.colorbar(mesh, ax=p.ax, label="Gain (dB)")
            p.ax.set_xlabel("VNA Frequency (GHz)")
            p.ax.set_ylabel("Pump Frequency (GHz)")
            p.ax.set_title(d.label)
            if d.xmax is not None:
                p.ax.set_xlim(p.ax.get_xlim()[0], d.xmax)
        # default lock range: extremes of all plots
        self.clock.set_fit(min(c[0] for c in clims), max(c[1] for c in clims))
        self.apply_clim()

    def apply_clim(self):
        lim = self.clock.limits()
        for m, p in zip(self.meshes, self.panels):
            if lim is not None:
                m.set_clim(*lim)
            p.canvas.draw_idle()


class SliceTab(QtWidgets.QWidget):
    """Shared slice controls (in GHz); each file uses the nearest pump freq to each."""

    def __init__(self, datasets):
        super().__init__()
        self.ds = datasets
        self.fmin = min(d.pump.min() for d in datasets)
        self.fmax = max(d.pump.max() for d in datasets)
        self.step = pump_step(datasets)
        self.nsteps = max(1, int(round((self.fmax - self.fmin) / self.step)))
        self.panels = [PlotPanel(f"{safe_name(d.label)}_slices") for d in datasets]
        self.sliders = []
        self.value_labels = []
        self._block = False
        self.ylock = YLock(self.redraw, lambda: apply_lock(self.ylock, self.panels))

        # --- controls
        self.n_spin = QtWidgets.QSpinBox()
        self.n_spin.setRange(1, MAX_SLICES)
        self.n_spin.setValue(5)
        auto_btn = QtWidgets.QPushButton("Auto-slice")
        auto_btn.clicked.connect(self.auto_slice)
        self.list_edit = QtWidgets.QLineEdit()
        self.list_edit.setPlaceholderText("Slice pump freqs in GHz, e.g. 16.8, 17.23, 17.62, 18.2, 19")
        self.list_edit.returnPressed.connect(self.apply_list)
        apply_btn = QtWidgets.QPushButton("Apply list")
        apply_btn.clicked.connect(self.apply_list)
        save_btn = QtWidgets.QPushButton("Save all GraF...")
        save_btn.clicked.connect(lambda: save_all(self, self.panels))

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("# slices:"))
        top.addWidget(self.n_spin)
        top.addWidget(auto_btn)
        top.addWidget(self.list_edit, 1)
        top.addWidget(apply_btn)
        top.addWidget(save_btn)
        top2 = QtWidgets.QHBoxLayout()
        top2.addWidget(self.ylock)
        top2.addStretch(1)

        self.slider_box = QtWidgets.QGridLayout()
        sw = QtWidgets.QWidget()
        sw.setLayout(self.slider_box)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(sw)
        scroll.setMaximumHeight(130)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(top2)
        lay.addWidget(scroll)
        lay.addWidget(make_grid(self.panels), 1)

        self.auto_slice()

    def _to_slider(self, ghz):
        return int(np.clip(round((ghz - self.fmin) / self.step), 0, self.nsteps))

    def _to_ghz(self, pos):
        return self.fmin + pos * self.step

    def values(self):
        return [self._to_ghz(s.value()) for s in self.sliders]

    def set_values(self, vals):
        """Rebuild the slider rows for the given list of GHz values."""
        self._block = True
        while self.slider_box.count():
            w = self.slider_box.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.sliders, self.value_labels = [], []
        for i, v in enumerate(vals):
            s = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            s.setRange(0, self.nsteps)
            s.setValue(self._to_slider(v))
            lbl = QtWidgets.QLabel()
            lbl.setMinimumWidth(80)
            s.valueChanged.connect(self.redraw)
            row, col = i // 2, (i % 2) * 2
            self.slider_box.addWidget(s, row, col)
            self.slider_box.addWidget(lbl, row, col + 1)
            self.sliders.append(s)
            self.value_labels.append(lbl)
        self._block = False
        self.redraw()

    def auto_slice(self):
        n = self.n_spin.value()
        self.set_values(list(np.linspace(self.fmin, self.fmax, n)) if n > 1 else [(self.fmin + self.fmax) / 2])

    def apply_list(self):
        txt = self.list_edit.text().replace(";", " ").replace(",", " ")
        try:
            vals = [float(t) for t in txt.split()]
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Bad list", "Could not parse slice list as numbers (GHz).")
            return
        if not vals:
            return
        vals = vals[:MAX_SLICES]
        self.n_spin.blockSignals(True)
        self.n_spin.setValue(len(vals))
        self.n_spin.blockSignals(False)
        self.set_values(vals)

    def redraw(self):
        if self._block:
            return
        vals = self.values()
        for lbl, v in zip(self.value_labels, vals):
            lbl.setText(f"{v:.3f} GHz")
        # keep the text box in sync so it can be copied elsewhere
        self.list_edit.setText(", ".join(f"{v:.4g}" for v in vals))
        colors = cm.magma(np.linspace(0.1, 0.92, len(vals)))
        for d, p in zip(self.ds, self.panels):
            p.fig.clear()
            p.ax = p.fig.add_subplot(111)
            for v, c in zip(vals, colors):
                n = d.nearest(v)
                p.ax.plot(d.vna_ghz[n], d.gain[n], color=c, label=f"$f_p$ = {d.pump[n]:.4g} GHz")
            p.ax.grid(True)
            p.ax.set_xlabel("Frequency (GHz)")
            p.ax.set_ylabel("Gain (dB)")
            p.ax.set_title(d.label)
            p.ax.legend(fontsize=8)
            if d.xmax is not None:
                p.ax.set_xlim(p.ax.get_xlim()[0], d.xmax)
        fit_and_lock(self.ylock, self.panels)


class CompareTab(QtWidgets.QWidget):
    def __init__(self, datasets):
        super().__init__()
        self.ds = datasets
        self.fmin = min(d.pump.min() for d in datasets)
        self.fmax = max(d.pump.max() for d in datasets)
        self.step = pump_step(datasets)
        self.nsteps = max(1, int(round((self.fmax - self.fmin) / self.step)))

        self.panel = PlotPanel("compare_slice")
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, self.nsteps)
        self.slider.setValue(self.nsteps // 2)
        self.slider.valueChanged.connect(self.redraw)
        self.label = QtWidgets.QLabel()
        self.label.setMinimumWidth(110)

        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Pump freq:"))
        bar.addWidget(self.slider, 1)
        bar.addWidget(self.label)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.panel, 1)
        self.redraw()

    def redraw(self):
        fp = self.fmin + self.slider.value() * self.step
        self.label.setText(f"{fp:.3f} GHz")
        p = self.panel
        p.name = f"compare_fp_{fp:.3f}GHz"
        p.fig.clear()
        p.ax = p.fig.add_subplot(111)
        colors = cm.tab10(np.arange(len(self.ds)))
        for d, c in zip(self.ds, colors):
            n = d.nearest(fp)
            p.ax.plot(d.vna_ghz[n], d.gain[n], color=c, label=f"{d.label} ({d.pump[n]:.4g} GHz)")
        p.ax.grid(True)
        p.ax.set_xlabel("Frequency (GHz)")
        p.ax.set_ylabel("Gain (dB)")
        p.ax.set_title(f"$f_p$ ≈ {fp:.3f} GHz")
        p.ax.legend(fontsize=8)
        xm = [d.xmax for d in self.ds if d.xmax is not None]
        if xm:
            p.ax.set_xlim(p.ax.get_xlim()[0], max(xm))
        p.canvas.draw_idle()


def pump_step(datasets):
    diffs = [np.diff(d.pump) for d in datasets if len(d.pump) > 1]
    diffs = np.concatenate(diffs) if diffs else np.array([])
    diffs = diffs[diffs > 1e-9]
    return float(diffs.min()) if diffs.size else 1.0


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, datasets):
        super().__init__()
        self.setWindowTitle("Pump-frequency waterfall comparison")
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(ImageTab(datasets), "Images")
        self.tabs.addTab(SliceTab(datasets), "Slices")
        self.tabs.addTab(CompareTab(datasets), "Compare at one f_p")
        self.setCentralWidget(self.tabs)
        self.resize(1300, 850)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_files', nargs='+', help="1 to 4 HDF5 data files")
    ap.add_argument('--labels', nargs='+', help="Display names, one per file (default: file names)")
    ap.add_argument('--smooth', action='store_true', help="Apply 5-point moving average along frequency.")
    ap.add_argument('--xmax', type=float, help="Trim x axis / color scale to this VNA frequency (GHz).")
    ap.add_argument('--lower-mask', type=float, help="Set gain values below this to NaN.")
    ap.add_argument('--upper-mask', type=float, help="Set gain values above this to NaN.")
    ap.add_argument('--add', nargs=2, type=int, metavar=('I', 'J'),
                    help="Append a synthesized dataset whose gain (dB) is the sum of data files I and J "
                         "(1-based positions in the file list), to compare against a measured sum.")
    args = ap.parse_args()

    if not 1 <= len(args.data_files) <= MAX_FILES:
        ap.error(f"Provide between 1 and {MAX_FILES} data files.")
    if args.labels and len(args.labels) != len(args.data_files):
        ap.error("--labels must have one entry per data file.")

    labels = args.labels or [None] * len(args.data_files)
    datasets = [Dataset(f, l, args.smooth, args.xmax, args.lower_mask, args.upper_mask) for f, l in zip(args.data_files, labels)]

    if args.add:
        i, j = args.add
        n = len(datasets)
        if not (1 <= i <= n and 1 <= j <= n) or i == j:
            ap.error(f"--add needs two different file positions between 1 and {n}.")
        datasets.append(sum_datasets(datasets[i - 1], datasets[j - 1]))

    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow(datasets)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
