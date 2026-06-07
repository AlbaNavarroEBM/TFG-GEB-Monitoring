import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui
import numpy as np
import pylsl
from src.ECG_filters import ECGRealTime


class VisualizationInPyQT():
    """
    Visualitza en temps real:
      - Senyal raw (blau)
      - Senyal filtrada (verda)
      - Picos R detectats (vermells)
      - BPM i RMSSD com a text al plot i a la terminal
    """

    def __init__(
        self,
        channels              : list,
        window_title          : str   = "BITalino",
        fs                    : float = 100,
        window_seconds        : float = 5,
        highpass_cutoff       : float = 0.5,
        lowpass_cutoff        : float = 40.0,
        butter_order          : int   = 2,
        savgol_window         : int   = 5,
        savgol_poly           : int   = 3,
        use_imodpoly          : bool  = False,
        baseline_poly         : int   = 3,
        min_peak_distance_sec : float = 0.3,
        min_bpm               : float = 30.0,
        max_bpm               : float = 220.0,
        invert_signal         : bool  = False,
        print_interval_sec    : float = 1.0,
        log_path              : str   = None,
    ):
        self.channels     = channels
        self.window_title = window_title

        self.ecg_processor = ECGRealTime(
            fs=fs,
            window_seconds=window_seconds,
            highpass_cutoff=highpass_cutoff,
            lowpass_cutoff=lowpass_cutoff,
            butter_order=butter_order,
            savgol_window=savgol_window,
            savgol_poly=savgol_poly,
            use_imodpoly=use_imodpoly,
            baseline_poly=baseline_poly,
            min_peak_distance_sec=min_peak_distance_sec,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            invert_signal=invert_signal,
            log_path=log_path,
        )

        # diccionaris d'objectes per canal
        self.plots          = {}
        self.curves_raw     = {}
        self.curves_filt    = {}
        self.scatters_peaks = {}
        self.text_items     = {}

        # comptador de mostres ja enviades al processador (per canal)
        self._last_idx = {ch: 0 for ch in self.channels}

        # control del ritme dels prints a terminal
        self._print_interval = print_interval_sec
        self._last_print     = 0.0

        self.create_window()

    # ─────────────────────────────────────────────────────────────────────
    def create_window(self):
        """Crea una finestra PyQtGraph per canal amb dues corbes + scatter."""
        for ch in self.channels:
            pw  = pg.plot(title=f"{self.window_title} - Canal {ch}")
            plt = pw.getPlotItem()

            plt.enableAutoRange(x=False, y=True)
            plt.setLabel("left", "Amplitud")
            plt.setLabel("bottom", "Tiempo", units="s")
            plt.addLegend(offset=(10, 10))

            curve_raw = pg.PlotCurveItem(
                pen=pg.mkPen(color=(100, 100, 255), width=1),
                name="Raw",
                autoDownsample=True,
            )
            curve_filt = pg.PlotCurveItem(
                pen=pg.mkPen(color=(0, 200, 0), width=2),
                name="Filtered",
                autoDownsample=True,
            )
            plt.addItem(curve_raw)
            plt.addItem(curve_filt)

            scatter = pg.ScatterPlotItem(
                size=10,
                brush=pg.mkBrush(255, 0, 0),
                pen=None,
                name="R peaks",
            )
            plt.addItem(scatter)

            text = pg.TextItem("", anchor=(0, 0), color=(255, 255, 255))
            plt.addItem(text)

            self.plots[ch]          = plt
            self.curves_raw[ch]     = curve_raw
            self.curves_filt[ch]    = curve_filt
            self.scatters_peaks[ch] = scatter
            self.text_items[ch]     = text

    # ─────────────────────────────────────────────────────────────────────
    def update_plot(self, sensor):
        """
        Es crida cada `update_interval` ms des de main.py.
        - Apila les mostres noves al buffer del processador (ràpid).
        - Executa el pipeline UN cop per tick.
        - Actualitza les corbes i el scatter.
        """
        t = pylsl.local_clock()

        for ch in self.channels:
            if ch not in sensor.ydata or len(sensor.ydata[ch]) == 0:
                continue

            ydata = sensor.ydata[ch]
            xdata = sensor.xdata[ch]
            n_total = len(ydata)

            # quantes mostres noves hi ha hagut des de l'última crida?
            # NOTA: sensor.ydata és un buffer rodant (descarta mostres velles
            # quan superen plot_duration), així que n_total pot disminuir.
            # En aquest cas reiniciem el comptador.
            if n_total < self._last_idx[ch]:
                self._last_idx[ch] = 0
            n_new = n_total - self._last_idx[ch]

            if n_new > 0:
                new_y = ydata[-n_new:]
                new_x = xdata[-n_new:]
                # apila al processador (no processa res encara)
                self.ecg_processor.append_samples(new_y, new_x)
                self._last_idx[ch] = n_total

            # processa tot el buffer del filtre un sol cop
            ecg_f, bpm, rmssd, peaks = self.ecg_processor.process()

            sensor.last_bpm[ch]   = bpm
            sensor.last_rmssd[ch] = rmssd

            # --- corba raw ---
            self.curves_raw[ch].setData(xdata, ydata)

            # --- corba filtrada + picos ---
            tarr = np.asarray(self.ecg_processor.timestamps)
            if len(ecg_f) == len(tarr) and len(ecg_f) > 0:
                # Actualitzem yfilt per si Unity necessita la senyal filtrada
                sensor.yfilt[ch] = (np.interp(xdata, tarr, ecg_f).astype(np.float32)
                                    if len(xdata) > 0 else ecg_f.astype(np.float32))
                self.curves_filt[ch].setData(tarr, ecg_f)

                if len(peaks) > 0:
                    self.scatters_peaks[ch].setData(tarr[peaks], ecg_f[peaks])
                else:
                    self.scatters_peaks[ch].setData([], [])
            else:
                sensor.yfilt[ch] = np.array([], dtype=np.float32)
                self.curves_filt[ch].setData([], [])
                self.scatters_peaks[ch].setData([], [])

            # --- eix X i text ---
            self.plots[ch].setXRange(t - sensor.plot_duration, t)

            ymax = float(np.max(ydata))
            self.text_items[ch].setPos(t - sensor.plot_duration + 0.1, ymax * 0.8)
            self.text_items[ch].setText(
                f"BPM: {bpm:.1f}\nRMSSD: {rmssd*1000:.1f} ms"
            )

        # --- print a terminal (un cop per segon) ---
        if (t - self._last_print) >= self._print_interval:
            self._last_print = t
            parts = [
                f"ch{ch}: BPM={sensor.last_bpm[ch]:6.1f}  "
                f"RMSSD={sensor.last_rmssd[ch]*1000:6.1f} ms"
                for ch in self.channels
            ]
            print(" | ".join(parts))