from collections import deque
import numpy as np
from scipy.signal import butter, find_peaks, savgol_filter, filtfilt

try:
    from BaselineRemoval import BaselineRemoval
    _HAS_BASELINE = True
except ImportError:
    _HAS_BASELINE = False


class ECGRealTime():
    """
    Processat per blocs: les mostres s'acumulen al buffer i el pipeline
    (HP + LP + savgol + peak detection) s'executa UN cop per tick sobre
    tot el buffer amb filtfilt (zero-phase). Això evita problemes d'estat
    persistent amb mostres irregulars.
    """

    def __init__(
        self,
        fs                      : float = 100,
        window_seconds          : float = 5,
        highpass_cutoff         : float = 0.5,
        lowpass_cutoff          : float = 40.0,
        butter_order            : int   = 2,
        savgol_window           : int   = 5,
        savgol_poly             : int   = 3,
        use_imodpoly            : bool  = False,
        baseline_poly           : int   = 3,
        min_peak_distance_sec   : float = 0.3,
        min_bpm                 : float = 30.0,
        max_bpm                 : float = 220.0,
        invert_signal           : bool  = False,
        log_path                : str   = None,
    ):
        self.fs = fs
        self.window_samples = int(window_seconds * fs)
        self.buffer     = deque(maxlen=self.window_samples)
        self.timestamps = deque(maxlen=self.window_samples)

        nyquist = 0.5 * self.fs

        self.use_imodpoly  = bool(use_imodpoly) and _HAS_BASELINE
        self.baseline_poly = baseline_poly
        self.invert_signal = bool(invert_signal)

        if savgol_window % 2 == 0:
            savgol_window += 1
        self.savgol_window = savgol_window
        self.savgol_poly   = min(savgol_poly, savgol_window - 1)

        hp = max(highpass_cutoff / nyquist, 1e-4)
        self.b_hp, self.a_hp = butter(butter_order, hp, btype='high')
        lp = min(lowpass_cutoff / nyquist, 0.99)
        self.b_lp, self.a_lp = butter(butter_order, lp, btype='low')

        self.peak_distance_samples = int(min_peak_distance_sec * fs)
        self.min_rr = 60.0 / max_bpm
        self.max_rr = 60.0 / min_bpm

        # min samples perquè filtfilt funcioni (3 * max(len(a), len(b)))
        self._min_samples_filt = 3 * max(len(self.a_hp), len(self.b_hp),
                                         len(self.a_lp), len(self.b_lp))

        self.peaks              = np.array([], dtype=int)
        self.bpm                = 0.0
        self.rmssd              = 0.0
        self.peak_height        = 0.0
        self.last_filtered_array = np.array([])

        # log
        self._log_file = None
        if log_path is not None:
            self._log_file = open(log_path, "w")
            self._log_file.write("timestamp,raw,filtered\n")

    def append_samples(self, samples, timestamps):
        """Afegeix mostres al buffer SENSE processar. Ràpid."""
        sign = -1.0 if self.invert_signal else 1.0
        for s, ts in zip(samples, timestamps):
            self.buffer.append(sign * float(s))
            self.timestamps.append(float(ts))

    def process(self):
        """Processa tot el buffer un cop. Retorna (ecg_f, bpm, rmssd, peaks)."""
        if len(self.buffer) < self._min_samples_filt:
            return self.last_filtered_array, self.bpm, self.rmssd, self.peaks

        x = np.asarray(self.buffer, dtype=np.float64)
        t_arr = np.asarray(self.timestamps, dtype=np.float64)

        # 1+3) Butterworth HP + LP amb filtfilt (zero-phase, sense transitoris)
        ecg_f = filtfilt(self.b_hp, self.a_hp, x)
        ecg_f = filtfilt(self.b_lp, self.a_lp, ecg_f)

        # 2) Savgol
        if len(ecg_f) >= self.savgol_window:
            ecg_f = savgol_filter(ecg_f, self.savgol_window, self.savgol_poly)

        # IModPoly opcional
        if self.use_imodpoly and len(ecg_f) > 20:
            try:
                ecg_f = np.asarray(
                    BaselineRemoval(ecg_f).IModPoly(self.baseline_poly),
                    dtype=float,
                )
            except Exception:
                pass

        self.last_filtered_array = ecg_f

        # log — només la mostra més nova
        if self._log_file is not None and len(ecg_f) > 0:
            self._log_file.write(
                f"{t_arr[-1]},{x[-1]},{ecg_f[-1]}\n"
            )

        # 4) Peak detection
        if len(ecg_f) < int(3 * self.fs):
            return ecg_f, self.bpm, self.rmssd, self.peaks

        tail = ecg_f[-int(min(5 * self.fs, len(ecg_f))):]
        self.peak_height = float(np.mean(tail) + 1.0 * np.std(tail))

        peaks, _ = find_peaks(
            ecg_f,
            height=self.peak_height,
            distance=self.peak_distance_samples,
        )
        self.peaks = peaks

        if len(peaks) >= 3:
            peak_times = t_arr[peaks]
            rr = np.diff(peak_times)
            rr = rr[(rr >= self.min_rr) & (rr <= self.max_rr)]
            if len(rr) >= 2:
                self.bpm   = float(60.0 / np.mean(rr))
                self.rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2)))

        return ecg_f, self.bpm, self.rmssd, self.peaks

    def close_log(self):
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None