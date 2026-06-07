from src.general_functions import Filters
import numpy as np
from scipy.signal import find_peaks
from sklearn.decomposition import PCA
from scipy.fft import rfft, rfftfreq



class DetectPhases():
    
    def __init__(self, fs = 50, nyquist_factor = 0.5,
                 axis_bouts = 1, cutoff_bouts = 0.1, order_bouts = 2, TH_bouts_weight = 0.3,
                 axis_laps_turns = 0, TH_laps_weight = 3.0, THlap = 0, peak_distance_lap = 2.0, window_turn = 2.0,
                 axis_backstroke = 0, axis_pguw = 1, cutoff_pguw = 3.0, order_pguw = 4, TH_push_weight = 2.0,
                 axis_swim = 1, window_swim_after_uw = 10.0, window_before_peak=0.5, peak_distance_swim = 0.3, peak_height_swim = 20.0):
        # axis: 0 = X | 1 = Y | 2 = Z
        
        self.fs = fs
        self.nyquist_factor = nyquist_factor
        
        ### BOUTS PARAMETERS
        self.axis_bouts         = axis_bouts
        self.cutoff_bouts       = cutoff_bouts
        self.order_bouts        = order_bouts
        self.TH_bouts_weight    = TH_bouts_weight
        
        ### LAPS AND TURNS PARAMETERS
        self.axis_laps_turns    = axis_laps_turns
        self.TH_laps_weight     = TH_laps_weight
        self.THlap              = THlap ## not to use weight
        self.peak_distance_lap  = peak_distance_lap
        self.window_turn        = window_turn
        
        ### PUSH, GLIDE AND UW PARAMETERS
        self.axis_backstroke    = axis_backstroke
        self.axis_pguw          = axis_pguw
        self.cutoff_pguw        = cutoff_pguw
        self.order_pguw         = order_pguw
        self.TH_push_weight     = TH_push_weight
        
        ### UW (underwater) ONSET BY GYRO
        self.kick_axis_uw   = 2      # GyrZ: eje dominante de las patadas underwater
        self.uw_gyro_k      = 4.0    # nº de desviaciones sobre el reposo
        self.uw_env_win     = 0.3    # ventana (s) de la envolvente
        self.uw_rest_win    = 0.5    # ventana (s) de reposo tras glide para la línea base
        
        ### SWIM PARAMETERS
        self.axis_swim              = axis_swim
        self.window_swim_after_uw   = window_swim_after_uw
        self.window_before_peak     = window_before_peak
        self.peak_distance_swim     = peak_distance_swim
        self.peak_height_swim       = peak_height_swim
        
        
        self.output = {
            "bout_starts":  [],
            "bout_ends":    [],
            "lap_starts":   [],
            "turn_starts":  [],
            "push_starts":  [],
            "glide_starts": [],
            "uw_starts":    [],
            "swim_starts":  [],
        }
            
    def run(self, acc, gyr):
        
        bouts_start, bouts_end = self.bout_detection(acc[:, self.axis_bouts])
        self.output["bout_starts"] = bouts_start
        self.output["bout_ends"]   = bouts_end
        print(f"bouts_start: {bouts_start}, bouts_end: {bouts_end}")
        
        for bout_start, bout_end in zip(bouts_start, bouts_end):
            acc_seg = acc[:,self.axis_laps_turns][bout_start : bout_end]
            
            lap_start, turn_start = self.lap_turn_detection(acc_seg, bout_start)
            
            self.output["lap_starts"].extend(lap_start)
            self.output["turn_starts"].extend(turn_start)
            print(f"lap_start: {lap_start}, turn_start: {turn_start}")
            
        lap_starts_sorted = sorted(self.output["lap_starts"])
        all_ends = sorted(self.output["turn_starts"] + self.output["bout_ends"])
        print(f"lap_start_sorted: {lap_starts_sorted}")
        print(f"all_ends: {all_ends}")
        
        for lap_start in lap_starts_sorted:
            lap_ends = [end for end in all_ends if end > lap_start]
            lap_end = int(lap_ends[0]) if lap_ends else len(acc) - 1
            
            acc_backstroke = acc[:,self.axis_backstroke][lap_start : lap_end]
            acc_pguw = acc[:,self.axis_pguw][lap_start : lap_end]
            
            push_start, glide_start, uw_start = self.pguw_detection(acc_backstroke, acc_pguw, lap_start)
        
            
            #self.output["push_starts"].append(push_start)
            #self.output["glide_starts"].append(glide_start)
            #self.output["uw_starts"].append(uw_start)
            #print(f"push: {push_start}, glide: {glide_start}, uw: {uw_start}")
            
            push_start, glide_start, uw_start = self.pguw_detection(acc_backstroke, acc_pguw, lap_start)
            # Recalcular uw_start por el arranque de la oscilación del giroscopio.
            ends_for_lap = [e for e in all_ends if e > lap_start]
            lap_end_uw = int(ends_for_lap[0]) if ends_for_lap else len(gyr) - 1
            if glide_start is not None:
                uw_gyro = self.uw_onset_by_gyro(gyr, glide_start, lap_end_uw)
                if uw_gyro is not None:
                    uw_start = uw_gyro
            self.output["push_starts"].append(push_start)
            self.output["glide_starts"].append(glide_start)
            self.output["uw_starts"].append(uw_start)
            print(f"push: {push_start}, glide: {glide_start}, uw: {uw_start}")
        
        for i, uw_g in enumerate(self.output["uw_starts"]):
            if uw_g is None:
                start  = self.output["glide_starts"][i]
            else:
                start = uw_g
            
            lap_start = lap_starts_sorted[i]
            lap_ends = [end for end in all_ends if end > lap_start]
            lap_end  = int(lap_ends[0]) if lap_ends else len(gyr) - 1
            window_swim = min(int(self.window_swim_after_uw * self.fs), 
                              lap_end - start)
            if window_swim <= 0:
                self.output["swim_starts"].append(None)
                continue
            
            gyr_norm_seg = np.linalg.norm(gyr[start : start + window_swim], axis=1)
            gyr_axis = gyr[:, self.axis_swim]
            gyr_seg = np.array(gyr_axis[start : start + window_swim])

            swim_start = self.swim_detection(gyr_norm_seg, gyr_seg, start)
            
            self.output["swim_starts"].append(swim_start)
            print(f"swim_start: {swim_start}")
            
        return self.output       
        
    def bout_detection(self, signal):
        
        filtered_signal = Filters.filter_butterworth(
            signal              = signal,
            fs                  = self.fs,
            cuttoff_frequency   = self.cutoff_bouts,
            filter_order        = self.order_bouts,
            nyquist_factor      = self.nyquist_factor,
            filter_type         = "low"
        )
        
        derivative = np.gradient(filtered_signal)
        
        TH = self.TH_bouts_weight * np.max(np.abs(derivative))
        pos_peaks, _ = find_peaks(derivative, height = TH)
        neg_peaks, _ = find_peaks(-derivative, height = TH)
        
        bout_starts, bout_ends = [], []
        for s in pos_peaks:
            ends = neg_peaks[neg_peaks > s]
            bout_starts.append(int(s))
            bout_ends.append(int(ends[0]) if len(ends) else len(derivative) - 1)
        
        if len(pos_peaks) and len(neg_peaks) and pos_peaks[0] > neg_peaks[0]:
            bout_starts.append(0)
            bout_ends.append(int(neg_peaks[0]))
        
        return bout_starts, bout_ends
             
    def lap_turn_detection(self, signal, start):
        lap_start_list = []
        turn_start_list = []
        
        TH = (np.mean(np.abs(signal)) + self.TH_laps_weight * np.std(signal)
              if self.THlap == 0 else self.THlap)
        
        peaks, _ = find_peaks(
            np.abs(signal), height = TH, distance = int(self.fs * self.peak_distance_lap)
        )
        
        lap_start_list.append(int(start))
        for peak in peaks:
            lap_start = int(start + peak)
            lap_start_list.append(lap_start)
            
            where_start_turn_segment = max(start,
                                           lap_start - int(self.window_turn * self.fs))
            turn_segment = signal[where_start_turn_segment - start : peak]
            if len(turn_segment) < 3:
                turn_start_list.append(int(lap_start))
                continue
            derivative = np.diff(turn_segment)
            local_mins = np.where((derivative[:-1] < 0) &
                                  (derivative[1:] >= 0))[0] + 1
            trough_local = int(local_mins[-1]) if len(local_mins) else int(np.argmin(turn_segment))
            trough_global = (where_start_turn_segment - start) + trough_local
            
            turn_start = int(start + trough_global)
            turn_start_list.append(turn_start)
        
        return lap_start_list, turn_start_list
            
    def pguw_detection(self, backstroke_signal, pguw_signal, start):
        
        mean_acc_bksk = np.mean(backstroke_signal)
        pguw_signal_filtered = Filters.filter_butterworth(
            signal = pguw_signal,
            fs = self.fs,
            cuttoff_frequency = self.cutoff_pguw,
            filter_order = self.order_pguw,
            nyquist_factor = self.nyquist_factor,
            filter_type = "low"
            )
        derivative = np.gradient(pguw_signal_filtered)
        second_derivative = np.gradient(derivative)
        
        if mean_acc_bksk < 0: # Backstroke
            peak = int(np.argmax(pguw_signal_filtered))
            push_start  = int(start + peak)   if peak is not None else None
            glide_start = push_start
            uw_start = None
            return push_start, glide_start, uw_start
        
        TH = np.mean(np.abs(derivative)) + self.TH_push_weight * np.std(np.abs(derivative))
        candidates = np.where(derivative > TH)[0]
        if len(candidates) == 0:
            peak = int(np.argmax(pguw_signal_filtered))
            push_start  = int(start + peak)   if peak is not None else None
            glide_start = push_start
            uw_start = None
            return push_start, glide_start, uw_start
        
        deriv_max_idx = candidates[np.argmax(derivative[candidates])]
        sc_before  = np.where(np.diff(np.sign(second_derivative[:deriv_max_idx])))[0]
        push_start = int(sc_before[-1]) if len(sc_before) else int(deriv_max_idx)

        zeros_after = np.where(np.diff(np.sign(derivative[deriv_max_idx:])))[0]
        glide_start = (deriv_max_idx + int(zeros_after[0])
                   if len(zeros_after) else int(np.argmax(pguw_signal_filtered)))

        deriv_after = derivative[glide_start:]
        if len(deriv_after) == 0:
            push_start  = int(start + push_start)   if push_start is not None else None
            glide_start = int(start + glide_start)  if glide_start is not None else None
            uw_start = None
            return push_start, glide_start, uw_start
        
        deriv_min_idx  = glide_start + int(np.argmin(deriv_after))
        sc_after_glide = np.where(np.diff(np.sign(second_derivative[glide_start:])))[0]
        uw_start       = (glide_start + int(sc_after_glide[0])
                        if len(sc_after_glide) else int(deriv_min_idx))

        push_start  = int(start + push_start)   if push_start is not None else None
        glide_start = int(start + glide_start)  if glide_start is not None else None
        uw_start    = int(start + uw_start)     if uw_start is not None else None
        
        return push_start, glide_start, uw_start
        
    def uw_onset_by_gyro(self, gyr, glide_global, lap_end):
        """
        Inicio del underwater: primera muestra (desde glide_global hasta lap_end)
        donde la envolvente del giroscopio en kick_axis_uw supera el nivel de
        reposo del glide. La transición glide->UW está marcada por el arranque
        de la oscilación del giroscopio (en reposo ~0 durante el glide).
        Devuelve índice GLOBAL o None.
        """
        seg = np.abs(gyr[glide_global:lap_end, self.kick_axis_uw])
        if len(seg) == 0:
            return None
        w = max(1, int(self.uw_env_win * self.fs))
        env = np.convolve(seg, np.ones(w) / w, mode="same")
        rest_n = min(int(self.uw_rest_win * self.fs), len(env))
        base = np.median(env[:rest_n])
        sd   = np.std(env[:rest_n]) + 1e-6
        th   = base + self.uw_gyro_k * sd
        above = np.where(env > th)[0]
        return int(glide_global + above[0]) if len(above) else None    
        
        
    def swim_detection(self, signal_norm, signal, start):
        
        peaks_norm , _ = find_peaks(signal_norm, distance = int(self.fs * self.peak_distance_swim))
        
        if len(peaks_norm) < 3:
            return None
        
        derivative = np.diff(peaks_norm)
        if np.std(derivative) > 0.3 * np.mean(derivative):
            return None
        
        gyr_peaks, _ = find_peaks(np.abs(signal), height=self.peak_height_swim)
        peak_idx = int(gyr_peaks[0]) if len(gyr_peaks) else int(peaks_norm[0])
        
        seg_start = max(0, peak_idx - int(self.window_before_peak * self.fs))
        seg = signal[seg_start : peak_idx]
        if len(seg) == 0:
            swim_start = int(peak_idx + start)
            return swim_start if swim_start is not None else None
        trough = int(np.argmin(seg))
        swim_start = int(seg_start + trough + start)
        
        return swim_start if swim_start is not None else None
        
            
            
class StrokeFunctions():
    def __init__(self, fs = 50, 
                 gravity = 9.81,
                 axis_stroke = 0,
                 crawl_back_axis = 1, 
                 butt_breast_axis = 2,
                 peak_distance_stroke_weight = 0.5,
                 TH_stroke_weight = 0.16,
                 distance_peak_stroke_count = 0.5, 
                 prominence_weight_peak_stroke_counts = 0.2,
                 # --- Kick detection (UW) ---
                 kick_axis = 2,                      # GyrZ por defecto
                 kick_distance_weight = 0.2,         # distancia mínima entre picos (s)
                 kick_prominence_weight = 0.3):      # prominencia relativa a std del segmento
        
        self.fs = fs
        self.gravity = gravity
        
        self.axis_stroke        = axis_stroke       # X
        self.crawl_back_axis    = crawl_back_axis   # Y
        self.butt_breast_axis   = butt_breast_axis  # Z
        
        self.peak_distance_stroke_weight    = peak_distance_stroke_weight
        self.TH_stroke_weight               = TH_stroke_weight
        
        self.distance_peak_weight   = distance_peak_stroke_count
        self.prominence_weight      = prominence_weight_peak_stroke_counts

        # Kicks
        self.kick_axis              = kick_axis
        self.kick_distance_weight   = kick_distance_weight
        self.kick_prominence_weight = kick_prominence_weight
        
        
    def run(self, acc, gyr, start, end):
        
        acc_segment = acc[:,self.axis_stroke][start : end]
        
        self.peaks, _ = find_peaks(acc_segment, 
                              distance = int(self.fs * self.peak_distance_stroke_weight))
        
        if len(self.peaks) < 3:
            return None
        
        mid_point = len(acc_segment) // 2
        center_peak_idx =np.argmin(np.abs(self.peaks - mid_point))
        center_peak_idx = np.clip(center_peak_idx, 1, len(self.peaks)-2)
        
        p1 = self.peaks[center_peak_idx - 1]
        p2 = self.peaks[center_peak_idx + 1]
        
        self.start_cycle = start + p1
        self.end_cycle = start + p2
        
        acc_cycle = acc[:,self.axis_stroke][self.start_cycle : self.end_cycle]
        gyr_cycle = gyr[self.start_cycle : self.end_cycle]
        
        ### PCA
        self.pca = PCA(n_components = 3)
        self.pca.fit(gyr_cycle)
        dominant_axis = np.argmax(np.abs(self.pca.components_[0]))
        self.pca_variance = self.pca.explained_variance_ratio_
        ###
        
        if dominant_axis == self.crawl_back_axis:
            mean_acc = np.mean(acc_cycle)
            if mean_acc < 0:
                stroke = "backstroke"
            else:
                stroke = "front_crawl"
        
        elif dominant_axis == self.butt_breast_axis:
            ##FFT
            N = len(acc_segment)
            self.spectrum = np.abs(rfft(acc_segment))
            self.freqs = rfftfreq(N, 1/self.fs)
            idx = np.argmax(self.spectrum[1:]) + 1
            self.magnitude = self.spectrum[idx]
            self.magnitude_norm = self.magnitude / N
            ###
            
            if self.magnitude_norm > (self.TH_stroke_weight * self.gravity):
                stroke = "butterfly"
            else:
                stroke = "breastroke"
        
        else:
            stroke = "front_crawl"
            
        return stroke
    
    def stroke_count(self, gyr, start, end, stroke):
        # gyr
        # start = swim_start
        # end = swim_end = bout_end or turn_start
        
        if start is None or end is None:
            return 0, 0.0
        
        #gyr_segment = len(gyr[:,self.axis_stroke]) # gyrX (al voltant de l'eix X)
        #end = min(end, gyr_segment)
        
        if stroke in ['front_crawl', 'backstroke']:
            signal_axis = gyr[:,self.crawl_back_axis] # gyrY
            #signal_axis = gyr[self.crawl_back_axis] # gyrY
        elif stroke in ['butterfly', 'breastroke']:
            signal_axis = gyr[:,self.butt_breast_axis]
            #signal_axis = gyr[self.butt_breast_axis]
            
        segment = signal_axis[start : end]
        
        if len(segment) == 0:
            return 0, 0.0

        peaks, _ = find_peaks(
            segment,
            #np.abs(segment),
            distance = int(self.distance_peak_weight * self.fs),
            prominence = np.std(segment) * self.prominence_weight
        )
        
        n_strokes = len(peaks)
        
        swim_duration = (end - start) / self.fs
        
        stroke_rate = (n_strokes / swim_duration) if swim_duration > 0 else 0.0
        
        return n_strokes, stroke_rate

    def kick_count(self, gyr, uw_start, uw_end):
        """
        Cuenta patadas (de delfín o crol) y kick rate en la fase UW.

        Las patadas subacuáticas generan oscilaciones rítmicas de la pelvis
        en el plano sagital (cabeceo del tronco), visibles en el eje
        lateral del giroscopio (GyrX o GyrZ según convención del sensor)
        a 1.5–6 Hz.

        Implementación robusta:
          · Se trabaja sobre la señal con signo (no |.|) para no duplicar
            picos de la misma oscilación.
          · Se buscan picos POSITIVOS y picos NEGATIVOS por separado y se
            devuelve el recuento del lado que tenga más (esto hace que el
            resultado no dependa del signo/convención del eje).
          · La prominencia se define como max(std·peso, umbral_absoluto)
            para que no degenere cuando la señal es plana.

        Parameters
        ----------
        gyr      : (N,3) giroscopio filtrado (deg/s)
        uw_start : índice global de inicio UW
        uw_end   : índice global de fin UW (= swim_start o lap_end)

        Returns
        -------
        n_kicks   : int
        kick_rate : float (kicks/s)
        """
        if uw_start is None or uw_end is None or uw_end <= uw_start:
            return 0, 0.0

        segment = gyr[uw_start:uw_end, self.kick_axis]
        if len(segment) < int(self.fs * 0.5):   # mínimo 0.5 s
            return 0, 0.0

        # Quitar offset (la pelvis puede tener sesgo constante en UW)
        segment = segment - np.mean(segment)

        min_distance = max(1, int(self.kick_distance_weight * self.fs))

        # Prominencia: relativa a la std, con suelo absoluto para evitar
        # que la prominencia sea ~0 cuando la señal es muy plana.
        std_seg    = float(np.std(segment))
        prom_rel   = std_seg * self.kick_prominence_weight
        prom_abs   = 10.0   # deg/s — umbral mínimo razonable para patada
        prominence = max(prom_rel, prom_abs)

        # Picos positivos y negativos por separado
        peaks_pos, _ = find_peaks(
            segment,  distance=min_distance, prominence=prominence
        )
        peaks_neg, _ = find_peaks(
            -segment, distance=min_distance, prominence=prominence
        )

        # Nos quedamos con el lado con más picos: representa una fase
        # completa del ciclo (evita duplicar patadas). Si los dos lados
        # son similares, tomamos el máximo de todas formas.
        n_kicks = max(len(peaks_pos), len(peaks_neg))

        uw_duration = (uw_end - uw_start) / self.fs
        kick_rate   = (n_kicks / uw_duration) if uw_duration > 0 else 0.0
        return int(n_kicks), float(kick_rate)