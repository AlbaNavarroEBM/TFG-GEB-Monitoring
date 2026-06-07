import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from src.general_functions import Filters

# ahrs es opcional
try:
    from ahrs.filters import Madgwick
    from ahrs.common.orientation import q2R
    _AHRS_AVAILABLE = True
except ImportError:
    _AHRS_AVAILABLE = False


class ComputeMetrics():
    """
    Cálculo de métricas a 3 niveles:

      1) BAJO NIVEL (por segmento de señal):
         - Orientación (Madgwick) → quaternions + Euler
         - Aceleración dinámica (global frame, sin gravedad)
         - Velocidad y desplazamiento con ZUPT por lap
         - Estadísticas de velocidad / pitch / roll sobre un segmento

      2) AGREGACIÓN POR LAP / BOUT / SESIÓN:
         - lap_summary(lap_result, pool_length_m)
         - bout_summary(bout_result, pool_length_m)
         - session_summary(list_of_bouts, pool_length_m)

      Todas las métricas agregadas se devuelven como diccionarios planos,
      fáciles de imprimir, exportar a CSV o pasar a la UI.
    """

    def __init__(
        self,
        fs                    : float = 50.0,
        nyquist_factor        : float = 0.5,
        forward_swim_axis     : int   = 1,
        g_vector                      = (9.81, 0.0, 0.0),
        cutoff_velocity_pre   : float = 5.0,
        order_velocity_pre    : int   = 4,
        correct_drift         : bool  = True,
        cutoff_velocity_drift : float = 0.05,
        order_velocity_drift  : int   = 2,
    ):
        self.fs                   = fs
        self.nyquist_factor       = nyquist_factor
        self.forward_swim_axis    = forward_swim_axis
        self.g_vector             = np.asarray(g_vector, dtype=float)

        self.cutoff_velocity_pre   = cutoff_velocity_pre
        self.order_velocity_pre    = order_velocity_pre
        self.correct_drift_bool    = correct_drift
        self.cutoff_velocity_drift = cutoff_velocity_drift
        self.order_velocity_drift  = order_velocity_drift

    # =========================================================================
    #  (1) ORIENTACIÓN Y ACELERACIÓN DINÁMICA
    # =========================================================================

    def compute_orientation_madgwick(self, acc_seg, gyr_seg):
        """
        Orientación con Madgwick sobre un segmento. Arranca en q=[1,0,0,0]
        para convergencia limpia en cada bout/lap.

        Returns
        -------
        orientation  : (M,4) quaternions [w,x,y,z]
        euler_angles : (M,3) [roll, pitch, yaw] en grados
        """
        if not _AHRS_AVAILABLE:
            raise ImportError("Instala 'ahrs' para usar compute_orientation_madgwick")

        gyr_rad  = np.deg2rad(gyr_seg)
        madgwick = Madgwick(frequency=self.fs)
        M = acc_seg.shape[0]
        orientation  = np.zeros((M, 4), dtype=float)
        euler_angles = np.zeros((M, 3), dtype=float)
        q = np.array([1.0, 0.0, 0.0, 0.0])
        for i in range(M):
            q = madgwick.updateIMU(q, gyr=gyr_rad[i], acc=acc_seg[i])
            orientation[i] = q
            r = Rotation.from_quat([q[1], q[2], q[3], q[0]])
            euler_angles[i] = r.as_euler('xyz', degrees=True)
        return orientation, euler_angles

    def compute_acc_dynamic_segment(self, acc_seg, gyr_seg):
        """
        Aceleración dinámica en frame global (sin gravedad) para un segmento.

        Returns
        -------
        acc_dynamic  : (M,3)
        orientation  : (M,4)
        euler_angles : (M,3) [roll, pitch, yaw] en grados
        """
        orientation, euler_angles = self.compute_orientation_madgwick(acc_seg, gyr_seg)
        M = acc_seg.shape[0]
        acc_global = np.zeros((M, 3), dtype=float)
        for i in range(M):
            R = q2R(orientation[i].astype(np.float64))
            acc_global[i] = R @ acc_seg[i]
        acc_dynamic = acc_global - self.g_vector
        return acc_dynamic, orientation, euler_angles

    # =========================================================================
    #  (2) VELOCIDAD Y DESPLAZAMIENTO CON ZUPT POR LAP
    # =========================================================================

    def compute_velocity_displacement_lap(
        self,
        acc_filt  : np.ndarray,
        gyr_filt  : np.ndarray,
        push_start: int,
        lap_end   : int,
    ):
        """
        Velocidad y desplazamiento para un lap (push_start → lap_end) con ZUPT:
          - v(0) = 0 al inicio del push
          - corrección lineal de drift forzando v(fin) ≈ 0
          - distancia = integral de |v|

        Returns
        -------
        vel          : (M,)   velocidad en m/s
        displ        : (M,)   desplazamiento acumulado en m
        acc_dyn_seg  : (M,3)  aceleración dinámica (debug)
        euler_seg    : (M,3)  euler angles [roll, pitch, yaw] en grados
        """
        if push_start is None or lap_end is None or lap_end <= push_start:
            return None, None, None, None

        acc_seg = acc_filt[push_start:lap_end].copy()
        gyr_seg = gyr_filt[push_start:lap_end].copy()
        M = acc_seg.shape[0]
        if M < int(self.fs * 2):
            return None, None, None, None

        acc_dyn_seg, _, euler_seg = self.compute_acc_dynamic_segment(acc_seg, gyr_seg)

        acc_fwd = acc_dyn_seg[:, self.forward_swim_axis].copy()
        acc_fwd_filt = Filters.filter_butterworth(
            signal=acc_fwd, fs=self.fs,
            cuttoff_frequency=self.cutoff_velocity_pre,
            filter_order=self.order_velocity_pre,
            nyquist_factor=self.nyquist_factor,
            filter_type="low",
        )

        vel_raw = cumulative_trapezoid(acc_fwd_filt, dx=1.0 / self.fs, initial=0.0)

        if self.correct_drift_bool:
            drift_slope = vel_raw[-1] / M
            correction  = drift_slope * np.arange(M)
            vel = vel_raw - correction
        else:
            vel = vel_raw

        displ = cumulative_trapezoid(np.abs(vel), dx=1.0 / self.fs, initial=0.0)

        return vel, displ, acc_dyn_seg, euler_seg

    # =========================================================================
    #  (3) ESTADÍSTICAS SOBRE SEGMENTOS (bajo nivel)
    # =========================================================================

    def velocity_stats(self, velocity, start, end):
        """Estadísticas de |v| sobre índices LOCALES del array `velocity`."""
        if start is None or end is None or end <= start:
            return None, None, None
        segment  = velocity[start:end]
        return (
            float(np.max(np.abs(segment))),
            float(np.mean(np.abs(segment))),
            float(len(segment) / self.fs),
        )

    def angle_stats(self, euler, axis, start, end):
        """
        Estadísticas angulares (media, máx, std) sobre un segmento.

        Parameters
        ----------
        euler : (M,3) [roll, pitch, yaw] en grados (frame global)
        axis  : 0 = roll, 1 = pitch, 2 = yaw
        start, end : índices LOCALES del array `euler`

        Returns
        -------
        dict con keys: mean, max (en valor absoluto), std
        """
        if euler is None or start is None or end is None or end <= start:
            return {"mean": None, "max": None, "std": None}
        seg = euler[start:end, axis]
        return {
            "mean": float(np.mean(seg)),
            "max" : float(np.max(np.abs(seg))),
            "std" : float(np.std(seg)),
        }

    def time_to_distance(self, displacement, start, end, target_distance):
        """Tiempo para alcanzar target_distance (índices LOCALES)."""
        if start is None or end is None or end <= start:
            return None
        segment = displacement[start:end]
        indices = np.where(segment >= target_distance)[0]
        return None if indices.size == 0 else float(indices[0] / self.fs)

    # =========================================================================
    #  (4) AGREGACIÓN POR LAP
    # =========================================================================

    def lap_summary(self, lap, pool_length_m: float = 25.0) -> dict:
        """
        Resumen de un LapResult.

        Parameters
        ----------
        lap           : LapResult (del pipeline)
        pool_length_m : longitud real de la piscina (para stroke length
                        y velocidad media fiables; sustituye a la distancia
                        integrada si se proporciona)

        Returns
        -------
        dict con:
          - lap_idx, bout_idx, stroke
          - duration_s                 (total del lap)
          - phase_duration_abs {name: s}
          - phase_duration_rel {name: %}
          - pitch {mean, max, std}     (sobre fase swim)
          - roll  {mean, max, std}     (sobre fase swim)
          - n_strokes
          - stroke_rate   (str/s)
          - stroke_length (m/stroke)
          - stroke_index  (m²/s)
          - velocity_mean (m/s)
        """
        out = {
            "lap_idx":  lap.lap_idx,
            "bout_idx": lap.bout_idx,
            "stroke":   lap.stroke,
        }

        # Duración total
        total_dur = sum(
            ph.duration_s for ph in lap.phases if ph.duration_s is not None
        )
        out["duration_s"] = total_dur if total_dur > 0 else None

        # Duración absoluta y relativa por fase
        abs_dur = {}
        rel_dur = {}
        for ph in lap.phases:
            abs_dur[ph.name] = ph.duration_s
            if ph.duration_s is not None and total_dur > 0:
                rel_dur[ph.name] = 100.0 * ph.duration_s / total_dur
            else:
                rel_dur[ph.name] = None
        out["phase_duration_abs"] = abs_dur
        out["phase_duration_rel"] = rel_dur

        # Pitch / Roll (ya calculados en la fase swim por el pipeline)
        swim_ph = next((p for p in lap.phases if p.name == "swim"), None)
        if swim_ph is not None:
            out["pitch"] = {
                "mean": swim_ph.pitch_mean,
                "max":  swim_ph.pitch_max,
                "std":  swim_ph.pitch_std,
            }
            out["roll"] = {
                "mean": swim_ph.roll_mean,
                "max":  swim_ph.roll_max,
                "std":  swim_ph.roll_std,
            }
        else:
            out["pitch"] = {"mean": None, "max": None, "std": None}
            out["roll"]  = {"mean": None, "max": None, "std": None}

        # Stroke metrics
        # La distancia de referencia es la de la piscina; si no se da,
        # usamos la integrada (menos fiable por drift).
        lap_distance = pool_length_m if pool_length_m else lap.distance_m
        out["n_strokes"]   = lap.n_strokes
        out["stroke_rate"] = lap.stroke_rate

        if lap_distance and lap.n_strokes and lap.n_strokes > 0:
            stroke_length = lap_distance / lap.n_strokes
        else:
            stroke_length = None
        out["stroke_length"] = stroke_length

        # Velocidad media del lap = distancia / duración
        if lap_distance and total_dur and total_dur > 0:
            v_mean = lap_distance / total_dur
        else:
            v_mean = None
        out["velocity_mean"] = v_mean

        # Stroke index = v_mean × stroke_length
        if v_mean is not None and stroke_length is not None:
            out["stroke_index"] = v_mean * stroke_length
        else:
            out["stroke_index"] = None

        # SWOLF (ya precomputado en el LapResult)
        out["swolf"] = getattr(lap, "swolf", None)

        return out

    # =========================================================================
    #  (5) AGREGACIÓN POR BOUT
    # =========================================================================

    def bout_summary(
        self,
        bout,
        pool_length_m: float = 25.0,
        turn_phase_name: str = "turn",
    ) -> dict:
        """
        Resumen de un BoutResult (agrega sus laps).

        Returns
        -------
        dict con:
          - bout_idx, n_laps
          - duration_s                     (total del bout)
          - duration_mean_per_lap
          - phase_duration_abs {name: s}   (suma en todo el bout)
          - phase_duration_mean {name: s}  (media por lap)
          - phase_duration_rel {name: %}   (sobre total del bout)
          - turn_duration  {min, max, mean}
          - n_strokes      (total)
          - stroke_rate    (media ponderada por tiempo de swim)
          - stroke_length  (distancia_total / n_strokes_total)
          - stroke_index   (v_media * stroke_length)
          - velocity_mean  (distancia_total / tiempo_swim_total)
        """
        lap_summaries = [self.lap_summary(lap, pool_length_m) for lap in bout.laps]

        out = {
            "bout_idx": bout.bout_idx,
            "n_laps":   len(lap_summaries),
            "lap_summaries": lap_summaries,
        }

        if not lap_summaries:
            return out

        # --- Duración total y media por lap ---
        lap_durs = [ls["duration_s"] for ls in lap_summaries if ls["duration_s"]]
        out["duration_s"]            = sum(lap_durs) if lap_durs else None
        out["duration_mean_per_lap"] = float(np.mean(lap_durs)) if lap_durs else None

        # --- Duración por fase: absoluta (suma), media por lap, relativa ---
        phase_names = set()
        for ls in lap_summaries:
            phase_names.update(ls["phase_duration_abs"].keys())

        abs_dur, mean_dur, rel_dur = {}, {}, {}
        for name in phase_names:
            vals = [
                ls["phase_duration_abs"][name]
                for ls in lap_summaries
                if ls["phase_duration_abs"].get(name) is not None
            ]
            if vals:
                abs_dur[name]  = sum(vals)
                mean_dur[name] = float(np.mean(vals))
            else:
                abs_dur[name] = None
                mean_dur[name] = None

        total_bout = out["duration_s"] or 0.0
        for name, v in abs_dur.items():
            rel_dur[name] = (100.0 * v / total_bout) if (v and total_bout) else None

        out["phase_duration_abs"]  = abs_dur
        out["phase_duration_mean"] = mean_dur
        out["phase_duration_rel"]  = rel_dur

        # --- Duración de turns ---
        turn_durs = [
            ls["phase_duration_abs"].get(turn_phase_name)
            for ls in lap_summaries
            if ls["phase_duration_abs"].get(turn_phase_name) is not None
        ]
        if turn_durs:
            out["turn_duration"] = {
                "min":  float(np.min(turn_durs)),
                "max":  float(np.max(turn_durs)),
                "mean": float(np.mean(turn_durs)),
            }
        else:
            out["turn_duration"] = {"min": None, "max": None, "mean": None}

        # --- Strokes agregados ---
        n_strokes_total = sum(ls["n_strokes"] or 0 for ls in lap_summaries)
        out["n_strokes"] = n_strokes_total

        # Distancia total (nº de laps × longitud de piscina)
        total_distance = pool_length_m * len(lap_summaries) if pool_length_m else None

        # Tiempo de swim (excluye turn): suma de duraciones de fase swim
        swim_time = abs_dur.get("swim") or 0.0

        # stroke_rate: media ponderada por duración de swim de cada lap
        w_num, w_den = 0.0, 0.0
        for ls in lap_summaries:
            sr = ls.get("stroke_rate")
            sw = (ls["phase_duration_abs"].get("swim")) or 0.0
            if sr is not None and sw > 0:
                w_num += sr * sw
                w_den += sw
        out["stroke_rate"] = (w_num / w_den) if w_den > 0 else None

        # stroke_length, stroke_index, velocity_mean (consistentes con el lap)
        if total_distance and n_strokes_total > 0:
            out["stroke_length"] = total_distance / n_strokes_total
        else:
            out["stroke_length"] = None

        if total_distance and total_bout > 0:
            out["velocity_mean"] = total_distance / total_bout
        else:
            out["velocity_mean"] = None

        if out["velocity_mean"] is not None and out["stroke_length"] is not None:
            out["stroke_index"] = out["velocity_mean"] * out["stroke_length"]
        else:
            out["stroke_index"] = None

        # SWOLF agregado del bout: media y mínimo (menor SWOLF = más eficiente)
        swolfs = [ls["swolf"] for ls in lap_summaries if ls.get("swolf") is not None]
        if swolfs:
            out["swolf"] = {
                "mean": float(np.mean(swolfs)),
                "min":  float(np.min(swolfs)),
                "max":  float(np.max(swolfs)),
            }
        else:
            out["swolf"] = {"mean": None, "min": None, "max": None}

        return out

    # =========================================================================
    #  (6) AGREGACIÓN POR SESIÓN (todos los bouts)
    # =========================================================================

    def session_summary(
        self,
        bouts,
        pool_length_m: float = 25.0,
        turn_phase_name: str = "turn",
    ) -> dict:
        """
        Resumen global de la sesión (todos los bouts).

        Returns
        -------
        dict con:
          - n_bouts, n_laps_total
          - phase_duration_abs  {name: s}
          - phase_duration_mean {name: s}   (media por lap)
          - phase_duration_rel  {name: %}
          - bout_duration  {mean, min}
          - lap_duration   {mean, min}
          - turn_duration  {mean, min}
          - n_strokes      (total)
          - stroke_rate    (media ponderada por tiempo de swim)
          - stroke_length  (distancia_total / n_strokes_total)
          - stroke_index
          - velocity_mean
        """
        bout_summaries = [
            self.bout_summary(b, pool_length_m, turn_phase_name) for b in bouts
        ]

        out = {
            "n_bouts":        len(bout_summaries),
            "n_laps_total":   sum(bs["n_laps"] for bs in bout_summaries),
            "bout_summaries": bout_summaries,
        }

        if not bout_summaries:
            return out

        # Recolectar todos los laps planos para estadísticas
        all_laps = []
        for bs in bout_summaries:
            all_laps.extend(bs["lap_summaries"])

        # --- Fases: suma total, media por lap, relativa ---
        phase_names = set()
        for ls in all_laps:
            phase_names.update(ls["phase_duration_abs"].keys())

        abs_dur, mean_dur, rel_dur = {}, {}, {}
        for name in phase_names:
            vals = [
                ls["phase_duration_abs"][name]
                for ls in all_laps
                if ls["phase_duration_abs"].get(name) is not None
            ]
            if vals:
                abs_dur[name]  = sum(vals)
                mean_dur[name] = float(np.mean(vals))
            else:
                abs_dur[name] = None
                mean_dur[name] = None

        total_session = sum(
            bs["duration_s"] for bs in bout_summaries if bs["duration_s"]
        )
        for name, v in abs_dur.items():
            rel_dur[name] = (100.0 * v / total_session) if (v and total_session) else None

        out["phase_duration_abs"]  = abs_dur
        out["phase_duration_mean"] = mean_dur
        out["phase_duration_rel"]  = rel_dur

        # --- Duración de bouts y laps ---
        bout_durs = [bs["duration_s"] for bs in bout_summaries if bs["duration_s"]]
        lap_durs  = [ls["duration_s"] for ls in all_laps         if ls["duration_s"]]
        turn_durs = [
            ls["phase_duration_abs"].get(turn_phase_name)
            for ls in all_laps
            if ls["phase_duration_abs"].get(turn_phase_name) is not None
        ]

        def _mm(vals):
            if not vals:
                return {"mean": None, "min": None}
            return {"mean": float(np.mean(vals)), "min": float(np.min(vals))}

        out["bout_duration"] = _mm(bout_durs)
        out["lap_duration"]  = _mm(lap_durs)
        out["turn_duration"] = _mm(turn_durs)

        # --- Strokes agregados ---
        n_strokes_total = sum(ls["n_strokes"] or 0 for ls in all_laps)
        out["n_strokes"] = n_strokes_total

        total_distance = pool_length_m * len(all_laps) if pool_length_m else None

        # stroke_rate: media ponderada por duración de swim
        w_num, w_den = 0.0, 0.0
        for ls in all_laps:
            sr = ls.get("stroke_rate")
            sw = (ls["phase_duration_abs"].get("swim")) or 0.0
            if sr is not None and sw > 0:
                w_num += sr * sw
                w_den += sw
        out["stroke_rate"] = (w_num / w_den) if w_den > 0 else None

        if total_distance and n_strokes_total > 0:
            out["stroke_length"] = total_distance / n_strokes_total
        else:
            out["stroke_length"] = None

        if total_distance and total_session > 0:
            out["velocity_mean"] = total_distance / total_session
        else:
            out["velocity_mean"] = None

        if out["velocity_mean"] is not None and out["stroke_length"] is not None:
            out["stroke_index"] = out["velocity_mean"] * out["stroke_length"]
        else:
            out["stroke_index"] = None

        # SWOLF global: media y mínimo sobre todos los laps de la sesión
        swolfs = [ls["swolf"] for ls in all_laps if ls.get("swolf") is not None]
        if swolfs:
            out["swolf"] = {
                "mean": float(np.mean(swolfs)),
                "min":  float(np.min(swolfs)),
                "max":  float(np.max(swolfs)),
            }
        else:
            out["swolf"] = {"mean": None, "min": None, "max": None}

        return out