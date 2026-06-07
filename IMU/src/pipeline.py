"""
Swimming Analysis Pipeline
==========================

Orquesta:
  1) PreprocessingIMU   (filtrado de acc/gyr)
  2) DetectPhases        (bouts / laps / turns / push / glide / uw / swim)
  3) StrokeFunctions     (identificación de estilo y stroke count/rate)
  4) ComputeMetrics      (velocidad/desplazamiento por lap, pitch/roll,
                          agregaciones lap/bout/sesión)

Estructura de resultados:
  SwimmingResults
    ├── preprocessing : dict con acc_filt, gyr_filt, acc_filt_der, gyr_filt_der
    ├── phase_map     : dict con bout_starts/ends, lap_starts, turn_starts, etc.
    └── bouts         : list[BoutResult]
                         └── laps : list[LapResult]
                                      ├── phases : list[PhaseMetrics]
                                      ├── stroke, n_strokes, stroke_rate
                                      ├── time_5m / 10m / 15m
                                      ├── distance_m (integrada, referencial)
                                      └── swolf
"""

import numpy as np
import pandas as pd

from src.preprocessing import PreprocessingIMU
from src.detect_phases import DetectPhases, StrokeFunctions
from src.metrics import ComputeMetrics

from dataclasses import dataclass, field
from typing import Optional


# =============================================================================
#  Dataclasses de resultados
# =============================================================================

@dataclass
class PhaseMetrics:
    """Métricas por fase (push, glide, uw, swim, turn)."""
    name        : str
    start       : Optional[int]    # índice GLOBAL en la señal completa
    end         : Optional[int]
    duration_s  : Optional[float] = None
    v_max       : Optional[float] = None   # m/s
    v_mean      : Optional[float] = None   # m/s  (media de |v|)
    distance_m  : Optional[float] = None   # m
    # Estadísticas angulares del tronco (solo se rellenan en fase 'swim')
    pitch_mean  : Optional[float] = None   # grados
    pitch_max   : Optional[float] = None
    pitch_std   : Optional[float] = None
    roll_mean   : Optional[float] = None
    roll_max    : Optional[float] = None
    roll_std    : Optional[float] = None


@dataclass
class LapResult:
    lap_idx     : int
    bout_idx    : int
    stroke      : Optional[str]   = None
    n_strokes   : int             = 0
    stroke_rate : float           = 0.0
    n_kicks     : int             = 0
    kick_rate   : float           = 0.0
    time_5m     : Optional[float] = None
    time_10m    : Optional[float] = None
    time_15m    : Optional[float] = None
    distance_m  : Optional[float] = None   # distancia integrada (con drift)
    swolf       : Optional[float] = None   # duración_lap_s + n_strokes
    phases      : list = field(default_factory=list)


@dataclass
class BoutResult:
    bout_idx : int
    laps     : list = field(default_factory=list)


@dataclass
class SwimmingResults:
    bouts         : list           = field(default_factory=list)
    phase_map     : dict           = field(default_factory=dict)
    preprocessing : Optional[dict] = None


# =============================================================================
#  Helpers privados
# =============================================================================

def _safe_end(start, sorted_ends, signal_len):
    for e in sorted_ends:
        if e > start:
            return int(e)
    return signal_len - 1

def _pad_list(lst, target_len, fill=None):
    lst = list(lst)
    return lst + [fill] * max(0, target_len - len(lst))


# =============================================================================
#  SwimmingPipeline
# =============================================================================

class SwimmingPipeline:

    def __init__(
        self,
        fs              : float      = 50.0,
        g_vector                     = (9.81, 0.0, 0.0),
        nyquist_factor  : float      = 0.5,
        pool_length_m   : float      = 25.0,

        # PreprocessingIMU
        pre_cutoff  : float = 10.0,
        pre_order   : int   = 2,
        der_cutoff  : float = 0.1,
        der_order   : int   = 2,

        # DetectPhases
        axis_bouts           : int   = 1,
        cutoff_bouts         : float = 0.1,
        order_bouts          : int   = 2,
        TH_bouts_weight      : float = 0.3,
        axis_laps_turns      : int   = 0,
        TH_laps_weight       : float = 3.0,
        THlap                : float = 0,
        peak_distance_lap    : float = 2.0,
        window_turn          : float = 2.0,
        axis_backstroke      : int   = 0,
        axis_pguw            : int   = 1,
        cutoff_pguw          : float = 3.0,
        order_pguw           : int   = 4,
        TH_push_weight       : float = 2.0,
        axis_swim            : int   = 1,
        window_swim_after_uw : float = 10.0,
        peak_distance_swim   : float = 0.3,
        peak_height_swim     : float = 20.0,

        # StrokeFunctions
        axis_stroke                         : int   = 0,
        crawl_back_axis                     : int   = 1,
        butt_breast_axis                    : int   = 2,
        peak_distance_stroke_weight         : float = 0.5,
        TH_stroke_weight                    : float = 0.16,
        distance_peak_stroke_count          : float = 0.5,
        prominence_weight_peak_stroke_count : float = 0.2,

        # Kick detection (UW)
        kick_axis                           : int   = 2,
        kick_distance_weight                : float = 0.2,
        kick_prominence_weight              : float = 0.3,

        # ComputeMetrics
        forward_swim_axis      : int   = 1,
        cutoff_velocity_pre    : float = 5.0,
        order_velocity_pre     : int   = 4,
        cutoff_velocity_drift  : float = 0.05,
        order_velocity_drift   : int   = 2,
        correct_drift          : bool  = True,
    ):
        self.fs            = fs
        self.g_vector      = np.asarray(g_vector, dtype=float)
        self.nyquist       = nyquist_factor
        self.pool_length_m = pool_length_m

        self._pre_kw = dict(
            pre_cutoff=pre_cutoff, pre_order=pre_order,
            der_cutoff=der_cutoff, der_order=der_order,
        )

        self.preprocessor = PreprocessingIMU(fs=fs, nyquist_factor=nyquist_factor)

        self.detector = DetectPhases(
            fs=fs,
            axis_bouts=axis_bouts, cutoff_bouts=cutoff_bouts,
            order_bouts=order_bouts, TH_bouts_weight=TH_bouts_weight,
            axis_laps_turns=axis_laps_turns, TH_laps_weight=TH_laps_weight,
            THlap=THlap, peak_distance_lap=peak_distance_lap,
            window_turn=window_turn, axis_backstroke=axis_backstroke,
            axis_pguw=axis_pguw, cutoff_pguw=cutoff_pguw,
            order_pguw=order_pguw, TH_push_weight=TH_push_weight,
            axis_swim=axis_swim, window_swim_after_uw=window_swim_after_uw,
            peak_distance_swim=peak_distance_swim,
            peak_height_swim=peak_height_swim,
        )

        self.stroke_fn = StrokeFunctions(
            fs=fs,
            axis_stroke=axis_stroke,
            crawl_back_axis=crawl_back_axis,
            butt_breast_axis=butt_breast_axis,
            peak_distance_stroke_weight=peak_distance_stroke_weight,
            TH_stroke_weight=TH_stroke_weight,
            distance_peak_stroke_count=distance_peak_stroke_count,
            prominence_weight_peak_stroke_counts=prominence_weight_peak_stroke_count,
            kick_axis=kick_axis,
            kick_distance_weight=kick_distance_weight,
            kick_prominence_weight=kick_prominence_weight,
        )

        self.metrics_fn = ComputeMetrics(
            fs=fs,
            nyquist_factor=nyquist_factor,
            forward_swim_axis=forward_swim_axis,
            g_vector=g_vector,
            cutoff_velocity_pre=cutoff_velocity_pre,
            order_velocity_pre=order_velocity_pre,
            correct_drift=correct_drift,
            cutoff_velocity_drift=cutoff_velocity_drift,
            order_velocity_drift=order_velocity_drift,
        )

    # =========================================================================
    #  run()
    # =========================================================================

    def run(self, acc: np.ndarray, gyr: np.ndarray) -> SwimmingResults:

        N = acc.shape[0]
        results = SwimmingResults()

        # ── 1. Preprocessing ────────────────────────────────────────────────
        prep = self.preprocessor.run(acc, gyr, **self._pre_kw)
        results.preprocessing = prep

        acc_filt = prep["acc_filt"]
        gyr_filt = prep["gyr_filt"]

        # ── 2. Detección de fases ───────────────────────────────────────────
        phases = self.detector.run(acc_filt, gyr_filt)
        results.phase_map = phases

        bout_starts  = phases["bout_starts"]
        bout_ends    = phases["bout_ends"]
        lap_starts   = sorted(phases["lap_starts"])
        turn_starts  = sorted(phases["turn_starts"])
        push_starts  = _pad_list(phases["push_starts"],  len(lap_starts))
        glide_starts = _pad_list(phases["glide_starts"], len(lap_starts))
        uw_starts    = _pad_list(phases["uw_starts"],    len(lap_starts))
        swim_starts  = _pad_list(phases["swim_starts"],  len(lap_starts))

        hard_ends = sorted(turn_starts + bout_ends)

        # ── 3. Iterar por lap ───────────────────────────────────────────────
        bouts_dict: dict[int, BoutResult] = {}

        for lap_i, lap_s in enumerate(lap_starts):

            bout_i  = self._bout_of_lap(lap_s, bout_starts, bout_ends)
            lap_end = _safe_end(lap_s, hard_ends, N)

            push_s  = push_starts[lap_i]
            glide_s = glide_starts[lap_i]
            uw_s    = uw_starts[lap_i]
            swim_s  = swim_starts[lap_i]

            turn_candidates = [t for t in turn_starts if lap_s < t <= lap_end]
            turn_s = turn_candidates[0] if turn_candidates else None

            next_lap_start = (
                lap_starts[lap_i + 1] if lap_i + 1 < len(lap_starts) else None
            )

            # ── Límites de fases ────────────────────────────────────────────
            boundaries = self._resolve_phase_boundaries(
                lap_s, push_s, glide_s, uw_s, swim_s,
                turn_s, lap_end, next_lap_start
            )

            # ── Velocidad/desplazamiento/Euler por lap (ZUPT) ───────────────
            integration_start = push_s if push_s is not None else lap_s

            vel_lap, displ_lap, acc_dyn_lap, euler_lap = \
                self.metrics_fn.compute_velocity_displacement_lap(
                    acc_filt, gyr_filt,
                    push_start=integration_start,
                    lap_end=lap_end,
                )

            # ── Strokes ────────────────────────────────────────────────────
            stroke   = None
            n_str    = 0
            str_rate = 0.0
            if swim_s is not None:
                swim_end = turn_s if turn_s is not None else lap_end
                stroke   = self.stroke_fn.run(acc_filt, gyr_filt, swim_s, swim_end)
                if stroke is not None:
                    n_str, str_rate = self.stroke_fn.stroke_count(
                        gyr_filt, swim_s, swim_end, stroke
                    )

            # ── Kicks (fase UW) ────────────────────────────────────────────
            n_kicks   = 0
            kick_rate = 0.0
            if uw_s is not None:
                uw_end = swim_s if swim_s is not None else lap_end
                n_kicks, kick_rate = self.stroke_fn.kick_count(
                    gyr_filt, uw_s, uw_end
                )

            # ── Métricas por fase ──────────────────────────────────────────
            phase_list = [
                self._phase_metrics(
                    name, s, e,
                    vel_lap, displ_lap, euler_lap,
                    integration_start
                )
                for name, (s, e) in boundaries.items()
            ]

            # ── Métricas de lap ────────────────────────────────────────────
            if displ_lap is not None and len(displ_lap):
                lap_distance = float(displ_lap[-1])
            else:
                lap_distance = None

            lap_len = len(displ_lap) if displ_lap is not None else 0
            t5  = self._time_to_distance_lap(displ_lap, 0, lap_len,  5.0)
            t10 = self._time_to_distance_lap(displ_lap, 0, lap_len, 10.0)
            t15 = self._time_to_distance_lap(displ_lap, 0, lap_len, 15.0)

            # ── SWOLF ──────────────────────────────────────────────────────
            # SWOLF = duración del lap (s) + nº de brazadas.
            # Usamos la duración SIN turn (es la métrica "pura" de
            # desplazamiento de un largo).
            swim_phase_dur = sum(
                ph.duration_s for ph in phase_list
                if ph.duration_s is not None and ph.name != "turn"
            )
            if swim_phase_dur > 0 and n_str > 0:
                swolf = float(swim_phase_dur + n_str)
            else:
                swolf = None

            lap_result = LapResult(
                lap_idx     = lap_i,
                bout_idx    = bout_i,
                stroke      = stroke,
                n_strokes   = n_str,
                stroke_rate = str_rate,
                n_kicks     = n_kicks,
                kick_rate   = kick_rate,
                time_5m     = t5,
                time_10m    = t10,
                time_15m    = t15,
                distance_m  = lap_distance,
                swolf       = swolf,
                phases      = phase_list,
            )

            if bout_i not in bouts_dict:
                bouts_dict[bout_i] = BoutResult(bout_idx=bout_i)
            bouts_dict[bout_i].laps.append(lap_result)

        results.bouts = [bouts_dict[k] for k in sorted(bouts_dict)]
        return results

    # =========================================================================
    #  Agregaciones (delegan en metrics_fn)
    # =========================================================================

    def lap_summary(self, lap):
        return self.metrics_fn.lap_summary(lap, self.pool_length_m)

    def bout_summary(self, bout):
        return self.metrics_fn.bout_summary(bout, self.pool_length_m)

    def session_summary(self, bouts):
        return self.metrics_fn.session_summary(bouts, self.pool_length_m)

    # =========================================================================
    #  Helpers estáticos / privados
    # =========================================================================

    @staticmethod
    def _bout_of_lap(lap_s, bout_starts, bout_ends):
        for bi, (bs, be) in enumerate(zip(bout_starts, bout_ends)):
            if bs <= lap_s <= be:
                return bi
        return 0

    @staticmethod
    def _resolve_phase_boundaries(
        lap_s, push_s, glide_s, uw_s, swim_s, turn_s, lap_end, next_lap_start
    ):
        sequence = [
            ("push",  push_s),
            ("glide", glide_s),
            ("uw",    uw_s),
            ("swim",  swim_s),
        ]
        if turn_s is not None:
            sequence.append(("turn", turn_s))

        valid = [(n, s) for n, s in sequence if s is not None]
        if not valid:
            return {"full_lap": (lap_s, lap_end)}

        result = {}
        for idx, (name, start) in enumerate(valid):
            if name == "turn":
                end = next_lap_start if next_lap_start is not None else lap_end
            else:
                end = valid[idx + 1][1] if idx + 1 < len(valid) else lap_end
            result[name] = (start, end)
        return result

    def _phase_metrics(
        self,
        name          : str,
        start_global  : Optional[int],
        end_global    : Optional[int],
        vel_lap       : Optional[np.ndarray],
        displ_lap     : Optional[np.ndarray],
        euler_lap     : Optional[np.ndarray],
        lap_offset    : int,
    ) -> PhaseMetrics:
        """
        Calcula métricas de una fase.

        vel_lap / displ_lap / euler_lap son arrays LOCALES al lap.
        start_global / end_global son índices GLOBALES.
        lap_offset es el índice global donde empieza vel_lap.
        """
        pm = PhaseMetrics(name=name, start=start_global, end=end_global)

        if (start_global is None or end_global is None
                or end_global <= start_global
                or vel_lap is None):
            return pm

        pm.duration_s = float(end_global - start_global) / self.fs

        s_local = max(0, start_global - lap_offset)
        e_local = min(len(vel_lap), end_global - lap_offset)

        if e_local <= s_local:
            return pm

        seg_vel   = vel_lap[s_local:e_local]
        seg_displ = displ_lap[s_local:e_local] if displ_lap is not None else None

        pm.v_max  = float(np.max(np.abs(seg_vel)))
        pm.v_mean = float(np.mean(np.abs(seg_vel)))

        if seg_displ is not None and len(seg_displ):
            pm.distance_m = float(seg_displ[-1] - seg_displ[0])

        # Pitch / Roll: solo para la fase 'swim'
        if name == "swim" and euler_lap is not None and len(euler_lap) >= e_local:
            # euler_lap: [roll, pitch, yaw] (grados)
            roll_seg  = euler_lap[s_local:e_local, 0]
            pitch_seg = euler_lap[s_local:e_local, 1]
            pm.roll_mean  = float(np.mean(roll_seg))
            pm.roll_max   = float(np.max(np.abs(roll_seg)))
            pm.roll_std   = float(np.std(roll_seg))
            pm.pitch_mean = float(np.mean(pitch_seg))
            pm.pitch_max  = float(np.max(np.abs(pitch_seg)))
            pm.pitch_std  = float(np.std(pitch_seg))

        return pm

    def _time_to_distance_lap(self, displ_lap, start_local, end_local, target):
        if displ_lap is None or end_local <= start_local:
            return None
        seg     = displ_lap[start_local:end_local]
        indices = np.where(seg >= target)[0]
        return None if indices.size == 0 else float(indices[0] / self.fs)


# =============================================================================
#  Pretty-print
# =============================================================================

def print_results(res: SwimmingResults) -> None:
    SEP = "=" * 70
    print(SEP)
    print("  SWIMMING ANALYSIS RESULTS")
    print(SEP)

    for bout in res.bouts:
        print(f"\n▶ BOUT {bout.bout_idx + 1}  ({len(bout.laps)} lap(s))")
        for lap in bout.laps:
            def _fmt(v, unit=""):
                return f"{v:.2f}{unit}" if v is not None else "—"

            print(f"\n  LAP {lap.lap_idx + 1}  │  stroke: {lap.stroke or '—'}")
            print(f"    Strokes : {lap.n_strokes}  │  rate: {lap.stroke_rate:.2f} str/s")
            print(f"    SWOLF   : {_fmt(lap.swolf)}")
            print(f"    Distance: {_fmt(lap.distance_m, ' m')}")
            print(f"    T@ 5 m  : {_fmt(lap.time_5m,  ' s')}")
            print(f"    T@10 m  : {_fmt(lap.time_10m, ' s')}")
            print(f"    T@15 m  : {_fmt(lap.time_15m, ' s')}")
            print("    Phases  :")
            header = (f"      {'phase':>5}  {'dur(s)':>7}  "
                      f"{'v_max':>7}  {'v_mean':>7}  {'dist(m)':>8}")
            print(header)
            print("      " + "-" * (len(header) - 6))
            for ph in lap.phases:
                print(
                    f"      {ph.name:>5}  "
                    f"{_fmt(ph.duration_s):>7}  "
                    f"{_fmt(ph.v_max):>7}  "
                    f"{_fmt(ph.v_mean):>7}  "
                    f"{_fmt(ph.distance_m):>8}"
                )
    print("\n" + SEP)


# =============================================================================
#  Carga de datos CSV
# =============================================================================

def load_data(path, time_unit=1):
    df   = pd.read_csv(path)
    x    = (df.iloc[:, 0] - df.iloc[0, 0]) / time_unit
    data = df.iloc[:, 1:].to_numpy(dtype=float)
    return x, data