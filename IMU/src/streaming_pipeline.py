"""
streaming_pipeline.py
=====================
Pipeline de natación en modo streaming sobre archivos acc.npy / gyr.npy.

Arquitectura:
  [DataProducer thread] → queue → [StreamConsumer thread] → UDP → Unity

Flujo:
  1. DataProducer lee acc.npy / gyr.npy y pone chunks en una Queue simulando
     la llegada de datos en tiempo real a fs Hz.
  2. StreamConsumer acumula las muestras en StreamingBuffer y las envía por
     UDP en tiempo real (signal_chunk).
  3. Cada `detection_interval` muestras, LapEventDetector comprueba si hay
     nuevos turns/bout_ends → lap cerrado.
  4. Cuando un lap se cierra, LapProcessor lo procesa completamente
     (preprocessing + fases + velocidad + kicks + strokes + ángulos + SWOLF)
     y devuelve un LapResult.
  5. El lap_result se envía por UDP como "swimming_results" y además se
     envía un "lap_summary" con las métricas ya agregadas (lo mismo que
     consume main_offline).
  6. Al cerrar un bout (detección de un nuevo bout posterior), se envía
     también su "bout_summary".
  7. Al acabar la sesión se envía "session_summary".

Todo lo nuevo respecto a la versión anterior:
  - LapResult incluye n_kicks, kick_rate, swolf
  - PhaseMetrics incluye pitch_*/roll_* (se rellenan en fase swim)
  - compute_velocity_displacement_lap devuelve ahora 4 valores (+ euler_seg)
  - StrokeFunctions incluye kick_count
  - Envío UDP usa send_session_bundle al final + summaries por lap/bout
"""

import time
import queue
import threading
import numpy as np
from typing import Optional, Callable

from src.preprocessing  import PreprocessingIMU
from src.detect_phases  import DetectPhases, StrokeFunctions
from src.metrics        import ComputeMetrics
from src.unity_sockets_acc_gyr  import UnitySockets

from src.pipeline import (
    PhaseMetrics, LapResult, BoutResult, SwimmingResults,
    _safe_end, _pad_list, print_results,
    SwimmingPipeline,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  PASO 1 — DataProducer
# ═══════════════════════════════════════════════════════════════════════════════

class DataProducer:
    """Lee acc/gyr .npy y los publica en una Queue como si llegaran en vivo."""

    def __init__(self, acc_path, gyr_path, data_queue,
                 fs=50.0, chunk_size=50, realtime=True):
        self.acc        = np.load(acc_path).astype(np.float64)
        self.gyr        = np.load(gyr_path).astype(np.float64)
        self.queue      = data_queue
        self.fs         = fs
        self.chunk_size = chunk_size
        self.realtime   = realtime
        self._stop_evt  = threading.Event()

        assert self.acc.shape == self.gyr.shape, \
            "acc.npy y gyr.npy deben tener la misma forma"
        assert self.acc.ndim == 2 and self.acc.shape[1] == 3, \
            "Se espera forma (N, 3)"

        self.N = self.acc.shape[0]
        print(f"[DataProducer] {self.N} muestras "
              f"({self.N / self.fs:.1f} s) · chunk={chunk_size}")

    def run(self):
        dt  = self.chunk_size / self.fs
        idx = 0
        while idx < self.N and not self._stop_evt.is_set():
            end = min(idx + self.chunk_size, self.N)
            self.queue.put((self.acc[idx:end].copy(), self.gyr[idx:end].copy()))
            idx = end
            if self.realtime:
                time.sleep(dt)
        self.queue.put(None)
        print("[DataProducer] Fin de datos.")

    def stop(self):
        self._stop_evt.set()


# ═══════════════════════════════════════════════════════════════════════════════
#  PASO 2 — StreamingBuffer
# ═══════════════════════════════════════════════════════════════════════════════

class StreamingBuffer:
    """Buffer creciente thread-safe que acumula todas las muestras recibidas."""

    def __init__(self):
        self.acc: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.gyr: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._lock = threading.Lock()

    def append(self, acc_chunk, gyr_chunk):
        with self._lock:
            self.acc = np.vstack([self.acc, acc_chunk])
            self.gyr = np.vstack([self.gyr, gyr_chunk])

    @property
    def n_samples(self):
        return self.acc.shape[0]

    def snapshot(self):
        with self._lock:
            return self.acc.copy(), self.gyr.copy()


# ═══════════════════════════════════════════════════════════════════════════════
#  PASO 3 — LapEventDetector
# ═══════════════════════════════════════════════════════════════════════════════

class LapEventDetector:
    """
    Detección ligera sobre el buffer acumulado. Devuelve los laps que se
    han cerrado desde la última llamada. Mantiene estado interno para
    no repetir laps ya procesados.
    """

    def __init__(self, preprocessor, detector, fs, pre_kw):
        self.preprocessor = preprocessor
        self.detector     = detector
        self.fs           = fs
        self.pre_kw       = pre_kw

        self._known_lap_starts: list[int] = []
        self.last_bout_ends:    list[int] = []
        self.last_bout_starts:  list[int] = []

    def run(self, acc, gyr):
        N = acc.shape[0]
        if N < int(self.fs * 5):
            return []

        try:
            prep = self.preprocessor.run(acc, gyr, **self.pre_kw)
        except Exception as e:
            print(f"[LapEventDetector] Error preprocessing: {e}")
            return []

        acc_filt = prep["acc_filt"]

        self.detector.output = {k: [] for k in self.detector.output}
        try:
            bout_starts, bout_ends = self.detector.bout_detection(
                acc_filt[:, self.detector.axis_bouts]
            )
        except Exception as e:
            print(f"[LapEventDetector] Error bout_detection: {e}")
            return []

        all_lap_starts:  list[int] = []
        all_turn_starts: list[int] = []
        for bs, be in zip(bout_starts, bout_ends):
            seg = acc_filt[:, self.detector.axis_laps_turns][bs:be]
            try:
                lap_s, turn_s = self.detector.lap_turn_detection(seg, bs)
                all_lap_starts.extend(lap_s)
                all_turn_starts.extend(turn_s)
            except Exception as e:
                print(f"[LapEventDetector] Error lap_turn_detection: {e}")

        all_lap_starts  = sorted(set(all_lap_starts))
        all_turn_starts = sorted(set(all_turn_starts))

        SAFETY_MARGIN = int(self.fs * 3)
        hard_ends     = sorted(all_turn_starts + list(bout_ends))
        newly_closed: list[tuple[int, int, int]] = []

        for lap_s in all_lap_starts:
            if lap_s in self._known_lap_starts:
                continue
            candidates = [e for e in hard_ends if e > lap_s]
            if not candidates:
                continue
            lap_end = candidates[0]
            if lap_end > N - SAFETY_MARGIN:
                continue

            bout_i = 0
            for bi, (bs, be) in enumerate(zip(bout_starts, bout_ends)):
                if bs <= lap_s <= be:
                    bout_i = bi
                    break

            newly_closed.append((lap_s, lap_end, bout_i))
            self._known_lap_starts.append(lap_s)

        self.last_bout_starts = list(bout_starts)
        self.last_bout_ends   = list(bout_ends)

        return newly_closed


# ═══════════════════════════════════════════════════════════════════════════════
#  PASO 4 — LapProcessor
#  Igual que SwimmingPipeline pero sobre un lap aislado.
#  Incluye: kicks, swolf, pitch/roll en swim.
# ═══════════════════════════════════════════════════════════════════════════════

class LapProcessor:

    def __init__(self, preprocessor, detector, stroke_fn, metrics_fn,
                 fs, pre_kw):
        self.preprocessor = preprocessor
        self.detector     = detector
        self.stroke_fn    = stroke_fn
        self.metrics_fn   = metrics_fn
        self.fs           = fs
        self.pre_kw       = pre_kw
        self._lap_counter = 0

    def run(self, lap_start, lap_end, bout_idx, acc, gyr) -> Optional[LapResult]:
        lap_i = self._lap_counter
        self._lap_counter += 1

        # ── 1. Preprocessing ────────────────────────────────────────────────
        try:
            prep = self.preprocessor.run(acc, gyr, **self.pre_kw)
        except Exception as e:
            print(f"[LapProcessor] Error preprocessing lap {lap_i}: {e}")
            return None

        acc_filt = prep["acc_filt"]
        gyr_filt = prep["gyr_filt"]

        # ── 2. Fases push/glide/uw ──────────────────────────────────────────
        self.detector.output = {k: [] for k in self.detector.output}
        acc_back = acc_filt[:, self.detector.axis_backstroke][lap_start:lap_end]
        acc_pguw = acc_filt[:, self.detector.axis_pguw     ][lap_start:lap_end]
        try:
            push_s, glide_s, uw_s = self.detector.pguw_detection(
                acc_back, acc_pguw, lap_start
            )
        except Exception as e:
            print(f"[LapProcessor] Error pguw_detection lap {lap_i}: {e}")
            push_s = glide_s = uw_s = None

        # ── 3. Fase swim ───────────────────────────────────────────────────
        anchor = uw_s if uw_s is not None else (glide_s if glide_s is not None else lap_start)
        window_swim = min(int(self.detector.window_swim_after_uw * self.fs),
                          lap_end - anchor)
        swim_s = None
        if window_swim > 0:
            try:
                gyr_norm_seg = np.linalg.norm(gyr_filt[anchor: anchor + window_swim], axis=1)
                gyr_seg      = gyr_filt[:, self.detector.axis_swim][anchor: anchor + window_swim]
                swim_s       = self.detector.swim_detection(gyr_norm_seg, gyr_seg, anchor)
            except Exception as e:
                print(f"[LapProcessor] Error swim_detection lap {lap_i}: {e}")

        # ── 4. Turn + next_lap_start ────────────────────────────────────────
        try:
            self.detector.output = {k: [] for k in self.detector.output}
            bout_starts_det, bout_ends_det = self.detector.bout_detection(
                acc_filt[:, self.detector.axis_bouts]
            )
            all_turn_starts:    list[int] = []
            all_lap_starts_det: list[int] = []
            for bs, be in zip(bout_starts_det, bout_ends_det):
                seg = acc_filt[:, self.detector.axis_laps_turns][bs:be]
                ls, ts = self.detector.lap_turn_detection(seg, bs)
                all_turn_starts.extend(ts)
                all_lap_starts_det.extend(ls)
            all_turn_starts    = sorted(set(all_turn_starts))
            all_lap_starts_det = sorted(set(all_lap_starts_det))
        except Exception:
            all_turn_starts    = []
            all_lap_starts_det = []

        anchor_for_turn     = swim_s if swim_s is not None else lap_start
        turn_candidates     = [t for t in all_turn_starts if anchor_for_turn < t <= lap_end]
        turn_s              = turn_candidates[0] if turn_candidates else None
        next_lap_candidates = [s for s in all_lap_starts_det if s > lap_start]
        next_lap_start      = next_lap_candidates[0] if next_lap_candidates else None

        # ── 5. Límites de fases ─────────────────────────────────────────────
        boundaries = SwimmingPipeline._resolve_phase_boundaries(
            lap_start, push_s, glide_s, uw_s, swim_s,
            turn_s, lap_end, next_lap_start
        )

        # ── 6. Velocidad / desplazamiento / Euler (ZUPT) ────────────────────
        integration_start = push_s if push_s is not None else lap_start
        try:
            vel_lap, displ_lap, _, euler_lap = \
                self.metrics_fn.compute_velocity_displacement_lap(
                    acc_filt, gyr_filt,
                    push_start=integration_start,
                    lap_end=lap_end,
                )
        except Exception as e:
            print(f"[LapProcessor] Error velocity lap {lap_i}: {e}")
            vel_lap = displ_lap = euler_lap = None

        # ── 7. Strokes ──────────────────────────────────────────────────────
        stroke, n_str, str_rate = None, 0, 0.0
        if swim_s is not None:
            swim_end = turn_s if turn_s is not None else lap_end
            try:
                stroke = self.stroke_fn.run(acc_filt, gyr_filt, swim_s, swim_end)
                if stroke is not None:
                    n_str, str_rate = self.stroke_fn.stroke_count(
                        gyr_filt, swim_s, swim_end, stroke
                    )
            except Exception as e:
                print(f"[LapProcessor] Error stroke lap {lap_i}: {e}")

        # ── 8. Kicks (fase UW) ──────────────────────────────────────────────
        n_kicks, kick_rate = 0, 0.0
        if uw_s is not None:
            uw_end = swim_s if swim_s is not None else lap_end
            try:
                n_kicks, kick_rate = self.stroke_fn.kick_count(
                    gyr_filt, uw_s, uw_end
                )
            except Exception as e:
                print(f"[LapProcessor] Error kick_count lap {lap_i}: {e}")

        # ── 9. Métricas por fase (incluye pitch/roll en swim) ───────────────
        phase_list: list[PhaseMetrics] = []
        for name, (s, e) in boundaries.items():
            pm = PhaseMetrics(name=name, start=s, end=e)
            if s is None or e is None or e <= s or vel_lap is None:
                phase_list.append(pm)
                continue
            pm.duration_s = float(e - s) / self.fs
            s_local = max(0, s - integration_start)
            e_local = min(len(vel_lap), e - integration_start)
            if e_local > s_local:
                seg_vel   = vel_lap[s_local:e_local]
                seg_displ = displ_lap[s_local:e_local] if displ_lap is not None else None
                pm.v_max  = float(np.max(np.abs(seg_vel)))
                pm.v_mean = float(np.mean(np.abs(seg_vel)))
                if seg_displ is not None and len(seg_displ):
                    pm.distance_m = float(seg_displ[-1] - seg_displ[0])
                # pitch/roll solo en fase swim
                if (name == "swim" and euler_lap is not None
                        and len(euler_lap) >= e_local):
                    roll_seg  = euler_lap[s_local:e_local, 0]
                    pitch_seg = euler_lap[s_local:e_local, 1]
                    pm.roll_mean  = float(np.mean(roll_seg))
                    pm.roll_max   = float(np.max(np.abs(roll_seg)))
                    pm.roll_std   = float(np.std(roll_seg))
                    pm.pitch_mean = float(np.mean(pitch_seg))
                    pm.pitch_max  = float(np.max(np.abs(pitch_seg)))
                    pm.pitch_std  = float(np.std(pitch_seg))
            phase_list.append(pm)

        # ── 10. Métricas de lap ─────────────────────────────────────────────
        lap_distance = float(displ_lap[-1]) if displ_lap is not None and len(displ_lap) else None

        def _ttd(target):
            if displ_lap is None:
                return None
            idx = np.where(displ_lap >= target)[0]
            return float(idx[0] / self.fs) if idx.size else None

        t5, t10, t15 = _ttd(5.0), _ttd(10.0), _ttd(15.0)

        # SWOLF = duración sin turn + n_strokes
        swim_phase_dur = sum(ph.duration_s for ph in phase_list
                             if ph.duration_s is not None and ph.name != "turn")
        swolf = float(swim_phase_dur + n_str) if (swim_phase_dur > 0 and n_str > 0) else None

        lap_result = LapResult(
            lap_idx     = lap_i,
            bout_idx    = bout_idx,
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

        dist_str = f"{lap_distance:.2f}" if lap_distance is not None else "—"
        swolf_str = f"{swolf:.0f}" if swolf is not None else "—"
        print(f"[LapProcessor] ✓ Lap {lap_i+1} (bout {bout_idx+1}) | "
              f"{stroke} | {n_str} str | {n_kicks} kicks | "
              f"dist={dist_str}m | SWOLF={swolf_str}")

        return lap_result


# ═══════════════════════════════════════════════════════════════════════════════
#  PASO 5 — StreamConsumer
# ═══════════════════════════════════════════════════════════════════════════════

class StreamConsumer:

    def __init__(self, data_queue, buffer, lap_event_detector, lap_processor,
                 results, pipeline_ref, fs,
                 detection_interval=250,
                 udp_socket: Optional[UnitySockets] = None,
                 json_path="swimming_data_stream.json",
                 on_lap_ready: Optional[Callable[[LapResult], None]] = None):
        self.queue              = data_queue
        self.buffer             = buffer
        self.lap_event_detector = lap_event_detector
        self.lap_processor      = lap_processor
        self.results            = results
        self.pipeline_ref       = pipeline_ref   # para llamar bout_summary / session_summary
        self.fs                 = fs
        self.detection_interval = detection_interval
        self.udp_socket         = udp_socket
        self.json_path          = json_path
        self.on_lap_ready       = on_lap_ready

        self._samples_since_detection = 0
        self._bouts_dict: dict[int, BoutResult] = {}
        self._bouts_already_summarized: set[int] = set()
        self.sample_offset = 0

        self.done_event = threading.Event()

    # ── Envíos UDP --------------------------------------------------------------

    def _udp_send_signal(self, acc_chunk, gyr_chunk):
        if self.udp_socket is None:
            return
        try:
            self.udp_socket.send_signal_chunk(acc_chunk, gyr_chunk,
                                              self.sample_offset)
        except Exception as e:
            print(f"[StreamConsumer] Error UDP signal: {e}")

    def _udp_send_results(self):
        if self.udp_socket is None:
            return
        try:
            self.udp_socket.send_swimming_results(self.results,
                                                  json_path=self.json_path)
        except Exception as e:
            print(f"[StreamConsumer] Error UDP results: {e}")

    def _udp_send_lap_summary(self, lap_result: LapResult):
        """Envía un paquete 'lap_summary' con las métricas agregadas del lap."""
        if self.udp_socket is None:
            return
        try:
            ls = self.pipeline_ref.lap_summary(lap_result)
            payload = {"type": "lap_summary", "lap_summary": ls}
            self.udp_socket._send_json(payload, self.udp_socket.port,
                                       tag="lap_summary")
        except Exception as e:
            print(f"[StreamConsumer] Error UDP lap_summary: {e}")

    def _udp_send_bout_summary(self, bout: BoutResult):
        if self.udp_socket is None:
            return
        try:
            bs = self.pipeline_ref.bout_summary(bout)
            payload = {"type": "bout_summary", "bout_summary": bs}
            self.udp_socket._send_json(payload, self.udp_socket.port,
                                       tag="bout_summary")
        except Exception as e:
            print(f"[StreamConsumer] Error UDP bout_summary: {e}")

    def _udp_send_session_summary(self):
        if self.udp_socket is None:
            return
        try:
            ss = self.pipeline_ref.session_summary(self.results.bouts)
            payload = {"type": "session_summary", "session_summary": ss}
            self.udp_socket._send_json(payload, self.udp_socket.port,
                                       tag="session_summary")
        except Exception as e:
            print(f"[StreamConsumer] Error UDP session_summary: {e}")

    # ── Bucle principal --------------------------------------------------------

    def run(self):
        print("[StreamConsumer] Iniciado.")
        while True:
            chunk = self.queue.get()
            if chunk is None:
                print("[StreamConsumer] Señal de fin. Procesando último lap abierto…")
                self._process_final_open_lap()
                # Resumen final
                self._close_any_pending_bouts()
                self._udp_send_session_summary()
                self._flush_results_json()
                self.done_event.set()
                print("[StreamConsumer] Acabado.")
                return

            acc_chunk, gyr_chunk = chunk
            self._udp_send_signal(acc_chunk, gyr_chunk)
            self.sample_offset += len(acc_chunk)

            self.buffer.append(acc_chunk, gyr_chunk)
            self._samples_since_detection += len(acc_chunk)

            if self._samples_since_detection >= self.detection_interval:
                self._samples_since_detection = 0
                acc_buf, gyr_buf = self.buffer.snapshot()
                newly_closed = self.lap_event_detector.run(acc_buf, gyr_buf)
                for lap_start, lap_end, bout_idx in newly_closed:
                    self._process_lap(lap_start, lap_end, bout_idx,
                                      acc_buf, gyr_buf)
                # Tras procesar todos los laps cerrados, comprobar si
                # algún bout ya ha terminado para enviar su summary.
                self._check_closed_bouts()

    # ── Proceso de un lap ------------------------------------------------------

    def _process_lap(self, lap_start, lap_end, bout_idx, acc, gyr):
        lap_result = self.lap_processor.run(lap_start, lap_end, bout_idx, acc, gyr)
        if lap_result is None:
            return

        if bout_idx not in self._bouts_dict:
            self._bouts_dict[bout_idx] = BoutResult(bout_idx=bout_idx)
        self._bouts_dict[bout_idx].laps.append(lap_result)
        self.results.bouts = [self._bouts_dict[k] for k in sorted(self._bouts_dict)]

        # Callback (GUI)
        if self.on_lap_ready:
            try:
                self.on_lap_ready(lap_result)
            except Exception as e:
                print(f"[StreamConsumer] Error en callback: {e}")

        # UDP: results + lap_summary
        self._udp_send_results()
        self._udp_send_lap_summary(lap_result)

    def _check_closed_bouts(self):
        """
        Un bout se considera cerrado cuando el buffer ya pasó su bout_end.
        Enviamos bout_summary solo una vez por bout.
        """
        buf_len = self.buffer.n_samples
        SAFETY  = int(self.fs * 2)
        for bi, be in enumerate(self.lap_event_detector.last_bout_ends):
            if bi in self._bouts_already_summarized:
                continue
            if be + SAFETY < buf_len and bi in self._bouts_dict:
                self._udp_send_bout_summary(self._bouts_dict[bi])
                self._bouts_already_summarized.add(bi)

    def _close_any_pending_bouts(self):
        """Al acabar la sesión, enviar bout_summary de los que queden."""
        for bi, bout in self._bouts_dict.items():
            if bi not in self._bouts_already_summarized:
                self._udp_send_bout_summary(bout)
                self._bouts_already_summarized.add(bi)

    # ── Último lap abierto al acabar --------------------------------------------

    def _process_final_open_lap(self):
        acc_buf, gyr_buf = self.buffer.snapshot()
        N = acc_buf.shape[0]
        detector = self.lap_processor.detector
        try:
            prep = self.lap_processor.preprocessor.run(
                acc_buf, gyr_buf, **self.lap_processor.pre_kw
            )
            acc_filt = prep["acc_filt"]
            detector.output = {k: [] for k in detector.output}
            bout_starts_det, bout_ends_det = detector.bout_detection(
                acc_filt[:, detector.axis_bouts]
            )
            all_lap_starts_det: list[int]  = []
            all_turn_starts_det: list[int] = []
            for bs, be in zip(bout_starts_det, bout_ends_det):
                seg = acc_filt[:, detector.axis_laps_turns][bs:be]
                ls, ts = detector.lap_turn_detection(seg, bs)
                all_lap_starts_det.extend(ls)
                all_turn_starts_det.extend(ts)
            all_lap_starts_det  = sorted(set(all_lap_starts_det))
            all_turn_starts_det = sorted(set(all_turn_starts_det))
        except Exception as e:
            print(f"[StreamConsumer] Error detección final: {e}")
            return

        if not all_lap_starts_det:
            return

        if all_turn_starts_det:
            last_turn = all_turn_starts_det[-1]
            cand      = [s for s in all_lap_starts_det if s > last_turn]
            last_lap_start = cand[0] if cand else max(all_lap_starts_det)
        else:
            last_lap_start = max(all_lap_starts_det)

        last_lap_end = N - 1
        # Evitar re-procesar si ya estaba en known
        if last_lap_start in self.lap_event_detector._known_lap_starts:
            return

        bout_idx = 0
        for bi, be in enumerate(bout_ends_det):
            if be >= last_lap_start:
                bout_idx = bi
                break

        print(f"[StreamConsumer] Procesando lap final abierto "
              f"[{last_lap_start} → {last_lap_end}]")
        self._process_lap(last_lap_start, last_lap_end, bout_idx, acc_buf, gyr_buf)

    # ── JSON de cierre ---------------------------------------------------------

    def _flush_results_json(self):
        import json
        try:
            payload = _build_json_payload(self.results, self.buffer, self.fs)
            with open(self.json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            print(f"[StreamConsumer] JSON final → {self.json_path}")
        except Exception as e:
            print(f"[StreamConsumer] No se pudo guardar el JSON: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Helper — JSON final (incluye campos nuevos)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_json_payload(results: SwimmingResults, buffer: StreamingBuffer, fs: float) -> dict:
    def _arr(a):
        return a.tolist() if a is not None else []
    prep = results.preprocessing or {}
    return {
        "fs": fs,
        "signals": {
            "acc_filt"    : _arr(prep.get("acc_filt")),
            "acc_filt_der": _arr(prep.get("acc_filt_der")),
            "gyr_filt"    : _arr(prep.get("gyr_filt")),
            "gyr_filt_der": _arr(prep.get("gyr_filt_der")),
        },
        "bouts": [
            {
                "bout_idx": bout.bout_idx,
                "laps": [
                    {
                        "lap_idx":     lap.lap_idx,
                        "stroke":      lap.stroke,
                        "n_strokes":   lap.n_strokes,
                        "stroke_rate": lap.stroke_rate,
                        "n_kicks":     getattr(lap, "n_kicks",   0),
                        "kick_rate":   getattr(lap, "kick_rate", 0.0),
                        "swolf":       getattr(lap, "swolf",    None),
                        "time_5m":     lap.time_5m,
                        "time_10m":    lap.time_10m,
                        "time_15m":    lap.time_15m,
                        "distance_m":  lap.distance_m,
                        "phases": [
                            {
                                "name":       ph.name,
                                "start":      ph.start,
                                "end":        ph.end,
                                "duration_s": ph.duration_s,
                                "v_max":      ph.v_max,
                                "v_mean":     ph.v_mean,
                                "distance_m": ph.distance_m,
                                "pitch_mean": getattr(ph, "pitch_mean", None),
                                "pitch_max":  getattr(ph, "pitch_max",  None),
                                "pitch_std":  getattr(ph, "pitch_std",  None),
                                "roll_mean":  getattr(ph, "roll_mean",  None),
                                "roll_max":   getattr(ph, "roll_max",   None),
                                "roll_std":   getattr(ph, "roll_std",   None),
                            } for ph in lap.phases
                        ],
                    } for lap in bout.laps
                ],
            } for bout in results.bouts
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  PASO 6 — StreamingPipeline (orquestador)
# ═══════════════════════════════════════════════════════════════════════════════

class StreamingPipeline:

    def __init__(
        self,
        acc_path: str,
        gyr_path: str,
        fs: float = 50.0,
        g_vector = (9.81, 0.0, 0.0),
        nyquist_factor: float = 0.5,
        pool_length_m: float = 25.0,

        # DataProducer
        chunk_size: int = 50,
        realtime: bool = True,

        # StreamConsumer
        detection_interval: int = 250,

        # PreprocessingIMU
        pre_cutoff: float = 10.0,
        pre_order:  int   = 2,
        der_cutoff: float = 0.1,
        der_order:  int   = 2,

        # DetectPhases
        axis_bouts: int = 1, cutoff_bouts: float = 0.1,
        order_bouts: int = 2, TH_bouts_weight: float = 0.3,
        axis_laps_turns: int = 0, TH_laps_weight: float = 3.0,
        THlap: float = 0, peak_distance_lap: float = 2.0,
        window_turn: float = 2.0,
        axis_backstroke: int = 0, axis_pguw: int = 1,
        cutoff_pguw: float = 3.0, order_pguw: int = 4,
        TH_push_weight: float = 2.0,
        axis_swim: int = 1, window_swim_after_uw: float = 10.0,
        peak_distance_swim: float = 0.3, peak_height_swim: float = 20.0,

        # StrokeFunctions
        axis_stroke: int = 0, crawl_back_axis: int = 1, butt_breast_axis: int = 2,
        peak_distance_stroke_weight: float = 0.5, TH_stroke_weight: float = 0.16,
        distance_peak_stroke_count: float = 0.5,
        prominence_weight_peak_stroke_count: float = 0.2,

        # Kick detection
        kick_axis: int = 2, kick_distance_weight: float = 0.2,
        kick_prominence_weight: float = 0.3,

        # ComputeMetrics
        forward_swim_axis: int = 1,
        cutoff_velocity_pre: float = 5.0, order_velocity_pre: int = 4,
        cutoff_velocity_drift: float = 0.05, order_velocity_drift: int = 2,
        correct_drift: bool = True,

        # UDP / Unity
        udp_enabled: bool = True,
        udp_host: str = "127.0.0.1",
        udp_port: int = 5005,
        udp_signal_port: int = 5006,
        json_path: str = "swimming_data_stream.json",

        on_lap_ready: Optional[Callable[[LapResult], None]] = None,
    ):
        self.fs        = fs
        self.g_vector  = np.asarray(g_vector, dtype=float)
        self.json_path = json_path
        self.pool_length_m = pool_length_m

        pre_kw = dict(
            pre_cutoff=pre_cutoff, pre_order=pre_order,
            der_cutoff=der_cutoff, der_order=der_order,
        )

        preprocessor = PreprocessingIMU(fs=fs, nyquist_factor=nyquist_factor)

        detector = DetectPhases(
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

        stroke_fn = StrokeFunctions(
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

        metrics_fn = ComputeMetrics(
            fs=fs, nyquist_factor=nyquist_factor,
            forward_swim_axis=forward_swim_axis,
            g_vector=g_vector,
            cutoff_velocity_pre=cutoff_velocity_pre,
            order_velocity_pre=order_velocity_pre,
            correct_drift=correct_drift,
            cutoff_velocity_drift=cutoff_velocity_drift,
            order_velocity_drift=order_velocity_drift,
        )

        self.results = SwimmingResults()
        self.buffer  = StreamingBuffer()

        # UDP
        udp_socket = None
        if udp_enabled:
            try:
                udp_socket = UnitySockets(
                    host=udp_host, port=udp_port, signal_port=udp_signal_port
                )
            except Exception as e:
                print(f"[StreamingPipeline] No se pudo abrir el socket UDP: {e}")

        self._queue = queue.Queue(maxsize=200)

        self._producer = DataProducer(
            acc_path=acc_path, gyr_path=gyr_path,
            data_queue=self._queue, fs=fs,
            chunk_size=chunk_size, realtime=realtime,
        )

        # Detector ligero (solo bouts/laps/turns, no todas las fases)
        detector_light = DetectPhases(
            fs=fs,
            axis_bouts=axis_bouts, cutoff_bouts=cutoff_bouts,
            order_bouts=order_bouts, TH_bouts_weight=TH_bouts_weight,
            axis_laps_turns=axis_laps_turns, TH_laps_weight=TH_laps_weight,
            THlap=THlap, peak_distance_lap=peak_distance_lap,
            window_turn=window_turn,
        )

        self._lap_event_detector = LapEventDetector(
            preprocessor=preprocessor,
            detector=detector_light,
            fs=fs, pre_kw=pre_kw,
        )

        self._lap_processor = LapProcessor(
            preprocessor=preprocessor,
            detector=detector,
            stroke_fn=stroke_fn,
            metrics_fn=metrics_fn,
            fs=fs, pre_kw=pre_kw,
        )

        # Referencia tipo pipeline para summaries (lap_summary/bout_summary…)
        # Reutilizamos SwimmingPipeline solo como "wrapper" para sus métodos
        # de agregación (no lo ejecutamos).
        self._pipeline_ref = SwimmingPipeline(
            fs=fs, g_vector=g_vector, nyquist_factor=nyquist_factor,
            pool_length_m=pool_length_m,
        )

        self._consumer = StreamConsumer(
            data_queue=self._queue,
            buffer=self.buffer,
            lap_event_detector=self._lap_event_detector,
            lap_processor=self._lap_processor,
            results=self.results,
            pipeline_ref=self._pipeline_ref,
            fs=fs,
            detection_interval=detection_interval,
            udp_socket=udp_socket,
            json_path=json_path,
            on_lap_ready=on_lap_ready,
        )

        self._udp_socket = udp_socket

        self._thread_producer = threading.Thread(
            target=self._producer.run, daemon=True, name="DataProducer"
        )
        self._thread_consumer = threading.Thread(
            target=self._consumer.run, daemon=True, name="StreamConsumer"
        )

    def start(self, block: bool = True):
        print("[StreamingPipeline] Iniciando…")
        self._thread_consumer.start()
        self._thread_producer.start()
        if block:
            self._consumer.done_event.wait()
            if self._udp_socket is not None:
                self._udp_socket.close()
            print("[StreamingPipeline] Pipeline acabado.")

    def wait(self):
        self._consumer.done_event.wait()

    def stop(self):
        self._producer.stop()
        self._queue.put(None)


# ═══════════════════════════════════════════════════════════════════════════════
#  Punto de entrada directo (para pruebas desde consola)
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ACC_PATH   = r"input/acc.npy"
    GYR_PATH   = r"input/gyr.npy"

    pipeline = StreamingPipeline(
        acc_path=ACC_PATH, gyr_path=GYR_PATH,
        fs=50.0, chunk_size=50, detection_interval=250,
        realtime=True,
        udp_enabled=True, udp_host="127.0.0.1",
        udp_port=5005, udp_signal_port=5006,
        json_path="swimming_data_stream.json",
    )
    pipeline.start()
    print_results(pipeline.results)