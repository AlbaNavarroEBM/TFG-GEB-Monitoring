"""
UnitySockets — envío UDP de datos de natación a Unity (o cualquier receptor).

Dos puertos:
  - port          (default 5005) → resultados por lap / bout / sesión (payloads grandes)
  - signal_port   (default 5006) → chunks de señal (acc, gyr) en tiempo real

Serialización: JSON plano por paquete. Los arrays numpy se convierten a listas.

Uso típico offline:
    sock = UnitySockets(host="127.0.0.1", port=5005)
    sock.send_session_bundle(pipeline, results, acc_raw, gyr_raw, fs=50)
    sock.close()
"""

import socket
import json
import numpy as np


class UnitySockets():

    def __init__(self, host="127.0.0.1", port=5005, signal_port=5006):
        self.host        = host
        self.port        = port
        self.signal_port = signal_port

        self.server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Aumentamos el buffer de envío por si los payloads de resultados
        # son grandes (summaries de sesiones largas).
        try:
            self.server.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF,
                                   1024 * 1024)  # 1 MB
        except Exception:
            pass

        print(f"[UDP] Sender inicializado → {self.host}:{self.port} "
              f"(signals → :{self.signal_port})")

    # =========================================================================
    #  Helpers internos
    # =========================================================================

    @staticmethod
    def _to_list(arr):
        """np.ndarray → list (o None → [])."""
        if arr is None:
            return []
        if isinstance(arr, np.ndarray):
            return arr.tolist()
        return list(arr)

    def _send_json(self, payload: dict, port: int, tag: str = ""):
        """Serializa y envía un dict como JSON. Captura errores de tamaño."""
        try:
            message = json.dumps(payload).encode("utf-8")
            self.server.sendto(message, (self.host, port))
            if tag:
                print(f"[UDP] {tag} → {self.host}:{port} ({len(message)} bytes)")
        except OSError as e:
            # UDP tiene un límite práctico de ~64 KB por datagram
            print(f"[UDP] Error enviando {tag or 'paquete'}: {e}  "
                  f"(payload demasiado grande; considera enviar en partes)")
        except Exception as e:
            print(f"[UDP] Error enviando {tag or 'paquete'}: {e}")

    # =========================================================================
    #  Señal cruda en chunks
    # =========================================================================

    def send_signal_chunk(self, acc_chunk, gyr_chunk, sample_offset: int = 0):
        """
        Envía un chunk de muestras acc/gyr.

        Payload:
        {
            "type": "signal_chunk",
            "sample_offset": int,
            "n_samples": int,
            "acc_x", "acc_y", "acc_z": [float, ...],
            "gyr_x", "gyr_y", "gyr_z": [float, ...]
        }
        """
        acc = np.asarray(acc_chunk, dtype=float)
        gyr = np.asarray(gyr_chunk, dtype=float)
        payload = {
            "type":          "signal_chunk",
            "sample_offset": int(sample_offset),
            "n_samples":     int(len(acc)),
            "acc_x": acc[:, 0].tolist(),
            "acc_y": acc[:, 1].tolist(),
            "acc_z": acc[:, 2].tolist(),
            "gyr_x": gyr[:, 0].tolist(),
            "gyr_y": gyr[:, 1].tolist(),
            "gyr_z": gyr[:, 2].tolist(),
        }
        self._send_json(payload, self.signal_port, tag="signal_chunk")

    def send_signal_full(self, acc, gyr, fs: float, chunk_size: int = 500):
        """
        Envía toda la señal troceada en chunks de `chunk_size` muestras.
        Empieza con un paquete 'signal_header' y termina con 'signal_end'.
        """
        acc = np.asarray(acc, dtype=float)
        gyr = np.asarray(gyr, dtype=float)
        N = len(acc)

        self._send_json({
            "type": "signal_header",
            "fs": float(fs),
            "n_samples_total": int(N),
            "chunk_size": int(chunk_size),
        }, self.signal_port, tag="signal_header")

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            self.send_signal_chunk(acc[start:end], gyr[start:end],
                                   sample_offset=start)

        self._send_json({"type": "signal_end", "n_samples_total": int(N)},
                        self.signal_port, tag="signal_end")

    # =========================================================================
    #  Resultados: serialización
    # =========================================================================

    @staticmethod
    def _phase_to_dict(ph):
        return {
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
        }

    @classmethod
    def _lap_to_dict(cls, lap):
        return {
            "lap_idx":     lap.lap_idx,
            "bout_idx":    getattr(lap, "bout_idx", None),
            "stroke":      lap.stroke,
            "n_strokes":   lap.n_strokes,
            "stroke_rate": lap.stroke_rate,
            "n_kicks":     getattr(lap, "n_kicks",   0),
            "kick_rate":   getattr(lap, "kick_rate", 0.0),
            "time_5m":     lap.time_5m,
            "time_10m":    lap.time_10m,
            "time_15m":    lap.time_15m,
            "distance_m":  lap.distance_m,
            "swolf":       getattr(lap, "swolf", None),
            "phases":      [cls._phase_to_dict(ph) for ph in lap.phases],
        }

    @classmethod
    def _bout_to_dict(cls, bout):
        return {
            "bout_idx": bout.bout_idx,
            "laps":     [cls._lap_to_dict(lap) for lap in bout.laps],
        }

    # =========================================================================
    #  Resultados: envío
    # =========================================================================

    def send_swimming_results(self, results, json_path: str = ""):
        """
        Envía los resultados raw (bouts → laps → phases) con todos los
        campos nuevos (kicks, swolf, pitch, roll).
        """
        payload = {
            "type":      "swimming_results",
            "json_path": json_path,
            "bouts":     [self._bout_to_dict(b) for b in results.bouts],
        }
        self._send_json(payload, self.port, tag="swimming_results")

    def send_summaries(self, pipeline, results):
        """
        Calcula y envía los tres niveles de resumen (lap / bout / sesión)
        tal y como los consumen los gráficos de main_offline.py.
        """
        bout_sums = [pipeline.bout_summary(b) for b in results.bouts]
        lap_sums  = [ls for bs in bout_sums for ls in bs["lap_summaries"]]
        session   = pipeline.session_summary(results.bouts)

        payload = {
            "type":            "swimming_summaries",
            "session_summary": session,
            "bout_summaries":  bout_sums,
            "lap_summaries":   lap_sums,
        }
        self._send_json(payload, self.port, tag="swimming_summaries")

    # =========================================================================
    #  Bundle completo (lo que pide main_offline)
    # =========================================================================

    def send_session_bundle(self, pipeline, results,
                            acc_raw, gyr_raw, fs: float,
                            chunk_size: int = 500, json_path: str = ""):
        """
        Envía TODO lo necesario para reproducir los gráficos en Unity:

          1. signal_header + N × signal_chunk + signal_end (acc & gyr crudos)
          2. swimming_results  (bouts → laps → phases, con kicks/swolf/angles)
          3. swimming_summaries (session / bout / lap summaries)

        Los paquetes 1 viajan por signal_port; 2 y 3 van por port.
        """
        print("[UDP] ── Enviando bundle de sesión ──")
        self.send_signal_full(acc_raw, gyr_raw, fs, chunk_size=chunk_size)
        self.send_swimming_results(results, json_path=json_path)
        self.send_summaries(pipeline, results)
        print("[UDP] ── Bundle enviado ──")

    # =========================================================================
    #  Cierre
    # =========================================================================

    def close(self):
        self.server.close()
        print("[UDP] Socket closed")