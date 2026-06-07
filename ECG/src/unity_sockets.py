import socket
import json


class UnitySockets():
    """
    Envia dades per UDP cap a Unity (o qualsevol receptor).

    INPUTS
    ------
    host : str (default = "127.0.0.1")
    port : int (default = 5005)
    signal_port : int (default = 5006)
        Port separat per als chunks de senyal en temps real.
        Usar un port diferent evita que els paquets de senyal bloquin
        els paquets de resultats de lap (que van al port principal).
    """

    def __init__(self, host="127.0.0.1", port=5005, signal_port=5006):
        self.host        = host
        self.port        = port
        self.signal_port = signal_port

        self.server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        print(f"[UDP] Sender inicialitzat → {self.host}:{self.port} "
              f"(signals → :{self.signal_port})")

    # ── ECG ───────────────────────────────────────────────────────────────────

    def send_ecg_data(self, data: dict):
        try:
            message = json.dumps(data).encode("utf-8")
            self.server.sendto(message, (self.host, self.port))
        except Exception as e:
            print(f"[UDP] Error enviant ECG: {e}")

    # ── Chunk de senyal en temps real ─────────────────────────────────────────

    def send_signal_chunk(self,
                          acc_chunk,      # np.ndarray (N, 3)  dades raw
                          gyr_chunk,      # np.ndarray (N, 3)  dades raw
                          sample_offset: int = 0):
        """
        Envia un chunk de mostres d'acc i gyr en temps real a Unity.

        Estructura del payload:
        {
            "type":          "signal_chunk",
            "sample_offset": int,   ← índex de la primera mostra del chunk
            "acc": [[ax, ay, az], ...],
            "gyr": [[gx, gy, gz], ...]
        }

        INPUTS
        ------
        acc_chunk      : np.ndarray (N, 3)
        gyr_chunk      : np.ndarray (N, 3)
        sample_offset  : índex global de la primera mostra del chunk
        """
        payload = {
            #"acc":           acc_chunk.tolist(),
            #"gyr":           gyr_chunk.tolist(),
            "type":          "signal_chunk",
            "sample_offset": sample_offset,
            "n_samples":     len(acc_chunk),
            # Enviem cada eix per separat com a array pla → JsonUtility ho suporta
            "acc_x": acc_chunk[:, 0].tolist(),
            "acc_y": acc_chunk[:, 1].tolist(),
            "acc_z": acc_chunk[:, 2].tolist(),
            "gyr_x": gyr_chunk[:, 0].tolist(),
            "gyr_y": gyr_chunk[:, 1].tolist(),
            "gyr_z": gyr_chunk[:, 2].tolist(),
        }
        try:
            message = json.dumps(payload).encode("utf-8")
            self.server.sendto(message, (self.host, self.signal_port))
        except Exception as e:
            print(f"[UDP] Error enviant signal_chunk: {e}")

    # ── Resultats de lap (fi de cada lap) ─────────────────────────────────────

    def send_swimming_results(self, results, json_path: str = ""):
        """
        Serialitza i envia els resultats del SwimmingPipeline per UDP.

        Estructura:
        {
            "type":      "swimming_results",
            "json_path": str,
            "bouts": [ { "bout_idx": int, "laps": [ { ... } ] } ]
        }
        """
        def _phase_to_dict(ph):
            return {
                "name":       ph.name,
                "start":      ph.start,
                "end":        ph.end,
                "duration_s": ph.duration_s,
                "v_max":      ph.v_max,
                "v_mean":     ph.v_mean,
                "distance_m": ph.distance_m,
            }

        def _lap_to_dict(lap):
            return {
                "lap_idx":     lap.lap_idx,
                "stroke":      lap.stroke,
                "n_strokes":   lap.n_strokes,
                "stroke_rate": lap.stroke_rate,
                "time_5m":     lap.time_5m,
                "time_10m":    lap.time_10m,
                "time_15m":    lap.time_15m,
                "distance_m":  lap.distance_m,
                "phases":      [_phase_to_dict(ph) for ph in lap.phases],
            }

        def _bout_to_dict(bout):
            return {
                "bout_idx": bout.bout_idx,
                "laps":     [_lap_to_dict(lap) for lap in bout.laps],
            }

        payload = {
            "type":      "swimming_results",
            "json_path": json_path,
            "bouts":     [_bout_to_dict(b) for b in results.bouts],
        }

        try:
            message = json.dumps(payload).encode("utf-8")
            self.server.sendto(message, (self.host, self.port))
            print(f"[UDP] Swimming results enviats → {self.host}:{self.port} "
                  f"({len(message)} bytes)")
        except Exception as e:
            print(f"[UDP] Error enviant swimming results: {e}")

    def close(self):
        self.server.close()
        print("[UDP] Socket closed")