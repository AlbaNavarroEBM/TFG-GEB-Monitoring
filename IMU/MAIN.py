"""
Swimming Analysis — Real-time Entry Point
=========================================

Igual que main_offline.py pero ejecuta el pipeline en modo STREAMING:
  · Carga acc.npy / gyr.npy como si llegaran en tiempo real a fs Hz.
  · Envía por UDP a Unity:
       - signal_chunk (acc, gyr) en tiempo real por udp_signal_port
       - swimming_results y lap_summary al cerrar cada lap
       - bout_summary al cerrar cada bout
       - session_summary al acabar
  · Cuando termina, muestra las mismas pantallas que main_offline:
       Plot 1, Plot 2, pantalla interactiva de sesión y pantalla de barras.

Ejecutar:  python main_realtime.py
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import threading
import warnings

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

from src.pipeline            import SwimmingPipeline, SwimmingResults
from src.streaming_pipeline  import StreamingPipeline


# ═══════════════════════════════════════════════════════════════════════════════
#  Reusamos los helpers y los plots de main_offline
#  (importamos directamente para evitar duplicar 800 líneas).
# ═══════════════════════════════════════════════════════════════════════════════

from main_offline import (
    PHASE_COLORS,
    ParamRow, AxisSelector, section_label,
    plot_preprocessing, plot_phases,
    open_session_screen, open_lap_bars_screen,
    _bout_filter_frame, _scope_selector,
    _collect_summaries,
)
# También el módulo entero para poder inyectar `state`
import main_offline as mo


# ═══════════════════════════════════════════════════════════════════════════════
#  Estado global (propio del realtime)
# ═══════════════════════════════════════════════════════════════════════════════

class AppState:
    acc_path          : str                = None
    gyr_path          : str                = None
    fs                : float              = 50.0
    results           : SwimmingResults    = None
    pipeline          : SwimmingPipeline   = None
    streaming_pipeline: StreamingPipeline  = None
    targets           : list               = None
    # Para compatibilidad con las pantallas importadas:
    acc_raw           : np.ndarray         = None
    gyr_raw           : np.ndarray         = None

state = AppState()


# ═══════════════════════════════════════════════════════════════════════════════
#  Ventana 0 — Carga de rutas .npy
# ═══════════════════════════════════════════════════════════════════════════════

def load_data_window(root):
    win = tk.Toplevel(root)
    win.title("Carga de datos (streaming)")
    win.resizable(False, False)
    win.grab_set()

    tk.Label(win, text="Swimming Analysis — Real-time",
             font=("", 13, "bold"), fg="#2C3E50").pack(pady=(16, 4))
    tk.Label(win, text="Selecciona acc.npy y gyr.npy; se reproducirán en tiempo real",
             fg="gray").pack(pady=(0, 12))

    frame = tk.Frame(win)
    frame.pack(padx=20, pady=4)

    tk.Label(frame, text="Frecuencia de muestreo (Hz)", anchor="w",
             width=30).grid(row=0, column=0, sticky="w", padx=6, pady=4)
    fs_var = tk.StringVar(value="50")
    tk.Entry(frame, textvariable=fs_var, width=9).grid(row=0, column=1, padx=6)

    status_var = tk.StringVar(value="Sin datos cargados")
    tk.Label(win, textvariable=status_var, fg="#7F8C8D", font=("", 8)).pack()

    def load_acc():
        p = filedialog.askopenfilename(
            title="Selecciona ACC (.npy)", filetypes=[("NumPy", "*.npy")]
        )
        if not p:
            return
        state.acc_path = p
        try:
            state.acc_raw = np.load(p)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        state.fs = float(fs_var.get())
        status_var.set(
            f"✓ ACC {state.acc_raw.shape}  │  GYR: "
            f"{'✓' if state.gyr_path else '—'}"
        )

    def load_gyr():
        p = filedialog.askopenfilename(
            title="Selecciona GYR (.npy)", filetypes=[("NumPy", "*.npy")]
        )
        if not p:
            return
        state.gyr_path = p
        try:
            state.gyr_raw = np.load(p)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        state.fs = float(fs_var.get())
        status_var.set(
            f"✓ GYR {state.gyr_raw.shape}  │  ACC: "
            f"{'✓' if state.acc_path else '—'}"
        )

    def proceed():
        if state.acc_path is None or state.gyr_path is None:
            messagebox.showwarning("Atención", "Carga ACC y GYR primero.")
            return
        state.fs = float(fs_var.get())
        win.destroy()

    btn_frame = tk.Frame(win); btn_frame.pack(pady=10)
    tk.Button(btn_frame, text="📂  Cargar ACC .npy", command=load_acc,
              width=20).grid(row=0, column=0, padx=4, pady=4)
    tk.Button(btn_frame, text="📂  Cargar GYR .npy", command=load_gyr,
              width=20).grid(row=0, column=1, padx=4, pady=4)
    tk.Button(win, text="Continuar →", command=proceed,
              bg="#27AE60", fg="white", font=("", 10, "bold"),
              width=20).pack(pady=(4, 16))
    win.wait_window()


# ═══════════════════════════════════════════════════════════════════════════════
#  Ventana 1 — Parámetros del pipeline (streaming)
# ═══════════════════════════════════════════════════════════════════════════════

def window_pipeline(root):
    win = tk.Toplevel(root)
    win.title("Parámetros del Pipeline (streaming)")
    win.resizable(False, False)
    win.grab_set()

    tk.Label(win, text="Parámetros del Pipeline (streaming)",
             font=("", 11, "bold"), fg="#2C3E50").pack(pady=(12, 4))

    container = tk.Frame(win); container.pack(fill="both", expand=True, padx=4)
    canvas = tk.Canvas(container, height=560)
    sb = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
    frame = tk.Frame(canvas)
    frame.bind("<Configure>",
               lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=frame, anchor="nw")
    canvas.configure(yscrollcommand=sb.set)
    canvas.pack(side="left", fill="both", expand=True, padx=8)
    sb.pack(side="right", fill="y")

    r = 0
    section_label(frame, r, "── General"); r += 1
    gx = ParamRow(frame, r, "g_vector  gravity x", 9.81); r += 1
    gy = ParamRow(frame, r, "g_vector  gravity y", 0.0);  r += 1
    gz = ParamRow(frame, r, "g_vector  gravity z", 0.0);  r += 1
    pool_len = ParamRow(frame, r, "pool_length  (m)", 25.0); r += 1

    section_label(frame, r, "── Streaming"); r += 1
    realtime = tk.BooleanVar(value=True)
    tk.Checkbutton(frame, text="realtime  (simular tiempo real)",
                   variable=realtime).grid(
        row=r, column=0, columnspan=3, sticky="w", padx=6, pady=4); r += 1
    chunk_size   = ParamRow(frame, r, "chunk_size (muestras)", 50); r += 1
    det_interval = ParamRow(frame, r, "detection_interval",    250); r += 1

    section_label(frame, r, "── PreprocessingIMU"); r += 1
    pre_cutoff = ParamRow(frame, r, "pre_cutoff  (Hz)", 10.0); r += 1
    pre_order  = ParamRow(frame, r, "pre_order",          2); r += 1
    der_cutoff = ParamRow(frame, r, "der_cutoff  (Hz)",  0.1); r += 1
    der_order  = ParamRow(frame, r, "der_order",          2); r += 1

    section_label(frame, r, "── DetectPhases · Bouts"); r += 1
    axis_bouts   = AxisSelector(frame, r, "axis_bouts",    default=1); r += 1
    cutoff_bouts = ParamRow(frame, r, "cutoff_bouts (Hz)", 0.1); r += 1
    order_bouts  = ParamRow(frame, r, "order_bouts",        2); r += 1
    TH_bouts_w   = ParamRow(frame, r, "TH_bouts_weight",   0.3); r += 1

    section_label(frame, r, "── DetectPhases · Laps & Turns"); r += 1
    axis_laps     = AxisSelector(frame, r, "axis_laps_turns", default=0); r += 1
    TH_laps_w     = ParamRow(frame, r, "TH_laps_weight",   3.0); r += 1
    THlap         = ParamRow(frame, r, "THlap  (0=weight)",  0); r += 1
    peak_dist_lap = ParamRow(frame, r, "peak_distance_lap (s)", 2.0); r += 1
    window_turn   = ParamRow(frame, r, "window_turn (s)",      2.0); r += 1

    section_label(frame, r, "── DetectPhases · Push / Glide / UW"); r += 1
    axis_back   = AxisSelector(frame, r, "axis_backstroke", default=0); r += 1
    axis_pguw   = AxisSelector(frame, r, "axis_pguw",       default=1); r += 1
    cutoff_pguw = ParamRow(frame, r, "cutoff_pguw (Hz)",    3.0); r += 1
    order_pguw  = ParamRow(frame, r, "order_pguw",           4); r += 1
    TH_push_w   = ParamRow(frame, r, "TH_push_weight",      2.0); r += 1

    section_label(frame, r, "── DetectPhases · Swim"); r += 1
    axis_swim      = AxisSelector(frame, r, "axis_swim",             default=1); r += 1
    window_swim_uw = ParamRow(frame, r, "window_swim_after_uw (s)", 10.0); r += 1
    peak_dist_swim = ParamRow(frame, r, "peak_distance_swim (s)",    0.3); r += 1
    peak_h_swim    = ParamRow(frame, r, "peak_height_swim",         20.0); r += 1

    section_label(frame, r, "── StrokeFunctions"); r += 1
    axis_stroke    = AxisSelector(frame, r, "axis_stroke",      default=0); r += 1
    crawl_back_ax  = AxisSelector(frame, r, "crawl_back_axis",  default=1); r += 1
    butt_breast_ax = AxisSelector(frame, r, "butt_breast_axis", default=2); r += 1
    pk_dist_stroke = ParamRow(frame, r, "peak_distance_stroke_weight", 0.5); r += 1
    TH_stroke_w    = ParamRow(frame, r, "TH_stroke_weight",           0.16); r += 1
    dist_pk_sc     = ParamRow(frame, r, "distance_peak_stroke_count",  0.5); r += 1
    prom_w         = ParamRow(frame, r, "prominence_weight",           0.2); r += 1

    section_label(frame, r, "── Kick detection (UW)"); r += 1
    kick_axis_sel = AxisSelector(frame, r, "kick_axis",              default=2); r += 1
    kick_dist_w   = ParamRow(frame, r, "kick_distance_weight (s)",    0.2); r += 1
    kick_prom_w   = ParamRow(frame, r, "kick_prominence_weight",      0.3); r += 1

    section_label(frame, r, "── ComputeMetrics"); r += 1
    fwd_axis       = AxisSelector(frame, r, "forward_swim_axis",      default=1); r += 1
    cutoff_vel_pre = ParamRow(frame, r, "cutoff_velocity_pre (Hz)",   5.0); r += 1
    order_vel_pre  = ParamRow(frame, r, "order_velocity_pre",          4); r += 1
    cutoff_drift   = ParamRow(frame, r, "cutoff_velocity_drift (Hz)", 0.05); r += 1
    order_drift    = ParamRow(frame, r, "order_velocity_drift",        2); r += 1
    correct_drift  = tk.BooleanVar(value=True)
    tk.Checkbutton(frame, text="correct_drift  (corrección lineal de drift)",
                   variable=correct_drift).grid(
        row=r, column=0, columnspan=3, sticky="w", padx=6, pady=4); r += 1

    section_label(frame, r, "── UDP · Unity"); r += 1
    udp_enabled = tk.BooleanVar(value=True)
    tk.Checkbutton(frame, text="Enviar datos a Unity por UDP (en vivo)",
                   variable=udp_enabled).grid(
        row=r, column=0, columnspan=3, sticky="w", padx=6, pady=4); r += 1
    udp_host  = ParamRow(frame, r, "Host UDP",    "127.0.0.1", width=15); r += 1
    udp_port  = ParamRow(frame, r, "Port resultados", 5005); r += 1
    udp_sport = ParamRow(frame, r, "Port señal",      5006); r += 1

    def run():
        try:
            sp = StreamingPipeline(
                acc_path           = state.acc_path,
                gyr_path           = state.gyr_path,
                fs                 = state.fs,
                g_vector           = [gx.get_float(), gy.get_float(), gz.get_float()],
                pool_length_m      = pool_len.get_float(),
                chunk_size         = chunk_size.get_int(),
                realtime           = realtime.get(),
                detection_interval = det_interval.get_int(),
                pre_cutoff = pre_cutoff.get_float(), pre_order = pre_order.get_int(),
                der_cutoff = der_cutoff.get_float(), der_order = der_order.get_int(),
                axis_bouts           = axis_bouts.get_int(),
                cutoff_bouts         = cutoff_bouts.get_float(),
                order_bouts          = order_bouts.get_int(),
                TH_bouts_weight      = TH_bouts_w.get_float(),
                axis_laps_turns      = axis_laps.get_int(),
                TH_laps_weight       = TH_laps_w.get_float(),
                THlap                = THlap.get_float(),
                peak_distance_lap    = peak_dist_lap.get_float(),
                window_turn          = window_turn.get_float(),
                axis_backstroke      = axis_back.get_int(),
                axis_pguw            = axis_pguw.get_int(),
                cutoff_pguw          = cutoff_pguw.get_float(),
                order_pguw           = order_pguw.get_int(),
                TH_push_weight       = TH_push_w.get_float(),
                axis_swim            = axis_swim.get_int(),
                window_swim_after_uw = window_swim_uw.get_float(),
                peak_distance_swim   = peak_dist_swim.get_float(),
                peak_height_swim     = peak_h_swim.get_float(),
                axis_stroke                         = axis_stroke.get_int(),
                crawl_back_axis                     = crawl_back_ax.get_int(),
                butt_breast_axis                    = butt_breast_ax.get_int(),
                peak_distance_stroke_weight         = pk_dist_stroke.get_float(),
                TH_stroke_weight                    = TH_stroke_w.get_float(),
                distance_peak_stroke_count          = dist_pk_sc.get_float(),
                prominence_weight_peak_stroke_count = prom_w.get_float(),
                kick_axis                           = kick_axis_sel.get_int(),
                kick_distance_weight                = kick_dist_w.get_float(),
                kick_prominence_weight              = kick_prom_w.get_float(),
                forward_swim_axis      = fwd_axis.get_int(),
                cutoff_velocity_pre    = cutoff_vel_pre.get_float(),
                order_velocity_pre     = order_vel_pre.get_int(),
                cutoff_velocity_drift  = cutoff_drift.get_float(),
                order_velocity_drift   = order_drift.get_int(),
                correct_drift          = correct_drift.get(),
                udp_enabled     = udp_enabled.get(),
                udp_host        = udp_host.var.get(),
                udp_port        = udp_port.get_int(),
                udp_signal_port = udp_sport.get_int(),
            )

            state.streaming_pipeline = sp
            state.pipeline           = sp._pipeline_ref   # para lap/bout/session_summary
            state.results            = sp.results
            state.targets            = [5.0, 10.0, 15.0]

            win.destroy()
            _run_streaming_and_plot(root)

        except Exception:
            import traceback
            messagebox.showerror("Error en el pipeline", traceback.format_exc())

    tk.Button(win, text="▶  Iniciar streaming (envía UDP en vivo)",
              command=run, bg="#C0392B", fg="white",
              font=("", 10, "bold"), width=40).pack(pady=12)

    win.wait_window()


# ═══════════════════════════════════════════════════════════════════════════════
#  Ventana de progreso + ejecución del streaming
# ═══════════════════════════════════════════════════════════════════════════════

def _run_streaming_and_plot(root):
    """
    Lanza el streaming en un thread, muestra una ventana de progreso y,
    al terminar, abre las cuatro pantallas (plots 1+2 + pantallas interactivas).
    """
    win = tk.Toplevel(root)
    win.title("Streaming en curso")
    win.geometry("460x220")

    tk.Label(win, text="Streaming en curso…",
             font=("", 12, "bold"), fg="#2C3E50").pack(pady=(18, 4))
    info_var = tk.StringVar(value="Enviando acc/gyr por UDP. Esperando laps…")
    tk.Label(win, textvariable=info_var, fg="#7F8C8D",
             wraplength=420, justify="left").pack(pady=6, padx=14)

    laps_done = tk.StringVar(value="Laps cerrados: 0")
    tk.Label(win, textvariable=laps_done, font=("Courier", 10)).pack(pady=6)

    stop_btn = tk.Button(win, text="Detener", bg="#E74C3C", fg="white",
                         font=("", 10, "bold"), width=18)
    stop_btn.pack(pady=12)

    sp = state.streaming_pipeline
    counter = {"n": 0}

    def _on_lap_ready(lap_result):
        counter["n"] += 1
        laps_done_var = (
            f"Laps cerrados: {counter['n']}  │  "
            f"último: Lap {lap_result.lap_idx+1} ({lap_result.stroke or '—'})"
        )
        root.after(0, lambda: laps_done.set(laps_done_var))

    # Inyectar el callback (lo hacemos aquí para que tenga acceso a root)
    sp._consumer.on_lap_ready = _on_lap_ready

    def _stop():
        try:
            sp.stop()
        except Exception:
            pass

    stop_btn.configure(command=_stop)

    def _runner():
        sp.start(block=True)
        # Al acabar, resultados están en sp.results
        state.results = sp.results

        # Recalcular preprocessing completo para los plots globales
        acc_buf, gyr_buf = sp.buffer.snapshot()
        try:
            prep = sp._lap_processor.preprocessor.run(
                acc_buf, gyr_buf, **sp._lap_processor.pre_kw
            )
            state.results.preprocessing = prep

            # phase_map para el plot 2
            detector = sp._lap_processor.detector
            detector.output = {k: [] for k in detector.output}
            phases = detector.run(prep["acc_filt"], prep["gyr_filt"])
            state.results.phase_map = phases
        except Exception as e:
            print(f"[main_realtime] Error post-procesando para plots: {e}")

        # Sincronizar el `state` del módulo main_offline con el nuestro
        # para que las pantallas importadas lean nuestro state.
        mo.state.results   = state.results
        mo.state.pipeline  = state.pipeline
        mo.state.acc_raw   = acc_buf
        mo.state.gyr_raw   = gyr_buf
        mo.state.fs        = state.fs
        mo.state.targets   = state.targets

        def _open_plots():
            info_var.set("Sesión finalizada. Abriendo gráficos…")
            plot_preprocessing()
            plot_phases()
            open_session_screen()
            open_lap_bars_screen()

        root.after(0, _open_plots)

    t = threading.Thread(target=_runner, daemon=True, name="StreamingRunner")
    t.start()


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    root = tk.Tk()
    root.withdraw()

    load_data_window(root)
    if state.acc_path is None or state.gyr_path is None:
        print("No se cargaron datos. Saliendo.")
        root.destroy()
        return

    window_pipeline(root)
    if state.streaming_pipeline is None:
        print("Streaming cancelado. Saliendo.")
        root.destroy()
        return

    print("\n✓ Streaming iniciado. Envío UDP activo.")
    root.mainloop()


if __name__ == "__main__":
    main()