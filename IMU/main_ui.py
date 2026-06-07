"""
Swimming Analysis - Interactive GUI (Pipeline-based)
=====================================================
Ejecutar:  python main_ui.py

Cambios respecto a la versión anterior (pasos 4+5):
  - run() en window_pipeline ya no llama compute_velocity_displacement global.
    La velocidad/desplazamiento viven dentro de cada LapResult/PhaseMetrics.
  - plot_preprocessing() ya no muestra acc_dynamic ni euler_angles globales
    (no existen); muestra acc_filt, gyr_filt y sus derivadas.
  - plot_metrics() ya no usa state.vel_det / state.displ_det globales.
    El plot de velocidad/desplazamiento se construye concatenando los arrays
    por lap almacenados en PhaseMetrics. El time-to-distance usa lap.time_5m etc.
  - JSON exportado actualizado para el nuevo dict de preprocessing.
  - start_streaming() sin cambios funcionales (ya adaptado en streaming_pipeline).
"""

import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import os
import json
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings("ignore")

from src.pipeline import SwimmingPipeline, SwimmingResults, load_data
from src.unity_sockets_acc_gyr import UnitySockets
from src.streaming_pipeline import StreamingPipeline, make_streaming_launcher


# ═══════════════════════════════════════════════════════════════════════════════
#  Paleta de colores por fase
# ═══════════════════════════════════════════════════════════════════════════════
PHASE_COLORS = {
    "push":     "#E74C3C",
    "glide":    "#3498DB",
    "uw":       "#9B59B6",
    "swim":     "#2ECC71",
    "turn":     "#F39C12",
    "full_lap": "#1ABC9C",
}
BOUT_ALPHA  = 0.08
PHASE_ALPHA = 0.25


# ═══════════════════════════════════════════════════════════════════════════════
#  Helpers UI  (sin cambios)
# ═══════════════════════════════════════════════════════════════════════════════

class ParamRow:
    def __init__(self, parent, row, label, default, width=9, tooltip=""):
        tk.Label(parent, text=label, anchor="w", width=30).grid(
            row=row, column=0, sticky="w", padx=6, pady=2)
        self.var = tk.StringVar(value=str(default))
        entry = tk.Entry(parent, textvariable=self.var, width=width)
        entry.grid(row=row, column=1, padx=6, pady=2)
        if tooltip:
            tk.Label(parent, text=tooltip, fg="gray", font=("", 8),
                     anchor="w").grid(row=row, column=2, sticky="w", padx=2)

    def get_float(self): return float(self.var.get())
    def get_int(self):   return int(float(self.var.get()))
    def get_bool(self):  return self.var.get().lower() in ("1", "true", "yes", "sí", "si")

class AxisSelector:
    def __init__(self, parent, row, label, default=0):
        tk.Label(parent, text=label, anchor="w", width=30).grid(
            row=row, column=0, sticky="w", padx=6, pady=2)
        self.var = tk.StringVar()
        cb = ttk.Combobox(parent, textvariable=self.var, width=7,
                          values=["0 – X", "1 – Y", "2 – Z"], state="readonly")
        cb.current(default)
        cb.grid(row=row, column=1, padx=6, pady=2)

    def get_int(self): return int(self.var.get()[0])

def section_label(parent, row, text, cols=3):
    tk.Label(parent, text=text, font=("", 9, "bold"),
             fg="#2C3E50", anchor="w").grid(
        row=row, column=0, columnspan=cols, sticky="w", padx=6, pady=(10, 2))


# ═══════════════════════════════════════════════════════════════════════════════
#  Estado global
# ═══════════════════════════════════════════════════════════════════════════════

class AppState:
    acc_raw  : np.ndarray      = None
    gyr_raw  : np.ndarray      = None
    acc_path : str             = None
    gyr_path : str             = None
    fs       : float           = 50.0
    results  : SwimmingResults = None
    targets  : list            = None   # distancias objetivo [5, 10, 15] m
    streaming_activate : bool  = False

state = AppState()


# ═══════════════════════════════════════════════════════════════════════════════
#  Ventana 0 – Carga de datos  (sin cambios)
# ═══════════════════════════════════════════════════════════════════════════════

def load_data_window(root):
    win = tk.Toplevel(root)
    win.title("Carga de datos")
    win.resizable(False, False)
    win.grab_set()

    tk.Label(win, text="Swimming Analysis Pipeline",
             font=("", 13, "bold"), fg="#2C3E50").pack(pady=(16, 4))
    tk.Label(win, text="Carga un archivo CSV / NPY o genera datos sintéticos",
             fg="gray").pack(pady=(0, 12))

    frame = tk.Frame(win)
    frame.pack(padx=20, pady=4)

    tk.Label(frame, text="Frecuencia de muestreo (Hz)", anchor="w",
             width=30).grid(row=0, column=0, sticky="w", padx=6, pady=4)
    fs_var = tk.StringVar(value="50")
    tk.Entry(frame, textvariable=fs_var, width=9).grid(row=0, column=1, padx=6)

    status_var = tk.StringVar(value="Sin datos cargados")
    tk.Label(win, textvariable=status_var, fg="#7F8C8D", font=("", 8)).pack()

    def load_csv():
        path = filedialog.askopenfilename(
            title="Selecciona CSV (col0=tiempo, 1-3=acc, 4-6=gyr)",
            filetypes=[("CSV", "*.csv"), ("Todos", "*.*")])
        if not path:
            return
        try:
            _, data = load_data(path)
            state.acc_raw = data[:, 0:3]
            state.gyr_raw = data[:, 3:6]
            state.fs = float(fs_var.get())
            status_var.set(f"✓ CSV  acc{state.acc_raw.shape}  gyr{state.gyr_raw.shape}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def load_npy():
        path_acc = filedialog.askopenfilename(
            title="Selecciona ACC (.npy)", filetypes=[("NumPy", "*.npy")])
        if not path_acc:
            return
        path_gyr = filedialog.askopenfilename(
            title="Selecciona GYR (.npy)", filetypes=[("NumPy", "*.npy")])
        if not path_gyr:
            return
        try:
            state.acc_raw  = np.load(path_acc)
            state.gyr_raw  = np.load(path_gyr)
            state.acc_path = path_acc
            state.gyr_path = path_gyr
            state.fs = float(fs_var.get())
            status_var.set(f"✓ NPY  acc{state.acc_raw.shape}  gyr{state.gyr_raw.shape}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def load_acc_npy():
        path = filedialog.askopenfilename(
            title="Selecciona ACC (.npy)", filetypes=[("NumPy", "*.npy")])
        if not path:
            return
        try:
            state.acc_raw  = np.load(path)
            state.acc_path = path
            state.fs = float(fs_var.get())
            status_var.set(f"✓ ACC  {state.acc_raw.shape}  |  GYR: {'✓' if state.gyr_raw is not None else '—'}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def load_gyr_npy():
        path = filedialog.askopenfilename(
            title="Selecciona GYR (.npy)", filetypes=[("NumPy", "*.npy")])
        if not path:
            return
        try:
            state.gyr_raw  = np.load(path)
            state.gyr_path = path
            state.fs = float(fs_var.get())
            status_var.set(f"✓ GYR  {state.gyr_raw.shape}  |  ACC: {'✓' if state.acc_raw is not None else '—'}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def synthetic():
        state.fs = float(fs_var.get())
        N = int(state.fs * 120)
        rng = np.random.default_rng(42)
        state.acc_raw = rng.standard_normal((N, 3)) * 9.81 * 0.3
        state.acc_raw[:, 1] += 9.81
        state.gyr_raw = rng.standard_normal((N, 3)) * 30
        status_var.set(f"✓ Sintético  acc{state.acc_raw.shape}  gyr{state.gyr_raw.shape}")

    def proceed():
        if state.acc_raw is None or state.gyr_raw is None:
            messagebox.showwarning("Atención", "Carga o genera datos primero.")
            return
        state.fs = float(fs_var.get())
        win.destroy()

    btn_frame = tk.Frame(win)
    btn_frame.pack(pady=10)
    tk.Button(btn_frame, text="📄  Cargar CSV",      command=load_csv,     width=16).grid(row=0, column=0, padx=4)
    tk.Button(btn_frame, text="📂  Cargar .npy",     command=load_npy,     width=16).grid(row=0, column=1, padx=4)
    tk.Button(btn_frame, text="📂  Cargar ACC .npy", command=load_acc_npy, width=16).grid(row=1, column=0, padx=4, pady=4)
    tk.Button(btn_frame, text="📂  Cargar GYR .npy", command=load_gyr_npy, width=16).grid(row=1, column=1, padx=4, pady=4)
    tk.Button(btn_frame, text="🎲  Sintéticos",      command=synthetic,    width=16).grid(row=0, column=2, padx=4)
    tk.Button(win, text="Continuar →", command=proceed,
              bg="#27AE60", fg="white", font=("", 10, "bold"),
              width=20).pack(pady=(4, 16))

    win.wait_window()


# ═══════════════════════════════════════════════════════════════════════════════
#  Ventana 1 – Parámetros del pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def window_pipeline(root):
    win = tk.Toplevel(root)
    win.title("Parámetros del Pipeline")
    win.resizable(False, False)
    win.grab_set()

    tk.Label(win, text="Parámetros del Pipeline",
             font=("", 11, "bold"), fg="#2C3E50").pack(pady=(12, 4))

    container = tk.Frame(win)
    container.pack(fill="both", expand=True, padx=4)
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

    section_label(frame, r, "── PreprocessingIMU"); r += 1
    pre_cutoff = ParamRow(frame, r, "pre_cutoff  (Hz)", 10.0, tooltip="suavizado acc & gyr"); r += 1
    pre_order  = ParamRow(frame, r, "pre_order",          2); r += 1
    der_cutoff = ParamRow(frame, r, "der_cutoff  (Hz)",  0.1, tooltip="filtro antes de gradient"); r += 1
    der_order  = ParamRow(frame, r, "der_order",          2); r += 1

    section_label(frame, r, "── DetectPhases · Bouts"); r += 1
    axis_bouts   = AxisSelector(frame, r, "axis_bouts",    default=1); r += 1
    cutoff_bouts = ParamRow(frame, r, "cutoff_bouts (Hz)", 0.1); r += 1
    order_bouts  = ParamRow(frame, r, "order_bouts",        2); r += 1
    TH_bouts_w   = ParamRow(frame, r, "TH_bouts_weight",   0.3, tooltip="frac max|deriv|"); r += 1

    section_label(frame, r, "── DetectPhases · Laps & Turns"); r += 1
    axis_laps     = AxisSelector(frame, r, "axis_laps_turns", default=0); r += 1
    TH_laps_w     = ParamRow(frame, r, "TH_laps_weight",   3.0, tooltip="media + k·std"); r += 1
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

    section_label(frame, r, "── Distancias objetivo  (time_to_distance)"); r += 1
    d1 = ParamRow(frame, r, "Distancia 1 (m)",  5.0); r += 1
    d2 = ParamRow(frame, r, "Distancia 2 (m)", 10.0); r += 1
    d3 = ParamRow(frame, r, "Distancia 3 (m)", 15.0); r += 1

    section_label(frame, r, "── UDP · Unity"); r += 1
    udp_enabled = tk.BooleanVar(value=True)
    tk.Checkbutton(frame, text="Enviar resultats per UDP a Unity",
                   variable=udp_enabled).grid(
        row=r, column=0, columnspan=3, sticky="w", padx=6, pady=4); r += 1
    udp_host = ParamRow(frame, r, "Host UDP", "127.0.0.1", width=15); r += 1
    udp_port = ParamRow(frame, r, "Port UDP", 5005); r += 1

    tk.Label(frame, text="JSON output path", anchor="w", width=30).grid(
        row=r, column=0, sticky="w", padx=6, pady=2)
    json_path_var = tk.StringVar(value=os.path.join(os.getcwd(), "swimming_data.json"))
    tk.Entry(frame, textvariable=json_path_var, width=38).grid(
        row=r, column=1, columnspan=2, padx=6, pady=2)

    def _browse_json():
        p = filedialog.asksaveasfilename(
            defaultextension=".json", filetypes=[("JSON", "*.json")],
            initialfile="swimming_data.json")
        if p:
            json_path_var.set(p)

    tk.Button(frame, text="…", command=_browse_json, width=3).grid(row=r, column=3, padx=2)
    r += 1

    # ── Botón Run ─────────────────────────────────────────────────────────────
    def run():
        try:
            pipeline = SwimmingPipeline(
                fs       = state.fs,
                g_vector = [gx.get_float(), gy.get_float(), gz.get_float()],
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
                forward_swim_axis      = fwd_axis.get_int(),
                cutoff_velocity_pre    = cutoff_vel_pre.get_float(),
                order_velocity_pre     = order_vel_pre.get_int(),
                cutoff_velocity_drift  = cutoff_drift.get_float(),
                order_velocity_drift   = order_drift.get_int(),
                correct_drift          = correct_drift.get(),
            )

            state.results = pipeline.run(state.acc_raw, state.gyr_raw)
            state.targets = [d1.get_float(), d2.get_float(), d3.get_float()]

            # ── Exportar JSON per a Unity ─────────────────────────────────────
            # preprocessing ara conté: acc_filt, acc_filt_der, gyr_filt, gyr_filt_der
            prep = state.results.preprocessing

            def _arr(a):
                return a.tolist() if a is not None else []

            signals_payload = {
                "fs": state.fs,
                "signals": {
                    "acc_filt"     : _arr(prep.get("acc_filt")),
                    "acc_filt_der" : _arr(prep.get("acc_filt_der")),
                    "gyr_filt"     : _arr(prep.get("gyr_filt")),
                    "gyr_filt_der" : _arr(prep.get("gyr_filt_der")),
                },
                "phases": {
                    "bout_starts": state.results.phase_map["bout_starts"],
                    "bout_ends"  : state.results.phase_map["bout_ends"],
                    "lap_starts" : state.results.phase_map["lap_starts"],
                    "turn_starts": state.results.phase_map["turn_starts"],
                },
                "bouts": [
                    {
                        "bout_idx": bout.bout_idx,
                        "laps": [
                            {
                                "lap_idx"    : lap.lap_idx,
                                "stroke"     : lap.stroke,
                                "n_strokes"  : lap.n_strokes,
                                "stroke_rate": lap.stroke_rate,
                                "time_5m"    : lap.time_5m,
                                "time_10m"   : lap.time_10m,
                                "time_15m"   : lap.time_15m,
                                "distance_m" : lap.distance_m,
                                "phases": [
                                    {
                                        "name"      : ph.name,
                                        "start"     : ph.start,
                                        "end"       : ph.end,
                                        "duration_s": ph.duration_s,
                                        "v_max"     : ph.v_max,
                                        "v_mean"    : ph.v_mean,
                                        "distance_m": ph.distance_m,
                                    }
                                    for ph in lap.phases
                                ],
                            }
                            for lap in bout.laps
                        ],
                    }
                    for bout in state.results.bouts
                ],
            }

            json_out_path = json_path_var.get()
            try:
                with open(json_out_path, "w", encoding="utf-8") as jf:
                    json.dump(signals_payload, jf)
                print(f"[JSON] Guardat a: {json_out_path}")
            except Exception as je:
                messagebox.showwarning("JSON", f"No s'ha pogut guardar el JSON:\n{je}")

            if udp_enabled.get():
                try:
                    sock = UnitySockets(host=udp_host.var.get(), port=udp_port.get_int())
                    sock.send_swimming_results(state.results, json_path=json_out_path)
                    sock.close()
                except Exception as udp_err:
                    messagebox.showwarning("UDP", f"No s'han pogut enviar les dades per UDP:\n{udp_err}")

            win.destroy()
            plot_preprocessing()
            plot_phases()
            plot_metrics()

        except Exception as e:
            import traceback
            messagebox.showerror("Error en el pipeline", traceback.format_exc())

    def start_streaming():
        if state.acc_path is None or state.gyr_path is None:
            messagebox.showwarning("Atenció", "Carrega fitxers .npy primer.")
            return

        params = dict(
            g_vector             = [gx.get_float(), gy.get_float(), gz.get_float()],
            pre_cutoff           = pre_cutoff.get_float(),
            pre_order            = pre_order.get_int(),
            der_cutoff           = der_cutoff.get_float(),
            der_order            = der_order.get_int(),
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
            forward_swim_axis      = fwd_axis.get_int(),
            cutoff_velocity_pre    = cutoff_vel_pre.get_float(),
            order_velocity_pre     = order_vel_pre.get_int(),
            cutoff_velocity_drift  = cutoff_drift.get_float(),
            order_velocity_drift   = order_drift.get_int(),
            correct_drift          = correct_drift.get(),
            realtime           = True,
            chunk_size         = 50,
            detection_interval = 250,
            udp_enabled        = udp_enabled.get(),
            udp_host           = udp_host.var.get(),
            udp_port           = udp_port.get_int(),
            json_path          = json_path_var.get(),
        )

        launcher = make_streaming_launcher(
            state                 = state,
            root                  = root,
            params                = params,
            plot_preprocessing_fn = plot_preprocessing,
            plot_phases_fn        = plot_phases,
            plot_metrics_fn       = plot_metrics,
        )
        state.streaming_activate = True
        state.targets = [d1.get_float(), d2.get_float(), d3.get_float()]
        win.destroy()
        launcher()

    tk.Button(win, text="▶  Ejecutar Pipeline (offline)",
              command=run, bg="#2980B9", fg="white",
              font=("", 10, "bold"), width=32).pack(pady=8)
    tk.Button(win, text="📡  Start Streaming (streaming)",
              command=start_streaming, bg="#27AE60", fg="white",
              font=("", 10, "bold"), width=32).pack(pady=(0, 14))

    win.wait_window()


# ═══════════════════════════════════════════════════════════════════════════════
#  Plot 1 – Preprocesado
#  Cambio: ya no existe acc_dynamic ni euler_angles globales.
#  Mostramos acc_filt, gyr_filt y sus derivadas (2 filas × 3 columnas).
# ═══════════════════════════════════════════════════════════════════════════════

def plot_preprocessing():
    if state.results is None or state.results.preprocessing is None:
        return
    p    = state.results.preprocessing
    t    = np.arange(len(p["acc_filt"])) / state.fs
    cols = ["#E74C3C", "#3498DB", "#2ECC71"]
    lbl  = ["X", "Y", "Z"]

    fig = plt.figure(figsize=(16, 8))
    fig.suptitle("Preprocesado IMU", fontsize=14, fontweight="bold")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    groups = [
        ("ACC filtrada  [m/s²]", p["acc_filt"],     0, 0),
        ("GYR filtrado  [°/s]",  p["gyr_filt"],     1, 0),
        ("Derivada ACC filt",    p["acc_filt_der"], 0, 1),
        ("Derivada GYR filt",    p["gyr_filt_der"], 1, 1),
    ]

    for title, data, row, col in groups:
        ax = fig.add_subplot(gs[row, col])
        for i in range(3):
            ax.plot(t, data[:, i], color=cols[i], lw=0.8, label=lbl[i], alpha=0.9)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        ax.set_xlabel("Tiempo (s)", fontsize=7)
        ax.tick_params(labelsize=7)

    # Normas calculadas aquí para el plot (no se guardan en state)
    ax_n1 = fig.add_subplot(gs[0, 2])
    ax_n1.plot(t, np.linalg.norm(p["acc_filt"], axis=1), color="#8E44AD", lw=0.9)
    ax_n1.set_title("‖ACC filt‖  [m/s²]", fontsize=9)
    ax_n1.set_xlabel("Tiempo (s)", fontsize=7)
    ax_n1.tick_params(labelsize=7)

    ax_n2 = fig.add_subplot(gs[1, 2])
    ax_n2.plot(t, np.linalg.norm(p["gyr_filt"], axis=1), color="#27AE60", lw=0.9)
    ax_n2.set_title("‖GYR filt‖  [°/s]", fontsize=9)
    ax_n2.set_xlabel("Tiempo (s)", fontsize=7)
    ax_n2.tick_params(labelsize=7)

    plt.show(block=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  Plot 2 – Fases sobre señales
#  Cambio: solo acc_filt y gyr_filt (ya no acc_dynamic ni euler_angles).
# ═══════════════════════════════════════════════════════════════════════════════

def plot_phases():
    if state.results is None or state.results.preprocessing is None:
        return
    res = state.results
    p   = res.preprocessing
    ph  = res.phase_map
    t   = np.arange(len(p["acc_filt"])) / state.fs

    signals = [
        ("ACC filt  [m/s²]", p["acc_filt"]),
        ("GYR filt  [°/s]",  p["gyr_filt"]),
    ]

    fig, axes = plt.subplots(len(signals), 1,
                             figsize=(16, 3.5 * len(signals)), sharex=True)
    if len(signals) == 1:
        axes = [axes]
    fig.suptitle("Señales con fases detectadas", fontsize=13, fontweight="bold")

    col3 = ["#E74C3C", "#3498DB", "#2ECC71"]

    for ax_i, (title, data) in enumerate(signals):
        ax = axes[ax_i]
        for ch in range(3):
            ax.plot(t, data[:, ch], color=col3[ch], lw=0.7,
                    label=["X", "Y", "Z"][ch], alpha=0.9)
        ax.set_ylabel(title, fontsize=8)
        ax.legend(fontsize=7, loc="upper right", ncol=3)
        ax.tick_params(labelsize=7)

        for bs, be in zip(ph["bout_starts"], ph["bout_ends"]):
            ax.axvspan(bs / state.fs, be / state.fs, color="#BDC3C7", alpha=BOUT_ALPHA)

        for bout in res.bouts:
            for lap in bout.laps:
                for ph_obj in lap.phases:
                    if ph_obj.start is not None and ph_obj.end is not None:
                        ax.axvspan(ph_obj.start / state.fs, ph_obj.end / state.fs,
                                   color=PHASE_COLORS.get(ph_obj.name, "#95A5A6"),
                                   alpha=PHASE_ALPHA)

        for ls in ph["lap_starts"]:
            ax.axvline(ls / state.fs, color="#E74C3C", lw=1.0, ls="--", alpha=0.8)
        for ts in ph["turn_starts"]:
            ax.axvline(ts / state.fs, color="#F39C12", lw=1.0, ls=":", alpha=0.8)

    axes[-1].set_xlabel("Tiempo (s)", fontsize=9)

    legend_patches = [Patch(facecolor=c, alpha=0.6, label=n) for n, c in PHASE_COLORS.items()]
    legend_patches += [
        Patch(facecolor="#BDC3C7", alpha=0.4, label="bout"),
        plt.Line2D([0], [0], color="#E74C3C", ls="--", label="lap start"),
        plt.Line2D([0], [0], color="#F39C12", ls=":",  label="turn start"),
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=len(legend_patches), fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.04, 1, 1])

    # Anotaciones stroke
    ax_last = axes[-1]
    for bout in res.bouts:
        for lap in bout.laps:
            if lap.phases:
                st = lap.phases[0].start
                en = lap.phases[-1].end
                if st is not None and en is not None:
                    mid  = (st + en) / 2 / state.fs
                    ylim = ax_last.get_ylim()
                    y_ann = ylim[1] * 0.85
                    ax_last.text(
                        mid, y_ann,
                        f"Lap {lap.lap_idx+1}\n{lap.stroke or '—'}\n"
                        f"{lap.n_strokes} str\n{lap.stroke_rate:.2f}/s",
                        ha="center", va="top", fontsize=6.5, color="#2C3E50",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="#BDC3C7")
                    )

    plt.show(block=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  Plot 3 – Métricas
#  Cambio principal: ya no hay state.vel_det / state.displ_det globales.
#  - Fig 1 (vel/displ): se reconstruye por segmentos de lap desde PhaseMetrics.
#    Cada fase tiene distance_m (incremento) y duration_s → velocidad media.
#    Se dibuja como barras apiladas por lap (no como señal continua).
#  - Fig 2 (barras por fase): igual que antes, desde PhaseMetrics.
#  - Fig 3 (time-to-distance + brazadas): usa lap.time_Xm directamente.
# ═══════════════════════════════════════════════════════════════════════════════

def plot_metrics():
    if state.results is None:
        return
    res     = state.results
    targets = state.targets or [5.0, 10.0, 15.0]

    all_laps = [lap for bout in res.bouts for lap in bout.laps]
    n_laps   = len(all_laps)
    if n_laps == 0:
        return

    phase_names = list(PHASE_COLORS.keys())

    # ── Fig 1: distancia y velocidad media por lap (barras) ──────────────────
    fig1, (ax_dist, ax_vel) = plt.subplots(1, 2, figsize=(14, 5))
    fig1.suptitle("Distancia y velocidad por lap", fontsize=13, fontweight="bold")

    x     = np.arange(n_laps)
    width = 0.8 / max(len(phase_names), 1)

    for pi, ph_name in enumerate(phase_names):
        offset = (pi - len(phase_names) / 2 + 0.5) * width
        dists  = []
        vmeans = []
        for lap in all_laps:
            ph_obj = next((p for p in lap.phases if p.name == ph_name), None)
            dists.append(ph_obj.distance_m or 0.0 if ph_obj else 0.0)
            vmeans.append(ph_obj.v_mean    or 0.0 if ph_obj else 0.0)
        color = PHASE_COLORS[ph_name]
        ax_dist.bar(x + offset, dists,  width * 0.9, color=color, alpha=0.8, label=ph_name)
        ax_vel.bar( x + offset, vmeans, width * 0.9, color=color, alpha=0.8, label=ph_name)

    for ax, ylabel in [(ax_dist, "Distancia fase (m)"), (ax_vel, "V media fase (m/s)")]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"Lap {i+1}" for i in range(n_laps)], fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, ncol=2)

    # Distancia total del lap encima de las barras de ax_dist
    lap_distances = [lap.distance_m or 0.0 for lap in all_laps]
    for xi, d in zip(x, lap_distances):
        ax_dist.text(xi, ax_dist.get_ylim()[1] * 0.02 if d == 0 else d,
                     f"{d:.1f}m", ha="center", va="bottom", fontsize=7, color="#2C3E50")

    fig1.tight_layout()

    # ── Fig 2: barras de métricas por fase y lap ──────────────────────────────
    metrics_labels = ["v_max (m/s)", "v_mean (m/s)", "dur (s)", "dist (m)"]
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 8))
    fig2.suptitle("Métricas por fase y lap", fontsize=13, fontweight="bold")

    def _get(lap, ph_name, key):
        for ph_obj in lap.phases:
            if ph_obj.name == ph_name:
                return {
                    "v_max" : ph_obj.v_max     or 0.0,
                    "v_mean": ph_obj.v_mean    or 0.0,
                    "dur"   : ph_obj.duration_s or 0.0,
                    "dist"  : ph_obj.distance_m or 0.0,
                }.get(key, 0.0)
        return 0.0

    for ax_i, (ax, key, label) in enumerate(
            zip(axes2.flat, ["v_max", "v_mean", "dur", "dist"], metrics_labels)):
        for pi, ph_name in enumerate(phase_names):
            vals   = [_get(lap, ph_name, key) for lap in all_laps]
            offset = (pi - len(phase_names) / 2 + 0.5) * width
            ax.bar(x + offset, vals, width * 0.9,
                   color=PHASE_COLORS[ph_name], alpha=0.8, label=ph_name)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Lap {i+1}" for i in range(n_laps)], fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.tick_params(labelsize=7)
        if ax_i == 0:
            ax.legend(fontsize=7, ncol=2)

    fig2.tight_layout()

    # ── Fig 3: time-to-distance + brazadas ───────────────────────────────────
    fig3, (ax_time, ax_stroke) = plt.subplots(1, 2, figsize=(14, 5))
    fig3.suptitle("Tiempos objetivo y análisis de brazadas",
                  fontsize=13, fontweight="bold")

    # Usamos los time_Xm almacenados directamente en LapResult
    target_keys = ["time_5m", "time_10m", "time_15m"]
    c3 = ["#E74C3C", "#3498DB", "#2ECC71"]
    w  = 0.8 / len(targets)

    for ti, (tgt_key, tgt_lbl) in enumerate(zip(target_keys, [f"{t:.0f}m" for t in targets])):
        vals   = [getattr(lap, tgt_key) or 0.0 for lap in all_laps]
        offset = (ti - len(targets) / 2 + 0.5) * w
        ax_time.bar(x + offset, vals, w * 0.9, color=c3[ti % 3], alpha=0.85, label=tgt_lbl)

    ax_time.set_xticks(x)
    ax_time.set_xticklabels([f"Lap {i+1}" for i in range(n_laps)], fontsize=8)
    ax_time.set_ylabel("Tiempo (s)", fontsize=8)
    ax_time.set_title("Tiempo para alcanzar distancia objetivo", fontsize=9)
    ax_time.legend(fontsize=8)
    ax_time.tick_params(labelsize=7)

    n_str_vals  = [lap.n_strokes   or 0   for lap in all_laps]
    str_rt_vals = [lap.stroke_rate or 0.0 for lap in all_laps]
    ax2b = ax_stroke.twinx()
    ax_stroke.bar(x - 0.2, n_str_vals,  0.35, color="#9B59B6", alpha=0.8, label="N° brazadas")
    ax2b.bar(     x + 0.2, str_rt_vals, 0.35, color="#F39C12", alpha=0.8, label="Stroke rate (str/s)")
    ax_stroke.set_xticks(x)
    ax_stroke.set_xticklabels(
        [f"Lap {i+1}\n{lap.stroke or '—'}" for i, lap in enumerate(all_laps)], fontsize=8)
    ax_stroke.set_ylabel("N° brazadas",       fontsize=8, color="#9B59B6")
    ax2b.set_ylabel(      "Stroke rate (str/s)", fontsize=8, color="#F39C12")
    ax_stroke.set_title("Brazadas y stroke rate por lap", fontsize=9)
    lines1, lbl1 = ax_stroke.get_legend_handles_labels()
    lines2, lbl2 = ax2b.get_legend_handles_labels()
    ax_stroke.legend(lines1 + lines2, lbl1 + lbl2, fontsize=8)
    ax_stroke.tick_params(labelsize=7)

    fig3.tight_layout()
    plt.show(block=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    root = tk.Tk()
    root.withdraw()

    load_data_window(root)
    if state.acc_raw is None:
        print("No se cargaron datos. Saliendo.")
        root.destroy()
        return

    window_pipeline(root)
    if state.results is None and not state.streaming_activate:
        print("Pipeline cancelado. Saliendo.")
        root.destroy()
        return

    print("\n✓ Análisis completado. Cierra las ventanas de gráficos para salir.")
    root.mainloop()


if __name__ == "__main__":
    main()