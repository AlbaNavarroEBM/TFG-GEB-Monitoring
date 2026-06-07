"""
Swimming Analysis — Offline Entry Point
=======================================

Igual que main_ui.py pero:
  - SIN streaming (no depende de streaming_pipeline ni UnitySockets).
  - Con plots mejorados por lap, por bout y por sesión.
  - Parámetros configurables antes de ejecutar.

Ejecutar:  python main_offline.py
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import warnings

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

from src.pipeline import SwimmingPipeline, SwimmingResults, load_data
from src.unity_sockets_acc_gyr import UnitySockets


# ═══════════════════════════════════════════════════════════════════════════════
#  Paleta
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
#  Helpers UI
# ═══════════════════════════════════════════════════════════════════════════════

class ParamRow:
    def __init__(self, parent, row, label, default, width=9, tooltip=""):
        tk.Label(parent, text=label, anchor="w", width=30).grid(
            row=row, column=0, sticky="w", padx=6, pady=2)
        self.var = tk.StringVar(value=str(default))
        tk.Entry(parent, textvariable=self.var, width=width).grid(
            row=row, column=1, padx=6, pady=2)
        if tooltip:
            tk.Label(parent, text=tooltip, fg="gray", font=("", 8),
                     anchor="w").grid(row=row, column=2, sticky="w", padx=2)

    def get_float(self): return float(self.var.get())
    def get_int(self):   return int(float(self.var.get()))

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
    acc_raw  : np.ndarray       = None
    gyr_raw  : np.ndarray       = None
    fs       : float            = 50.0
    results  : SwimmingResults  = None
    pipeline : SwimmingPipeline = None
    targets  : list             = None

state = AppState()


# ═══════════════════════════════════════════════════════════════════════════════
#  Ventana 0 – Carga de datos
# ═══════════════════════════════════════════════════════════════════════════════

def load_data_window(root):
    win = tk.Toplevel(root)
    win.title("Carga de datos")
    win.resizable(False, False)
    win.grab_set()

    tk.Label(win, text="Swimming Analysis — Offline",
             font=("", 13, "bold"), fg="#2C3E50").pack(pady=(16, 4))
    tk.Label(win, text="Carga ACC (.npy) y GYR (.npy), o un CSV",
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

    def load_acc_npy():
        path = filedialog.askopenfilename(
            title="Selecciona ACC (.npy)", filetypes=[("NumPy", "*.npy")])
        if not path:
            return
        try:
            state.acc_raw = np.load(path)
            state.fs = float(fs_var.get())
            status_var.set(
                f"✓ ACC {state.acc_raw.shape}  │  GYR: "
                f"{'✓' if state.gyr_raw is not None else '—'}"
            )
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def load_gyr_npy():
        path = filedialog.askopenfilename(
            title="Selecciona GYR (.npy)", filetypes=[("NumPy", "*.npy")])
        if not path:
            return
        try:
            state.gyr_raw = np.load(path)
            state.fs = float(fs_var.get())
            status_var.set(
                f"✓ GYR {state.gyr_raw.shape}  │  ACC: "
                f"{'✓' if state.acc_raw is not None else '—'}"
            )
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def proceed():
        if state.acc_raw is None or state.gyr_raw is None:
            messagebox.showwarning("Atención", "Carga ACC y GYR primero.")
            return
        state.fs = float(fs_var.get())
        win.destroy()

    btn_frame = tk.Frame(win)
    btn_frame.pack(pady=10)
    tk.Button(btn_frame, text="📄  Cargar CSV",      command=load_csv,     width=18).grid(row=0, column=0, padx=4, pady=4)
    tk.Button(btn_frame, text="📂  Cargar ACC .npy", command=load_acc_npy, width=18).grid(row=1, column=0, padx=4, pady=4)
    tk.Button(btn_frame, text="📂  Cargar GYR .npy", command=load_gyr_npy, width=18).grid(row=1, column=1, padx=4, pady=4)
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
    pool_len = ParamRow(frame, r, "pool_length  (m)", 25.0,
                         tooltip="longitud real de la piscina"); r += 1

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

    section_label(frame, r, "── Distancias objetivo  (time_to_distance)"); r += 1
    d1 = ParamRow(frame, r, "Distancia 1 (m)",  5.0); r += 1
    d2 = ParamRow(frame, r, "Distancia 2 (m)", 10.0); r += 1
    d3 = ParamRow(frame, r, "Distancia 3 (m)", 15.0); r += 1

    section_label(frame, r, "── UDP · Unity"); r += 1
    udp_enabled = tk.BooleanVar(value=False)
    tk.Checkbutton(frame, text="Enviar datos a Unity por UDP",
                   variable=udp_enabled).grid(
        row=r, column=0, columnspan=3, sticky="w", padx=6, pady=4); r += 1
    udp_host   = ParamRow(frame, r, "Host UDP",    "127.0.0.1", width=15); r += 1
    udp_port   = ParamRow(frame, r, "Port resultados", 5005); r += 1
    udp_sport  = ParamRow(frame, r, "Port señal",      5006); r += 1
    udp_chunk  = ParamRow(frame, r, "Chunk size (muestras)", 500); r += 1

    def run():
        try:
            pipeline = SwimmingPipeline(
                fs            = state.fs,
                g_vector      = [gx.get_float(), gy.get_float(), gz.get_float()],
                pool_length_m = pool_len.get_float(),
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
            )

            state.pipeline = pipeline
            state.results  = pipeline.run(state.acc_raw, state.gyr_raw)
            state.targets  = [d1.get_float(), d2.get_float(), d3.get_float()]

            # ── Envío UDP a Unity (opcional) ──────────────────────────────
            if udp_enabled.get():
                try:
                    sock = UnitySockets(
                        host        = udp_host.var.get(),
                        port        = udp_port.get_int(),
                        signal_port = udp_sport.get_int(),
                    )
                    sock.send_session_bundle(
                        pipeline   = state.pipeline,
                        results    = state.results,
                        acc_raw    = state.acc_raw,
                        gyr_raw    = state.gyr_raw,
                        fs         = state.fs,
                        chunk_size = udp_chunk.get_int(),
                    )
                    sock.close()
                except Exception as udp_err:
                    messagebox.showwarning(
                        "UDP", f"No se pudieron enviar los datos por UDP:\n{udp_err}"
                    )

            win.destroy()
            plot_preprocessing()
            plot_phases()
            open_session_screen()
            open_lap_bars_screen()

        except Exception:
            import traceback
            messagebox.showerror("Error en el pipeline", traceback.format_exc())

    tk.Button(win, text="▶  Ejecutar Pipeline",
              command=run, bg="#2980B9", fg="white",
              font=("", 10, "bold"), width=32).pack(pady=12)

    win.wait_window()


# ═══════════════════════════════════════════════════════════════════════════════
#  Plot 1 – Preprocesado  (idéntico)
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
#  Plot 2 – Fases sobre señales  (idéntico, con SWOLF añadido en anotación)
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
                    swolf_txt = f"SWOLF {lap.swolf:.0f}" if lap.swolf is not None else ""
                    ax_last.text(
                        mid, y_ann,
                        f"Lap {lap.lap_idx+1}\n{lap.stroke or '—'}\n"
                        f"{lap.n_strokes} str\n{swolf_txt}",
                        ha="center", va="top", fontsize=6.5, color="#2C3E50",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  alpha=0.7, ec="#BDC3C7")
                    )

    plt.show(block=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _collect_summaries():
    """(lap_summaries_flat, bout_summaries, session_summary)."""
    pipe = state.pipeline
    lap_sums, bout_sums = [], []
    for bout in state.results.bouts:
        bs = pipe.bout_summary(bout)
        bout_sums.append(bs)
        lap_sums.extend(bs["lap_summaries"])
    sess = pipe.session_summary(state.results.bouts)
    return lap_sums, bout_sums, sess



# ═══════════════════════════════════════════════════════════════════════════════
#  Filtro de bouts (compartido por ambas pantallas)
# ═══════════════════════════════════════════════════════════════════════════════

def _bout_filter_frame(parent, bout_sums, on_change):
    """
    Construye un panel con un checkbutton por bout + "Todos / Ninguno".
    Devuelve una función get_selected() -> list[int] con los bout_idx activos.
    """
    frame = tk.LabelFrame(parent, text="Bouts a visualizar",
                          font=("", 9, "bold"), padx=8, pady=6)

    vars_ = {}
    for bs in bout_sums:
        idx = bs["bout_idx"]
        v = tk.BooleanVar(value=True)
        cb = tk.Checkbutton(
            frame, text=f"Bout {idx+1}  ({bs['n_laps']} laps)",
            variable=v, command=on_change, anchor="w"
        )
        cb.pack(fill="x", anchor="w")
        vars_[idx] = v

    def _select_all():
        for v in vars_.values():
            v.set(True)
        on_change()

    def _select_none():
        for v in vars_.values():
            v.set(False)
        on_change()

    btns = tk.Frame(frame)
    btns.pack(fill="x", pady=(6, 0))
    tk.Button(btns, text="Todos",   command=_select_all,  width=7).pack(side="left", padx=2)
    tk.Button(btns, text="Ninguno", command=_select_none, width=7).pack(side="left", padx=2)

    def get_selected():
        return [idx for idx, v in vars_.items() if v.get()]

    return frame, get_selected


# ═══════════════════════════════════════════════════════════════════════════════
#  Helper: selector de modo de filtro (todos / subconjunto / un lap)
# ═══════════════════════════════════════════════════════════════════════════════

def _scope_selector(parent, bout_sums, on_change):
    """
    Panel que devuelve uno de tres scopes:
      - "all_bouts"       : todos los bouts
      - "subset_bouts"    : subconjunto de bouts (usa checkboxes)
      - "single_lap"      : un único lap específico

    Devuelve (frame, get_scope) donde get_scope() ->
      {"mode": ..., "bout_idxs": [...], "lap_idx": int_or_None}
    """
    frame = tk.LabelFrame(parent, text="Ámbito de visualización",
                          font=("", 9, "bold"), padx=8, pady=6)

    mode_var = tk.StringVar(value="all_bouts")

    # Checkboxes por bout (para modo subset)
    bout_vars = {}
    bout_frame = tk.Frame(frame)
    for bs in bout_sums:
        idx = bs["bout_idx"]
        v = tk.BooleanVar(value=True)
        cb = tk.Checkbutton(
            bout_frame, text=f"Bout {idx+1}  ({bs['n_laps']} laps)",
            variable=v, command=lambda: on_change(), anchor="w"
        )
        cb.pack(fill="x", anchor="w")
        bout_vars[idx] = v

    # Combo de laps (para modo single_lap): construye lista de "Bout N / Lap M"
    lap_options = []   # list of (label, bout_idx, lap_idx)
    for bs in bout_sums:
        for ls in bs["lap_summaries"]:
            lap_options.append((
                f"Bout {bs['bout_idx']+1} / Lap {ls['lap_idx']+1}",
                bs["bout_idx"], ls["lap_idx"]
            ))
    lap_combo_var = tk.StringVar(value=lap_options[0][0] if lap_options else "")
    lap_frame = tk.Frame(frame)
    ttk.Combobox(lap_frame, textvariable=lap_combo_var,
                 values=[x[0] for x in lap_options],
                 state="readonly", width=26).pack(fill="x")

    def _update_visibility():
        bout_frame.pack_forget()
        lap_frame.pack_forget()
        if mode_var.get() == "subset_bouts":
            bout_frame.pack(fill="x", pady=(4, 0))
        elif mode_var.get() == "single_lap":
            lap_frame.pack(fill="x", pady=(4, 0))
        on_change()

    # Radio buttons
    tk.Radiobutton(frame, text="Todos los bouts", variable=mode_var,
                   value="all_bouts", anchor="w",
                   command=_update_visibility).pack(fill="x", anchor="w")
    tk.Radiobutton(frame, text="Subconjunto de bouts", variable=mode_var,
                   value="subset_bouts", anchor="w",
                   command=_update_visibility).pack(fill="x", anchor="w")
    tk.Radiobutton(frame, text="Un solo lap", variable=mode_var,
                   value="single_lap", anchor="w",
                   command=_update_visibility).pack(fill="x", anchor="w")

    # Callback al cambiar el lap del combo
    lap_combo_var.trace_add("write", lambda *_: on_change())

    def get_scope():
        mode = mode_var.get()
        if mode == "all_bouts":
            return {"mode": "all_bouts",
                    "bout_idxs": [bs["bout_idx"] for bs in bout_sums],
                    "lap_idx": None}
        elif mode == "subset_bouts":
            return {"mode": "subset_bouts",
                    "bout_idxs": [idx for idx, v in bout_vars.items() if v.get()],
                    "lap_idx": None}
        else:  # single_lap
            label = lap_combo_var.get()
            match = next((o for o in lap_options if o[0] == label), None)
            if match is None:
                return {"mode": "single_lap", "bout_idxs": [], "lap_idx": None}
            return {"mode": "single_lap",
                    "bout_idxs": [match[1]],
                    "lap_idx": match[2]}

    return frame, get_scope


# ═══════════════════════════════════════════════════════════════════════════════
#  Pantalla 1 — Resumen de sesión interactivo (3 pies + info)
#    · Pie de fases (click → info por fase)
#    · Pie de duración de bouts
#    · Pie de duración de laps
#    · Selector: todos los bouts / subconjunto / un solo lap
# ═══════════════════════════════════════════════════════════════════════════════

def open_session_screen():
    if state.results is None or state.pipeline is None:
        return
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    _, bout_sums, _ = _collect_summaries()
    if not bout_sums:
        return

    win = tk.Toplevel()
    win.title("Resumen de sesión")
    win.geometry("1300x780")

    left  = tk.Frame(win); left.pack(side="left",  fill="y", padx=8, pady=8)
    right = tk.Frame(win); right.pack(side="right", fill="both", expand=True)

    phase_order = ["push", "glide", "uw", "swim", "turn"]

    # Figura con 3 ejes (fases + bouts + laps)
    fig = Figure(figsize=(11, 7))
    ax_phases = fig.add_subplot(2, 2, 1)
    ax_bouts  = fig.add_subplot(2, 2, 2)
    ax_laps   = fig.add_subplot(2, 2, 3)
    canvas = FigureCanvasTkAgg(fig, master=right)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    info_frame = tk.LabelFrame(left, text="Información",
                               font=("", 9, "bold"), padx=8, pady=6)
    info_frame.pack(fill="x", pady=(10, 6))
    info_text = tk.Text(info_frame, width=40, height=14,
                        font=("Courier", 9), wrap="word")
    info_text.pack(fill="both", expand=True)
    info_text.configure(state="disabled")

    state_ui = {
        "phase_wedges": [],
        "phase_data":   {},
        "filtered":     None,
    }

    def _set_info(lines):
        info_text.configure(state="normal")
        info_text.delete("1.0", "end")
        info_text.insert("1.0", "\n".join(lines))
        info_text.configure(state="disabled")

    def _fmt(v, unit=""):
        return f"{v:.2f}{unit}" if v is not None else "—"

    def _gather(scope):
        """
        Devuelve (sess_like, bout_sums_sel, lap_sums_sel).
        Si es single_lap, sess_like es un summary 'sintético' del lap.
        """
        if scope["mode"] == "single_lap":
            # Buscar el lap
            bout_idx = scope["bout_idxs"][0] if scope["bout_idxs"] else None
            lap_idx  = scope["lap_idx"]
            if bout_idx is None or lap_idx is None:
                return None, [], []
            target_bout = next((b for b in state.results.bouts
                                if b.bout_idx == bout_idx), None)
            if target_bout is None:
                return None, [], []
            target_lap = next((l for l in target_bout.laps
                               if l.lap_idx == lap_idx), None)
            if target_lap is None:
                return None, [], []
            ls = state.pipeline.lap_summary(target_lap)
            # Convertimos el lap en un pseudo-summary compatible con los pies
            sess_like = {
                "n_bouts": 1,
                "n_laps_total": 1,
                "phase_duration_abs": ls["phase_duration_abs"],
                "phase_duration_rel": ls["phase_duration_rel"],
                "turn_duration": {
                    "mean": ls["phase_duration_abs"].get("turn"),
                    "min":  ls["phase_duration_abs"].get("turn"),
                    "max":  ls["phase_duration_abs"].get("turn"),
                },
                "lap_duration":  {"mean": ls["duration_s"], "min": ls["duration_s"]},
                "bout_duration": {"mean": ls["duration_s"], "min": ls["duration_s"]},
                "n_strokes":    ls["n_strokes"],
                "stroke_rate":  ls["stroke_rate"],
                "stroke_length":ls["stroke_length"],
                "stroke_index": ls["stroke_index"],
                "swolf":       {"mean": ls["swolf"], "min": ls["swolf"]},
            }
            return sess_like, [], [ls]

        # all_bouts / subset_bouts
        selected_bouts = [b for b in state.results.bouts
                          if b.bout_idx in scope["bout_idxs"]]
        if not selected_bouts:
            return None, [], []
        sess = state.pipeline.session_summary(selected_bouts)
        sel_bs = [state.pipeline.bout_summary(b) for b in selected_bouts]
        lap_sums = [ls for bs in sel_bs for ls in bs["lap_summaries"]]
        return sess, sel_bs, lap_sums

    def _redraw():
        scope = get_scope()
        sess, sel_bout_sums, lap_sums = _gather(scope)

        for ax in (ax_phases, ax_bouts, ax_laps):
            ax.clear()

        if sess is None:
            ax_phases.text(0.5, 0.5, "Sin selección",
                           ha="center", va="center", fontsize=11, color="#7F8C8D")
            for ax in (ax_phases, ax_bouts, ax_laps):
                ax.axis("off")
            _set_info(["(selecciona al menos un bout o un lap)"])
            canvas.draw_idle()
            state_ui["phase_wedges"] = []
            state_ui["phase_data"] = {}
            state_ui["filtered"] = None
            return

        state_ui["filtered"] = {
            "sess": sess, "bout_sums": sel_bout_sums, "lap_sums": lap_sums
        }

        # --- Pie de fases (clickable) ---
        phase_vals = [(sess["phase_duration_abs"].get(p) or 0.0) for p in phase_order]
        phase_rels = [(sess["phase_duration_rel"].get(p) or 0.0) for p in phase_order]
        phase_cols = [PHASE_COLORS.get(p, "#95A5A6") for p in phase_order]

        nonzero = [(p, v, r, c) for p, v, r, c
                   in zip(phase_order, phase_vals, phase_rels, phase_cols)
                   if v > 0]
        wedges = []
        phase_data = {}
        if nonzero:
            names, vals, rels, cols = zip(*nonzero)
            wedges, _ = ax_phases.pie(
                vals, colors=cols, startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5},
                labels=names, textprops={"fontsize": 9}
            )
            for w, name, v, r in zip(wedges, names, vals, rels):
                w.set_picker(True)
                phase_data[name] = {"duration_s": v, "rel_pct": r}
        ax_phases.set_title("Duración por fase\n(clic para detalles)", fontsize=10)
        state_ui["phase_wedges"] = list(wedges)
        state_ui["phase_data"]   = phase_data

        # --- Pie de bouts ---
        if scope["mode"] == "single_lap":
            ax_bouts.text(0.5, 0.5, "(Modo un solo lap)",
                          ha="center", va="center", fontsize=9, color="#7F8C8D")
            ax_bouts.axis("off")
        else:
            bout_durs = [(bs.get("duration_s") or 0.0) for bs in sel_bout_sums]
            bout_labels = [f"Bout {bs['bout_idx']+1}" for bs in sel_bout_sums]
            cmap = plt.cm.tab10
            bout_cols = [cmap(i % 10) for i in range(len(sel_bout_sums))]
            if sum(bout_durs) > 0:
                ax_bouts.pie(
                    bout_durs, colors=bout_cols, startangle=90,
                    wedgeprops={"edgecolor": "white", "linewidth": 1.5},
                    labels=[f"{l}\n{d:.0f}s" for l, d in zip(bout_labels, bout_durs)],
                    textprops={"fontsize": 9}
                )
        ax_bouts.set_title("Duración por bout", fontsize=10)

        # --- Pie de laps ---
        if scope["mode"] == "single_lap":
            ax_laps.text(0.5, 0.5, "(Modo un solo lap)",
                         ha="center", va="center", fontsize=9, color="#7F8C8D")
            ax_laps.axis("off")
        else:
            lap_durs   = [(ls.get("duration_s") or 0.0) for ls in lap_sums]
            lap_labels = [
                f"B{ls['bout_idx']+1}·L{ls['lap_idx']+1}"
                for ls in lap_sums
            ]
            # colorear cada lap por su bout
            cmap = plt.cm.tab10
            bout_to_color = {bs["bout_idx"]: cmap(i % 10)
                             for i, bs in enumerate(sel_bout_sums)}
            lap_cols = [bout_to_color.get(ls["bout_idx"], "#95A5A6")
                        for ls in lap_sums]
            if sum(lap_durs) > 0:
                ax_laps.pie(
                    lap_durs, colors=lap_cols, startangle=90,
                    wedgeprops={"edgecolor": "white", "linewidth": 1.0},
                    labels=[f"{l}\n{d:.0f}s" for l, d in zip(lap_labels, lap_durs)],
                    textprops={"fontsize": 7}
                )
        ax_laps.set_title("Duración por lap\n(color = bout)", fontsize=10)

        # --- Panel de texto (KPIs) ---
        swolf = sess.get("swolf") or {}
        lap_dur  = sess.get("lap_duration")  or {}
        bout_dur = sess.get("bout_duration") or {}
        lines = [
            f"Modo      : {scope['mode']}",
            f"Bouts     : {sess['n_bouts']}",
            f"Laps      : {sess['n_laps_total']}",
            "",
            f"SWOLF mean: {_fmt(swolf.get('mean'))}",
            f"SWOLF min : {_fmt(swolf.get('min'))}",
            "",
            f"Lap  mean : {_fmt(lap_dur.get('mean'), ' s')}",
            f"Lap  min  : {_fmt(lap_dur.get('min'),  ' s')}",
            "",
            f"Bout mean : {_fmt(bout_dur.get('mean'), ' s')}",
            f"Bout min  : {_fmt(bout_dur.get('min'),  ' s')}",
        ]
        _set_info(lines)

        fig.tight_layout()
        canvas.draw_idle()

    def _on_pick(event):
        artist = event.artist
        if artist not in state_ui["phase_wedges"]:
            return
        idx = state_ui["phase_wedges"].index(artist)
        names = list(state_ui["phase_data"].keys())
        if idx >= len(names):
            return
        name = names[idx]
        data = state_ui["phase_data"][name]
        sess = state_ui["filtered"]["sess"]

        lines = [
            f"Fase: {name.upper()}",
            "",
            f"Duración  : {_fmt(data['duration_s'], ' s')}",
            f"Porcentaje: {_fmt(data['rel_pct'], ' %')}",
        ]
        if name == "turn":
            td = sess.get("turn_duration") or {}
            lines += [
                "",
                f"Turn mean : {_fmt(td.get('mean'), ' s')}",
                f"Turn min  : {_fmt(td.get('min'),  ' s')}",
                f"Turn max  : {_fmt(td.get('max'),  ' s')}",
            ]
        elif name == "swim":
            lines += [
                "",
                f"# strokes     : {sess.get('n_strokes')}",
                f"Stroke rate   : {_fmt(sess.get('stroke_rate'),   ' str/s')}",
                f"Stroke length : {_fmt(sess.get('stroke_length'), ' m/str')}",
                f"Stroke index  : {_fmt(sess.get('stroke_index'),  ' m²/s')}",
            ]
        _set_info(lines)

    canvas.mpl_connect("pick_event", _on_pick)

    sf, get_scope = _scope_selector(left, bout_sums, on_change=_redraw)
    sf.pack(fill="x")

    _redraw()


# ═══════════════════════════════════════════════════════════════════════════════
#  Pantalla 2 — Barras por lap con métricas seleccionables (multi-select)
#    · Cada métrica se dibuja en su propio subplot
#    · Color de barra = color del bout
#    · Línea horizontal con la media
#    · #strokes y #kicks: barras + rate en eje Y derecho (línea)
#    · SWOLF: barras + líneas de duración y #strokes (desglose visual)
#    · Pitch / Roll: barras mean ± std (errorbar) + triángulo en el |max|
# ═══════════════════════════════════════════════════════════════════════════════

# Métricas disponibles: cada una se identifica por su label.
# Las "especiales" (#strokes, #kicks, SWOLF, pitch, roll) tienen su propio
# renderizador. El resto son barras simples.

_SIMPLE_METRICS = [
    ("Duración del lap (s)", lambda ls: ls.get("duration_s"),                  "Duración (s)"),
    ("Duración push (s)",    lambda ls: ls["phase_duration_abs"].get("push"),  "Duración (s)"),
    ("Duración glide (s)",   lambda ls: ls["phase_duration_abs"].get("glide"), "Duración (s)"),
    ("Duración uw (s)",      lambda ls: ls["phase_duration_abs"].get("uw"),    "Duración (s)"),
    ("Duración swim (s)",    lambda ls: ls["phase_duration_abs"].get("swim"),  "Duración (s)"),
]

_SPECIAL_METRICS = [
    "# strokes + rate",
    "# kicks + rate",
    "SWOLF (desglose)",
    "Pitch (mean ± std, max)",
    "Roll (mean ± std, max)",
]

_ALL_METRIC_LABELS = [m[0] for m in _SIMPLE_METRICS] + _SPECIAL_METRICS


def _render_simple(ax, lap_items, bout_to_color, label, extractor, ylabel):
    vals = [extractor(ls) or 0.0 for ls, _ in lap_items]
    colors = [bout_to_color[b] for _, b in lap_items]
    x = np.arange(len(lap_items))
    ax.bar(x, vals, color=colors, alpha=0.85)
    for xi, v in zip(x, vals):
        if v != 0:
            ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    _draw_mean_line(ax, vals)
    _common_axis(ax, lap_items, label, ylabel)


def _render_strokes(ax, lap_items, bout_to_color):
    vals  = [(ls.get("n_strokes") or 0)       for ls, _ in lap_items]
    rates = [(ls.get("stroke_rate") or 0.0)   for ls, _ in lap_items]
    colors = [bout_to_color[b] for _, b in lap_items]
    x = np.arange(len(lap_items))
    ax.bar(x, vals, color=colors, alpha=0.85, label="# strokes")
    for xi, v in zip(x, vals):
        if v:
            ax.text(xi, v, f"{v}", ha="center", va="bottom", fontsize=7)
    _draw_mean_line(ax, vals, label="media # strokes")

    ax2 = ax.twinx()
    ax2.plot(x, rates, color="#C0392B", marker="o", lw=1.5, label="stroke rate")
    ax2.set_ylabel("stroke rate (str/s)", fontsize=8, color="#C0392B")
    ax2.tick_params(axis="y", labelcolor="#C0392B", labelsize=7)
    _common_axis(ax, lap_items, "# strokes + rate", "# strokes")
    # leyenda combinada
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")


def _render_kicks(ax, lap_items, bout_to_color):
    vals  = [(ls.get("n_kicks") or 0)     for ls, _ in lap_items]
    rates = [(ls.get("kick_rate") or 0.0) for ls, _ in lap_items]
    colors = [bout_to_color[b] for _, b in lap_items]
    x = np.arange(len(lap_items))
    ax.bar(x, vals, color=colors, alpha=0.85, label="# kicks")
    for xi, v in zip(x, vals):
        if v:
            ax.text(xi, v, f"{v}", ha="center", va="bottom", fontsize=7)
    _draw_mean_line(ax, vals, label="media # kicks")

    ax2 = ax.twinx()
    ax2.plot(x, rates, color="#2980B9", marker="o", lw=1.5, label="kick rate")
    ax2.set_ylabel("kick rate (kick/s)", fontsize=8, color="#2980B9")
    ax2.tick_params(axis="y", labelcolor="#2980B9", labelsize=7)
    _common_axis(ax, lap_items, "# kicks + rate", "# kicks")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")


def _render_swolf(ax, lap_items, bout_to_color):
    """
    SWOLF = duración_lap_sin_turn + # strokes.
    Mostramos la barra SWOLF y superponemos dos líneas:
      · duración del lap (s)
      · n_strokes
    Así se ve visualmente de dónde sale cada SWOLF.
    """
    swolfs = [(ls.get("swolf")     or 0.0) for ls, _ in lap_items]
    durs   = [(ls.get("duration_s") or 0.0) for ls, _ in lap_items]
    # Duración sin turn (aprox) = duración_s menos turn si existe
    durs_no_turn = []
    for ls, _ in lap_items:
        total = ls.get("duration_s") or 0.0
        turn  = ls["phase_duration_abs"].get("turn") or 0.0
        durs_no_turn.append(max(0.0, total - turn))
    nstr   = [(ls.get("n_strokes") or 0)   for ls, _ in lap_items]
    colors = [bout_to_color[b] for _, b in lap_items]
    x = np.arange(len(lap_items))
    ax.bar(x, swolfs, color=colors, alpha=0.85, label="SWOLF")
    for xi, v in zip(x, swolfs):
        if v:
            ax.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    ax.plot(x, durs_no_turn, color="#16A085", marker="s", lw=1.5,
            label="duración sin turn (s)")
    ax.plot(x, nstr, color="#9B59B6", marker="^", lw=1.5,
            label="# strokes")
    _draw_mean_line(ax, swolfs, label="SWOLF medio")
    _common_axis(ax, lap_items, "SWOLF (desglose)", "SWOLF  /  s  /  strokes")
    ax.legend(fontsize=7, loc="upper left")


def _render_angle(ax, lap_items, bout_to_color, which, label):
    """which = 'pitch' o 'roll'."""
    means = [(ls[which].get("mean") or 0.0) for ls, _ in lap_items]
    stds  = [(ls[which].get("std")  or 0.0) for ls, _ in lap_items]
    maxs  = [(ls[which].get("max")  or 0.0) for ls, _ in lap_items]
    colors = [bout_to_color[b] for _, b in lap_items]
    x = np.arange(len(lap_items))
    ax.bar(x, means, color=colors, alpha=0.85,
           yerr=stds, capsize=4, ecolor="#2C3E50", label=f"{which} mean ± std")
    ax.scatter(x, maxs, marker="^", color="#000000", s=45, zorder=5,
               label=f"{which} |max|")
    _draw_mean_line(ax, means, label=f"media {which}")
    ax.axhline(0, color="gray", lw=0.5)
    _common_axis(ax, lap_items, label, f"{which.capitalize()} (°)")
    ax.legend(fontsize=7, loc="upper left")


def _draw_mean_line(ax, vals, label="media"):
    valid = [v for v in vals if v is not None]
    if not valid:
        return
    m = float(np.mean(valid))
    ax.axhline(m, color="#E74C3C", lw=1.2, ls="--", alpha=0.9,
               label=f"{label}: {m:.2f}")


def _common_axis(ax, lap_items, title, ylabel):
    x = np.arange(len(lap_items))
    x_labels = [f"L{ls['lap_idx']+1}" for ls, _ in lap_items]
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=7)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)


def open_lap_bars_screen():
    if state.results is None or state.pipeline is None:
        return
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    _, bout_sums, _ = _collect_summaries()
    if not bout_sums:
        return

    win = tk.Toplevel()
    win.title("Métricas por lap")
    win.geometry("1300x820")

    left  = tk.Frame(win); left.pack(side="left",  fill="y",      padx=8, pady=8)
    right = tk.Frame(win); right.pack(side="right", fill="both", expand=True)

    # --- Selector multi-métrica (listbox con selección múltiple) ---
    sel_frame = tk.LabelFrame(left, text="Métricas (selección múltiple)",
                              font=("", 9, "bold"), padx=8, pady=6)
    sel_frame.pack(fill="x")
    lb = tk.Listbox(sel_frame, selectmode="extended",
                    height=len(_ALL_METRIC_LABELS), exportselection=False,
                    font=("", 9))
    for lbl in _ALL_METRIC_LABELS:
        lb.insert("end", lbl)
    lb.selection_set(0)   # por defecto, la primera (duración del lap)
    lb.pack(fill="x")
    tk.Label(sel_frame,
             text="Ctrl/Shift + clic para varias",
             fg="gray", font=("", 8)).pack(anchor="w", pady=(2, 0))

    # Figura con grid dinámico
    fig = Figure(figsize=(11, 8))
    canvas = FigureCanvasTkAgg(fig, master=right)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    def _redraw():
        fig.clear()

        selected_idxs_lb = lb.curselection()
        if not selected_idxs_lb:
            ax = fig.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, "Sin métricas seleccionadas",
                    ha="center", va="center", fontsize=11, color="#7F8C8D")
            ax.axis("off")
            canvas.draw_idle()
            return

        selected_metrics = [_ALL_METRIC_LABELS[i] for i in selected_idxs_lb]

        # Recolectar laps de los bouts filtrados
        scope_bouts = get_selected()
        lap_items = []
        for bout in state.results.bouts:
            if bout.bout_idx not in scope_bouts:
                continue
            bs = state.pipeline.bout_summary(bout)
            for ls in bs["lap_summaries"]:
                lap_items.append((ls, bout.bout_idx))

        if not lap_items:
            ax = fig.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, "Sin bouts seleccionados",
                    ha="center", va="center", fontsize=11, color="#7F8C8D")
            ax.axis("off")
            canvas.draw_idle()
            return

        # Color por bout
        cmap = plt.cm.tab10
        bout_to_color = {idx: cmap(i % 10)
                         for i, idx in enumerate(sorted(scope_bouts))}

        # Layout de subplots: 1 o 2 columnas según nº de métricas
        n = len(selected_metrics)
        ncols = 1 if n == 1 else 2
        nrows = int(np.ceil(n / ncols))

        for i, metric_label in enumerate(selected_metrics):
            ax = fig.add_subplot(nrows, ncols, i + 1)

            # Despacho por tipo
            simple = next((m for m in _SIMPLE_METRICS if m[0] == metric_label),
                          None)
            if simple is not None:
                _, extractor, ylabel = simple
                _render_simple(ax, lap_items, bout_to_color,
                               metric_label, extractor, ylabel)
            elif metric_label == "# strokes + rate":
                _render_strokes(ax, lap_items, bout_to_color)
            elif metric_label == "# kicks + rate":
                _render_kicks(ax, lap_items, bout_to_color)
            elif metric_label == "SWOLF (desglose)":
                _render_swolf(ax, lap_items, bout_to_color)
            elif metric_label == "Pitch (mean ± std, max)":
                _render_angle(ax, lap_items, bout_to_color, "pitch",
                              "Pitch (mean ± std, |max|)")
            elif metric_label == "Roll (mean ± std, max)":
                _render_angle(ax, lap_items, bout_to_color, "roll",
                              "Roll (mean ± std, |max|)")

            # Leyenda de bouts (solo en el primero para no saturar)
            if i == 0:
                from matplotlib.patches import Patch
                handles = [Patch(facecolor=bout_to_color[b], label=f"Bout {b+1}")
                           for b in sorted(scope_bouts)]
                # añadir la leyenda de bouts además de la ya existente
                leg = ax.get_legend()
                if leg is not None:
                    existing = [(h, t.get_text()) for h, t
                                in zip(leg.legend_handles if hasattr(leg, "legend_handles")
                                       else leg.legendHandles, leg.get_texts())]
                    all_h = [h for h, _ in existing] + handles
                    all_l = [l for _, l in existing] + [f"Bout {b+1}" for b in sorted(scope_bouts)]
                    ax.legend(all_h, all_l, fontsize=6, loc="upper left", ncol=2)
                else:
                    ax.legend(handles=handles, fontsize=7, loc="upper left",
                              title="Bout", title_fontsize=7)

        fig.tight_layout()
        canvas.draw_idle()

    lb.bind("<<ListboxSelect>>", lambda e: _redraw())

    bf, get_selected = _bout_filter_frame(left, bout_sums, on_change=_redraw)
    bf.pack(fill="x", pady=(10, 0))

    _redraw()



def main():
    root = tk.Tk()
    root.withdraw()

    load_data_window(root)
    if state.acc_raw is None:
        print("No se cargaron datos. Saliendo.")
        root.destroy()
        return

    window_pipeline(root)
    if state.results is None:
        print("Pipeline cancelado. Saliendo.")
        root.destroy()
        return

    print("\n✓ Análisis completado. Cierra las ventanas de gráficos para salir.")
    root.mainloop()


if __name__ == "__main__":
    main()