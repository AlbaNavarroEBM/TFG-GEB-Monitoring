"""
make_report_images.py
=====================
Genera dos PNG a partir de los CSV que produce evaluate_detection.py:
  · fig_detection_accuracy.png  — tabla de precisión/recall/error temporal
  · fig_confusion_matrix.png    — matriz de confusión por muestra (heatmap)
Pensado para pegar las imágenes directamente en el documento de Word.

Uso:
    python make_report_images.py
    (o ajustar OUTDIR a la carpeta donde están los CSV)
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")          # guarda a archivo sin abrir ventana.
                               # coméntala (#) si prefieres pop-up con plt.show()
import matplotlib.pyplot as plt

# Carpeta con los CSV de entrada y donde se guardarán los PNG
OUTDIR = r"IMU\output_evaluation"
DET_CSV  = os.path.join(OUTDIR, "detection_metrics.csv")
CONF_CSV = os.path.join(OUTDIR, "confusion_matrix.csv")

EVENT_LABEL = {
    "bout_starts": "Bout start", "bout_ends": "Bout end", "lap_starts": "Lap start",
    "turn_starts": "Turn start", "push_starts": "Push start", "glide_starts": "Glide start",
    "uw_starts": "Underwater start", "swim_starts": "Swim start",
}


def _i(x):
    """ms con 0 decimales, o — si nan."""
    return "—" if str(x).lower() == "nan" else f"{float(x):.0f}"


def render_detection(path):
    with open(DET_CSV, newline="") as f:
        rows = list(csv.DictReader(f))

    cols = ["Event", "GT", "Det", "TP", "FP", "FN", "Prec.", "Recall", "F1",
            "Mean\nerr (ms)", "Median\n(ms)", "Max |err|\n(ms)"]
    table = []
    for r in rows:
        f1 = "—" if r["f1"].lower() == "nan" else f"{float(r['f1']):.2f}"
        table.append([
            EVENT_LABEL.get(r["event"], r["event"]),
            r["n_gt"], r["n_det"], r["tp"], r["fp"], r["fn"],
            f"{float(r['precision']):.2f}", f"{float(r['recall']):.2f}", f1,
            _i(r["mean_ms"]), _i(r["median_ms"]), _i(r["maxabs_ms"]),
        ])

    fig, ax = plt.subplots(figsize=(13.5, 0.6 + 0.45 * (len(table) + 1)))
    ax.axis("off")
    t = ax.table(cellText=table, colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.6)
    t.auto_set_column_width(col=list(range(len(cols))))
    for j in range(len(cols)):
        c = t[0, j]
        c.set_facecolor("#2f5496")
        c.set_text_props(color="white", fontweight="bold")
    for i in range(1, len(table) + 1):
        for j in range(len(cols)):
            t[i, j].set_facecolor("#ffffff" if i % 2 else "#eef2f8")
    ax.set_title("Detection accuracy against the simulator ground truth",
                 fontweight="bold", pad=12, fontsize=12)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def render_confusion(path):
    phases, M = [], []
    with open(CONF_CSV, newline="") as f:
        rd = csv.reader(f)
        cols = next(rd)[1:]
        for row in rd:
            phases.append(row[0])
            M.append([int(x) for x in row[1:]])
    M = np.array(M)
    Mn = M / M.sum(axis=1, keepdims=True).clip(min=1)   # normalizada por fila

    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)));   ax.set_xticklabels(cols)
    ax.set_yticks(range(len(phases))); ax.set_yticklabels(phases)
    ax.set_xlabel("Detected phase", fontweight="bold")
    ax.set_ylabel("Ground-truth phase", fontweight="bold")
    acc = np.trace(M) / M.sum()
    ax.set_title(f"Per-sample confusion matrix (global accuracy = {acc:.1%})",
                 fontweight="bold", pad=12)
    for i in range(len(phases)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i, j]}\n{Mn[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if Mn[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row-normalised")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    render_detection(os.path.join(OUTDIR, "fig_detection_accuracy.png"))
    render_confusion(os.path.join(OUTDIR, "fig_confusion_matrix.png"))