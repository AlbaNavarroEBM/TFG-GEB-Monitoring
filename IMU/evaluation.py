"""
evaluate_detection.py
=====================
Evaluación cuantitativa de la detección de fases IMU frente al ground truth
del simulador.

Lee acc.npy / gyr.npy y el ground truth (gt_events.npz, gt_labels.npy),
ejecuta el preprocesado + DetectPhases.run() y compara.

Resultados guardados en output_evaluation/:
  · detection_metrics.csv   — precisión, recall, F1 y error temporal por evento
  · confusion_matrix.csv    — matriz de confusión por muestra
  · evaluation_report.txt   — informe completo en texto (lo mismo que se imprime)

Uso:
    python evaluate_detection.py
    (o pasar --acc/--gyr/--gt-events/--gt-labels/--outdir/--fs por línea de comandos)
"""

import os
import csv
import argparse
import datetime
import numpy as np

from src.preprocessing import PreprocessingIMU
from src.detect_phases import DetectPhases

BASE_FOLDER = r"IMU"
# Tipos de evento y tolerancia de emparejamiento (segundos).
EVENT_TOLERANCE_S = {
    "bout_starts":  2.0,
    "bout_ends":    2.0,
    "lap_starts":   1.5,
    "turn_starts":  1.0,
    "push_starts":  0.5,
    "glide_starts": 0.5,
    "uw_starts":    0.5,
    "swim_starts":  0.5,
}

CSV_COLS = ["event", "n_gt", "n_det", "tp", "fp", "fn",
            "precision", "recall", "f1",
            "mean_ms", "absmean_ms", "median_ms", "std_ms", "maxabs_ms"]

PHASES = ["rest", "push", "glide", "stpr", "swim", "turn"]


def match_events(gt_idx, det_idx, fs, tol_s):
    """Empareja índices detectados con reales por cercanía (greedy, con
    tolerancia). Devuelve métricas de detección y error temporal en ms."""
    gt  = sorted(int(x) for x in gt_idx if x is not None)
    det = sorted(int(x) for x in det_idx if x is not None)
    tol = int(round(tol_s * fs))

    used = set()
    errs_samples = []
    for g in gt:
        best_j, best_d = None, None
        for j, d in enumerate(det):
            if j in used:
                continue
            dist = abs(d - g)
            if dist <= tol and (best_d is None or dist < best_d):
                best_j, best_d = j, dist
        if best_j is not None:
            used.add(best_j)
            errs_samples.append(det[best_j] - g)   # + = detector tarde

    tp = len(errs_samples)
    fp = len(det) - tp
    fn = len(gt) - tp

    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec  = tp / (tp + fn) if (tp + fn) else float("nan")
    f1   = (2 * prec * rec / (prec + rec)
            if (prec == prec and rec == rec and (prec + rec) > 0) else float("nan"))

    errs_ms = np.array(errs_samples, dtype=float) / fs * 1000.0
    if len(errs_ms):
        stats = dict(
            mean_ms    = float(errs_ms.mean()),
            absmean_ms = float(np.abs(errs_ms).mean()),
            median_ms  = float(np.median(errs_ms)),
            std_ms     = float(errs_ms.std()),
            maxabs_ms  = float(np.abs(errs_ms).max()),
        )
    else:
        stats = dict(mean_ms=float("nan"), absmean_ms=float("nan"),
                     median_ms=float("nan"), std_ms=float("nan"),
                     maxabs_ms=float("nan"))

    return dict(n_gt=len(gt), n_det=len(det), tp=tp, fp=fp, fn=fn,
                precision=prec, recall=rec, f1=f1, **stats)


def densify_detection(det_output, N):
    """Convierte la salida dispersa del detector (índices de inicio) en una
    etiqueta densa por muestra, para la matriz de confusión."""
    key_to_label = {
        "push_starts":  "push",
        "glide_starts": "glide",
        "uw_starts":    "stpr",
        "swim_starts":  "swim",
        "turn_starts":  "turn",
    }
    events = []
    for k, lbl in key_to_label.items():
        for idx in det_output.get(k, []):
            if idx is not None:
                events.append((int(idx), lbl))
    events.sort()

    labels = np.array(["rest"] * N, dtype=object)
    for n, (idx, lbl) in enumerate(events):
        end = events[n + 1][0] if n + 1 < len(events) else N
        labels[idx:end] = lbl
    return labels


def confusion(gt_labels, det_labels, phases):
    idx = {p: i for i, p in enumerate(phases)}
    M = np.zeros((len(phases), len(phases)), dtype=int)
    for g, d in zip(gt_labels, det_labels):
        if g in idx and d in idx:
            M[idx[g], idx[d]] += 1
    acc = np.trace(M) / M.sum() if M.sum() else float("nan")
    return M, acc


def build_table_str(rows):
    """Reconstruye la tabla de detección como texto (para informe e impresión)."""
    lines = []
    lines.append("=" * 100)
    lines.append("  DETECTION ACCURACY  (vs simulator ground truth)")
    lines.append("=" * 100)
    lines.append(f"{'event':<13}{'GT':>4}{'Det':>5}{'TP':>4}{'FP':>4}{'FN':>4}"
                 f"{'Prec':>7}{'Rec':>7}{'F1':>7}"
                 f"{'mean(ms)':>10}{'|mean|':>8}{'median':>8}{'max|ms|':>9}")
    lines.append("-" * 100)
    for key, r in rows.items():
        lines.append(f"{key:<13}{r['n_gt']:>4}{r['n_det']:>5}{r['tp']:>4}{r['fp']:>4}"
                     f"{r['fn']:>4}{r['precision']:>7.2f}{r['recall']:>7.2f}{r['f1']:>7.2f}"
                     f"{r['mean_ms']:>10.1f}{r['absmean_ms']:>8.1f}"
                     f"{r['median_ms']:>8.1f}{r['maxabs_ms']:>9.1f}")
    lines.append("=" * 100)
    lines.append("  (mean+ = el detector marca el evento DESPUÉS del real)")
    lines.append("  tolerancias: " +
                 ", ".join(f"{k.split('_')[0]}={v}s" for k, v in EVENT_TOLERANCE_S.items()))
    return "\n".join(lines)


def build_confusion_str(M, acc_global, phases):
    lines = []
    lines.append("=" * 100)
    lines.append(f"  PER-SAMPLE CONFUSION MATRIX   (global accuracy = {acc_global:.3f})")
    lines.append("=" * 100)
    lines.append("  rows = ground truth | cols = detected")
    lines.append("           " + "".join(f"{p:>10}" for p in phases))
    for i, p in enumerate(phases):
        lines.append(f"  {p:<8}" + "".join(f"{M[i, j]:>10d}" for j in range(len(phases))))
    lines.append("=" * 100)
    return "\n".join(lines)


def save_results(outdir, rows, M, acc_global, phases, meta):
    os.makedirs(outdir, exist_ok=True)

    # 1) CSV de métricas de detección
    csv_path = os.path.join(outdir, "detection_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for key, r in rows.items():
            w.writerow([key] + [r[c] for c in CSV_COLS[1:]])

    # 2) CSV de la matriz de confusión
    cm_path = os.path.join(outdir, "confusion_matrix.csv")
    with open(cm_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gt\\det"] + phases)
        for i, p in enumerate(phases):
            w.writerow([p] + [int(M[i, j]) for j in range(len(phases))])

    # 3) Informe completo en texto
    rep_path = os.path.join(outdir, "evaluation_report.txt")
    with open(rep_path, "w") as f:
        f.write("IMU phase-detection evaluation report\n")
        f.write(f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        for k, v in meta.items():
            f.write(f"{k}: {v}\n")
        f.write("\n")
        f.write(build_table_str(rows) + "\n\n")
        f.write(build_confusion_str(M, acc_global, phases) + "\n")

    return csv_path, cm_path, rep_path


def main():
    ap = argparse.ArgumentParser()
    base = BASE_FOLDER
    ap.add_argument("--acc", default=os.path.join(base, "input_processing", "acc.npy"))
    ap.add_argument("--gyr", default=os.path.join(base, "input_processing", "gyr.npy"))
    ap.add_argument("--gt-events", default=os.path.join(base, "input_processing", "gt_events.npz"))
    ap.add_argument("--gt-labels", default=os.path.join(base, "input_processing", "gt_labels.npy"))
    ap.add_argument("--outdir", default=os.path.join(base, "output_evaluation"))
    ap.add_argument("--fs", type=float, default=50.0)
    # Preprocesado: mismos valores por defecto que MAIN.py
    ap.add_argument("--pre-cutoff", type=float, default=10.0)
    ap.add_argument("--pre-order", type=int, default=2)
    ap.add_argument("--der-cutoff", type=float, default=0.1)
    ap.add_argument("--der-order", type=int, default=2)
    args = ap.parse_args()

    acc = np.load(args.acc).astype(np.float64)
    gyr = np.load(args.gyr).astype(np.float64)
    gt_events = dict(np.load(args.gt_events, allow_pickle=True))
    gt_labels = np.load(args.gt_labels, allow_pickle=True)
    N = acc.shape[0]
    fs = args.fs

    # --- Preprocesado idéntico al del pipeline ---
    pre = PreprocessingIMU(fs=fs, nyquist_factor=0.5)
    prep = pre.run(acc, gyr,
                   pre_cutoff=args.pre_cutoff, pre_order=args.pre_order,
                   der_cutoff=args.der_cutoff, der_order=args.der_order)
    acc_filt, gyr_filt = prep["acc_filt"], prep["gyr_filt"]

    # --- Detección (parámetros por defecto de DetectPhases) ---
    det = DetectPhases(fs=fs)
    det.output = {k: [] for k in det.output}
    det_output = det.run(acc_filt, gyr_filt)

    # --- Métricas por evento ---
    rows = {}
    for key, tol in EVENT_TOLERANCE_S.items():
        rows[key] = match_events(list(gt_events.get(key, [])),
                                 list(det_output.get(key, [])), fs, tol)

    # --- Matriz de confusión por muestra ---
    det_labels = densify_detection(det_output, N)
    M, acc_global = confusion(gt_labels, det_labels, PHASES)

    # --- Imprimir ---
    table_str = build_table_str(rows)
    conf_str  = build_confusion_str(M, acc_global, PHASES)
    print("\n" + table_str)
    print("\n" + conf_str)

    # --- Guardar ---
    meta = {"acc": args.acc, "fs": fs, "n_samples": N,
            "duration_s": round(N / fs, 2)}
    csv_path, cm_path, rep_path = save_results(
        args.outdir, rows, M, acc_global, PHASES, meta)
    print(f"\nResultados guardados en {args.outdir}:")
    print(f"  · {os.path.basename(csv_path)}")
    print(f"  · {os.path.basename(cm_path)}")
    print(f"  · {os.path.basename(rep_path)}")


if __name__ == "__main__":
    main()