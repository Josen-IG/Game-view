"""Validación A/B baseline vs candidato — Paso 5 (Game-view).

Compara corridas de tracking (baseline, candidato y, si existe,
reentrenado) contra la misma anotación humana, con las mismas
métricas de ``model_evaluation.py``. No reimplementa el matching:
toda la precisión/recall/FP/FN sale de
``model_evaluation.evaluate_tracking`` (y los eventos, de
``evaluate_events``). No inventa resultados: sin anotación humana
no se puede afirmar mejora porcentual; cobertura no es precisión.

Qué mide (por corrida, vía ``evaluate_tracking``):
- balón TP/FP/FN, precisión, recall y F1; jugadores TP/FP/FN,
  precisión y recall; error medio de posición del balón;
  cambios de ID observados; fotogramas anotados emparejados.
- el bloque ``ball_fidelity`` tal cual viene en el tracking
  (cobertura balón YOLO confirmado, huecos > 1 s, aislados
  rechazados, saltos imposibles rechazados, contadores YOLOv9).
  Un tracking anterior al Paso 1 no trae ese bloque: se reporta
  como no disponible, no se inventa.

Qué NO mide sin datos opcionales de Josenrique:
- Desglose de falsos positivos por tipo (logo, línea blanca, pie,
  duplicado, salto imposible, otro): solo existe si Josenrique
  clasifica a mano cada FP (como pide el kit del Paso 1). Sin ese
  archivo, el campo es ``{"status": "not_available", ...}``.
- Recall de balón diminuto: el balón en la anotación humana es un
  punto [x, y] sin tamaño, así que ``evaluate_tracking`` no lo da.
  Solo existe (a) a nivel de imagen con tamaño de caja, como en
  ``fixed_threshold_counts`` de ``retrain_experiment.py``
  (``tiny_tp``/``tiny_total`` por clase 0), o (b) si la anotación
  trae un tamaño opcional del balón (campo ``ball_size`` y
  similares, en píxeles a 960 de lado mayor, igual que
  ``fixed_threshold_counts``): diminuto si <= 10 px. Sin ninguno
  de los dos, el campo es ``{"status": "not_available", ...}``.

Criterios de aceptación propuestos (no resultados medidos; del
Paso 4, sobre el baseline 2026-11-17: balón precisión 0,652,
recall 0,70, FP balón 138, recall balón diminuto 0,668):
- precisión del balón claramente > 0,652;
- recall del balón no < 0,70;
- FP del balón -30% o más frente al baseline;
- mejor recall de balón diminuto que el baseline.
Cada criterio es "pass" / "fail" / "unknown" (sin datos para
medirlo). El veredicto global es "accepted" solo si TODOS los
criterios medibles pasan; "rejected" si alguno medible falla;
"blocked" si falta el ground truth o falta alguna corrida
(la corrida "baseline" es obligatoria como referencia).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from model_evaluation import evaluate_events, evaluate_tracking

# Criterios de aceptación propuestos (Paso 4). No son resultados.
BASELINE_BALL_PRECISION = 0.652
BASELINE_BALL_RECALL = 0.70
FP_REDUCTION_MIN_PCT = 30.0
# Umbral de balón diminuto: mismo que fixed_threshold_counts
# (retrain_experiment.py): lado máximo <= 10 px tras reescalar el
# lado mayor a 960.
TINY_MAX_PX_960 = 10
FP_TYPES = ("logo", "linea_blanca", "pie", "duplicado",
            "salto_imposible", "otro")
BALL_FIDELITY_KEYS = (
    "ball_yolo_confirmed_pct", "ball_yolo_confirmed_samples",
    "ball_interpolated_pct", "ball_kalman_pct",
    "ball_missing_pct", "gaps_over_1s", "isolated_rejected",
    "rejected_impossible_jumps", "yolov9_invoked",
    "yolov9_agreement", "yolov9_recovered",
    "yolov9_disagreement_rejected", "yolov9_invocation_rate_pct",
)
BALL_SIZE_KEYS = ("ball_size", "ball_size_px", "ball_size_px_960")
WARNING = ("Sin anotación humana no se puede afirmar mejora "
           "porcentual; cobertura no es precisión.")

NOT_AVAILABLE_FP_TYPES = {
    "status": "not_available",
    "reason": "requiere clasificación manual de Josenrique",
}
NOT_AVAILABLE_TINY = {
    "status": "not_available",
    "reason": ("sin tamaño de caja del balón: ni ball_size en la "
               "anotación ni informe fixed_threshold_counts"),
}


def _not_available(reason):
    return {"status": "not_available", "reason": reason}


def load_json(path, what):
    """Lee un JSON o falla con un error claro (no inventa datos)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe {what}: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{what} no es JSON válido ({path}): {exc}") from exc


def extract_ball_fidelity(tracking):
    """Bloque ball_fidelity tal cual, o no disponible si no existe.

    Un tracking anterior al Paso 1 no trae el bloque: se reporta
    como no disponible en vez de inventar ceros.
    """
    block = (tracking or {}).get("ball_fidelity")
    if not isinstance(block, dict):
        return _not_available(
            "tracking sin bloque ball_fidelity (anterior al Paso 1)")
    out = {"status": "available"}
    for key in BALL_FIDELITY_KEYS:
        out[key] = block.get(key)
    if "version" in block:
        out["version"] = block.get("version")
    return out


def _tiny_from_fixed_threshold(report):
    """Extrae tiny_tp/tiny_total/tiny_recall (clase 0) de un informe
    de fixed_threshold_counts (retrain_experiment.py)."""
    if not isinstance(report, dict):
        return None
    classes = report.get("classes")
    if isinstance(classes, dict):
        cls0 = classes.get("0") or classes.get(0)
    elif "0" in report:
        cls0 = report.get("0")
    elif "tiny_tp" in report or "tiny_total" in report:
        cls0 = report
    else:
        cls0 = None
    if not isinstance(cls0, dict):
        return None
    tiny_total = cls0.get("tiny_total")
    if tiny_total is None:
        return None
    tiny_tp = cls0.get("tiny_tp", 0)
    tiny_recall = cls0.get("tiny_recall")
    if tiny_recall is None and tiny_total:
        tiny_recall = tiny_tp / tiny_total
    return {"tiny_tp": tiny_tp, "tiny_total": tiny_total,
            "tiny_recall": tiny_recall,
            "source": "fixed_threshold_counts",
            "tiny_definition": report.get(
                "tiny_definition",
                "maximum box side <=10 pixels after longest-side "
                "resize to 960")}


def _tiny_from_ground_truth(ground_truth, tracking):
    """Recall de balón diminuto desde ball_size en la anotación.

    Reutiliza evaluate_tracking sobre un ground truth filtrado a
    los fotogramas con balón diminuto (ball_size <= 10 px a 960):
    el recall del balón sobre ese subconjunto ES el recall de
    balón diminuto. No reimplementa el matching.
    """
    tiny_frames = []
    for frame in ground_truth.get("frames", []):
        size = None
        for key in BALL_SIZE_KEYS:
            if frame.get(key) is not None:
                size = frame.get(key)
                break
        if size is None or frame.get("ball") is None:
            continue
        try:
            size = float(size)
        except (TypeError, ValueError):
            continue
        if size <= TINY_MAX_PX_960:
            tiny_frames.append(frame)
    if not tiny_frames:
        return None
    sub_gt = dict(ground_truth)
    sub_gt["frames"] = tiny_frames
    result = evaluate_tracking(sub_gt, tracking)
    ball = result["ball"]
    return {"tiny_tp": ball["tp"], "tiny_total": ball["tp"] + ball["fn"],
            "tiny_recall": ball["recall"],
            "source": "ground_truth_ball_size",
            "tiny_definition": (
                f"ball_size <= {TINY_MAX_PX_960} px (lado mayor a 960) "
                "en la anotación humana"),
            "tiny_frames": len(tiny_frames)}


def summarize_tiny(ground_truth, tracking, tiny_report=None):
    """Recall de balón diminuto para una corrida, o not_available.

    Prioridad: ball_size en la anotación (mide la corrida en el
    mismo clip) y, si no lo hay, el informe fixed_threshold_counts
    de esa corrida. ``tiny_report`` es el informe de esa corrida
    (o None).
    """
    from_gt = _tiny_from_ground_truth(ground_truth, tracking)
    if from_gt is not None:
        return {"status": "available", **from_gt}
    if tiny_report is not None:
        parsed = _tiny_from_fixed_threshold(tiny_report)
        if parsed is not None:
            return {"status": "available", **parsed}
    return dict(NOT_AVAILABLE_TINY)


def normalize_tiny_reports(tiny_report):
    """Normaliza el informe(s) de balón diminuto a {corrida: informe}.

    Acepta un dict {corrida: informe fixed_threshold_counts} o un
    único informe con campo "run" que diga a qué corrida pertenece.
    Un único informe sin "run" es ambiguo: falla en vez de
    atribuirlo a una corrida que no es.
    """
    if tiny_report is None:
        return {}
    if not isinstance(tiny_report, dict):
        raise ValueError("tiny_report debe ser un dict JSON")
    if "classes" in tiny_report or "tiny_tp" in tiny_report:
        run = tiny_report.get("run")
        if not run:
            raise ValueError(
                "tiny_report es un único informe fixed_threshold_counts "
                "sin campo 'run': pasa un dict {corrida: informe} o "
                "añade \"run\": \"baseline\" / \"candidate\" / "
                "\"retrained\" al informe.")
        return {run: tiny_report}
    return dict(tiny_report)


def normalize_fp_types(fp_types):
    """Normaliza la clasificación manual de FP a {corrida: [entradas]}.

    Acepta {corrida: [{t, type}, ...]} o {"runs": {...}}. Cada
    entrada necesita instante ``t`` y ``type`` entre los tipos
    admitidos; si no, falla en vez de inventar un tipo.
    """
    if fp_types is None:
        return {}
    if not isinstance(fp_types, dict):
        raise ValueError("fp_types debe ser un dict JSON")
    runs = fp_types.get("runs") if "runs" in fp_types else fp_types
    if not isinstance(runs, dict):
        raise ValueError("fp_types debe ser {corrida: [{t, type}, ...]}")
    out = {}
    for run, entries in runs.items():
        if not isinstance(entries, list):
            raise ValueError(f"fp_types[{run!r}] debe ser una lista")
        clean = []
        for entry in entries:
            if not isinstance(entry, dict) or "t" not in entry \
                    or "type" not in entry:
                raise ValueError(
                    f"fp_types[{run!r}]: cada entrada necesita 't' y "
                    "'type'")
            if entry["type"] not in FP_TYPES:
                raise ValueError(
                    f"fp_types[{run!r}]: tipo {entry['type']!r} no "
                    f"admitido; usa uno de {list(FP_TYPES)}")
            clean.append({"t": entry["t"], "type": entry["type"]})
        out[run] = clean
    return out


def summarize_fp_types(entries, total_fp):
    """Tally de FP por tipo para una corrida (clasificación manual)."""
    if entries is None:
        return dict(NOT_AVAILABLE_FP_TYPES)
    counts = {kind: 0 for kind in FP_TYPES}
    for entry in entries:
        counts[entry["type"]] += 1
    classified = len(entries)
    return {"status": "available", "counts": counts,
            "total_classified": classified,
            "total_fp": total_fp,
            "unclassified_fp": max(0, total_fp - classified)}


def evaluate_run(ground_truth, tracking, fp_entries=None,
                 tiny_report=None):
    """Métricas de una corrida vía model_evaluation (sin reinventar)."""
    tracking_eval = evaluate_tracking(ground_truth, tracking)
    return {
        "tracking": tracking_eval,
        "events": evaluate_events(ground_truth, tracking),
        "ball": tracking_eval["ball"],
        "players": tracking_eval["players"],
        "ball_position_mae_image_u":
            tracking_eval["ball_position_mae_image_u"],
        "id_switches_observed": tracking_eval["id_switches_observed"],
        "matched_tracking_frames":
            tracking_eval["matched_tracking_frames"],
        "annotated_frames": tracking_eval["annotated_frames"],
        "ball_fidelity": extract_ball_fidelity(tracking),
        "fp_by_type": summarize_fp_types(
            fp_entries, tracking_eval["ball"]["fp"]),
        "tiny_ball": summarize_tiny(ground_truth, tracking, tiny_report),
    }


def _criterion(name, status, candidate_value, baseline_value, detail):
    return {"criterion": name, "status": status,
            "candidate": candidate_value, "baseline": baseline_value,
            "detail": detail}


def _evaluate_criteria(baseline_run, candidate_run):
    """Los 4 criterios propuestos, comparando candidato vs baseline."""
    base_ball = baseline_run["ball"]
    cand_ball = candidate_run["ball"]
    criteria = {}

    precision = cand_ball["precision"]
    if precision is None:
        criteria["ball_precision"] = _criterion(
            "ball_precision", "unknown", None, BASELINE_BALL_PRECISION,
            "sin precisión medible (sin TP ni FP de balón)")
    elif precision > BASELINE_BALL_PRECISION:
        criteria["ball_precision"] = _criterion(
            "ball_precision", "pass", precision, BASELINE_BALL_PRECISION,
            f"precisión {precision:.3f} > {BASELINE_BALL_PRECISION}")
    else:
        criteria["ball_precision"] = _criterion(
            "ball_precision", "fail", precision, BASELINE_BALL_PRECISION,
            f"precisión {precision:.3f} no supera {BASELINE_BALL_PRECISION}")

    recall = cand_ball["recall"]
    if recall is None:
        criteria["ball_recall"] = _criterion(
            "ball_recall", "unknown", None, BASELINE_BALL_RECALL,
            "sin recall medible (sin balón anotado)")
    elif recall >= BASELINE_BALL_RECALL:
        criteria["ball_recall"] = _criterion(
            "ball_recall", "pass", recall, BASELINE_BALL_RECALL,
            f"recall {recall:.3f} >= {BASELINE_BALL_RECALL}")
    else:
        criteria["ball_recall"] = _criterion(
            "ball_recall", "fail", recall, BASELINE_BALL_RECALL,
            f"recall {recall:.3f} < {BASELINE_BALL_RECALL}")

    base_fp = base_ball["fp"]
    cand_fp = cand_ball["fp"]
    if base_fp == 0 and cand_fp == 0:
        criteria["ball_fp_reduction"] = _criterion(
            "ball_fp_reduction", "unknown", 0, 0,
            "sin FP de balón en ninguna corrida: reducción no medible")
    elif base_fp == 0:
        criteria["ball_fp_reduction"] = _criterion(
            "ball_fp_reduction", "fail", cand_fp, base_fp,
            f"FP de balón {base_fp} -> {cand_fp}: aparecen FP nuevos")
    else:
        reduction = 100.0 * (base_fp - cand_fp) / base_fp
        if reduction >= FP_REDUCTION_MIN_PCT:
            status = "pass"
            detail = (f"FP de balón {base_fp} -> {cand_fp} "
                      f"(-{reduction:.1f}%, >= -{FP_REDUCTION_MIN_PCT:.0f}%)")
        else:
            status = "fail"
            detail = (f"FP de balón {base_fp} -> {cand_fp} "
                      f"(-{reduction:.1f}%, < -{FP_REDUCTION_MIN_PCT:.0f}%)")
        criteria["ball_fp_reduction"] = _criterion(
            "ball_fp_reduction", status, cand_fp, base_fp, detail)
        criteria["ball_fp_reduction"]["reduction_pct"] = round(reduction, 1)

    base_tiny = baseline_run["tiny_ball"]
    cand_tiny = candidate_run["tiny_ball"]
    base_recall = (base_tiny.get("tiny_recall")
                   if base_tiny.get("status") == "available" else None)
    cand_recall = (cand_tiny.get("tiny_recall")
                   if cand_tiny.get("status") == "available" else None)
    if cand_recall is None or base_recall is None:
        criteria["tiny_ball_recall"] = _criterion(
            "tiny_ball_recall", "unknown", cand_recall, base_recall,
            "sin recall de balón diminuto en baseline o candidato "
            "(falta ball_size en la anotación o informe "
            "fixed_threshold_counts)")
    elif cand_recall > base_recall:
        criteria["tiny_ball_recall"] = _criterion(
            "tiny_ball_recall", "pass", cand_recall, base_recall,
            f"recall balón diminuto {cand_recall:.3f} > {base_recall:.3f}")
    else:
        criteria["tiny_ball_recall"] = _criterion(
            "tiny_ball_recall", "fail", cand_recall, base_recall,
            f"recall balón diminuto {cand_recall:.3f} no supera "
            f"{base_recall:.3f}")
    return criteria


def compare_runs(ground_truth, trackings, fp_types=None,
                 tiny_report=None):
    """Compara corridas contra la misma anotación humana.

    ``ground_truth``: dict con "frames" anotados (formato de
    model_evaluation.py / plantilla de anotaciones). ``trackings``:
    dict nombre -> tracking dict (export_tracking_json); la corrida
    "baseline" es obligatoria. ``fp_types``: clasificación manual
    de FP por corrida (o None). ``tiny_report``: informe(s)
    fixed_threshold_counts por corrida (o None).
    """
    if not isinstance(ground_truth, dict) \
            or not isinstance(ground_truth.get("frames"), list) \
            or not ground_truth["frames"]:
        raise ValueError(
            "Ground truth vacío o sin fotogramas anotados: sin "
            "anotación humana no se puede afirmar mejora porcentual.")
    if not isinstance(trackings, dict) or not trackings:
        raise ValueError("Falta al menos una corrida de tracking")
    fp_by_run = normalize_fp_types(fp_types)
    tiny_by_run = normalize_tiny_reports(tiny_report)

    runs = {}
    for name, tracking in trackings.items():
        if not isinstance(tracking, dict):
            raise ValueError(f"Tracking {name!r} no es un dict JSON")
        runs[name] = evaluate_run(
            ground_truth, tracking,
            fp_entries=fp_by_run.get(name),
            tiny_report=tiny_by_run.get(name))

    verdicts = {}
    blocked_reason = None
    if "baseline" not in runs:
        blocked_reason = ("falta la corrida 'baseline' como referencia: "
                          "sin baseline no hay comparación A/B")
    candidates = [n for n in runs if n != "baseline"]
    if not candidates:
        blocked_reason = blocked_reason or (
            "no hay ninguna corrida candidata que comparar con el "
            "baseline")
    global_verdict = "blocked" if blocked_reason else None
    for name in candidates:
        if blocked_reason:
            verdicts[name] = {"verdict": "blocked",
                              "reason": blocked_reason, "criteria": {}}
            continue
        criteria = _evaluate_criteria(runs["baseline"], runs[name])
        statuses = [c["status"] for c in criteria.values()]
        if "fail" in statuses:
            verdict = "rejected"
        elif "pass" in statuses:
            verdict = "accepted"
        else:
            verdict = "blocked"
        verdicts[name] = {"verdict": verdict, "criteria": criteria,
                          "reason": None if verdict != "blocked" else
                          "ningún criterio medible"}
    if global_verdict is None:
        if any(v["verdict"] == "rejected" for v in verdicts.values()):
            global_verdict = "rejected"
        elif verdicts and all(v["verdict"] == "accepted"
                              for v in verdicts.values()):
            global_verdict = "accepted"
        else:
            global_verdict = "blocked"
    return {
        "status": "blocked" if global_verdict == "blocked" else "ok",
        "blocked_reason": blocked_reason,
        "warning": WARNING,
        "criteria_reference": {
            "ball_precision_gt": BASELINE_BALL_PRECISION,
            "ball_recall_min": BASELINE_BALL_RECALL,
            "ball_fp_reduction_min_pct": FP_REDUCTION_MIN_PCT,
            "tiny_ball_threshold_px_960": TINY_MAX_PX_960,
            "note": ("Criterios propuestos (Paso 4), no resultados "
                     "medidos."),
        },
        "runs": runs,
        "verdicts": verdicts,
        "verdict": global_verdict,
    }


def _fmt(value, digits=3):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "—"


def render_markdown(report):
    """Informe .md legible, con la advertencia y las limitaciones."""
    lines = ["# Validación A/B — balón (Paso 5, Game-view)", "",
             f"> {WARNING}", ""]
    lines.append(f"**Veredicto global: {report['verdict']}**")
    if report.get("blocked_reason"):
        lines.append(f"**Bloqueado:** {report['blocked_reason']}")
    lines.append("")
    ref = report["criteria_reference"]
    lines.append("## Criterios de aceptación propuestos")
    lines.append("")
    lines.append(f"- Precisión del balón claramente > "
                 f"{ref['ball_precision_gt']} (baseline 2026-11-17).")
    lines.append(f"- Recall del balón no < {ref['ball_recall_min']}.")
    lines.append(f"- FP del balón -{ref['ball_fp_reduction_min_pct']:.0f}% "
                 "o más frente al baseline.")
    lines.append("- Mejor recall de balón diminuto que el baseline.")
    lines.append("")
    lines.append("## Tabla comparativa")
    lines.append("")
    lines.append("| Corrida | Balón P | Balón R | Balón F1 | FP balón | "
                 "FN balón | Jug. P | Jug. R | Error balón | ID switches | "
                 "Fotog. emparejados |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, run in report["runs"].items():
        ball, players = run["ball"], run["players"]
        lines.append(
            f"| {name} | {_fmt(ball['precision'])} | "
            f"{_fmt(ball['recall'])} | {_fmt(ball['f1'])} | "
            f"{ball['fp']} | {ball['fn']} | "
            f"{_fmt(players['precision'])} | {_fmt(players['recall'])} | "
            f"{_fmt(run['ball_position_mae_image_u'])} | "
            f"{run['id_switches_observed']} | "
            f"{run['matched_tracking_frames']}/{run['annotated_frames']} |")
    lines.append("")
    lines.append("## Fidelidad del balón (cobertura, no precisión)")
    lines.append("")
    for name, run in report["runs"].items():
        fid = run["ball_fidelity"]
        if fid.get("status") != "available":
            lines.append(f"- **{name}**: no disponible "
                         f"({fid.get('reason')})")
            continue
        lines.append(
            f"- **{name}**: YOLO confirmado "
            f"{fid.get('ball_yolo_confirmed_pct')}% "
            f"({fid.get('ball_yolo_confirmed_samples')} muestras), "
            f"huecos > 1 s: {fid.get('gaps_over_1s')}, aislados "
            f"rechazados: {fid.get('isolated_rejected')}, saltos "
            f"imposibles: {fid.get('rejected_impossible_jumps')}, "
            f"YOLOv9 recuperados: {fid.get('yolov9_recovered')}, "
            f"desacuerdos rechazados: "
            f"{fid.get('yolov9_disagreement_rejected')}, tasa "
            f"invocación YOLOv9: "
            f"{fid.get('yolov9_invocation_rate_pct')}%")
    lines.append("")
    lines.append("## FP por tipo (solo con clasificación manual)")
    lines.append("")
    for name, run in report["runs"].items():
        fp = run["fp_by_type"]
        if fp.get("status") != "available":
            lines.append(f"- **{name}**: no disponible "
                         f"({fp.get('reason')})")
        else:
            counts = ", ".join(f"{k}: {v}"
                               for k, v in fp["counts"].items())
            lines.append(f"- **{name}**: clasificados "
                         f"{fp['total_classified']}/{fp['total_fp']} "
                         f"FP ({counts}); sin clasificar: "
                         f"{fp['unclassified_fp']}")
    lines.append("")
    lines.append("## Balón diminuto")
    lines.append("")
    for name, run in report["runs"].items():
        tiny = run["tiny_ball"]
        if tiny.get("status") != "available":
            lines.append(f"- **{name}**: no disponible "
                         f"({tiny.get('reason')})")
        else:
            lines.append(f"- **{name}**: recall "
                         f"{_fmt(tiny.get('tiny_recall'))} "
                         f"({tiny.get('tiny_tp')}/{tiny.get('tiny_total')}), "
                         f"fuente: {tiny.get('source')}")
    lines.append("")
    lines.append("## Veredictos por candidato")
    lines.append("")
    for name, verdict in report["verdicts"].items():
        lines.append(f"### {name}: {verdict['verdict']}")
        if verdict.get("reason"):
            lines.append(f"- {verdict['reason']}")
        for key, crit in verdict.get("criteria", {}).items():
            lines.append(f"- {key}: **{crit['status']}** — "
                         f"{crit['detail']}")
        lines.append("")
    lines.append("## Limitaciones")
    lines.append("")
    lines.append("- Sin anotación humana no se puede afirmar mejora "
                 "porcentual; cobertura no es precisión.")
    lines.append("- El desglose de FP por tipo solo existe si "
                 "Josenrique clasifica cada FP a mano; sin ese archivo "
                 "se reporta como no disponible, nunca se inventa.")
    lines.append("- El recall de balón diminuto solo existe a nivel de "
                 "imagen con tamaño de caja (fixed_threshold_counts) o "
                 "con ball_size en la anotación; el balón anotado como "
                 "punto no tiene tamaño.")
    lines.append("- Los cambios de ID solo se observan en los instantes "
                 "anotados; no son métricas MOT/HOTA oficiales.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validación A/B baseline vs candidato (Paso 5). "
                    "Requiere anotación humana; sin ella falla, no "
                    "inventa un informe.")
    parser.add_argument("--ground-truth", required=True,
                        help="Anotación humana (anotaciones_balon.json)")
    parser.add_argument("--baseline", required=True,
                        help="Tracking JSON de la corrida baseline")
    parser.add_argument("--candidate", required=True,
                        help="Tracking JSON de la corrida candidata")
    parser.add_argument("--retrained",
                        help="Tracking JSON de la corrida reentrenada "
                             "(opcional)")
    parser.add_argument("--fp-types",
                        help="JSON con la clasificación manual de FP "
                             "por corrida (opcional)")
    parser.add_argument("--tiny-report",
                        help="JSON con informe(s) fixed_threshold_counts "
                             "por corrida (opcional)")
    parser.add_argument("--output", required=True,
                        help="Informe JSON de salida")
    parser.add_argument("--report",
                        help="Informe Markdown de salida (opcional)")
    args = parser.parse_args(argv)
    try:
        ground_truth = load_json(args.ground_truth, "ground truth")
        trackings = {
            "baseline": load_json(args.baseline, "tracking baseline"),
            "candidate": load_json(args.candidate, "tracking candidato"),
        }
        if args.retrained:
            trackings["retrained"] = load_json(
                args.retrained, "tracking reentrenado")
        fp_types = (load_json(args.fp_types, "fp_types")
                    if args.fp_types else None)
        tiny_report = (load_json(args.tiny_report, "tiny_report")
                       if args.tiny_report else None)
        report = compare_runs(ground_truth, trackings,
                              fp_types=fp_types, tiny_report=tiny_report)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    output = Path(args.output)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)
                      + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).write_text(render_markdown(report),
                                     encoding="utf-8")
    print(f"Veredicto global: {report['verdict']}")
    for name, verdict in report["verdicts"].items():
        print(f"  {name}: {verdict['verdict']}")
    print(f"Informe JSON: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
