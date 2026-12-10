"""Evaluación del clasificador temporal de eventos — Paso 6 (Game-view).

Prepara la evaluación de los eventos (tiro, córner, posible gol) SIN
reactivarlos en producción. ``event_candidates.suggest_key_moments``
sigue devolviendo ``[]`` por defecto y
``temporal_event_evidence.experimental_shot_sequences`` sigue marcando
sus hipótesis como ``experimental_unverified``: este módulo solo las
genera en modo evaluación y las puntúa contra eventos anotados por un
humano, con TP/FP/FN, precisión y recall por tipo.

Puerta de validación estricta
-----------------------------
Solo se usa balón confirmado Paso 1+2: en el tracking exportado
``bf == "yolo"`` Y ``bc == True`` (en muestras internas,
``ball_confirmed``). Un balón ``kalman`` o ``interpolado``, o un
``bf == "yolo"`` sin confirmar (detección aislada rechazada por la
persistencia del Paso 1), NUNCA genera una predicción de evento.

Para los tiros se usa la evidencia temporal
(``temporal_event_evidence.py``): exige jugador cercano antes del
desplazamiento (<= 2,5 m), al menos 4 observaciones YOLO seguidas en
una trayectoria coherente hacia portería y velocidad plausible. Los
córners (balón parado en esquina + reanudación) y los posibles goles
(cruce medido de la línea de gol) salen de ``event_candidates.py`` en
modo experimental, también solo sobre balón confirmado. No se usa la
vía geométrica de tiros de ``event_candidates`` (desplazamiento sin
exigir jugador cercano): es más débil y duplicaría el mismo tiro.

Qué NO hace este módulo
-----------------------
- No activa eventos en producción ni toca ``video_track.py``,
  ``event_candidates.py`` ni ``temporal_event_evidence.py``.
- No inventa eventos ni etiquetas: sin anotación humana no hay
  precisión/recall; un tipo sin eventos etiquetados queda como
  ``unknown`` en la puerta de activación, nunca como aprobado.
- No evalúa OpenSportsLab Ball Action Spotting (ver
  ``OPENSPORTSLAB_ALTERNATIVE``): esa vía necesita su propio entorno
  Python 3.12 y sus propios clips etiquetados; aquí solo se documenta
  su estado y qué faltaría para evaluarla con la misma puerta.

Formato del ground truth (eventos anotados por humano)::

    {"events": [{"type": "shot", "t": 912.4},
                {"type": "corner", "t": 1040.0},
                {"type": "goal", "t": 1230.5}]}

Solo se admiten los tipos ``shot`` / ``corner`` / ``goal``; un tipo
desconocido es un error (``ValueError``), no se reinterpreta. ``t`` es
tiempo absoluto del vídeo, igual que la ``t`` del tracking.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from event_candidates import suggest_key_moments
from model_evaluation import _score_counts
from temporal_event_evidence import experimental_shot_sequences

EVENT_TYPES = ("shot", "corner", "goal")

# Umbrales PROPUESTOS para reactivar los eventos (no resultados
# medidos). Un clasificador temporal solo se reactivaría si, en clips
# etiquetados por humano, cada tipo de evento supera estos umbrales
# con suficientes ejemplos etiquetados.
PROPOSED_MIN_PRECISION = 0.80
PROPOSED_MIN_RECALL = 0.70
MIN_LABELLED_EVENTS_PER_TYPE = 5

WARNING = ("Eventos NO validados en vídeo real: las predicciones son "
           "hipótesis experimentales sin verificar. Sin anotación "
           "humana no hay precisión ni recall que afirmar.")

# Vía alternativa: OpenSportsLab Ball Action Spotting. Estado
# documentado, no instalado ni ejecutado en este entorno (ver
# MODEL_INTEGRATIONS.md sección 2 y BACKEND_IMPROVEMENTS.md
# sección 12). Se expone como dato para que la evaluación de esa vía
# use los mismos tipos y la misma puerta que la vía temporal.
OPENSPORTSLAB_ALTERNATIVE = {
    "status": "not_installed_not_evaluated",
    "model": "OpenSportsLab Ball Action Spotting (OSL-loc-snbas-2025-e2e)",
    "checkpoint": {
        "source": "https://huggingface.co/OpenSportsLab/OSL-loc-snbas-2025-e2e",
        "revision": "54e24a6",
        "size_mb_approx": 152,
        "license": "AGPL-3.0",
    },
    "code": {
        "source": "https://github.com/OpenSportsLab/opensportslib",
        "revision": "b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68",
        "requirements": "requirements-actions.txt",
    },
    "environment": {
        "python": "3.12",
        "setup": "python setup_model_envs.py actions",
        "separate_env": True,
        "note": ("Entorno aparte (.model-envs/actions); no se instala "
                 "ni se ejecuta en el entorno principal ni aquí."),
    },
    "entry_points": {
        "saved_tracking": "action_review.py --tracking <tracking.json> --video <video> --start <s> --end <s>",
        "normalization": "model_jobs.normalize_actions (12 clases, NMS temporal 2 s, umbral 0.5 por defecto)",
    },
    "input": "tramo de vídeo a 25 fps y 398 x 224; tiempos trasladados al vídeo original",
    "relevant_classes": {
        # Mapeo a los tipos de este módulo; el resto de clases OSL
        # (pase, conducción, cabeceo, ...) no son eventos de este paso.
        "SHOT": "shot",
        "GOAL": "goal",
    },
    "missing_class": ("corner",
                      "OSL no tiene clase de córner: un córner seguiría "
                      "necesitando la heurística geométrica de "
                      "event_candidates.py o anotación manual."),
    "evaluation": ("Se evalúa con la misma puerta que la vía temporal: "
                   "sus propuestas (source opensportslab_ball_action, "
                   "status suggested) se puntúan contra eventos anotados "
                   "por humano con evaluate_temporal_events o con "
                   "model_evaluation.evaluate_events, con los mismos "
                   "umbrales propuestos. Sin clips etiquetados de "
                   "tiros y goles, tampoco se puede afirmar nada de OSL."),
}


def confirmed_ball_samples(samples):
    """Solo muestras con balón YOLO confirmado Paso 1+2.

    Exportado: ``bf == "yolo"`` y ``bc == True``. Interno:
    ``ball_confirmed``. ``bc`` solo se exporta cuando es True, así
    que su ausencia significa NO confirmado, nunca confirmado.
    """
    confirmed = []
    for sample in samples or []:
        if not isinstance(sample, dict):
            continue
        if sample.get("bf") != "yolo":
            continue
        if sample.get("bc") is True or sample.get("ball_confirmed") is True:
            confirmed.append(sample)
    return confirmed


def predict_temporal_events(samples, kickoff_s=0.0):
    """Predicciones experimentales solo sobre balón confirmado.

    Tiros: ``experimental_shot_sequences`` (jugador cercano +
    >= 4 YOLO seguidas + trayectoria a portería). Córners y posibles
    goles: ``suggest_key_moments(experimental=True)`` filtrado a
    esos dos tipos. Todas llevan ``status`` experimental/suggested:
    ninguna es un evento confirmado.
    """
    confirmed = confirmed_ball_samples(samples)
    predictions = []
    for seq in experimental_shot_sequences(confirmed):
        predictions.append({
            "type": "shot",
            "t": seq["t"],
            "status": "experimental_unverified",
            "source": "temporal_ball_player_geometry",
            "contact_distance_m": seq.get("contact_distance_m"),
            "measured_ball_points": seq.get("measured_ball_points"),
            "travel_m": seq.get("travel_m"),
            "release_speed_m_s": seq.get("release_speed_m_s"),
            "estimated_goal_line_y_m": seq.get("estimated_goal_line_y_m"),
            "warning": seq.get("warning"),
        })
    for cand in suggest_key_moments(confirmed, kickoff_s=kickoff_s,
                                    experimental=True):
        if cand["type"] not in ("corner", "goal"):
            continue
        predictions.append({
            "type": cand["type"],
            "t": cand["t"],
            "status": cand.get("status", "suggested"),
            "source": cand.get("source", "ball_pitch_heuristic"),
            "confidence": cand.get("confidence"),
            "reason": cand.get("reason"),
        })
    predictions.sort(key=lambda p: p["t"])
    return predictions


def validate_ground_truth_events(ground_truth):
    """Eventos anotados por humano, validados (sin inventar nada).

    Acepta ``{"events": [...]}``; sin clave ``events`` se entiende
    clip sin eventos anotados (0 eventos, útil para medir solo FP).
    Cada evento necesita ``type`` en EVENT_TYPES y ``t`` numérica
    finita; si no, ``ValueError``.
    """
    if not isinstance(ground_truth, dict):
        raise ValueError("Ground truth debe ser un dict JSON")
    events = ground_truth.get("events", [])
    if not isinstance(events, list):
        raise ValueError("Ground truth: 'events' debe ser una lista")
    clean = []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError(f"Evento anotado no es un dict: {event!r}")
        kind = event.get("type")
        if kind not in EVENT_TYPES:
            raise ValueError(
                f"Tipo de evento anotado {kind!r} no admitido; usa uno "
                f"de {list(EVENT_TYPES)} (no se reinterpretan tipos)")
        t = event.get("t")
        if not isinstance(t, (int, float)) or not math.isfinite(t):
            raise ValueError(
                f"Evento anotado {kind!r} sin instante 't' numérico: "
                f"{event!r}")
        clean.append({"type": kind, "t": float(t)})
    return clean


def _match_per_type(truth, predicted, tolerance_s):
    """TP/FP/FN por tipo con matching voraz al más cercano.

    Misma regla que ``model_evaluation.evaluate_events``: cada
    verdad solo se empareja una vez, con la predicción más cercana
    dentro de la tolerancia.
    """
    output = {}
    for kind in EVENT_TYPES:
        truth_times = [[e["t"], False] for e in truth if e["type"] == kind]
        pred_times = [e["t"] for e in predicted if e["type"] == kind]
        tp = 0
        for t in pred_times:
            available = [(abs(t - v[0]), i) for i, v in enumerate(truth_times)
                         if not v[1] and abs(t - v[0]) <= tolerance_s]
            if available:
                _, idx = min(available)
                truth_times[idx][1] = True
                tp += 1
        output[kind] = _score_counts(tp, len(pred_times) - tp,
                                     len(truth_times) - tp)
    return output


def check_activation_gate(report, min_precision=PROPOSED_MIN_PRECISION,
                          min_recall=PROPOSED_MIN_RECALL,
                          min_labelled=MIN_LABELLED_EVENTS_PER_TYPE):
    """Puerta de activación: ¿se pueden reactivar los eventos?

    ``accepted`` solo si TODOS los tipos pasan: al menos
    ``min_labelled`` eventos anotados por tipo y precisión/recall por
    encima de los umbrales propuestos. ``rejected`` si algún tipo
    medible falla; ``blocked`` en cualquier otro caso (falta
    anotación o métrica sin definir). Los umbrales son propuestos,
    no resultados medidos.
    """
    per_type = {}
    for kind in EVENT_TYPES:
        metrics = report["per_type"][kind]
        labelled = report["ground_truth_events"].get(kind, 0)
        if labelled < min_labelled:
            per_type[kind] = {
                "status": "unknown",
                "labelled_events": labelled,
                "detail": (f"solo {labelled} evento(s) anotado(s) de "
                           f"tipo {kind!r}; faltan "
                           f"{min_labelled - labelled} para evaluar "
                           f"(mínimo propuesto: {min_labelled})"),
            }
            continue
        precision, recall = metrics["precision"], metrics["recall"]
        if precision is None or recall is None:
            per_type[kind] = {
                "status": "unknown",
                "labelled_events": labelled,
                "detail": "precisión o recall sin definir (sin TP ni "
                          "predicciones/eventos que medir)",
            }
        elif precision >= min_precision and recall >= min_recall:
            per_type[kind] = {
                "status": "pass",
                "labelled_events": labelled,
                "precision": precision, "recall": recall,
                "detail": (f"precisión {precision:.3f} >= "
                           f"{min_precision} y recall {recall:.3f} >= "
                           f"{min_recall}"),
            }
        else:
            per_type[kind] = {
                "status": "fail",
                "labelled_events": labelled,
                "precision": precision, "recall": recall,
                "detail": (f"precisión {precision:.3f} (mín. "
                           f"{min_precision}) / recall {recall:.3f} "
                           f"(mín. {min_recall})"),
            }
    statuses = [v["status"] for v in per_type.values()]
    if "fail" in statuses:
        verdict = "rejected"
    elif all(s == "pass" for s in statuses):
        verdict = "accepted"
    else:
        verdict = "blocked"
    return {
        "verdict": verdict,
        "thresholds_proposed": {
            "min_precision": min_precision,
            "min_recall": min_recall,
            "min_labelled_events_per_type": min_labelled,
            "note": "Umbrales propuestos, no resultados medidos.",
        },
        "per_type": per_type,
        "note": ("accepted exige pass en tiro, córner y posible gol. "
                 "Mientras el veredicto no sea accepted, los eventos "
                 "siguen desactivados en producción."),
    }


def evaluate_temporal_events(ground_truth, tracking, tolerance_s=2.0,
                             kickoff_s=None):
    """Puntúa el clasificador temporal contra eventos humanos.

    ``ground_truth``: dict con ``"events"`` anotados (ver
    ``validate_ground_truth_events``). ``tracking``: dict con
    ``"samples"`` del tracking exportado (o muestras internas).
    Devuelve el informe completo, incluida la puerta de activación.
    No modifica el tracking ni inventa eventos.
    """
    if not isinstance(tracking, dict) \
            or not isinstance(tracking.get("samples"), list) \
            or not tracking["samples"]:
        raise ValueError(
            "Tracking vacío o sin 'samples': sin tracking no se puede "
            "evaluar ningún evento.")
    if not (isinstance(tolerance_s, (int, float))
            and math.isfinite(tolerance_s) and tolerance_s > 0):
        raise ValueError("tolerance_s debe ser un número positivo")
    truth = validate_ground_truth_events(ground_truth)
    if kickoff_s is None:
        kickoff_s = tracking.get("kickoff_s") or 0.0
    kickoff_s = float(kickoff_s)
    samples = tracking["samples"]
    confirmed = confirmed_ball_samples(samples)
    predictions = predict_temporal_events(samples, kickoff_s=kickoff_s)
    per_type = _match_per_type(truth, predictions, tolerance_s)
    overall = _score_counts(
        sum(m["tp"] for m in per_type.values()),
        sum(m["fp"] for m in per_type.values()),
        sum(m["fn"] for m in per_type.values()))
    gt_counts = {kind: sum(1 for e in truth if e["type"] == kind)
                 for kind in EVENT_TYPES}
    pred_counts = {kind: sum(1 for e in predictions if e["type"] == kind)
                   for kind in EVENT_TYPES}
    report = {
        "status": "experimental_unverified",
        "warning": WARNING,
        "tolerance_s": tolerance_s,
        "kickoff_s": kickoff_s,
        "total_samples": len(samples),
        "confirmed_ball_samples": len(confirmed),
        "confirmed_ball_pct": (
            round(100.0 * len(confirmed) / len(samples), 1)
            if samples else None),
        "predictions": predictions,
        "predictions_by_type": pred_counts,
        "ground_truth_events": gt_counts,
        "per_type": per_type,
        "overall": overall,
        "activation_gate": None,  # se rellena debajo, con el informe
    }
    report["activation_gate"] = check_activation_gate(report)
    return report


def _fmt(value, digits=3):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "—"


def render_markdown(report):
    """Informe .md legible, con la advertencia y lo que falta."""
    lines = ["# Evaluación de eventos — clasificador temporal (Paso 6, Game-view)", "",
             f"> {WARNING}", ""]
    gate = report["activation_gate"]
    lines.append(f"**Puerta de activación: {gate['verdict']}**")
    lines.append("")
    lines.append(f"- Muestras de tracking: {report['total_samples']}; "
                 f"con balón YOLO confirmado: "
                 f"{report['confirmed_ball_samples']} "
                 f"({report['confirmed_ball_pct']}%).")
    lines.append(f"- Tolerancia de emparejamiento: "
                 f"{report['tolerance_s']} s; saque: "
                 f"{report['kickoff_s']} s.")
    lines.append("")
    lines.append("## Precisión/recall por tipo de evento")
    lines.append("")
    lines.append("| Tipo | Anotados | Predichos | TP | FP | FN | Precisión | Recall | F1 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for kind in EVENT_TYPES:
        m = report["per_type"][kind]
        lines.append(
            f"| {kind} | {report['ground_truth_events'][kind]} | "
            f"{report['predictions_by_type'][kind]} | {m['tp']} | "
            f"{m['fp']} | {m['fn']} | {_fmt(m['precision'])} | "
            f"{_fmt(m['recall'])} | {_fmt(m['f1'])} |")
    overall = report["overall"]
    lines.append(
        f"| **total** | {sum(report['ground_truth_events'].values())} | "
        f"{len(report['predictions'])} | {overall['tp']} | "
        f"{overall['fp']} | {overall['fn']} | "
        f"{_fmt(overall['precision'])} | {_fmt(overall['recall'])} | "
        f"{_fmt(overall['f1'])} |")
    lines.append("")
    lines.append("## Puerta de activación (umbrales propuestos)")
    lines.append("")
    thr = gate["thresholds_proposed"]
    lines.append(f"- Precisión mínima: {thr['min_precision']}; recall "
                 f"mínimo: {thr['min_recall']}; eventos anotados "
                 f"mínimos por tipo: "
                 f"{thr['min_labelled_events_per_type']}.")
    for kind in EVENT_TYPES:
        verdict = gate["per_type"][kind]
        lines.append(f"- {kind}: **{verdict['status']}** — "
                     f"{verdict['detail']}")
    lines.append("")
    lines.append("## Limitaciones")
    lines.append("")
    lines.append("- Las predicciones son hipótesis experimentales: un "
                 "desplazamiento rápido hacia portería puede ser un "
                 "pase, un centro o un despeje.")
    lines.append("- Solo se usa balón YOLO confirmado (Paso 1+2); un "
                 "balón Kalman/interpolado o aislado nunca genera un "
                 "evento.")
    lines.append("- OpenSportsLab Ball Action Spotting no se evalúa "
                 "aquí: necesita su propio entorno Python 3.12, su "
                 "checkpoint (~152 MB) y sus propios clips etiquetados "
                 "de tiros y goles; además no tiene clase de córner.")
    lines.append("- Sin anotación humana no hay precisión ni recall "
                 "que afirmar; cobertura de balón confirmado no es "
                 "precisión de eventos.")
    return "\n".join(lines) + "\n"


def load_json(path, what):
    """Lee un JSON o falla con un error claro (no inventa datos)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe {what}: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{what} no es JSON válido ({path}): {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evalúa el clasificador temporal de eventos contra "
                    "eventos anotados por humano. No reactiva eventos "
                    "en producción ni modifica el tracking.")
    parser.add_argument("--ground-truth", required=True,
                        help="Anotación humana con 'events' "
                             "([{type: shot|corner|goal, t: ...}])")
    parser.add_argument("--tracking", required=True,
                        help="Tracking JSON exportado (samples)")
    parser.add_argument("--tolerance", type=float, default=2.0,
                        help="Tolerancia de emparejamiento en segundos "
                             "(por defecto 2.0)")
    parser.add_argument("--output", required=True,
                        help="Informe JSON de salida")
    parser.add_argument("--report",
                        help="Informe Markdown de salida (opcional)")
    args = parser.parse_args(argv)
    try:
        ground_truth = load_json(args.ground_truth, "ground truth")
        tracking = load_json(args.tracking, "tracking")
        report = evaluate_temporal_events(
            ground_truth, tracking, tolerance_s=args.tolerance)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    output = Path(args.output)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)
                      + "\n", encoding="utf-8")
    if args.report:
        Path(args.report).write_text(render_markdown(report),
                                     encoding="utf-8")
    print(f"Puerta de activación: {report['activation_gate']['verdict']}")
    for kind in EVENT_TYPES:
        metrics = report["per_type"][kind]
        print(f"  {kind}: TP={metrics['tp']} FP={metrics['fp']} "
              f"FN={metrics['fn']} P={_fmt(metrics['precision'])} "
              f"R={_fmt(metrics['recall'])}")
    print(f"Informe JSON: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
