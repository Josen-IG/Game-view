"""Mine difficult match frames for HUMAN correction and YOLO fine-tuning.

Select ball detection gaps, unstable field calibration and identity
occlusions. No auto-generated boxes are treated as ground truth.

Paso 3 (2026-12-09, Game-view): además de lo anterior, usa las señales
de Paso 1 y Paso 2 del tracking exportado (``video_track.py``):

- ``bc`` (True solo si balón YOLO confirmado por persistencia, Paso 1).
- ``bf`` (``"yolo"`` / ``"kalman"`` / ``"interpolado"`` / None).
- ``bd`` (``"base"`` / ``"yolov9_soccer_ball"`` / ``"both"`` o ausente).
- Bloque top-level ``ball_fidelity`` (contadores agregados Paso 1 y 2).

Limitación honesta: los desacuerdos YOLOv9 solo existen como contador
agregado (``yolov9_disagreement_rejected``) en el bloque
``ball_fidelity``; el tracking NO exporta el instante por muestra de
cada desacuerdo, así que este módulo NUNCA inventa un momento
``yolov9_disagreement`` con un ``t``. El desacuerdo agregado se refleja
en el manifiesto (``second_vote_summary``) y los huecos largos sin
balón confirmado (``ball_gap_no_confirmed``) son los primeros lugares
a revisar cuando hay desacuerdos.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# Salto máximo creíble, en alturas de jugador por segundo (igual que
# BALL_MAX_SPEED_BH en ball_fidelity.py / video_track.py).
BALL_MAX_SPEED_BH = 25.0
# Hueco sin balón confirmado a partir del cual se marca un momento.
BALL_CONFIRMED_GAP_S = 1.0

# Prioridad de tipos al deduplicar (mayor = se queda antes). Orden
# elegido: primero lo que más ayuda a corregir el balón (huecos sin
# confirmado, saltos imposibles y recuperaciones YOLOv9 sin confirmar),
# luego las detecciones aisladas rechazadas y el hueco clásico entre
# detecciones YOLO, y por último oclusión, calibración y multitud.
# Los empates se resuelven por severidad descendente y luego por ``t``.
REASON_PRIORITY = {
    "ball_gap_no_confirmed": 6,
    "ball_impossible_jump": 5,
    "yolov9_recovered_unconfirmed": 5,
    "ball_isolated_rejected": 4,
    "ball_missing": 4,
    "player_occlusion": 3,
    "pitch_uncalibrated": 2,
    "many_people_detected": 1,
}

# Acción de etiquetado para TODOS los momentos: anotación humana.
# Nunca autoetiquetar; ninguna caja auto-generada es ground truth.
LABEL_ACTION = "anotar_a_mano"


def _is_confirmed(sample) -> bool:
    """Balón YOLO confirmado por persistencia (Paso 1, ``bc``)."""
    return sample.get("bc") is True


def _median_player_height(sample):
    """Altura mediana de los jugadores de la muestra, en unidades 0-100.

    Formato exportado: ``p`` es una lista de ``[x, y, w, h, team,
    track_id, conf]`` (``h`` en índice 3). Se acepta también el
    formato interno (dicts con ``"h"`` o clave ``"people"``) por
    robustez. Devuelve None si no hay ningún jugador con altura > 0.
    """
    heights = []
    people = sample.get("p") or sample.get("people") or []
    for p in people:
        if isinstance(p, dict):
            h = p.get("h")
        elif isinstance(p, (list, tuple)) and len(p) > 3:
            h = p[3]
        else:
            h = None
        try:
            h = float(h)
        except (TypeError, ValueError):
            continue
        if h > 0:
            heights.append(h)
    if not heights:
        return None
    heights.sort()
    return heights[len(heights) // 2]


def _step_speed_bh(prev, curr, height):
    """Velocidad implícita entre dos muestras, en alturas/s."""
    dt = float(curr["t"]) - float(prev["t"])
    if dt <= 0 or not height or height <= 0:
        return None
    prev_b = prev.get("b")
    curr_b = curr.get("b")
    if not prev_b or not curr_b:
        return None
    try:
        dist = math.hypot(float(curr_b[0]) - float(prev_b[0]),
                          float(curr_b[1]) - float(prev_b[1]))
    except (TypeError, ValueError, IndexError):
        return None
    return dist / height / dt


def _moment(t, reason, severity, video_path=None):
    """Momento de revisión: siempre con acción de anotación humana."""
    return {
        "t": float(t),
        "reason": reason,
        "severity": severity,
        "action": LABEL_ACTION,
        "ffmpeg_cmd": (build_extract_command(video_path, float(t))
                       if video_path else None),
    }


def mine_hard_moments(samples=None, max_frames=200, min_spacing_s=3.0,
                      min_ball_gap_s=.65, tracking=None,
                      ball_fidelity=None, video_path=None):
    """Momentos difíciles a revisar a mano, ordenados por ``t``.

    ``samples`` sigue siendo la llamada actual (lista de muestras del
    tracking exportado). Opcionalmente se puede pasar el dict completo
    del tracking (como primer argumento o con ``tracking=``) o el
    bloque ``ball_fidelity`` (con ``ball_fidelity=``): el bloque NO
    cambia el minado por muestra —los desacuerdos YOLOv9 no se
    exportan por muestra—; solo alimenta el resumen del manifiesto
    (ver ``build_second_vote_summary``). Si ``samples`` es None y se
    pasa ``tracking``, las muestras se toman de ``tracking["samples"]``.
    """
    if isinstance(samples, dict):
        tracking = samples
        samples = None
    if samples is None and isinstance(tracking, dict):
        samples = tracking.get("samples") or []
    if samples is None:
        raise ValueError("mine_hard_moments requires samples or tracking")
    # ``ball_fidelity`` se acepta por simetría con el manifiesto, pero
    # no genera momentos por muestra: ver docstring del módulo.
    # ¿Se sabe si un balón YOLO fue confirmado? En el formato
    # exportado ``bc`` solo aparece cuando es True (video_track.py),
    # así que "sin bc en ninguna muestra y sin bloque ball_fidelity"
    # significa tracking anterior al Paso 1: ahí un bf="yolo" sin bc
    # NO es una aislada rechazada, es confirmación desconocida. En
    # ese caso los tipos que dependen de bc no se marcan, para no
    # inventar rechazos ni desplazar a ball_missing.
    fidelity_block = None
    if isinstance(ball_fidelity, dict):
        fidelity_block = ball_fidelity
    elif isinstance(tracking, dict):
        fb = tracking.get("ball_fidelity")
        if isinstance(fb, dict):
            fidelity_block = fb
    confirmation_known = (fidelity_block is not None
                          or any("bc" in s for s in samples))
    samples = sorted(
        (s for s in samples if isinstance(s.get("t"), (int, float))),
        key=lambda s: s["t"],
    )
    candidates = []
    observed = [(i, float(s["t"])) for i, s in enumerate(samples)
                if s.get("bf") == "yolo" and s.get("b") is not None]
    for (i, before), (j, after) in zip(observed, observed[1:]):
        if after - before >= min_ball_gap_s and j > i + 1:
            midpoint = (before + after) / 2
            s = min(samples[i+1:j], key=lambda item: abs(item["t"] - midpoint))
            candidates.append(_moment(s["t"], "ball_missing",
                                      round(after - before, 2), video_path))

    # --- Paso 3: señales de Paso 1 y Paso 2 del tracking exportado ---
    # Solo si la confirmación es conocida (ver arriba): sin bc ni
    # bloque ball_fidelity, un yolo sin bc no es un rechazo.
    # Huecos > 1 s entre dos muestras con balón confirmado (bc=True).
    # El instante a revisar es el midpoint del hueco.
    confirmed = [(i, float(s["t"])) for i, s in enumerate(samples)
                 if _is_confirmed(s)]
    if confirmation_known:
        for (i, before), (j, after) in zip(confirmed, confirmed[1:]):
            gap = after - before
            if gap > BALL_CONFIRMED_GAP_S:
                midpoint = (before + after) / 2
                s = min(samples[i:j + 1],
                        key=lambda item: abs(item["t"] - midpoint))
                candidates.append(_moment(s["t"], "ball_gap_no_confirmed",
                                          round(gap, 2), video_path))
    for idx, s in enumerate(samples):
        t = float(s["t"])
        if not confirmation_known:
            continue
        # Detección YOLO aceptada que la persistencia del Paso 1
        # rechazó como aislada: bf="yolo" con balón pero sin bc.
        # El tracking exportado no lleva confianza del balón por
        # muestra, así que la severidad es 1.0.
        if (s.get("bf") == "yolo" and s.get("b") is not None
                and not _is_confirmed(s)):
            candidates.append(_moment(t, "ball_isolated_rejected", 1.0,
                                      video_path))
        # Recuperada por YOLOv9 (segundo voto) pero no confirmada por
        # persistencia: bd="yolov9_soccer_ball", bf="yolo", sin bc.
        if (s.get("bd") == "yolov9_soccer_ball" and s.get("bf") == "yolo"
                and s.get("b") is not None and not _is_confirmed(s)):
            candidates.append(_moment(t, "yolov9_recovered_unconfirmed",
                                      1.0, video_path))
    # Saltos imposibles entre detecciones YOLO consecutivas: velocidad
    # implícita > 25 alturas/s. Altura mediana de la muestra actual
    # (si no hay jugadores, de la anterior; si no hay en ninguna, no
    # se marca). El momento se marca en la muestra de llegada.
    for prev, curr in zip(samples, samples[1:]):
        if not (prev.get("bf") == "yolo" and curr.get("bf") == "yolo"):
            continue
        if prev.get("b") is None or curr.get("b") is None:
            continue
        height = _median_player_height(curr) or _median_player_height(prev)
        if height is None:
            continue
        speed = _step_speed_bh(prev, curr, height)
        if speed is not None and speed > BALL_MAX_SPEED_BH:
            candidates.append(_moment(curr["t"], "ball_impossible_jump",
                                      round(speed, 2), video_path))
    # --- Fin Paso 3 ---

    for s in samples:
        people = s.get("p") or []
        t = float(s["t"])
        if s.get("rk") is False and len(people) >= 6:
            candidates.append(_moment(t, "pitch_uncalibrated", 1.0,
                                      video_path))
        if len(s.get("pe") or []) >= 3:
            candidates.append(_moment(t, "player_occlusion",
                                      len(s["pe"]), video_path))
        if len(people) >= 28:
            candidates.append(_moment(t, "many_people_detected",
                                      len(people) - 22, video_path))
    # Keep diverse difficult moments, not dozens of adjacent frames from
    # the same occlusion. Priority: ver REASON_PRIORITY arriba.
    order = REASON_PRIORITY
    chosen = []
    for item in sorted(candidates, key=lambda v:
                       (-order[v["reason"]], -v["severity"], v["t"])):
        if all(abs(item["t"] - prior["t"]) >= min_spacing_s for prior in chosen):
            chosen.append(item)
        if len(chosen) >= max_frames:
            break
    return sorted(chosen, key=lambda x: x["t"])


def build_extract_command(video_path, t, output_path=None):
    """Comando ffmpeg exacto para extraer el fotograma del instante ``t``.

    ``ffmpeg -ss <t> -i "<video>" -frames:v 1 "<salida>.jpg"``, con
    ``t`` en segundos y 2 decimales. Si no se pasa ``output_path``,
    la salida es ``<nombre_video>_<t>.jpg`` en el directorio actual.
    """
    t = float(t)
    if output_path is None:
        output_path = f"{Path(video_path).stem}_{t:.2f}.jpg"
    return (f'ffmpeg -ss {t:.2f} -i "{video_path}" '
            f'-frames:v 1 "{output_path}"')


def build_second_vote_summary(ball_fidelity_block):
    """Resumen del segundo voto YOLOv9 (Paso 2) para el manifiesto.

    Los desacuerdos YOLOv9 solo existen como contador agregado
    (``yolov9_disagreement_rejected``) en el bloque ``ball_fidelity``;
    el tracking NO exporta sus instantes por muestra, así que este
    resumen NO inventa momentos ``yolov9_disagreement``: devuelve los
    contadores y la advertencia explícita. Sin bloque, el estado es
    ``"unknown"``, nunca un 0 inventado.
    """
    if not isinstance(ball_fidelity_block, dict):
        return {
            "status": "unknown",
            "note": ("Sin bloque ball_fidelity en el tracking: no se sabe "
                     "cuántos desacuerdos YOLOv9 hubo; no se asume 0."),
        }
    return {
        "yolov9_invoked": int(ball_fidelity_block.get("yolov9_invoked", 0)),
        "yolov9_agreement": int(ball_fidelity_block.get("yolov9_agreement", 0)),
        "yolov9_recovered": int(ball_fidelity_block.get("yolov9_recovered", 0)),
        "yolov9_disagreement_rejected": int(
            ball_fidelity_block.get("yolov9_disagreement_rejected", 0)),
        "yolov9_invocation_rate_pct": ball_fidelity_block.get(
            "yolov9_invocation_rate_pct"),
        "note": ("Los desacuerdos YOLOv9 solo existen como contador "
                 "agregado (yolov9_disagreement_rejected); sus instantes "
                 "por muestra no se exportan en esta versión del tracking, "
                 "así que no hay momentos yolov9_disagreement. Revisar "
                 "primero los momentos ball_gap_no_confirmed."),
    }


def build_manifest(tracking, moments, extracted, video_path=None,
                   output_dir=None):
    """Manifiesto de revisión (review_manifest.json) con Paso 3."""
    fidelity = tracking.get("ball_fidelity") if isinstance(tracking, dict) else None
    if video_path and output_dir is not None:
        for idx, moment in enumerate(moments):
            out = (Path(output_dir) / "images"
                   / f"review_{idx:04d}_{int(moment['t'] * 1000):09d}.jpg")
            moment["ffmpeg_cmd"] = build_extract_command(
                video_path, moment["t"], out)
    return {
        "source_video": tracking.get("video_filename"),
        "candidate_count": len(moments),
        "image_paths": extracted,
        "moments": moments,
        "ball_fidelity": fidelity if isinstance(fidelity, dict) else None,
        "second_vote_summary": build_second_vote_summary(fidelity),
        "note": ("Candidates need manual image labels; no auto-labels "
                 "are trusted. Ninguna caja auto-generada es ground "
                 "truth: cada momento debe anotarse a mano "
                 "(action=anotar_a_mano)."),
    }


def extract_review_frames(video_path, moments, output_dir):
    """Extract only if the ORIGINAL video is actually accessible locally."""
    import cv2
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {video_path}")
    paths = []
    try:
        for idx, item in enumerate(moments):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0, item["t"])*1000)
            ok, frame = cap.read()
            if not ok:
                continue
            path = output_dir / f"review_{idx:04d}_{int(item['t']*1000):09d}.jpg"
            if cv2.imwrite(str(path), frame):
                paths.append(str(path))
    finally:
        cap.release()
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking", required=True, help="Existing Match_view tracking JSON")
    parser.add_argument("--video", help="Original video for frame extraction")
    parser.add_argument("--output", default="hard_examples")
    parser.add_argument("--max-frames", type=int, default=200)
    args = parser.parse_args()
    tracking = json.loads(Path(args.tracking).read_text(encoding="utf-8"))
    samples = tracking.get("samples")
    if not isinstance(samples, list):
        raise ValueError("Tracking JSON requires samples")
    moments = mine_hard_moments(samples, max_frames=args.max_frames,
                                tracking=tracking, video_path=args.video)
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    if args.video:
        extracted = extract_review_frames(args.video, moments, folder / "images")
    else:
        extracted = []
    manifest = build_manifest(tracking, moments, extracted,
                              video_path=args.video, output_dir=folder)
    target = folder / "review_manifest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Review queue: {len(moments)} moments, {len(extracted)} frames -> {target}")


if __name__ == "__main__":
    main()
