"""Fidelidad del balón — Paso 1 (Game-view).

Problema: el balón es el cuello de botella (precisión 0,652, recall 0,70,
mAP50 0,685, 138 falsos positivos en 876 imágenes, recall 0,668 en balones
diminutos; los jugadores están en mAP50 0,959). Un balón diminuto, 3-5 px
a 640 en plano abierto de VEO, se confunde con líneas blancas, logos y
pies. Antes de este paso, la primera detección YOLO aceptada por el
suavizado ya alimentaba la posesión, aunque apareciera en un solo
fotograma y desapareciera.

Lo que hace este paso, sin cambiar el modelo (``modelo_propio.pt`` sigue
siendo el peso activo):

1. Persistencia temporal: una detección YOLO del balón solo se marca
   como confirmada si forma parte de una racha de al menos 3 detecciones
   YOLO aceptadas, compatibles en posición y velocidad, cuyas 3 primeras
   están dentro de 0,5 s (a 10 fps son 0,2 s en el caso normal). Las
   detecciones aisladas quedan como candidatas no confirmadas: no
   alimentan la posesión ni se exportan como ``bf="yolo"``.
2. Saltos imposibles: un paso entre detecciones YOLO aceptadas con
   velocidad mayor que 25 alturas/s (``BALL_MAX_SPEED_BH``; un tiro
   durísimo son ~17) rompe la racha y se cuenta. El filtro de saltos de
   ``_suavizar_balon`` y el rechazo por innovación del Kalman siguen
   siendo la primera defensa; aquí solo se cuenta y se registra lo que
   ya rechazaron, no se inventa un segundo filtro distinto.
3. Confianzas separadas: el YOLO corre con un único ``conf`` en
   ``predict`` (Ultralytics no admite un umbral por clase en una sola
   llamada), así que la separación se aplica después de la predicción.
   El balón usa ``BALL_YOLO_CONF = 0,10`` en bruto, sin bajarlo: subirlo
   a 0,25 deja el balón en ~2% de las muestras a 640 (medido en
   ``analyze_video``), así que la selectividad la da la persistencia,
   no el umbral bruto. Los jugadores usan ``PLAYER_MIN_CONFIDENCE =
   0,65`` (el ``DEFAULT_MIN_CONFIDENCE`` que hasta ahora se validaba
   pero no se usaba); en este paso ese umbral solo se documenta y se
   expone, no se aplica al tracking de jugadores, para no cambiar su
   recall sin medirlo.
4. Bloque de fidelidad: porcentajes de muestras con balón confirmado
   YOLO / interpolado / Kalman, tiempo sin balón, huecos > 1 s,
   detecciones aisladas rechazadas y cobertura. Cobertura no es
   precisión: sin anotación humana no se puede afirmar mejora
   porcentual en vídeo real. El Paso 2 añade a ese bloque los
   contadores del segundo voto YOLOv9 (invocaciones, acuerdos,
   recuperaciones y desacuerdos rechazados).

Este módulo es puro (solo stdlib) para poder probarlo sin vídeo, sin
YOLO y sin OpenCV.
"""
from __future__ import annotations

import math

# Umbral YOLO en bruto para el balón. NO bajarlo: a 0,10 ya es el mínimo
# que deja ver el balón diminuto; la selectividad la da la persistencia.
BALL_YOLO_CONF = 0.10
# Umbral documentado para jugadores (DEFAULT_MIN_CONFIDENCE). No se
# aplica al tracking de jugadores en este paso (ver docstring).
PLAYER_MIN_CONFIDENCE = 0.65
# Persistencia: 3 detecciones YOLO aceptadas compatibles, las 3 primeras
# dentro de 0,5 s. A 10 fps, 3 muestras seguidas son 0,2 s.
BALL_CONFIRM_MIN_SAMPLES = 3
BALL_CONFIRM_MAX_WINDOW_S = 0.5
# Hueco máximo entre dos detecciones YOLO aceptadas de la misma racha.
BALL_CONFIRM_MAX_GAP_S = 1.0
# Salto máximo creíble, en alturas de jugador por segundo (igual que
# BALL_MAX_SPEED_BH en video_track.py).
BALL_MAX_SPEED_BH = 25.0
# Hueco a partir del cual se cuenta un hueco sin balón confirmado.
BALL_GAP_MAX_S = 1.0


def is_ball_candidate(conf) -> bool:
    """Una candidata a balón en bruto: confianza >= 0,10, sin bajarla."""
    try:
        return math.isfinite(float(conf)) and float(conf) >= BALL_YOLO_CONF
    except (TypeError, ValueError):
        return False


def is_player_detection(conf) -> bool:
    """Umbral documentado para jugadores: 0,65 (ver docstring)."""
    try:
        return math.isfinite(float(conf)) and float(conf) >= PLAYER_MIN_CONFIDENCE
    except (TypeError, ValueError):
        return False


def _median_height(sample, global_height: float) -> float:
    heights = [p["h"] for p in sample.get("people", [])
               if isinstance(p, dict) and p.get("h", 0) > 0]
    if heights:
        heights.sort()
        return float(heights[len(heights) // 2])
    return float(global_height) if global_height > 0 else 2.0


def _step_speed_bh(prev, curr, altura: float):
    """Velocidad implícita entre dos muestras, en alturas/s."""
    dt = float(curr["t"]) - float(prev["t"])
    if dt <= 0:
        return None
    prev_pos = (prev.get("ball_s") or {})
    curr_pos = (curr.get("ball_s") or {})
    if prev_pos.get("x") is None or curr_pos.get("x") is None:
        return None
    dist = math.hypot(curr_pos["x"] - prev_pos["x"],
                      curr_pos["y"] - prev_pos["y"])
    return dist / max(1.0, altura) / dt


def _is_yolo_accepted(sample) -> bool:
    """Detección YOLO aceptada por suavizado/Kalman en esta muestra."""
    ball_s = sample.get("ball_s") or {}
    if ball_s.get("fuente") != "yolo":
        return False
    return bool(sample.get("ball_yolo_accepted", sample.get("ball") is not None))


def confirm_ball_runs(samples):
    """Rachas de balón confirmado sobre muestras ya suavizadas.

    Devuelve ``(confirmed, isolated, rejected_jumps)``: ``confirmed`` es
    el conjunto de índices de muestra con balón YOLO confirmado,
    ``isolated`` el número de detecciones YOLO aceptadas que quedan
    fuera de toda racha confirmada, y ``rejected_jumps`` el número de
    pasos entre detecciones YOLO aceptadas consecutivas con velocidad
    mayor que 25 alturas/s (saltos imposibles que rompen la racha).
    """
    accepted = [i for i, m in enumerate(samples) if _is_yolo_accepted(m)]
    if not accepted:
        return set(), 0, 0
    heights = [p["h"] for m in samples for p in m.get("people", [])
               if isinstance(p, dict) and p.get("h", 0) > 0]
    heights.sort()
    global_height = float(heights[len(heights) // 2]) if heights else 2.0

    runs = []
    current = [accepted[0]]
    rejected_jumps = 0
    for prev_i, curr_i in zip(accepted, accepted[1:]):
        prev, curr = samples[prev_i], samples[curr_i]
        dt = float(curr["t"]) - float(prev["t"])
        speed = _step_speed_bh(prev, curr, _median_height(curr, global_height))
        compatible = (dt <= BALL_CONFIRM_MAX_GAP_S
                      and (speed is None or speed <= BALL_MAX_SPEED_BH))
        if not compatible:
            if speed is not None and speed > BALL_MAX_SPEED_BH:
                rejected_jumps += 1
            runs.append(current)
            current = [curr_i]
        else:
            current.append(curr_i)
    runs.append(current)

    confirmed = set()
    for run in runs:
        if len(run) < BALL_CONFIRM_MIN_SAMPLES:
            continue
        # Basta con que 3 detecciones seguidas de la racha estén dentro
        # de 0,5 s; una vez confirmada, toda la racha queda confirmada.
        ok = False
        for k in range(len(run) - BALL_CONFIRM_MIN_SAMPLES + 1):
            span = (float(samples[run[k + BALL_CONFIRM_MIN_SAMPLES - 1]]["t"])
                    - float(samples[run[k]]["t"]))
            if span <= BALL_CONFIRM_MAX_WINDOW_S:
                ok = True
                break
        if ok:
            confirmed.update(run)
    isolated = len(accepted) - len(confirmed)
    return confirmed, isolated, rejected_jumps


def compute_ball_fidelity(samples, isolated_rejected=0, rejected_jumps=0,
                          second_vote=None):
    """Bloque de fidelidad del balón para el tracking JSON y el informe.

    Los porcentajes son sobre muestras, no sobre fotogramas de vídeo
    real sin etiquetar: describen cobertura, no precisión del modelo.
    ``second_vote`` (Paso 2) es el dict de contadores de
    ``ball_second_vote.new_second_vote_counts()``; si se pasa, el
    bloque lleva además ``yolov9_invoked``, ``yolov9_agreement``,
    ``yolov9_recovered``, ``yolov9_disagreement_rejected`` y la tasa
    de invocación (``yolov9_invocation_rate_pct``).
    """
    total = len(samples)
    counts = {"yolo": 0, "interpolado": 0, "kalman": 0, "retenido": 0}
    confirmed_times = []
    for m in samples:
        ball_s = m.get("ball_s") or {}
        fuente = ball_s.get("fuente")
        if m.get("ball_confirmed") and fuente == "yolo":
            counts["yolo"] += 1
            confirmed_times.append(float(m["t"]))
        elif fuente in counts:
            counts[fuente] += 1
    missing = total - sum(counts.values())
    gaps_over_1s = 0
    for prev_t, curr_t in zip(confirmed_times, confirmed_times[1:]):
        if curr_t - prev_t > BALL_GAP_MAX_S:
            gaps_over_1s += 1

    def pct(n):
        return round(100.0 * n / total, 1) if total else 0.0

    second_vote = second_vote or {}
    yolov9_invoked = int(second_vote.get("yolov9_invoked", 0))
    return {
        "version": 2,
        "total_samples": total,
        "ball_yolo_confirmed_pct": pct(counts["yolo"]),
        "ball_yolo_confirmed_samples": counts["yolo"],
        "ball_interpolated_pct": pct(counts["interpolado"]),
        "ball_kalman_pct": pct(counts["kalman"]),
        "ball_retenido_pct": pct(counts["retenido"]),
        "ball_missing_pct": pct(missing),
        "ball_missing_samples": missing,
        "gaps_over_1s": gaps_over_1s,
        "isolated_rejected": int(isolated_rejected),
        "rejected_impossible_jumps": int(rejected_jumps),
        "coverage_pct": pct(counts["yolo"]),
        # Paso 2, segundo voto YOLOv9: contadores de invocación,
        # acuerdo, recuperación y desacuerdo rechazado, más la tasa
        # de invocación (muestras en las que se corrió YOLOv9).
        "yolov9_invoked": yolov9_invoked,
        "yolov9_agreement": int(second_vote.get("yolov9_agreement", 0)),
        "yolov9_recovered": int(second_vote.get("yolov9_recovered", 0)),
        "yolov9_disagreement_rejected": int(
            second_vote.get("yolov9_disagreement_rejected", 0)),
        "yolov9_invocation_rate_pct": pct(yolov9_invoked),
        "note": ("Cobertura no es precisión: sin anotación humana no se "
                 "puede afirmar mejora porcentual en vídeo real."),
    }


def apply_ball_fidelity(samples, second_vote=None):
    """Aplica la confirmación por persistencia a muestras ya suavizadas.

    Debe llamarse después de ``_suavizar_balon`` y
    ``_filtro_kalman_balon`` y antes de ``_compensar_camara``: las
    detecciones YOLO no confirmadas se quitan de ``ball_s`` (y de
    ``ball_pitch_s``) para que no generen ``ball_scene`` ni posesión,
    pero se conserva el ``ball`` en bruto para auditarlas. Devuelve
    ``(muestras, fidelity)``. ``second_vote`` (Paso 2) son los
    contadores de YOLOv9; un balón recuperado por YOLOv9 pasa por
    esta misma persistencia, sin atajo: solo se confirma si forma
    parte de una racha de 3 en 0,5 s.
    """
    # Detecciones brutas rechazadas antes de este paso por el suavizado
    # o por el Kalman (saltos, picos, innovación imposible): balón en
    # bruto presente pero no aceptado como YOLO.
    rejected_before = sum(
        1 for m in samples
        if m.get("ball") is not None and not _is_yolo_accepted(m))
    confirmed, isolated, rejected_jumps = confirm_ball_runs(samples)
    for i, m in enumerate(samples):
        m["ball_confirmed"] = i in confirmed
        if _is_yolo_accepted(m) and i not in confirmed:
            m["ball_s"] = None
            m["ball_pitch_s"] = None
            m["ball_yolo_accepted"] = False
    fidelity = compute_ball_fidelity(
        samples, isolated_rejected=isolated,
        rejected_jumps=rejected_before + rejected_jumps,
        second_vote=second_vote)
    return samples, fidelity


def ball_is_confirmed(sample) -> bool:
    """¿Balón confirmado YOLO en esta muestra, para la posesión?

    Compatibilidad con muestras antiguas sin el flag: se acepta como
    confirmado un balón YOLO aceptado por el suavizado/Kalman.
    """
    if "ball_confirmed" in sample:
        return bool(sample.get("ball_confirmed"))
    ball_s = sample.get("ball_s") or {}
    return ball_s.get("fuente") == "yolo" and bool(
        sample.get("ball_yolo_accepted", sample.get("ball") is not None))
