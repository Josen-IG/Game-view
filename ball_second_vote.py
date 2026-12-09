"""YOLOv9 como segundo voto del balón — Paso 2 (Game-view).

Problema que deja el Paso 1: YOLOv9 (``ball_detector.py``,
``SoccerBallDetector``, checkpoint ``acatorcini/yolov9-soccer-ball``
rev ``b30df5a``) solo corría cuando el modelo base no daba ninguna
candidata a balón. Nunca corregía una candidata base incorrecta
(línea blanca, pie), y no había contabilidad de acuerdo/desacuerdo.
El veredicto de Josenrique tras probar el Paso 1 en local fue que el
balón ya no se pierde tanto, pero que puede mejorar aún más: este paso
usa YOLOv9 para recuperar balón en los fotogramas dudosos, sin
reintroducir falsos positivos.

Reglas (este módulo es puro, solo stdlib, como ``ball_fidelity.py``):

1. YOLOv9 NO corre en todos los fotogramas. Solo se invoca en un
   fotograma dudoso o sin balón base: sin candidata base, candidata
   base de confianza baja, o candidata base incompatible con la
   trayectoria prevista. La tasa de invocación se cuenta
   (``yolov9_invoked``) para medir el coste de la doble inferencia.
2. Acuerdo: base y YOLOv9 cercanas en el mismo fotograma. La
   distancia máxima es ``AGREEMENT_MAX_DIST = 4,0`` unidades de plano
   (0-100), que es exactamente ``BALL_SEL_SIGMA_0`` de
   ``_elegir_balon`` en ``video_track.py``: la incertidumbre base de
   posición que ya usa la selección del balón. Dos detecciones del
   mismo balón en el mismo fotograma deben estar dentro de una sigma;
   no es un umbral nuevo inventado para este paso.
3. Compatibilidad con la predicción: se reutiliza el criterio de
   ``_elegir_balon`` — posición prevista por velocidad constante,
   ``sigma = 4,0 + 6,0 * dt`` (``BALL_SEL_SIGMA_0`` /
   ``BALL_SEL_SIGMA_V``), proximidad gaussiana y tamaño plausible
   (balón ~12% de la altura mediana de un jugador, ratio plausible
   0,4-2,5) — con dos diferencias deliberadas: (a) la confianza NO
   entra en la puntuación, porque las confianzas de dos modelos
   distintos no son comparables; (b) el umbral de aceptación es el
   mismo ``BALL_SEL_MIN_SCORE = 0,15`` de ``_elegir_balon``.
   Además, la velocidad implícita desde la última posición prevista
   no puede superar 25 alturas/s (``BALL_MAX_SPEED_BH``; un tiro
   durísimo son ~17 alturas/s).
4. Recuperación: base ausente, o base incompatible con la predicción
   / de confianza baja, y YOLOv9 compatible con la predicción (o, sin
   predicción, de tamaño plausible). La candidata recuperada se
   acepta como balón YOLO con ``detector="yolov9_soccer_ball"``.
   Para recuperar se exige además tamaño plausible estricto
   (ratio 0,4-2,5), porque aquí YOLOv9 crea un balón donde el base
   no vio ninguno: el listón es más alto que para corroborar uno
   que ya existe.
5. Desacuerdo: ambas presentes, lejos entre sí y ninguna con
   compatibilidad clara con la predicción (o sin predicción y sin
   forma de arbitrar). NO se elige a ciegas la de más confianza.
   Se deja sin balón en esa muestra y que el Kalman / la
   interpolación del post-proceso gestione el hueco, y se cuenta
   en ``yolov9_disagreement_rejected``.
6. Confianza baja del base: ``BASE_LOW_CONFIDENCE = 0,25``. No es
   arbitrario: es el valor que el docstring de ``ball_fidelity.py``
   documenta como el punto en el que el balón casi desaparece
   (a 0,25 el balón queda en ~2% de las muestras a 640). Por debajo
   de 0,25 la detección base es evidencia débil y merece un segundo
   voto; por encima, si además es compatible con la trayectoria,
   el base se da por bueno sin invocar a YOLOv9.
7. Un balón recuperado por YOLOv9 NO salta la persistencia del
   Paso 1: en ``video_track.py`` pasa por ``apply_ball_fidelity``
   (3 detecciones YOLO compatibles en 0,5 s) como cualquier balón
   YOLO antes de confirmarse y alimentar la posesión.

Las confianzas entre modelos nunca se comparan. Dentro de YOLOv9,
si hay varias candidatas, se elige por puntuación de compatibilidad
con la trayectoria y el tamaño, no por confianza.
"""
from __future__ import annotations

import math

from ball_fidelity import BALL_MAX_SPEED_BH

# Criterio de _elegir_balon (video_track.py), reutilizado tal cual.
# Mantener sincronizado con BALL_SEL_SIGMA_0 / BALL_SEL_SIGMA_V /
# BALL_SEL_MIN_SCORE de video_track.py.
SEL_SIGMA_0 = 4.0
SEL_SIGMA_V = 6.0
SEL_MIN_SCORE = 0.15
# Acuerdo entre dos detecciones del mismo fotograma: una sigma base.
AGREEMENT_MAX_DIST = SEL_SIGMA_0
# Tamaño esperado del balón: ~12% de la altura mediana de un jugador
# (mismo criterio que _elegir_balon) y rango plausible 0,4-2,5.
BALL_HEIGHT_RATIO = 0.12
SIZE_RATIO_MIN = 0.4
SIZE_RATIO_MAX = 2.5
# Confianza base por debajo de la cual la detección es evidencia débil
# (ver docstring, punto 6).
BASE_LOW_CONFIDENCE = 0.25
# Hueco máximo tras el cual la predicción deja de ser útil, igual que
# KALMAN_MAX_GAP_S en video_track.py.
MAX_PRED_GAP_S = 1.0
# Suavizado de la velocidad prevista, igual que BALL_SEL_VEL_EMA.
VEL_EMA = 0.5


def new_second_vote_counts() -> dict:
    """Contadores del Paso 2, todos a cero."""
    return {
        "yolov9_invoked": 0,
        "yolov9_agreement": 0,
        "yolov9_recovered": 0,
        "yolov9_disagreement_rejected": 0,
    }


def count_decision(counts: dict, decision: dict) -> None:
    """Suma una decisión a los contadores (la invocación la cuenta
    quien llama a ``specialist.predict``, no esta función)."""
    action = decision.get("action")
    if action == "agree":
        counts["yolov9_agreement"] = counts.get("yolov9_agreement", 0) + 1
    elif action == "recover":
        counts["yolov9_recovered"] = counts.get("yolov9_recovered", 0) + 1
    elif action == "reject_disagreement":
        counts["yolov9_disagreement_rejected"] = (
            counts.get("yolov9_disagreement_rejected", 0) + 1)


def _pos(candidate):
    try:
        return float(candidate["x"]), float(candidate["y"])
    except (KeyError, TypeError, ValueError):
        return None


def _conf(candidate):
    try:
        conf = float(candidate.get("conf"))
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return conf if math.isfinite(conf) else 0.0


def predicted_position(pred, t):
    """Posición prevista por velocidad constante, o None sin predicción."""
    if not pred:
        return None
    try:
        dt = float(t) - float(pred["t"])
        return (float(pred["x"]) + float(pred["vx"]) * dt,
                float(pred["y"]) + float(pred["vy"]) * dt, dt)
    except (KeyError, TypeError, ValueError):
        return None


def _size_ratio(candidate, h_med):
    """Ratio altura del balón / altura esperada, o None sin h_med."""
    if h_med is None:
        return None
    try:
        h_med = float(h_med)
        h = float(candidate["h"])
    except (KeyError, TypeError, ValueError):
        return None
    if h_med <= 0 or h <= 0:
        return None
    return h / (BALL_HEIGHT_RATIO * h_med)


def is_plausible_size(candidate, h_med) -> bool:
    """Tamaño plausible estricto (ratio 0,4-2,5); sin h_med no se juzga."""
    ratio = _size_ratio(candidate, h_med)
    if ratio is None:
        return True
    return SIZE_RATIO_MIN <= ratio <= SIZE_RATIO_MAX


def _size_factor(candidate, h_med) -> float:
    """Factor de tamaño de _elegir_balon: 1 en rango, decae fuera."""
    ratio = _size_ratio(candidate, h_med)
    if ratio is None:
        return 1.0
    if SIZE_RATIO_MIN <= ratio <= SIZE_RATIO_MAX:
        return 1.0
    if ratio < SIZE_RATIO_MIN:
        return max(0.3, ratio / SIZE_RATIO_MIN)
    return max(0.2, SIZE_RATIO_MAX / ratio)


def compatibility_score(candidate, pred, t, h_med):
    """Puntuación de compatibilidad con la trayectoria prevista.

    Igual que ``_elegir_balon`` pero SIN el factor de confianza
    (las confianzas entre modelos no son comparables): proximidad
    gaussiana a la posición prevista por el factor de tamaño.
    Devuelve None sin predicción.
    """
    pos = _pos(candidate)
    predicted = predicted_position(pred, t)
    if pos is None or predicted is None:
        return None
    px, py, dt = predicted
    if dt > MAX_PRED_GAP_S:
        return None
    sigma = SEL_SIGMA_0 + SEL_SIGMA_V * max(0.0, dt)
    d = math.hypot(pos[0] - px, pos[1] - py)
    prox = math.exp(-0.5 * (d / sigma) ** 2)
    return prox * (0.5 + 0.5 * _size_factor(candidate, h_med))


def _implied_speed_bh(candidate, pred, t, h_med):
    """Velocidad implícita desde la última posición prevista, en
    alturas/s. None si no se puede calcular (sin predicción, sin
    h_med o dt <= 0)."""
    pos = _pos(candidate)
    if pos is None or not pred or h_med is None:
        return None
    try:
        dt = float(t) - float(pred["t"])
        h_med = float(h_med)
    except (KeyError, TypeError, ValueError):
        return None
    if dt <= 0 or h_med <= 0:
        return None
    dist = math.hypot(pos[0] - float(pred["x"]),
                      pos[1] - float(pred["y"]))
    return dist / h_med / dt


def is_compatible_with_prediction(candidate, pred, t, h_med) -> bool:
    """¿Candidata compatible con la trayectoria prevista?

    Requiere puntuación >= 0,15 (BALL_SEL_MIN_SCORE) y velocidad
    implícita <= 25 alturas/s. Sin predicción no hay evidencia de
    trayectoria: devuelve False (el llamador decide con otros
    criterios, no se inventa compatibilidad).
    """
    if pred is None:
        return False
    score = compatibility_score(candidate, pred, t, h_med)
    if score is None or score < SEL_MIN_SCORE:
        return False
    speed = _implied_speed_bh(candidate, pred, t, h_med)
    if speed is not None and speed > BALL_MAX_SPEED_BH:
        return False
    return True


def are_in_agreement(base, yolov9) -> bool:
    """¿Dos detecciones del mismo fotograma son el mismo balón?

    Distancia entre centros <= 4,0 unidades de plano (una sigma base
    de _elegir_balon). No usa confianzas.
    """
    a, b = _pos(base), _pos(yolov9)
    if a is None or b is None:
        return False
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= AGREEMENT_MAX_DIST


def is_low_confidence_base(base) -> bool:
    """¿Candidata base de confianza baja (< 0,25)?"""
    if base is None:
        return False
    return _conf(base) < BASE_LOW_CONFIDENCE


def should_invoke_yolov9(base, pred, t, h_med) -> bool:
    """¿Merece la pena correr YOLOv9 en este fotograma?

    Sí si no hay balón base, si el base es de confianza baja, o si
    el base es incompatible con la trayectoria prevista. No si el
    base es confiado y compatible (o si no hay predicción con la que
    juzgarlo y es confiado: sin evidencia en contra, el base manda).
    """
    if base is None:
        return True
    if is_low_confidence_base(base):
        return True
    if pred is not None and not is_compatible_with_prediction(
            base, pred, t, h_med):
        return True
    return False


def _best_yolov9(candidates, pred, t, h_med, base=None):
    """Mejor candidata YOLOv9 por compatibilidad con la trayectoria.

    Solo se descarta por tamaño inverosímil: una candidata con
    puntuación baja sigue siendo la mejor disponible y en
    ``decide_second_vote`` se juzga como desacuerdo, no como
    ausencia de segundo voto. Sin predicción, por cercanía al base
    (si lo hay) y tamaño plausible. Nunca por confianza: dentro de
    YOLOv9 la confianza ordena, pero aquí manda la trayectoria.
    """
    if not candidates:
        return None
    scored = []
    for cand in candidates:
        if not is_plausible_size(cand, h_med):
            continue
        score = compatibility_score(cand, pred, t, h_med)
        if pred is not None:
            # Se elige por puntuación aunque esté por debajo del
            # umbral: la compatibilidad se juzga en decide_second_vote
            # (una candidata incompatible es un desacuerdo, no una
            # ausencia de segundo voto). La velocidad implícita
            # también se juzga allí, no aquí.
            scored.append((score if score is not None else -1.0, cand))
        else:
            # Sin predicción: cercanía al base como único ancla.
            if base is not None:
                a, b = _pos(base), _pos(cand)
                dist = math.hypot(a[0] - b[0], a[1] - b[1]) if a and b else 1e9
                scored.append((-dist, cand))
            else:
                scored.append((0.0, cand))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def decide_second_vote(base, yolov9_candidates, pred, t, h_med) -> dict:
    """Decide entre balón base y candidatas YOLOv9.

    Devuelve ``{"action", "ball", "ball_detector", "reason"}``.
    Acciones: ``agree`` (el base, corroborado), ``recover`` (YOLOv9
    sustituye al base o cubre su ausencia), ``keep_base`` (el base
    gana: es compatible o empata), ``reject_disagreement`` (ninguno
    convence: sin balón en la muestra) y ``no_ball`` (sin base y
    YOLOv9 tampoco convence).
    """
    candidates = list(yolov9_candidates or [])
    if not candidates:
        if base is not None:
            return {"action": "keep_base", "ball": base,
                    "ball_detector": "base",
                    "reason": "YOLOv9 no da candidatas; se queda el base."}
        return {"action": "no_ball", "ball": None, "ball_detector": None,
                "reason": "Sin balón base ni candidatas YOLOv9."}

    if base is None:
        best = _best_yolov9(candidates, pred, t, h_med)
        if best is not None and (
                pred is None
                or is_compatible_with_prediction(best, pred, t, h_med)):
            return {"action": "recover", "ball": best,
                    "ball_detector": "yolov9_soccer_ball",
                    "reason": "Sin balón base; YOLOv9 compatible con "
                              "la trayectoria (o de tamaño plausible "
                              "sin predicción)."}
        return {"action": "no_ball", "ball": None, "ball_detector": None,
                "reason": "Sin balón base y ninguna candidata YOLOv9 "
                          "compatible con la trayectoria."}

    # Hay base y hay candidatas YOLOv9.
    best = _best_yolov9(candidates, pred, t, h_med, base=base)
    if best is None:
        # YOLOv9 no aporta ninguna candidata usable (tamaño
        # inverosímil o incompatible): no es un desacuerdo, es
        # ausencia de segundo voto; se queda el base, que la
        # persistencia del Paso 1 filtrará si es aislado.
        return {"action": "keep_base", "ball": base,
                "ball_detector": "base",
                "reason": "YOLOv9 no da ninguna candidata usable; "
                          "se queda el base."}
    if are_in_agreement(base, best):
        return {"action": "agree", "ball": base, "ball_detector": "both",
                "reason": "Base y YOLOv9 coinciden en el mismo balón."}
    if pred is None:
        # Sin trayectoria no se puede arbitrar entre dos detecciones
        # distintas: si el base es confiado, manda; si es débil,
        # no se elige a ciegas.
        if not is_low_confidence_base(base):
            return {"action": "keep_base", "ball": base,
                    "ball_detector": "base",
                    "reason": "Sin predicción y base confiado; el base "
                              "manda sin comparar confianzas."}
        return {"action": "reject_disagreement", "ball": None,
                "ball_detector": None,
                "reason": "Sin predicción, base débil y YOLOv9 lejos "
                          "del base: no se elige a ciegas."}
    base_ok = is_compatible_with_prediction(base, pred, t, h_med)
    v9_ok = best is not None and is_compatible_with_prediction(
        best, pred, t, h_med)
    if base_ok and not v9_ok:
        return {"action": "keep_base", "ball": base,
                "ball_detector": "base",
                "reason": "El base es compatible con la trayectoria y "
                          "YOLOv9 no; YOLOv9 es el atípico."}
    if v9_ok and not base_ok:
        return {"action": "recover", "ball": best,
                "ball_detector": "yolov9_soccer_ball",
                "reason": "El base es incompatible con la trayectoria "
                          "y YOLOv9 sí es compatible: se recupera."}
    if base_ok and v9_ok:
        # Ambos compatibles con la trayectoria pero lejos entre sí
        # (incertidumbre grande tras un hueco): empate que gana el
        # base, modelo principal, sin comparar confianzas.
        return {"action": "keep_base", "ball": base,
                "ball_detector": "base",
                "reason": "Ambos compatibles con la trayectoria; "
                          "empate que gana el base."}
    return {"action": "reject_disagreement", "ball": None,
            "ball_detector": None,
            "reason": "Base y YOLOv9 lejos entre sí y ninguno "
                      "compatible con la trayectoria: sin balón."}


def update_prediction(pred, ball, t):
    """Actualiza el predictor de velocidad constante del segundo voto.

    Igual que la actualización de ``_elegir_balon`` (EMA 0,5 de la
    velocidad implícita); se reinicia si no hay predicción o el hueco
    supera 1 s. Se mantiene aparte de ``balon_pred`` porque la UI
    corre con ``ball_sel=False`` y ese predictor no se actualiza.
    Devuelve el nuevo predictor (o None sin balón).
    """
    pos = _pos(ball) if ball is not None else None
    if pos is None:
        return pred
    if pred is None:
        return {"x": pos[0], "y": pos[1], "vx": 0.0, "vy": 0.0, "t": float(t)}
    try:
        dt = float(t) - float(pred["t"])
    except (KeyError, TypeError, ValueError):
        return {"x": pos[0], "y": pos[1], "vx": 0.0, "vy": 0.0, "t": float(t)}
    if dt > MAX_PRED_GAP_S or dt <= 0:
        if dt <= 0:
            return pred
        return {"x": pos[0], "y": pos[1], "vx": 0.0, "vy": 0.0, "t": float(t)}
    ivx = (pos[0] - float(pred["x"])) / dt
    ivy = (pos[1] - float(pred["y"])) / dt
    return {"x": pos[0], "y": pos[1],
            "vx": (1.0 - VEL_EMA) * float(pred["vx"]) + VEL_EMA * ivx,
            "vy": (1.0 - VEL_EMA) * float(pred["vy"]) + VEL_EMA * ivy,
            "t": float(t)}
