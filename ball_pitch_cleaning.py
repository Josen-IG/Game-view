"""Limpieza de la trayectoria del balón en metros de campo (Paso 7).

Adaptación de la regla del tutorial de RoboFlow «Tutorial de IA para
fútbol» (2024): allí se descarta una detección del balón si entre dos
detecciones consecutivas se mueve más de 5 m, y se eliminan los
fotogramas con más de un balón. En Game-view esas dos ideas ya estaban
cubiertas antes del Paso 7, y NO se duplican:

- Más de un balón por fotograma: ``_elegir_balon`` ya elige UNA sola
  candidata por fotograma (por compatibilidad con la trayectoria, no
  solo por confianza), y el segundo voto del Paso 2 no reabre un
  desacuerdo rechazado. Descartar el fotograma entero, como RoboFlow,
  perdería más balón del que limpia.
- Salto imposible en escena: ``_suavizar_balon`` ya filtra saltos de
  más de 25 alturas/s y ``_limpiar_picos_balon`` quita los picos de
  teletransporte y vuelta, y el Kalman rechaza innovaciones imposibles.
  La velocidad en campo ya se capa a 35 m/s (PITCH_MAX_SPEED_MS).

El hueco real que quedaba es la trayectoria EN METROS (``ball_pitch_s``):
un punto que implica más de 35 m/s seguía en la trayectoria aunque la
distancia recorrida no lo acumulara (esa guarda ya existía): contaba en
los tercios de campo y se dibujaba en el radar. Un salto de la
homografía puede mover el balón en metros sin moverlo en escena, así
que el filtro de escena no lo ve.

Este módulo limpia solo eso, en metros y después de la corrección del
eje x y del rechazo de saltos colectivos: un punto se descarta si el
salto desde el último punto aceptado implica más de 35 m/s y el
siguiente punto no lo confirma (misma lógica de "pendiente" que
``_suavizar_balon``), y se quitan los picos de salto y vuelta. No toca
``ball_s`` ni ``ball`` en escena, no toca la posesión (Paso 1) ni los
eventos. Solo stdlib.
"""
from __future__ import annotations

import math

# Tope físico de la velocidad del balón en campo, mismo que
# PITCH_MAX_SPEED_MS en video_track.py (~126 km/h; más rápido es
# artefacto de homografía o balón falso). El umbral de 5 m de RoboFlow
# entre detecciones a 25 fps serían 125 m/s; a nuestro muestreo de
# 10 fps serían 50 m/s. Se usa 35 m/s porque es el tope ya adoptado
# en el resto del módulo y es más estricto que el del tutorial.
MAX_PITCH_BALL_SPEED_MS = 35.0
LOOKBACK_S = 0.5


def _speed(p0, p1):
    dt = p1[0] - p0[0]
    if dt <= 0:
        return None
    return math.hypot(p1[1] - p0[1], p1[2] - p0[2]) / dt


def clean_pitch_ball_points(points, max_speed_ms=MAX_PITCH_BALL_SPEED_MS):
    """Limpia una trayectoria del balón en metros de campo.

    ``points`` es una lista de (t, x, y) o None, en orden de tiempo.
    Devuelve (limpia, eliminados): la misma lista con los puntos
    imposibles sustituidos por None, y cuántos se quitaron. Un punto
    se quita si: (1) el salto desde el último aceptado supera
    ``max_speed_ms`` y el siguiente punto no lo confirma (está cerca
    del último aceptado, no del punto dudoso); o (2) es un pico, con
    velocidad de entrada y de salida por encima del tope pero velocidad
    saltándolo por debajo (teletransporte y vuelta). Dos pasadas de
    picos, como ``_limpiar_picos_balon``. Sin al menos 3 puntos
    medidos no se quita nada.
    """
    measured = [(i, p) for i, p in enumerate(points) if p is not None]
    if len(measured) < 3:
        return list(points), 0
    removed = set()
    # Pasada 1, saltos sin confirmar (lógica de pendiente): se acepta
    # el punto dudoso solo si el siguiente lo confirma.
    kept = []
    pending = None
    for idx, point in measured:
        if not kept:
            kept.append((idx, point))
            continue
        last = kept[-1][1]
        speed = _speed(last, point)
        if speed is None:
            removed.add(idx)
            continue
        if speed <= max_speed_ms:
            if pending is not None:
                # El punto confirma el último aceptado, no el dudoso.
                removed.add(pending[0])
                pending = None
            kept.append((idx, point))
        elif pending is not None:
            pending_point = pending[1]
            if _speed(pending_point, point) is not None and (
                    _speed(pending_point, point) <= max_speed_ms):
                kept.append(pending)
                kept.append((idx, point))
                pending = None
            elif _speed(last, point) is not None and (
                    _speed(last, point) <= max_speed_ms):
                removed.add(pending[0])
                kept.append((idx, point))
                pending = None
            else:
                removed.add(pending[0])
                pending = (idx, point)
        else:
            pending = (idx, point)
    if pending is not None:
        removed.add(pending[0])
    # Pasada 2, picos (salto y vuelta): dos pasadas, como en escena.
    current = [(idx, point) for idx, point in kept]
    for _ in range(2):
        if len(current) < 3:
            break
        drop = set()
        for k in range(1, len(current) - 1):
            v_in = _speed(current[k - 1][1], current[k][1])
            v_out = _speed(current[k][1], current[k + 1][1])
            v_skip = _speed(current[k - 1][1], current[k + 1][1])
            if (v_in is not None and v_out is not None and v_skip is not None
                    and v_in > max_speed_ms and v_out > max_speed_ms
                    and v_skip <= max_speed_ms):
                drop.add(k)
        if not drop:
            break
        for k in sorted(drop, reverse=True):
            removed.add(current[k][0])
        current = [item for k, item in enumerate(current) if k not in drop]
    cleaned = [None if i in removed else p for i, p in enumerate(points)]
    return cleaned, len(removed)


def apply_pitch_ball_cleaning(muestras, max_speed_ms=MAX_PITCH_BALL_SPEED_MS):
    """Descarta de ``ball_pitch_s`` los puntos imposibles en metros.

    Solo pone a None el ``ball_pitch_s`` de las muestras rechazadas;
    no toca ``ball``, ``ball_s`` ni ``ball_yolo_accepted``. Devuelve
    cuántos puntos se eliminaron. Sin al menos 3 muestras con balón
    en campo no se quita nada.
    """
    points = []
    for muestra in muestras or []:
        pos = muestra.get("ball_pitch_s")
        if pos is None:
            points.append(None)
        else:
            try:
                points.append((float(muestra["t"]),
                               float(pos["x"]), float(pos["y"])))
            except (TypeError, ValueError, KeyError):
                points.append(None)
    _cleaned, removed = clean_pitch_ball_points(points, max_speed_ms)
    if not removed:
        return 0
    for muestra, point in zip(muestras, _cleaned):
        if point is None and muestra.get("ball_pitch_s") is not None:
            muestra["ball_pitch_s"] = None
    return removed


def recompute_ball_speed_ms(muestras, max_speed_ms=MAX_PITCH_BALL_SPEED_MS,
                            lookback_s=LOOKBACK_S):
    """Recalcula ``ball_speed_ms`` desde el ``ball_pitch_s`` limpio.

    Misma fórmula que la cola de ``_corregir_eje_x_campo``: distancia
    al ``ball_pitch_s`` anterior dentro de 0,5 s, capada al tope
    físico; 0,0 sin anterior válido. Se llama después de limpiar para
    que la velocidad no se calcule desde un punto ya descartado.
    """
    for i, muestra in enumerate(muestras or []):
        pos = muestra.get("ball_pitch_s")
        if pos is None:
            muestra["ball_speed_ms"] = 0.0
            continue
        v_ms = 0.0
        j = i
        while j > 0 and muestras[j]["t"] > muestra["t"] - lookback_s:
            j -= 1
        anterior = muestras[j] if j < i else None
        if (anterior is not None and anterior.get("ball_pitch_s") is not None
                and anterior["t"] < muestra["t"]):
            dt = muestra["t"] - anterior["t"]
            if dt > 0:
                v_ms = min(math.hypot(
                    pos["x"] - anterior["ball_pitch_s"]["x"],
                    pos["y"] - anterior["ball_pitch_s"]["y"]) / dt,
                    max_speed_ms)
        muestra["ball_speed_ms"] = v_ms
