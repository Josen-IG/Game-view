"""Control territorial por Voronoi (Paso 7, adaptación del tutorial de RoboFlow).

El tutorial «Tutorial de IA para fútbol: Desde lo básico hasta las
estadísticas avanzadas con Python» (Roboflow, 2024) proyecta balón y
jugadores al campo con homografía y dibuja un diagrama de Voronoi de
control territorial por equipo. Aquí se adopta solo esa idea, con
posiciones métricas ya calibradas por nuestra homografía: cada celda
del campo pertenece al equipo de su jugador visible más cercano.

Solo stdlib, sin scipy. No se inventa ninguna posición: si no hay
homografía válida o falta un equipo entero en la muestra, el resultado
es ``unknown`` y no un porcentaje. Es DESCRIPTIVO hasta validarlo con
anotación humana: con cámara VEO que sigue al balón solo se ve una
parte del campo, así que el Voronoi se calcula con los jugadores
visibles, no con los 22. No cambia la posesión (que sigue siendo la
del Paso 1, solo con balón YOLO confirmado) ni los eventos.

La posesión del balón solo se usa como desempate opcional: si una
celda está exactamente a la misma distancia de ambos equipos, se
asigna al equipo que tiene la posesión suave en esa muestra; sin
posesión, la celda queda en empate.
"""
from __future__ import annotations

import math
import statistics

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

# Equipos de los porteros: cuentan como su equipo, como en la posesión.
_TEAM_OF = {
    "local": "local",
    "gk_local": "local",
    "visitante": "visitante",
    "gk_visitante": "visitante",
}

_TIE_EPS_M2 = 1e-9


def _clean_points(points, pitch_length, pitch_width):
    """Puntos (x, y) en metros dentro del campo; fuera o inválidos se ignoran."""
    out = []
    for point in points or []:
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            continue
        if (math.isfinite(x) and math.isfinite(y)
                and 0.0 <= x <= pitch_length and 0.0 <= y <= pitch_width):
            out.append((x, y))
    return out


def _pct(count, total):
    return round(100.0 * count / total, 1) if total else 0.0


def compute_territorial_control(local_points, visitante_points, ball_team=None,
                                pitch_length=PITCH_LENGTH_M,
                                pitch_width=PITCH_WIDTH_M, cell_m=1.0):
    """Voronoi de control territorial en una muestra.

    ``local_points`` / ``visitante_points`` son listas de (x, y) en
    metros de campo. ``ball_team`` ("local"/"visitante"/None) solo
    desempata celdas equidistantes. ``cell_m`` es el lado de la celda
    en metros (1,0 por defecto: rejilla 105x68).

    Devuelve un dict con ``status`` "ok" o "unknown". En "ok": porcentajes
    y celdas por equipo y en empate, área en m2, control por tercios en x
    (tercio_local 0-35 m, centro 35-70 m, tercio_visitante 70-105 m) y la
    rejilla como lista de filas de caracteres ('L', 'V', '=').
    """
    if cell_m is None or float(cell_m) <= 0:
        raise ValueError("cell_m debe ser mayor que 0.")
    if pitch_length <= 0 or pitch_width <= 0:
        raise ValueError("Las dimensiones del campo deben ser mayores que 0.")
    local = _clean_points(local_points, pitch_length, pitch_width)
    visitante = _clean_points(visitante_points, pitch_length, pitch_width)
    if not local or not visitante:
        return {
            "version": 1, "status": "unknown",
            "reason": "faltan_jugadores_de_un_equipo",
            "method": "Voronoi por jugador visible mas cercano; sin homografia "
                      "valida o sin un equipo no se calcula.",
        }
    nx = max(1, int(round(pitch_length / float(cell_m))))
    ny = max(1, int(round(pitch_width / float(cell_m))))
    cell_w = pitch_length / nx
    cell_h = pitch_width / ny
    cell_area = cell_w * cell_h
    counts = {"local": 0, "visitante": 0, "tie": 0}
    thirds = [{"local": 0, "visitante": 0, "tie": 0} for _ in range(3)]
    grid = []
    for iy in range(ny):
        cy = (iy + 0.5) * cell_h
        row = []
        for ix in range(nx):
            cx = (ix + 0.5) * cell_w
            d_local = min((cx - x) ** 2 + (cy - y) ** 2 for x, y in local)
            d_visitante = min((cx - x) ** 2 + (cy - y) ** 2 for x, y in visitante)
            if abs(d_local - d_visitante) <= _TIE_EPS_M2:
                owner = ball_team if ball_team in ("local", "visitante") else "tie"
            elif d_local < d_visitante:
                owner = "local"
            else:
                owner = "visitante"
            counts[owner] += 1
            thirds[min(2, int(cx / (pitch_length / 3.0)))][owner] += 1
            row.append({"local": "L", "visitante": "V", "tie": "="}[owner])
        grid.append("".join(row))
    total = nx * ny
    third_names = ("tercio_local", "centro", "tercio_visitante")
    return {
        "version": 1,
        "status": "ok",
        "method": "Voronoi por jugador visible mas cercano en rejilla de "
                  f"{cell_m} m; desempate por posesion del balon.",
        "cell_m": float(cell_m),
        "total_cells": total,
        "local_cells": counts["local"],
        "visitante_cells": counts["visitante"],
        "tie_cells": counts["tie"],
        "local_pct": _pct(counts["local"], total),
        "visitante_pct": _pct(counts["visitante"], total),
        "tie_pct": _pct(counts["tie"], total),
        "local_area_m2": round(counts["local"] * cell_area, 1),
        "visitante_area_m2": round(counts["visitante"] * cell_area, 1),
        "thirds": [
            {
                "name": third_names[i],
                "x_min_m": round(i * pitch_length / 3.0, 1),
                "x_max_m": round((i + 1) * pitch_length / 3.0, 1),
                "local_pct": _pct(t["local"], sum(t.values())),
                "visitante_pct": _pct(t["visitante"], sum(t.values())),
                "tie_pct": _pct(t["tie"], sum(t.values())),
            }
            for i, t in enumerate(thirds)
        ],
        "grid": grid,
    }


def territorial_control_from_sample(sample, cell_m=1.0,
                                    pitch_length=PITCH_LENGTH_M,
                                    pitch_width=PITCH_WIDTH_M):
    """Voronoi de una muestra de tracking.

    Lee ``people`` con ``pitch_x``/``pitch_y`` y ``team``. Exige
    ``pitch_ok``: sin homografía válida no hay control territorial.
    El desempate usa ``possession_suave`` de la muestra cuando es un
    equipo conocido. Devuelve el dict de
    ``compute_territorial_control`` más ``t`` de la muestra.
    """
    t = sample.get("t")
    if not sample.get("pitch_ok"):
        return {
            "version": 1, "status": "unknown",
            "reason": "sin_homografia_valida", "t": t,
            "method": "Voronoi por jugador visible mas cercano; sin homografia "
                      "valida o sin un equipo no se calcula.",
        }
    points = {"local": [], "visitante": []}
    for player in sample.get("people") or []:
        team = _TEAM_OF.get(player.get("team"))
        if team is None:
            continue
        try:
            x, y = float(player["pitch_x"]), float(player["pitch_y"])
        except (TypeError, ValueError, KeyError):
            continue
        points[team].append((x, y))
    ball_team = sample.get("possession_suave")
    result = compute_territorial_control(
        points["local"], points["visitante"],
        ball_team=ball_team if ball_team in ("local", "visitante") else None,
        pitch_length=pitch_length, pitch_width=pitch_width, cell_m=cell_m)
    result["t"] = t
    return result


def territorial_control_summary(samples, sample_every=25, cell_m=2.0,
                                pitch_length=PITCH_LENGTH_M,
                                pitch_width=PITCH_WIDTH_M):
    """Control territorial medio del partido a partir de las muestras.

    Calcula el Voronoi en una de cada ``sample_every`` muestras (a 10 fps,
    25 = una cada 2,5 s) con celdas de ``cell_m`` metros: a 1 m y en todas
    las muestras el coste en Python puro sería de decenas de segundos por
    partido (medido: ~24 ms por muestra a 1 m, ~6 ms a 2 m). Agrega la media
    de los porcentajes por muestra; no pondera por duración porque el
    muestreo es regular. Sin muestras válidas, ``status`` es "unknown".
    """
    used = []
    unknown = 0
    for i, sample in enumerate(samples or []):
        if i % sample_every:
            continue
        result = territorial_control_from_sample(
            sample, cell_m=cell_m,
            pitch_length=pitch_length, pitch_width=pitch_width)
        if result["status"] == "ok":
            used.append(result)
        else:
            unknown += 1
    if not used:
        return {
            "version": 1, "status": "unknown",
            "reason": "sin_muestras_con_homografia_valida_y_ambos_equipos",
            "muestras_usadas": 0,
            "muestras_sin_datos": unknown,
            "method": "Voronoi por jugador visible mas cercano; media de "
                      "las muestras validas.",
        }

    def _mean(key):
        return round(sum(r[key] for r in used) / len(used), 1)

    return {
        "version": 1,
        "status": "ok",
        "method": "Voronoi por jugador visible mas cercano; media de las "
                  "muestras validas (una de cada "
                  f"{sample_every}, celdas de {cell_m} m).",
        "cell_m": float(cell_m),
        "sample_every": sample_every,
        "muestras_usadas": len(used),
        "muestras_sin_datos": unknown,
        "local_pct": _mean("local_pct"),
        "visitante_pct": _mean("visitante_pct"),
        "tie_pct": _mean("tie_pct"),
        "local_pct_mediana": round(statistics.median(
            r["local_pct"] for r in used), 1),
        "thirds": [
            {
                "name": used[0]["thirds"][i]["name"],
                "local_pct": round(sum(r["thirds"][i]["local_pct"]
                                       for r in used) / len(used), 1),
                "visitante_pct": round(sum(r["thirds"][i]["visitante_pct"]
                                           for r in used) / len(used), 1),
                "tie_pct": round(sum(r["thirds"][i]["tie_pct"]
                                     for r in used) / len(used), 1),
            }
            for i in range(3)
        ],
    }
