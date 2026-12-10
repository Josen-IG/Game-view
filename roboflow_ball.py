"""RoboFlow alojado como segundo voto del balón — borrador local.

Por qué existe este módulo
---------------------------
Josenrique dijo el 2026-12-09 que NO quiere volver a reentrenar el
modelo: lo ha intentado muchas veces, cree haber llegado al límite
de lo que el reentrenamiento mejora el balón, y no quiere volver a
correrlo en local ni gastar memoria (su C: estaba lleno). Quiere
probar un modelo ya preentrenado, solo para el balón, sin correrlo
en local; jugadores y árbitro ya los detecta bien su modelo base.
Le interesa RoboFlow, que ha visto que a la gente le va muy bien.

Advertencia honesta, antes de prometer nada
--------------------------------------------
El modelo oficial de RoboFlow que más se ve,
``football-players-detection-3zvbc/20``, NO es solo balón: detecta
jugadores, portero, árbitro y balón. En la evaluación publicada de
su versión 1, el balón tiene precisión 0,794, recall 0,40 y
mAP50 0,42 (solo 35 balones en validación), frente al modelo propio
de Josenrique: precisión 0,652, recall 0,70 y mAP50 0,685 en 876
imágenes. La versión 20 no publica su mAP en RoboFlow Universe, así
que no se puede afirmar que mejore el balón sin probarlo en su VEO.
Los modelos de solo balón encontrados tampoco publican métricas.
Por eso este módulo NO sustituye al modelo base: solo aporta
candidatas de balón, solo en fotogramas dudosos, y solo se acepta
una recuperación si pasa los mismos criterios del Paso 2 y, en la
validación A/B, precisión del balón > 0,652, recall >= 0,70 y
falsos positivos del balón reducidos al menos un 30 %.

Cómo funciona
-------------
1. La inferencia corre en la API alojada de RoboFlow
   (``https://serverless.roboflow.com``) con ``inference-sdk``;
   nada se descarga ni se ejecuta en el C: local. La clave va por
   variable de entorno ``ROBOFLOW_API_KEY`` (o por cabecera
   Bearer); nunca se escribe en el código ni en los logs.
2. Solo se invoca en fotogramas dudosos o sin balón base, con la
   misma política que el Paso 2 (``should_invoke_yolov9`` de
   ``ball_second_vote``): sin balón base, base de confianza baja
   (< 0,25) o base incompatible con la trayectoria prevista.
3. Solo se filtra la clase balón. Las clases de personas del
   modelo oficial (jugador, portero, árbitro) se descartan: el
   base ya las detecta bien.
4. La decisión (acuerdo / recuperación / desacuerdo) reutiliza
   ``decide_second_vote`` del Paso 2, sin comparar confianzas
   entre modelos distintos. Una recuperación pasa después por la
   persistencia del Paso 1 (3 detecciones YOLO compatibles en
   0,5 s) antes de confirmarse.
5. El ``model_id`` es obligatorio y NO tiene un valor por
   defecto: Josenrique aún no ha pasado el enlace exacto del
   modelo que vio. No se asume que sea el oficial
   ``football-players-detection-3zvbc/20``.

Candidato alternativo, también sin reentrenar
----------------------------------------------
``bambezius/yolo11n-soccernet-ball`` (Hugging Face) es un YOLO11n
afinado solo para el balón con anotaciones SoccerNet-v3; se carga
con ``ultralytics.YOLO(".../best.pt")``. Tampoco publica mAP en su
página y SoccerNet es retransmisión profesional, no VEO en plano
abierto, así que también hay que probarlo en su vídeo. Ese modelo
sí se ejecutaría en Colab (GPU), no en su C:, y encaja en la misma
comparación A/B; no forma parte de este módulo, que es solo la
vía RoboFlow por API alojada.

Este archivo es puro en su parte de normalización (solo stdlib):
``parse_roboflow_predictions`` no importa ``inference-sdk``. El
cliente HTTP solo se importa cuando se construye
``RoboflowBallClient``. Sin clave, sin red y sin ``model_id`` no
se hace ninguna llamada.
"""
from __future__ import annotations

import math
import os

from ball_second_vote import decide_second_vote, should_invoke_yolov9

ROBOFLOW_API_URL = "https://serverless.roboflow.com"
# Modelo oficial citado solo como referencia, con la advertencia de
# arriba: NO es el modelo elegido hasta que Josenrique pase su enlace.
OFFICIAL_MODEL_ID = "football-players-detection-3zvbc/20"
BALL_CLASS_NAMES = {"ball", "sports ball", "soccer ball", "football"}
DETECTOR_NAME = "roboflow_ball"


def new_roboflow_counts() -> dict:
    """Contadores del segundo voto RoboFlow, todos a cero."""
    return {
        "roboflow_invoked": 0,
        "roboflow_agreement": 0,
        "roboflow_recovered": 0,
        "roboflow_disagreement_rejected": 0,
    }


def count_roboflow_decision(counts: dict, decision: dict) -> None:
    """Suma una decisión RoboFlow a los contadores."""
    action = decision.get("action")
    if action == "agree":
        counts["roboflow_agreement"] = counts.get("roboflow_agreement", 0) + 1
    elif action == "recover":
        counts["roboflow_recovered"] = counts.get("roboflow_recovered", 0) + 1
    elif action == "reject_disagreement":
        counts["roboflow_disagreement_rejected"] = (
            counts.get("roboflow_disagreement_rejected", 0) + 1)


def parse_roboflow_predictions(response, width, height, confidence=0.2):
    """Normaliza una respuesta de RoboFlow a candidatas de balón.

    La API devuelve ``{"predictions": [...]}`` donde cada predicción
    trae centro ``x``/``y`` y tamaño ``width``/``height`` en píxeles,
    ``class`` y ``confidence``. Se devuelve el mismo formato de
    candidata que ``ball_detector.py`` (plano 0-100, ``px``/``py``,
    ``w``/``h``, ``conf``, ``detector="roboflow_ball"``), filtrando
    solo la clase balón. Las predicciones fuera de rango, sin
    confianza finita o por debajo del umbral se descartan; las
    cajas que se salen del fotograma se recortan, como en el
    detector YOLOv9.
    """
    if not 0 < confidence <= 1:
        raise ValueError("roboflow_conf must be in (0, 1].")
    try:
        width = float(width)
        height = float(height)
    except (TypeError, ValueError):
        return []
    if width <= 0 or height <= 0:
        return []
    predictions = []
    if isinstance(response, dict):
        predictions = response.get("predictions") or []
    candidates = []
    for pred in predictions:
        if not isinstance(pred, dict):
            continue
        name = str(pred.get("class") or pred.get("class_name") or "").strip().lower()
        if name not in BALL_CLASS_NAMES:
            continue
        try:
            conf = float(pred.get("confidence"))
            cx = float(pred.get("x"))
            cy = float(pred.get("y"))
            w_px = float(pred.get("width"))
            h_px = float(pred.get("height"))
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (conf, cx, cy, w_px, h_px)):
            continue
        if not confidence <= conf <= 1:
            continue
        x0, x1 = max(0.0, min(width, cx - w_px / 2)), max(0.0, min(width, cx + w_px / 2))
        y0, y1 = max(0.0, min(height, cy - h_px / 2)), max(0.0, min(height, cy + h_px / 2))
        if x1 <= x0 or y1 <= y0:
            continue
        x = (x0 + x1) / 2 / width * 100
        y = (y0 + y1) / 2 / height * 100
        candidates.append({
            "x": x, "y": y,
            "px": (x0 + x1) / 2, "py": y1,
            "w": (x1 - x0) / width * 100,
            "h": (y1 - y0) / height * 100,
            "conf": conf, "pitch_x": None, "pitch_y": None,
            "detector": DETECTOR_NAME,
            "class_name": name,
        })
    return candidates


def decide_roboflow_vote(base, roboflow_candidates, pred, t, h_med) -> dict:
    """Decide entre balón base y candidatas RoboFlow.

    Reutiliza ``decide_second_vote`` del Paso 2 y reetiqueta la
    recuperación como ``roboflow_ball`` (ese módulo etiqueta
    ``yolov9_soccer_ball``). En acuerdo el balón sigue siendo el
    base, con ``ball_detector="both"``.
    """
    decision = decide_second_vote(base, roboflow_candidates, pred, t, h_med)
    if decision.get("action") == "recover":
        decision = dict(decision)
        decision["ball_detector"] = DETECTOR_NAME
        ball = decision.get("ball")
        if isinstance(ball, dict):
            ball = dict(ball)
            ball["detector"] = DETECTOR_NAME
            decision["ball"] = ball
    return decision


def should_invoke_roboflow(base, pred, t, h_med) -> bool:
    """¿Merece la pena llamar a la API en este fotograma?

    Misma política que el Paso 2: solo fotogramas dudosos o sin
    balón base. Así una prueba de 10 minutos no paga 6.000
    llamadas a la API.
    """
    return should_invoke_yolov9(base, pred, t, h_med)


class RoboflowBallClient:
    """Cliente fino de la API alojada de RoboFlow, solo balón.

    ``model_id`` es obligatorio (p. ej. el enlace que pase
    Josenrique, ``"workspace/model/20"``). La clave se lee de
    ``ROBOFLOW_API_KEY`` si no se pasa explícitamente; nunca se
    registra ni se guarda en disco.
    """

    def __init__(self, model_id, api_key=None, confidence=0.2,
                 api_url=ROBOFLOW_API_URL):
        if not model_id or not str(model_id).strip():
            raise ValueError(
                "roboflow model_id is required: pasame el enlace exacto "
                "del modelo de RoboFlow que viste para fijarlo aqui.")
        if not 0 < confidence <= 1:
            raise ValueError("roboflow_conf must be in (0, 1].")
        api_key = api_key or os.environ.get("ROBOFLOW_API_KEY")
        if not api_key:
            raise ValueError(
                "Falta ROBOFLOW_API_KEY: crea la clave gratuita en "
                "https://app.roboflow.com/settings/api y exportala; "
                "no la pegues en el codigo.")
        try:
            from inference_sdk import InferenceHTTPClient, InferenceConfiguration
        except ImportError as error:
            raise RuntimeError(
                "Instala el cliente de RoboFlow con: "
                "pip install inference-sdk"
            ) from error
        self.model_id = str(model_id).strip()
        self.confidence = confidence
        self.client = InferenceHTTPClient(
            api_url=api_url, api_key=api_key,
        ).configure(InferenceConfiguration(api_key_transport="header"))

    def predict(self, frame, flip_x=False, flip_y=False):
        """Devuelve candidatas de balón para un fotograma (BGR/OpenCV).

        ``inference-sdk`` acepta arrays NumPy; se le pasa el
        fotograma tal cual. El filtrado a balón lo hace
        ``parse_roboflow_predictions``.
        """
        height, width = frame.shape[:2]
        response = self.client.infer(frame, model_id=self.model_id)
        candidates = parse_roboflow_predictions(
            response, width, height, confidence=self.confidence)
        if flip_x:
            for cand in candidates:
                cand["x"] = 100 - cand["x"]
        if flip_y:
            for cand in candidates:
                cand["y"] = 100 - cand["y"]
        return candidates
