"""YOLO11n SoccerNet ball como segundo voto del balón — borrador local.

Modelo decidido como mejor y más rápido solo para el balón
-----------------------------------------------------------
``bambezius/yolo11n-soccernet-ball`` (Hugging Face): un YOLO11n
afinado solo para detectar el balón con anotaciones de
SoccerNet-v3. Se carga con ``ultralytics.YOLO(".../best.pt")``.
YOLO11n es la variante más pequeña y rápida de YOLO11
(~2,6 M de parámetros, ~6,5 GFLOPs), una sola clase balón, frente
a YOLOv9c con 25,5 M de parámetros y 102,8 GFLOPs. Por eso es el
candidato decidido: el más rápido de los preentrenados solo-balón
revisados, sin reentrenar nada y sin correrlo en el C: local de
Josenrique (irá en Colab con GPU).

Advertencia honesta, antes de prometer nada
--------------------------------------------
La página del modelo en Hugging Face dice que ``best.pt`` es el
mejor checkpoint por mAP50-95 de validación, pero NO publica el
valor numérico del mAP. No se puede afirmar que mejore el balón
sin probarlo en su VEO. Además SoccerNet es retransmisión
profesional, no VEO en plano abierto, así que el dominio es
distinto: balón pequeño (3-5 px a 640, 6-10 px a 1280), cámara
abierta, otra iluminación. Frente al modelo propio de Josenrique
(balón precisión 0,652, recall 0,70 y mAP50 0,685 en 876 imágenes,
con etiquetas automáticas), este candidato solo se acepta si en
la comparación A/B la precisión del balón supera 0,652, el
recall no baja de 0,70 y los falsos positivos del balón bajan al
menos un 30 %. Este módulo NO sustituye al modelo base: solo
aporta candidatas de balón, solo en fotogramas dudosos.

Cómo funciona
-------------
1. ``best.pt`` se descarga de Hugging Face con
   ``hf_hub_download`` (``token=False``, repo público) o se usa
   la copia en caché local ``models/yolo11-soccernet/best.pt``
   (la misma ruta que sugiere la página:
   ``hf download bambezius/yolo11n-soccernet-ball best.pt
   --local-dir models/yolo11-soccernet``). Los pesos NUNCA se
   suben al repo.
2. Solo se invoca en fotogramas dudosos o sin balón base, con la
   misma política que el Paso 2 (``should_invoke_yolov9`` de
   ``ball_second_vote``): sin balón base, base de confianza baja
   (< 0,25) o base incompatible con la trayectoria prevista.
   Nunca en cada fotograma.
3. Una sola clase balón. Se filtra por los ids de clase cuyo
   nombre es balón; si el checkpoint trae una única clase sin
   nombre reconocido, se asume que es el balón (el repo es
   solo-balón) y se usa su id 0. Jugadores y árbitro no existen
   en este modelo: el base ya los detecta bien.
4. La decisión (acuerdo / recuperación / desacuerdo) reutiliza
   ``decide_second_vote`` del Paso 2, sin comparar confianzas
   entre modelos distintos. Una recuperación pasa después por la
   persistencia del Paso 1 (3 detecciones YOLO compatibles en
   0,5 s) antes de confirmarse.
5. No hay ninguna clave de API: Hugging Face es descarga pública
   y no se busca ninguna clave en el chat ni en archivos.

Este archivo es puro en su parte de normalización (solo stdlib):
``parse_soccernet_detections`` no importa ``ultralytics`` ni
``huggingface_hub``. Esos paquetes solo se importan cuando se
construye ``SoccernetBallClient``. Sin pesos y sin esos paquetes
no se hace ninguna llamada ni descarga.
"""
from __future__ import annotations

import math
from pathlib import Path

from ball_second_vote import decide_second_vote, should_invoke_yolov9

REPO_ID = "bambezius/yolo11n-soccernet-ball"
WEIGHTS_FILENAME = "best.pt"
# Ruta de caché local sugerida por la página del modelo.
DEFAULT_LOCAL_DIR = Path(__file__).resolve().parent / "models" / "yolo11-soccernet"
BALL_CLASS_NAMES = {"ball", "sports ball", "soccer ball", "football"}
DETECTOR_NAME = "soccernet_ball"


def new_soccernet_counts() -> dict:
    """Contadores del segundo voto SoccerNet, todos a cero."""
    return {
        "soccernet_invoked": 0,
        "soccernet_agreement": 0,
        "soccernet_recovered": 0,
        "soccernet_disagreement_rejected": 0,
    }


def count_soccernet_decision(counts: dict, decision: dict) -> None:
    """Suma una decisión SoccerNet a los contadores."""
    action = decision.get("action")
    if action == "agree":
        counts["soccernet_agreement"] = counts.get("soccernet_agreement", 0) + 1
    elif action == "recover":
        counts["soccernet_recovered"] = counts.get("soccernet_recovered", 0) + 1
    elif action == "reject_disagreement":
        counts["soccernet_disagreement_rejected"] = (
            counts.get("soccernet_disagreement_rejected", 0) + 1)


def extract_ball_class_ids(names):
    """Ids de clase balón a partir de ``model.names``.

    Devuelve los ids cuyo nombre es balón. Si el checkpoint trae
    una única clase sin nombre reconocido, se asume que es el
    balón (el repo es solo-balón) y se devuelve ``[0]``. Si hay
    varias clases y ninguna es balón, devuelve ``[]`` y el
    cliente rechazará el checkpoint.
    """
    if names is None:
        return []
    items = names.items() if isinstance(names, dict) else enumerate(names)
    ids = [int(i) for i, name in items
           if str(name).lower() in BALL_CLASS_NAMES]
    if ids:
        return ids
    total = len(names) if hasattr(names, "__len__") else 0
    if total == 1:
        return [0]
    return []


def parse_soccernet_detections(detections, width, height, confidence=0.2,
                               ball_class_ids=(0,)):
    """Normaliza detecciones YOLO a candidatas de balón.

    ``detections`` es un iterable de tuplas
    ``(x0, y0, x1, y1, conf, cls)`` en píxeles, como las que
    devuelve ``ultralytics`` (``boxes.xyxy``, ``boxes.conf``,
    ``boxes.cls``). Se devuelve el mismo formato de candidata que
    ``ball_detector.py`` (plano 0-100, ``px``/``py``, ``w``/``h``,
    ``conf``, ``detector="soccernet_ball"``), filtrando solo la
    clase balón. Las detecciones fuera de rango, sin confianza
    finita o por debajo del umbral se descartan; las cajas que se
    salen del fotograma se recortan.
    """
    if not 0 < confidence <= 1:
        raise ValueError("soccernet_conf must be in (0, 1].")
    try:
        width = float(width)
        height = float(height)
    except (TypeError, ValueError):
        return []
    if width <= 0 or height <= 0:
        return []
    allowed = {int(c) for c in (ball_class_ids or [])}
    candidates = []
    for det in detections or []:
        try:
            x0, y0, x1, y1, conf, cls = det
            conf = float(conf)
            cls = int(cls)
            x0, y0, x1, y1 = float(x0), float(y0), float(x1), float(y1)
        except (TypeError, ValueError):
            continue
        if cls not in allowed:
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1, conf)):
            continue
        if not confidence <= conf <= 1:
            continue
        x0, x1 = max(0.0, min(width, x0)), max(0.0, min(width, x1))
        y0, y1 = max(0.0, min(height, y0)), max(0.0, min(height, y1))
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
            "class_name": "ball",
        })
    return candidates


def decide_soccernet_vote(base, soccernet_candidates, pred, t, h_med) -> dict:
    """Decide entre balón base y candidatas SoccerNet.

    Reutiliza ``decide_second_vote`` del Paso 2 y reetiqueta la
    recuperación como ``soccernet_ball``. En acuerdo el balón
    sigue siendo el base, con ``ball_detector="both"``.
    """
    decision = decide_second_vote(base, soccernet_candidates, pred, t, h_med)
    if decision.get("action") == "recover":
        decision = dict(decision)
        decision["ball_detector"] = DETECTOR_NAME
        ball = decision.get("ball")
        if isinstance(ball, dict):
            ball = dict(ball)
            ball["detector"] = DETECTOR_NAME
            decision["ball"] = ball
    return decision


def should_invoke_soccernet(base, pred, t, h_med) -> bool:
    """¿Merece la pena correr SoccerNet en este fotograma?

    Misma política que el Paso 2: solo fotogramas dudosos o sin
    balón base. Así una prueba de 10 minutos no paga la doble
    inferencia en los ~6.000 fotogramas.
    """
    return should_invoke_yolov9(base, pred, t, h_med)


def _load_yolo_class():
    """Carga perezosa de ``ultralytics.YOLO``.

    Función aparte para que los tests puedan inyectar un modelo
    falso sin instalar ultralytics.
    """
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Instala Ultralytics con: pip install ultralytics"
        ) from error
    return YOLO


def _download_weights(repo_id=REPO_ID, filename=WEIGHTS_FILENAME):
    """Descarga ``best.pt`` de Hugging Face (repo público).

    Función aparte para que los tests puedan inyectarla sin red.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise RuntimeError(
            "Instala Hugging Face Hub con: pip install huggingface_hub"
        ) from error
    # Repo público: no se necesita login ni token.
    return hf_hub_download(repo_id, filename, token=False)


def _to_list(values):
    """Convierte un tensor de ultralytics (o una lista) a lista."""
    if values is None:
        return []
    cpu = getattr(values, "cpu", None)
    if callable(cpu):
        return cpu().tolist()
    return list(values)


class SoccernetBallClient:
    """Cliente fino de YOLO11n SoccerNet ball, solo balón.

    ``weights`` es la ruta a ``best.pt``. Si no se pasa, se usa
    la copia en caché ``models/yolo11-soccernet/best.pt`` y, si
    no existe, se descarga de Hugging Face. Los pesos nunca se
    suben al repo. No hay claves de API de ningún tipo.
    """

    def __init__(self, weights=None, confidence=0.2, device="cuda",
                 imgsz=1280, local_dir=None):
        if not 0 < confidence <= 1:
            raise ValueError("soccernet_conf must be in (0, 1].")
        if weights is None:
            cache = Path(local_dir) if local_dir else DEFAULT_LOCAL_DIR
            cached = cache / WEIGHTS_FILENAME
            if cached.is_file():
                weights = str(cached)
            else:
                weights = _download_weights()
        elif not Path(weights).is_file():
            raise FileNotFoundError(
                f"Soccernet ball weights not found: {weights}")
        yolo_class = _load_yolo_class()
        self.model = yolo_class(str(weights))
        self.class_ids = extract_ball_class_ids(self.model.names)
        if not self.class_ids:
            raise ValueError(
                "Soccernet checkpoint has no recognized ball class.")
        self.weights = str(weights)
        self.confidence, self.device, self.imgsz = confidence, device, imgsz

    def predict(self, frame, flip_x=False, flip_y=False):
        """Devuelve candidatas de balón para un fotograma (BGR/OpenCV)."""
        height, width = frame.shape[:2]
        results = self.model.predict(
            frame, classes=self.class_ids, conf=self.confidence,
            imgsz=self.imgsz, device=self.device, half=False, verbose=False)
        candidates = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            xyxy = _to_list(boxes.xyxy)
            confs = _to_list(boxes.conf)
            classes = _to_list(boxes.cls)
            for box, conf, cls in zip(xyxy, confs, classes):
                candidates.extend(parse_soccernet_detections(
                    [(box[0], box[1], box[2], box[3], conf, cls)],
                    width, height, confidence=self.confidence,
                    ball_class_ids=self.class_ids))
        if flip_x:
            for cand in candidates:
                cand["x"] = 100 - cand["x"]
        if flip_y:
            for cand in candidates:
                cand["y"] = 100 - cand["y"]
        return candidates
