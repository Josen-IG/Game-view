"""YOLO11n SoccerNet ball como segundo voto del balón — borrador local.

Pruebas sintéticas con mocks de ultralytics: verifican la
normalización de las detecciones (solo clase balón, coordenadas
en plano 0-100, recorte y umbral de confianza), los ids de clase
balón, que el cliente exige pesos existentes y ultralytics
instalado (sin descargar pesos reales ni llamar a la red) y que
la decisión reutiliza el Paso 2 con la etiqueta soccernet_ball.
No miden precisión en vídeo real: el modelo no publica mAP
numérico y SoccerNet es retransmisión profesional, no VEO.
"""
import os
import tempfile
import unittest
from unittest.mock import patch

from soccernet_ball import (
    SoccernetBallClient,
    count_soccernet_decision,
    decide_soccernet_vote,
    extract_ball_class_ids,
    new_soccernet_counts,
    parse_soccernet_detections,
    should_invoke_soccernet,
)


def _detections():
    # (x0, y0, x1, y1, conf, cls) en píxeles, fotograma 1000x500.
    return [
        (490, 240, 510, 260, 0.8, 0),   # balón centrado
        (100, 100, 140, 180, 0.99, 1),  # otra clase: se descarta
        (690, 290, 710, 310, 0.1, 0),   # balón de confianza baja
    ]


def _cand(x, y, conf=0.8, h=1.2):
    return {"x": float(x), "y": float(y), "conf": float(conf),
            "h": float(h), "w": 1.0, "px": 0.0, "py": 0.0,
            "pitch_x": None, "pitch_y": None}


def _pred(x=50.0, y=50.0, vx=0.0, vy=0.0, t=0.0):
    return {"x": float(x), "y": float(y), "vx": float(vx),
            "vy": float(vy), "t": float(t)}


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    names = {0: "ball"}

    def __init__(self, weights):
        self.weights = weights
        self.predict_calls = []

    def predict(self, frame, classes=None, conf=None, imgsz=None,
                device=None, half=False, verbose=False):
        self.predict_calls.append({"classes": classes, "conf": conf})
        return [_FakeResult(_FakeBoxes(
            [[490, 240, 510, 260]], [0.8], [0]))]


class ParseTests(unittest.TestCase):
    def test_only_ball_class_is_kept_and_coordinates_are_0_to_100(self):
        cands = parse_soccernet_detections(_detections(), 1000, 500)
        self.assertEqual(1, len(cands))
        cand = cands[0]
        self.assertAlmostEqual(50.0, cand["x"])
        self.assertAlmostEqual(50.0, cand["y"])
        self.assertAlmostEqual(2.0, cand["w"])
        self.assertAlmostEqual(4.0, cand["h"])
        self.assertEqual(0.8, cand["conf"])
        self.assertEqual("soccernet_ball", cand["detector"])

    def test_low_confidence_ball_is_dropped(self):
        cands = parse_soccernet_detections(_detections(), 1000, 500,
                                           confidence=0.2)
        self.assertTrue(all(c["conf"] >= 0.2 for c in cands))
        self.assertEqual(1, len(cands))

    def test_empty_or_malformed_response_gives_no_candidates(self):
        self.assertEqual([], parse_soccernet_detections([], 1000, 500))
        self.assertEqual([], parse_soccernet_detections(None, 1000, 500))
        self.assertEqual([], parse_soccernet_detections(
            [(100, 100)], 1000, 500))

    def test_box_clipped_to_frame(self):
        cands = parse_soccernet_detections(
            [(-5, -5, 15, 15, 0.9, 0)], 1000, 500)
        self.assertEqual(1, len(cands))
        self.assertGreaterEqual(cands[0]["x"], 0.0)
        self.assertLessEqual(cands[0]["x"], 100.0)
        self.assertGreaterEqual(cands[0]["y"], 0.0)

    def test_invalid_confidence_raises(self):
        with self.assertRaises(ValueError):
            parse_soccernet_detections(_detections(), 1000, 500,
                                       confidence=0)

    def test_non_ball_class_is_dropped(self):
        cands = parse_soccernet_detections(
            [(100, 100, 140, 180, 0.99, 1)], 1000, 500)
        self.assertEqual([], cands)


class ClassIdsTests(unittest.TestCase):
    def test_extract_ball_class_from_names(self):
        self.assertEqual([0], extract_ball_class_ids({0: "ball"}))
        self.assertEqual(
            [2], extract_ball_class_ids(
                {0: "player", 1: "referee", 2: "soccer ball"}))

    def test_single_unnamed_class_is_assumed_ball(self):
        self.assertEqual([0], extract_ball_class_ids({0: "object"}))

    def test_multi_class_without_ball_returns_empty(self):
        self.assertEqual(
            [], extract_ball_class_ids({0: "player", 1: "referee"}))


class ClientConfigTests(unittest.TestCase):
    def test_missing_weights_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            SoccernetBallClient(weights="/no/existe/best.pt")

    def test_missing_ultralytics_raises_runtime_error(self):
        # ultralytics no está instalado en este entorno de pruebas:
        # el constructor debe fallar con un mensaje claro, no con
        # un ImportError crudo.
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            with self.assertRaises(RuntimeError):
                SoccernetBallClient(weights=tmp.name)

    def test_predict_with_fake_model(self):
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            with patch("soccernet_ball._load_yolo_class",
                       return_value=_FakeModel):
                client = SoccernetBallClient(weights=tmp.name)
        frame = type("Frame", (), {"shape": (500, 1000, 3)})()
        cands = client.predict(frame)
        self.assertEqual(1, len(cands))
        self.assertAlmostEqual(50.0, cands[0]["x"])
        self.assertEqual("soccernet_ball", cands[0]["detector"])
        self.assertEqual([0], client.model.predict_calls[0]["classes"])


class DecisionTests(unittest.TestCase):
    def test_missing_base_is_recovered_and_labelled_soccernet(self):
        cand = _cand(51, 50, conf=0.3)
        decision = decide_soccernet_vote(None, [cand], _pred(), 0.1, 10.0)
        self.assertEqual("recover", decision["action"])
        self.assertEqual("soccernet_ball", decision["ball_detector"])
        self.assertEqual("soccernet_ball", decision["ball"]["detector"])

    def test_agreement_keeps_base(self):
        base = _cand(50, 50, conf=0.8)
        cand = _cand(51, 50.5, conf=0.9)
        decision = decide_soccernet_vote(base, [cand], _pred(), 0.1, 10.0)
        self.assertEqual("agree", decision["action"])
        self.assertIs(base, decision["ball"])

    def test_invoke_policy_only_on_doubtful_frames(self):
        self.assertTrue(should_invoke_soccernet(None, _pred(), 0.1, 10.0))
        # Base confiado y compatible: no se paga la doble inferencia.
        self.assertFalse(should_invoke_soccernet(
            _cand(50, 50, conf=0.9), _pred(), 0.1, 10.0))

    def test_counts(self):
        counts = new_soccernet_counts()
        count_soccernet_decision(counts, {"action": "recover"})
        count_soccernet_decision(counts, {"action": "agree"})
        self.assertEqual(1, counts["soccernet_recovered"])
        self.assertEqual(1, counts["soccernet_agreement"])
        self.assertEqual(0, counts["soccernet_invoked"])


if __name__ == "__main__":
    unittest.main()
