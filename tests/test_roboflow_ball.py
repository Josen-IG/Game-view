"""RoboFlow alojado como segundo voto del balón — borrador local.

Pruebas sintéticas: verifican la normalización de la respuesta de
la API (solo clase balón, coordenadas en plano 0-100, recorte y
umbral de confianza), que el model_id y la clave son obligatorios
(sin llamar a la red) y que la decisión reutiliza el Paso 2 con
la etiqueta roboflow_ball. No miden precisión en vídeo real: sin
el enlace exacto del modelo ni anotación humana no se puede
afirmar mejora porcentual.
"""
import os
import unittest
from unittest.mock import patch

from roboflow_ball import (
    OFFICIAL_MODEL_ID,
    RoboflowBallClient,
    count_roboflow_decision,
    decide_roboflow_vote,
    new_roboflow_counts,
    parse_roboflow_predictions,
    should_invoke_roboflow,
)


def _response():
    return {"predictions": [
        {"x": 500, "y": 250, "width": 20, "height": 20,
         "class": "ball", "confidence": 0.8},
        {"x": 100, "y": 100, "width": 40, "height": 80,
         "class": "player", "confidence": 0.99},
        {"x": 700, "y": 300, "width": 20, "height": 20,
         "class": "ball", "confidence": 0.1},
    ]}


def _cand(x, y, conf=0.8, h=1.2):
    return {"x": float(x), "y": float(y), "conf": float(conf),
            "h": float(h), "w": 1.0, "px": 0.0, "py": 0.0,
            "pitch_x": None, "pitch_y": None}


def _pred(x=50.0, y=50.0, vx=0.0, vy=0.0, t=0.0):
    return {"x": float(x), "y": float(y), "vx": float(vx),
            "vy": float(vy), "t": float(t)}


class ParseTests(unittest.TestCase):
    def test_only_ball_class_is_kept_and_coordinates_are_0_to_100(self):
        cands = parse_roboflow_predictions(_response(), 1000, 500)
        self.assertEqual(1, len(cands))
        cand = cands[0]
        self.assertAlmostEqual(50.0, cand["x"])
        self.assertAlmostEqual(50.0, cand["y"])
        self.assertAlmostEqual(2.0, cand["w"])
        self.assertAlmostEqual(4.0, cand["h"])
        self.assertEqual(0.8, cand["conf"])
        self.assertEqual("roboflow_ball", cand["detector"])

    def test_low_confidence_ball_is_dropped(self):
        cands = parse_roboflow_predictions(_response(), 1000, 500, confidence=0.2)
        self.assertTrue(all(c["conf"] >= 0.2 for c in cands))

    def test_empty_or_malformed_response_gives_no_candidates(self):
        self.assertEqual([], parse_roboflow_predictions({}, 1000, 500))
        self.assertEqual([], parse_roboflow_predictions(None, 1000, 500))
        self.assertEqual([], parse_roboflow_predictions(
            {"predictions": [{"class": "ball"}]}, 1000, 500))

    def test_box_clipped_to_frame(self):
        resp = {"predictions": [{"x": 5, "y": 5, "width": 40, "height": 40,
                                  "class": "ball", "confidence": 0.9}]}
        cands = parse_roboflow_predictions(resp, 1000, 500)
        self.assertEqual(1, len(cands))
        self.assertGreaterEqual(cands[0]["x"], 0.0)
        self.assertLessEqual(cands[0]["x"], 100.0)

    def test_invalid_confidence_raises(self):
        with self.assertRaises(ValueError):
            parse_roboflow_predictions(_response(), 1000, 500, confidence=0)


class ClientConfigTests(unittest.TestCase):
    def test_model_id_is_required(self):
        with self.assertRaises(ValueError):
            RoboflowBallClient("", api_key="k")

    def test_api_key_is_required_without_env(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                RoboflowBallClient(OFFICIAL_MODEL_ID)

    def test_missing_inference_sdk_raises_runtime_error(self):
        # inference-sdk no está instalado en este entorno de pruebas:
        # el constructor debe fallar con un mensaje claro, no con
        # un ImportError crudo.
        with self.assertRaises(RuntimeError):
            RoboflowBallClient(OFFICIAL_MODEL_ID, api_key="k")


class DecisionTests(unittest.TestCase):
    def test_missing_base_is_recovered_and_labelled_roboflow(self):
        cand = _cand(51, 50, conf=0.3)
        decision = decide_roboflow_vote(None, [cand], _pred(), 0.1, 10.0)
        self.assertEqual("recover", decision["action"])
        self.assertEqual("roboflow_ball", decision["ball_detector"])
        self.assertEqual("roboflow_ball", decision["ball"]["detector"])

    def test_agreement_keeps_base(self):
        base = _cand(50, 50, conf=0.8)
        cand = _cand(51, 50.5, conf=0.9)
        decision = decide_roboflow_vote(base, [cand], _pred(), 0.1, 10.0)
        self.assertEqual("agree", decision["action"])
        self.assertIs(base, decision["ball"])

    def test_invoke_policy_only_on_doubtful_frames(self):
        self.assertTrue(should_invoke_roboflow(None, _pred(), 0.1, 10.0))
        # Base confiado y compatible: no se paga una llamada a la API.
        self.assertFalse(should_invoke_roboflow(
            _cand(50, 50, conf=0.9), _pred(), 0.1, 10.0))

    def test_counts(self):
        counts = new_roboflow_counts()
        count_roboflow_decision(counts, {"action": "recover"})
        count_roboflow_decision(counts, {"action": "agree"})
        self.assertEqual(1, counts["roboflow_recovered"])
        self.assertEqual(1, counts["roboflow_agreement"])
        self.assertEqual(0, counts["roboflow_invoked"])


if __name__ == "__main__":
    unittest.main()
