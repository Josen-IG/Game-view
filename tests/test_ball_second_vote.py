"""Paso 2, YOLOv9 como segundo voto del balón.

Pruebas sintéticas: verifican el contrato de la decisión
(acuerdo / recuperación / desacuerdo), la política de invocación
y que una recuperación aislada no se confirma sin persistencia.
No miden precisión en vídeo real: sin anotación humana no se
puede afirmar mejora porcentual.
"""
import sys
import types
import unittest
from unittest.mock import patch

from ball_fidelity import apply_ball_fidelity, compute_ball_fidelity
from ball_second_vote import (
    _implied_speed_bh,
    are_in_agreement,
    count_decision,
    decide_second_vote,
    is_compatible_with_prediction,
    new_second_vote_counts,
    should_invoke_yolov9,
)
from test_ball_fidelity import _empty_sample, _yolo_sample
from test_video_pipeline import _FakeCapture, _FakeYOLO


def _cand(x, y, conf=0.8, h=1.2):
    return {"x": float(x), "y": float(y), "conf": float(conf),
            "h": float(h), "w": 1.0, "px": 0.0, "py": 0.0,
            "pitch_x": None, "pitch_y": None}


def _pred(x=50.0, y=50.0, vx=0.0, vy=0.0, t=0.0):
    return {"x": float(x), "y": float(y), "vx": float(vx),
            "vy": float(vy), "t": float(t)}


H_MED = 10.0  # altura mediana de jugador: balón esperado 1,2


class AgreementTests(unittest.TestCase):
    def test_base_and_yolov9_close_agree_and_keep_base_position(self):
        base = _cand(50, 50, conf=0.8)
        v9 = _cand(51, 50.5, conf=0.9)
        decision = decide_second_vote(base, [v9], _pred(), 0.1, H_MED)
        self.assertEqual("agree", decision["action"])
        self.assertIs(base, decision["ball"])
        self.assertEqual("both", decision["ball_detector"])

    def test_far_apart_is_not_agreement(self):
        self.assertFalse(are_in_agreement(_cand(50, 50), _cand(60, 50)))
        self.assertTrue(are_in_agreement(_cand(50, 50), _cand(53, 50)))


class RecoveryTests(unittest.TestCase):
    def test_missing_base_is_recovered_by_compatible_yolov9(self):
        v9 = _cand(51, 50, conf=0.3)
        decision = decide_second_vote(None, [v9], _pred(), 0.1, H_MED)
        self.assertEqual("recover", decision["action"])
        self.assertIs(v9, decision["ball"])
        self.assertEqual("yolov9_soccer_ball", decision["ball_detector"])

    def test_incompatible_base_is_replaced_by_compatible_yolov9(self):
        base = _cand(80, 50, conf=0.9)  # lejos de la trayectoria
        v9 = _cand(51, 50.5, conf=0.3)
        decision = decide_second_vote(base, [v9], _pred(), 0.1, H_MED)
        self.assertEqual("recover", decision["action"])
        self.assertIs(v9, decision["ball"])

    def test_missing_base_with_incompatible_yolov9_stays_without_ball(self):
        v9 = _cand(20, 50, conf=0.9)  # lejos de la predicción
        decision = decide_second_vote(None, [v9], _pred(), 0.1, H_MED)
        self.assertEqual("no_ball", decision["action"])
        self.assertIsNone(decision["ball"])

    def test_recovered_ball_must_have_plausible_size(self):
        # Balón de 6 unidades de alto con jugadores de 10: ratio 5,
        # fuera del rango plausible 0,4-2,5; no se recupera.
        v9 = _cand(51, 50, conf=0.9, h=6.0)
        decision = decide_second_vote(None, [v9], _pred(), 0.1, H_MED)
        self.assertEqual("no_ball", decision["action"])


class DisagreementTests(unittest.TestCase):
    def test_both_far_from_prediction_is_rejected_not_guessed(self):
        base = _cand(80, 50, conf=0.9)
        v9 = _cand(20, 50, conf=0.9)
        decision = decide_second_vote(base, [v9], _pred(), 0.1, H_MED)
        self.assertEqual("reject_disagreement", decision["action"])
        self.assertIsNone(decision["ball"])

    def test_confidences_are_never_compared_across_models(self):
        # El base tiene conf 0,99 y YOLOv9 0,21, pero el base está
        # lejos de la trayectoria y YOLOv9 sobre ella: gana la
        # trayectoria, no la confianza.
        base = _cand(80, 50, conf=0.99)
        v9 = _cand(51, 50, conf=0.21)
        decision = decide_second_vote(base, [v9], _pred(), 0.1, H_MED)
        self.assertEqual("recover", decision["action"])

    def test_compatible_base_beats_incompatible_yolov9(self):
        base = _cand(50.5, 50, conf=0.8)
        v9 = _cand(20, 50, conf=0.99)
        decision = decide_second_vote(base, [v9], _pred(), 0.1, H_MED)
        self.assertEqual("keep_base", decision["action"])
        self.assertIs(base, decision["ball"])


class InvocationTests(unittest.TestCase):
    def test_confident_compatible_base_does_not_invoke_yolov9(self):
        base = _cand(50.5, 50, conf=0.9)
        self.assertFalse(should_invoke_yolov9(base, _pred(), 0.1, H_MED))

    def test_missing_base_invokes_yolov9(self):
        self.assertTrue(should_invoke_yolov9(None, _pred(), 0.1, H_MED))

    def test_low_confidence_base_invokes_yolov9(self):
        # 0,15 < 0,25: evidencia débil aunque sea compatible.
        base = _cand(50.5, 50, conf=0.15)
        self.assertTrue(should_invoke_yolov9(base, _pred(), 0.1, H_MED))

    def test_incompatible_base_invokes_yolov9(self):
        base = _cand(80, 50, conf=0.9)
        self.assertTrue(should_invoke_yolov9(base, _pred(), 0.1, H_MED))

    def test_confident_base_without_prediction_does_not_invoke(self):
        base = _cand(50, 50, conf=0.9)
        self.assertFalse(should_invoke_yolov9(base, None, 0.1, H_MED))


class CompatibilityTests(unittest.TestCase):
    def test_speed_over_25_player_heights_per_second_is_rejected(self):
        # De (50,50) a (80,50) en 0,1 s con jugadores de 10: 30 alturas/s.
        cand = _cand(80, 50, conf=0.9)
        self.assertEqual(30.0, _implied_speed_bh(cand, _pred(), 0.1, H_MED))
        self.assertFalse(
            is_compatible_with_prediction(cand, _pred(), 0.1, H_MED))

    def test_slow_ball_on_trajectory_is_compatible(self):
        cand = _cand(51, 50, conf=0.2)
        self.assertTrue(
            is_compatible_with_prediction(cand, _pred(), 0.1, H_MED))

    def test_no_prediction_means_no_trajectory_compatibility(self):
        self.assertFalse(
            is_compatible_with_prediction(_cand(50, 50), None, 0.1, H_MED))


class CountersTests(unittest.TestCase):
    def test_count_decision_counts_each_action_once(self):
        counts = new_second_vote_counts()
        count_decision(counts, {"action": "agree"})
        count_decision(counts, {"action": "recover"})
        count_decision(counts, {"action": "reject_disagreement"})
        count_decision(counts, {"action": "keep_base"})
        self.assertEqual(1, counts["yolov9_agreement"])
        self.assertEqual(1, counts["yolov9_recovered"])
        self.assertEqual(1, counts["yolov9_disagreement_rejected"])
        self.assertEqual(0, counts["yolov9_invoked"])

    def test_fidelity_block_carries_second_vote_counts(self):
        counts = {"yolov9_invoked": 4, "yolov9_agreement": 2,
                  "yolov9_recovered": 1, "yolov9_disagreement_rejected": 1}
        samples = [_yolo_sample(t, 30 + t) for t in (0, 0.1, 0.2, 0.3)]
        fidelity = compute_ball_fidelity(samples, second_vote=counts)
        self.assertEqual(2, fidelity["version"])
        self.assertEqual(4, fidelity["yolov9_invoked"])
        self.assertEqual(2, fidelity["yolov9_agreement"])
        self.assertEqual(1, fidelity["yolov9_recovered"])
        self.assertEqual(1, fidelity["yolov9_disagreement_rejected"])
        self.assertEqual(100.0, fidelity["yolov9_invocation_rate_pct"])

    def test_fidelity_block_defaults_to_zero_without_second_vote(self):
        fidelity = compute_ball_fidelity([])
        self.assertEqual(0, fidelity["yolov9_invoked"])
        self.assertEqual(0, fidelity["yolov9_recovered"])
        self.assertEqual(0.0, fidelity["yolov9_invocation_rate_pct"])


class PersistenceOfRecoveredBallTests(unittest.TestCase):
    def _recovered_sample(self, t, x):
        sample = _yolo_sample(t, x)
        sample["ball_detector"] = "yolov9_soccer_ball"
        return sample

    def test_isolated_recovered_ball_is_not_confirmed(self):
        samples = [self._recovered_sample(0, 30),
                   _empty_sample(0.1), _empty_sample(0.2)]
        counts = {"yolov9_invoked": 1, "yolov9_agreement": 0,
                  "yolov9_recovered": 1, "yolov9_disagreement_rejected": 0}
        samples, fidelity = apply_ball_fidelity(samples, second_vote=counts)
        self.assertFalse(samples[0]["ball_confirmed"])
        self.assertEqual(0.0, fidelity["ball_yolo_confirmed_pct"])
        self.assertEqual(1, fidelity["yolov9_recovered"])

    def test_three_recovered_balls_in_a_row_are_confirmed(self):
        samples = [self._recovered_sample(0, 30),
                   self._recovered_sample(0.1, 31),
                   self._recovered_sample(0.2, 32),
                   _empty_sample(0.3)]
        samples, fidelity = apply_ball_fidelity(samples)
        self.assertTrue(all(samples[i]["ball_confirmed"] for i in range(3)))
        self.assertEqual(75.0, fidelity["ball_yolo_confirmed_pct"])


class PipelineIntegrationTests(unittest.TestCase):
    """YOLOv9 solo se invoca en fotogramas dudosos; el resto no cambia."""

    def _run(self, ball_conf, base_ball=True):
        import video_track

        class Detector(_FakeYOLO):
            def predict(self, *a, **kw):
                results = super().predict(*a, **kw)
                boxes = results[0].boxes
                if not base_ball:
                    boxes.cls.values = boxes.cls.values[:1]
                    boxes.xyxy.values = boxes.xyxy.values[:1]
                    boxes.conf.values = boxes.conf.values[:1]
                else:
                    boxes.conf.values = [.98, ball_conf]
                return results

        class Tracker:
            def __init__(self, **kwargs):
                pass

            def update(self, detections, *args, **kwargs):
                return [0] * len(detections)

            def predict_missing(self, *args):
                return []

        candidate = dict(x=42., y=52., px=67.2, py=66., w=3., h=5.,
                         conf=.25, pitch_x=None, pitch_y=None,
                         detector="yolov9_soccer_ball")
        counts = new_second_vote_counts()
        with patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=Detector)}), \
             patch("cv2.VideoCapture", return_value=_FakeCapture()), \
             patch.object(video_track, "video_duration", return_value=1.), \
             patch.object(video_track, "PlayerIDTracker", Tracker), \
             patch("ball_detector.SoccerBallDetector") as specialist:
            specialist.return_value.predict.return_value = [candidate]
            samples, _, _ = video_track._track_video(
                "fake.mp4", "base.pt", 10, 320, "#FF0000", "#0000FF",
                pitch_model="", pitch_only=False, ball_model="hf",
                second_vote_counts=counts)
        return samples, counts, specialist

    def test_low_confidence_base_invokes_yolov9_and_agrees(self):
        samples, counts, specialist = self._run(ball_conf=0.12)
        self.assertEqual(10, specialist.return_value.predict.call_count)
        self.assertEqual(10, counts["yolov9_invoked"])
        self.assertEqual(10, counts["yolov9_agreement"])
        self.assertEqual(0, counts["yolov9_recovered"])
        self.assertTrue(all(s["ball_detector"] == "both" for s in samples))

    def test_confident_compatible_base_never_invokes_yolov9(self):
        samples, counts, specialist = self._run(ball_conf=0.88)
        specialist.return_value.predict.assert_not_called()
        self.assertEqual(0, counts["yolov9_invoked"])
        self.assertTrue(all(s["ball_detector"] == "base" for s in samples))

    def test_missing_base_is_recovered_by_yolov9(self):
        samples, counts, specialist = self._run(
            ball_conf=0.88, base_ball=False)
        self.assertEqual(10, specialist.return_value.predict.call_count)
        self.assertEqual(10, counts["yolov9_invoked"])
        self.assertEqual(10, counts["yolov9_recovered"])
        self.assertTrue(all(
            s["ball_detector"] == "yolov9_soccer_ball" for s in samples))


if __name__ == "__main__":
    unittest.main()
