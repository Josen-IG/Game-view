"""Paso 1, fidelidad del balón: persistencia temporal y posesión.

Pruebas sintéticas: verifican el contrato del filtro, no la precisión
del modelo en vídeo real. Sin anotación humana no se puede afirmar
mejora porcentual.
"""
import json
import tempfile
import unittest
from pathlib import Path

from ball_fidelity import (
    BALL_YOLO_CONF,
    apply_ball_fidelity,
    ball_is_confirmed,
    compute_ball_fidelity,
    confirm_ball_runs,
    is_ball_candidate,
    is_player_detection,
)
from video_track import (
    _anotar_posesion,
    _filtro_kalman_balon,
    _suavizar_balon,
    export_tracking_json,
)


def _yolo_sample(t, x, people_h=10.0):
    return {
        "t": float(t), "t_video": float(t),
        "ball": {"x": float(x), "y": 50.0},
        "ball_s": {"x": float(x), "y": 50.0, "fuente": "yolo"},
        "ball_pitch_s": None,
        "ball_yolo_accepted": True,
        "people": [{"h": people_h}] if people_h else [],
    }


def _empty_sample(t):
    return {
        "t": float(t), "t_video": float(t),
        "ball": None, "ball_s": None, "ball_pitch_s": None,
        "ball_yolo_accepted": False, "people": [],
    }


def _frame(t, x=None):
    return {"t": float(t), "t_video": float(t),
            "ball": {"x": float(x), "y": 50.} if x is not None else None,
            "people": [], "possession_suave": "desconocido"}


class PersistenceTests(unittest.TestCase):
    def test_single_frame_is_not_confirmed(self):
        samples = [_yolo_sample(0, 30), _empty_sample(0.1), _empty_sample(0.2)]
        confirmed, isolated, _ = confirm_ball_runs(samples)
        self.assertEqual(set(), confirmed)
        self.assertEqual(1, isolated)
        samples, fidelity = apply_ball_fidelity(samples)
        self.assertFalse(samples[0]["ball_confirmed"])
        self.assertIsNone(samples[0]["ball_s"])
        self.assertFalse(samples[0]["ball_yolo_accepted"])
        self.assertEqual(1, fidelity["isolated_rejected"])
        self.assertEqual(0.0, fidelity["ball_yolo_confirmed_pct"])

    def test_two_frames_are_not_confirmed(self):
        samples = [_yolo_sample(0, 30), _yolo_sample(0.1, 31),
                   _empty_sample(0.2)]
        confirmed, isolated, _ = confirm_ball_runs(samples)
        self.assertEqual(set(), confirmed)
        self.assertEqual(2, isolated)

    def test_three_consecutive_frames_are_confirmed(self):
        samples = [_yolo_sample(0, 30), _yolo_sample(0.1, 31),
                   _yolo_sample(0.2, 32), _empty_sample(0.3)]
        confirmed, isolated, _ = confirm_ball_runs(samples)
        self.assertEqual({0, 1, 2}, confirmed)
        self.assertEqual(0, isolated)
        samples, fidelity = apply_ball_fidelity(samples)
        self.assertTrue(all(samples[i]["ball_confirmed"] for i in range(3)))
        self.assertEqual(75.0, fidelity["ball_yolo_confirmed_pct"])
        self.assertEqual(25.0, fidelity["ball_missing_pct"])

    def test_three_frames_spread_over_more_than_half_a_second_are_not(self):
        samples = [_yolo_sample(0, 30), _yolo_sample(0.3, 31),
                   _yolo_sample(0.6, 32)]
        confirmed, isolated, _ = confirm_ball_runs(samples)
        self.assertEqual(set(), confirmed)
        self.assertEqual(3, isolated)

    def test_impossible_jump_breaks_the_run_and_is_counted(self):
        samples = [_yolo_sample(0, 10), _yolo_sample(0.1, 11),
                   _yolo_sample(0.2, 90), _yolo_sample(0.3, 91),
                   _yolo_sample(0.4, 92)]
        confirmed, isolated, jumps = confirm_ball_runs(samples)
        self.assertEqual(1, jumps)
        self.assertEqual({2, 3, 4}, confirmed)
        self.assertEqual(2, isolated)

    def test_gap_over_one_second_is_counted(self):
        first = [_yolo_sample(t, 30 + 10 * t) for t in (0, 0.1, 0.2)]
        second = [_yolo_sample(t, 40 + 10 * (t - 1.5))
                  for t in (1.5, 1.6, 1.7)]
        samples = first + [_empty_sample(0.5), _empty_sample(1.0)] + second
        samples, fidelity = apply_ball_fidelity(samples)
        self.assertEqual(1, fidelity["gaps_over_1s"])
        self.assertEqual(6, fidelity["ball_yolo_confirmed_samples"])


class FidelityBlockTests(unittest.TestCase):
    def test_block_counts_each_source_and_missing_time(self):
        samples = [_yolo_sample(0, 30), _yolo_sample(0.1, 31),
                   _yolo_sample(0.2, 32)]
        samples[0]["ball_s"] = {"x": 30.0, "y": 50.0, "fuente": "yolo"}
        samples.append({
            "t": 0.3, "ball": None,
            "ball_s": {"x": 33.0, "y": 50.0, "fuente": "interpolado"},
            "ball_yolo_accepted": False, "people": []})
        samples.append({
            "t": 0.4, "ball": None,
            "ball_s": {"x": 34.0, "y": 50.0, "fuente": "kalman"},
            "ball_yolo_accepted": False, "people": []})
        samples.append(_empty_sample(0.5))
        _, fidelity = apply_ball_fidelity(samples)
        self.assertEqual(50.0, fidelity["ball_yolo_confirmed_pct"])
        self.assertEqual(16.7, fidelity["ball_interpolated_pct"])
        self.assertEqual(16.7, fidelity["ball_kalman_pct"])
        self.assertEqual(16.7, fidelity["ball_missing_pct"])
        self.assertEqual(50.0, fidelity["coverage_pct"])
        self.assertIn("note", fidelity)

    def test_empty_samples_give_zero_percentages(self):
        fidelity = compute_ball_fidelity([])
        self.assertEqual(0, fidelity["total_samples"])
        self.assertEqual(0.0, fidelity["ball_yolo_confirmed_pct"])
        self.assertEqual(0, fidelity["gaps_over_1s"])


class ConfidenceTests(unittest.TestCase):
    def test_ball_threshold_is_not_lowered_to_below_0_10(self):
        self.assertEqual(0.10, BALL_YOLO_CONF)
        self.assertTrue(is_ball_candidate(0.10))
        self.assertTrue(is_ball_candidate(0.25))
        self.assertFalse(is_ball_candidate(0.09))
        self.assertFalse(is_ball_candidate(None))

    def test_player_threshold_is_separate_from_ball(self):
        self.assertTrue(is_player_detection(0.65))
        self.assertFalse(is_player_detection(0.64))
        # Un jugador a 0,30 pasa el umbral del balón pero no el de jugador.
        self.assertTrue(is_ball_candidate(0.30))
        self.assertFalse(is_player_detection(0.30))


class PossessionTests(unittest.TestCase):
    @staticmethod
    def _sample(t, confirmed, fuente="yolo"):
        return {
            "t": float(t), "t_video": float(t),
            "ball_scene": (0.5, 0.5),
            "ball_s": {"x": 5.0, "y": 5.0, "fuente": fuente},
            "ball_confirmed": confirmed,
            "ball_yolo_accepted": fuente == "yolo",
            "cam_off": (0.0, 0.0), "median_height": 10.0,
            "ball_pitch_s": None,
            "people": [{"x": 5.0, "y": 5.0, "team": "local",
                        "track_id": 1}],
        }

    def test_kalman_or_interpolated_ball_does_not_give_possession(self):
        for fuente in ("kalman", "interpolado"):
            samples = [self._sample(0, False, fuente),
                       self._sample(0.1, False, fuente)]
            _anotar_posesion(samples, "Local", "Visitante")
            self.assertEqual("desconocido", samples[-1]["possession"])
            self.assertEqual("desconocido", samples[-1]["possession_suave"])

    def test_confirmed_yolo_ball_gives_possession(self):
        samples = [self._sample(0, True), self._sample(0.1, True),
                   self._sample(1.1, True), self._sample(1.2, True)]
        _anotar_posesion(samples, "Local", "Visitante")
        self.assertEqual("local", samples[-1]["possession_suave"])

    def test_unconfirmed_yolo_ball_does_not_give_possession(self):
        samples = [self._sample(0, False), self._sample(0.1, False)]
        _anotar_posesion(samples, "Local", "Visitante")
        self.assertEqual("desconocido", samples[-1]["possession"])

    def test_old_samples_without_flag_fall_back_to_yolo_accepted(self):
        sample = self._sample(0, True)
        del sample["ball_confirmed"]
        self.assertTrue(ball_is_confirmed(sample))
        sample["ball_s"]["fuente"] = "kalman"
        self.assertFalse(ball_is_confirmed(sample))


class IntegrationTests(unittest.TestCase):
    def test_three_frames_survive_smoothing_and_export_as_yolo(self):
        samples = [_frame(0, 30), _frame(0.1, 31), _frame(0.2, 32),
                   _frame(0.3), _frame(0.4)]
        _suavizar_balon(samples)
        _filtro_kalman_balon(samples)
        samples, fidelity = apply_ball_fidelity(samples)
        self.assertTrue(all(samples[i]["ball_confirmed"] for i in range(3)))
        self.assertEqual(60.0, fidelity["ball_yolo_confirmed_pct"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracking.json"
            export_tracking_json(samples, {"ball_fidelity": fidelity},
                                 None, path)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(fidelity, data["ball_fidelity"])
        self.assertEqual("yolo", data["samples"][0]["bf"])
        self.assertTrue(data["samples"][0]["bc"])

    def test_single_frame_does_not_export_as_yolo(self):
        samples = [_frame(0, 30), _frame(0.1), _frame(0.2)]
        _suavizar_balon(samples)
        _filtro_kalman_balon(samples)
        samples, fidelity = apply_ball_fidelity(samples)
        self.assertFalse(samples[0]["ball_confirmed"])
        self.assertEqual(0.0, fidelity["ball_yolo_confirmed_pct"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracking.json"
            export_tracking_json(samples, {"ball_fidelity": fidelity},
                                 None, path)
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotEqual("yolo", data["samples"][0].get("bf"))
        self.assertNotIn("bc", data["samples"][0])


if __name__ == "__main__":
    unittest.main()
