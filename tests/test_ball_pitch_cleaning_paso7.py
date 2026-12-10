"""Tests del Paso 7: limpieza de la trayectoria del balón en metros.

Sintéticos, sin vídeo ni pesos. La regla es la del tutorial de RoboFlow
adaptada: un punto en metros que implica más de 35 m/s y no lo confirma
el siguiente punto se descarta; los picos de salto y vuelta también.
No se toca la trayectoria en escena ni la posesión.
"""
import unittest

from ball_pitch_cleaning import (
    MAX_PITCH_BALL_SPEED_MS,
    apply_pitch_ball_cleaning,
    clean_pitch_ball_points,
    recompute_ball_speed_ms,
)


def _line(n=5, step_m=1.0, dt=0.1):
    return [(i * dt, i * step_m, 0.0) for i in range(n)]


class CleanPointsTests(unittest.TestCase):
    def test_straight_slow_line_is_untouched(self):
        points = _line()
        cleaned, removed = clean_pitch_ball_points(points)
        self.assertEqual(0, removed)
        self.assertEqual(points, cleaned)

    def test_peak_teleport_and_back_is_removed(self):
        points = [(0.0, 0.0, 0.0), (0.1, 50.0, 0.0), (0.2, 1.0, 0.0),
                  (0.3, 1.5, 0.0), (0.4, 2.0, 0.0)]
        cleaned, removed = clean_pitch_ball_points(points)
        self.assertEqual(1, removed)
        self.assertIsNone(cleaned[1])
        self.assertEqual((0.2, 1.0, 0.0), cleaned[2])

    def test_unconfirmed_jump_is_removed(self):
        points = [(0.0, 0.0, 0.0), (0.1, 0.5, 0.0), (0.2, 50.0, 0.0),
                  (0.3, 1.0, 0.0), (0.4, 1.5, 0.0)]
        cleaned, removed = clean_pitch_ball_points(points)
        self.assertEqual(1, removed)
        self.assertIsNone(cleaned[2])
        self.assertEqual((0.3, 1.0, 0.0), cleaned[3])

    def test_confirmed_jump_is_kept(self):
        # Un saque de puerta: el balón reaparece lejos y el siguiente
        # punto confirma que ahí está de verdad.
        points = [(0.0, 0.0, 0.0), (0.1, 0.5, 0.0), (0.2, 50.0, 0.0),
                  (0.3, 50.5, 0.0), (0.4, 51.0, 0.0)]
        cleaned, removed = clean_pitch_ball_points(points)
        self.assertEqual(0, removed)
        self.assertEqual(points, cleaned)

    def test_fewer_than_three_points_removes_nothing(self):
        points = [(0.0, 0.0, 0.0), (0.1, 50.0, 0.0)]
        cleaned, removed = clean_pitch_ball_points(points)
        self.assertEqual(0, removed)
        self.assertEqual(points, cleaned)

    def test_none_gaps_are_preserved(self):
        points = [(0.0, 0.0, 0.0), None, (0.2, 1.0, 0.0),
                  (0.3, 1.5, 0.0), (0.4, 2.0, 0.0)]
        cleaned, removed = clean_pitch_ball_points(points)
        self.assertEqual(0, removed)
        self.assertIsNone(cleaned[1])

    def test_custom_threshold(self):
        # Pico de salto y vuelta: 5 m/s de entrada y de salida, 0 m/s
        # saltándolo. Con tope 4 m/s se quita; con 35 m/s, no.
        points = [(0.0, 0.0, 0.0), (0.1, 0.5, 0.0), (0.2, 0.0, 0.0),
                  (0.3, 0.1, 0.0), (0.4, 0.2, 0.0)]
        _, removed_strict = clean_pitch_ball_points(points, max_speed_ms=4.0)
        _, removed_loose = clean_pitch_ball_points(points)
        self.assertEqual(1, removed_strict)
        self.assertEqual(0, removed_loose)
        self.assertEqual(35.0, MAX_PITCH_BALL_SPEED_MS)


class ApplyCleaningTests(unittest.TestCase):
    def _muestra(self, t, pitch):
        return {"t": t, "ball": {"x": 50.0, "y": 50.0},
                "ball_s": {"x": 50.0, "y": 50.0, "fuente": "yolo"},
                "ball_pitch_s": pitch, "ball_speed_ms": 0.0}

    def test_removes_only_pitch_point_not_scene_ball(self):
        muestras = [
            self._muestra(0.0, {"x": 0.0, "y": 0.0}),
            self._muestra(0.1, {"x": 0.5, "y": 0.0}),
            self._muestra(0.2, {"x": 50.0, "y": 0.0}),
            self._muestra(0.3, {"x": 1.0, "y": 0.0}),
            self._muestra(0.4, {"x": 1.5, "y": 0.0}),
        ]
        removed = apply_pitch_ball_cleaning(muestras)
        self.assertEqual(1, removed)
        self.assertIsNone(muestras[2]["ball_pitch_s"])
        # La detección en escena no se toca.
        self.assertIsNotNone(muestras[2]["ball"])
        self.assertIsNotNone(muestras[2]["ball_s"])
        self.assertIsNotNone(muestras[3]["ball_pitch_s"])

    def test_clean_trajectory_returns_zero(self):
        muestras = [self._muestra(i * 0.1, {"x": float(i), "y": 0.0})
                    for i in range(5)]
        self.assertEqual(0, apply_pitch_ball_cleaning(muestras))
        self.assertIsNotNone(muestras[2]["ball_pitch_s"])


class RecomputeSpeedTests(unittest.TestCase):
    def test_speed_from_previous_within_half_second(self):
        muestras = [
            {"t": 0.0, "ball_pitch_s": {"x": 0.0, "y": 0.0},
             "ball_speed_ms": 99.0},
            {"t": 0.1, "ball_pitch_s": {"x": 1.0, "y": 0.0},
             "ball_speed_ms": 99.0},
            {"t": 0.2, "ball_pitch_s": None, "ball_speed_ms": 99.0},
            {"t": 0.3, "ball_pitch_s": {"x": 2.0, "y": 0.0},
             "ball_speed_ms": 99.0},
        ]
        recompute_ball_speed_ms(muestras)
        self.assertAlmostEqual(10.0, muestras[1]["ball_speed_ms"])
        self.assertEqual(0.0, muestras[2]["ball_speed_ms"])
        # El retroceso es de 0,5 s: toma el punto más antiguo de la
        # ventana (t=0,0), no el inmediato anterior: 2 m en 0,3 s.
        self.assertAlmostEqual(20.0 / 3.0, muestras[3]["ball_speed_ms"])

    def test_speed_is_capped_at_physical_max(self):
        muestras = [
            {"t": 0.0, "ball_pitch_s": {"x": 0.0, "y": 0.0},
             "ball_speed_ms": 0.0},
            {"t": 0.1, "ball_pitch_s": {"x": 10.0, "y": 0.0},
             "ball_speed_ms": 0.0},
        ]
        recompute_ball_speed_ms(muestras)
        self.assertAlmostEqual(MAX_PITCH_BALL_SPEED_MS,
                               muestras[1]["ball_speed_ms"])


if __name__ == "__main__":
    unittest.main()
