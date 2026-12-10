"""Tests del Paso 6: evaluación de eventos (tiro, córner, posible gol).

Todo sintético, con resultados calculados a mano: sin vídeo real,
sin anotaciones reales, sin GPU y sin entrenar. Los fixtures se
construyen a mano y los TP/FP/FN se conocen de antemano.

Reglas que se verifican:
- Solo balón YOLO confirmado (bf="yolo" + bc=True) genera eventos:
  kalman/interpolado o yolo sin confirmar no predicen nada.
- Tiro temporal: jugador cercano + >= 4 YOLO seguidas + trayectoria
  a portería (temporal_event_evidence.py).
- Córner y posible gol: heurística geométrica experimental
  (event_candidates.py) solo sobre balón confirmado.
- La evaluación puntúa contra eventos humanos sin inventar
  etiquetas: tipo desconocido o instante inválido es un error.
- La puerta de activación solo acepta con suficientes eventos
  anotados por tipo y precisión/recall por encima de los umbrales
  propuestos; en cualquier otro caso queda bloqueada o rechazada.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from event_evaluation import (
    EVENT_TYPES,
    MIN_LABELLED_EVENTS_PER_TYPE,
    OPENSPORTSLAB_ALTERNATIVE,
    PROPOSED_MIN_PRECISION,
    PROPOSED_MIN_RECALL,
    check_activation_gate,
    confirmed_ball_samples,
    evaluate_temporal_events,
    main,
    predict_temporal_events,
)

HERE = Path(__file__).resolve().parent.parent


def _sample(t, x, y=34.0, bf="yolo", confirmed=True, player=None):
    sample = {"t": float(t), "bp": [float(x), float(y)], "bf": bf}
    if confirmed:
        sample["bc"] = True
    if player is not None:
        # Jugador en coordenadas de campo: [x, y, team].
        sample["pp"] = [[float(player[0]), float(player[1]), 0]]
    return sample


def _shot_samples(t0, x0=62.0):
    """5 YOLO confirmadas: x 62 -> 78 en 0,4 s (40 m/s), y=34.

    Jugador a 1 m del balón solo en la primera muestra. Desplazamiento
    16 m >= 10, velocidad 40 dentro de 12..42, último x 78 >= 75,
    y de llegada a portería 34 dentro de 27..41.
    """
    samples = []
    for i in range(5):
        samples.append(_sample(t0 + i * 0.1, x0 + 4.0 * i,
                               player=(x0 - 1.0, 34.0) if i == 0 else None))
    return samples


def _corner_samples(t0):
    """Balón parado en la esquina (0,0) 0,8 s y salida a (9, 8)."""
    samples = [_sample(t0 + i * 0.1, 0.8, 0.9) for i in range(9)]
    samples.append(_sample(t0 + 0.9, 5.0, 5.0))
    samples.append(_sample(t0 + 1.0, 9.0, 8.0))
    return samples


def _goal_samples(t0):
    """Cruce medido de la línea x=105 con y=34 (entre postes)."""
    return [_sample(t0 + i * 0.1, x) for i, x in
            enumerate((102.0, 103.2, 104.7, 105.7))]


def _tracking(samples, kickoff_s=0.0):
    return {"version": 1, "kickoff_s": kickoff_s, "samples": samples}


def _gt(*events):
    return {"events": [{"type": kind, "t": float(t)} for kind, t in events]}


class ConfirmedBallTests(unittest.TestCase):
    def test_only_confirmed_yolo_counts(self):
        samples = [
            _sample(0.0, 50.0, bf="yolo", confirmed=True),
            _sample(0.1, 51.0, bf="yolo", confirmed=False),
            _sample(0.2, 52.0, bf="kalman", confirmed=True),
            _sample(0.3, 53.0, bf="interpolado", confirmed=True),
            _sample(0.4, 54.0, bf="yolo", confirmed=True),
        ]
        kept = confirmed_ball_samples(samples)
        self.assertEqual([0.0, 0.4], [s["t"] for s in kept])

    def test_internal_ball_confirmed_field_counts(self):
        sample = {"t": 0.0, "bp": [50.0, 34.0], "bf": "yolo",
                  "ball_confirmed": True}
        self.assertEqual([sample], confirmed_ball_samples([sample]))

    def test_kalman_shot_sequence_predicts_nothing(self):
        samples = _shot_samples(10.0)
        for sample in samples:
            sample["bf"] = "kalman"
            sample.pop("bc", None)
        self.assertEqual([], predict_temporal_events(samples))

    def test_unconfirmed_yolo_shot_sequence_predicts_nothing(self):
        samples = _shot_samples(10.0)
        for sample in samples:
            sample.pop("bc", None)
        self.assertEqual([], predict_temporal_events(samples))


class TemporalShotTests(unittest.TestCase):
    def test_shot_needs_nearby_player(self):
        samples = _shot_samples(10.0)
        samples[0].pop("pp", None)
        self.assertEqual([], predict_temporal_events(samples))

    def test_shot_needs_four_consecutive_yolo(self):
        samples = _shot_samples(10.0)[:3]
        self.assertEqual([], predict_temporal_events(samples))

    def test_valid_shot_sequence_is_one_unverified_prediction(self):
        predictions = predict_temporal_events(_shot_samples(10.0))
        self.assertEqual(1, len(predictions))
        pred = predictions[0]
        self.assertEqual("shot", pred["type"])
        self.assertEqual(10.0, pred["t"])
        self.assertEqual("experimental_unverified", pred["status"])
        self.assertEqual("temporal_ball_player_geometry", pred["source"])
        self.assertEqual(5, pred["measured_ball_points"])
        self.assertNotIn("confirmed", pred["status"])

    def test_slow_ball_is_not_a_shot(self):
        # 4 m en 0,4 s = 10 m/s: por debajo del mínimo de 12 m/s.
        samples = [_sample(10.0 + i * 0.1, 62.0 + 1.0 * i,
                           player=(61.0, 34.0) if i == 0 else None)
                   for i in range(5)]
        self.assertEqual([], predict_temporal_events(samples))


class CornerAndGoalTests(unittest.TestCase):
    def test_corner_stationary_then_restart(self):
        predictions = predict_temporal_events(_corner_samples(20.0))
        corners = [p for p in predictions if p["type"] == "corner"]
        self.assertEqual(1, len(corners))
        self.assertEqual(20.8, corners[0]["t"])
        self.assertEqual("suggested", corners[0]["status"])

    def test_corner_without_restart_is_not_a_corner(self):
        samples = [_sample(20.0 + i * 0.1, 0.8, 0.9) for i in range(9)]
        self.assertEqual([], predict_temporal_events(samples))

    def test_measured_goal_line_crossing(self):
        predictions = predict_temporal_events(_goal_samples(30.0))
        goals = [p for p in predictions if p["type"] == "goal"]
        self.assertEqual(1, len(goals))
        self.assertEqual(30.3, goals[0]["t"])
        self.assertEqual("suggested", goals[0]["status"])

    def test_ball_stopping_before_the_line_is_not_a_goal(self):
        samples = [_sample(30.0 + i * 0.1, 102.0 + 0.5 * i)
                   for i in range(4)]
        self.assertEqual([], predict_temporal_events(samples))


class EvaluationScoringTests(unittest.TestCase):
    def test_perfect_match_all_types(self):
        samples = (_shot_samples(10.0) + _corner_samples(20.0)
                   + _goal_samples(30.0))
        report = evaluate_temporal_events(
            _gt(("shot", 10.0), ("corner", 20.8), ("goal", 30.3)),
            _tracking(samples))
        for kind in EVENT_TYPES:
            metrics = report["per_type"][kind]
            self.assertEqual((1, 0, 0), (metrics["tp"], metrics["fp"],
                                         metrics["fn"]))
            self.assertEqual(1.0, metrics["precision"])
            self.assertEqual(1.0, metrics["recall"])
        self.assertEqual((3, 0, 0), (report["overall"]["tp"],
                                     report["overall"]["fp"],
                                     report["overall"]["fn"]))
        self.assertEqual(3, len(report["predictions"]))
        self.assertEqual("experimental_unverified", report["status"])

    def test_false_positive_shot_and_missed_corner(self):
        samples = _shot_samples(10.0) + _shot_samples(50.0)
        report = evaluate_temporal_events(
            _gt(("shot", 10.0), ("corner", 20.8)),
            _tracking(samples))
        shot = report["per_type"]["shot"]
        self.assertEqual((1, 1, 0), (shot["tp"], shot["fp"], shot["fn"]))
        self.assertEqual(0.5, shot["precision"])
        self.assertEqual(1.0, shot["recall"])
        corner = report["per_type"]["corner"]
        self.assertEqual((0, 0, 1), (corner["tp"], corner["fp"],
                                     corner["fn"]))
        self.assertIsNone(corner["precision"])
        self.assertEqual(0.0, corner["recall"])
        self.assertEqual((1, 1, 1), (report["overall"]["tp"],
                                     report["overall"]["fp"],
                                     report["overall"]["fn"]))

    def test_tolerance_boundary_matches_at_exactly_two_seconds(self):
        samples = _shot_samples(10.0)
        report = evaluate_temporal_events(
            _gt(("shot", 12.0)), _tracking(samples), tolerance_s=2.0)
        self.assertEqual(1, report["per_type"]["shot"]["tp"])
        report = evaluate_temporal_events(
            _gt(("shot", 12.0)), _tracking(samples), tolerance_s=1.9)
        self.assertEqual(0, report["per_type"]["shot"]["tp"])
        self.assertEqual(1, report["per_type"]["shot"]["fn"])

    def test_empty_ground_truth_measures_only_false_positives(self):
        samples = _shot_samples(10.0)
        report = evaluate_temporal_events({"events": []},
                                          _tracking(samples))
        shot = report["per_type"]["shot"]
        self.assertEqual((0, 1, 0), (shot["tp"], shot["fp"], shot["fn"]))
        self.assertEqual(0.0, shot["precision"])
        self.assertIsNone(shot["recall"])

    def test_confirmed_ball_coverage_is_reported_not_precision(self):
        samples = _shot_samples(10.0)
        for sample in samples:
            sample["bf"] = "kalman"
            sample.pop("bc", None)
        report = evaluate_temporal_events(_gt(("shot", 10.0)),
                                          _tracking(samples))
        self.assertEqual(0, report["confirmed_ball_samples"])
        self.assertEqual(0.0, report["confirmed_ball_pct"])
        self.assertEqual(0, len(report["predictions"]))
        self.assertEqual(1, report["per_type"]["shot"]["fn"])

    def test_unknown_event_type_is_an_error_not_a_guess(self):
        with self.assertRaises(ValueError):
            evaluate_temporal_events(_gt(("pass", 10.0)),
                                     _tracking(_shot_samples(10.0)))

    def test_event_without_time_is_an_error(self):
        with self.assertRaises(ValueError):
            evaluate_temporal_events(
                {"events": [{"type": "shot"}]},
                _tracking(_shot_samples(10.0)))

    def test_tracking_without_samples_is_an_error(self):
        with self.assertRaises(ValueError):
            evaluate_temporal_events(_gt(("shot", 10.0)), {"samples": []})
        with self.assertRaises(ValueError):
            evaluate_temporal_events(_gt(("shot", 10.0)), {})

    def test_production_candidates_still_disabled_by_default(self):
        from event_candidates import suggest_key_moments
        self.assertEqual([], suggest_key_moments(_shot_samples(10.0)))


class ActivationGateTests(unittest.TestCase):
    def _full_fixture(self, extra_shots=0):
        """5 tiros, 5 córners y 5 goles, cada uno con su evento anotado."""
        samples, events = [], []
        for i in range(5):
            t0 = 10.0 + i * 10.0
            samples += _shot_samples(t0)
            events.append(("shot", t0))
            samples += _corner_samples(100.0 + i * 10.0)
            events.append(("corner", 100.8 + i * 10.0))
            samples += _goal_samples(200.0 + i * 10.0)
            events.append(("goal", 200.3 + i * 10.0))
        for j in range(extra_shots):
            samples += _shot_samples(300.0 + j * 10.0)
        return _tracking(samples), _gt(*events)

    def test_gate_accepts_only_with_enough_labelled_events_passing(self):
        tracking, gt = self._full_fixture()
        report = evaluate_temporal_events(gt, tracking)
        self.assertEqual("accepted", report["activation_gate"]["verdict"])
        for kind in EVENT_TYPES:
            self.assertEqual("pass",
                             report["activation_gate"]["per_type"][kind]["status"])

    def test_gate_rejects_when_precision_below_threshold(self):
        # 5 tiros reales + 2 tiros falsos: precisión 5/7 = 0,714 < 0,80.
        tracking, gt = self._full_fixture(extra_shots=2)
        report = evaluate_temporal_events(gt, tracking)
        self.assertEqual("rejected", report["activation_gate"]["verdict"])
        self.assertEqual("fail",
                         report["activation_gate"]["per_type"]["shot"]["status"])

    def test_gate_blocked_when_too_few_labelled_events(self):
        report = evaluate_temporal_events(
            _gt(("shot", 10.0), ("corner", 20.8), ("goal", 30.3)),
            _tracking(_shot_samples(10.0) + _corner_samples(20.0)
                      + _goal_samples(30.0)))
        self.assertEqual("blocked", report["activation_gate"]["verdict"])
        for kind in EVENT_TYPES:
            verdict = report["activation_gate"]["per_type"][kind]
            self.assertEqual("unknown", verdict["status"])
            self.assertIn(str(MIN_LABELLED_EVENTS_PER_TYPE),
                          verdict["detail"])

    def test_gate_thresholds_are_the_proposed_ones(self):
        self.assertEqual(0.80, PROPOSED_MIN_PRECISION)
        self.assertEqual(0.70, PROPOSED_MIN_RECALL)
        self.assertEqual(5, MIN_LABELLED_EVENTS_PER_TYPE)


class OpenSportsLabStatusTests(unittest.TestCase):
    def test_alternative_is_documented_as_not_evaluated(self):
        alt = OPENSPORTSLAB_ALTERNATIVE
        self.assertEqual("not_installed_not_evaluated", alt["status"])
        self.assertEqual("3.12", alt["environment"]["python"])
        self.assertTrue(alt["environment"]["separate_env"])
        self.assertEqual(152, alt["checkpoint"]["size_mb_approx"])
        self.assertEqual("54e24a6", alt["checkpoint"]["revision"])
        self.assertEqual({"SHOT": "shot", "GOAL": "goal"},
                         alt["relevant_classes"])
        self.assertEqual("corner", alt["missing_class"][0])


class CliTests(unittest.TestCase):
    def _write(self, tmp, name, data):
        path = Path(tmp) / name
        path.write_text(json.dumps(data, ensure_ascii=False),
                        encoding="utf-8")
        return path

    def test_cli_end_to_end_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = self._write(tmp, "gt.json",
                             _gt(("shot", 10.0), ("corner", 20.8),
                                 ("goal", 30.3)))
            tracking = self._write(
                tmp, "tracking.json",
                _tracking(_shot_samples(10.0) + _corner_samples(20.0)
                          + _goal_samples(30.0)))
            output = Path(tmp) / "evaluacion_eventos.json"
            report_md = Path(tmp) / "evaluacion_eventos.md"
            result = subprocess.run(
                [sys.executable, str(HERE / "event_evaluation.py"),
                 "--ground-truth", str(gt), "--tracking", str(tracking),
                 "--output", str(output), "--report", str(report_md)],
                capture_output=True, text=True, cwd=HERE)
            self.assertEqual(0, result.returncode, result.stderr)
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual("blocked", data["activation_gate"]["verdict"])
            self.assertEqual(1, data["per_type"]["shot"]["tp"])
            self.assertIn("Puerta de activación: blocked",
                          report_md.read_text(encoding="utf-8"))

    def test_cli_missing_ground_truth_fails_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracking = self._write(tmp, "tracking.json",
                                   _tracking(_shot_samples(10.0)))
            output = Path(tmp) / "out.json"
            result = subprocess.run(
                [sys.executable, str(HERE / "event_evaluation.py"),
                 "--ground-truth", str(Path(tmp) / "no_existe.json"),
                 "--tracking", str(tracking), "--output", str(output)],
                capture_output=True, text=True, cwd=HERE)
            self.assertEqual(2, result.returncode)
            self.assertFalse(output.exists())
            self.assertIn("ERROR", result.stderr)


if __name__ == "__main__":
    unittest.main()
