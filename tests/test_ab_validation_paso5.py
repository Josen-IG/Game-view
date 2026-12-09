"""Tests del Paso 5: validación A/B baseline vs candidato.

Todo sintético, con resultados calculados a mano: sin vídeo real,
sin anotaciones reales, sin GPU y sin entrenar. Los valores de
precisión/recall/FP/FN se conocen de antemano porque los fixtures
los construyen a mano (ver _ground_truth / _tracking).
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ab_validation import (
    BASELINE_BALL_PRECISION,
    FP_TYPES,
    compare_runs,
    main,
    render_markdown,
)

HERE = Path(__file__).resolve().parent.parent


def _ground_truth(ball_sizes=None):
    """6 fotogramas (t=0..50, cada 10 s), balón en [50, 50] y un
    jugador home_1 en [40, 40] en todos."""
    frames = []
    for t in range(0, 60, 10):
        frame = {"t": float(t), "ball": [50.0, 50.0],
                 "players": [{"id": "home_1", "x": 40.0, "y": 40.0}]}
        if ball_sizes is not None:
            frame["ball_size"] = ball_sizes.get(t)
        frames.append(frame)
    return {"frames": frames, "events": []}


def _sample(t, ball=None):
    sample = {"t": float(t),
              "p": [[40.0, 40.0, 5.0, 10.0, 0, 1]]}
    if ball is not None:
        sample["b"] = [float(ball[0]), float(ball[1])]
        sample["bf"] = "yolo"
    else:
        sample["b"] = None
    return sample


def _tracking(ball_by_t, ball_fidelity=None):
    tracking = {"version": 1, "kickoff_s": 0.0,
                "samples": [_sample(t, ball_by_t.get(t))
                            for t in range(0, 60, 10)]}
    if ball_fidelity is not None:
        tracking["ball_fidelity"] = ball_fidelity
    return tracking


def _fidelity(**overrides):
    block = {"version": 2, "total_samples": 6,
             "ball_yolo_confirmed_pct": 83.3,
             "ball_yolo_confirmed_samples": 5,
             "ball_interpolated_pct": 0.0, "ball_kalman_pct": 0.0,
             "ball_missing_pct": 16.7, "gaps_over_1s": 0,
             "isolated_rejected": 0, "rejected_impossible_jumps": 1,
             "yolov9_invoked": 2, "yolov9_agreement": 1,
             "yolov9_recovered": 2, "yolov9_disagreement_rejected": 1,
             "yolov9_invocation_rate_pct": 33.3}
    block.update(overrides)
    return block


# Baseline, a mano: TP en t=0,10,20,30; en t=40 balón lejos
# ([80,80], distancia 42,4 > 2,5: FP + FN); en t=50 sin balón (FN).
# Balón: TP=4, FP=1, FN=2, precisión 0,8, recall 0,667.
BASELINE_BALL = {0: (50, 50), 10: (50, 50), 20: (50, 50),
                 30: (50, 50), 40: (80, 80)}
# Candidato bueno, a mano: TP en t=0..40, FN en t=50.
# Balón: TP=5, FP=0, FN=1, precisión 1,0, recall 0,833.
CANDIDATE_BALL = {0: (50, 50), 10: (50, 50), 20: (50, 50),
                  30: (50, 50), 40: (50, 50)}
# Candidato con recall bajo, a mano: TP en t=0,10,20; FN en
# t=30,40,50. Balón: TP=3, FP=0, FN=3, precisión 1,0, recall 0,5.
LOW_RECALL_BALL = {0: (50, 50), 10: (50, 50), 20: (50, 50)}


def _tiny_report(tiny_tp, tiny_total):
    return {"conf": 0.25, "match_iou": 0.5, "nms_iou": 0.7,
            "frames": 100,
            "tiny_definition": "maximum box side <=10 pixels after "
                               "longest-side resize to 960",
            "classes": {
                "0": {"tp": 10, "fp": 5, "fn": 5,
                      "tiny_tp": tiny_tp, "tiny_total": tiny_total,
                      "precision": 0.667, "recall": 0.667,
                      "tiny_recall": (tiny_tp / tiny_total
                                      if tiny_total else None)},
                "1": {"tp": 90, "fp": 10, "fn": 5,
                      "tiny_tp": 0, "tiny_total": 0,
                      "precision": 0.9, "recall": 0.947,
                      "tiny_recall": None}}}


class CompareRunsTests(unittest.TestCase):
    def test_candidate_better_fp_and_recall_is_accepted(self):
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL,
                                    ball_fidelity=_fidelity())})
        base, cand = report["runs"]["baseline"], report["runs"]["candidate"]
        self.assertEqual({"tp": 4, "fp": 1, "fn": 2},
                         {k: base["ball"][k] for k in ("tp", "fp", "fn")})
        self.assertAlmostEqual(0.8, base["ball"]["precision"])
        self.assertAlmostEqual(4 / 6, base["ball"]["recall"])
        self.assertEqual({"tp": 5, "fp": 0, "fn": 1},
                         {k: cand["ball"][k] for k in ("tp", "fp", "fn")})
        self.assertAlmostEqual(1.0, cand["ball"]["precision"])
        self.assertAlmostEqual(5 / 6, cand["ball"]["recall"])
        # Jugadores: el mismo en las 6 muestras, sin cambios de ID.
        self.assertEqual(6, cand["players"]["tp"])
        self.assertEqual(0, cand["players"]["fp"])
        self.assertEqual(0, cand["players"]["fn"])
        self.assertEqual(0, cand["id_switches_observed"])
        self.assertEqual(6, cand["matched_tracking_frames"])
        verdict = report["verdicts"]["candidate"]
        self.assertEqual("accepted", verdict["verdict"])
        self.assertEqual("pass",
                         verdict["criteria"]["ball_precision"]["status"])
        self.assertEqual("pass",
                         verdict["criteria"]["ball_recall"]["status"])
        self.assertEqual("pass",
                         verdict["criteria"]["ball_fp_reduction"]["status"])
        self.assertEqual(100.0, verdict["criteria"]["ball_fp_reduction"]
                         ["reduction_pct"])
        # Sin datos de balón diminuto, ese criterio es unknown y no
        # bloquea la aceptación (todos los medibles pasan).
        self.assertEqual("unknown",
                         verdict["criteria"]["tiny_ball_recall"]["status"])
        self.assertEqual("accepted", report["verdict"])

    def test_candidate_low_recall_is_rejected(self):
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(LOW_RECALL_BALL)})
        verdict = report["verdicts"]["candidate"]
        self.assertEqual("fail",
                         verdict["criteria"]["ball_recall"]["status"])
        self.assertAlmostEqual(0.5, verdict["criteria"]["ball_recall"]
                               ["candidate"])
        self.assertEqual("rejected", verdict["verdict"])
        self.assertEqual("rejected", report["verdict"])

    def test_candidate_precision_not_above_baseline_is_rejected(self):
        # Candidato con precisión 0,5 (< 0,652): TP=2, FP=2, FN=4.
        bad = {0: (50, 50), 10: (50, 50), 20: (80, 80), 30: (80, 80)}
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(bad)})
        verdict = report["verdicts"]["candidate"]
        self.assertAlmostEqual(0.5, verdict["criteria"]["ball_precision"]
                               ["candidate"])
        self.assertEqual("fail",
                         verdict["criteria"]["ball_precision"]["status"])
        self.assertEqual("rejected", verdict["verdict"])

    def test_no_ground_truth_raises(self):
        with self.assertRaises(ValueError):
            compare_runs({"frames": []},
                         {"baseline": _tracking(BASELINE_BALL),
                          "candidate": _tracking(CANDIDATE_BALL)})
        with self.assertRaises(ValueError):
            compare_runs({}, {"baseline": _tracking(BASELINE_BALL)})

    def test_no_baseline_is_blocked(self):
        report = compare_runs(
            _ground_truth(),
            {"candidate": _tracking(CANDIDATE_BALL)})
        self.assertEqual("blocked", report["verdict"])
        self.assertEqual("blocked",
                         report["verdicts"]["candidate"]["verdict"])
        self.assertIn("baseline", report["blocked_reason"])

    def test_no_candidate_is_blocked(self):
        report = compare_runs(
            _ground_truth(), {"baseline": _tracking(BASELINE_BALL)})
        self.assertEqual("blocked", report["verdict"])

    def test_retrained_run_gets_own_verdict(self):
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL),
             "retrained": _tracking(LOW_RECALL_BALL)})
        self.assertEqual("accepted",
                         report["verdicts"]["candidate"]["verdict"])
        self.assertEqual("rejected",
                         report["verdicts"]["retrained"]["verdict"])
        self.assertEqual("rejected", report["verdict"])


class BallFidelityBlockTests(unittest.TestCase):
    def test_fidelity_block_is_reported_as_is(self):
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL,
                                    ball_fidelity=_fidelity())})
        fid = report["runs"]["candidate"]["ball_fidelity"]
        self.assertEqual("available", fid["status"])
        self.assertEqual(83.3, fid["ball_yolo_confirmed_pct"])
        self.assertEqual(0, fid["gaps_over_1s"])
        self.assertEqual(0, fid["isolated_rejected"])
        self.assertEqual(1, fid["rejected_impossible_jumps"])
        self.assertEqual(2, fid["yolov9_recovered"])
        self.assertEqual(1, fid["yolov9_disagreement_rejected"])
        self.assertEqual(33.3, fid["yolov9_invocation_rate_pct"])

    def test_tracking_without_fidelity_block_is_not_available(self):
        # El tracking anterior al Paso 1 no trae el bloque: no se
        # inventan ceros.
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL)})
        for run in report["runs"].values():
            self.assertEqual("not_available",
                             run["ball_fidelity"]["status"])


class FpTypesTests(unittest.TestCase):
    def test_fp_by_type_with_manual_file(self):
        fp_types = {"baseline": [{"t": 40.0, "type": "logo"}],
                    "candidate": []}
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL)},
            fp_types=fp_types)
        base_fp = report["runs"]["baseline"]["fp_by_type"]
        self.assertEqual("available", base_fp["status"])
        self.assertEqual(1, base_fp["counts"]["logo"])
        self.assertEqual(0, base_fp["counts"]["pie"])
        self.assertEqual(1, base_fp["total_classified"])
        self.assertEqual(1, base_fp["total_fp"])
        self.assertEqual(0, base_fp["unclassified_fp"])
        cand_fp = report["runs"]["candidate"]["fp_by_type"]
        self.assertEqual("available", cand_fp["status"])
        self.assertEqual(0, cand_fp["total_classified"])

    def test_fp_by_type_without_file_is_not_available(self):
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL)})
        for run in report["runs"].values():
            fp = run["fp_by_type"]
            self.assertEqual("not_available", fp["status"])
            self.assertIn("clasificación manual", fp["reason"])

    def test_fp_by_type_partial_classification_counts_unclassified(self):
        # Baseline tiene 1 FP pero se clasifican 0: queda 1 sin
        # clasificar, no se inventa su tipo.
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL)},
            fp_types={"baseline": [], "candidate": []})
        base_fp = report["runs"]["baseline"]["fp_by_type"]
        self.assertEqual(1, base_fp["unclassified_fp"])

    def test_fp_by_type_invalid_type_raises(self):
        with self.assertRaises(ValueError):
            compare_runs(
                _ground_truth(),
                {"baseline": _tracking(BASELINE_BALL),
                 "candidate": _tracking(CANDIDATE_BALL)},
                fp_types={"baseline": [{"t": 40.0, "type": "marcador"}]})

    def test_fp_types_accepts_all_allowed_types(self):
        entries = [{"t": float(i), "type": kind}
                   for i, kind in enumerate(FP_TYPES)]
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL)},
            fp_types={"baseline": entries, "candidate": []})
        counts = report["runs"]["baseline"]["fp_by_type"]["counts"]
        self.assertEqual({kind: 1 for kind in FP_TYPES}, counts)


class TinyBallTests(unittest.TestCase):
    def test_tiny_with_fixed_threshold_report(self):
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL)},
            tiny_report={"baseline": _tiny_report(6, 10),
                         "candidate": _tiny_report(8, 10)})
        base = report["runs"]["baseline"]["tiny_ball"]
        cand = report["runs"]["candidate"]["tiny_ball"]
        self.assertEqual("available", base["status"])
        self.assertAlmostEqual(0.6, base["tiny_recall"])
        self.assertAlmostEqual(0.8, cand["tiny_recall"])
        self.assertEqual("fixed_threshold_counts", cand["source"])
        verdict = report["verdicts"]["candidate"]
        self.assertEqual("pass",
                         verdict["criteria"]["tiny_ball_recall"]["status"])
        self.assertEqual("accepted", verdict["verdict"])

    def test_tiny_worse_than_baseline_fails(self):
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL)},
            tiny_report={"baseline": _tiny_report(8, 10),
                         "candidate": _tiny_report(6, 10)})
        verdict = report["verdicts"]["candidate"]
        self.assertEqual("fail",
                         verdict["criteria"]["tiny_ball_recall"]["status"])
        self.assertEqual("rejected", verdict["verdict"])

    def test_tiny_without_report_is_not_available(self):
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL)})
        for run in report["runs"].values():
            tiny = run["tiny_ball"]
            self.assertEqual("not_available", tiny["status"])

    def test_tiny_single_report_without_run_raises(self):
        with self.assertRaises(ValueError):
            compare_runs(
                _ground_truth(),
                {"baseline": _tracking(BASELINE_BALL),
                 "candidate": _tracking(CANDIDATE_BALL)},
                tiny_report=_tiny_report(6, 10))

    def test_tiny_from_ball_size_in_ground_truth(self):
        # Fotogramas diminutos (ball_size 8 <= 10): t=0 y t=10.
        # t=20 tiene ball_size 30 (no diminuto). Baseline falla t=10
        # con balón lejos en t=40? No: t=40 no es diminuto. Para que
        # el baseline falle un diminuto, su balón en t=10 es lejos.
        gt = _ground_truth(ball_sizes={0: 8, 10: 8, 20: 30})
        base_ball = dict(BASELINE_BALL)
        base_ball[10] = (80, 80)  # FP + FN en un fotograma diminuto
        report = compare_runs(
            gt, {"baseline": _tracking(base_ball),
                 "candidate": _tracking(CANDIDATE_BALL)})
        base = report["runs"]["baseline"]["tiny_ball"]
        cand = report["runs"]["candidate"]["tiny_ball"]
        self.assertEqual("available", base["status"])
        self.assertEqual("ground_truth_ball_size", base["source"])
        self.assertEqual(2, base["tiny_total"])
        self.assertAlmostEqual(0.5, base["tiny_recall"])
        self.assertAlmostEqual(1.0, cand["tiny_recall"])
        verdict = report["verdicts"]["candidate"]
        self.assertEqual("pass",
                         verdict["criteria"]["tiny_ball_recall"]["status"])


class CliTests(unittest.TestCase):
    def _write(self, tmp, name, value):
        path = Path(tmp) / name
        path.write_text(json.dumps(value, ensure_ascii=False),
                        encoding="utf-8")
        return path

    def test_cli_writes_json_and_markdown_with_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = self._write(tmp, "gt.json", _ground_truth())
            base = self._write(tmp, "base.json",
                               _tracking(BASELINE_BALL))
            cand = self._write(tmp, "cand.json",
                               _tracking(CANDIDATE_BALL,
                                         ball_fidelity=_fidelity()))
            out = Path(tmp) / "evaluacion_ab.json"
            report_md = Path(tmp) / "evaluacion_ab.md"
            code = main(["--ground-truth", str(gt),
                         "--baseline", str(base),
                         "--candidate", str(cand),
                         "--output", str(out),
                         "--report", str(report_md)])
            self.assertEqual(0, code)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual("accepted", data["verdict"])
            text = report_md.read_text(encoding="utf-8")
            self.assertIn("cobertura no es precisión", text.lower())
            self.assertIn("Sin anotación humana no se puede afirmar "
                          "mejora porcentual", text)
            self.assertIn("| baseline |", text)
            self.assertIn("| candidate |", text)

    def test_cli_without_ground_truth_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self._write(tmp, "base.json",
                               _tracking(BASELINE_BALL))
            cand = self._write(tmp, "cand.json",
                               _tracking(CANDIDATE_BALL))
            out = Path(tmp) / "evaluacion_ab.json"
            code = main(["--ground-truth",
                         str(Path(tmp) / "no_existe.json"),
                         "--baseline", str(base),
                         "--candidate", str(cand),
                         "--output", str(out)])
            self.assertEqual(2, code)
            self.assertFalse(out.exists())

    def test_cli_without_baseline_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = self._write(tmp, "gt.json", _ground_truth())
            cand = self._write(tmp, "cand.json",
                               _tracking(CANDIDATE_BALL))
            out = Path(tmp) / "evaluacion_ab.json"
            code = main(["--ground-truth", str(gt),
                         "--baseline", str(Path(tmp) / "no_existe.json"),
                         "--candidate", str(cand),
                         "--output", str(out)])
            self.assertEqual(2, code)
            self.assertFalse(out.exists())

    def test_cli_subprocess_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = self._write(tmp, "gt.json", _ground_truth())
            base = self._write(tmp, "base.json",
                               _tracking(BASELINE_BALL))
            cand = self._write(tmp, "cand.json",
                               _tracking(CANDIDATE_BALL))
            out = Path(tmp) / "evaluacion_ab.json"
            result = subprocess.run(
                [sys.executable, str(HERE / "ab_validation.py"),
                 "--ground-truth", str(gt), "--baseline", str(base),
                 "--candidate", str(cand), "--output", str(out)],
                capture_output=True, text=True, cwd=str(HERE))
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("accepted", result.stdout)
            self.assertEqual(
                "accepted",
                json.loads(out.read_text(encoding="utf-8"))["verdict"])


class RenderTests(unittest.TestCase):
    def test_render_marks_unavailable_fields(self):
        report = compare_runs(
            _ground_truth(),
            {"baseline": _tracking(BASELINE_BALL),
             "candidate": _tracking(CANDIDATE_BALL)})
        text = render_markdown(report)
        self.assertIn("no disponible", text)
        self.assertIn("Veredicto global: accepted", text)


if __name__ == "__main__":
    unittest.main()
