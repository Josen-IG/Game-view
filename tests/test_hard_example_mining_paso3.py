"""Paso 3: minado de ejemplos difíciles con señales de Paso 1 y 2.

Tests sintéticos sobre un tracking JSON de ejemplo en formato exportado
(claves b/bf/bc/bd/t/p). No necesitan vídeo real ni cv2.
"""
import json
import unittest
from pathlib import Path

from hard_example_mining import (
    build_extract_command,
    build_manifest,
    build_second_vote_summary,
    mine_hard_moments,
)

# Jugador de altura 10 (unidades 0-100) para los cálculos de velocidad.
PLAYER = [50, 50, 4, 10, 1, 1, 0.9]


def sample(t, b=None, bf=None, bc=False, bd=None):
    s = {"t": t, "b": b, "p": [list(PLAYER)]}
    if bf is not None:
        s["bf"] = bf
    if bc:
        s["bc"] = True
    if bd is not None:
        s["bd"] = bd
    return s


def reasons(moments):
    return [m["reason"] for m in moments]


class Paso3GapTests(unittest.TestCase):
    def test_ball_gap_no_confirmed_over_1s(self):
        s = [
            sample(0.0, [20, 50], "yolo", bc=True),
            sample(0.1, [21, 50], "yolo", bc=True),
            sample(0.2, [22, 50], "yolo", bc=True),
            # Hueco de 2,0 s sin balón confirmado.
            sample(2.2, [30, 50], "yolo", bc=True),
            sample(2.3, [31, 50], "yolo", bc=True),
        ]
        proposed = mine_hard_moments(s)
        gap = [m for m in proposed if m["reason"] == "ball_gap_no_confirmed"]
        self.assertEqual(1, len(gap))
        self.assertEqual(2.0, gap[0]["severity"])
        # Midpoint del hueco (0,2 -> 2,2): la muestra más cercana es
        # uno de los dos extremos, equidistantes del midpoint; se
        # acepta cualquiera de los dos.
        self.assertIn(gap[0]["t"], (0.2, 2.2))
        self.assertEqual("anotar_a_mano", gap[0]["action"])
        self.assertIsNone(gap[0]["ffmpeg_cmd"])

    def test_short_gap_is_not_marked(self):
        s = [
            sample(0.0, [20, 50], "yolo", bc=True),
            sample(0.9, [25, 50], "yolo", bc=True),
        ]
        proposed = mine_hard_moments(s)
        self.assertNotIn("ball_gap_no_confirmed", reasons(proposed))

    def test_gap_uses_confirmed_only(self):
        # Hueco entre detecciones YOLO no confirmadas: no es
        # ball_gap_no_confirmed (eso lo cubre ball_missing / aisladas).
        s = [
            sample(0.0, [20, 50], "yolo", bc=True),
            sample(0.1, [21, 50], "yolo"),
            sample(0.2, [22, 50], "yolo"),
            sample(2.5, [30, 50], "yolo"),
        ]
        proposed = mine_hard_moments(s)
        self.assertNotIn("ball_gap_no_confirmed", reasons(proposed))


class Paso3IsolatedTests(unittest.TestCase):
    def test_ball_isolated_rejected(self):
        s = [
            sample(0.0, [20, 50], "yolo", bc=True),
            sample(0.1, [21, 50], "yolo", bc=True),
            sample(0.2, [22, 50], "yolo", bc=True),
            # Aislada: bf=yolo con balón pero sin bc, junto a la racha
            # (sin hueco > 1 s, para no mezclarla con el gap).
            sample(0.5, [23, 50], "yolo"),
            sample(0.6, [24, 50], "yolo", bc=True),
            sample(0.7, [25, 50], "yolo", bc=True),
        ]
        proposed = mine_hard_moments(s)
        iso = [m for m in proposed
               if m["reason"] == "ball_isolated_rejected"]
        self.assertEqual(1, len(iso))
        self.assertEqual(0.5, iso[0]["t"])
        self.assertEqual(1.0, iso[0]["severity"])
        self.assertEqual("anotar_a_mano", iso[0]["action"])


class Paso3JumpTests(unittest.TestCase):
    def test_ball_impossible_jump_over_25_bh_per_s(self):
        # Salto de 70 unidades en 0,1 s con altura 10 -> 70 alturas/s.
        s = [
            sample(0.0, [20, 50], "yolo", bc=True),
            sample(0.1, [90, 50], "yolo", bc=True),
        ]
        proposed = mine_hard_moments(s)
        jump = [m for m in proposed if m["reason"] == "ball_impossible_jump"]
        self.assertEqual(1, len(jump))
        self.assertEqual(0.1, jump[0]["t"])
        self.assertEqual(70.0, jump[0]["severity"])

    def test_credible_step_is_not_a_jump(self):
        # 2 unidades en 0,1 s con altura 10 -> 2 alturas/s: creíble.
        s = [
            sample(0.0, [20, 50], "yolo", bc=True),
            sample(0.1, [22, 50], "yolo", bc=True),
        ]
        proposed = mine_hard_moments(s)
        self.assertNotIn("ball_impossible_jump", reasons(proposed))

    def test_jump_without_players_is_not_marked(self):
        s = [
            {"t": 0.0, "b": [20, 50], "bf": "yolo", "bc": True, "p": []},
            {"t": 0.1, "b": [90, 50], "bf": "yolo", "bc": True, "p": []},
        ]
        proposed = mine_hard_moments(s)
        self.assertNotIn("ball_impossible_jump", reasons(proposed))


class Paso3SecondVoteTests(unittest.TestCase):
    def test_yolov9_recovered_unconfirmed(self):
        s = [
            sample(0.0, [20, 50], "yolo", bc=True),
            sample(0.1, [21, 50], "yolo", bc=True),
            sample(0.2, [22, 50], "yolo", bc=True),
            # Recuperada por YOLOv9 pero sin confirmar por persistencia.
            # Es también una aislada (bf=yolo sin bc), pero la razón
            # recuperada tiene mayor prioridad y es la que se queda.
            sample(0.5, [23, 50], "yolo", bd="yolov9_soccer_ball"),
            sample(0.6, [24, 50], "yolo", bc=True),
            sample(0.7, [25, 50], "yolo", bc=True),
        ]
        proposed = mine_hard_moments(s)
        rec = [m for m in proposed
               if m["reason"] == "yolov9_recovered_unconfirmed"]
        self.assertEqual(1, len(rec))
        self.assertEqual(0.5, rec[0]["t"])
        self.assertEqual("anotar_a_mano", rec[0]["action"])

    def test_yolov9_recovered_but_confirmed_is_not_marked(self):
        s = [sample(0.0, [20, 50], "yolo", bc=True,
                    bd="yolov9_soccer_ball")]
        proposed = mine_hard_moments(s)
        self.assertNotIn("yolov9_recovered_unconfirmed", reasons(proposed))

    def test_disagreement_is_aggregate_only_never_an_instant(self):
        # Aunque el bloque diga que hubo 7 desacuerdos rechazados, el
        # minado NO inventa ningún momento yolov9_disagreement con t.
        tracking = {
            "video_filename": "partido.mp4",
            "ball_fidelity": {
                "version": 2,
                "yolov9_invoked": 10,
                "yolov9_agreement": 2,
                "yolov9_recovered": 1,
                "yolov9_disagreement_rejected": 7,
                "yolov9_invocation_rate_pct": 5.0,
            },
            "samples": [
                sample(0.0, [20, 50], "yolo", bc=True),
                sample(0.1, [21, 50], "yolo", bc=True),
                sample(0.2, [22, 50], "yolo", bc=True),
            ],
        }
        proposed = mine_hard_moments(tracking=tracking)
        self.assertNotIn("yolov9_disagreement", reasons(proposed))
        summary = build_second_vote_summary(
            tracking["ball_fidelity"])
        self.assertEqual(7, summary["yolov9_disagreement_rejected"])
        self.assertIn("no se exportan", summary["note"])

    def test_second_vote_summary_unknown_without_block(self):
        summary = build_second_vote_summary(None)
        self.assertEqual("unknown", summary["status"])
        self.assertNotIn("yolov9_disagreement_rejected", summary)


class Paso3CommandAndManifestTests(unittest.TestCase):
    def test_build_extract_command_exact(self):
        cmd = build_extract_command("partido.mp4", 12.5,
                                    "frame_1250.jpg")
        self.assertEqual(
            'ffmpeg -ss 12.50 -i "partido.mp4" -frames:v 1 "frame_1250.jpg"',
            cmd)

    def test_build_extract_command_default_output(self):
        cmd = build_extract_command("partido.mp4", 3.0)
        self.assertEqual(
            'ffmpeg -ss 3.00 -i "partido.mp4" -frames:v 1 "partido_3.00.jpg"',
            cmd)

    def test_manifest_carries_fidelity_and_second_vote(self):
        tracking = {
            "video_filename": "partido.mp4",
            "ball_fidelity": {
                "version": 2, "yolov9_invoked": 4,
                "yolov9_agreement": 3, "yolov9_recovered": 1,
                "yolov9_disagreement_rejected": 0,
                "yolov9_invocation_rate_pct": 2.0,
            },
            "samples": [
                sample(0.0, [20, 50], "yolo", bc=True),
                sample(0.1, [21, 50], "yolo", bc=True),
                sample(0.2, [22, 50], "yolo", bc=True),
                sample(5.0, [23, 50], "yolo"),
            ],
        }
        moments = mine_hard_moments(tracking=tracking)
        manifest = build_manifest(tracking, moments, [],
                                  video_path="partido.mp4",
                                  output_dir=Path("/tmp/out"))
        self.assertEqual(tracking["ball_fidelity"],
                         manifest["ball_fidelity"])
        self.assertEqual(0, manifest["second_vote_summary"][
            "yolov9_disagreement_rejected"])
        self.assertIn("anotarse a mano", manifest["note"])
        self.assertIn("ground truth", manifest["note"])
        for moment in manifest["moments"]:
            self.assertTrue(
                moment["ffmpeg_cmd"].startswith("ffmpeg -ss "))

    def test_manifest_without_fidelity_block(self):
        tracking = {"video_filename": "partido.mp4", "samples": []}
        manifest = build_manifest(tracking, [], [])
        self.assertIsNone(manifest["ball_fidelity"])
        self.assertEqual("unknown",
                         manifest["second_vote_summary"]["status"])

    def test_mine_accepts_full_tracking_dict(self):
        tracking = {"samples": [
            sample(0.0, [20, 50], "yolo", bc=True),
            sample(0.1, [21, 50], "yolo", bc=True),
            sample(0.2, [22, 50], "yolo", bc=True),
            sample(2.5, [30, 50], "yolo", bc=True),
        ]}
        proposed = mine_hard_moments(tracking)
        self.assertIn("ball_gap_no_confirmed", reasons(proposed))

    def test_mine_with_video_path_fills_ffmpeg_cmd(self):
        # Sin bc ni bloque ball_fidelity la confirmación es
        # desconocida y no se marca aislada: se pasa el bloque para
        # que el yolo sin bc sea de verdad una aislada rechazada.
        s = [sample(5.0, [80, 20], "yolo")]
        proposed = mine_hard_moments(
            s, video_path="partido.mp4", ball_fidelity={"version": 2})
        self.assertEqual(
            'ffmpeg -ss 5.00 -i "partido.mp4" -frames:v 1 "partido_5.00.jpg"',
            proposed[0]["ffmpeg_cmd"])


class Paso3LegacyTypesTests(unittest.TestCase):
    def test_old_types_still_work(self):
        s = [
            {"t": 0.0, "bf": "yolo", "b": [20, 50]},
            {"t": 0.2, "bf": "kalman", "b": [21, 50]},
            {"t": 0.5, "bf": "kalman", "b": [24, 50]},
            {"t": 1.0, "bf": "yolo", "b": [30, 50]},
            {"t": 10.0, "pe": [[1]] * 4, "p": []},
            {"t": 20.0, "rk": False, "p": [[]] * 9},
        ]
        proposed = mine_hard_moments(s)
        self.assertIn("ball_missing", reasons(proposed))
        self.assertIn("player_occlusion", reasons(proposed))
        self.assertIn("pitch_uncalibrated", reasons(proposed))
        for moment in proposed:
            self.assertEqual("anotar_a_mano", moment["action"])

    def test_many_people_still_detected(self):
        s = [{"t": 1.0, "p": [[]] * 30}]
        proposed = mine_hard_moments(s)
        self.assertEqual("many_people_detected", proposed[0]["reason"])

    def test_no_bc_no_block_means_no_invented_rejections(self):
        # Tracking anterior al Paso 1 (sin bc ni ball_fidelity): un
        # yolo sin bc NO es una aislada rechazada; no se inventa.
        s = [
            {"t": 0.0, "bf": "yolo", "b": [20, 50]},
            {"t": 1.0, "bf": "yolo", "b": [30, 50]},
        ]
        proposed = mine_hard_moments(s)
        self.assertNotIn("ball_isolated_rejected", reasons(proposed))
        self.assertNotIn("ball_gap_no_confirmed", reasons(proposed))


if __name__ == "__main__":
    unittest.main()
