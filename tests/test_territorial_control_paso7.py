"""Tests del Paso 7: control territorial por Voronoi (tutorial RoboFlow).

Sintéticos, sin vídeo ni pesos. El Voronoi es descriptivo: estos tests
verifican el contrato (rejilla, porcentajes, tercios, unknown), no la
precisión en un partido real.
"""
import unittest

from territorial_control import (
    compute_territorial_control,
    territorial_control_from_sample,
    territorial_control_summary,
)


def _sample(t, local, visitante, pitch_ok=True, possession="local"):
    people = [{"team": "local", "pitch_x": x, "pitch_y": y}
              for x, y in local]
    people += [{"team": "visitante", "pitch_x": x, "pitch_y": y}
               for x, y in visitante]
    return {"t": t, "pitch_ok": pitch_ok, "possession_suave": possession,
            "people": people}


class VoronoiGridTests(unittest.TestCase):
    def test_small_pitch_counts_and_tie(self):
        # Campo 10x6, celdas de 2 m: centros x=1,3,5,7,9; y=1,3,5.
        # Local en (1,3), visitante en (9,3): columnas 1,3 locales,
        # columna 5 empate, columnas 7,9 visitantes.
        result = compute_territorial_control(
            [(1.0, 3.0)], [(9.0, 3.0)],
            pitch_length=10.0, pitch_width=6.0, cell_m=2.0)
        self.assertEqual("ok", result["status"])
        self.assertEqual(15, result["total_cells"])
        self.assertEqual(6, result["local_cells"])
        self.assertEqual(6, result["visitante_cells"])
        self.assertEqual(3, result["tie_cells"])
        self.assertAlmostEqual(40.0, result["local_pct"])
        self.assertAlmostEqual(40.0, result["visitante_pct"])
        self.assertAlmostEqual(20.0, result["tie_pct"])
        self.assertEqual(3, len(result["grid"]))
        self.assertEqual(5, len(result["grid"][0]))
        self.assertEqual("LL=VV", result["grid"][1])
        thirds = result["thirds"]
        self.assertEqual("tercio_local", thirds[0]["name"])
        self.assertAlmostEqual(100.0, thirds[0]["local_pct"])
        self.assertAlmostEqual(100.0, thirds[1]["tie_pct"])
        self.assertAlmostEqual(100.0, thirds[2]["visitante_pct"])

    def test_ball_team_breaks_tie(self):
        result = compute_territorial_control(
            [(1.0, 3.0)], [(9.0, 3.0)], ball_team="local",
            pitch_length=10.0, pitch_width=6.0, cell_m=2.0)
        self.assertEqual(9, result["local_cells"])
        self.assertEqual(6, result["visitante_cells"])
        self.assertEqual(0, result["tie_cells"])
        self.assertAlmostEqual(60.0, result["local_pct"])

    def test_unknown_when_a_team_is_missing(self):
        for local, visitante in ([], [(9.0, 3.0)]), ([(1.0, 3.0)], []):
            result = compute_territorial_control(local, visitante)
            self.assertEqual("unknown", result["status"])
            self.assertEqual("faltan_jugadores_de_un_equipo", result["reason"])

    def test_out_of_bounds_and_invalid_points_are_ignored(self):
        result = compute_territorial_control(
            [(1.0, 3.0), (999.0, 3.0), (None, 3.0)],
            [(9.0, 3.0), ("x", 3.0)],
            pitch_length=10.0, pitch_width=6.0, cell_m=2.0)
        self.assertEqual("ok", result["status"])
        self.assertEqual(6, result["local_cells"])

    def test_invalid_cell_size_raises(self):
        with self.assertRaises(ValueError):
            compute_territorial_control([(1.0, 3.0)], [(9.0, 3.0)], cell_m=0)

    def test_area_matches_cells(self):
        result = compute_territorial_control(
            [(1.0, 3.0)], [(9.0, 3.0)],
            pitch_length=10.0, pitch_width=6.0, cell_m=2.0)
        self.assertAlmostEqual(24.0, result["local_area_m2"])
        self.assertAlmostEqual(24.0, result["visitante_area_m2"])


class FromSampleTests(unittest.TestCase):
    def test_unknown_without_valid_homography(self):
        sample = _sample(0.0, [(20.0, 34.0)], [(85.0, 34.0)], pitch_ok=False)
        result = territorial_control_from_sample(sample)
        self.assertEqual("unknown", result["status"])
        self.assertEqual("sin_homografia_valida", result["reason"])

    def test_goalkeepers_count_as_their_team_and_referee_ignored(self):
        sample = _sample(1.0, [(20.0, 34.0)], [(85.0, 34.0)])
        sample["people"] = [
            {"team": "gk_local", "pitch_x": 2.0, "pitch_y": 34.0},
            {"team": "gk_visitante", "pitch_x": 103.0, "pitch_y": 34.0},
            {"team": "arbitro", "pitch_x": 52.0, "pitch_y": 34.0},
            {"team": "desconocido", "pitch_x": 52.0, "pitch_y": 10.0},
        ]
        result = territorial_control_from_sample(sample, cell_m=5.0)
        self.assertEqual("ok", result["status"])
        self.assertEqual(1.0, result["t"])
        self.assertGreater(result["local_pct"], 0)
        self.assertGreater(result["visitante_pct"], 0)

    def test_possession_soft_breaks_ties_in_sample(self):
        sample = _sample(0.0, [(1.0, 3.0)], [(9.0, 3.0)],
                         possession="visitante")
        result = territorial_control_from_sample(
            sample, cell_m=2.0, pitch_length=10.0, pitch_width=6.0)
        self.assertEqual("ok", result["status"])
        self.assertEqual(0, result["tie_cells"])
        self.assertGreater(result["visitante_cells"], result["local_cells"])


class SummaryTests(unittest.TestCase):
    def test_summary_averages_valid_samples_and_counts_unknown(self):
        samples = [
            _sample(0.0, [(1.0, 3.0)], [(9.0, 3.0)]),
            _sample(0.1, [(1.0, 3.0)], [(9.0, 3.0)], pitch_ok=False),
            _sample(0.2, [(1.0, 3.0)], [(9.0, 3.0)]),
        ]
        summary = territorial_control_summary(
            samples, sample_every=1, cell_m=2.0,
            pitch_length=10.0, pitch_width=6.0)
        self.assertEqual("ok", summary["status"])
        self.assertEqual(2, summary["muestras_usadas"])
        self.assertEqual(1, summary["muestras_sin_datos"])
        # La posesión suave "local" de las muestras desempata las 3
        # celdas equidistantes a favor del local: 9/15 y 6/15.
        self.assertAlmostEqual(60.0, summary["local_pct"])
        self.assertAlmostEqual(40.0, summary["visitante_pct"])
        self.assertAlmostEqual(0.0, summary["tie_pct"])
        self.assertEqual(3, len(summary["thirds"]))

    def test_summary_unknown_without_valid_samples(self):
        samples = [_sample(0.0, [(1.0, 3.0)], [(9.0, 3.0)], pitch_ok=False)]
        summary = territorial_control_summary(samples, sample_every=1)
        self.assertEqual("unknown", summary["status"])
        self.assertEqual(0, summary["muestras_usadas"])

    def test_summary_empty_samples_is_unknown(self):
        self.assertEqual("unknown",
                         territorial_control_summary([])["status"])


class EstadisticasIntegrationTests(unittest.TestCase):
    def test_calcular_estadisticas_includes_voronoi(self):
        from video_track import _calcular_estadisticas
        muestras = []
        for i in range(30):
            muestras.append({
                "t": i * 0.1, "possession_suave": "local",
                "possession": "local", "ball_scene": (50.0, 50.0),
                "gk_local_scene": (5.0, 50.0),
                "gk_visitante_scene": (95.0, 50.0),
                "ball_pitch_s": {"x": 52.0, "y": 34.0},
                "ball_speed_bh": 1.0, "ball_speed_ms": 2.0,
                "pitch_ok": True,
                "people": [
                    {"team": "local", "pitch_x": 20.0, "pitch_y": 30.0},
                    {"team": "local", "pitch_x": 30.0, "pitch_y": 40.0},
                    {"team": "visitante", "pitch_x": 80.0, "pitch_y": 30.0},
                    {"team": "visitante", "pitch_x": 70.0, "pitch_y": 40.0},
                ],
            })
        stats = _calcular_estadisticas(muestras, [], [], [], "Local",
                                        "Visitante", 3.0)
        voronoi = stats["control_territorial_voronoi"]
        self.assertEqual("ok", voronoi["status"])
        self.assertGreater(voronoi["muestras_usadas"], 0)
        # El territorio proxy por porteros no cambia por añadir Voronoi.
        self.assertIn("territorio", stats)
        self.assertEqual(100, stats["territorio"]["local_pct"]
                         + stats["territorio"]["visitante_pct"])


if __name__ == "__main__":
    unittest.main()
