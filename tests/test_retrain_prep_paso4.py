"""Tests del Paso 4: preparacion del reentrenamiento (sin entrenar).

Todo sintetico: sin imagenes reales, sin GPU, sin ultralytics y sin
ningun entrenamiento (ni mockeado como si hubiera ocurrido).
"""
import json
import tempfile
import unittest
from pathlib import Path

from retrain_experiment import match_id as experiment_match_id
from retrain_prep import (
    ACCEPTANCE_CRITERIA,
    BASELINE_METRICS,
    DATASET_MATCHES,
    DEFAULT_HOLDOUT_MATCH,
    HYPERPARAMETERS,
    MIN_HOLDOUT_FRAMES,
    apply_holdout_exclusion,
    build_retrain_plan,
    check_missing_data,
    choose_holdout_match,
    incorporate_hard_examples,
    rebuild_oversampled_train_list,
    validate_retrain_plan,
    validate_yolo_label_text,
)
from training_pipeline import audit_dataset


def _all_present(tmp):
    """Fixture: todo presente en un directorio temporal."""
    drive_zip = Path(tmp) / "dataset_yolo_propio_images.zip"
    drive_zip.write_bytes(b"x")
    images_train = Path(tmp) / "images" / "train"
    images_val = Path(tmp) / "images" / "val"
    labels_train = Path(tmp) / "labels" / "train"
    labels_val = Path(tmp) / "labels" / "val"
    for folder in (images_train, images_val, labels_train, labels_val):
        folder.mkdir(parents=True)
    (images_train / "a.jpg").write_bytes(b"x")
    (images_val / "b.jpg").write_bytes(b"x")
    (labels_train / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (labels_val / "b.txt").write_text("1 0.5 0.5 0.1 0.2\n")
    modelo = Path(tmp) / "modelo_propio.pt"
    modelo.write_bytes(b"x")
    yolo11s = Path(tmp) / "yolo11s.pt"
    yolo11s.write_bytes(b"x")
    hard = Path(tmp) / "hard_examples"
    hard.mkdir()
    (hard / "review_manifest.json").write_text("{}")
    data_yaml = Path(tmp) / "data.yaml"
    data_yaml.write_text("train: images/train\nval: images/val\n")
    return {
        "drive_zip": drive_zip,
        "images_train": images_train,
        "images_val": images_val,
        "labels_train": labels_train,
        "labels_val": labels_val,
        "modelo_propio": modelo,
        "yolo11s": yolo11s,
        "hard_labels": hard,
        "data_yaml": data_yaml,
        "holdout_confirmed": True,
    }


def _fake_counts():
    return {
        "Sevilla Atlético vs Betis Deportivo": 240,
        "CF Talavera vs Zamora": 310,
        "Cirbonero B vs Milagres": 280,
        "Antequera vs Real Madrid Castilla": 190,
    }


class PlanTests(unittest.TestCase):
    def test_plan_is_json_serializable_and_does_not_train(self):
        plan = build_retrain_plan()
        json.dumps(plan, ensure_ascii=False)
        self.assertFalse(plan["trains_here"])
        self.assertEqual(plan["step"], "Paso 4 — Preparación del reentrenamiento")

    def test_plan_hyperparameters_exact(self):
        plan = build_retrain_plan()
        hyper = plan["hyperparameters"]
        self.assertEqual(hyper["imgsz"], 960)
        self.assertEqual(hyper["batch"], 8)
        self.assertEqual(hyper["epochs"], 60)
        self.assertEqual(hyper["patience"], 12)
        self.assertEqual(hyper["seed"], 42)
        self.assertEqual(hyper["optimizer"], "AdamW")
        self.assertEqual(hyper["lr0"], 0.001)
        self.assertEqual(hyper["lrf"], 0.01)
        self.assertEqual(hyper["weight_decay"], 0.0005)
        self.assertEqual(hyper["warmup_epochs"], 3)
        self.assertEqual(hyper["close_mosaic"], 10)
        self.assertEqual(hyper["mosaic"], 0.5)
        self.assertEqual(hyper["mixup"], 0.0)
        self.assertEqual(hyper, HYPERPARAMETERS)

    def test_plan_compares_both_models(self):
        plan = build_retrain_plan()
        models = {m["name"]: m for m in plan["models"]}
        self.assertEqual(models["yolo11n_finetune"]["weights"], "modelo_propio.pt")
        self.assertEqual(models["yolo11s_pretrained"]["weights"], "yolo11s.pt")
        self.assertIn("fine-tune", models["yolo11n_finetune"]["init"])
        self.assertIn("preentrenado", models["yolo11s_pretrained"]["init"])

    def test_plan_acceptance_criteria_match_baseline(self):
        criteria = ACCEPTANCE_CRITERIA
        self.assertEqual(criteria["ball_precision"]["baseline"],
                         BASELINE_METRICS["ball_precision"])
        self.assertEqual(criteria["ball_recall"]["rule"], ">= 0.70")
        self.assertEqual(criteria["ball_fp"]["rule"], "<= 96")
        self.assertIn("30%", criteria["ball_fp"]["note"])
        self.assertEqual(criteria["tiny_ball_recall"]["baseline"], 0.668394)
        self.assertIn("0.859824", criteria["players_no_regression"]["rule"])

    def test_plan_requires_human_labelled_holdout_evaluation(self):
        plan = build_retrain_plan()
        condition = plan["integration_condition"]
        self.assertIn("model_evaluation.py", condition)
        self.assertIn("No desplegar por mAP global sobre autoetiquetas", condition)
        self.assertIn("modelo_propio.pt queda intacto", condition)

    def test_plan_default_holdout_is_not_cirbonero(self):
        self.assertEqual(DEFAULT_HOLDOUT_MATCH,
                         "Sevilla Atlético vs Betis Deportivo")
        self.assertNotIn("Cirbonero", DEFAULT_HOLDOUT_MATCH)
        self.assertIn(DEFAULT_HOLDOUT_MATCH, DATASET_MATCHES)
        self.assertEqual(len(DATASET_MATCHES), 18)


class HoldoutTests(unittest.TestCase):
    def test_holdout_is_a_full_match_not_in_train(self):
        # En el manifiesto actual el candidato esta en val (como en
        # 2026-11-17, donde los 18 partidos estaban en ambos splits);
        # lo que se exige aqui es que no este en train, y
        # apply_holdout_exclusion lo saca despues tambien de val.
        counts = {"train": {"CF Talavera vs Zamora": 200,
                            "Antequera vs Real Madrid Castilla": 190},
                  "val": {"CF Talavera vs Zamora": 40,
                          "Antequera vs Real Madrid Castilla": 30,
                          "Sevilla Atlético vs Betis Deportivo": 240}}
        chosen = choose_holdout_match(
            counts, preferred="Sevilla Atlético vs Betis Deportivo")
        self.assertEqual(chosen, "Sevilla Atlético vs Betis Deportivo")
        self.assertNotIn(chosen, counts["train"])

    def test_holdout_in_train_fails(self):
        counts = {"train": {"Sevilla Atlético vs Betis Deportivo": 200},
                  "val": {"Sevilla Atlético vs Betis Deportivo": 40}}
        with self.assertRaises(ValueError):
            choose_holdout_match(
                counts, preferred="Sevilla Atlético vs Betis Deportivo")

    def test_holdout_missing_from_manifest_fails(self):
        with self.assertRaises(ValueError) as ctx:
            choose_holdout_match(
                _fake_counts(), preferred="Partido Inexistente vs Nadie")
        self.assertIn("no existe en el manifiesto", str(ctx.exception))

    def test_holdout_with_too_few_frames_fails(self):
        counts = {"Sevilla Atlético vs Betis Deportivo": MIN_HOLDOUT_FRAMES - 1}
        with self.assertRaises(ValueError) as ctx:
            choose_holdout_match(counts)
        self.assertIn(str(MIN_HOLDOUT_FRAMES - 1), str(ctx.exception))

    def test_holdout_at_exact_threshold_passes(self):
        counts = {"Sevilla Atlético vs Betis Deportivo": MIN_HOLDOUT_FRAMES}
        self.assertEqual(
            choose_holdout_match(counts),
            "Sevilla Atlético vs Betis Deportivo")

    def test_excluded_match_cannot_be_holdout(self):
        with self.assertRaises(ValueError):
            choose_holdout_match(
                _fake_counts(), exclude=["Sevilla Atlético vs Betis Deportivo"])

    def test_no_preferred_picks_largest_available(self):
        counts = _fake_counts()
        chosen = choose_holdout_match(
            counts, exclude=["CF Talavera vs Zamora"], preferred=None)
        self.assertEqual(chosen, "Cirbonero B vs Milagres")

    def test_empty_manifest_fails(self):
        with self.assertRaises(ValueError):
            choose_holdout_match({}, preferred=None)


class MissingDataTests(unittest.TestCase):
    def test_missing_zip_and_images_are_listed(self):
        missing = check_missing_data({})
        items = {m["item"]: m for m in missing}
        self.assertIn("drive_zip", items)
        self.assertIn("images_train", items)
        self.assertIn("images_val", items)
        self.assertIn("modelo_propio", items)
        self.assertIn("yolo11s", items)
        self.assertIn("hard_labels", items)
        self.assertIn("holdout_confirmed", items)
        self.assertIn("Git Hub", items["drive_zip"]["expected"])
        self.assertIn("dataset_yolo_propio_images.zip",
                      items["drive_zip"]["expected"])

    def test_nothing_missing_when_everything_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(check_missing_data(_all_present(tmp)), [])

    def test_missing_file_path_is_reported_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            available = _all_present(tmp)
            available["modelo_propio"] = Path(tmp) / "no_existe.pt"
            missing = check_missing_data(available)
            self.assertEqual([m["item"] for m in missing], ["modelo_propio"])
            self.assertEqual(missing[0]["status"], "missing")

    def test_audit_result_feeds_missing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            audit = audit_dataset(root)
            self.assertFalse(audit["ready"])
            missing = check_missing_data(audit)
            items = {m["item"]: m for m in missing}
            self.assertEqual(items["data_yaml"]["status"], "missing")
            self.assertEqual(items["images_train"]["status"], "missing")
            self.assertEqual(items["images_val"]["status"], "missing")
            # El audit no dice nada del ZIP ni de los pesos: no verificado.
            self.assertEqual(items["drive_zip"]["status"], "not_checked")
            self.assertEqual(items["modelo_propio"]["status"], "not_checked")

    def test_validate_plan_ready_only_when_plan_ok_and_nothing_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_retrain_plan()
            result = validate_retrain_plan(plan, _all_present(tmp))
            self.assertTrue(result["plan_ok"])
            self.assertTrue(result["ready"])
            self.assertEqual(result["errors"], [])
            self.assertEqual(result["missing"], [])

    def test_validate_plan_rejects_wrong_hyperparameters(self):
        plan = build_retrain_plan()
        plan["hyperparameters"]["imgsz"] = 640
        result = validate_retrain_plan(plan, {})
        self.assertFalse(result["plan_ok"])
        self.assertFalse(result["ready"])
        self.assertTrue(any("imgsz" in e for e in result["errors"]))

    def test_validate_plan_rejects_missing_models(self):
        plan = build_retrain_plan()
        plan["models"] = plan["models"][:1]
        result = validate_retrain_plan(plan, {})
        self.assertFalse(result["plan_ok"])
        self.assertTrue(any("modelos" in e for e in result["errors"]))


class HardExampleTests(unittest.TestCase):
    def _write_label(self, tmp, name, text):
        path = Path(tmp) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_incorporate_valid_human_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            label = self._write_label(
                tmp, "review_0000.txt", "0 0.5 0.5 0.02 0.03\n1 0.3 0.4 0.1 0.2\n")
            result = incorporate_hard_examples(
                build_retrain_plan(),
                [{"stem": "review_0000", "label_path": str(label)}])
            self.assertEqual(result["incorporated_count"], 1)
            self.assertEqual(result["incorporated"][0]["stem"], "review_0000")
            self.assertTrue(result["incorporated"][0]["has_ball"])
            self.assertEqual(result["incorporated"][0]["boxes"], 2)
            self.assertEqual(result["rejected"], [])

    def test_incorporate_rejects_invalid_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_cases = {
                "bad_class": "2 0.5 0.5 0.1 0.1\n",
                "bad_fields": "0 0.5 0.5 0.1\n",
                "bad_range": "0 1.5 0.5 0.1 0.1\n",
                "bad_zero_size": "0 0.5 0.5 0 0.1\n",
                "bad_number": "0 a 0.5 0.1 0.1\n",
            }
            entries = []
            for stem, text in bad_cases.items():
                label = self._write_label(tmp, f"{stem}.txt", text)
                entries.append({"stem": stem, "label_path": str(label)})
            result = incorporate_hard_examples(build_retrain_plan(), entries)
            self.assertEqual(result["incorporated_count"], 0)
            self.assertEqual(len(result["rejected"]), len(bad_cases))
            self.assertTrue(all("etiqueta inválida" in r["reason"]
                                for r in result["rejected"]))

    def test_incorporate_nothing_without_human_labels(self):
        plan = build_retrain_plan()
        # Manifiesto del Paso 3 tal cual: momentos sin corrected_labels.
        manifest = {"moments": [{"t": 101.3, "reason": "ball_gap_no_confirmed",
                                  "action": "anotar_a_mano"}],
                    "note": "Candidates need manual image labels"}
        result = incorporate_hard_examples(plan, manifest)
        self.assertEqual(result["incorporated_count"], 0)
        self.assertIn("0 incorporados", result["note"])
        self.assertIn("NUNCA se autoetiqueta", result["note"])
        # Lista vacia: tampoco hay nada que incorporar.
        result = incorporate_hard_examples(plan, [])
        self.assertEqual(result["incorporated_count"], 0)

    def test_incorporate_rejects_missing_label_file_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            label = self._write_label(tmp, "ok.txt", "0 0.5 0.5 0.02 0.03\n")
            plan = build_retrain_plan()
            plan["existing_stems"] = ["ya_presente"]
            entries = [
                {"stem": "sin_etiqueta"},
                {"stem": "inexistente", "label_path": str(Path(tmp) / "no.txt")},
                {"stem": "ya_presente", "label_path": str(label)},
                {"stem": "ok", "label_path": str(label)},
                {"stem": "ok", "label_path": str(label)},
            ]
            result = incorporate_hard_examples(plan, entries)
            self.assertEqual(result["incorporated_count"], 1)
            self.assertEqual(result["incorporated"][0]["stem"], "ok")
            reasons = {r["stem"]: r["reason"] for r in result["rejected"]}
            self.assertIn("sin etiqueta humana", reasons["sin_etiqueta"])
            self.assertIn("no encontrada", reasons["inexistente"])
            self.assertIn("ya presente", reasons["ya_presente"])
            self.assertIn("duplicado en el manifiesto", reasons["ok"])

    def test_incorporate_checks_frame_when_images_dir_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            images = Path(tmp) / "images"
            images.mkdir()
            (images / "con_foto.jpg").write_bytes(b"x")
            label = self._write_label(tmp, "x.txt", "1 0.5 0.5 0.1 0.2\n")
            plan = build_retrain_plan()
            plan["images_dir"] = str(images)
            entries = [
                {"stem": "con_foto", "label_path": str(label)},
                {"stem": "sin_foto", "label_path": str(label)},
            ]
            result = incorporate_hard_examples(plan, entries)
            self.assertEqual(result["incorporated_count"], 1)
            self.assertTrue(result["frame_existence_checked"])
            self.assertEqual(result["rejected"][0]["stem"], "sin_foto")

    def test_validate_yolo_label_text(self):
        ok, error, boxes, has_ball = validate_yolo_label_text(
            "0 0.5 0.5 0.02 0.03\n1 0.3 0.4 0.1 0.2\n")
        self.assertTrue(ok)
        self.assertIsNone(error)
        self.assertEqual((boxes, has_ball), (2, True))
        ok, error, _, _ = validate_yolo_label_text("0 0.5 0.5 0.1\n")
        self.assertFalse(ok)
        self.assertIn("5", error)


class AuditTests(unittest.TestCase):
    def test_audit_missing_dataset_is_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = audit_dataset(Path(tmp) / "dataset")
            self.assertFalse(audit["ready"])
            self.assertIn("data.yaml missing", audit["issues"])
            self.assertIn("images/train: no images found", audit["issues"])
            self.assertIn("images/val: no images found", audit["issues"])
            self.assertEqual(audit["splits"]["train"]["images"], 0)
            self.assertEqual(audit["splits"]["val"]["images"], 0)

    def test_audit_minimal_synthetic_dataset_is_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            for split in ("train", "val"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
            (root / "data.yaml").write_text("train: images/train\nval: images/val\n")
            (root / "images" / "train" / "a.jpg").write_bytes(b"x")
            (root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.02 0.03\n")
            (root / "images" / "val" / "b.jpg").write_bytes(b"x")
            (root / "labels" / "val" / "b.txt").write_text("1 0.5 0.5 0.1 0.2\n")
            audit = audit_dataset(root)
            self.assertTrue(audit["ready"], audit["issues"])
            self.assertEqual(audit["splits"]["train"]["images"], 1)
            self.assertEqual(audit["splits"]["train"]["objects_per_class"], {"0": 1})

    def test_audit_detects_duplicates_across_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            for split in ("train", "val"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
            (root / "data.yaml").write_text("train: images/train\nval: images/val\n")
            for split in ("train", "val"):
                (root / "images" / split / "dup.jpg").write_bytes(b"x")
                (root / "labels" / split / "dup.txt").write_text("1 0.5 0.5 0.1 0.2\n")
            audit = audit_dataset(root)
            self.assertFalse(audit["ready"])
            self.assertEqual(audit["duplicate_stems_across_splits"], 1)
            self.assertIn("same image stem appears in train and val",
                          audit["issues"])

    def test_audit_detects_missing_labels_and_invalid_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            for split in ("train", "val"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
            (root / "data.yaml").write_text("train: images/train\nval: images/val\n")
            (root / "images" / "train" / "sin_etiqueta.jpg").write_bytes(b"x")
            (root / "images" / "val" / "mala.jpg").write_bytes(b"x")
            (root / "labels" / "val" / "mala.txt").write_text("2 0.5 0.5 0.1 0.1\n")
            audit = audit_dataset(root)
            self.assertFalse(audit["ready"])
            self.assertEqual(audit["splits"]["train"]["images_without_labels"], 1)
            self.assertEqual(audit["splits"]["val"]["invalid_label_lines"], 1)


class HoldoutExclusionTests(unittest.TestCase):
    def _audited_dir(self, tmp):
        data = Path(tmp) / "audited_dataset"
        for split in ("train", "val"):
            (data / "images" / split).mkdir(parents=True)
            (data / "labels" / split).mkdir(parents=True)
        (data / "images" / "train" / "sevilla_atletico_betis_deportivo_0001.jpg").write_bytes(b"x")
        (data / "labels" / "train" / "sevilla_atletico_betis_deportivo_0001.txt").write_text(
            "0 0.5 0.5 0.02 0.03\n")
        (data / "images" / "train" / "talavera_zamora_0001.jpg").write_bytes(b"x")
        (data / "labels" / "train" / "talavera_zamora_0001.txt").write_text(
            "1 0.5 0.5 0.1 0.2\n")
        (data / "images" / "val" / "sevilla_atletico_betis_deportivo_0002.jpg").write_bytes(b"x")
        (data / "labels" / "val" / "sevilla_atletico_betis_deportivo_0002.txt").write_text(
            "1 0.5 0.5 0.1 0.2\n")
        return data

    def test_exclusion_moves_full_match_and_rebuilds_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._audited_dir(tmp)
            report = apply_holdout_exclusion(
                data, "sevilla_atletico_betis_deportivo")
            self.assertEqual(report["removed_total"], 2)
            self.assertEqual(report["removed"]["train"],
                             ["sevilla_atletico_betis_deportivo_0001"])
            self.assertEqual(report["removed"]["val"],
                             ["sevilla_atletico_betis_deportivo_0002"])
            self.assertFalse((data / "images" / "train"
                              / "sevilla_atletico_betis_deportivo_0001.jpg").exists())
            self.assertTrue((data / "holdout_excluded" / "train" / "images"
                             / "sevilla_atletico_betis_deportivo_0001.jpg").exists())
            self.assertTrue((data / "holdout_exclusion.json").is_file())
            # Solo queda talavera (sin balon): 1 entrada, sin duplicar.
            self.assertEqual(report["remaining_oversampled_train_entries"], 1)
            entries = (data / "train_oversampled.txt").read_text().splitlines()
            self.assertEqual(len(entries), 1)
            self.assertIn("talavera_zamora_0001", entries[0])

    def test_exclusion_with_unknown_match_id_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._audited_dir(tmp)
            with self.assertRaises(ValueError):
                apply_holdout_exclusion(data, "partido_que_no_existe")

    def test_rebuild_oversamples_ball_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "audited_dataset"
            (data / "images" / "train").mkdir(parents=True)
            (data / "labels" / "train").mkdir(parents=True)
            (data / "images" / "train" / "con_balon.jpg").write_bytes(b"x")
            (data / "labels" / "train" / "con_balon.txt").write_text(
                "0 0.5 0.5 0.02 0.03\n")
            (data / "images" / "train" / "sin_balon.jpg").write_bytes(b"x")
            (data / "labels" / "train" / "sin_balon.txt").write_text(
                "1 0.5 0.5 0.1 0.2\n")
            summary = rebuild_oversampled_train_list(data)
            self.assertEqual(summary["entries"], 3)
            self.assertEqual(summary["with_ball"], 1)

    def test_match_id_rule_matches_experiment_module(self):
        for stem in ("f_12_30", "f2_04650", "cirbonero_r2_0000",
                     "alcala_fuenlabrada_0001",
                     "sevilla_atletico_betis_deportivo_0001"):
            from retrain_prep import _match_id
            self.assertEqual(_match_id(stem), experiment_match_id(stem))


if __name__ == "__main__":
    unittest.main()
