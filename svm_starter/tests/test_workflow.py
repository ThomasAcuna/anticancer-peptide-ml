import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

import svm_workflow as workflow


class WorkflowTests(unittest.TestCase):
    def test_feature_order_and_invalid_values(self):
        schema = {"feature_columns": ["first", "second"]}
        frame = pd.DataFrame({"second": [2.0], "first": [1.0], "id": ["001"]})
        self.assertEqual(workflow.feature_matrix(frame, schema, ["id"]).values.tolist(), [[1, 2]])
        with self.assertRaisesRegex(ValueError, "cannot be features"):
            workflow.feature_matrix(frame, {"feature_columns": ["id"]}, ["id"])
        with self.assertRaisesRegex(ValueError, "Missing feature"):
            workflow.feature_matrix(frame, {"feature_columns": ["missing"]}, ["id"])
        frame.loc[0, "first"] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            workflow.feature_matrix(frame, schema, ["id"])

    def test_group_folds_keep_replicates_together(self):
        groups = pd.Series(np.repeat(np.arange(40), 2))
        labels = pd.Series(np.repeat(np.arange(40) % 2, 2))
        features = pd.DataFrame({"feature": np.arange(80)})
        for train, valid in workflow.group_folds(features, labels, groups, 3, 42):
            self.assertFalse(set(groups.iloc[train]) & set(groups.iloc[valid]))

    def test_csv_id_and_header_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.csv"
            path.write_text("id,value\n001,2\n002,3\n")
            self.assertEqual(workflow.read_table(path, "id")["id"].tolist(), ["001", "002"])
            path.write_text("id,value,value\n001,2,3\n")
            with self.assertRaisesRegex(ValueError, "duplicate column"):
                workflow.read_table(path, "id")
            path.write_text("id,value\n001,2\n001,3\n")
            with self.assertRaisesRegex(ValueError, "unique"):
                workflow.read_table(path, "id")

    def test_shared_split_rejects_sequence_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "train.csv"
            source.write_text("id,group,label,f,split\na,same,0,1,train\nb,same,1,2,validation\n")
            schema = root / "schema.json"
            schema.write_text(json.dumps({"extractor_version": "TEST", "feature_columns": ["f"]}))
            args = Namespace(schema=schema, input=source, id_column="id", label_column="label",
                             group_column="group", split_column="split", threshold=0.5)
            with self.assertRaisesRegex(ValueError, "same group"):
                workflow.train(args)

    def test_both_tasks_train_reload_and_predict_in_new_process(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, labels = make_classification(n_samples=160, n_features=4,
                                               n_informative=3, n_redundant=0, random_state=8)
            columns = [f"f{i}" for i in range(4)]
            frame = pd.DataFrame(data, columns=columns)
            frame["id"] = [f"{i:04}" for i in range(len(frame))]
            frame["group"] = [f"sequence-{i}" for i in range(len(frame))]
            frame["label"] = labels.astype(float)
            frame.loc[159, "label"] = np.nan
            source = root / "train.csv"
            frame.to_csv(source, index=False)
            schema = root / "schema.json"
            schema.write_text(json.dumps({"extractor_version": "SYNTHETIC-TEST-ONLY",
                                          "feature_columns": columns}))
            for task in ("anticancer", "hemolytic"):
                args = Namespace(schema=schema, input=source, id_column="id", label_column="label",
                                 group_column="group", split_column=None, holdout_folds=4,
                                 cv_folds=2, seed=42, jobs=1, scoring="balanced_accuracy",
                                 threshold=0.4 if task == "anticancer" else 0.6,
                                 task=task, output_dir=root / task)
                with contextlib.redirect_stdout(io.StringIO()):
                    workflow.train(args)
                report = json.loads((args.output_dir / f"{task}_report.json").read_text())
                self.assertEqual(report["unknown_labels_excluded"], 1)
                self.assertIn("accuracy", report["holdout_metrics"])
                self.assertFalse(set(report["holdout_train_ids"]) & set(report["holdout_validation_ids"]))
                batch = frame.iloc[[7, 2, 12]][["id"] + columns[::-1]]
                batch_path = root / "batch.csv"
                batch.to_csv(batch_path, index=False)
                output = root / f"{task}_predictions.csv"
                command = [sys.executable, str(Path(workflow.__file__)), "predict", "--input", str(batch_path),
                           "--schema", str(schema), "--id-column", "id", "--model",
                           str(args.output_dir / f"{task}_svm.joblib"), "--probability-column", "p",
                           "--output", str(output)]
                subprocess.run(command, check=True, capture_output=True, text=True)
                predicted = pd.read_csv(output, dtype={"id": str})
                self.assertEqual(predicted["id"].tolist(), batch["id"].tolist())
                model = joblib.load(args.output_dir / f"{task}_svm.joblib")["model"]
                np.testing.assert_allclose(predicted["p"], workflow.positive_probability(model, batch[columns]))
                self.assertTrue(predicted["p"].between(0, 1).all())
                changed_schema = root / "changed.json"
                changed_schema.write_text(json.dumps({"extractor_version": "DIFFERENT",
                                                     "feature_columns": columns}))
                altered = command.copy()
                altered[altered.index("--schema") + 1] = str(changed_schema)
                rejected = subprocess.run(altered, capture_output=True, text=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn("Feature contract differs", rejected.stderr)

            raw = pd.DataFrame({"id": ["0012", "0007", "0002"], "sequence": ["ACD", "KKR", "ACD"]})
            raw_path = root / "final_test_sequences.csv"
            raw.to_csv(raw_path, index=False)
            final_path = root / "submission.csv"
            command = [sys.executable, str(Path(workflow.__file__)), "submit", "--sequences", str(raw_path),
                       "--features", str(batch_path), "--schema", str(schema),
                       "--anticancer-model", str(root / "anticancer" / "anticancer_svm.joblib"),
                       "--hemolytic-model", str(root / "hemolytic" / "hemolytic_svm.joblib"),
                       "--output", str(final_path)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            result = pd.read_csv(final_path)
            self.assertEqual(list(result), workflow.SUBMISSION_COLUMNS)
            self.assertEqual(result["sequence"].tolist(), raw["sequence"].tolist())
            ordered_features = frame.set_index("id").loc[raw["id"], columns]
            for task, threshold in (("anticancer", 0.4), ("hemolytic", 0.6)):
                artifact = joblib.load(root / task / f"{task}_svm.joblib")
                expected = workflow.positive_probability(artifact["model"], ordered_features)
                np.testing.assert_allclose(result[f"{task}_probability"], expected)
                np.testing.assert_array_equal(result[f"{task}_prediction"], expected >= threshold)
            batch.iloc[:2].to_csv(batch_path, index=False)
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("exactly cover", failed.stderr)

    def test_submission_verdicts_and_threshold_boundary(self):
        result = workflow.build_submission(pd.Series(["ACD", "KKR", "LLF", "GGG"]),
                                           [0.5, 0.9, 0.1, 0.2], [0.1, 0.9, 0.8, 0.2], 0.5, 0.5)
        self.assertEqual(result["verdict"].tolist(), ["Selective", "Works but toxic",
                                                     "Toxic and doesn't work", "Does nothing"])

    def test_submission_rejects_invalid_sequences_scores_and_thresholds(self):
        with self.assertRaisesRegex(ValueError, "uppercase"):
            workflow.build_submission(pd.Series(["acd"]), [0.1], [0.2], 0.5, 0.5)
        with self.assertRaisesRegex(ValueError, "finite probability"):
            workflow.build_submission(pd.Series(["ACD"]), [np.nan], [0.2], 0.5, 0.5)
        with self.assertRaisesRegex(ValueError, "Threshold"):
            workflow.validate_threshold(float("nan"))


if __name__ == "__main__":
    unittest.main()
