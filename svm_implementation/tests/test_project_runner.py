from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import run_svm
import peptide_features


class ProjectRunnerTests(unittest.TestCase):
    def make_project(self, root):
        (root / "data" / "splits").mkdir(parents=True)
        (root / "data" / "initial").mkdir(parents=True)
        (root / "src").mkdir()
        (root / "src" / "__init__.py").write_text("")
        # Synthetic plumbing fixture, not an alternative biological extractor.
        (root / "src" / "features.py").write_text(
            "import pandas as pd\n"
            "def build_feature_matrix(sequences):\n"
            "    return pd.DataFrame({'length': [len(s) for s in sequences],\n"
            "                         'fixture_a': [s.count('A') for s in sequences],\n"
            "                         'fixture_c': [s.count('C') for s in sequences],\n"
            "                         'fixture_k': [s.count('K') for s in sequences]})\n")
        aa = "ACDEFGHIKLMNPQRSTVWY"
        seqs = ["ACD" + aa[i // 20] + aa[i % 20] for i in range(120)]
        for task in run_svm.TASKS:
            frame = pd.DataFrame({"sequence": seqs, "label": np.arange(120) % 2})
            frame.to_csv(root / "data" / "initial" / f"{task}_train.csv", index=False)
            train, valid = train_test_split(frame, test_size=.2, stratify=frame.label, random_state=42)
            train.to_csv(root / "data" / "splits" / f"{task}_train.csv", index=False)
            valid.to_csv(root / "data" / "splits" / f"{task}_val.csv", index=False)

    def test_preserves_team_split_and_original_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_project(root)
            result = run_svm.load_shared_split(root, "anticancer")
            original_train = pd.read_csv(root / "data" / "splits" / "anticancer_train.csv")
            self.assertEqual(result.loc[result.split.eq("train"), "sequence"].tolist(), original_train.sequence.tolist())
            self.assertEqual(result.split.value_counts().to_dict(), {"train": 96, "validation": 24})
            valid_path = root / "data" / "splits" / "anticancer_val.csv"
            valid = pd.read_csv(valid_path)
            valid.loc[0, "sequence"] = original_train.sequence.iloc[0]
            valid.to_csv(valid_path, index=False)
            with self.assertRaisesRegex(ValueError, "same sequence"):
                run_svm.load_shared_split(root, "anticancer")

    def test_split_only_feature_file_is_not_executed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "src" / "features.py").write_text(
                "def split_dataset(name):\n    pass\nraise RuntimeError('MUST NOT RUN')\n")
            with self.assertRaisesRegex(ValueError, "splitting code is not an extractor"):
                run_svm.load_feature_function(root, "src.features", "build_feature_matrix")

    def test_single_sequence_interface_and_nonfinite_rejection(self):
        frame = run_svm.extract(lambda s: {"test_length": len(s)}, pd.Series(["ACD", "KK"]), "single")
        self.assertEqual(frame.test_length.tolist(), [3, 2])
        with self.assertRaisesRegex(ValueError, "missing/infinite"):
            run_svm.extract(lambda seqs: pd.DataFrame({"bad": [np.nan] * len(seqs)}), pd.Series(["ACD"]), "matrix")

    def test_full_project_commands_and_extractor_change_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_project(root)
            command = [sys.executable, str(Path(run_svm.__file__)), "--root", str(root)]
            checked = subprocess.run(command + ["check-data"], check=True, text=True, capture_output=True)
            self.assertIn("96 training, 24 validation", checked.stdout)
            subprocess.run(command + ["train", "--cv-folds", "2", "--search-profile", "tuned",
                                      "--iterations", "4", "--tune-threshold", "--add-dipeptides"],
                           check=True, text=True, capture_output=True)
            before = {p: p.stat().st_mtime_ns for p in (root / "models").rglob('*') if p.is_file()}
            shown = subprocess.run(command + ["results", "--task", "anticancer"],
                                   check=True, text=True, capture_output=True)
            self.assertIn("ANTICANCER SVM: VALIDATION RESULTS", shown.stdout)
            self.assertNotIn("HEMOLYTIC SVM: VALIDATION RESULTS", shown.stdout)
            both = subprocess.run(command + ["results"], check=True, text=True, capture_output=True)
            self.assertIn("SVM VALIDATION COMPARISON", both.stdout)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in (root / "models").rglob('*') if p.is_file()})
            for task in run_svm.TASKS:
                import json
                report = json.loads((root / "models" / "svm" / task / f"{task}_report.json").read_text())
                self.assertIn("validation rows excluded", report["final_fit"])
                self.assertEqual(len(report["holdout_validation_ids"]), 24)
                self.assertEqual(report["search_profile"], "tuned")
                self.assertEqual(report["feature_count"], 404)
                self.assertIn("accuracy", report["training_metrics"])
                details = report["threshold_details"]
                self.assertGreaterEqual(details["training_oof_accuracy_at_selected"],
                                        details["training_oof_accuracy_at_0_5"])
            raw = pd.DataFrame({"id": ["001", "002", "003"], "sequence": ["ACDK", "NA", "KKRA"]})
            raw.to_csv(root / "final_test_sequences.csv", index=False)
            predict = command + ["predict", "--input", "final_test_sequences.csv"]
            subprocess.run(predict, check=True, text=True, capture_output=True)
            submitted = pd.read_csv(root / "submission_svm.csv", keep_default_na=False)
            self.assertEqual(submitted.sequence.tolist(), raw.sequence.tolist())
            self.assertEqual(list(submitted), run_svm.workflow.SUBMISSION_COLUMNS)
            feature_file = root / "src" / "features.py"
            feature_file.write_text(feature_file.read_text() + "\n# changed\n")
            failed = subprocess.run(predict, text=True, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("source changed", failed.stderr)

    def test_overlapping_dipeptides_and_short_sequences(self):
        features = peptide_features.dipeptide_features(["KKK", "AKAK", "A"])
        self.assertEqual(features.shape, (3, 400))
        self.assertEqual(features.loc[0, "svm_dpc_KK"], 1.0)
        self.assertAlmostEqual(features.loc[1, "svm_dpc_AK"], 2 / 3)
        self.assertAlmostEqual(features.loc[1, "svm_dpc_KA"], 1 / 3)
        np.testing.assert_allclose(features.sum(axis=1), [1., 1., 0.])
        repeated = peptide_features.add_dipeptide_features(features, ["KKK", "AKAK", "A"])
        pd.testing.assert_frame_equal(repeated, features)

    def test_feature_selection_retains_one_variable_feature(self):
        from sklearn.pipeline import make_pipeline
        from sklearn.feature_selection import VarianceThreshold
        pipeline = make_pipeline(VarianceThreshold(), peptide_features.NonemptySelectPercentile(percentile=50))
        result = pipeline.fit_transform([[0, 1], [0, 2], [0, 3], [0, 4]], [0, 0, 1, 1])
        self.assertEqual(result.shape, (4, 1))


if __name__ == "__main__":
    unittest.main()
