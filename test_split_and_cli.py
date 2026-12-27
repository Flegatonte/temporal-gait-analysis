import argparse
import json
import tempfile
import unittest
from pathlib import Path

from temporal_gait_analysis.cli import build_parser, parse_part_mode
from temporal_gait_analysis.tools.make_splits import run_make_splits
from temporal_gait_analysis.tools.split_validation import load_lt_split, validate_lt_split


def complete_manifest():
    return {
        "train": [f"{i:03d}/nm-01/000" for i in range(1, 75)],
        "test": [f"{i:03d}/nm-01/000" for i in range(75, 125)],
    }


class SplitTests(unittest.TestCase):
    def test_complete_identity_coverage(self):
        validate_lt_split(complete_manifest())

    def test_partial_identity_coverage_is_opt_in(self):
        manifest = complete_manifest()
        manifest["test"].pop()
        with self.assertRaisesRegex(ValueError, "49/50"):
            validate_lt_split(manifest)
        with self.assertWarnsRegex(UserWarning, "development only"):
            validate_lt_split(manifest, allow_partial=True)

    def test_misplaced_identity_rejected(self):
        manifest = complete_manifest()
        manifest["test"].append("001/nm-02/018")
        with self.assertRaisesRegex(ValueError, "Invalid test sequence"):
            validate_lt_split(manifest, allow_partial=True)

    def test_duplicate_sequence_rejected(self):
        manifest = complete_manifest()
        manifest["train"].append(manifest["train"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_lt_split(manifest)

    def test_generate_complete_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            out = Path(tmp) / "split.json"
            expected = complete_manifest()
            for paths in expected.values():
                for path in paths:
                    directory = root / path
                    directory.mkdir(parents=True)
                    (directory / "001.jpeg").touch()
            run_make_splits(argparse.Namespace(data_root=root, out=out))
            self.assertEqual(json.loads(out.read_text()), expected)

    def test_bundled_manifest_is_incomplete(self):
        path = Path(__file__).resolve().parents[1] / "data/casia_b_splits_lt.json"
        with self.assertRaisesRegex(ValueError, "30/50"):
            load_lt_split(path)
        with self.assertWarns(UserWarning):
            manifest = load_lt_split(path, allow_partial=True)
        self.assertEqual(len(manifest["train"]), 8107)
        self.assertEqual(len(manifest["test"]), 3226)


class CliTests(unittest.TestCase):
    def test_parse_part_modes(self):
        for value in (1, 2, 4, 8, 16):
            self.assertEqual(parse_part_mode(str(value)), value)
        self.assertEqual(parse_part_mode("corpse"), "corpse")
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_part_mode("3")

    def test_train_and_test_body_regions(self):
        parser = build_parser()
        common = ["--data-root", "dataset", "--split-json", "split.json"]
        train = parser.parse_args(["train", *common, "--part-mode", "corpse"])
        test = parser.parse_args(["test", *common, "--ckpt", "model.pt",
                                  "--part-mode-override", "corpse", "--allow-partial"])
        self.assertEqual(train.part_mode, "corpse")
        self.assertEqual(test.part_mode_override, "corpse")
        self.assertFalse(train.allow_partial)
        self.assertTrue(test.allow_partial)


if __name__ == "__main__":
    unittest.main()
