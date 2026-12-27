import importlib.util
import tempfile
import unittest
from pathlib import Path


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_RUNTIME = HAS_TORCH and all(importlib.util.find_spec(name) is not None
                                for name in ("cv2", "numpy", "tqdm"))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class SamplerTests(unittest.TestCase):
    def test_balanced_batches(self):
        from temporal_gait_analysis.datasets.sampler import TripletSampler

        class Dataset:
            labels = [i for i in range(4) for _ in range(6)]
            def __len__(self):
                return len(self.labels)

        dataset = Dataset()
        sampler = TripletSampler(dataset, p_interval=2, k_samples=3)
        indices = list(sampler)
        self.assertEqual(len(indices), len(sampler))
        for start in range(0, len(indices), 6):
            labels = [dataset.labels[i] for i in indices[start:start + 6]]
            self.assertEqual(sorted(labels.count(label) for label in set(labels)), [3, 3])
        with self.assertRaises(ValueError):
            TripletSampler(dataset, p_interval=5, k_samples=2)
        with self.assertRaises(ValueError):
            TripletSampler(dataset, p_interval=2, k_samples=7)


@unittest.skipUnless(HAS_RUNTIME, "PyTorch, OpenCV, NumPy and tqdm are required")
class RuntimeTests(unittest.TestCase):
    def test_short_sequence_is_encoded(self):
        import torch
        from temporal_gait_analysis.evaluation.test import extract_features

        class Model(torch.nn.Module):
            def forward(self, clip):
                if clip.shape != (1, 1, 30, 2, 2):
                    raise AssertionError(f"Unexpected clip shape: {clip.shape}")
                return torch.tensor([[3., 4.]], device=clip.device)

        loader = [(torch.ones(1, 1, 4, 2, 2), torch.tensor([0]),
                   {"type": ["nm-01"], "view": ["000"]})]
        feats, labels, views, types = extract_features(
            Model(), loader, torch.device("cpu"), "full_seq")
        torch.testing.assert_close(feats, torch.tensor([[0.6, 0.8]]))
        self.assertEqual(labels.tolist(), [0])
        self.assertEqual(views.tolist(), ["000"])
        self.assertEqual(types.tolist(), ["nm-01"])

    def test_missing_and_invalid_images_raise(self):
        import json
        from temporal_gait_analysis.datasets.casia_b import CasiaBDataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "split.json"
            path = "001/nm-01/000"
            manifest.write_text(json.dumps({"train": [path]}))
            dataset = CasiaBDataset(root, manifest)
            with self.assertRaises(FileNotFoundError):
                dataset[0]
            directory = root / path
            directory.mkdir(parents=True)
            (directory / "bad.jpeg").touch()
            with self.assertRaises(ValueError):
                dataset[0]


if __name__ == "__main__":
    unittest.main()
