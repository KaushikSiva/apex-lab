import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np

from race_tools.verify_dataset import digest, extract_verified, verify


def fixture(root):
    """Small artificial arrays for validator tests; never training/racing data."""
    (root / "shards").mkdir(parents=True)
    rows = []
    for index, track in enumerate(("Spielberg", "Spa", "Zandvoort")):
        path = root / "shards" / f"{track}.npz"
        np.savez_compressed(path, frames=np.full((2, 240, 320, 3), index, dtype=np.uint8),
                            speeds=np.ones(2, dtype=np.float32), actions=np.zeros((2, 2), dtype=np.float32),
                            episode_ids=np.array([1, 1]), ticks=np.array([0, 1]), renderer="godot", map=track)
        rows.append({"path": path.name, "map": track, "sha256": digest(path), "frames": 2})
    manifest = {"renderer": "godot", "shards": rows,
                "split": {"train": {"shards": [r["path"] for r in rows[:2]]},
                          "test": {"shards": [rows[2]["path"]]}}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def zip_dataset(root, destination, prefix=""):
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in root.rglob("*"):
            if path.is_file():
                archive.write(path, prefix + str(path.relative_to(root)))


class DatasetTests(unittest.TestCase):
    def test_verified_manifest_tracks_and_temporal_headers(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root)
            report = verify(root)
            self.assertEqual(report["frames"], 6)
            self.assertEqual(report["tracks"]["test"], ["Zandvoort"])
            self.assertTrue(all(row["has_temporal_indices"] for row in report["shards"]))
            self.assertFalse(report["geometry_verified"])

    def test_modified_shard_and_split_leakage_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = fixture(root)
            manifest["shards"][2]["map"] = "Spielberg"
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "both train and test"):
                verify(root)
            manifest["shards"][2]["map"] = "Zandvoort"
            (root / "manifest.json").write_text(json.dumps(manifest))
            with (root / "shards" / "Spa.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify(root)

    def test_extracts_flat_and_nested_archives_only_after_verification(self):
        for prefix in ("", "download/"):
            with self.subTest(prefix=prefix), TemporaryDirectory() as temporary:
                root = Path(temporary)
                fixture(root / "input")
                archive = root / "dataset.zip"
                zip_dataset(root / "input", archive, prefix)
                report = extract_verified(archive, digest(archive), root / "output")
                self.assertTrue((root / "output/manifest.json").is_file())
                self.assertTrue(report["matches_supplied_garage_hash"])

    def test_wrong_zip_digest_does_not_create_output(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root / "input")
            archive = root / "dataset.zip"
            zip_dataset(root / "input", archive)
            with self.assertRaisesRegex(ValueError, "does not match"):
                extract_verified(archive, "0" * 64, root / "output")
            self.assertFalse((root / "output").exists())

    def test_path_traversal_rejected_before_publication(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "dataset.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("../escaped.txt", "bad")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                extract_verified(archive, digest(archive), root / "output")
            self.assertFalse((root / "output").exists())
            self.assertFalse((root / "escaped.txt").exists())

    def test_legacy_renderer_and_invalid_array_shape_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = fixture(root)
            manifest["renderer"] = "numpy"
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Godot"):
                verify(root)
            manifest["renderer"] = "godot"
            path = root / "shards" / "Spielberg.npz"
            np.savez_compressed(path, frames=np.zeros((1, 64, 96, 3), np.uint8),
                                speeds=np.ones(1), actions=np.zeros((1, 2)))
            manifest["shards"][0]["sha256"] = digest(path)
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "240"):
                verify(root)


if __name__ == "__main__":
    unittest.main()
