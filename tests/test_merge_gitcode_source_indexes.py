import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.gitcode_blob_scan import SOURCE_MATCHER_VERSION, build_published_filter
from scripts.gitcode_index_pack import BlobRecord, TreeRecord, read_index_package, write_index_package
from scripts.merge_gitcode_source_indexes import merge_source_indexes


def git_sha(kind, body):
    return hashlib.sha1(f"{kind} {len(body)}\0".encode() + body, usedforsecurity=False).hexdigest()


class MergeGitCodeSourceIndexesTests(unittest.TestCase):
    def test_cross_repository_deduplication_and_exact_roster(self):
        raw = b"void example_op() {}\n"
        blob = git_sha("blob", raw)
        body = b"100644 kernel.cpp\0" + bytes.fromhex(blob)
        tree = git_sha("tree", body)
        pins = {"https://gitcode.com/Ascend/example": "a" * 40, "https://gitcode.com/cann/example": "b" * 40}
        with TemporaryDirectory() as directory:
            base = Path(directory)
            inputs = base / "repositories"
            inventory = base / "inventory.json"
            inventory.write_text(json.dumps({"repositories": [{"repository": url, "default_branch": "main", "head_revision": head} for url, head in pins.items()]}), encoding="utf-8")
            for url, head in pins.items():
                owner, name = url.split("/")[-2:]
                package = inputs / owner / name
                pin = write_index_package(
                    package,
                    matcher_version=SOURCE_MATCHER_VERSION,
                    repositories={url: (head, tree)},
                    blobs=[BlobRecord(blob, *build_published_filter(raw))],
                    trees=[TreeRecord(tree, body)],
                )
                (package / "manifest.sha256").write_text(pin + "\n", encoding="ascii")

            output = base / "full"
            stats = merge_source_indexes(inventory, inputs, output, prefix_chars=1)
            self.assertEqual(stats["repositories_verified"], 2)
            self.assertEqual(stats["tracked_blob_references"], 2)
            self.assertEqual(stats["unique_tracked_blob_objects"], 1)
            self.assertEqual(stats["unique_tree_records"], 1)
            manifest, records = read_index_package(output, manifest_sha256=stats["manifest_sha256"], matcher_version=SOURCE_MATCHER_VERSION)
            self.assertEqual({url: binding["head"] for url, binding in manifest["repositories"].items()}, pins)
            self.assertEqual(len(list(records)), 2)

            (inputs / "cann/example/manifest.sha256").unlink()
            with self.assertRaisesRegex(ValueError, "could not verify https://gitcode.com/cann/example"):
                merge_source_indexes(inventory, inputs, base / "incomplete", prefix_chars=1)
            self.assertFalse((base / "incomplete").exists())


if __name__ == "__main__":
    unittest.main()
