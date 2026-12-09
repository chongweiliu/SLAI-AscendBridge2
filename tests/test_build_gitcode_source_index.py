import json
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from scripts import build_gitcode_source_index as builder
from scripts.gitcode_blob_scan import SOURCE_MATCHER_VERSION
from scripts.gitcode_index_pack import BlobRecord, TreeRecord, read_index_package


class BuildGitCodeSourceIndexTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.repo = self.workspace / "source"
        self.repo.mkdir()
        self.git("init", "-q", "--initial-branch=main")
        self.git("config", "user.name", "Source Index Test")
        self.git("config", "user.email", "source-index@example.invalid")
        self.git("remote", "add", "origin", "https://gitcode.com/Ascend/first.git")
        (self.repo / "kernels").mkdir()
        (self.repo / "kernels" / "implementation.py").write_bytes(b"scan_for_silhouette_reduction = 12\n")
        self.git("add", ".")
        self.git("commit", "-qm", "initial")
        self.head = self.git("rev-parse", "HEAD")
        self.root = self.git("rev-parse", "HEAD^{tree}")
        self.blob = self.git("rev-parse", "HEAD:kernels/implementation.py")
        self.snapshot = builder.Snapshot("https://gitcode.com/Ascend/first", self.head, self.repo)

    def git(self, *args, directory=None):
        return subprocess.check_output(["git", "-C", str(directory or self.repo), *args], text=True).strip()

    def test_package_uses_one_filter_for_shared_blob_in_regular_and_shallow_bare_repos(self):
        bare = self.workspace / "shallow"
        self.git("clone", "-q", "--bare", "--depth=1", self.repo.as_uri(), str(bare))
        self.assertEqual(self.git("rev-parse", "--is-shallow-repository", directory=bare), "true")
        self.git("remote", "set-url", "origin", "https://gitcode.com/cann/second", directory=bare)
        second = builder.Snapshot("https://gitcode.com/cann/second", self.head, bare)
        output = self.workspace / "package"

        digest = builder.build_source_index([self.snapshot, second], output)
        manifest, records = read_index_package(output, manifest_sha256=digest, matcher_version=SOURCE_MATCHER_VERSION)
        objects = list(records)

        self.assertEqual(manifest["repositories"], {snapshot.url: {"head": self.head, "root": self.root} for snapshot in (self.snapshot, second)})
        self.assertEqual([record.sha for record in objects if isinstance(record, BlobRecord)], [self.blob])
        self.assertEqual(sorted(record.sha for record in objects if isinstance(record, TreeRecord)), sorted([self.root, self.git("rev-parse", "HEAD:kernels")]))
        second_output = self.workspace / "reordered"
        self.assertEqual(builder.build_source_index([second, self.snapshot], second_output), digest)

    def test_large_verified_blob_can_be_omitted_without_losing_its_tree(self):
        output = self.workspace / "package"
        with patch.object(builder, "MAX_PUBLISHED_FILTER_BYTES", 8):
            digest = builder.build_source_index([self.snapshot], output)
        manifest, records = read_index_package(output, manifest_sha256=digest, matcher_version=SOURCE_MATCHER_VERSION)
        self.assertEqual(manifest["repositories"][self.snapshot.url]["root"], self.root)
        self.assertTrue(all(isinstance(record, TreeRecord) for record in records))

    def test_no_origin_is_allowed_and_snapshots_are_processed_before_advancing_iterator(self):
        self.git("config", "--unset-all", "remote.origin.url")
        renamed = self.workspace / "next-snapshot"
        new_url = "https://gitcode.com/cann/second"

        def snapshots():
            yield self.snapshot
            self.repo.rename(renamed)
            yield builder.Snapshot(new_url, self.head, renamed)

        output = self.workspace / "package"
        digest = builder.build_source_index(snapshots(), output)
        manifest, records = read_index_package(output, manifest_sha256=digest, matcher_version=SOURCE_MATCHER_VERSION)
        self.assertEqual(set(manifest["repositories"]), {self.snapshot.url, new_url})
        self.assertEqual(sum(isinstance(record, BlobRecord) for record in records), 1)

    def test_invalid_remote_config_does_not_echo_url_userinfo(self):
        self.git("config", "remote.origin.url", "https://fake-test-userinfo@gitcode.com/Ascend/first")
        output = self.workspace / "package"
        with self.assertRaisesRegex(ValueError, "origin does not match") as caught:
            builder.build_source_index([self.snapshot], output)
        self.assertNotIn("fake-test-userinfo", str(caught.exception))
        self.assertFalse(output.exists())

    def test_missing_partial_clone_blob_blocks_publication_offline(self):
        (self.repo / ".git" / "objects" / self.blob[:2] / self.blob[2:]).unlink()
        self.git("config", "remote.origin.promisor", "true")
        self.git("config", "remote.origin.partialclonefilter", "blob:none")
        output = self.workspace / "package"
        with self.assertRaisesRegex(RuntimeError, "missing or unexpected Git object"):
            builder.build_source_index([self.snapshot], output)
        self.assertFalse(output.exists())

    def test_blob_at_expected_object_path_must_match_its_hash(self):
        wrong = b"other body"
        loose_object = self.repo / ".git" / "objects" / self.blob[:2] / self.blob[2:]
        loose_object.unlink()
        loose_object.write_bytes(zlib.compress(f"blob {len(wrong)}\0".encode() + wrong))
        output = self.workspace / "package"
        with self.assertRaisesRegex(RuntimeError, "Git object hash or framing mismatch"):
            builder.build_source_index([self.snapshot], output)
        self.assertFalse(output.exists())

    def test_mismatched_origin_duplicate_and_abbreviated_commit_are_rejected(self):
        output = self.workspace / "package"
        wrong_origin = builder.Snapshot("https://gitcode.com/cann/wrong", self.head, self.repo)
        abbreviated = builder.Snapshot(self.snapshot.url, self.head[:8], self.repo)
        for snapshots, error in [
            ([wrong_origin], "snapshot origin does not match"),
            ([self.snapshot, self.snapshot], "duplicate repository snapshot"),
            ([abbreviated], "full lowercase commit"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                builder.build_source_index(snapshots, output)
            self.assertFalse(output.exists())

    def test_existing_output_is_preserved(self):
        output = self.workspace / "package"
        output.mkdir()
        manifest = output / "manifest.json"
        manifest.write_text(json.dumps({"existing": True}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "output directory already exists"):
            builder.build_source_index([self.snapshot], output)
        self.assertEqual(json.loads(manifest.read_text(encoding="utf-8")), {"existing": True})


if __name__ == "__main__":
    unittest.main()
