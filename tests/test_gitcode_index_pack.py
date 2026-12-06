import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts import gitcode_index_pack as pack

VERSION = "test-matcher-1"
A = "a" * 40
B = "a" * 39 + "b"
C = "b" * 64
HEAD = "d" * 40
URL = "https://gitcode.com/cann/example"


def git_tree(*entries, algorithm="sha1"):
    body = b"".join(f"{mode} {name}\0".encode() + bytes.fromhex(sha) for mode, name, sha in entries)
    sha = hashlib.new(algorithm, f"tree {len(body)}\0".encode() + body).hexdigest()
    return pack.TreeRecord(sha, body)


ROOT = git_tree(("100644", "source.py", A))
EXAMPLE_BLOBS = [
    pack.BlobRecord(A, 7, b"\x01\x00\x00", 0),
    pack.BlobRecord(B, 2**32 - 1, b"\xff", 2**1024),
    pack.BlobRecord(C, 23, b"", 3),
]


def example(directory, *, blobs=EXAMPLE_BLOBS, trees=(ROOT,)):
    return pack.write_index_package(directory, matcher_version=VERSION, repositories={URL: (HEAD, ROOT.sha)}, blobs=iter(blobs), trees=iter(trees))


def rewrite_shard(directory, kind, replacement, records=None):
    manifest_path = directory / pack.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_bytes())
    item = next(shard for shard in manifest["shards"] if shard["kind"] == kind)
    shard_path = directory / item["name"]
    data = gzip.compress(replacement, mtime=0)
    shard_path.write_bytes(data)
    item.update(sha256=hashlib.sha256(data).hexdigest(), size=len(data), uncompressed_size=len(replacement))
    if records is not None:
        item["records"] = records
    payload = json.dumps(manifest).encode()
    manifest_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


class GitCodeIndexPackTests(unittest.TestCase):
    def test_deterministic_round_trip_and_portable_git_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "first", Path(directory) / "second"
            self.assertEqual(pin := example(first), example(second))
            self.assertEqual({path.name: path.read_bytes() for path in first.iterdir()}, {path.name: path.read_bytes() for path in second.iterdir()})
            manifest, records = pack.read_index_package(first, manifest_sha256=pin, matcher_version=VERSION)
            self.assertEqual(manifest["repositories"], {URL: {"head": HEAD, "root": ROOT.sha}})
            self.assertEqual(list(records), [*EXAMPLE_BLOBS, ROOT])
            self.assertEqual({shard["name"] for shard in manifest["shards"]}, {"blob-a.bin.gz", "blob-b.bin.gz", f"tree-{ROOT.sha[0]}.bin.gz"})

    def test_large_uncompressed_record_and_sha256_tree(self):
        record = pack.BlobRecord(C, 1, b"z" * pack.MAX_BITMAP_BYTES, 1)
        tree = git_tree(("100644", "source.py", C), algorithm="sha256")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "package"
            pin = pack.write_index_package(path, matcher_version=VERSION, repositories={URL: ("d" * 64, tree.sha)}, blobs=[record], trees=[tree], prefix_chars=2)
            _, records = pack.read_index_package(path, manifest_sha256=pin, matcher_version=VERSION)
            self.assertEqual(list(records), [record, tree])

    def test_bad_manifest_pin_matcher_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "package"
            pin = example(path)
            with self.assertRaisesRegex(pack.IndexPackError, "SHA-256 differs"):
                pack.read_index_package(path, manifest_sha256="0" * 64, matcher_version=VERSION)
            with self.assertRaisesRegex(pack.IndexPackError, "matcher version"):
                pack.read_index_package(path, manifest_sha256=pin, matcher_version="other")
            manifest_path = path / pack.MANIFEST_NAME
            duplicate = b'{"format_version":2,' + manifest_path.read_bytes()[1:]
            manifest_path.write_bytes(duplicate)
            with self.assertRaisesRegex(pack.IndexPackError, "duplicate manifest key"):
                pack.read_index_package(path, manifest_sha256=hashlib.sha256(duplicate).hexdigest(), matcher_version=VERSION)

    def test_first_record_waits_until_entire_shard_digest_is_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "package"
            pin = example(path)
            _, records = pack.read_index_package(path, manifest_sha256=pin, matcher_version=VERSION)
            shard = path / "blob-a.bin.gz"
            data = bytearray(shard.read_bytes())
            data[4] ^= 1  # Change only the gzip timestamp so decoding still succeeds.
            shard.write_bytes(data)
            with self.assertRaisesRegex(pack.IndexPackError, "SHA-256 differs"):
                next(records)

    def test_iterator_reads_the_authenticated_copy_if_file_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "package"
            pin = example(path)
            manifest, records = pack.read_index_package(path, manifest_sha256=pin, matcher_version=VERSION)
            manifest["shards"][0]["sha256"] = "0" * 64
            self.assertEqual(next(records), EXAMPLE_BLOBS[0])
            (path / "blob-a.bin.gz").write_bytes(b"untrusted replacement")
            self.assertEqual(list(records), [*EXAMPLE_BLOBS[1:], ROOT])

    def test_duplicate_or_physically_truncated_record_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "package"
            example(path)
            header = pack._MAGIC + b"B"
            encoded = b"".join(pack._encode_record(EXAMPLE_BLOBS[0]))
            pin = rewrite_shard(path, "B", header + encoded + encoded, records=2)
            _, records = pack.read_index_package(path, manifest_sha256=pin, matcher_version=VERSION)
            with self.assertRaisesRegex(pack.IndexPackError, "duplicate, unordered"):
                list(records)

            pin = rewrite_shard(path, "B", header + encoded[:-1], records=1)
            _, records = pack.read_index_package(path, manifest_sha256=pin, matcher_version=VERSION)
            with self.assertRaisesRegex(pack.IndexPackError, "remaining bytes"):
                list(records)

    def test_shard_with_appended_gzip_member_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "package"
            example(path)
            file = path / pack.MANIFEST_NAME
            manifest = json.loads(file.read_bytes())
            first = manifest["shards"][0]
            shard = path / first["name"]
            appended = shard.read_bytes() + gzip.compress(b"", mtime=0)
            shard.write_bytes(appended)
            first.update(size=len(appended), sha256=hashlib.sha256(appended).hexdigest())
            data = json.dumps(manifest).encode()
            file.write_bytes(data)
            _, records = pack.read_index_package(path, manifest_sha256=hashlib.sha256(data).hexdigest(), matcher_version=VERSION)
            with self.assertRaisesRegex(pack.IndexPackError, "multiple gzip members"):
                next(records)

    def test_failed_export_does_not_publish_partial_files(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            path = parent / "package"
            for records, trees, error in (
                ([EXAMPLE_BLOBS[0]] * 2, (ROOT,), "unique and ordered"),
                (EXAMPLE_BLOBS, (), "root is missing"),
                (EXAMPLE_BLOBS, (pack.TreeRecord(ROOT.sha, ROOT.body + b"bad"),), "object ID"),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(pack.IndexPackError, error):
                    example(path, blobs=records, trees=trees)
                self.assertFalse(path.exists())
                self.assertEqual(list(parent.iterdir()), [])
            path.mkdir()
            with self.assertRaises(FileExistsError):
                example(path)


if __name__ == "__main__":
    unittest.main()
