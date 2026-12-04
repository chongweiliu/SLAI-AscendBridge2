import hashlib
import sqlite3
import tempfile
import unittest
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from scripts import gitcode_source_tree as tree

HEAD = "0" * 40
BLOB = "1" * 40
LINK = "2" * 40
GITLINK = "3" * 40


def entry(name, oid, mode="100644", kind="blob"):
    return {"name": name, "path": name, "sha": oid, "type": kind, "mode": mode}


def tree_id(*rows, algorithm="sha1"):
    # Fixture rows are in the expected Git serialization order.
    body = b"".join(f"{row['mode'].lstrip('0')} {row['name']}\0".encode() + bytes.fromhex(row["sha"]) for row in rows)
    return hashlib.new(algorithm, f"tree {len(body)}\0".encode() + body).hexdigest()


class FakeRepository:
    def __init__(self, head, root, objects):
        self.head = head
        self.root = root
        self.objects = objects
        self.requests = []

    def __call__(self, resource):
        self.requests.append(resource)
        path, _, query = resource.partition("?")
        if path == f"compare/{self.head}...{self.head}":
            commit = {"sha": self.head, "commit": {"tree": {"sha": self.root}}}
            return {"base_commit": commit, "merge_base_commit": commit, "truncated": False, "files": []}, {}
        oid = path.removeprefix("git/trees/")
        params = urllib.parse.parse_qs(query)
        page = int(params["page"][0])
        limit = int(params["per_page"][0])
        rows = self.objects[oid]
        page_rows = rows[(page - 1) * limit : page * limit]
        return {"tree": page_rows, "sha": oid}, {"Total_Count": str(len(rows)), "Total_Page": str((len(rows) + limit - 1) // limit)}


class GitCodeSourceTreeTests(unittest.TestCase):
    def test_pinned_tree_enumerates_hidden_blobs_symlinks_and_gitlinks(self):
        inner_rows = [entry(".gitattributes", BLOB), entry("read-link", LINK, "120000"), entry("vendor", GITLINK, "160000", "commit")]
        inner = tree_id(*inner_rows)
        pkg = entry("pkg", inner, "040000", "tree")
        same = entry("second-pkg", inner, "040000", "tree")
        normal = entry("pkg.txt", BLOB)
        root = tree_id(normal, pkg, same)
        api = FakeRepository(HEAD, root, {root: [pkg, same, normal], inner: inner_rows})
        submodules = []

        blobs = tree.list_source_blobs(api, HEAD, submodules=submodules)

        self.assertEqual(
            blobs,
            [
                ("pkg.txt", BLOB),
                ("pkg/.gitattributes", BLOB),
                ("pkg/read-link", LINK),
                ("second-pkg/.gitattributes", BLOB),
                ("second-pkg/read-link", LINK),
            ],
        )
        self.assertEqual(submodules, [("pkg/vendor", GITLINK), ("second-pkg/vendor", GITLINK)])
        self.assertEqual(sum(f"git/trees/{inner}?" in request for request in api.requests), 1)
        self.assertTrue(all(GITLINK not in request for request in api.requests))

    def test_pinned_tree_checks_all_pages(self):
        rows = [entry(f"file-{index:03}.cpp", BLOB) for index in range(103)]
        root = tree_id(*rows)
        api = FakeRepository(HEAD, root, {root: rows})

        self.assertEqual(len(tree.list_source_blobs(api, HEAD)), 103)
        self.assertEqual(api.requests[-1], f"git/trees/{root}?page=2&per_page=100")

        missing_page_api = FakeRepository(HEAD, root, {root: rows})

        def omit_entry(resource):
            payload, headers = missing_page_api(resource)
            if "page=2&" in resource:
                payload["tree"].pop()
            return payload, headers

        with self.assertRaisesRegex(RuntimeError, "incomplete page 2"):
            tree.list_source_blobs(omit_entry, HEAD)

    def test_claimed_page_totals_do_not_replace_tree_hash_proof(self):
        path = entry("expected.cc", BLOB)
        root = tree_id(path)
        api = FakeRepository(HEAD, root, {root: [entry("different.cc", BLOB)]})

        with self.assertRaisesRegex(RuntimeError, "reproduce tree hash"):
            tree.list_source_blobs(api, HEAD)

    def test_unproven_root_binding_is_rejected(self):
        path = entry("expected.cc", BLOB)
        root = tree_id(path)
        api = FakeRepository(HEAD, root, {root: [path]})

        def wrong_commit(resource):
            payload, headers = api(resource)
            payload["base_commit"]["sha"] = "4" * 40
            return payload, headers

        with self.assertRaisesRegex(RuntimeError, "not bound to the pinned commit"):
            tree.list_source_blobs(wrong_commit, HEAD)
        self.assertEqual(len(api.requests), 1)

    def test_duplicate_and_unsafe_paths_are_rejected(self):
        path = entry("expected.cc", BLOB)
        root = tree_id(path)
        for rows, error in (([path, path], "duplicate tree entry"), ([path | {"path": "../expected.cc"}], "unsafe")):
            with self.subTest(error=error):
                api = FakeRepository(HEAD, root, {root: rows})
                with self.assertRaisesRegex(RuntimeError, error):
                    tree.list_source_blobs(api, HEAD)

    def test_directory_with_inconsistent_page_total_is_rejected(self):
        rows = [entry(f"file-{index:03}.cpp", BLOB) for index in range(103)]
        root = tree_id(*rows)
        api = FakeRepository(HEAD, root, {root: rows})

        def change_total(resource):
            payload, headers = api(resource)
            if "page=2&" in resource:
                headers["Total_Count"] = "102"
            return payload, headers

        with self.assertRaisesRegex(RuntimeError, "page totals changed"):
            tree.list_source_blobs(change_total, HEAD)

    def test_empty_tree_and_sha256_object_ids_are_supported(self):
        head_sha256 = "0" * 64
        root = tree_id(algorithm="sha256")
        api = FakeRepository(head_sha256, root, {root: []})
        self.assertEqual(tree.list_source_blobs(api, head_sha256), [])
        with self.assertRaises(ValueError):
            tree.list_source_blobs(api, "master")


class SourceTreeCacheTests(unittest.TestCase):
    def test_cache_persists_and_same_pinned_head_uses_no_api(self):
        file = entry("operator.cpp", BLOB)
        root = tree_id(file)
        original = FakeRepository(HEAD, root, {root: [file]})
        reopened = FakeRepository(HEAD, root, {})

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "trees.sqlite"
            with tree.SourceTreeCache(cache_path) as cache:
                self.assertEqual(tree.list_source_blobs(original, HEAD, cache=cache), [("operator.cpp", BLOB)])
                self.assertEqual(cache.stats()["root_fetches"], 1)
                self.assertEqual(cache.stats()["tree_fetches"], 1)
            with tree.SourceTreeCache(cache_path) as cache:
                self.assertEqual(tree.list_source_blobs(reopened, HEAD, cache=cache), [("operator.cpp", BLOB)])
                self.assertEqual(cache.stats()["root_cache_hits"], 1)
                self.assertEqual(cache.stats()["tree_cache_hits"], 1)

        self.assertEqual(reopened.requests, [])

    def test_changed_head_loads_new_root_and_reuses_unchanged_subtree(self):
        unchanged = entry("unchanged.cpp", BLOB)
        child = tree_id(unchanged)
        directory = entry("src", child, "040000", "tree")
        original_file = entry("operator.cpp", BLOB)
        changed_file = entry("operator.cpp", LINK)
        added_file = entry("new.cpp", LINK)
        original_root = tree_id(original_file, directory)
        new_root = tree_id(added_file, changed_file, directory)
        new_head = "f" * 40
        original = FakeRepository(HEAD, original_root, {original_root: [original_file, directory], child: [unchanged]})
        updated = FakeRepository(new_head, new_root, {new_root: [directory, changed_file, added_file]})

        with tempfile.TemporaryDirectory() as directory_name:
            cache_path = Path(directory_name) / "trees.sqlite"
            with tree.SourceTreeCache(cache_path) as cache:
                tree.list_source_blobs(original, HEAD, cache=cache)
            with tree.SourceTreeCache(cache_path) as cache:
                picks = tree.list_source_blobs(updated, new_head, cache=cache)
                self.assertEqual(picks, [("new.cpp", LINK), ("operator.cpp", LINK), ("src/unchanged.cpp", BLOB)])
                self.assertEqual(cache.stats()["root_fetches"], 1)
                self.assertEqual(cache.stats()["tree_fetches"], 1)
                self.assertEqual(cache.stats()["tree_cache_hits"], 1)

        self.assertEqual(updated.requests, [f"compare/{new_head}...{new_head}?straight=true", f"git/trees/{new_root}?page=1&per_page=100"])

    def test_invalid_cached_binding_and_tree_are_rebuilt_from_api(self):
        file = entry("operator.cpp", BLOB)
        root = tree_id(file)
        original = FakeRepository(HEAD, root, {root: [file]})
        after_damage = FakeRepository(HEAD, root, {root: [file]})

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "trees.sqlite"
            with tree.SourceTreeCache(cache_path) as cache:
                tree.list_source_blobs(original, HEAD, cache=cache)
            with closing(sqlite3.connect(cache_path)) as db, db:
                db.execute("UPDATE source_tree_roots SET root = ? WHERE head = ?", ("a" * 40, HEAD))
                db.execute("UPDATE source_tree_objects SET entries = '[]' WHERE tree_id = ?", (root,))
            with tree.SourceTreeCache(cache_path) as cache:
                self.assertEqual(tree.list_source_blobs(after_damage, HEAD, cache=cache), [("operator.cpp", BLOB)])
                self.assertEqual(cache.stats()["root_cache_hits"], 0)
                self.assertEqual(cache.stats()["tree_cache_hits"], 0)
            with tree.SourceTreeCache(cache_path) as cache:
                self.assertEqual(tree.list_source_blobs(FakeRepository(HEAD, root, {}), HEAD, cache=cache), [("operator.cpp", BLOB)])

        self.assertEqual(after_damage.requests, [f"compare/{HEAD}...{HEAD}?straight=true", f"git/trees/{root}?page=1&per_page=100"])

    def test_single_sqlite_cache_can_be_shared_by_workers(self):
        file = entry("operator.cpp", BLOB)
        root = tree_id(file)
        results = []
        with tree.SourceTreeCache(None) as cache, ThreadPoolExecutor(max_workers=5) as executor:
            for head in [str(index) * 40 for index in range(8)]:
                api = FakeRepository(head, root, {root: [file]})
                results.append(executor.submit(tree.list_source_blobs, api, head, cache=cache))
            self.assertEqual([result.result() for result in results], [[("operator.cpp", BLOB)]] * 8)
            self.assertFalse(cache.stats()["persistent"])
            reopened = FakeRepository(HEAD, root, {})
            self.assertEqual(tree.list_source_blobs(reopened, HEAD, cache=cache), [("operator.cpp", BLOB)])
            self.assertEqual(reopened.requests, [])

    def test_invalid_cache_file_keeps_existing_file_and_uses_memory(self):
        file = entry("operator.cpp", BLOB)
        root = tree_id(file)
        api = FakeRepository(HEAD, root, {root: [file]})
        invalid_database = b"corrupt SQLite file"
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "trees.sqlite"
            cache_path.write_bytes(invalid_database)
            with self.assertWarnsRegex(RuntimeWarning, "Using a temporary cache"), tree.SourceTreeCache(cache_path) as cache:
                self.assertFalse(cache.stats()["persistent"])
                self.assertEqual(tree.list_source_blobs(api, HEAD, cache=cache), [("operator.cpp", BLOB)])
            self.assertEqual(cache_path.read_bytes(), invalid_database)


if __name__ == "__main__":
    unittest.main()
