import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import pin_gitcode_source_inventory as pin


class PinnedInventoryTests(unittest.TestCase):
    def test_resume_preserves_pinned_heads_and_fills_only_missing_ones(self):
        original = "1" * 40
        fresh = "2" * 40
        inventory = {
            "schema_version": 1,
            "repositories": [
                {"repository": "https://gitcode.com/Ascend/first", "default_branch": "master", "head_revision": original},
                {"repository": "https://gitcode.com/cann/second", "default_branch": "master", "head_revision": None, "error": "unavailable"},
            ],
        }
        with TemporaryDirectory() as workspace:
            path = Path(workspace) / "inventory.json"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            output = CompletedProcess([], 0, stdout=f"ref: refs/heads/main\tHEAD\n{fresh}\tHEAD\n")
            with patch.object(pin.subprocess, "run", return_value=output) as git:
                actual = pin.pin_inventory(path, workers=1, timeout=1, resume=True)
            self.assertEqual(git.call_count, 1)
            self.assertEqual(actual["repositories_pinned"], 2)
            self.assertEqual(actual["repositories"][0]["head_revision"], original)
            self.assertEqual(actual["repositories"][1]["head_revision"], fresh)
            self.assertEqual(actual["repositories"][1]["default_branch"], "main")
            self.assertEqual(actual["errors"], [])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), actual)

    def test_ref_parser_requires_a_single_default_branch_and_commit(self):
        self.assertIsNone(pin._git_head(f"{'a' * 40}\tHEAD\n"))
        self.assertIsNone(pin._git_head(f"ref: refs/heads/main\tHEAD\n{'a' * 40}\tHEAD\n{'b' * 40}\tHEAD\n"))


if __name__ == "__main__":
    unittest.main()
