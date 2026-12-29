import tempfile
import unittest
from pathlib import Path

import app


def make(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


class ScanFolderTest(unittest.TestCase):
    def test_subfolder_is_one_specimen(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make(root, "A_a/1.jpg", "A_a/2.png", "A_a/ant3/side.jpg", "A_a/ant3/head.jpg")
            make(root, "B_b/1.jpg", "B_b/2.jpg", "B_b/3.webp", "B_b/notes.txt")
            rows = app.scan_folder(root)
            self.assertEqual(len(rows), 7)
            self.assertEqual({r["species"] for r in rows}, {"A a", "B b"})
            self.assertEqual(sum(r["specimen_id"] == "A_a/ant3" for r in rows), 2)

    def test_too_few_specimens_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make(root, "A/1.jpg", "A/2.jpg", "B/1.jpg", "B/2.jpg", "B/3.jpg")
            with self.assertRaises(ValueError):
                app.scan_folder(root)

    def test_run_names_cannot_leave_runs_folder(self):
        for bad in ("", "..", "../x", "a/b", "a\\b"):
            with self.assertRaises(ValueError):
                app.run_dir(bad)


if __name__ == "__main__":
    unittest.main()
