import json
import tempfile
import unittest
from pathlib import Path

from src.export.export_txt import export_txt
from src.export.export_json import export_json


class TestExports(unittest.TestCase):

    def setUp(self):
        self.articles = {
            0: {
                "cluster_id": 0,
                "text": "Premier article de test.",
                "blocks": [
                    {"text": "Premier article de test."}
                ]
            }
        }

    def test_export_txt(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            files = export_txt(self.articles, temp_dir)

            self.assertEqual(len(files), 1)
            self.assertTrue(files[0].exists())
            self.assertEqual(
                files[0].read_text(encoding="utf-8"),
                "Premier article de test."
            )

    def test_export_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "articles.json"

            export_json(self.articles, path)

            self.assertTrue(path.exists())

            with path.open(encoding="utf-8") as file:
                data = json.load(file)

            self.assertEqual(
                data["0"]["text"],
                "Premier article de test."
            )


if __name__ == "__main__":
    unittest.main()
