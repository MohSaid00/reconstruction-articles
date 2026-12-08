import unittest

from src.ocr.engine import group_words
from src.ocr.metrics import error_rates, match_lines


class TestOCR(unittest.TestCase):

    def test_error_rates(self):
        cer, wer = error_rates([("Numéro 375", "Numére 375")])

        self.assertAlmostEqual(cer, 0.1)
        self.assertAlmostEqual(wer, 0.5)

    def test_group_words(self):
        data = {
            "text": ["monde", "Le", "|"], "conf": [90, 95, 80],
            "block_num": [1, 1, 2], "par_num": [1, 1, 1], "line_num": [1, 1, 1],
            "left": [60, 10, 200], "top": [5, 6, 5],
            "width": [50, 20, 2], "height": [12, 11, 40],
        }
        lines = group_words(data)

        self.assertEqual([line["text"] for line in lines], ["Le monde"])
        self.assertEqual(lines[0]["width"], 100)

    def test_match_lines(self):
        box = {"xmin": 0.1, "ymin": 0.1, "xmax": 0.3, "ymax": 0.12}
        far = {"xmin": 0.6, "ymin": 0.5, "xmax": 0.8, "ymax": 0.52}

        self.assertEqual(match_lines([box, far], [box]), [0, None])


if __name__ == "__main__":
    unittest.main()
