import unittest

import pandas as pd

from src.features.layout_features import add_page_features


def block(block_id, text, ymin):
    return {"id": block_id, "text": text, "xmin": 0.1, "xmax": 0.3,
            "ymin": ymin, "ymax": ymin + 0.01}


class TestLayoutFeatures(unittest.TestCase):

    def test_title_between_two_lines(self):
        blocks = [
            block("a", "fin du premier article.", 0.10),
            block("t", "NOUVELLES DU JOUR", 0.12),
            block("b", "Le conseil s'est réuni", 0.14),
        ]
        pairs = pd.DataFrame({"id_A": ["a", "a"], "id_B": ["b", "t"]})

        result = add_page_features(pairs, blocks)

        self.assertEqual(result["title_between"].tolist(), [1, 0])
        self.assertEqual(result["endA_punct"].tolist(), [1, 1])


if __name__ == "__main__":
    unittest.main()
