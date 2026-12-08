import unittest

from src.reconstruction.reconstruct_articles import reconstruct_articles


class TestReconstruction(unittest.TestCase):

    def setUp(self):
        self.blocks = [
            {
                "id": "line_1",
                "text": "Première partie",
                "article_id": "a1",
                "xmin": 0.1,
                "ymin": 0.1,
                "xmax": 0.3,
                "ymax": 0.12,
                "source": "page.xml"
            },
            {
                "id": "line_2",
                "text": "Suite du texte",
                "article_id": "a1",
                "xmin": 0.1,
                "ymin": 0.11,
                "xmax": 0.3,
                "ymax": 0.13,
                "source": "page.xml"
            },
            {
                "id": "line_3",
                "text": "Autre article",
                "article_id": "a2",
                "xmin": 0.6,
                "ymin": 0.5,
                "xmax": 0.8,
                "ymax": 0.6,
                "source": "page.xml"
            }
        ]

    def test_reconstruct_articles(self):
        labels = [0, 0, 1]

        articles = reconstruct_articles(self.blocks, labels)

        self.assertEqual(len(articles), 2)
        self.assertEqual(len(articles[0]["blocks"]), 2)
        self.assertIn("Première partie", articles[0]["text"])

    def test_reading_order_two_columns(self):
        blocks = [
            {"text": f"c{c}l{i}", "xmin": 0.3 * c, "xmax": 0.3 * c + 0.2,
             "ymin": 0.1 * i + 0.001 * c}
            for c in (1, 2) for i in (1, 2)
        ]
        blocks.append({"text": "titre", "xmin": 0.3, "xmax": 0.8, "ymin": 0.05})

        text = reconstruct_articles(blocks, [0] * 5)[0]["text"]

        self.assertEqual(text.split("\n"), ["titre", "c1l1", "c1l2", "c2l1", "c2l2"])

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            reconstruct_articles(self.blocks, [0, 1])


if __name__ == "__main__":
    unittest.main()
