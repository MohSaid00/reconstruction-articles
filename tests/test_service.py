import unittest

from src.service import article_at, crop_article, draw_page, search_articles


class TestService(unittest.TestCase):

    def test_search_ranks_closest_first(self):
        found = search_articles([1, 0], [[0, 1], [1, 0], [1, 1]], top_k=2)

        self.assertEqual([index for index, _ in found], [1, 2])

    def test_draw_page_keeps_ratio(self):
        page = {"page_width": 500, "page_height": 1000}
        articles = [{"blocks": [
            {"xmin": 0.1, "ymin": 0.1, "xmax": 0.5, "ymax": 0.2}
        ]}]

        image = draw_page(page, articles, height=200)

        self.assertEqual(image.size, (100, 200))
        self.assertNotEqual(image.getpixel((30, 30)), (255, 255, 255))

    def test_click_and_crop(self):
        articles = [
            {"blocks": [{"xmin": 0.0, "ymin": 0.0, "xmax": 0.4, "ymax": 0.4}]},
            {"blocks": [{"xmin": 0.6, "ymin": 0.6, "xmax": 0.9, "ymax": 0.9}]},
        ]
        scan = draw_page({"page_width": 100, "page_height": 100}, [], height=100)

        self.assertEqual(article_at(articles, 0.7, 0.7), 1)
        self.assertEqual(crop_article(scan, articles[1]).size, (46, 46))


if __name__ == "__main__":
    unittest.main()
