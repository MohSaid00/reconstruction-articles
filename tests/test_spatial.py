import unittest

import numpy as np

from src.clustering.spatial import distance_matrix, agglomerative_tree, cut_tree


class TestSpatial(unittest.TestCase):

    def test_two_columns_are_separated(self):
        blocks = [
            {"xmin": x, "xmax": x + 0.2, "ymin": y, "ymax": y + 0.01}
            for x in (0.1, 0.5) for y in (0.10, 0.115, 0.13)
        ]
        embeddings = np.tile([1.0, 0.0], (6, 1))
        distance = distance_matrix(blocks, embeddings, 5, 0.0)

        labels = cut_tree(agglomerative_tree(distance, "single"), 0.05)

        self.assertEqual(len(set(labels[:3])), 1)
        self.assertNotEqual(labels[0], labels[3])


if __name__ == "__main__":
    unittest.main()
