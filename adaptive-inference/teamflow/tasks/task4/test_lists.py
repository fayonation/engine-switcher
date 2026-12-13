import unittest

from lists import chunk, flatten, unique


class ListTests(unittest.TestCase):
    def test_unique(self):
        self.assertEqual(unique([3, 1, 3, 2]), [1, 2, 3])
        self.assertEqual(unique([]), [])

    def test_chunk(self):
        self.assertEqual(chunk([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]])
        self.assertEqual(chunk([], 2), [])
        with self.assertRaises(ValueError):
            chunk([1], 0)

    def test_flatten(self):
        self.assertEqual(flatten([[1, 2], [3], []]), [1, 2, 3])
        self.assertEqual(flatten([]), [])


if __name__ == "__main__":
    unittest.main()
