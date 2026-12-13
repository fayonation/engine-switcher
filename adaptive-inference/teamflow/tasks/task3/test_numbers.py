import unittest

from numbers import mean, median, mode


class NumberTests(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)
        self.assertEqual(mean([]), 0.0)

    def test_median(self):
        self.assertEqual(median([3, 1, 2]), 2)
        self.assertEqual(median([4, 2, 1, 3]), 2.5)
        self.assertEqual(median([]), 0.0)

    def test_mode(self):
        self.assertEqual(mode([1, 2, 2, 3]), 2)
        self.assertEqual(mode([4, 4, 2, 2]), 2)  # tie -> smallest
        self.assertIsNone(mode([]))


if __name__ == "__main__":
    unittest.main()
