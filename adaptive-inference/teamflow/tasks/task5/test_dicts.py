import unittest

from dicts import count, invert, merge


class DictTests(unittest.TestCase):
    def test_merge(self):
        left = {"a": 1}
        right = {"b": 2, "a": 3}
        self.assertEqual(merge(left, right), {"a": 3, "b": 2})
        self.assertEqual(left, {"a": 1})  # must not mutate
        self.assertEqual(right, {"b": 2, "a": 3})

    def test_invert(self):
        self.assertEqual(invert({"a": 1, "b": 2}), {1: "a", 2: "b"})
        self.assertEqual(invert({}), {})

    def test_count(self):
        self.assertEqual(count(["a", "b", "a"]), {"a": 2, "b": 1})
        self.assertEqual(count([]), {})


if __name__ == "__main__":
    unittest.main()
