import unittest

from strings import count_vowels, reverse_words, slug


class StringTests(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(slug("Hello, World!"), "hello-world")
        self.assertEqual(slug("  A  B  "), "a-b")
        self.assertEqual(slug("C++ & Rust"), "c-rust")

    def test_reverse_words(self):
        self.assertEqual(reverse_words("one two three"), "three two one")
        self.assertEqual(reverse_words("  a   b  "), "b a")

    def test_count_vowels(self):
        self.assertEqual(count_vowels("AEIOU"), 5)
        self.assertEqual(count_vowels("xyz"), 0)
        self.assertEqual(count_vowels("Hello"), 2)


if __name__ == "__main__":
    unittest.main()
