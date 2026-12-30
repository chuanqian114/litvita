import unittest

from npc_tinygpt.corpus import book_url, strip_gutenberg


class CorpusTests(unittest.TestCase):
    def test_uniform_cleanup_for_crlf_text(self):
        text = "header\r\n*** START OF THE PROJECT GUTENBERG EBOOK DEMO ***\r\nBody\r\n*** END OF THE PROJECT GUTENBERG EBOOK DEMO ***\r\nfooter"
        self.assertEqual(strip_gutenberg(text), "Body")

    def test_this_project_marker_is_supported(self):
        text = "*** START OF THIS PROJECT GUTENBERG EBOOK DEMO ***\nBody\n*** END OF THIS PROJECT GUTENBERG EBOOK DEMO ***"
        self.assertEqual(strip_gutenberg(text), "Body")

    def test_missing_markers_are_explicit_errors(self):
        with self.assertRaises(ValueError):
            strip_gutenberg("no markers")
        self.assertEqual(book_url(16), "https://www.gutenberg.org/cache/epub/16/pg16.txt")


if __name__ == "__main__":
    unittest.main()
