"""The exported classifiers read the files the collector saved.

Called directly with a relative cache directory, ImageClassifier joined that
directory twice and reported a screenshot missing that was there; with an archive
date, both classifiers read the live page instead of the dated capture.
"""

import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from piedomains.classify.image import ImageClassifier
from piedomains.classify.text import TextClassifier


class TestTheSavedFileIsTheOneRead(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stack = contextlib.chdir(tmp.name)
        stack.__enter__()
        self.addCleanup(stack.__exit__, None, None, None)
        os.makedirs("cache/html")
        os.makedirs("cache/images")
        for stem, color in (
            ("paper.example", "red"),
            ("paper.example@20100101", "blue"),
        ):
            Image.new("RGB", (8, 8), color).save(f"cache/images/{stem}.png")
            words = f"{color} words " * 60
            Path(f"cache/html/{stem}.html").write_text(
                f"<html><body><p>{words}</p></body></html>"
            )

    def _image_read(self, **kwargs):
        seen = []

        def look(img):
            seen.append(img.getpixel((0, 0)))
            raise RuntimeError("no model in this test")

        with (
            patch.object(ImageClassifier, "load_models"),
            patch("piedomains.classify.image.resize_for_model", look),
        ):
            ImageClassifier(cache_dir="cache", **kwargs).classify(["paper.example"])
        return seen

    def _text_read(self, **kwargs):
        seen = []

        def score(_self, _result, _domain, text, _countable):
            seen.append(text.split()[0])

        with (
            patch.object(TextClassifier, "load_models"),
            patch.object(TextClassifier, "_score_or_refuse", score),
        ):
            TextClassifier(cache_dir="cache", **kwargs).classify(["paper.example"])
        return seen

    def test_a_relative_cache_directory_is_joined_once(self):
        self.assertEqual(self._image_read(), [(255, 0, 0)])

    def test_an_archive_date_reads_the_dated_capture(self):
        self.assertEqual(self._image_read(archive_date="20100101"), [(0, 0, 255)])
        self.assertEqual(self._text_read(archive_date="20100101"), ["blue"])

    def test_no_date_reads_the_live_page(self):
        self.assertEqual(self._text_read(), ["red"])


if __name__ == "__main__":
    unittest.main()
