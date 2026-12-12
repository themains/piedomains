"""Arguments that would run and return plausible rows are refused at the boundary.

Every case here once ran: a string classified letter by letter, a "202411" date read
as 2024-01-01, a parallelism of 0 replaced by the default, an empty dict replayed as
an empty result.
"""

import tempfile
import unittest

from piedomains import DataCollector, DomainClassifier
from piedomains.fetch import ArchiveFetcher, PlaywrightFetcher


class TestInputsAreAList(unittest.TestCase):
    def setUp(self):
        self.cache = tempfile.mkdtemp()

    def test_a_bare_string_is_refused(self):
        classifier = DomainClassifier(cache_dir=self.cache)
        for call in (
            classifier.classify,
            classifier.classify_by_text,
            classifier.classify_by_images,
            classifier.collect_content,
            DataCollector(cache_dir=self.cache).collect,
            DataCollector(cache_dir=self.cache).collect_batch,
        ):
            with self.subTest(call=call.__qualname__):
                with self.assertRaisesRegex(TypeError, r"\['abc'\]"):
                    call("abc")


class TestCounts(unittest.TestCase):
    def test_counts_below_one_are_refused(self):
        cache = tempfile.mkdtemp()
        for make in (
            lambda: DataCollector(cache_dir=cache).collect_batch(
                ["a.example"], batch_size=-1
            ),
            lambda: DataCollector(cache_dir=cache).collect_batch(
                ["a.example"], batch_size=0
            ),
            lambda: DomainClassifier(cache_dir=cache).collect_content(
                ["a.example"], batch_size=0
            ),
            lambda: DataCollector(cache_dir=cache, max_parallel=0),
            lambda: DataCollector(cache_dir=cache, max_parallel=-1),
            lambda: PlaywrightFetcher(max_parallel=0),
            lambda: ArchiveFetcher("20200101", max_parallel=0),
        ):
            with self.subTest(), self.assertRaisesRegex(ValueError, "at least 1"):
                make()

    def test_none_takes_the_setting(self):
        from piedomains.config import get_config

        self.assertEqual(PlaywrightFetcher().max_parallel, get_config().max_parallel)


class TestArchiveDates(unittest.TestCase):
    def test_malformed_dates_are_refused(self):
        cache = tempfile.mkdtemp()
        for bad in ("202411", "2024-11-01", "20241301", "19990101"):
            for make in (
                lambda d: DataCollector(cache_dir=cache, archive_date=d),
                lambda d: ArchiveFetcher(d),
            ):
                with self.subTest(date=bad), self.assertRaises(ValueError):
                    make(bad)

    def test_the_utc_date_is_today_even_where_it_is_still_yesterday(self):
        """The archive fallback dates lookups in UTC; 8pm in Los Angeles is
        tomorrow in UTC, and refusing that aborted the fallback."""
        from datetime import UTC, datetime, timedelta, timezone
        from unittest.mock import patch

        from piedomains import inputs

        utc_now = datetime(2026, 12, 12, 4, 0, tzinfo=UTC)
        local_now = utc_now.astimezone(timezone(timedelta(hours=-8)))

        class _Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return utc_now if tz is not None else local_now.replace(tzinfo=None)

        with patch.object(inputs, "datetime", _Clock):
            self.assertEqual(inputs.archive_date("20261212"), "20261212")
            with self.assertRaises(ValueError):
                inputs.archive_date("20261213")

    def test_a_negative_age_bound_is_refused(self):
        with self.assertRaises(ValueError):
            ArchiveFetcher("20200101", max_age_days=-1)


class TestReplay(unittest.TestCase):
    def test_something_that_is_not_a_collection_is_refused(self):
        classifier = DomainClassifier(cache_dir=tempfile.mkdtemp())
        for bad in ({}, {"domains": "x"}, []):
            with self.subTest(data=bad), self.assertRaisesRegex(ValueError, "domains"):
                classifier.classify_from_collection(bad)

    def test_an_empty_collection_is_an_empty_result(self):
        classifier = DomainClassifier(cache_dir=tempfile.mkdtemp())
        self.assertEqual(classifier.classify_from_collection({"domains": []}), [])


if __name__ == "__main__":
    unittest.main()
