#!/usr/bin/env python

"""Tests for resolving the text model and its sidecar files.

The sidecar tests exist because of a real bug: `labels.json` and
`calibration.json` were read with a bare ``Path(source) / filename`` check,
which is correct for a local directory and silently wrong for a Hub repo id.
The model loaded, logged success, and ran with temperature 1.0 -- so the
calibration this release is largely about did nothing at all. The failure was
invisible because every other signal said the model was fine.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from piedomains.classify.checkpoints import read_labels, read_sidecar, read_temperature
from piedomains.classify.image import (
    DEFAULT_IMAGE_MODEL,
    DEFAULT_IMAGE_REVISION,
    resolve_image_model,
)
from piedomains.classify.text import (
    DEFAULT_TEXT_MODEL,
    DEFAULT_TEXT_REVISION,
    resolve_text_model,
)


class TestModelResolution(unittest.TestCase):
    """Which checkpoint, at which revision, gets loaded."""

    def setUp(self):
        from piedomains.config import configure

        self.addCleanup(
            configure,
            text_model="",
            image_model="",
            text_revision="",
            image_revision="",
        )

    def test_defaults_to_the_pinned_published_model(self):
        self.assertEqual(
            resolve_text_model(), (DEFAULT_TEXT_MODEL, DEFAULT_TEXT_REVISION)
        )
        self.assertEqual(
            resolve_image_model(), (DEFAULT_IMAGE_MODEL, DEFAULT_IMAGE_REVISION)
        )

    def test_any_published_revision_can_be_asked_for(self):
        from piedomains.config import configure

        configure(text_revision="v2", image_revision="main")
        self.assertEqual(resolve_text_model(), (DEFAULT_TEXT_MODEL, "v2"))
        self.assertEqual(resolve_image_model(), (DEFAULT_IMAGE_MODEL, "main"))

    def test_the_revision_reaches_the_hub(self):
        from piedomains.classify.text import TextClassifier
        from piedomains.config import configure

        configure(text_revision="v2")
        with (
            patch("transformers.AutoTokenizer.from_pretrained") as load,
            self.assertRaises(RuntimeError),
        ):
            load.side_effect = OSError("offline")
            TextClassifier().load_models()
        load.assert_called_once_with(DEFAULT_TEXT_MODEL, revision="v2")

    def test_the_setting_wins(self):
        """A freshly trained model has to be loadable before it is published."""
        from piedomains.config import configure

        configure(text_model="models/text-v3", image_model="models/image-v2")
        self.assertEqual(resolve_text_model(), ("models/text-v3", None))
        self.assertEqual(resolve_image_model(), ("models/image-v2", None))
        configure(image_model="someone/else", image_revision="abc123")
        self.assertEqual(resolve_image_model(), ("someone/else", "abc123"))

    def test_the_environment_variable_reaches_the_setting(self):
        from piedomains.config import Config

        with patch.dict("os.environ", {"PIEDOMAINS_TEXT_MODEL": "models/text-v3"}):
            self.assertEqual(Config().text_model, "models/text-v3")

    def test_a_later_setting_beats_the_environment(self):
        """configure() used to lose to a model variable already in the environment."""
        from piedomains.config import configure

        with patch.dict("os.environ", {"PIEDOMAINS_TEXT_MODEL": "models/from-env"}):
            configure(text_model="models/configured")
            self.assertEqual(resolve_text_model()[0], "models/configured")


class TestSidecarFiles(unittest.TestCase):
    """Reading files that sit next to the weights, locally or on the Hub."""

    def test_reads_from_a_local_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "calibration.json").write_text(
                json.dumps({"temperature": 2.5})
            )
            self.assertEqual(read_temperature(tmp), 2.5)

    def test_missing_file_in_a_local_directory_is_not_a_hub_lookup(self):
        """A local dir without the file must not hit the network."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("huggingface_hub.hf_hub_download") as download,
        ):
            self.assertIsNone(read_sidecar(tmp, "calibration.json"))
            download.assert_not_called()

    def test_reads_from_a_hub_repo_id(self):
        """The bug: a repo id is not a path, so the local check always missed."""
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = Path(tmp) / "calibration.json"
            downloaded.write_text(json.dumps({"temperature": 3.4161}))
            with patch(
                "huggingface_hub.hf_hub_download", return_value=str(downloaded)
            ) as download:
                self.assertAlmostEqual(read_temperature("owner/model"), 3.4161)
            download.assert_called_once()

    def test_hub_sidecar_uses_the_exact_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = Path(tmp) / "labels.json"
            downloaded.write_text(json.dumps(["news"]))
            with patch(
                "huggingface_hub.hf_hub_download", return_value=str(downloaded)
            ) as download:
                read_sidecar(
                    DEFAULT_TEXT_MODEL,
                    "labels.json",
                    revision=DEFAULT_TEXT_REVISION,
                )
            download.assert_called_once_with(
                repo_id=DEFAULT_TEXT_MODEL,
                filename="labels.json",
                revision=DEFAULT_TEXT_REVISION,
            )

    def test_absent_calibration_falls_back_to_no_scaling(self):
        with patch("huggingface_hub.hf_hub_download", side_effect=OSError("404")):
            self.assertEqual(read_temperature("owner/model"), 1.0)


class TestLabels(unittest.TestCase):
    """Class order must come from the checkpoint, not a module constant."""

    def test_labels_json_is_authoritative(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "labels.json").write_text(json.dumps(["news", "shopping"]))
            config = SimpleNamespace(id2label={0: "wrong", 1: "alsowrong"})
            self.assertEqual(read_labels(tmp, config, []), ["news", "shopping"])

    def test_falls_back_to_id2label_in_index_order(self):
        """Order matters: getting it wrong renames every class silently."""
        with tempfile.TemporaryDirectory() as tmp:
            config = SimpleNamespace(id2label={1: "shopping", 0: "news", 2: "porn"})
            self.assertEqual(read_labels(tmp, config, []), ["news", "shopping", "porn"])

    def test_placeholder_id2label_is_rejected(self):
        """`LABEL_0` means the checkpoint carries no real names."""
        from piedomains.classify.constants import classes

        with tempfile.TemporaryDirectory() as tmp:
            config = SimpleNamespace(id2label={0: "LABEL_0", 1: "LABEL_1"})
            self.assertEqual(read_labels(tmp, config, classes), list(classes))


if __name__ == "__main__":
    unittest.main()
