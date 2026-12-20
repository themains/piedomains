"""The vendor refresh must not leave files from two releases side by side."""

import importlib.util
import io
import tarfile
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "update_autoconsent.py"


def _load():
    spec = importlib.util.spec_from_file_location("update_autoconsent", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tarball(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_a_release_missing_a_file_writes_nothing(tmp_path):
    script = _load()
    first = next(iter(script.FILES))
    old = dict.fromkeys(script.FILES.values(), b"old")
    for name, data in old.items():
        (tmp_path / name).write_bytes(data)
    with pytest.raises(SystemExit):
        script.install(_tarball({first: b"new"}), tmp_path)
    assert {name: (tmp_path / name).read_bytes() for name in old} == old


def test_a_complete_release_replaces_every_file(tmp_path):
    script = _load()
    script.install(_tarball(dict.fromkeys(script.FILES, b"new")), tmp_path)
    for name in script.FILES.values():
        assert (tmp_path / name).exists()
