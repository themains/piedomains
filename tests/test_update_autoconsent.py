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
        script.install(_tarball({first: b"new"}), tmp_path, b"{}")
    assert {name: (tmp_path / name).read_bytes() for name in old} == old


def test_a_complete_release_replaces_every_file(tmp_path):
    script = _load()
    script.install(_tarball(dict.fromkeys(script.FILES, b"new")), tmp_path, b"{}")
    assert (tmp_path / "source.json").read_bytes() == b"{}"
    for name in script.FILES.values():
        assert (tmp_path / name).exists()


def test_a_failed_write_leaves_the_old_copy(tmp_path, monkeypatch):
    """Files are written beside the old ones and swapped in only when all are written."""
    script = _load()
    old = dict.fromkeys([*script.FILES.values(), "source.json"], b"old")
    for name, data in old.items():
        (tmp_path / name).write_bytes(data)
    real = Path.write_bytes
    calls = []

    def failing(self, data):
        calls.append(self)
        if len(calls) == 2:
            raise OSError(28, "disk full")
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", failing)
    with pytest.raises(OSError, match="disk full"):
        script.install(_tarball(dict.fromkeys(script.FILES, b"new")), tmp_path, b"{}")
    monkeypatch.undo()
    assert {name: (tmp_path / name).read_bytes() for name in old} == old
    assert not [p for p in tmp_path.iterdir() if p.name not in old]
