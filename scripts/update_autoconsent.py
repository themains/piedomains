"""Refresh the vendored copy of DuckDuckGo's autoconsent.

Usage::

    uv run python scripts/update_autoconsent.py 19.4.0

Downloads the npm tarball for that version, checks it against the registry's
``sha512`` integrity value, and writes the three files the fetcher uses into
``src/piedomains/fetch/vendor/autoconsent/``: the content script, the rules (gzipped,
which keeps the file under the repository's large-file limit) and the license. The
version and integrity go into ``source.json`` beside them, so the copy can always be
traced to the exact release it came from.

Vendored rather than downloaded at first use: the rules are part of what a fetch does,
so a pinned copy makes a run reproducible and keeps npm off the fetch path. The cost is
that rules for new consent managers arrive only when this script is re-run.
"""

import argparse
import base64
import gzip
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

PACKAGE = "@duckduckgo/autoconsent"
DEST = Path(__file__).resolve().parents[1] / "src/piedomains/fetch/vendor/autoconsent"
FILES = {
    "package/dist/autoconsent.playwright.js": "autoconsent.playwright.js",
    "package/rules/compact-rules.json": "compact-rules.json.gz",
    "package/LICENSE": "LICENSE",
}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 -- fixed https host
        return response.read()


def install(tarball: bytes, dest: Path, source: bytes) -> None:
    """Write the release's files and its provenance into ``dest``.

    Every file is read and checked, then written beside the old copy; only when
    all are written are they renamed into place. A missing file or a failed write
    leaves the old copy untouched. The renames are each atomic but not atomic as a
    set, so a failure between them can still mix versions; ``git diff`` on the
    vendor directory shows it before anything is committed. Run one refresh at a
    time: the staging names are fixed.

    Args:
        tarball: The verified npm tarball.
        dest: The vendor directory.
        source: The ``source.json`` provenance record, as bytes.

    Raises:
        SystemExit: If a file the fetcher needs is missing from the tarball.
        OSError: If a file cannot be written; the old copy is left as it was.
    """
    staged: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as archive:
        for member, name in FILES.items():
            try:
                extracted = archive.extractfile(member)
            except KeyError:
                extracted = None
            if extracted is None:
                raise SystemExit(f"{member} missing from the tarball")
            data = extracted.read()
            if name.endswith(".gz"):
                # mtime=0 so re-running the same version writes identical bytes.
                data = gzip.compress(data, mtime=0)
            staged[name] = data
    staged["source.json"] = source
    dest.mkdir(parents=True, exist_ok=True)
    pending = {name: dest / f".{name}.new" for name in staged}
    try:
        for name, data in staged.items():
            pending[name].write_bytes(data)
    except OSError:
        for path in pending.values():
            path.unlink(missing_ok=True)
        raise
    for name, path in pending.items():
        path.replace(dest / name)


def main() -> None:
    """Download, verify and vendor the requested autoconsent release."""
    parser = argparse.ArgumentParser(description="Refresh the vendored autoconsent.")
    parser.add_argument("version", help="autoconsent release, e.g. 19.4.0")
    version = parser.parse_args().version

    meta = json.loads(_get(f"https://registry.npmjs.org/{PACKAGE}/{version}"))
    tarball = _get(meta["dist"]["tarball"])
    integrity = meta["dist"]["integrity"]
    algorithm, expected = integrity.split("-", 1)
    if algorithm != "sha512":
        raise SystemExit(f"unexpected integrity algorithm {algorithm!r}")
    actual = base64.b64encode(hashlib.sha512(tarball).digest()).decode()
    if actual != expected:
        raise SystemExit("tarball does not match the registry's integrity value")

    source = {
        "package": PACKAGE,
        "version": version,
        "tarball": meta["dist"]["tarball"],
        "integrity": integrity,
        "license": meta.get("license"),
    }
    install(tarball, DEST, (json.dumps(source, indent=2) + "\n").encode())
    sys.stdout.write(f"vendored {PACKAGE} {version} into {DEST}\n")


if __name__ == "__main__":
    main()
