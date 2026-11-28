"""Versioned FITS dataset inventory, checksum verification and atomic downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .transport import ProviderError
from .ztf import validate_position


@dataclass(frozen=True, slots=True)
class Truth:
    name: str
    ra_deg: float
    dec_deg: float
    source_url: str


@dataclass(frozen=True, slots=True)
class DatasetFile:
    path: Path
    sha256: str
    size_bytes: int
    urls: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Field:
    id: str
    instrument: str
    band: str
    truth: Truth
    files: dict[str, DatasetFile]


@dataclass(frozen=True, slots=True)
class Manifest:
    dataset_id: str
    fields: tuple[Field, ...]


def _https_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"Dataset URLs require HTTPS without embedded credentials: {parsed.hostname}")
    return value


def _dataset_file(entry: dict[str, object], root: Path) -> DatasetFile:
    path_value = entry.get("path")
    if not isinstance(path_value, str):
        raise ValueError("Dataset file is missing its relative path")
    relative = Path(path_value)
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root) or path == root:
        raise ValueError(f"Dataset file must be under its manifest folder: {relative}")
    if not path.name.lower().endswith((".fit", ".fits", ".fits.gz", ".fits.fz")):
        raise ValueError(f"Dataset path must identify a FITS file: {relative}")
    digest = entry.get("sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[a-fA-F0-9]{64}", digest) is None:
        raise ValueError(f"Expected SHA-256 checksum for {relative}")
    size = entry.get("size_bytes")
    if type(size) is not int or size <= 0:
        raise ValueError(f"Expected positive byte count for {relative}")
    urls = entry.get("urls")
    if not isinstance(urls, list) or not urls or not all(isinstance(url, str) for url in urls):
        raise ValueError(f"Expected one or more source URLs for {relative}")
    return DatasetFile(path, digest.lower(), size, tuple(_https_url(url) for url in urls))


def load_manifest(path: Path) -> Manifest:
    """Read a dataset inventory and resolve paths relative to its location."""
    root = path.resolve().parent
    inventory = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(inventory, dict) or inventory.get("schema_version") != 1:
        raise ValueError("Dataset requires manifest schema_version 1")
    dataset_id = inventory.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("Dataset requires a nonempty dataset_id")
    fields = inventory.get("fields")
    if not isinstance(fields, list) or not fields:
        raise ValueError("Dataset requires at least one field")
    materialized: list[Field] = []
    field_ids: set[str] = set()
    paths: set[Path] = set()
    for field in fields:
        try:
            field_id = str(field["id"])
            if not field_id or field_id in field_ids:
                raise ValueError(f"Missing or duplicate dataset field identifier: {field_id}")
            field_ids.add(field_id)
            files = {key: _dataset_file(item, root) for key, item in field["files"].items()}
            if not {"science", "reference"}.issubset(files):
                raise ValueError(f"Field {field_id} requires science and reference files")
            for item in files.values():
                if item.path in paths:
                    raise ValueError(f"Repeated manifest file path: {item.path}")
                paths.add(item.path)
            target = field["truth"]
            ra_deg = float(target["ra_deg"])
            dec_deg = float(target["dec_deg"])
            validate_position(ra_deg, dec_deg)
            truth = Truth(str(target["name"]), ra_deg, dec_deg, _https_url(target["source_url"]))
            materialized.append(Field(field_id, str(field["instrument"]), str(field["band"]), truth, files))
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("Dataset field is missing required manifest data") from exc
    return Manifest(dataset_id, tuple(materialized))


def _verify_content(path: Path, item: DatasetFile) -> None:
    if path.stat().st_size != item.size_bytes:
        raise ValueError(f"{path.name} has wrong size (expected {item.size_bytes} bytes)")
    with path.open("rb") as source:
        header = source.read(9)
        if header != b"SIMPLE  =" and not header.startswith(b"\x1f\x8b"):
            raise ValueError(f"{path.name} lacks a FITS header")
        source.seek(0)
        if hashlib.file_digest(source, "sha256").hexdigest() != item.sha256:
            raise ValueError(f"{path.name} SHA-256 digest differs from the published manifest")


def verify(manifest: Manifest) -> None:
    """Confirm every dataset file independently, including already-cached data."""
    for field in manifest.fields:
        for item in field.files.values():
            _verify_content(item.path, item)


def _download(item: DatasetFile, *, timeout: float) -> None:
    errors: list[str] = []
    item.path.parent.mkdir(parents=True, exist_ok=True)
    for url in item.urls:
        temp_path: Path | None = None
        try:
            request = Request(url, headers={"User-Agent": "AstroScout/0.1", "Accept-Encoding": "identity"})
            with urlopen(request, timeout=timeout) as response:
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != item.size_bytes:
                    raise ValueError(f"Server reports an unexpected length ({length} bytes)")
                with NamedTemporaryFile(dir=item.path.parent, prefix=item.path.name + ".", suffix=".part", delete=False) as output:
                    temp_path = Path(output.name)
                    remaining = item.size_bytes
                    while remaining:
                        block = response.read(min(1024**2, remaining))
                        if not block:
                            raise ValueError("Connection ended before the complete FITS file arrived")
                        output.write(block)
                        remaining -= len(block)
                    if response.read(1):
                        raise ValueError("Server returned more bytes than the manifest expects")
            _verify_content(temp_path, item)
            temp_path.replace(item.path)
            return
        except (OSError, URLError, ValueError) as exc:
            errors.append(f"{url}: {exc}")
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    raise ProviderError(f"Failed to download {item.path.name} from any pinned source: " + " | ".join(errors))


def fetch(manifest: Manifest, *, timeout: float = 90) -> None:
    """Reuse valid cache entries and publish downloads only after verification."""
    for field in manifest.fields:
        for item in field.files.values():
            try:
                _verify_content(item.path, item)
            except (OSError, ValueError):
                _download(item, timeout=timeout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="check the local FITS cache without network access")
    args = parser.parse_args()
    try:
        manifest = load_manifest(args.manifest)
        if args.verify_only:
            verify(manifest)
        else:
            fetch(manifest)
    except (OSError, ValueError, ProviderError) as exc:
        print(f"Dataset error: {exc}", file=sys.stderr)
        return 1
    count = sum(len(field.files) for field in manifest.fields)
    print(f"{manifest.dataset_id}: verified {count} FITS files in {len(manifest.fields)} fields")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

