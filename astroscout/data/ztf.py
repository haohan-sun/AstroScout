"""NASA/IPAC ZTF Image Server metadata and full detector-quadrant URLs."""

from __future__ import annotations

import csv
import datetime as dt
import math
from dataclasses import dataclass
from typing import Literal, Mapping
from urllib.parse import urlencode

from .transport import read


IRSA_IBE = "https://irsa.ipac.caltech.edu/ibe"
ProductKind = Literal["sci", "ref"]


def validate_position(ra_deg: float, dec_deg: float) -> None:
    if not 0 <= ra_deg < 360 or not -90 <= dec_deg <= 90:
        raise ValueError("Expected ICRS coordinates in degrees: 0 <= RA < 360, -90 <= Dec <= 90")


def _validated_int(value: str, name: str, low: int, high: int) -> int:
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"Invalid ZTF {name}: {number}")
    return number


def image_url(kind: ProductKind, row: Mapping[str, str]) -> str:
    """Construct the uncut IPAC image URL using the published data product path."""
    field = _validated_int(row["field"], "field", 1, 999999)
    ccd = _validated_int(row["ccdid"], "CCD", 1, 16)
    quadrant = _validated_int(row["qid"], "quadrant", 1, 4)
    band = row["filtercode"]
    if band not in {"zg", "zr", "zi"}:
        raise ValueError(f"Unknown ZTF filter code: {band}")
    common = f"{field:06d}_{band}_c{ccd:02d}"
    base = f"{IRSA_IBE}/data/ztf/products"
    if kind == "ref":
        return (
            f"{base}/ref/{str(field).zfill(6)[:3]}"
            + f"/field{field:06d}/{band}/ccd{ccd:02d}/q{quadrant}/ztf_{common}_q{quadrant}_refimg.fits"
        )
    if kind != "sci":
        raise ValueError(f"Unknown ZTF product kind: {kind}")
    fraction = row["filefracday"]
    if len(fraction) != 14 or not fraction.isascii() or not fraction.isdigit():
        raise ValueError(f"Invalid ZTF filefracday: {fraction}")
    date = dt.date(int(fraction[:4]), int(fraction[4:6]), int(fraction[6:8]))
    code = row["imgtypecode"]
    if code not in {"o", "d", "f", "b"}:
        raise ValueError(f"Unknown ZTF image-type code: {code}")
    return (
        f"{base}/sci/{date:%Y/%m%d}/{fraction[8:]}/"
        f"ztf_{fraction}_{common}_{code}_q{quadrant}_sciimg.fits"
    )


@dataclass(frozen=True, slots=True)
class ImageRecord:
    product: ProductKind
    url: str
    metadata: dict[str, str]


def search_ztf(
    ra_deg: float,
    dec_deg: float,
    *,
    product: ProductKind = "sci",
    start_jd: float | None = None,
    end_jd: float | None = None,
    band: str | None = None,
    max_infobits: int | None = None,
    timeout: float = 30,
) -> list[ImageRecord]:
    """Search published image metadata for full frames overlapping an ICRS sky point.

    Dates are observation JD (UTC). A reference coadd has a date range instead.
    """
    validate_position(ra_deg, dec_deg)
    if product not in {"sci", "ref"}:
        raise ValueError(f"Unknown ZTF product kind: {product}")
    if product == "ref" and (start_jd is not None or end_jd is not None):
        raise ValueError("JD bounds apply to single-exposure images only")
    if start_jd is not None and end_jd is not None and end_jd < start_jd:
        raise ValueError("end_jd precedes start_jd")
    where: list[str] = []
    for operator, value in ((">=", start_jd), ("<=", end_jd)):
        if value is not None:
            if not math.isfinite(value):
                raise ValueError("Observation JD must be finite")
            where.append(f"obsjd {operator} {value:.8f}")
    if band is not None:
        if band not in {"zg", "zr", "zi"}:
            raise ValueError(f"Unknown ZTF filter code: {band}")
        where.append(f"filtercode = '{band}'")
    if max_infobits is not None:
        if type(max_infobits) is not int or max_infobits < 0:
            raise ValueError("max_infobits must be a nonnegative integer")
        where.append(f"infobits <= {max_infobits}")
    query = {"POS": f"{ra_deg:.10f},{dec_deg:.10f}", "ct": "csv"}
    if where:
        query["WHERE"] = " AND ".join(where)
    content = read(f"{IRSA_IBE}/search/ztf/products/{product}?{urlencode(query)}", timeout=timeout)
    reader = csv.DictReader(content.decode("utf-8-sig").splitlines())
    required = {"field", "ccdid", "qid", "filtercode"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("IRSA returned a response without the expected ZTF metadata columns")
    records = [ImageRecord(product, image_url(product, row), dict(row)) for row in reader]
    if product == "sci":
        records.sort(key=lambda record: float(record.metadata["obsjd"]))
    return records

