"""Bounded reads for archive metadata and structured errors for providers."""

from __future__ import annotations

from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ProviderError(RuntimeError):
    """A remote provider could not complete the requested operation."""


def read(
    url: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30,
    limit: int = 32 * 1024 * 1024,
) -> bytes:
    request = Request(url, data=body, headers={"User-Agent": "AstroScout/0.1", **(headers or {})})
    try:
        with urlopen(request, timeout=timeout) as response:
            result = response.read(limit + 1)
    except HTTPError as exc:
        raise ProviderError(f"{url} returned HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f"Could not access {url}: {exc}") from exc
    if len(result) > limit:
        raise ProviderError(f"{url} returned more than {limit} bytes")
    return result

