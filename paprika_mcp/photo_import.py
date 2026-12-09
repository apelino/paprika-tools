"""Fetch one recipe photo from a public https URL and turn it into Paprika JPEGs.

Used only by ``create_recipe(image_url=...)``. The rules:

* https only, default port, no user:password in the URL. Local paths,
  ``file:``, ``data:`` and every other scheme are refused.
* The host must resolve only to public addresses. Private, loopback,
  link-local, multicast and other reserved addresses are refused. The
  address that was checked is the one connected to (the connection is pinned
  to it, with the certificate still verified for the host name), and every
  redirect hop is checked the same way.
* JPEG, PNG or WebP only, decided from the file's first bytes, not from the
  URL or Content-Type. At most ``MAX_BYTES`` and ``TIMEOUT_SECONDS`` in all.
* Conversion uses macOS's built-in ``/usr/bin/sips``, so nothing new has to
  be installed: a JPEG of at most ``FULL_MAX_SIDE`` px for the photo gallery
  and a ``THUMB_SIDE`` px centre-cropped square for the recipe's thumbnail.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit

import httpx

MAX_BYTES = 15 * 1024 * 1024
MAX_REDIRECTS = 4
TIMEOUT_SECONDS = 20.0
MAX_PIXELS = 50_000_000
FULL_MAX_SIDE = 2048
THUMB_SIDE = 280
JPEG_QUALITY = "85"
SIPS = "/usr/bin/sips"
SIPS_TIMEOUT_SECONDS = 30
USER_AGENT = "paprika-mcp-photo/1"

REDIRECT_CODES = {301, 302, 303, 307, 308}
EXTENSIONS = {"jpeg": "jpg", "png": "png", "webp": "webp"}


class PhotoRefused(ValueError):
    """The photo was not fetched or converted; the message says why."""


@dataclass(frozen=True)
class RecipePhoto:
    full_jpeg: bytes
    thumb_jpeg: bytes
    source_kind: str  # "jpeg", "png" or "webp", from the file's own bytes


Resolver = Callable[..., list]


# --- URL and address checks ---

def check_url(url: object) -> tuple[str, str]:
    """Return (host, path_and_query) for an acceptable https URL, else refuse."""
    if not isinstance(url, str) or not url:
        raise PhotoRefused("image_url must be an https URL")
    if url != url.strip() or re.search(r"[\x00-\x20\x7f\\]", url):
        raise PhotoRefused("image_url contains spaces, control characters or backslashes")
    parts = urlsplit(url)
    if parts.scheme.lower() != "https":
        raise PhotoRefused("image_url must use https (local paths, file:, data: and other schemes are refused)")
    if parts.username is not None or parts.password is not None:
        raise PhotoRefused("image_url must not contain a user name or password")
    try:
        port = parts.port
    except ValueError as exc:
        raise PhotoRefused("image_url has an invalid port") from exc
    if port not in (None, 443):
        raise PhotoRefused("image_url must use the default https port")
    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise PhotoRefused("image_url has no host")
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return host, path


def _public_address(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    address = ipaddress.ip_address(raw.split("%", 1)[0])
    if isinstance(address, ipaddress.IPv6Address):
        # Judge IPv4 embedded in IPv6 (::ffff:a.b.c.d, 6to4, Teredo) as IPv4.
        embedded = address.ipv4_mapped or address.sixtofour or (address.teredo or (None, None))[1]
        if embedded is not None and not _is_public(embedded):
            raise PhotoRefused("image_url resolves to a private or local address")
    if not _is_public(address):
        raise PhotoRefused("image_url resolves to a private or local address")
    return address


def _is_public(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (address.is_global and not address.is_multicast and not address.is_reserved
            and not address.is_loopback and not address.is_link_local
            and not address.is_private and not address.is_unspecified)


def resolve_public(host: str, resolver: Resolver = socket.getaddrinfo) -> str:
    """Resolve ``host`` and return one address, refusing if ANY answer is not public."""
    try:
        infos = resolver(host, 443, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError) as exc:
        raise PhotoRefused(f"could not resolve image_url host {host!r}") from exc
    addresses = [_public_address(str(info[4][0])) for info in infos]
    if not addresses:
        raise PhotoRefused(f"could not resolve image_url host {host!r}")
    return str(addresses[0])


# --- Download ---

def sniff_kind(data: bytes) -> str | None:
    """Return "jpeg", "png" or "webp" from the leading bytes, else None."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def fetch_image(
    url: str,
    *,
    resolver: Resolver = socket.getaddrinfo,
    transport: httpx.BaseTransport | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[bytes, str]:
    """Download an image under the rules in the module docstring.

    Returns (bytes, kind). ``resolver``, ``transport`` and ``clock`` exist so
    tests can run without the network.
    """
    deadline = clock() + TIMEOUT_SECONDS
    with httpx.Client(transport=transport, trust_env=False, follow_redirects=False,
                      timeout=httpx.Timeout(10.0)) as client:
        for _hop in range(MAX_REDIRECTS + 1):
            host, path = check_url(url)
            address = resolve_public(host, resolver)
            literal = f"[{address}]" if ":" in address else address
            pinned = f"https://{literal}{path}"
            try:
                with client.stream(
                    "GET", pinned,
                    headers={"Host": host, "User-Agent": USER_AGENT,
                             "Accept": "image/jpeg,image/png,image/webp"},
                    extensions={"sni_hostname": host},
                ) as response:
                    if response.status_code in REDIRECT_CODES:
                        location = response.headers.get("location")
                        if not location:
                            raise PhotoRefused("image_url redirected without a location")
                        url = urljoin(url, location)
                        continue
                    if response.status_code != 200:
                        raise PhotoRefused(f"image_url returned HTTP {response.status_code}")
                    declared = response.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > MAX_BYTES:
                        raise PhotoRefused(f"image is larger than {MAX_BYTES // (1024 * 1024)} MB")
                    data = bytearray()
                    for chunk in response.iter_bytes():
                        data.extend(chunk)
                        if len(data) > MAX_BYTES:
                            raise PhotoRefused(f"image is larger than {MAX_BYTES // (1024 * 1024)} MB")
                        if clock() > deadline:
                            raise PhotoRefused(f"image download took longer than {TIMEOUT_SECONDS:g} s")
            except httpx.TimeoutException as exc:
                raise PhotoRefused("image download timed out") from exc
            except httpx.InvalidURL as exc:
                raise PhotoRefused("image_url redirected to an unusable address") from exc
            except httpx.HTTPError as exc:
                raise PhotoRefused(f"image download failed ({type(exc).__name__})") from exc
            if clock() > deadline:
                raise PhotoRefused(f"image download took longer than {TIMEOUT_SECONDS:g} s")
            kind = sniff_kind(bytes(data))
            if kind is None:
                raise PhotoRefused("the file is not a JPEG, PNG or WebP image")
            return bytes(data), kind
    raise PhotoRefused("image_url redirected too many times")


# --- Conversion with macOS sips ---

def _sips(*args: str) -> str:
    try:
        result = subprocess.run(
            [SIPS, *args], capture_output=True, text=True, timeout=SIPS_TIMEOUT_SECONDS,
            env={"PATH": "/usr/bin:/bin", "LANG": "C"}, check=False,
        )
    except FileNotFoundError as exc:
        raise PhotoRefused("image conversion is unavailable (macOS sips not found)") from exc
    except subprocess.TimeoutExpired as exc:
        raise PhotoRefused("image conversion took too long") from exc
    if result.returncode != 0 or "Error" in result.stderr:
        raise PhotoRefused("the image could not be read or converted")
    return result.stdout


def _dimensions(path: Path) -> tuple[int, int]:
    out = _sips("-g", "pixelWidth", "-g", "pixelHeight", str(path))
    width = re.search(r"pixelWidth:\s*(\d+)", out)
    height = re.search(r"pixelHeight:\s*(\d+)", out)
    if not width or not height:
        raise PhotoRefused("the image could not be read")
    return int(width.group(1)), int(height.group(1))


def _jpeg_out(path: Path) -> bytes:
    data = path.read_bytes() if path.exists() else b""
    if sniff_kind(data) != "jpeg":
        raise PhotoRefused("image conversion did not produce a JPEG")
    return data


def convert_for_paprika(data: bytes, kind: str) -> tuple[bytes, bytes]:
    """Return (gallery JPEG at most FULL_MAX_SIDE px, THUMB_SIDE px square JPEG)."""
    if sniff_kind(data) != kind:
        raise PhotoRefused("the file is not a JPEG, PNG or WebP image")
    with tempfile.TemporaryDirectory(prefix="paprika-photo-") as tmp:
        folder = Path(tmp)
        source = folder / f"source.{EXTENSIONS[kind]}"
        source.write_bytes(data)
        width, height = _dimensions(source)
        if width < 1 or height < 1 or width * height > MAX_PIXELS:
            raise PhotoRefused("the image dimensions are out of range")

        full = folder / "full.jpg"
        args = ["-s", "format", "jpeg", "-s", "formatOptions", JPEG_QUALITY]
        if max(width, height) > FULL_MAX_SIDE:
            args += ["-Z", str(FULL_MAX_SIDE)]
        _sips(*args, str(source), "--out", str(full))
        full_jpeg = _jpeg_out(full)

        fw, fh = _dimensions(full)
        scaled = folder / "scaled.jpg"
        resample = ["--resampleWidth", str(THUMB_SIDE)] if fw <= fh else ["--resampleHeight", str(THUMB_SIDE)]
        _sips("-s", "format", "jpeg", *resample, str(full), "--out", str(scaled))
        thumb = folder / "thumb.jpg"
        _sips("-s", "format", "jpeg", "-s", "formatOptions", JPEG_QUALITY,
              "-c", str(THUMB_SIDE), str(THUMB_SIDE), str(scaled), "--out", str(thumb))
        thumb_jpeg = _jpeg_out(thumb)
        if _dimensions(thumb) != (THUMB_SIDE, THUMB_SIDE):
            raise PhotoRefused("thumbnail conversion produced the wrong size")
    return full_jpeg, thumb_jpeg


def load_recipe_photo(url: str, **fetch_options) -> RecipePhoto:
    """Fetch and convert ``url``; raises PhotoRefused with a short reason on any failure."""
    data, kind = fetch_image(url, **fetch_options)
    full, thumb = convert_for_paprika(data, kind)
    return RecipePhoto(full_jpeg=full, thumb_jpeg=thumb, source_kind=kind)
