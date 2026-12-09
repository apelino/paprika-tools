"""create_recipe(image_url=...): fetch rules, refusals, sips conversion and the Paprika writes.

Everything runs on fakes: DNS answers come from a fake resolver, web servers
are httpx.MockTransport handlers, and Paprika is a patched httpx.request that
records calls. Nothing is sent to the network or to Paprika.
"""

import base64
import functools
import gzip
import hashlib
import json
import socket
import struct
import subprocess
import unittest
import zlib
from unittest.mock import patch

import httpx

from paprika_mcp import photo_import
from paprika_mcp.client import PaprikaClient
from paprika_mcp.photo_import import (
    PhotoRefused, check_url, convert_for_paprika, fetch_image, load_recipe_photo,
    resolve_public, sniff_kind,
)


def make_png(width: int, height: int, rgba: bool = False) -> bytes:
    channels = 4 if rgba else 3
    row = bytes(range(256))[: width * channels].ljust(width * channels, b"\x80")
    raw = b"".join(b"\x00" + row for _ in range(height))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 6 if rgba else 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def make_jpeg(png: bytes, tmp_path) -> bytes:
    src, out = tmp_path / "in.png", tmp_path / "out.jpg"
    src.write_bytes(png)
    subprocess.run(["/usr/bin/sips", "-s", "format", "jpeg", str(src), "--out", str(out)],
                   check=True, capture_output=True)
    return out.read_bytes()


# A 1x1 lossless WebP.
WEBP = base64.b64decode("UklGRhoAAABXRUJQVlA4TA0AAAAvAAAAEAcQERGIiP4HAA==")
PNG = make_png(600, 300)


def public_resolver(answers=None):
    """Fake getaddrinfo: host -> list of addresses (default one public IPv4)."""
    answers = answers or {}
    calls = []

    def resolve(host, port, type=0):
        calls.append(host)
        if host in answers:
            addrs = answers[host]
        elif host.replace(".", "").isdigit() or ":" in host:
            addrs = [host]
        else:
            addrs = ["93.184.216.34"]
        if not addrs:
            raise socket.gaierror("no such host")
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port))
                for a in addrs]

    resolve.calls = calls
    return resolve


def transport_for(routes):
    """MockTransport: (Host header, path) -> httpx.Response or callable(request)."""
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        key = (request.headers["host"], request.url.raw_path.decode())
        route = routes.get(key)
        if route is None:
            return httpx.Response(404)
        return route(request) if callable(route) else route

    transport = httpx.MockTransport(handler)
    transport.seen = seen
    return transport


class UrlRuleTests(unittest.TestCase):
    def test_accepts_plain_https(self):
        self.assertEqual(check_url("https://cdn.example.com/a/b.jpg?w=1"), ("cdn.example.com", "/a/b.jpg?w=1"))
        self.assertEqual(check_url("https://cdn.example.com:443/x.png"), ("cdn.example.com", "/x.png"))

    def test_refuses_other_schemes_paths_and_tricks(self):
        for url in [
            "http://cdn.example.com/a.jpg", "file:///etc/passwd", "/Users/me/photo.jpg",
            "~/photo.jpg", "data:image/png;base64,iVBORw0KGgo=", "ftp://cdn.example.com/a.jpg",
            "javascript:alert(1)", "HTTPS:/x", "https:///nohost.jpg", "https://user:pw@cdn.example.com/a.jpg",
            "https://user@cdn.example.com/a.jpg", "https://cdn.example.com:8443/a.jpg",
            " https://cdn.example.com/a.jpg", "https://cdn.example.com/a b.jpg",
            "https://cdn.example.com\\@evil/a.jpg", "", None, 42,
        ]:
            with self.subTest(url=url):
                with self.assertRaises(PhotoRefused):
                    check_url(url)


class AddressRuleTests(unittest.TestCase):
    def test_public_address_passes(self):
        self.assertEqual(resolve_public("cdn.example.com", public_resolver()), "93.184.216.34")

    def test_refuses_private_loopback_link_local_and_friends(self):
        for address in ["127.0.0.1", "10.0.0.5", "172.16.3.4", "192.168.1.10", "169.254.169.254",
                        "100.64.0.1", "0.0.0.0", "224.0.0.1", "255.255.255.255", "::1", "fe80::1",
                        "fc00::1", "fd12:3456::1", "::ffff:127.0.0.1", "::ffff:192.168.1.1",
                        "2002:7f00:1::1", "::", "ff02::1"]:
            with self.subTest(address=address):
                resolver = public_resolver({"evil.example": [address]})
                with self.assertRaises(PhotoRefused):
                    resolve_public("evil.example", resolver)

    def test_refuses_when_any_answer_is_private(self):
        resolver = public_resolver({"mixed.example": ["93.184.216.34", "127.0.0.1"]})
        with self.assertRaises(PhotoRefused):
            resolve_public("mixed.example", resolver)

    def test_unresolvable(self):
        with self.assertRaises(PhotoRefused):
            resolve_public("gone.example", public_resolver({"gone.example": []}))


class FetchTests(unittest.TestCase):
    def test_fetch_pins_checked_address_and_keeps_host_for_tls(self):
        transport = transport_for({("cdn.example.com", "/p.png"): httpx.Response(200, content=PNG)})
        data, kind = fetch_image("https://cdn.example.com/p.png", resolver=public_resolver(), transport=transport)
        self.assertEqual((data, kind), (PNG, "png"))
        request = transport.seen[0]
        self.assertEqual(request.url.host, "93.184.216.34")
        self.assertEqual(request.url.scheme, "https")
        self.assertEqual(request.headers["host"], "cdn.example.com")
        self.assertEqual(request.extensions["sni_hostname"], "cdn.example.com")

    def test_kind_comes_from_bytes_not_headers(self):
        routes = {
            ("a.example", "/photo"): httpx.Response(200, content=WEBP, headers={"content-type": "text/html"}),
            ("a.example", "/page.jpg"): httpx.Response(200, content=b"<html>not an image</html>",
                                                        headers={"content-type": "image/jpeg"}),
            ("a.example", "/x.gif"): httpx.Response(200, content=b"GIF89a" + b"\x00" * 20),
            ("a.example", "/x.svg"): httpx.Response(200, content=b"<svg xmlns='http://www.w3.org/2000/svg'/>"),
        }
        transport = transport_for(routes)
        self.assertEqual(fetch_image("https://a.example/photo", resolver=public_resolver(), transport=transport)[1], "webp")
        for path in ["/page.jpg", "/x.gif", "/x.svg"]:
            with self.subTest(path=path):
                with self.assertRaises(PhotoRefused):
                    fetch_image(f"https://a.example{path}", resolver=public_resolver(), transport=transport)

    def test_public_redirect_is_followed_and_rechecked(self):
        routes = {
            ("a.example", "/r"): httpx.Response(302, headers={"location": "https://b.example/final.png"}),
            ("b.example", "/final.png"): httpx.Response(200, content=PNG),
        }
        resolver = public_resolver({"b.example": ["151.101.1.1"]})
        transport = transport_for(routes)
        self.assertEqual(fetch_image("https://a.example/r", resolver=resolver, transport=transport)[1], "png")
        self.assertEqual(resolver.calls, ["a.example", "b.example"])
        self.assertEqual(transport.seen[1].url.host, "151.101.1.1")

    def test_redirect_to_private_or_insecure_targets_is_refused(self):
        for location in ["https://169.254.169.254/latest/meta-data/", "https://127.0.0.1/a.png",
                         "https://intranet.example/a.png", "http://b.example/a.png",
                         "file:///etc/passwd", "data:image/png;base64,AAAA", "https://[::1]/a.png"]:
            with self.subTest(location=location):
                routes = {("a.example", "/r"): httpx.Response(302, headers={"location": location})}
                transport = transport_for(routes)
                resolver = public_resolver({"intranet.example": ["10.1.2.3"]})
                with self.assertRaises(PhotoRefused):
                    fetch_image("https://a.example/r", resolver=resolver, transport=transport)
                self.assertEqual(len(transport.seen), 1, "nothing may be requested from the refused target")

    def test_redirect_loop_is_capped(self):
        routes = {("a.example", "/r"): httpx.Response(302, headers={"location": "/r"})}
        transport = transport_for(routes)
        with self.assertRaises(PhotoRefused):
            fetch_image("https://a.example/r", resolver=public_resolver(), transport=transport)
        self.assertEqual(len(transport.seen), photo_import.MAX_REDIRECTS + 1)

    def test_size_limits(self):
        big = b"\xff\xd8\xff" + b"\x00" * (photo_import.MAX_BYTES + 10)
        routes = {
            ("a.example", "/declared"): httpx.Response(200, content=b"\xff\xd8\xff",
                                                       headers={"content-length": str(photo_import.MAX_BYTES + 1)}),
            ("a.example", "/streamed"): lambda r: httpx.Response(200, stream=httpx.ByteStream(big)),
        }
        transport = transport_for(routes)
        for path in ["/declared", "/streamed"]:
            with self.subTest(path=path):
                with self.assertRaisesRegex(PhotoRefused, "larger than"):
                    fetch_image(f"https://a.example{path}", resolver=public_resolver(), transport=transport)

    def test_overall_timeout(self):
        ticks = iter(range(0, 1000, 15))
        transport = transport_for({("a.example", "/slow.png"): httpx.Response(200, content=PNG)})
        with self.assertRaisesRegex(PhotoRefused, "longer than"):
            fetch_image("https://a.example/slow.png", resolver=public_resolver(), transport=transport,
                        clock=lambda: next(ticks))

    def test_transport_timeout_and_http_errors(self):
        def boom(request):
            raise httpx.ReadTimeout("slow", request=request)

        transport = transport_for({("a.example", "/t"): boom,
                                   ("a.example", "/500"): httpx.Response(500)})
        with self.assertRaisesRegex(PhotoRefused, "timed out"):
            fetch_image("https://a.example/t", resolver=public_resolver(), transport=transport)
        with self.assertRaisesRegex(PhotoRefused, "HTTP 500"):
            fetch_image("https://a.example/500", resolver=public_resolver(), transport=transport)


class ConvertTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def dims(self, jpeg: bytes):
        path = self.tmp / "check.jpg"
        path.write_bytes(jpeg)
        return photo_import._dimensions(path)

    def test_png_webp_jpeg_become_jpegs(self):
        jpeg = make_jpeg(make_png(300, 500), self.tmp)
        for data, kind, full_dims in [(PNG, "png", (600, 300)), (WEBP, "webp", (1, 1)),
                                      (jpeg, "jpeg", (300, 500)), (make_png(64, 64, rgba=True), "png", (64, 64))]:
            with self.subTest(kind=kind, dims=full_dims):
                full, thumb = convert_for_paprika(data, kind)
                self.assertEqual(sniff_kind(full), "jpeg")
                self.assertEqual(sniff_kind(thumb), "jpeg")
                self.assertEqual(self.dims(full), full_dims)
                self.assertEqual(self.dims(thumb), (280, 280))

    def test_large_image_is_resized_to_2048(self):
        full, thumb = convert_for_paprika(make_png(3000, 1500), "png")
        self.assertEqual(self.dims(full), (2048, 1024))
        self.assertEqual(self.dims(thumb), (280, 280))

    def test_refuses_garbage_and_mislabelled_data(self):
        with self.assertRaises(PhotoRefused):
            convert_for_paprika(b"\x89PNG\r\n\x1a\n" + b"junk" * 50, "png")
        with self.assertRaises(PhotoRefused):
            convert_for_paprika(PNG, "jpeg")

    def test_refuses_huge_dimensions(self):
        with patch.object(photo_import, "MAX_PIXELS", 1000):
            with self.assertRaisesRegex(PhotoRefused, "dimensions"):
                convert_for_paprika(PNG, "png")


class FakePaprika:
    """Records Paprika calls; optionally rejects the gallery photo or the thumbnail post."""

    def __init__(self, reject_gallery=False, reject_second_recipe_post=False, fail_create=False):
        self.calls = []
        self.reject_gallery = reject_gallery
        self.reject_second_recipe_post = reject_second_recipe_post
        self.fail_create = fail_create

    def __call__(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        ok = True
        recipe_posts = [c for c in self.calls if "/v2/sync/recipe/" in c[1]]
        if "/v2/sync/photo/" in url and self.reject_gallery:
            ok = False
        if "/v2/sync/recipe/" in url and len(recipe_posts) == 1 and self.fail_create:
            ok = False
        if "/v2/sync/recipe/" in url and len(recipe_posts) == 2 and self.reject_second_recipe_post:
            ok = False
        return httpx.Response(200, json={"result": ok}, request=httpx.Request(method, url))

    def posted(self, index):
        method, url, kwargs = self.calls[index]
        return url, json.loads(gzip.decompress(kwargs["files"]["data"][1])), kwargs["files"].get("photo_upload")


def fake_loader(routes, answers=None):
    return functools.partial(load_recipe_photo, resolver=public_resolver(answers), transport=transport_for(routes))


class CreateRecipeWithPhotoTests(unittest.TestCase):
    def create(self, fake, loader, **kwargs):
        client = PaprikaClient(token="token")
        with patch("paprika_mcp.client.httpx.request", side_effect=fake), \
             patch("paprika_mcp.client.load_recipe_photo", side_effect=loader):
            return client.create_recipe("Soup", "2 carrots", "Simmer", **kwargs)

    def test_photo_added_as_gallery_photo_plus_thumbnail(self):
        fake = FakePaprika()
        loader = fake_loader({("cdn.example.com", "/soup.png"): httpx.Response(200, content=PNG)})
        result = self.create(fake, loader, image_url="https://cdn.example.com/soup.png")

        self.assertEqual(result["photo"], {"status": "added", "source_format": "png"})
        self.assertEqual(len(fake.calls), 3)
        url0, created, upload0 = fake.posted(0)
        url1, gallery, upload1 = fake.posted(1)
        url2, updated, upload2 = fake.posted(2)
        uid = created["uid"]

        self.assertEqual(url0, f"https://www.paprikaapp.com/api/v2/sync/recipe/{uid}/")
        self.assertIsNone(upload0)
        self.assertEqual(created["photo"], "")

        self.assertEqual(url1, f"https://www.paprikaapp.com/api/v2/sync/photo/{gallery['uid']}/")
        self.assertEqual(gallery["recipe_uid"], uid)
        self.assertEqual(gallery["filename"], f"{gallery['uid']}.jpg")
        self.assertEqual((gallery["order_flag"], gallery["name"]), (0, "1"))
        self.assertEqual(gallery["hash"], hashlib.sha256(upload1[1]).hexdigest().upper())
        self.assertEqual(sniff_kind(upload1[1]), "jpeg")

        self.assertEqual(url2, url0)
        self.assertEqual(updated["uid"], uid)
        self.assertEqual(updated["photo_large"], gallery["filename"])
        self.assertEqual(updated["photo"], upload2[0])
        self.assertEqual(updated["photo_hash"], hashlib.sha256(upload2[1]).hexdigest().upper())
        self.assertNotEqual(updated["hash"], created["hash"])
        self.assertNotIn("photo_url", updated)
        for field in ("name", "ingredients", "directions", "categories", "created"):
            self.assertEqual(updated[field], created[field])
        self.assertEqual(result["recipe"], updated)

    def test_refused_urls_still_save_recipe_and_never_fetch(self):
        for url in ["file:///Users/me/photo.jpg", "/Users/me/photo.jpg", "data:image/png;base64,iVBORw0KGgo=",
                    "http://cdn.example.com/soup.png", "https://127.0.0.1/soup.png",
                    "https://169.254.169.254/latest/meta-data/", "https://intranet.example/soup.png",
                    "https://[fe80::1]/soup.png"]:
            with self.subTest(url=url):
                fake = FakePaprika()
                routes = {("intranet.example", "/soup.png"): httpx.Response(200, content=PNG)}
                transport = transport_for(routes)
                loader = functools.partial(load_recipe_photo, transport=transport,
                                           resolver=public_resolver({"intranet.example": ["192.168.1.5"]}))
                result = self.create(fake, loader, image_url=url)
                self.assertEqual(result["photo"]["status"], "skipped")
                self.assertTrue(result["photo"]["reason"])
                self.assertEqual(transport.seen, [])
                self.assertEqual(len(fake.calls), 1, "only the recipe itself is posted")
                self.assertEqual(result["recipe"]["photo"], "")

    def test_redirect_to_private_after_public_start_is_skipped(self):
        fake = FakePaprika()
        loader = fake_loader({("cdn.example.com", "/r"): httpx.Response(
            301, headers={"location": "https://metadata.example/x.png"})},
            answers={"metadata.example": ["169.254.169.254"]})
        result = self.create(fake, loader, image_url="https://cdn.example.com/r")
        self.assertEqual(result["photo"]["status"], "skipped")
        self.assertIn("private or local", result["photo"]["reason"])
        self.assertEqual(len(fake.calls), 1)

    def test_not_an_image_or_too_big_is_skipped(self):
        for content, reason in [(b"<html>hi</html>", "not a JPEG"),
                                (b"GIF89a" + b"\x00" * 50, "not a JPEG")]:
            with self.subTest(reason=reason):
                fake = FakePaprika()
                loader = fake_loader({("cdn.example.com", "/x"): httpx.Response(200, content=content)})
                result = self.create(fake, loader, image_url="https://cdn.example.com/x")
                self.assertEqual(result["photo"]["status"], "skipped")
                self.assertIn(reason, result["photo"]["reason"])
                self.assertEqual(len(fake.calls), 1)

    def test_paprika_rejecting_the_photo_keeps_the_recipe(self):
        for fake, expected_calls in [(FakePaprika(reject_gallery=True), 2),
                                     (FakePaprika(reject_second_recipe_post=True), 3)]:
            with self.subTest(expected_calls=expected_calls):
                loader = fake_loader({("cdn.example.com", "/soup.png"): httpx.Response(200, content=PNG)})
                result = self.create(fake, loader, image_url="https://cdn.example.com/soup.png")
                self.assertTrue(result["result"])
                self.assertEqual(result["photo"]["status"], "skipped")
                self.assertIn("Paprika did not accept the photo", result["photo"]["reason"])
                self.assertEqual(len(fake.calls), expected_calls)
                self.assertEqual(result["recipe"]["photo"], "")

    def test_unexpected_loader_error_is_skipped(self):
        fake = FakePaprika()
        result = self.create(fake, lambda url: (_ for _ in ()).throw(OSError("disk")),
                             image_url="https://cdn.example.com/soup.png")
        self.assertEqual(result["photo"], {"status": "skipped", "reason": "photo failed (OSError)"})
        self.assertEqual(len(fake.calls), 1)

    def test_recipe_failure_still_raises_and_photo_is_not_sent(self):
        fake = FakePaprika(fail_create=True)
        loader = fake_loader({("cdn.example.com", "/soup.png"): httpx.Response(200, content=PNG)})
        with self.assertRaises(RuntimeError):
            self.create(fake, loader, image_url="https://cdn.example.com/soup.png")
        self.assertEqual(len(fake.calls), 1)

    def test_no_image_url_is_unchanged(self):
        for value in [None, "", "   "]:
            with self.subTest(value=value):
                fake = FakePaprika()
                result = self.create(fake, lambda url: self.fail("loader must not run"), image_url=value)
                self.assertNotIn("photo", result)
                self.assertEqual(len(fake.calls), 1)


class ToolSurfaceTests(unittest.TestCase):
    def test_server_create_recipe_takes_image_url_and_no_new_write_tools(self):
        import asyncio
        from paprika_mcp import server

        tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
        self.assertIn("image_url", tools["create_recipe"].parameters["properties"])
        self.assertFalse(any("photo" in name for name in tools), sorted(tools))

    def test_server_passes_image_url_through(self):
        from paprika_mcp import server

        seen = {}

        class FakeClient:
            def create_recipe(self, *args, **kwargs):
                seen.update(kwargs)
                return {"result": True}

        fn = getattr(server.create_recipe, "fn", server.create_recipe)
        with patch.object(server, "_client", return_value=FakeClient()):
            fn("Soup", image_url="https://cdn.example.com/a.jpg")
            self.assertEqual(seen["image_url"], "https://cdn.example.com/a.jpg")
            fn("Soup")
            self.assertIsNone(seen["image_url"])


if __name__ == "__main__":
    unittest.main()
