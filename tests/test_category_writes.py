import copy
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from paprika_mcp.client import BASE_URL, PaprikaClient

DESSERT = "418E4499-CEDC-40C1-A63C-56F7AC8DAE70-590-000000413962DD5F"
COOKIES = "D61026D1-23EE-42D0-BD40-1768EE756841-584-0000006BD279616B"
SOUP = "053A928B-9738-4420-962A-9674C0C01B20"
KIM = "9B28FD51-F98A-4B5E-9D6B-645789403E6B"


def category(uid, name, parent_uid=None, order_flag=0):
    return {"uid": uid, "order_flag": order_flag, "name": name,
            "parent_uid": parent_uid, "cookbook_uid": None}


class FakePaprika:
    """In-memory stand-in for the category and recipe sync endpoints."""

    def __init__(self):
        self.categories = [
            category(SOUP, "Soup"),
            category(DESSERT, "Dessert"),
            category(COOKIES, "Cookies", DESSERT),
            category(KIM, "Kim "),
        ]
        self.recipes = {
            "R1": {
                "uid": "R1", "name": "Gingersnaps", "ingredients": "flour\nginger",
                "directions": "Bake", "categories": [COOKIES], "cookbook_uid": None,
                "rating": 4, "photo_hash": "PHOTO", "hash": "old-hash",
                "created": "2023-04-15 22:13:11", "in_trash": False,
            }
        }
        self.calls = []
        self.accept_posts = True
        self.drop_category_posts = False
        self.mutate_on_recipe_post = None  # callable(recipe) -> recipe

    def __call__(self, method, url, **kwargs):
        path = url[len(BASE_URL):]
        body = None
        if "files" in kwargs:
            body = json.loads(gzip.decompress(kwargs["files"]["data"][1]))
        self.calls.append((method, path, body))
        req = httpx.Request(method, url)

        if path == "/v2/sync/categories/" and method == "GET":
            return httpx.Response(200, json={"result": copy.deepcopy(self.categories)}, request=req)
        if path == "/v2/sync/categories/" and method == "POST":
            if self.accept_posts and not self.drop_category_posts:
                for item in body:
                    self.categories = [c for c in self.categories if c["uid"] != item["uid"]]
                    if not item.get("deleted"):
                        self.categories.append(item)
            return httpx.Response(200, json={"result": self.accept_posts}, request=req)
        if path == "/v2/sync/recipes/" and method == "GET":
            stubs = [{"uid": r["uid"], "hash": r["hash"]} for r in self.recipes.values()]
            return httpx.Response(200, json={"result": stubs}, request=req)
        if path.startswith("/v2/sync/recipe/"):
            uid = path.split("/")[4]
            if method == "GET":
                return httpx.Response(200, json={"result": copy.deepcopy(self.recipes.get(uid))}, request=req)
            if self.accept_posts:
                stored = copy.deepcopy(body)
                if self.mutate_on_recipe_post:
                    stored = self.mutate_on_recipe_post(stored)
                self.recipes[uid] = stored
            return httpx.Response(200, json={"result": self.accept_posts}, request=req)
        raise AssertionError(f"unexpected request {method} {path}")

    def posts(self):
        return [c for c in self.calls if c[0] == "POST"]


class CategoryWriteTestCase(unittest.TestCase):
    def setUp(self):
        self.fake = FakePaprika()
        self.client = PaprikaClient(token="token")
        patcher = patch("paprika_mcp.client.httpx.request", side_effect=self.fake)
        patcher.start()
        self.addCleanup(patcher.stop)


class CreateCategoryTests(CategoryWriteTestCase):
    def test_posts_gzipped_array_with_full_record(self):
        result = self.client.create_category("  Main Dishes ")

        (method, path, body), = self.fake.posts()
        self.assertEqual((method, path), ("POST", "/v2/sync/categories/"))
        self.assertIsInstance(body, list)
        self.assertEqual(len(body), 1)
        record = body[0]
        self.assertEqual(set(record), {"uid", "name", "order_flag", "parent_uid", "cookbook_uid"})
        self.assertEqual(record["name"], "Main Dishes")
        self.assertIsNone(record["parent_uid"])
        self.assertIsNone(record["cookbook_uid"])
        self.assertEqual(record["order_flag"], 0)
        self.assertEqual(record["uid"], record["uid"].upper())
        self.assertEqual(len(record["uid"]), 36)
        self.assertEqual(result["category"], record)

    def test_multipart_field_is_named_data(self):
        captured = {}

        def spy(method, url, **kwargs):
            if method == "POST":
                captured.update(kwargs)
            return self.fake(method, url, **kwargs)

        with patch("paprika_mcp.client.httpx.request", side_effect=spy):
            self.client.create_category("Salads")
        self.assertEqual(list(captured["files"]), ["data"])
        self.assertEqual(captured["files"]["data"][1][:2], b"\x1f\x8b")
        self.assertEqual(captured["headers"], {"Authorization": "Bearer token"})

    def test_child_category_under_parent(self):
        result = self.client.create_category("Cakes", parent_uid=DESSERT)
        self.assertEqual(result["category"]["parent_uid"], DESSERT)

    def test_refuses_empty_name(self):
        for name in ("", "   ", None):
            with self.assertRaises(ValueError):
                self.client.create_category(name)
        self.assertEqual(self.fake.posts(), [])

    def test_refuses_duplicate_under_same_parent_ignoring_case_and_spaces(self):
        with self.assertRaises(ValueError):
            self.client.create_category("soup")
        with self.assertRaises(ValueError):
            self.client.create_category("Kim")  # existing name has a trailing space
        with self.assertRaises(ValueError):
            self.client.create_category("COOKIES", parent_uid=DESSERT)
        self.assertEqual(self.fake.posts(), [])

    def test_same_name_allowed_under_different_parent(self):
        self.client.create_category("Cookies")  # top level, while Dessert > Cookies exists
        self.assertEqual(len(self.fake.posts()), 1)

    def test_refuses_unknown_parent(self):
        with self.assertRaises(ValueError):
            self.client.create_category("Cakes", parent_uid="NOPE")
        self.assertEqual(self.fake.posts(), [])

    def test_raises_when_paprika_rejects(self):
        self.fake.accept_posts = False
        with self.assertRaises(RuntimeError):
            self.client.create_category("Salads")

    def test_raises_when_category_not_listed_after_post(self):
        self.fake.drop_category_posts = True
        with self.assertRaises(RuntimeError):
            self.client.create_category("Salads")


class RenameCategoryTests(CategoryWriteTestCase):
    def test_changes_only_the_name(self):
        before = next(c for c in self.fake.categories if c["uid"] == COOKIES)
        result = self.client.rename_category(COOKIES, "Cookies & Bars")

        (_, path, body), = self.fake.posts()
        self.assertEqual(path, "/v2/sync/categories/")
        self.assertEqual(body, [{**before, "name": "Cookies & Bars"}])
        self.assertEqual(result["old_name"], "Cookies")
        self.assertEqual(result["category"]["parent_uid"], DESSERT)

    def test_fixes_trailing_space(self):
        self.client.rename_category(KIM, "From Kim")
        self.assertEqual(self.fake.posts()[0][2][0]["name"], "From Kim")

    def test_refuses_empty_unknown_and_sibling_clash(self):
        with self.assertRaises(ValueError):
            self.client.rename_category(SOUP, "  ")
        with self.assertRaises(ValueError):
            self.client.rename_category("NOPE", "Anything")
        with self.assertRaises(ValueError):
            self.client.rename_category(SOUP, "dessert")
        self.assertEqual(self.fake.posts(), [])

    def test_case_only_rename_of_itself_is_allowed(self):
        self.client.rename_category(SOUP, "SOUP")
        self.assertEqual(len(self.fake.posts()), 1)

    def test_raises_if_saved_record_differs(self):
        original = self.fake.__call__

        def tamper(method, url, **kwargs):
            response = original(method, url, **kwargs)
            if method == "POST":
                for c in self.fake.categories:
                    if c["uid"] == SOUP:
                        c["order_flag"] = 9
            return response

        with patch("paprika_mcp.client.httpx.request", side_effect=tamper):
            with self.assertRaisesRegex(RuntimeError, "order_flag"):
                self.client.rename_category(SOUP, "Soups & Stews")


class SetRecipeCategoriesTests(CategoryWriteTestCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.rollback = Path(tmp.name) / "nested" / "rollback.jsonl"

    def rollback_lines(self):
        if not self.rollback.exists():
            return []
        return [json.loads(line) for line in self.rollback.read_text().splitlines()]

    def test_changes_only_categories_and_hash(self):
        before = copy.deepcopy(self.fake.recipes["R1"])
        result = self.client.set_recipe_categories("R1", [DESSERT, SOUP], rollback_path=self.rollback)

        (_, path, posted), = self.fake.posts()
        self.assertEqual(path, "/v2/sync/recipe/R1/")
        self.assertEqual(posted["categories"], [DESSERT, SOUP])
        self.assertNotEqual(posted["hash"], "old-hash")
        self.assertEqual(len(posted["hash"]), 64)
        for key in set(before) - {"categories", "hash"}:
            self.assertEqual(posted[key], before[key], key)
        self.assertEqual(set(posted), set(before))
        self.assertEqual(result["old"], [COOKIES])
        self.assertEqual(result["new"], [DESSERT, SOUP])

    def test_writes_rollback_line_before_posting(self):
        seen_at_post = []
        original = self.fake.__call__

        def spy(method, url, **kwargs):
            if method == "POST":
                seen_at_post.append(self.rollback_lines())
            return original(method, url, **kwargs)

        with patch("paprika_mcp.client.httpx.request", side_effect=spy):
            self.client.set_recipe_categories("R1", [SOUP], rollback_path=self.rollback)

        self.assertEqual(len(seen_at_post), 1)
        (line,) = seen_at_post[0]
        self.assertEqual(line["recipe_uid"], "R1")
        self.assertEqual(line["name"], "Gingersnaps")
        self.assertEqual(line["old"], [COOKIES])
        self.assertEqual(line["new"], [SOUP])
        self.assertIn("T", line["time"])

    def test_appends_one_line_per_change(self):
        self.client.set_recipe_categories("R1", [SOUP], rollback_path=self.rollback)
        self.client.set_recipe_categories("R1", [], rollback_path=self.rollback)
        lines = self.rollback_lines()
        self.assertEqual([(l["old"], l["new"]) for l in lines], [([COOKIES], [SOUP]), ([SOUP], [])])

    def test_refuses_unknown_category_without_posting_or_logging(self):
        with self.assertRaisesRegex(ValueError, "NOPE"):
            self.client.set_recipe_categories("R1", [SOUP, "NOPE"], rollback_path=self.rollback)
        self.assertEqual(self.fake.posts(), [])
        self.assertEqual(self.rollback_lines(), [])

    def test_refuses_names_instead_of_uids(self):
        with self.assertRaises(ValueError):
            self.client.set_recipe_categories("R1", ["Soup"], rollback_path=self.rollback)
        self.assertEqual(self.fake.posts(), [])

    def test_refuses_duplicates_and_non_list(self):
        with self.assertRaises(ValueError):
            self.client.set_recipe_categories("R1", [SOUP, SOUP], rollback_path=self.rollback)
        with self.assertRaises(ValueError):
            self.client.set_recipe_categories("R1", SOUP, rollback_path=self.rollback)
        self.assertEqual(self.fake.posts(), [])

    def test_refuses_missing_recipe(self):
        with self.assertRaises(ValueError):
            self.client.set_recipe_categories("R404", [SOUP], rollback_path=self.rollback)
        self.assertEqual(self.fake.posts(), [])
        self.assertEqual(self.rollback_lines(), [])

    def test_raises_if_another_field_changed(self):
        def mutate(recipe):
            recipe["rating"] = 0
            return recipe

        self.fake.mutate_on_recipe_post = mutate
        with self.assertRaisesRegex(RuntimeError, "rating"):
            self.client.set_recipe_categories("R1", [SOUP], rollback_path=self.rollback)
        self.assertEqual(self.rollback_lines()[0]["old"], [COOKIES])

    def test_raises_if_field_added_or_removed(self):
        def mutate(recipe):
            recipe.pop("photo_hash")
            return recipe

        self.fake.mutate_on_recipe_post = mutate
        with self.assertRaisesRegex(RuntimeError, "photo_hash"):
            self.client.set_recipe_categories("R1", [SOUP], rollback_path=self.rollback)

    def _re_sign_photo_url_on_every_read(self):
        """Mimic Paprika: each recipe GET returns a freshly signed photo_url."""
        original = self.fake.__call__
        reads = []

        def signing(method, url, **kwargs):
            response = original(method, url, **kwargs)
            if method == "GET" and "/v2/sync/recipe/" in url:
                data = response.json()
                if data["result"]:
                    reads.append(len(reads) + 1)
                    data["result"]["photo_url"] = (
                        "http://s3.amazonaws.com/uploads.paprikaapp.com/1/PHOTO.jpg"
                        f"?Expires={1796613000 + len(reads)}&Signature=sig{len(reads)}"
                    )
                return httpx.Response(200, json=data, request=response.request)
            return response

        return signing, reads

    def test_passes_when_only_photo_url_differs_between_reads(self):
        self.fake.recipes["R1"].update(photo="PHOTO.jpg", photo_large=None)
        signing, reads = self._re_sign_photo_url_on_every_read()
        with patch("paprika_mcp.client.httpx.request", side_effect=signing):
            result = self.client.set_recipe_categories("R1", [SOUP], rollback_path=self.rollback)
        self.assertEqual(len(reads), 2)  # before and after reads saw different links
        self.assertTrue(result["result"])
        self.assertEqual(self.fake.recipes["R1"]["categories"], [SOUP])

    def test_raises_if_photo_hash_differs_even_with_re_signed_photo_url(self):
        self.fake.recipes["R1"].update(photo="PHOTO.jpg", photo_large=None)

        def mutate(recipe):
            recipe["photo_hash"] = "OTHER"
            return recipe

        self.fake.mutate_on_recipe_post = mutate
        signing, _ = self._re_sign_photo_url_on_every_read()
        with patch("paprika_mcp.client.httpx.request", side_effect=signing):
            with self.assertRaisesRegex(RuntimeError, r"changed outside categories: photo_hash;"):
                self.client.set_recipe_categories("R1", [SOUP], rollback_path=self.rollback)

    def test_raises_if_photo_or_photo_large_differs(self):
        for field, new_value in (("photo", "OTHER.jpg"), ("photo_large", "LARGE.jpg")):
            with self.subTest(field=field):
                self.fake.recipes["R1"].update(photo="PHOTO.jpg", photo_large=None)

                def mutate(recipe, field=field, new_value=new_value):
                    recipe[field] = new_value
                    return recipe

                self.fake.mutate_on_recipe_post = mutate
                with self.assertRaisesRegex(RuntimeError, rf"changed outside categories: {field};"):
                    self.client.set_recipe_categories("R1", [SOUP], rollback_path=self.rollback)

    def test_raises_if_categories_not_applied(self):
        def mutate(recipe):
            recipe["categories"] = [COOKIES]
            return recipe

        self.fake.mutate_on_recipe_post = mutate
        with self.assertRaisesRegex(RuntimeError, "categories"):
            self.client.set_recipe_categories("R1", [SOUP], rollback_path=self.rollback)

    def test_raises_when_paprika_rejects(self):
        self.fake.accept_posts = False
        with self.assertRaises(RuntimeError):
            self.client.set_recipe_categories("R1", [SOUP], rollback_path=self.rollback)


UNUSED = "AAAAAAAA-0000-4000-8000-000000000001"
TRASH_ONLY = "AAAAAAAA-0000-4000-8000-000000000002"


class CategoryUsageTests(CategoryWriteTestCase):
    def test_maps_live_and_trashed_recipes(self):
        self.fake.recipes["R2"] = {"uid": "R2", "name": "Old Soup", "hash": "h2",
                                   "categories": [SOUP, COOKIES], "in_trash": True}
        usage = self.client.build_category_usage()
        self.assertEqual(usage, {COOKIES: ["Gingersnaps", "Old Soup (in trash)"],
                                 SOUP: ["Old Soup (in trash)"]})
        self.assertEqual(self.fake.posts(), [])

    def test_raises_if_a_listed_recipe_cannot_be_read(self):
        original = self.fake.__call__

        def vanish(method, url, **kwargs):
            if method == "GET" and url.endswith("/v2/sync/recipe/R1/"):
                return httpx.Response(200, json={"result": None}, request=httpx.Request(method, url))
            return original(method, url, **kwargs)

        with patch("paprika_mcp.client.httpx.request", side_effect=vanish):
            with self.assertRaisesRegex(RuntimeError, "R1"):
                self.client.build_category_usage()


class DeleteCategoryTests(CategoryWriteTestCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.protected = self.dir / "category-prep-verified.json"
        self.protected.write_text(json.dumps({"time": "t", "targets": {"Soups & Stews": SOUP,
                                                                       "Desserts": DESSERT}}))
        self.log = self.dir / "category-delete-log.jsonl"
        self.fake.categories += [category(UNUSED, "Old Stuff"), category(TRASH_ONLY, "Trash Only")]
        self.fake.recipes["R2"] = {"uid": "R2", "name": "Binned", "hash": "h2",
                                   "categories": [TRASH_ONLY], "in_trash": True}

    def delete(self, uid, usage=None):
        return self.client.delete_category(uid, usage, protected_path=self.protected, log_path=self.log)

    def log_lines(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def assert_refused(self, uid, pattern, usage=None):
        before = copy.deepcopy(self.fake.categories)
        with self.assertRaisesRegex(ValueError, pattern):
            self.delete(uid, usage)
        self.assertEqual(self.fake.posts(), [])
        self.assertEqual(self.log_lines(), [])
        self.assertEqual(self.fake.categories, before)

    def test_happy_path_logs_then_posts_deleted_record(self):
        record = next(c for c in self.fake.categories if c["uid"] == UNUSED)
        seen_at_post = []
        original = self.fake.__call__

        def spy(method, url, **kwargs):
            if method == "POST":
                seen_at_post.append(self.log_lines())
            return original(method, url, **kwargs)

        with patch("paprika_mcp.client.httpx.request", side_effect=spy):
            result = self.delete(UNUSED)

        (_, path, body), = self.fake.posts()
        self.assertEqual(path, "/v2/sync/categories/")
        self.assertEqual(body, [{**record, "deleted": True}])
        self.assertEqual(seen_at_post, [[{"time": seen_at_post[0][0]["time"], "action": "DELETE",
                                          "category": record}]])
        self.assertEqual(result["deleted"], record)
        self.assertNotIn(UNUSED, [c["uid"] for c in self.fake.categories])

    def test_uses_given_usage_map_without_rescanning(self):
        self.delete(UNUSED, usage={COOKIES: ["Gingersnaps"]})
        recipe_reads = [c for c in self.fake.calls if c[1].startswith("/v2/sync/recipe")]
        self.assertEqual(recipe_reads, [])
        self.assertEqual(len(self.fake.posts()), 1)

    def test_refuses_verified_target(self):
        self.assert_refused(SOUP, "target")

    def test_refuses_verified_target_even_if_unused(self):
        self.assert_refused(SOUP, "target", usage={})

    def test_refuses_when_protected_file_missing(self):
        self.protected.unlink()
        self.assert_refused(UNUSED, "cannot read protected targets")

    def test_refuses_category_used_by_live_recipe(self):
        self.protected.write_text(json.dumps({"targets": {}}))
        self.fake.categories = [c for c in self.fake.categories if c["uid"] != COOKIES]
        self.fake.categories.append(category(COOKIES, "Cookies"))  # top level, no children
        self.assert_refused(COOKIES, "Gingersnaps")

    def test_refuses_category_used_only_by_trashed_recipe(self):
        self.assert_refused(TRASH_ONLY, r"Binned \(in trash\)")

    def test_refuses_parent_of_another_category(self):
        self.protected.write_text(json.dumps({"targets": {}}))
        self.assert_refused(DESSERT, "parent of 'Cookies'", usage={})

    def test_refuses_unknown_uid(self):
        self.assert_refused("NOPE", "does not exist", usage={})

    def test_raises_if_still_listed_after_delete(self):
        self.fake.drop_category_posts = True
        with self.assertRaisesRegex(RuntimeError, "still listed"):
            self.delete(UNUSED, usage={})
        self.assertEqual(len(self.log_lines()), 1)

    def test_raises_if_another_category_changed(self):
        original = self.fake.__call__

        def tamper(method, url, **kwargs):
            response = original(method, url, **kwargs)
            if method == "POST":
                for c in self.fake.categories:
                    if c["uid"] == KIM:
                        c["name"] = "Changed"
            return response

        with patch("paprika_mcp.client.httpx.request", side_effect=tamper):
            with self.assertRaisesRegex(RuntimeError, KIM):
                self.delete(UNUSED, usage={})

    def test_raises_if_another_category_disappeared(self):
        original = self.fake.__call__

        def drop_kim(method, url, **kwargs):
            response = original(method, url, **kwargs)
            if method == "POST":
                self.fake.categories = [c for c in self.fake.categories if c["uid"] != KIM]
            return response

        with patch("paprika_mcp.client.httpx.request", side_effect=drop_kim):
            with self.assertRaisesRegex(RuntimeError, KIM):
                self.delete(UNUSED, usage={})

    def test_raises_when_paprika_rejects(self):
        self.fake.accept_posts = False
        with self.assertRaisesRegex(RuntimeError, "did not accept"):
            self.delete(UNUSED, usage={})


class ServerToolTests(unittest.TestCase):
    def test_delete_category_is_not_an_mcp_tool(self):
        from paprika_mcp import server

        self.assertFalse(hasattr(server, "delete_category"))
        self.assertFalse(hasattr(server, "build_category_usage"))
        self.assertNotIn("delete_category", Path(server.__file__).read_text())


    def test_tools_delegate_to_client(self):
        from paprika_mcp import server

        def unwrap(tool):
            return getattr(tool, "fn", tool)

        with patch.object(server, "_client") as make_client:
            client = make_client.return_value
            unwrap(server.create_category)("Salads", parent_uid=None)
            unwrap(server.rename_category)(SOUP, "Soups")
            unwrap(server.set_recipe_categories)("R1", [SOUP])
        client.create_category.assert_called_once_with(name="Salads", parent_uid=None)
        client.rename_category.assert_called_once_with(uid=SOUP, new_name="Soups")
        client.set_recipe_categories.assert_called_once_with(recipe_uid="R1", category_uids=[SOUP])


if __name__ == "__main__":
    unittest.main()
