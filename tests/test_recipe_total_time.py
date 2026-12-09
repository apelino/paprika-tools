"""create_recipe total time: payload builder and parser only; nothing is sent to Paprika."""

import gzip
import json
import unittest
from unittest.mock import patch

import httpx

from paprika_mcp.client import PaprikaClient, build_recipe_payload
from paprika_mcp.recipe_times import format_minutes, parse_minutes, total_from_prep_cook


class ParseMinutesTests(unittest.TestCase):
    def test_plain_durations(self):
        cases = {
            "15 min": 15, "9 mins": 9, "45 minutes": 45, "1 minute": 1, "20 m": 20,
            "10m": 10, "5mins": 5, "25 mins.": 25, "1 hr": 60, "6 hrs": 360,
            "2 hours": 120, "1 hour": 60, "1 h": 60, "1hr": 60,
            "1 hr 15 min": 75, "2 hrs 10 mins": 130, "1 hour 30 minutes": 90,
            "2hrs 10mins": 130, "1 hour and 5 minutes": 65, "1 hour, 5 minutes": 65,
            "1 1/2 hours": 90, "1/2 hour": 30, "1.5 hr": 90, "0 mins": 0, " 15 min ": 15,
            "15 MIN": 15,
        }
        for text, minutes in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_minutes(text), minutes)

    def test_refuses_anything_not_plain(self):
        for text in ["", None, "20", "30", "about 1 hour", "10-15 minutes",
                     "10 minutes to 15 minutes", "1 1/2 to 2 hours", "up to 2 days",
                     "1 day", "0 mins resting time", "5 minutes inactive time",
                     "2 hours (plus time to cool)", "45 minutes plus overnight soaking",
                     "less than 30 minutes", "Total time: 30 minutes", "15 min 1 hr",
                     "10 min 5 min", "1.33 hr", "1 1/3 min"]:
            with self.subTest(text=text):
                self.assertIsNone(parse_minutes(text))

    def test_format(self):
        self.assertEqual(format_minutes(25), "25 min")
        self.assertEqual(format_minutes(60), "1 hr")
        self.assertEqual(format_minutes(375), "6 hr 15 min")

    def test_total_from_prep_cook(self):
        self.assertEqual(total_from_prep_cook("15 min", "10 min"), "25 min")
        self.assertEqual(total_from_prep_cook("15 mins", "6 hrs"), "6 hr 15 min")
        self.assertEqual(total_from_prep_cook("0 mins", "20 minutes"), "20 min")
        self.assertEqual(total_from_prep_cook("0 mins", "0 mins"), "")
        self.assertEqual(total_from_prep_cook("15 min", ""), "")
        self.assertEqual(total_from_prep_cook("", "10 min"), "")
        self.assertEqual(total_from_prep_cook("10-15 minutes", "20 min"), "")


class BuildRecipePayloadTests(unittest.TestCase):
    def test_total_is_prep_plus_cook(self):
        recipe = build_recipe_payload("Soup", prep_time="15 mins", cook_time="1 hr 10 min")
        self.assertEqual(recipe["total_time"], "1 hr 25 min")
        self.assertEqual(recipe["prep_time"], "15 mins")
        self.assertEqual(recipe["cook_time"], "1 hr 10 min")

    def test_given_total_wins(self):
        recipe = build_recipe_payload("Soup", prep_time="15 min", cook_time="10 min",
                                      total_time=" 45 minutes ")
        self.assertEqual(recipe["total_time"], "45 minutes")

    def test_given_total_without_prep_or_cook(self):
        recipe = build_recipe_payload("Soup", total_time="2 hours (plus chilling)")
        self.assertEqual(recipe["total_time"], "2 hours (plus chilling)")

    def test_blank_when_not_computable(self):
        for prep, cook in [("", ""), ("15 min", ""), ("", "10 min"),
                           ("about 10 minutes", "20 min"), ("10-15 minutes", "20 min")]:
            with self.subTest(prep=prep, cook=cook):
                self.assertEqual(build_recipe_payload("Soup", prep_time=prep, cook_time=cook)["total_time"], "")

    def test_rest_of_record_unchanged(self):
        recipe = build_recipe_payload(
            " Soup ", "2 carrots", "Simmer", "desc", "note", "4", "15 min", "10 min",
            ["CAT"], "BOOK", "Site", "https://example.com/soup",
        )
        expected = {
            "name": "Soup", "ingredients": "2 carrots", "directions": "Simmer",
            "description": "desc", "notes": "note", "nutritional_info": "", "servings": "4",
            "servings_min": None, "servings_max": None, "difficulty": "",
            "prep_time": "15 min", "prep_minutes": None, "cook_time": "10 min",
            "cook_minutes": None, "total_time": "25 min", "total_minutes": None,
            "nutrition": None, "metadata_version": None, "rating": 0,
            "categories": ["CAT"], "cookbook_uid": "BOOK", "source": "Site",
            "source_url": "https://example.com/soup", "image_url": "", "photo": "",
            "photo_hash": "", "photo_large": None, "photo_url": None,
            "on_favorites": False, "on_grocery_list": None, "in_trash": False,
            "is_pinned": False, "scale": None,
        }
        for key, value in expected.items():
            self.assertEqual(recipe[key], value, key)
        self.assertEqual(set(recipe), set(expected) | {"uid", "hash", "created"})
        self.assertEqual(recipe["uid"], recipe["uid"].upper())
        self.assertEqual(len(recipe["hash"]), 64)

    def test_blank_name_refused(self):
        with self.assertRaises(ValueError):
            build_recipe_payload("  ")


class CreateRecipeSendsTotalTests(unittest.TestCase):
    """create_recipe with the HTTP layer mocked: checks what would be posted."""

    def _create(self, **kwargs):
        calls = []

        def request(method, url, **kw):
            calls.append((method, url, kw))
            return httpx.Response(200, json={"result": True}, request=httpx.Request(method, url))

        client = PaprikaClient(token="token")
        with patch("paprika_mcp.client.httpx.request", side_effect=request):
            result = client.create_recipe("Soup", **kwargs)
        self.assertEqual(len(calls), 1)
        posted = json.loads(gzip.decompress(calls[0][2]["files"]["data"][1]))
        self.assertEqual(posted, result["recipe"])
        return posted

    def test_posts_computed_total(self):
        self.assertEqual(self._create(prep_time="20 mins", cook_time="25 mins")["total_time"], "45 min")

    def test_posts_given_total(self):
        self.assertEqual(self._create(total_time="45 minutes")["total_time"], "45 minutes")

    def test_positional_arguments_unchanged(self):
        calls = []

        def request(method, url, **kw):
            calls.append(kw)
            return httpx.Response(200, json={"result": True}, request=httpx.Request(method, url))

        client = PaprikaClient(token="token")
        with patch("paprika_mcp.client.httpx.request", side_effect=request):
            client.create_recipe("Soup", "i", "d", "desc", "n", "4", "5 min", "5 min",
                                 ["C"], "BOOK", "S", "U")
        posted = json.loads(gzip.decompress(calls[0]["files"]["data"][1]))
        self.assertEqual((posted["cookbook_uid"], posted["source"], posted["source_url"],
                          posted["total_time"]), ("BOOK", "S", "U", "10 min"))


class ToolSignatureTests(unittest.TestCase):
    def test_mcp_tools_accept_total_time(self):
        import inspect
        import os

        from paprika_mcp import server

        with patch.dict(os.environ, {"PAPRIKA_MCP_SECRET": "test-secret-that-is-long-enough-for-oauth"}):
            from paprika_mcp import remote

        for module in (server, remote):
            fn = getattr(module.create_recipe, "fn", module.create_recipe)
            params = list(inspect.signature(fn).parameters)
            # Only the local server fetches photos (image_url); the hosted one does not.
            photo = ["image_url"] if module is server else []
            self.assertEqual(params, [
                "name", "ingredients", "directions", "description", "notes", "servings",
                "prep_time", "cook_time", "categories", "cookbook_uid", "source",
                "source_url", "total_time", *photo,
            ], module.__name__)


if __name__ == "__main__":
    unittest.main()
