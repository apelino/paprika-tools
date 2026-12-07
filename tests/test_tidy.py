"""Tidy script: proposals, approvals, guarded writes and rollback, against a fake Paprika."""

import copy
import csv
import gzip
import json
import tempfile
import unittest
import uuid
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import httpx

from paprika_mcp import tidy
from paprika_mcp.client import TIDY_FIELDS, PaprikaClient


def recipe(**overrides):
    base = {
        "uid": "R1", "name": "Soup", "ingredients": "1 cup water", "directions": "Boil.",
        "prep_time": "", "cook_time": "", "total_time": "", "notes": "", "categories": ["C"],
        "source": "site", "source_url": "https://example.com", "photo": "p.jpg", "photo_hash": "PH",
        "rating": 0, "in_trash": False, "hash": "h0", "servings": "4",
    }
    base.update(overrides)
    return base


def proposals(*recipes, issues=()):
    return tidy.build_proposals(list(recipes), list(issues))


def by_type(result, fix_type):
    return [f for f in result["fixes"] if f.fix_type == fix_type]


class FakePaprika:
    """Stores recipes; GET adds a fresh photo_url and the live-only photo fields, like Paprika."""

    def __init__(self, recipes):
        self.store = {r["uid"]: {**copy.deepcopy(r), "image_url": "", "photo_large": None} for r in recipes}
        self.posts = []
        self.on_post = None
        self.mutate_after_post = None

    def request(self, method, url, **kwargs):
        uid = url.rstrip("/").split("/")[-1]
        req = httpx.Request(method, url)
        if method == "GET":
            rec = self.store.get(uid)
            body = {**copy.deepcopy(rec), "photo_url": f"https://s3/{uuid.uuid4()}"} if rec else None
            return httpx.Response(200, json={"result": body}, request=req)
        posted = json.loads(gzip.decompress(kwargs["files"]["data"][1]))
        if self.on_post:
            self.on_post(posted)
        self.posts.append(posted)
        stored = {k: v for k, v in posted.items() if k != "photo_url"}
        if self.mutate_after_post:
            stored.update(self.mutate_after_post)
        self.store[uid] = stored
        return httpx.Response(200, json={"result": True}, request=req)


class ProposalTests(unittest.TestCase):
    def test_total_time_tier1_and_zero_goes_to_tier2(self):
        r = proposals(recipe(uid="A", prep_time="15 mins", cook_time="1 hr"),
                      recipe(uid="B", prep_time="20 mins", cook_time="0 mins"),
                      recipe(uid="C", prep_time="10 min", cook_time="10-15 minutes"),
                      recipe(uid="D", prep_time="10 min", cook_time="5 min", total_time="20 min"))
        t1 = by_type(r, "total_time_sum")
        self.assertEqual([(f.recipe_uid, f.old_value, f.new_value, f.tier) for f in t1],
                         [("A", "", "1 hr 15 min", 1)])
        t2 = by_type(r, "time_wrong")
        self.assertEqual([(f.recipe_uid, f.new_value, f.tier) for f in t2], [("B", "20 min", 2)])

    def test_total_less_than_prep_plus_cook_is_tier2(self):
        r = proposals(recipe(prep_time="20 min", cook_time="45 min", total_time="45 min"))
        [f] = by_type(r, "time_wrong")
        self.assertEqual((f.old_value, f.new_value, f.tier), ("45 min", "1 hr 5 min", 2))

    def test_junk_exact_lines_only(self):
        ing = "PRINT\n1 cup flour\nPRINT this\n  ADVERTISEMENT  \nprint\n2 eggs"
        r = proposals(recipe(ingredients=ing))
        junk = by_type(r, "junk_line")
        self.assertEqual([(f.start, f.end, f.old_value) for f in junk],
                         [(1, 1, "PRINT"), (4, 4, "  ADVERTISEMENT  ")])

    def test_junk_takes_one_blank_line_with_it(self):
        d = "Step one.\n\nADVERTISEMENT\n\nStep two.\n\nClick to mark this step as completed"
        r = proposals(recipe(directions=d))
        junk = by_type(r, "junk_line")
        self.assertEqual([(f.start, f.end) for f in junk], [(3, 4), (6, 7)])
        self.assertEqual(tidy.apply_edits(recipe(directions=d), junk)["directions"], "Step one.\n\nStep two.")

    def test_fraction_join(self):
        ing = "cups cereal\n1/2\nteaspoon salt\n2½\npounds beef\n1/4\n2 eggs"
        r = proposals(recipe(ingredients=ing))
        joins = by_type(r, "fraction_join")
        self.assertEqual([(f.old_value, f.new_value) for f in joins],
                         [("1/2\nteaspoon salt", "1/2 teaspoon salt"), ("2½\npounds beef", "2½ pounds beef")])

    def test_split_keeps_every_character(self):
        text = ("Preheat oven to 350°F. Mix 1 tsp. salt with flour. Add 2 oz. butter and stir. "
                "Cover and chill.Do ahead: keeps 2 days. Serve.")
        r = proposals(recipe(directions=text))
        [f] = by_type(r, "directions_split")
        steps = f.new_value.split("\n\n")
        self.assertEqual(steps, ["Preheat oven to 350°F.", "Mix 1 tsp. salt with flour.",
                                 "Add 2 oz. butter and stir.", "Cover and chill.",
                                 "Do ahead: keeps 2 days.", "Serve."])
        self.assertEqual(f.tier, 1)
        self.assertEqual("".join(steps).replace(" ", ""), text.replace(" ", ""))

    def test_split_needs_three_sentences_and_one_paragraph(self):
        r = proposals(recipe(uid="A", directions="Mix. Bake."),
                      recipe(uid="B", directions="Mix it. Bake it.\n\nServe it. Eat it. Enjoy it."))
        self.assertEqual(by_type(r, "directions_split"), [])

    def test_stray_comma_split_is_tier2(self):
        r = proposals(recipe(directions="Toast pecans. Cool., In a pan, heat cream. Stir."))
        self.assertEqual(by_type(r, "directions_split"), [])
        [f] = by_type(r, "directions_split_punct")
        self.assertEqual(f.new_value, "Toast pecans.\n\nCool.\n\nIn a pan, heat cream.\n\nStir.")
        self.assertEqual(f.tier, 2)

    def test_duplicate_list(self):
        first = ["FOR THE CRUST", "1 cup flour", "1 medium onion, diced", "2 eggs", "1 tsp salt", "3 tbsp water"]
        second = ["For the crust", "1 cup flour", "1 medium onion, diced", "2 eggs", "1 tsp salt", "3 tbsp water"]
        r = proposals(recipe(ingredients="\n".join(first + second)))
        [f] = by_type(r, "duplicate_list")
        self.assertEqual((f.start, f.end, f.new_value, f.tier), (7, 12, "", 2))

    def test_gluten_free_list_price_checkbox_see_notes_multi(self):
        ing = "\n".join([
            "1 cup flour ($0.20)", "1 pepper (diced, $1.50)", "▢ 2 eggs", "1 cup oats (see notes)",
            "2 large eggs and 1 egg white", "Rivels", "2 cups flour", "Gluten Free Rivels", "2 cups GF flour",
            "1 TB water",
        ])
        r = proposals(recipe(ingredients=ing))
        got = {(f.fix_type, f.old_value, f.new_value) for f in r["fixes"]}
        self.assertIn(("price_suffix", "1 cup flour ($0.20)", "1 cup flour"), got)
        self.assertIn(("price_suffix", "1 pepper (diced, $1.50)", "1 pepper (diced)"), got)
        self.assertIn(("checkbox_prefix", "▢ 2 eggs", "2 eggs"), got)
        self.assertIn(("see_notes", "1 cup oats (see notes)", "1 cup oats"), got)
        self.assertIn(("multi_ingredient", "2 large eggs and 1 egg white", "2 large eggs\n1 egg white"), got)
        self.assertIn(("gluten_free_list", "Gluten Free Rivels\n2 cups GF flour\n1 TB water", ""), got)
        self.assertTrue(all(f.tier == 2 for f in r["fixes"]))

    def test_plus_amounts_are_not_multi_ingredient(self):
        r = proposals(recipe(ingredients="1/4 cup plus 2 tablespoons sugar\n16 skewers , 25 - 30cm"))
        self.assertEqual(by_type(r, "multi_ingredient"), [])

    def test_article_pages_are_ignored(self):
        issues = [{"uid": "R1", "name": "Soup", "source": "x", "problem": "ingredients: none"}]
        r = proposals(recipe(prep_time="5 min", cook_time="5 min", ingredients="PRINT"), issues=issues)
        self.assertEqual(r["fixes"], [])
        self.assertIn("R1", r["articles"])

    def test_only_allowed_fields_are_proposed(self):
        r = proposals(recipe(prep_time="5 min", cook_time="5 min", ingredients="PRINT\n1/2\ncup milk ($0.10)"))
        self.assertTrue(r["fixes"])
        self.assertTrue(all(f.field in TIDY_FIELDS for f in r["fixes"]))


class ApplyEditsTests(unittest.TestCase):
    def test_several_edits_on_one_field(self):
        rec = recipe(ingredients="PRINT\n1/2\ncup milk\n1 egg ($0.10)")
        fixes = proposals(rec)["fixes"]
        out = tidy.apply_edits(rec, fixes)
        self.assertEqual(out["ingredients"], "1/2 cup milk\n1 egg")

    def test_wrong_old_text_refused(self):
        rec = recipe(ingredients="PRINT\n1 egg")
        [f] = proposals(rec)["fixes"]
        with self.assertRaises(ValueError):
            tidy.apply_edits(recipe(ingredients="1 egg\nPRINT"), [f])

    def test_forbidden_field_refused(self):
        bad = tidy.Fix("x", "R1", "Soup", "name", "junk_line", "p", 1, 0, 0, "Soup", "Stew")
        with self.assertRaises(ValueError):
            tidy.apply_edits(recipe(), [bad])


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.rec = recipe(prep_time="5 min", cook_time="5 min", ingredients="PRINT\n1 egg ($0.10)")
        self.fixes = proposals(self.rec)["fixes"]
        self.rows = [f.row() for f in self.fixes]

    def test_blank_and_no_are_not_applied(self):
        self.rows[0]["approved"] = "no"
        self.assertEqual(tidy.approved_fixes(self.rows, self.fixes), [])

    def test_yes_is_applied(self):
        self.rows[0]["approved"] = " Yes "
        self.assertEqual([f.fix_id for f in tidy.approved_fixes(self.rows, self.fixes)], [self.fixes[0].fix_id])

    def test_other_marks_refused(self):
        self.rows[0]["approved"] = "maybe"
        with self.assertRaises(tidy.Refused):
            tidy.approved_fixes(self.rows, self.fixes)

    def test_edited_values_refused(self):
        self.rows[0]["approved"] = "yes"
        self.rows[0]["new_value"] = "something else"
        with self.assertRaises(tidy.Refused):
            tidy.approved_fixes(self.rows, self.fixes)

    def test_other_field_refused(self):
        self.rows[0]["approved"] = "yes"
        self.rows[0]["field"] = "name"
        with self.assertRaisesRegex(tidy.Refused, "not one tidy may change"):
            tidy.approved_fixes(self.rows, self.fixes)

    def test_unknown_fix_refused(self):
        self.rows[0]["approved"] = "yes"
        self.rows[0]["fix_id"] = "R1:ingredients:junk_line:99"
        with self.assertRaises(tidy.Refused):
            tidy.approved_fixes(self.rows, self.fixes)

    def test_existing_approvals_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "approvals.csv"
            written = tidy.write_approvals(path, self.fixes)
            self.assertEqual(written, path)
            rows = tidy.read_approvals(path)
            rows[0]["approved"] = "yes"
            with path.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=tidy.APPROVAL_COLUMNS)
                w.writeheader()
                w.writerows(rows)
            again = tidy.write_approvals(path, self.fixes)
            self.assertEqual(again.name, "approvals-proposed.csv")
            self.assertEqual(tidy.read_approvals(path)[0]["approved"], "yes")


class ClientGuardTests(unittest.TestCase):
    def run_client(self, fake, fn):
        client = PaprikaClient(token="t")
        with patch("paprika_mcp.client.httpx.request", side_effect=fake.request):
            return fn(client)

    def live(self, fake, uid="R1"):
        return self.run_client(fake, lambda c: c.get_recipe(uid))

    def test_writes_only_the_field_after_logging_rollback(self):
        fake = FakePaprika([recipe()])
        with tempfile.TemporaryDirectory() as tmp:
            rb = Path(tmp) / "rollback.jsonl"
            fake.on_post = lambda posted: self.assertTrue(rb.exists() and rb.read_text().strip())
            live = self.live(fake)
            result = self.run_client(fake, lambda c: c.tidy_recipe_fields(
                "R1", {"total_time": "10 min"}, expected=live, rollback_path=rb))
            entry = json.loads(rb.read_text())
        self.assertTrue(result["result"])
        self.assertEqual(fake.store["R1"]["total_time"], "10 min")
        self.assertEqual(entry["record"]["total_time"], "")
        self.assertEqual(entry["record"]["name"], "Soup")
        [posted] = fake.posts
        self.assertEqual({k for k in posted if posted[k] != live.get(k)} - {"photo_url"}, {"total_time", "hash"})

    def test_other_fields_refused_without_any_request(self):
        fake = FakePaprika([recipe()])
        for field in ("name", "categories", "source", "photo", "notes", "rating", "in_trash", "prep_time"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    self.run_client(fake, lambda c: c.tidy_recipe_fields(
                        "R1", {field: "x"}, expected=recipe(), rollback_path=Path(tmp) / "rb"))
        self.assertEqual(fake.posts, [])

    def test_drift_refused_before_post(self):
        fake = FakePaprika([recipe()])
        stale = {**self.live(fake), "notes": "old"}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "changed since"):
                self.run_client(fake, lambda c: c.tidy_recipe_fields(
                    "R1", {"total_time": "1 min"}, expected=stale, rollback_path=Path(tmp) / "rb"))
            self.assertFalse((Path(tmp) / "rb").exists())
        self.assertEqual(fake.posts, [])

    def test_unexpected_change_after_write_raises(self):
        fake = FakePaprika([recipe()])
        fake.mutate_after_post = {"name": "Changed"}
        live = self.live(fake)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "changed outside total_time: name"):
                self.run_client(fake, lambda c: c.tidy_recipe_fields(
                    "R1", {"total_time": "1 min"}, expected=live, rollback_path=Path(tmp) / "rb"))

    def test_trash_refused(self):
        fake = FakePaprika([recipe(in_trash=True)])
        live = self.live(fake)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "trash"):
                self.run_client(fake, lambda c: c.tidy_recipe_fields(
                    "R1", {"total_time": "1 min"}, expected=live, rollback_path=Path(tmp) / "rb"))
        self.assertEqual(fake.posts, [])


class CommandTests(unittest.TestCase):
    """dry-run, --apply and --rollback end to end against FakePaprika."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.recipes = [
            recipe(uid="A", name="Alpha", prep_time="5 min", cook_time="10 min"),
            recipe(uid="B", name="Beta", ingredients="PRINT\n1 egg"),
            recipe(uid="C", name="Gamma", prep_time="1 hr", cook_time="1 hr"),
        ]
        (self.dir / "recipes.json").write_text(json.dumps(self.recipes))
        with (self.dir / "issues.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["name", "uid", "source", "problem", "severity", "detail", "proposed_fix"])
            w.writeheader()
        self.args = Namespace(audit_dir=str(self.dir), snapshot=str(self.dir / "recipes.json"),
                              limit=0, uid=None, apply=False, rollback=False, delay=0)
        self.fake = FakePaprika(self.recipes)
        self.client = PaprikaClient(token="t")
        self.patch = patch("paprika_mcp.client.httpx.request", side_effect=self.fake.request)
        self.patch.start()
        with patch("builtins.print"):
            tidy.cmd_dry_run(self.args)

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def approve(self, *uids):
        path = self.dir / "approvals.csv"
        rows = tidy.read_approvals(path)
        for row in rows:
            if row["recipe_uid"] in uids:
                row["approved"] = "yes"
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=tidy.APPROVAL_COLUMNS)
            w.writeheader()
            w.writerows(rows)

    def apply(self):
        with patch("builtins.print"):
            return tidy.cmd_apply(self.args, client=self.client)

    def rollback(self, apply=False):
        self.args.apply = apply
        with patch("builtins.print"):
            return tidy.cmd_rollback(self.args, client=self.client)

    def test_dry_run_writes_files_and_makes_no_requests(self):
        self.assertEqual(self.fake.posts, [])
        rows = tidy.read_approvals(self.dir / "approvals.csv")
        self.assertEqual({r["recipe_uid"] for r in rows}, {"A", "B", "C"})
        self.assertTrue(all(r["approved"] == "" for r in rows))
        self.assertIn("Tier 1 examples", (self.dir / "tidy-preview.md").read_text())

    def test_nothing_applied_without_approval(self):
        self.assertEqual(self.apply(), 0)
        self.assertEqual(self.fake.posts, [])

    def test_applies_only_approved_rows(self):
        self.approve("A")
        self.assertEqual(self.apply(), 0)
        self.assertEqual([p["uid"] for p in self.fake.posts], ["A"])
        self.assertEqual(self.fake.store["A"]["total_time"], "15 min")
        self.assertEqual(self.fake.store["B"]["ingredients"], "PRINT\n1 egg")
        events = [json.loads(l)["action"] for l in (self.dir / "tidy-log.jsonl").read_text().splitlines()]
        self.assertIn("applied", events)
        # a second run skips the recipe instead of refusing it
        self.assertEqual(self.apply(), 0)
        self.assertEqual(len(self.fake.posts), 1)

    def test_several_fixes_for_one_recipe_are_one_write(self):
        self.recipes[1]["prep_time"], self.recipes[1]["cook_time"] = "5 min", "5 min"
        (self.dir / "recipes.json").write_text(json.dumps(self.recipes))
        self.fake.store["B"].update(prep_time="5 min", cook_time="5 min")
        with patch("builtins.print"):
            tidy.cmd_dry_run(self.args)
        self.approve("B")
        self.assertEqual(self.apply(), 0)
        [posted] = self.fake.posts
        self.assertEqual((posted["total_time"], posted["ingredients"]), ("10 min", "1 egg"))
        [entry] = [json.loads(l) for l in (self.dir / "rollback.jsonl").read_text().splitlines()]
        self.assertEqual(entry["fields"], ["ingredients", "total_time"])
        self.assertEqual(len(entry["fix_ids"]), 2)

    def test_limit_counts_only_pending_recipes(self):
        self.approve("A")
        self.apply()
        self.approve("A", "B", "C")
        self.args.limit = 1
        self.assertEqual(self.apply(), 0)
        self.assertEqual([p["uid"] for p in self.fake.posts], ["A", "B"])
        self.assertEqual(self.apply(), 0)
        self.assertEqual([p["uid"] for p in self.fake.posts], ["A", "B", "C"])

    def test_delay_waits_between_writes_only(self):
        self.approve("A", "B", "C")
        self.args.delay = 1.0
        with patch("paprika_mcp.tidy.time.sleep") as sleep:
            self.assertEqual(self.apply(), 0)
        self.assertEqual(len(self.fake.posts), 3)
        self.assertEqual(sleep.call_count, 2)
        sleep.assert_called_with(1.0)

    def test_recipe_tidied_with_other_fixes_is_refused(self):
        self.approve("A")
        self.apply()
        with (self.dir / "tidy-log.jsonl").open("a") as fh:
            fh.write(json.dumps({"action": "applied", "recipe_uid": "B", "fix_ids": ["other"]}) + "\n")
        self.approve("A", "B")
        self.assertEqual(self.apply(), 2)
        self.assertEqual(len(self.fake.posts), 1)

    def test_snapshot_drift_stops_the_whole_run(self):
        self.approve("A", "B", "C")
        self.fake.store["A"]["notes"] = "edited in the app"
        self.assertEqual(self.apply(), 1)
        self.assertEqual(self.fake.posts, [])
        log = (self.dir / "tidy-log.jsonl").read_text()
        self.assertIn("apply_stopped", log)
        self.assertIn("notes", log)

    def test_rollback_restores_with_guards(self):
        self.approve("A", "B")
        self.assertEqual(self.apply(), 0)
        self.assertEqual(self.rollback(apply=False), 0)
        self.assertEqual(len(self.fake.posts), 2)  # dry run wrote nothing
        self.assertEqual(self.rollback(apply=True), 0)
        self.assertEqual(self.fake.store["A"]["total_time"], "")
        self.assertEqual(self.fake.store["B"]["ingredients"], "PRINT\n1 egg")
        self.assertEqual(self.rollback(apply=True), 0)  # nothing left to restore
        self.assertEqual(len(self.fake.posts), 4)

    def test_rollback_refuses_if_recipe_changed_since(self):
        self.approve("A")
        self.apply()
        self.fake.store["A"]["name"] = "Renamed"
        self.assertEqual(self.rollback(apply=True), 1)
        self.assertEqual(len(self.fake.posts), 1)


class FileOptionTests(unittest.TestCase):
    def test_tier2_run_writes_only_its_own_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            recs = [recipe(prep_time="5 min", cook_time="5 min", ingredients="PRINT\n1 egg ($0.10)")]
            (d / "recipes.json").write_text(json.dumps(recs))
            (d / "issues.csv").write_text("name,uid,source,problem,severity,detail,proposed_fix\n")
            argv = ["--audit-dir", tmp, "--snapshot", str(d / "recipes.json"), "--tiers", "2",
                    "--approvals-file", str(d / "a2.csv"), "--log-file", str(d / "l2.jsonl"),
                    "--preview-file", str(d / "p2.md")]
            with patch("builtins.print"):
                self.assertEqual(tidy.main(argv), 0)
            self.assertEqual(sorted(p.name for p in d.iterdir()),
                             ["a2.csv", "issues.csv", "l2.jsonl", "p2.md", "recipes.json"])
            rows = tidy.read_approvals(d / "a2.csv")
            self.assertEqual([(r["fix_type"], r["tier"], r["approved"]) for r in rows], [("price_suffix", "2", "")])
            # a Tier 1 row slipped into a Tier 2 approvals file is refused at apply time
            t1 = [f for f in tidy.build_proposals(recs, [])["fixes"] if f.tier == 1][0].row()
            t1["approved"] = "yes"
            with (d / "a2.csv").open("a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=tidy.APPROVAL_COLUMNS).writerow(t1)
            with patch("builtins.print"):
                self.assertEqual(tidy.main(argv + ["--apply"]), 2)
            self.assertIn("apply_refused", (d / "l2.jsonl").read_text())


class NotAnMcpToolTests(unittest.TestCase):
    def test_servers_do_not_expose_tidy(self):
        root = Path(__file__).resolve().parent.parent / "paprika_mcp"
        for name in ("server.py", "remote.py", "tasks.py"):
            text = (root / name).read_text()
            self.assertNotIn("tidy", text, name)


if __name__ == "__main__":
    unittest.main()
