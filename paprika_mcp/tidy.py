"""Recipe tidy: client-only, guarded fixes to total time, ingredients and directions.

Not an MCP tool, and not imported by server.py or remote.py. Run it with
scripts/tidy_recipes.py:

    (no flags)               Dry run. Builds every proposed fix from the
                             snapshot, writes approvals.csv (only if no row is
                             approved yet) and tidy-preview.md. No Paprika calls.
    --apply [--limit N]      Writes only rows marked approved = yes, after
                             re-checking each live recipe against the snapshot.
    --rollback [--uid U]     Shows what rollback.jsonl would restore.
    --rollback --apply       Restores, with the same guards.

Only total_time, ingredients and directions can change (client.TIDY_FIELDS).
Never deletes, creates or trashes a recipe.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .client import TIDY_FIELDS
from .recipe_times import parse_minutes, total_from_prep_cook

AUDIT_DIR = Path.home() / "claude-home" / "recipe-audit"
SNAPSHOT_PATH = Path.home() / "claude-home" / "recipe-snapshot" / "recipes.json"

# Fields the snapshot left out on purpose (snapshot-info.json "fields_removed").
# They cannot be compared with the snapshot; the client still compares them
# between the live read and the re-read after the write (except photo_url).
SNAPSHOT_REMOVED = {"photo_url", "image_url", "photo_large"}

APPROVAL_COLUMNS = ["fix_id", "recipe_uid", "recipe_name", "field", "problem",
                    "old_value", "new_value", "tier", "lines", "fix_type", "approved"]
APPROVED_YES = {"yes"}
APPROVED_NO = {"", "no"}

# Website junk lines deleted in Tier 1. A line is junk only when, after
# trimming surrounding spaces, it equals one of these exactly (case included).
# audit = the exact text appears in issues.csv; "same kind" = the same
# scaling-button junk the audit counted, in a spelling the audit missed.
JUNK_LINES = {
    "ingredients": {
        "PRINT": "audit",
        "Ingredients Save Recipe": "audit",
        "ADVERTISEMENT": "audit",
        "1x 2x 3x": "audit",
        "1X 2X 3X": "audit",
        "INGREDIENTS": "audit",
        "0.5X 1X 2X 3X": "same kind as the audit's 1x 2x 3x scaling buttons",
        "½ 1x 2x": "same kind as the audit's 1x 2x 3x scaling buttons",
    },
    "directions": {
        "ADVERTISEMENT": "audit",
        "Click To Mark Complete": "audit",
        "Click to mark this step as completed": "audit",
        "INSTRUCTIONS": "audit",
    },
}

ARTICLE_PROBLEMS = {"ingredients: none", "directions: missing"}

FIX_TYPES = {
    # tier 1
    "total_time_sum": (1, "Total time = prep + cook"),
    "junk_line": (1, "Delete website junk line"),
    "fraction_join": (1, "Join stray fraction with its line"),
    "directions_split": (1, "Split one-paragraph directions into steps"),
    # tier 2
    "duplicate_list": (2, "Duplicated ingredient list"),
    "name_only_block": (2, "Name-only copy of the ingredient list"),
    "gluten_free_list": (2, "Alternate gluten-free ingredient list"),
    "multi_ingredient": (2, "Line holding several ingredients"),
    "see_notes": (2, "\"See notes\" pointer"),
    "price_suffix": (2, "Budget Bytes price suffix"),
    "checkbox_prefix": (2, "Checkbox character before ingredient"),
    "directions_split_punct": (2, "Split one-paragraph directions, dropping stray commas"),
    "time_wrong": (2, "Stated times look wrong"),
}

FRACTION = r"(?:[½⅓⅔¼¾⅛⅜⅝⅞⅕]|\d+/\d+)"
LONE_FRACTION = re.compile(rf"^\s*(?:\d+\s*)?{FRACTION}\s*$")
HAS_QTY = re.compile(r"^\s*[\d½⅓⅔¼¾⅛⅜⅝⅞⅕]")


@dataclass
class Fix:
    fix_id: str
    recipe_uid: str
    recipe_name: str
    field: str
    fix_type: str
    problem: str
    tier: int
    start: int  # first line (1-based) of the field it replaces; 0 for total_time
    end: int    # last line, inclusive
    old_value: str
    new_value: str

    @property
    def lines(self) -> str:
        if self.field == "total_time":
            return ""
        return str(self.start) if self.start == self.end else f"{self.start}-{self.end}"

    def row(self) -> dict:
        return {"fix_id": self.fix_id, "recipe_uid": self.recipe_uid, "recipe_name": self.recipe_name,
                "field": self.field, "problem": self.problem, "old_value": self.old_value,
                "new_value": self.new_value, "tier": str(self.tier), "lines": self.lines,
                "fix_type": self.fix_type, "approved": ""}


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------

def _norm(text: str) -> str:
    """Lowercase, drop parentheticals and trailing punctuation, collapse spaces."""
    s = re.sub(r"\([^()]*\)", " ", text.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(" ,.;:*-")


_ABBREVIATIONS = {"approx", "oz", "tsp", "tbsp", "lb", "lbs", "min", "mins", "hr", "hrs", "dr",
                  "mr", "mrs", "ms", "st", "no", "vs", "e.g", "i.e", "pkg", "qt", "pt", "fl",
                  "sq", "ca", "c", "t", "etc"}
_SPACE_BOUNDARY = re.compile(r"(?<=[.!?])( )(?=[\"“(]?[A-Z])")
_TIGHT_BOUNDARY = re.compile(r"(?<=[a-z]{2}[.!?])(?=[A-Z][a-z])")


def split_sentences(paragraph: str) -> list[tuple[str, str]]:
    """Split a paragraph at sentence ends without changing any character.

    Returns (sentence, separator) pairs; joining sentence + separator for
    every pair gives back the paragraph exactly. Splits at ". " (or ! ?)
    before a capital, skipping common abbreviations and initials, and where a
    line break was lost ("later on.Put", no space between).
    """
    cuts: list[tuple[int, int]] = []
    for m in _SPACE_BOUNDARY.finditer(paragraph):
        word = re.search(r"([A-Za-z.]+)[.!?]$", paragraph[:m.start()])
        if word and paragraph[max(0, word.start() - 1):word.start()] not in ("°", "º"):
            w = word.group(1).rstrip(".").lower()
            if w in _ABBREVIATIONS or re.fullmatch(r"[a-z]", w):
                continue
        cuts.append((m.start(), m.end()))
    for m in _TIGHT_BOUNDARY.finditer(paragraph):
        cuts.append((m.start(), m.start()))
    cuts.sort()
    parts, pos = [], 0
    for a, b in cuts:
        parts.append((paragraph[pos:a], paragraph[a:b]))
        pos = b
    parts.append((paragraph[pos:], ""))
    assert "".join(s + sep for s, sep in parts) == paragraph
    return parts


# --------------------------------------------------------------------------
# Proposal generation (pure: snapshot in, fixes out)
# --------------------------------------------------------------------------

class _Builder:
    def __init__(self, recipe: dict):
        self.recipe = recipe
        self.uid = recipe["uid"]
        self.name = recipe.get("name") or ""
        self.fixes: list[Fix] = []
        self.skipped: list[dict] = []
        self.taken: dict[str, list[tuple[int, int, str]]] = defaultdict(list)

    def add(self, field: str, fix_type: str, problem: str, start: int, end: int,
            old: str, new: str) -> None:
        for a, b, other in self.taken[field]:
            if start <= b and a <= end:
                self.skipped.append({"recipe_uid": self.uid, "recipe_name": self.name, "field": field,
                                     "fix_type": fix_type, "lines": f"{start}-{end}",
                                     "reason": f"overlaps {other}", "old_value": old})
                return
        tier = FIX_TYPES[fix_type][0]
        loc = "0" if field == "total_time" else str(start)
        fix_id = f"{self.uid}:{field}:{fix_type}:{loc}"
        self.fixes.append(Fix(fix_id, self.uid, self.name, field, fix_type, problem, tier,
                              start, end, old, new))
        self.taken[field].append((start, end, fix_id))


def _lines(recipe: dict, field: str) -> list[str]:
    return str(recipe.get(field) or "").split("\n")


def _total_time(b: _Builder, r: dict) -> None:
    prep_t, cook_t, total_t = r.get("prep_time") or "", r.get("cook_time") or "", r.get("total_time") or ""
    prep, cook = parse_minutes(prep_t), parse_minutes(cook_t)
    if prep is None or cook is None or prep + cook <= 0:
        return
    total = total_from_prep_cook(prep_t, cook_t)
    if not total_t.strip():
        if prep > 0 and cook > 0:
            b.add("total_time", "total_time_sum", f"total blank; prep {prep_t!r} + cook {cook_t!r}",
                  0, 0, total_t, total)
        else:
            zero = "prep" if prep == 0 else "cook"
            b.add("total_time", "time_wrong",
                  f"total blank and {zero} time is zero (prep {prep_t!r}, cook {cook_t!r}); "
                  f"check the zero before using prep + cook", 0, 0, total_t, total)
        return
    stated = parse_minutes(total_t)
    if stated is None or stated == 0:
        b.add("total_time", "time_wrong",
              f"total {total_t!r} is not a readable time; prep {prep_t!r} + cook {cook_t!r}",
              0, 0, total_t, total)
    elif stated < prep + cook:
        b.add("total_time", "time_wrong",
              f"total {total_t!r} is less than prep {prep_t!r} + cook {cook_t!r}", 0, 0, total_t, total)


def _junk(b: _Builder, r: dict, field: str) -> None:
    lines = _lines(r, field)
    patterns = JUNK_LINES[field]
    for i, line in enumerate(lines):
        if line.strip() not in patterns:
            continue
        start = end = i
        prev_blank = i == 0 or not lines[i - 1].strip()
        if prev_blank and i + 1 < len(lines) and not lines[i + 1].strip():
            end = i + 1
        elif i == len(lines) - 1 and i > 0 and not lines[i - 1].strip():
            start = i - 1
        old = "\n".join(lines[start:end + 1])
        b.add(field, "junk_line", f"website junk line {line.strip()!r}", start + 1, end + 1, old, "")


def _fractions(b: _Builder, r: dict) -> None:
    lines = _lines(r, "ingredients")
    for i, line in enumerate(lines[:-1]):
        nxt = lines[i + 1]
        if LONE_FRACTION.match(line) and nxt.strip() and re.match(r"^\s*[a-z]", nxt):
            new = f"{line.strip()} {nxt.strip()}"
            b.add("ingredients", "fraction_join", f"fraction {line.strip()!r} alone above {nxt.strip()!r}",
                  i + 1, i + 2, f"{line}\n{nxt}", new)


def _split_directions(b: _Builder, r: dict) -> None:
    text = str(r.get("directions") or "")
    if not text.strip() or "\n" in text.strip():
        return
    lines = text.split("\n")
    idx = next(i for i, l in enumerate(lines) if l.strip())
    line = lines[idx]
    lead = line[:len(line) - len(line.lstrip())]
    trail = line[len(line.rstrip()):]
    body = line.strip()
    if ".," in body:
        parts = split_sentences(re.sub(r"\.,(?= [A-Z])", ".", body))
        steps = [s for s, _ in parts]
        if len(steps) < 3:
            return
        new = lead + "\n\n".join(steps) + trail
        b.add("directions", "directions_split_punct",
              f"one paragraph, {len(steps)} sentences, with stray '.,' marks removed at the splits",
              idx + 1, idx + 1, line, new)
        return
    parts = split_sentences(body)
    if len(parts) < 3:
        return
    steps = [s for s, _ in parts]
    new = lead + "\n\n".join(steps) + trail
    b.add("directions", "directions_split", f"one paragraph, {len(steps)} sentences",
          idx + 1, idx + 1, line, new)


def _covered(line: str, earlier: list[str]) -> bool:
    n = _norm(line)
    if not n or n in earlier:
        return True
    segments = [s.strip(" ,.;:*-") for s in n.split(",") if s.strip(" ,.;:*-")]
    return all(any(seg == e or e.startswith(seg) or (len(seg) > 6 and seg in e) for e in earlier)
               for seg in segments)


def _duplicate_list(b: _Builder, r: dict) -> None:
    lines = _lines(r, "ingredients")
    n = len(lines)
    for i in range(1, n):
        tail = [l for l in lines[i:] if l.strip()]
        head = [l for l in lines[:i] if l.strip()]
        if len(tail) < 5 or len(tail) < 0.4 * len(head):
            return
        if not lines[i].strip():
            continue
        earlier = [_norm(l) for l in head]
        if all(_covered(l, earlier) for l in tail):
            old = "\n".join(lines[i:])
            exact = all(_norm(l) in earlier for l in tail)
            kind = "exact" if exact else "shortened"
            b.add("ingredients", "duplicate_list",
                  f"lines {i + 1}-{n} repeat the list above ({kind} copy, {len(tail)} lines)",
                  i + 1, n, old, "")
            return


def _name_only_block(b: _Builder, r: dict) -> None:
    lines = _lines(r, "ingredients")
    junk = JUNK_LINES["ingredients"]
    k = 0
    while k < len(lines) and lines[k].strip() and not HAS_QTY.match(lines[k]) and lines[k].strip() not in junk:
        k += 1
    if k < 3:
        return
    later = [_norm(l) for l in lines[k:] if HAS_QTY.match(l)]
    matched = [l for l in lines[:k] if _norm(l) and any(_norm(l) in x for x in later)]
    if len(matched) >= 3 and len(matched) >= 0.7 * k:
        b.add("ingredients", "name_only_block",
              f"first {k} lines are names only; {len(matched)} of them repeat lines with amounts below",
              1, k, "\n".join(lines[:k]), "")


def _gluten_free(b: _Builder, r: dict) -> None:
    lines = _lines(r, "ingredients")
    for i, line in enumerate(lines):
        s = line.strip()
        if (re.search(r"\bgluten[- ]?free\b", s, re.I) and not HAS_QTY.match(s)
                and len(s.split()) <= 6):
            j = i + 1
            while j < len(lines):
                t = lines[j].strip()
                if t.endswith(":") or re.match(r"(?i)^for\b", t) or (t.isupper() and not re.search(r"\d", t)):
                    break
                j += 1
            if j - i < 2:
                continue
            b.add("ingredients", "gluten_free_list",
                  f"alternate gluten-free list under {s!r} ({j - i - 1} lines)",
                  i + 1, j, "\n".join(lines[i:j]), "")
            return


_PRICE = r"\$\d+(?:\.\d+)?\**"


def _prices(b: _Builder, r: dict) -> None:
    for i, line in enumerate(_lines(r, "ingredients")):
        if "$" not in line:
            continue
        new = re.sub(rf"\s*\({_PRICE}\)", "", line)
        new = re.sub(rf",\s*{_PRICE}(?=\))", "", new)
        if "$" in new or new == line:
            continue
        b.add("ingredients", "price_suffix", "price after the ingredient", i + 1, i + 1, line, new)


_SEE = r"see (?:the )?(?:recipe |cook'?s |chef'?s? )?(?:notes?|tips?|recipe below|below|above|headnote)(?: #?\d+)?(?: below| above)?"


def _see_notes(b: _Builder, r: dict) -> None:
    notes = str(r.get("notes") or "").strip()
    where = "notes field is empty" if not notes else f"notes field has {len(notes)} characters"
    for i, line in enumerate(_lines(r, "ingredients")):
        if not re.search(r"(?i)\bsee\b", line) or not re.search(rf"(?i){_SEE}", line):
            continue
        new = line
        new = re.sub(r"(?i)\(\s*see notes?\s*,\s*", "(", new)               # "(see notes, $0.67)"
        new = re.sub(r"(?i)\s*\(\s*see\b[^()]*\)", "", new)                   # "(see note ...)"
        new = re.sub(r"(?i)\s*;\s*see\b[^();]*(?=\))", "", new)                # "(optional; see note)"
        new = re.sub(r"(?i)\s*\*+\s*see\b.*$", "", new)                        # "*see note below"
        new = re.sub(r"(?i)\s*[,;]\s*see\b[^()]*$", "", new)                    # ", see notes for ..."
        new = re.sub(r"(?i)\s*[-–,]\s*see\b[^()]*(?=\))", "", new)             # "(about 1 cup, see note)"
        new = re.sub(r"(?i)\s*[-–]\s*see\b[^()]*$", "", new)                    # " - see note"
        if new.rstrip().endswith(",") and not line.rstrip().endswith(","):
            new = new.rstrip().rstrip(",").rstrip()
        if new.count("(") != new.count(")") or new.count("(") > line.count("("):
            new = line
        if new == line or re.search(rf"(?i){_SEE}", new):
            b.skipped.append({"recipe_uid": b.uid, "recipe_name": b.name, "field": "ingredients",
                              "fix_type": "see_notes", "lines": str(i + 1),
                              "reason": "no safe automatic edit", "old_value": line})
            continue
        b.add("ingredients", "see_notes", f"points to notes; {where}", i + 1, i + 1, line, new)


_QTY_START = re.compile(r"^(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|[½⅓⅔¼¾⅛]|a pinch|pinch|dash)\b\s*", re.I)
_NOT_AN_INGREDIENT = {"each", "total", "of", "peeled", "cut", "chopped", "diced", "drained", "sliced",
                      "minced", "divided", "reserved", "can", "cans", "oz", "ounces", "quarts",
                      "l", "g", "pound", "pounds"}


def _multi_ingredient(b: _Builder, r: dict) -> None:
    for i, line in enumerate(_lines(r, "ingredients")):
        s = line.strip()
        if not _QTY_START.match(s):
            continue
        flat = re.sub(r"\([^()]*\)", "", s)
        if re.search(r"(?i)\b(plus|or|to|minus|with|in|from)\b\s+[\d½⅓⅔¼¾⅛]|\+", flat):
            continue
        segments = [seg.strip() for seg in re.split(r",|;|\s+and\s+(?=[\d½⅓⅔¼¾⅛])", flat) if seg.strip()]
        items = []
        for seg in segments:
            m = _QTY_START.match(seg)
            if not m:
                continue
            rest = re.sub(r"(?i)^(?:(?:cups?|tablespoons?|tbsp|teaspoons?|tsp|large|small|medium|whole)\b\s*)+",
                          "", seg[m.end():])
            word = re.match(r"([A-Za-z]{3,})\b", rest)
            if word and word.group(1).lower() not in _NOT_AN_INGREDIENT:
                items.append(seg)
        if len(items) < 2:
            continue
        parts = [p.strip().rstrip(",;").strip() for p in re.split(r",|;|\s+and\s+(?=[\d½⅓⅔¼¾⅛])", s)]
        parts = [p for p in parts if p]
        if len(parts) != len(segments):
            continue
        indent = line[:len(line) - len(line.lstrip())]
        b.add("ingredients", "multi_ingredient", f"{len(items)} ingredients on one line",
              i + 1, i + 1, line, "\n".join(indent + p for p in parts))


def _checkbox(b: _Builder, r: dict) -> None:
    for i, line in enumerate(_lines(r, "ingredients")):
        if line.lstrip().startswith("▢"):
            new = re.sub(r"^(\s*)▢\s*", r"\1", line)
            b.add("ingredients", "checkbox_prefix", "checkbox character copied from the site",
                  i + 1, i + 1, line, new)


def article_pages(issues: list[dict]) -> dict[str, dict]:
    """Recipes the audit found with no ingredients or no directions (article pages, empty records)."""
    pages: dict[str, dict] = {}
    for row in issues:
        if row.get("problem") in ARTICLE_PROBLEMS:
            entry = pages.setdefault(row["uid"], {"uid": row["uid"], "name": row["name"],
                                                  "source": row.get("source", ""), "problems": []})
            entry["problems"].append(row["problem"])
    return pages


def build_proposals(recipes: list[dict], issues: list[dict]) -> dict:
    """Return every proposed fix plus what was skipped, from the snapshot alone."""
    articles = article_pages(issues)
    fixes: list[Fix] = []
    skipped: list[dict] = []
    for r in sorted(recipes, key=lambda x: (str(x.get("name") or "").casefold(), x["uid"])):
        if r["uid"] in articles or r.get("in_trash"):
            continue
        b = _Builder(r)
        _total_time(b, r)
        _junk(b, r, "ingredients")
        _junk(b, r, "directions")
        _fractions(b, r)
        _split_directions(b, r)
        _duplicate_list(b, r)
        _name_only_block(b, r)
        _gluten_free(b, r)
        _prices(b, r)
        _see_notes(b, r)
        _multi_ingredient(b, r)
        _checkbox(b, r)
        fixes.extend(b.fixes)
        skipped.extend(b.skipped)
    for f in fixes:
        if f.field not in TIDY_FIELDS:
            raise AssertionError(f"generated a fix for a forbidden field: {f.fix_id}")
    return {"fixes": fixes, "skipped": skipped, "articles": articles}


# --------------------------------------------------------------------------
# Applying edits to text
# --------------------------------------------------------------------------

def apply_edits(record: dict, fixes: list[Fix]) -> dict:
    """Return {field: new value} after applying the fixes to ``record``.

    Each line fix must find its old_value at its lines, and fixes on the same
    field must not overlap; otherwise raises ValueError.
    """
    out: dict[str, str] = {}
    by_field: dict[str, list[Fix]] = defaultdict(list)
    for f in fixes:
        if f.field not in TIDY_FIELDS:
            raise ValueError(f"{f.fix_id}: field {f.field!r} is not one tidy may change")
        by_field[f.field].append(f)
    for field, group in by_field.items():
        current = str(record.get(field) or "")
        if field == "total_time":
            if len(group) != 1:
                raise ValueError(f"{len(group)} total_time fixes for one recipe")
            f = group[0]
            if current != f.old_value:
                raise ValueError(f"{f.fix_id}: total_time is {current!r}, expected {f.old_value!r}")
            out[field] = f.new_value
            continue
        lines = current.split("\n")
        group = sorted(group, key=lambda f: f.start)
        for a, c in zip(group, group[1:]):
            if c.start <= a.end:
                raise ValueError(f"{a.fix_id} and {c.fix_id} overlap")
        for f in reversed(group):
            if f.start < 1 or f.end > len(lines) or "\n".join(lines[f.start - 1:f.end]) != f.old_value:
                raise ValueError(f"{f.fix_id}: lines {f.lines} of {field} do not hold the expected text")
            lines[f.start - 1:f.end] = f.new_value.split("\n") if f.new_value != "" else []
        out[field] = "\n".join(lines)
    return out


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

def load_snapshot(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a list of recipes")
    return data


def load_issues(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_approvals(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = set(APPROVAL_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        return list(reader)


def write_approvals(path: Path, fixes: list[Fix]) -> Path:
    """Write approvals.csv, unless it already holds an approval: then write approvals-proposed.csv."""
    path = Path(path)
    target = path
    if path.exists():
        if any(row.get("approved", "").strip() for row in read_approvals(path)):
            target = path.with_name("approvals-proposed.csv")
    rows = sorted((f.row() for f in fixes), key=lambda x: (x["tier"], x["fix_type"],
                                                           x["recipe_name"].casefold(), x["fix_id"]))
    with target.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=APPROVAL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return target


def log(path: Path, event: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **event}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# Approval checks
# --------------------------------------------------------------------------

class Refused(RuntimeError):
    """A guard refused; the run stops."""


def approved_fixes(approval_rows: list[dict], proposals: list[Fix]) -> list[Fix]:
    """Return the fixes marked approved = yes, refusing anything that does not match a proposal."""
    by_id = {f.fix_id: f for f in proposals}
    chosen: list[Fix] = []
    for n, row in enumerate(approval_rows, start=2):
        mark = (row.get("approved") or "").strip().lower()
        if mark in APPROVED_NO:
            continue
        if mark not in APPROVED_YES:
            raise Refused(f"approvals row {n}: approved must be blank, 'no' or 'yes', not {row.get('approved')!r}")
        field = row.get("field", "")
        if field not in TIDY_FIELDS:
            raise Refused(f"approvals row {n}: field {field!r} is not one tidy may change")
        fix = by_id.get(row.get("fix_id", ""))
        if fix is None:
            raise Refused(f"approvals row {n}: fix {row.get('fix_id')!r} is not a current proposal")
        for col, value in (("recipe_uid", fix.recipe_uid), ("field", fix.field), ("old_value", fix.old_value),
                           ("new_value", fix.new_value), ("tier", str(fix.tier)), ("lines", fix.lines)):
            if (row.get(col) or "") != value:
                raise Refused(f"approvals row {n} ({fix.fix_id}): {col} was edited; only 'approved' may be changed")
        chosen.append(fix)
    ids = [f.fix_id for f in chosen]
    if len(ids) != len(set(ids)):
        raise Refused("a fix is approved more than once")
    return chosen


def snapshot_drift(live: dict, snap: dict) -> list[str]:
    """Fields where the live recipe differs from the snapshot (hash and photo URL ignored)."""
    keys = (set(live) | set(snap)) - {"hash"} - SNAPSHOT_REMOVED
    return sorted(k for k in keys if live.get(k) != snap.get(k))


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def make_client():
    from .client import PaprikaClient
    from .config import get_settings, token_cache_path
    s = get_settings()
    return PaprikaClient(email=s.paprika_email, password=s.paprika_password,
                         token_cache_path=token_cache_path())


def _paths(args) -> dict[str, Path]:
    """File locations: defaults in the audit directory, each overridable."""
    audit = Path(args.audit_dir)
    pick = lambda name, default: Path(getattr(args, name, None) or audit / default)  # noqa: E731
    return {"approvals": pick("approvals_file", "approvals.csv"), "log": pick("log_file", "tidy-log.jsonl"),
            "rollback": pick("rollback_file", "rollback.jsonl"), "preview": pick("preview_file", "tidy-preview.md")}


def _tier_filter(args, fixes: list[Fix]) -> list[Fix]:
    tiers = getattr(args, "tiers", None)
    return [f for f in fixes if f.tier in tiers] if tiers else fixes


def cmd_apply(args, client=None) -> int:
    audit = Path(args.audit_dir)
    paths = _paths(args)
    log_path, rollback_path = paths["log"], paths["rollback"]
    run_id = str(uuid.uuid4())
    snapshot = load_snapshot(args.snapshot)
    snap_by_uid = {r["uid"]: r for r in snapshot}
    proposals = _tier_filter(args, build_proposals(snapshot, load_issues(audit / "issues.csv"))["fixes"])
    try:
        chosen = approved_fixes(read_approvals(paths["approvals"]), proposals)
    except Refused as exc:
        log(log_path, {"run_id": run_id, "action": "apply_refused", "reason": str(exc)})
        print(f"REFUSED: {exc}")
        return 2
    by_recipe: dict[str, list[Fix]] = defaultdict(list)
    for f in chosen:
        by_recipe[f.recipe_uid].append(f)
    done = _applied_before(log_path)
    order = sorted(by_recipe, key=lambda u: (snap_by_uid[u].get("name") or "").casefold())
    # A recipe already tidied with exactly these fixes is done. One tidied with
    # other fixes no longer matches the snapshot, so new fixes for it are refused.
    partial = [u for u in order if u in done and done[u] != {f.fix_id for f in by_recipe[u]}]
    if partial:
        names = ", ".join(snap_by_uid[u].get("name") or u for u in partial)
        log(log_path, {"run_id": run_id, "action": "apply_refused",
                       "reason": f"already tidied with different fixes: {names}"})
        print(f"REFUSED: already tidied with different fixes (would not match the snapshot): {names}")
        return 2
    already = [u for u in order if u in done]
    order = [u for u in order if u not in done]
    if args.limit:
        order = order[:args.limit]
    delay = float(getattr(args, "delay", 0) or 0)
    log(log_path, {"run_id": run_id, "action": "apply_start", "approved_fixes": len(chosen),
                   "already_applied": len(already), "recipes": len(order), "limit": args.limit,
                   "delay_seconds": delay})
    print(f"Approved fixes: {len(chosen)} in {len(by_recipe)} recipes; already applied: {len(already)}; "
          f"this run: {len(order)} recipes")
    if not order:
        log(log_path, {"run_id": run_id, "action": "apply_end", "applied": 0})
        return 0
    client = client or make_client()
    applied = 0
    for uid in order:
        fixes = sorted(by_recipe[uid], key=lambda f: f.fix_id)
        snap = snap_by_uid[uid]
        ids = [f.fix_id for f in fixes]
        base = {"run_id": run_id, "recipe_uid": uid, "name": snap.get("name"), "fix_ids": ids}
        try:
            changes = apply_edits(snap, fixes)
            if set(changes) - set(TIDY_FIELDS):
                raise Refused(f"fix would touch {sorted(set(changes) - set(TIDY_FIELDS))}")
            live = client.get_recipe(uid)
            if not live:
                raise Refused("recipe not found")
            drift = snapshot_drift(live, snap)
            if drift:
                raise Refused(f"live recipe differs from the snapshot in: {', '.join(drift)}")
            if live.get("in_trash"):
                raise Refused("recipe is in the trash")
            result = client.tidy_recipe_fields(uid, changes, expected=live, rollback_path=rollback_path,
                                               rollback_meta={"run_id": run_id, "fix_ids": ids, "kind": "tidy"})
        except Exception as exc:  # noqa: BLE001 - every failure stops the run
            log(log_path, {**base, "action": "apply_stopped", "reason": f"{type(exc).__name__}: {exc}"})
            log(log_path, {"run_id": run_id, "action": "apply_end", "applied": applied, "stopped": True})
            print(f"STOPPED at {snap.get('name')} ({uid}): {exc}")
            return 1
        applied += 1
        log(log_path, {**base, "action": "applied", "fields": result["fields"],
                       "rollback_entry": result["entry_id"]})
        print(f"  applied {len(ids)} fix(es) to {snap.get('name')}: {', '.join(result['fields'])}")
        if delay and applied < len(order):
            time.sleep(delay)
    log(log_path, {"run_id": run_id, "action": "apply_end", "applied": applied})
    print(f"Done: {applied} recipes changed. Rollback file: {rollback_path}")
    return 0


def _applied_before(log_path: Path) -> dict[str, set[str]]:
    """Recipe UID -> fix IDs applied to it and not rolled back, from tidy-log.jsonl."""
    done: dict[str, set[str]] = {}
    if Path(log_path).exists():
        for line in Path(log_path).read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("action") == "applied":
                done.setdefault(event["recipe_uid"], set()).update(event.get("fix_ids") or [])
            elif event.get("action") == "rolled_back":
                done.pop(event["recipe_uid"], None)
    return done


def cmd_rollback(args, client=None) -> int:
    paths = _paths(args)
    log_path, rollback_path = paths["log"], paths["rollback"]
    run_id = str(uuid.uuid4())
    if not rollback_path.exists():
        print("Nothing to roll back: no rollback.jsonl")
        return 0
    entries = [json.loads(l) for l in rollback_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    restored = set()
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("action") == "rolled_back":
                restored.add(e.get("rollback_entry"))
    todo = [e for e in reversed(entries) if e.get("kind") == "tidy" and e["entry_id"] not in restored
            and (not args.uid or e["recipe_uid"] == args.uid)]
    seen = set()
    for e in todo:
        if e["recipe_uid"] in seen:
            print(f"REFUSED: {e['name']} has more than one pending tidy write; roll back one run at a time")
            return 2
        seen.add(e["recipe_uid"])
    mode = "apply" if args.apply else "dry run"
    log(log_path, {"run_id": run_id, "action": "rollback_start", "mode": mode, "entries": len(todo)})
    print(f"Rollback ({mode}): {len(todo)} recipe(s)")
    if not todo:
        return 0
    client = client or make_client()
    count = 0
    for e in todo:
        uid, fields, original, new = e["recipe_uid"], e["fields"], e["record"], e["new"]
        base = {"run_id": run_id, "recipe_uid": uid, "name": e.get("name"), "rollback_entry": e["entry_id"]}
        try:
            if set(fields) - set(TIDY_FIELDS):
                raise Refused(f"entry touches {fields}")
            live = client.get_recipe(uid)
            if not live:
                raise Refused("recipe not found")
            expected_now = {**original, **new}
            keys = (set(live) | set(expected_now)) - {"hash", "photo_url"}
            drift = sorted(k for k in keys if live.get(k) != expected_now.get(k))
            if drift:
                raise Refused(f"recipe changed after the tidy write, in: {', '.join(drift)}")
            restore = {f: original.get(f) or "" for f in fields}
            if not args.apply:
                print(f"  would restore {', '.join(fields)} of {e.get('name')}")
                log(log_path, {**base, "action": "rollback_preview", "fields": fields})
                continue
            client.tidy_recipe_fields(uid, restore, expected=live, rollback_path=rollback_path,
                                      rollback_meta={"run_id": run_id, "kind": "rollback-before",
                                                     "restores": e["entry_id"]})
            after = client.get_recipe(uid)
            bad = sorted(k for k in (set(after) | set(original)) - {"hash", "photo_url"}
                         if after.get(k) != original.get(k))
            if bad:
                raise RuntimeError(f"after restore, recipe still differs from the original in: {', '.join(bad)}")
        except Exception as exc:  # noqa: BLE001
            log(log_path, {**base, "action": "rollback_stopped", "reason": f"{type(exc).__name__}: {exc}"})
            print(f"STOPPED at {e.get('name')} ({uid}): {exc}")
            return 1
        count += 1
        log(log_path, {**base, "action": "rolled_back", "fields": fields})
        print(f"  restored {', '.join(fields)} of {e.get('name')}")
    log(log_path, {"run_id": run_id, "action": "rollback_end", "mode": mode, "restored": count})
    return 0


def cmd_dry_run(args) -> int:
    audit = Path(args.audit_dir)
    snapshot = load_snapshot(args.snapshot)
    paths = _paths(args)
    issues = load_issues(audit / "issues.csv")
    result = build_proposals(snapshot, issues)
    result["fixes"] = _tier_filter(args, result["fixes"])
    approvals = write_approvals(paths["approvals"], result["fixes"])
    preview = paths["preview"]
    preview.write_text(render_preview(snapshot, issues, result, approvals), encoding="utf-8")
    counts = Counter((f.tier, f.fix_type) for f in result["fixes"])
    log(paths["log"], {"action": "dry_run", "recipes": len(snapshot), "snapshot": str(args.snapshot),
                       "tiers": getattr(args, "tiers", None) or [1, 2],
                                   "fixes": len(result["fixes"]),
                                   "by_type": {f"{t}:{k}": v for (t, k), v in sorted(counts.items())},
                                   "approvals_file": str(approvals), "preview": str(preview)})
    print(summary_text(snapshot, result, approvals, preview))
    return 0


# --------------------------------------------------------------------------
# Preview
# --------------------------------------------------------------------------

def _count_table(fixes: list[Fix]) -> list[str]:
    rows = ["| Tier | Fix type | Rows | Recipes |", "|---:|---|---:|---:|"]
    for key, (tier, label) in FIX_TYPES.items():
        group = [f for f in fixes if f.fix_type == key]
        if group:
            rows.append(f"| {tier} | {label} | {len(group)} | {len({f.recipe_uid for f in group})} |")
    for tier in (1, 2):
        group = [f for f in fixes if f.tier == tier]
        rows.append(f"| **{tier}** | **All Tier {tier}** | **{len(group)}** | **{len({f.recipe_uid for f in group})}** |")
    return rows


def _fence(text: str, empty: str = "(blank)") -> str:
    return "```\n" + (text if text != "" else empty) + "\n```"


def summary_text(snapshot, result, approvals: Path, preview: Path) -> str:
    fixes = result["fixes"]
    lines = [f"Dry run on {len(snapshot)} recipes. No Paprika calls were made and nothing was written to Paprika.", ""]
    for key, (tier, label) in FIX_TYPES.items():
        group = [f for f in fixes if f.fix_type == key]
        if group:
            lines.append(f"  Tier {tier}  {label:<55} {len(group):>4} rows  {len({f.recipe_uid for f in group}):>4} recipes")
    for tier in (1, 2):
        group = [f for f in fixes if f.tier == tier]
        lines.append(f"  Tier {tier}  {'TOTAL':<55} {len(group):>4} rows  {len({f.recipe_uid for f in group}):>4} recipes")
    lines += ["", f"  Article pages / empty recipes ignored: {len(result['articles'])}",
              f"  Skipped (overlap or no safe edit): {len(result['skipped'])}",
              "", f"Approvals: {approvals}", f"Preview:   {preview}"]
    return "\n".join(lines)


def render_preview(snapshot: list[dict], issues: list[dict], result: dict, approvals: Path) -> str:
    fixes: list[Fix] = result["fixes"]
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    out = [
        "# Recipe tidy: dry-run preview",
        "",
        f"Generated {now} from `~/claude-home/recipe-snapshot/recipes.json` ({len(snapshot)} live recipes) "
        f"and `issues.csv`. **Dry run: no Paprika calls were made and nothing was changed.**",
        "",
        f"- Every proposed fix is one row in `{approvals}` with `approved` blank.",
        "- To approve a row, put `yes` in its `approved` cell. Blank or `no` means it is not applied. "
        "Any other value, or any edit to another column, makes `apply` refuse to start.",
        "- Only `total_time`, `ingredients` and `directions` can change. Line numbers refer to the snapshot text.",
        "- Tier 1 is mechanical and safe to approve in bulk. Tier 2 needs a human look and is never applied "
        "unless that row is approved on its own.",
        "",
        "## Counts",
        "",
        *_count_table(fixes),
        "",
    ]

    # total-time coverage vs the audit
    audit_total = sum(1 for r in issues if r["problem"] == "time: total missing")
    t1_total = sum(1 for f in fixes if f.fix_type == "total_time_sum")
    t2_zero = sum(1 for f in fixes if f.fix_type == "time_wrong" and f.old_value == "")
    out += [
        f"**Total time vs the audit.** The audit counts {audit_total} recipes with prep and cook but no total. "
        f"Tier 1 covers {t1_total}: the ones where both times are plain durations above zero. "
        f"{t2_zero} more have a zero prep or cook time and are in Tier 2. The rest are ranges, \"about\", "
        "unitless numbers or other free text. They get no row, because a total would be a guess, "
        "or the article-page list below covers them.",
        "",
        "## Website junk lines (Tier 1 list)",
        "",
        "A line is deleted only when, after trimming surrounding spaces, it equals one of these exactly. "
        "When deleting it would leave two blank lines in a row, one adjacent blank line goes with it.",
        "",
        "| Field | Exact line | Lines found | From |",
        "|---|---|---:|---|",
    ]
    junk_counts = Counter((f.field, f.problem) for f in fixes if f.fix_type == "junk_line")
    for field, patterns in JUNK_LINES.items():
        for pat, origin in patterns.items():
            n = junk_counts.get((field, f"website junk line {pat!r}"), 0)
            out.append(f"| {field} | `{pat}` | {n} | {origin} |")
    out.append("")

    out += ["## Tier 1 examples (up to 10 per type)", ""]
    for key, (tier, label) in FIX_TYPES.items():
        if tier != 1:
            continue
        group = [f for f in fixes if f.fix_type == key]
        out += [f"### {label} ({len(group)} rows)", ""]
        if not group:
            out += ["None found.", ""]
        for f in group[:10]:
            where = f"{f.field}" + (f", line {f.lines}" if f.lines else "")
            out += [f"**{f.recipe_name}** ({where}): {f.problem}", "", "Before:", _fence(f.old_value),
                    "After:", _fence(f.new_value, "(blank)" if f.field == "total_time" else "(deleted)"), ""]

    out += ["## Tier 2: every row, grouped by recipe", ""]
    t2 = [f for f in fixes if f.tier == 2]
    by_recipe: dict[str, list[Fix]] = defaultdict(list)
    for f in t2:
        by_recipe[f.recipe_uid].append(f)
    for uid in sorted(by_recipe, key=lambda u: by_recipe[u][0].recipe_name.casefold()):
        group = sorted(by_recipe[uid], key=lambda f: (f.field, f.start))
        out += [f"### {group[0].recipe_name}", "", f"`{uid}`, {len(group)} row(s)", ""]
        for f in group:
            where = f"{f.field}" + (f", line {f.lines}" if f.lines else "")
            out += [f"- **{FIX_TYPES[f.fix_type][1]}** ({where}): {f.problem}  ", f"  fix_id `{f.fix_id}`", "",
                    "Before:", _fence(f.old_value), "After:", _fence(f.new_value, "(blank)" if f.field == "total_time" else "(deleted)"), ""]

    articles = result["articles"]
    out += ["## Article pages and empty recipes (ignored, listed only)", "",
            "Recipes the audit found with no ingredients or no directions. No fix is proposed for them.", "",
            "| Recipe | Source | Audit finding |", "|---|---|---|"]
    for a in sorted(articles.values(), key=lambda a: a["name"].casefold()):
        out.append(f"| {a['name']} | {a['source']} | {', '.join(sorted(set(a['problems'])))} |")
    out.append("")

    skipped = result["skipped"]
    out += ["## Not proposed", "",
            f"**Skipped lines ({len(skipped)}).** A second fix on lines that already have one, "
            "or a \"see notes\" line with no safe automatic edit:", ""]
    for s in skipped:
        out.append(f"- {s['recipe_name']} ({s['field']} line {s['lines']}, {s['fix_type']}): {s['reason']}: "
                   f"`{s['old_value'].strip()[:120]}`")
    out += ["",
            "**Possible junk the audit did not list (not in the Tier 1 list, so not proposed).** "
            "Say so if any should be added:", ""]
    out += _junk_candidates(snapshot, articles)
    out += ["",
            "**Outside this tool.** Times where the problem is in prep or cook time (unreadable, ranges, sentences) "
            "would need those fields changed, which tidy refuses. The same goes for servings, source, and the 2 "
            "recipes that lost their quantities (amounts must come from the source page). Their fraction lines are "
            "still joined in Tier 1. The same applies to the audit's other directions junk (storage tips, wine "
            "pairings, \"see blog post above\"), which is real text rather than site junk.",
            ""]
    return "\n".join(out)


# Lines that look like site junk or photo credits but are not in the audit.
# Listed in the preview only; never proposed.
JUNK_CANDIDATES = [
    "ANDREW SCRIVANI", "ANTONIS ACHILLEOS", "CAITLIN BENSEL; FOOD STYLING: TORIE COX", "CARSON DOWNING",
    "CHEF JOHN", "DIANA CHISTRUGA", "MY LATEST VIDEOS", "NEWSLETTER", "INSTRUCTIONS SHOW IMAGES",
    "FABEVERYDAY", "ILOVECATS", "CKG", "FIX",
]


def _junk_candidates(snapshot: list[dict], articles: dict) -> list[str]:
    found: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in snapshot:
        if r["uid"] in articles:
            continue
        for field in ("ingredients", "directions"):
            for line in _lines(r, field):
                if line.strip() in JUNK_CANDIDATES:
                    found[(field, line.strip())].append(r.get("name") or "")
    if not found:
        return ["- None."]
    return [f"- {field}: `{s}` in {', '.join(names)}" for (field, s), names in sorted(found.items())]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tidy_recipes", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", action="store_true",
                   help="write approved fixes (or, with --rollback, the restores) to Paprika")
    p.add_argument("--rollback", action="store_true", help="restore recipes from rollback.jsonl")
    p.add_argument("--limit", type=int, default=0,
                   help="with --apply: write at most this many recipes (already applied ones don't count)")
    p.add_argument("--delay", type=float, default=0, help="with --apply: seconds to wait between writes")
    p.add_argument("--uid", help="with --rollback: only this recipe")
    p.add_argument("--audit-dir", default=str(AUDIT_DIR))
    p.add_argument("--approvals-file", help="default: <audit-dir>/approvals.csv")
    p.add_argument("--log-file", help="default: <audit-dir>/tidy-log.jsonl")
    p.add_argument("--rollback-file", help="default: <audit-dir>/rollback.jsonl")
    p.add_argument("--preview-file", help="default: <audit-dir>/tidy-preview.md")
    p.add_argument("--tiers", type=int, nargs="+", choices=[1, 2],
                   help="only propose/apply fixes of these tiers (default: both)")
    p.add_argument("--snapshot", default=str(SNAPSHOT_PATH))
    args = p.parse_args(argv)
    if args.rollback:
        return cmd_rollback(args)
    if args.apply:
        return cmd_apply(args)
    return cmd_dry_run(args)


if __name__ == "__main__":
    sys.exit(main())
