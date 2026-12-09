import base64
import gzip
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

from .photo_import import PhotoRefused, RecipePhoto, load_recipe_photo
from .recipe_times import total_from_prep_cook

BASE_URL = "https://www.paprikaapp.com/api"
DEFAULT_ROLLBACK_PATH = Path.home() / "claude-home" / "paprika-categorize" / "rollback.jsonl"


def build_recipe_payload(
    name: str, ingredients: str = "", directions: str = "",
    description: str = "", notes: str = "", servings: str = "",
    prep_time: str = "", cook_time: str = "", categories: list[str] | None = None,
    cookbook_uid: str | None = None, source: str = "", source_url: str = "",
    total_time: str = "",
) -> dict:
    """Build the full record ``create_recipe`` posts, without sending it.

    Total time: a non-blank ``total_time`` is used as given (trimmed).
    Otherwise, if ``prep_time`` and ``cook_time`` are both plain durations
    ("15 mins", "1 hr 10 min"), it is their sum ("1 hr 25 min"). Otherwise it
    stays blank: ranges, "about" and other free text are never guessed at.
    """
    if not name.strip():
        raise ValueError("name must not be empty")
    total = str(total_time or "").strip() or total_from_prep_cook(prep_time, cook_time)
    uid = str(uuid.uuid4()).upper()
    return {
        "uid": uid, "name": name.strip(), "ingredients": ingredients,
        "directions": directions, "description": description, "notes": notes,
        "nutritional_info": "", "servings": servings, "servings_min": None,
        "servings_max": None, "difficulty": "", "prep_time": prep_time,
        "prep_minutes": None, "cook_time": cook_time, "cook_minutes": None,
        "total_time": total, "total_minutes": None, "nutrition": None,
        "metadata_version": None, "rating": 0, "categories": categories or [],
        "cookbook_uid": cookbook_uid, "source": source, "source_url": source_url,
        "image_url": "", "photo": "", "photo_hash": "",
        "photo_large": None, "photo_url": None,
        "hash": hashlib.sha256(uuid.uuid4().bytes).hexdigest(),
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "on_favorites": False, "on_grocery_list": None,
        "in_trash": False, "is_pinned": False, "scale": None,
    }


class PaprikaAuthError(RuntimeError):
    """Raised when a token-only client's Paprika token is rejected."""


class PaprikaClient:
    """HTTP client for the Paprika Recipe Manager API.

    Construct with ``email``/``password`` (local mode: logs in on demand and
    re-authenticates on 401) or with ``token`` alone (remote mode: uses a
    pre-issued Paprika token and never sees credentials).
    """

    def __init__(
        self,
        email: str | None = None,
        password: str | None = None,
        token_cache_path: Path | None = None,
        token: str | None = None,
    ) -> None:
        if token is None and not (email and password):
            raise ValueError("PaprikaClient needs either email/password or a token")
        self.email = email
        self.password = password
        self._token: Optional[str] = token
        self._token_cache_path = token_cache_path
        if token is None:
            self._load_cached_token()

    @property
    def _has_credentials(self) -> bool:
        return bool(self.email and self.password)

    @staticmethod
    def login(email: str, password: str) -> str:
        """Exchange Paprika credentials for a bearer token (V1 Basic Auth + form data)."""
        credentials = base64.b64encode(f"{email}:{password}".encode()).decode()
        response = httpx.post(
            f"{BASE_URL}/v1/account/login/",
            headers={
                "Authorization": f"Basic {credentials}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={"email": email, "password": password},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()["result"]["token"]

    def _load_cached_token(self) -> None:
        if not self._token_cache_path:
            return
        try:
            if not self._token_cache_path.exists():
                return
            data = json.loads(self._token_cache_path.read_text())
            token = data.get("token") if isinstance(data, dict) else None
            if token:
                self._token = token
        except Exception:
            # Ignore cache errors; we'll re-authenticate.
            self._token = None

    def _save_cached_token(self, token: str) -> None:
        if not self._token_cache_path:
            return
        try:
            self._token_cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._token_cache_path.write_text(json.dumps({"token": token}))
            self._token_cache_path.chmod(0o600)
        except Exception:
            # Best-effort cache; auth still works without it.
            return

    def _authenticate(self) -> str:
        """Obtain a bearer token using the stored email/password."""
        if not self._has_credentials:
            raise PaprikaAuthError(
                "Paprika session expired or was revoked; reconnect the Paprika connector."
            )
        self._token = self.login(self.email, self.password)  # type: ignore[arg-type]
        self._save_cached_token(self._token)
        return self._token

    def _get_token(self) -> str:
        if not self._token:
            self._authenticate()
        return self._token  # type: ignore[return-value]

    def _request(self, method: str, path: str, *, timeout: float = 30, **kwargs) -> dict:
        """Make an authenticated request, retrying once on 401."""
        token = self._get_token()
        response = httpx.request(
            method,
            f"{BASE_URL}{path}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            **kwargs,
        )
        if response.status_code == 401:
            self._token = None
            token = self._authenticate()
            response = httpx.request(
                method,
                f"{BASE_URL}{path}",
                headers={"Authorization": f"Bearer {token}"},
                timeout=timeout,
                **kwargs,
            )
        response.raise_for_status()

        content = response.content
        if content[:2] == b"\x1f\x8b":
            content = gzip.decompress(content)
        return json.loads(content)

    def _post_gzip_array(self, path: str, items: list[dict]) -> dict:
        """POST a gzip-compressed JSON array as Paprika multipart data."""
        payload = gzip.compress(json.dumps(items).encode("utf-8"))
        return self._request("POST", path, files={"data": ("data", payload)})

    def _post_gzip_object(self, path: str, item: dict) -> dict:
        """POST one gzip-compressed JSON object as Paprika multipart data."""
        payload = gzip.compress(json.dumps(item).encode("utf-8"))
        return self._request("POST", path, files={"data": ("data", payload)})

    # --- Public API methods ---

    def get_sync_status(self) -> dict:
        """Return change counters for all Paprika resource types."""
        return self._request("GET", "/v2/sync/status/")["result"]

    def list_recipes(self, *, timeout: float = 30) -> list:
        """Return lightweight list of {uid, hash} pairs for all recipes."""
        return self._request("GET", "/v2/sync/recipes/", timeout=timeout)["result"]

    def get_recipe(self, uid: str, *, timeout: float = 30) -> dict:
        """Return full details for a single recipe by UID."""
        return self._request("GET", f"/v2/sync/recipe/{uid}/", timeout=timeout)["result"]

    def create_recipe(
        self, name: str, ingredients: str = "", directions: str = "",
        description: str = "", notes: str = "", servings: str = "",
        prep_time: str = "", cook_time: str = "", categories: list[str] | None = None,
        cookbook_uid: str | None = None, source: str = "", source_url: str = "",
        total_time: str = "", image_url: str | None = None,
    ) -> dict:
        """Create a complete recipe record using Paprika's individual sync endpoint.

        ``total_time`` is saved as given; when it is blank and both prep and
        cook time are plain durations, it is saved as their sum.

        ``image_url`` (optional) is fetched and checked before anything is
        sent (see ``photo_import``). The recipe is saved first either way; the
        photo is then attached to that new recipe only. If the photo is
        refused or fails, the recipe stays saved and the result's ``photo``
        says ``skipped`` with the reason.
        """
        recipe = build_recipe_payload(
            name, ingredients, directions, description, notes, servings,
            prep_time, cook_time, categories, cookbook_uid, source, source_url,
            total_time,
        )
        photo: RecipePhoto | None = None
        photo_status: dict | None = None
        if image_url is not None and str(image_url).strip():
            try:
                photo = load_recipe_photo(image_url)
            except PhotoRefused as exc:
                photo_status = {"status": "skipped", "reason": str(exc)}
            except Exception as exc:  # never let a photo problem block the recipe
                photo_status = {"status": "skipped", "reason": f"photo failed ({type(exc).__name__})"}

        uid = recipe["uid"]
        response = self._post_gzip_object(f"/v2/sync/recipe/{uid}/", recipe)
        if response.get("result") is not True:
            raise RuntimeError(f"Paprika did not accept recipe creation: {response!r}")
        result = {"result": True, "recipe": recipe}

        if photo is not None:
            try:
                recipe = self._attach_new_recipe_photo(recipe, photo)
                result["recipe"] = recipe
                photo_status = {"status": "added", "source_format": photo.source_kind}
            except Exception as exc:
                photo_status = {"status": "skipped",
                                "reason": f"Paprika did not accept the photo ({type(exc).__name__}: {exc})"[:300]}
        if photo_status is not None:
            result["photo"] = photo_status
        return result

    def _attach_new_recipe_photo(self, recipe: dict, photo: RecipePhoto) -> dict:
        """Give a recipe this call just created its photo, the way the Paprika app stores one.

        Two writes: the full JPEG as the recipe's first gallery photo
        (``/v2/sync/photo/{photo_uid}/``), then the same recipe record again
        with a square thumbnail as ``photo`` and ``photo_large`` naming the
        gallery file. Only ever called from ``create_recipe`` for the record
        it just posted; it is not an update path for existing recipes.
        """
        uid = recipe["uid"]
        photo_uid = str(uuid.uuid4()).upper()
        gallery = {
            "uid": photo_uid, "filename": f"{photo_uid}.jpg", "recipe_uid": uid,
            "order_flag": 0, "name": "1",
            "hash": hashlib.sha256(photo.full_jpeg).hexdigest().upper(),
        }
        response = self._request(
            "POST", f"/v2/sync/photo/{photo_uid}/", timeout=60,
            files={"data": ("data", gzip.compress(json.dumps(gallery).encode("utf-8"))),
                   "photo_upload": (gallery["filename"], photo.full_jpeg, "image/jpeg")},
        )
        if response.get("result") is not True:
            raise RuntimeError(f"gallery photo rejected: {response!r}")

        thumb_name = f"{str(uuid.uuid4()).upper()}.jpg"
        updated = {
            **recipe,
            "photo": thumb_name,
            "photo_hash": hashlib.sha256(photo.thumb_jpeg).hexdigest().upper(),
            "photo_large": gallery["filename"],
            "hash": hashlib.sha256(uuid.uuid4().bytes).hexdigest(),
        }
        updated.pop("photo_url", None)
        response = self._request(
            "POST", f"/v2/sync/recipe/{uid}/", timeout=60,
            files={"data": ("data", gzip.compress(json.dumps(updated).encode("utf-8"))),
                   "photo_upload": (thumb_name, photo.thumb_jpeg, "image/jpeg")},
        )
        if response.get("result") is not True:
            raise RuntimeError(f"recipe thumbnail rejected (gallery photo {photo_uid} was stored): {response!r}")
        return updated

    def update_recipe(self, uid: str, changes: dict) -> dict:
        """Patch editable fields while preserving the full existing recipe record."""
        editable = {
            "name", "ingredients", "directions", "description", "notes",
            "nutritional_info", "servings", "servings_min", "servings_max",
            "difficulty", "prep_time", "prep_minutes", "cook_time",
            "cook_minutes", "total_time", "total_minutes", "nutrition",
            "metadata_version", "rating", "categories", "cookbook_uid",
            "source", "source_url", "image_url", "on_favorites", "is_pinned",
            "scale", "in_trash",
        }
        if not changes or set(changes) - editable:
            raise ValueError(f"changes must contain only editable recipe fields: {', '.join(sorted(editable))}")
        recipe = self.get_recipe(uid)
        if not recipe:
            raise ValueError(f"recipe {uid!r} was not found")
        if "name" in changes and not str(changes["name"] or "").strip():
            raise ValueError("name must not be empty")
        recipe = {**recipe, **changes}
        recipe["hash"] = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
        response = self._post_gzip_object(f"/v2/sync/recipe/{uid}/", recipe)
        if response.get("result") is not True:
            raise RuntimeError(f"Paprika did not accept recipe update: {response!r}")
        return {"result": True, "recipe": recipe}

    def list_cookbooks(self) -> list[dict]:
        """Return cookbooks, including their UIDs and default status."""
        return self._request("GET", "/v3/sync/cookbooks/")["result"]

    def create_cookbook(self, name: str, order_flag: int = 0) -> dict:
        """Create a cookbook and return its generated UID and sync result."""
        if not name.strip():
            raise ValueError("name must not be empty")
        cookbook = {
            "uid": str(uuid.uuid4()),
            "name": name.strip(),
            "order_flag": order_flag,
            "is_default": False,
            "shared_uid": None,
            "owner_uid": None,
            "shared_name": None,
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
        response = self._post_gzip_array("/v3/sync/cookbooks/", [cookbook])
        if response.get("result") is not True:
            raise RuntimeError(f"Paprika did not accept cookbook creation: {response!r}")
        return {"result": response.get("result"), "cookbook": cookbook}

    def list_categories(self) -> list:
        """Return all recipe categories."""
        return self._request("GET", "/v2/sync/categories/")["result"]

    # --- Category writes (narrow) ---

    @staticmethod
    def _same_name(a: str | None, b: str | None) -> bool:
        return str(a or "").strip().casefold() == str(b or "").strip().casefold()

    def _sibling_named(self, categories: list[dict], name: str, parent_uid: str | None,
                       exclude_uid: str | None = None) -> dict | None:
        for category in categories:
            if category.get("uid") == exclude_uid:
                continue
            if category.get("parent_uid") == parent_uid and self._same_name(category.get("name"), name):
                return category
        return None

    def create_category(self, name: str, parent_uid: str | None = None) -> dict:
        """Create a category in the default cookbook through the category sync endpoint.

        Refuses a blank name, an unknown parent, and a name that already exists
        (case- and surrounding-space-insensitive) under the same parent. After
        posting, re-reads the categories and raises if the new one is missing.
        """
        clean = str(name or "").strip()
        if not clean:
            raise ValueError("name must not be empty")
        categories = self.list_categories()
        if parent_uid is not None and not any(c.get("uid") == parent_uid for c in categories):
            raise ValueError(f"parent category {parent_uid!r} does not exist")
        existing = self._sibling_named(categories, clean, parent_uid)
        if existing:
            raise ValueError(
                f"a category named {existing.get('name')!r} already exists under this parent "
                f"(uid {existing.get('uid')})"
            )
        category = {
            "uid": str(uuid.uuid4()).upper(),
            "name": clean,
            "order_flag": 0,
            "parent_uid": parent_uid,
            "cookbook_uid": None,
        }
        response = self._post_gzip_array("/v2/sync/categories/", [category])
        if response.get("result") is not True:
            raise RuntimeError(f"Paprika did not accept category creation: {response!r}")
        saved = next((c for c in self.list_categories() if c.get("uid") == category["uid"]), None)
        if saved is None:
            raise RuntimeError(f"Paprika accepted the post but category {category['uid']} is not listed")
        return {"result": True, "category": saved}

    def rename_category(self, uid: str, new_name: str) -> dict:
        """Change only a category's name, posting its full existing record.

        Refuses a blank name, an unknown UID, and a name already used by a
        sibling. After posting, re-reads the category and raises if any field
        other than the name differs, or if the name did not change.
        """
        clean = str(new_name or "").strip()
        if not clean:
            raise ValueError("new_name must not be empty")
        categories = self.list_categories()
        current = next((c for c in categories if c.get("uid") == uid), None)
        if current is None:
            raise ValueError(f"category {uid!r} does not exist")
        clash = self._sibling_named(categories, clean, current.get("parent_uid"), exclude_uid=uid)
        if clash:
            raise ValueError(
                f"a category named {clash.get('name')!r} already exists under this parent "
                f"(uid {clash.get('uid')})"
            )
        updated = {**current, "name": clean}
        response = self._post_gzip_array("/v2/sync/categories/", [updated])
        if response.get("result") is not True:
            raise RuntimeError(f"Paprika did not accept category rename: {response!r}")
        saved = next((c for c in self.list_categories() if c.get("uid") == uid), None)
        if saved is None:
            raise RuntimeError(f"category {uid} is no longer listed after the rename")
        if saved != updated:
            diff = sorted(k for k in set(saved) | set(updated) if saved.get(k) != updated.get(k))
            raise RuntimeError(f"category {uid} differs from the intended rename in: {', '.join(diff)}")
        return {"result": True, "old_name": current.get("name"), "category": saved}

    def set_recipe_categories(self, recipe_uid: str, category_uids: list[str],
                              rollback_path: Path | None = None) -> dict:
        """Replace one recipe's ``categories`` field and nothing else.

        Every UID must exist in ``list_categories``. Before posting, appends the
        old and new lists to the rollback file. Only ``categories`` and the sync
        ``hash`` (which Paprika requires to change) are altered. After posting,
        re-reads the recipe and raises if any other field differs or if the
        categories were not applied. ``photo_url`` is not compared: it is a
        signed temporary link that changes on every read. ``photo``,
        ``photo_hash`` and ``photo_large`` are compared.
        """
        if not isinstance(category_uids, list) or not all(isinstance(u, str) for u in category_uids):
            raise ValueError("category_uids must be a list of category UID strings")
        if len(set(category_uids)) != len(category_uids):
            raise ValueError("category_uids contains duplicates")
        known = {c.get("uid") for c in self.list_categories()}
        unknown = [u for u in category_uids if u not in known]
        if unknown:
            raise ValueError(f"unknown category UIDs: {', '.join(unknown)}")
        original = self.get_recipe(recipe_uid)
        if not original:
            raise ValueError(f"recipe {recipe_uid!r} was not found")

        path = Path(rollback_path) if rollback_path else DEFAULT_ROLLBACK_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "recipe_uid": recipe_uid,
            "name": original.get("name"),
            "old": list(original.get("categories") or []),
            "new": list(category_uids),
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        recipe = {**original, "categories": list(category_uids)}
        recipe["hash"] = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
        response = self._post_gzip_object(f"/v2/sync/recipe/{recipe_uid}/", recipe)
        if response.get("result") is not True:
            raise RuntimeError(f"Paprika did not accept the category change: {response!r}")

        after = self.get_recipe(recipe_uid)
        if not after:
            raise RuntimeError(f"recipe {recipe_uid} could not be re-read after the change")
        # photo_url is a signed, expiring S3 link that Paprika regenerates on
        # every read, so it always differs. photo, photo_hash and photo_large
        # identify the actual image and are still compared.
        ignored = {"categories", "hash", "photo_url"}
        changed = sorted(
            k for k in (set(original) | set(after)) - ignored
            if original.get(k) != after.get(k)
        )
        if changed:
            raise RuntimeError(
                f"recipe {recipe_uid} changed outside categories: {', '.join(changed)}; "
                f"old categories are in {path}"
            )
        if list(after.get("categories") or []) != list(category_uids):
            raise RuntimeError(
                f"recipe {recipe_uid} categories are {after.get('categories')!r}, "
                f"expected {category_uids!r}; old categories are in {path}"
            )
        return {"result": True, "recipe_uid": recipe_uid, "name": original.get("name"),
                "old": entry["old"], "new": entry["new"], "rollback_file": str(path)}

    def list_pantry_locations(self) -> list[dict]:
        """Return Paprika 4 pantry locations."""
        return self._request("GET", "/v3/sync/pantrylocations/")["result"]

    def list_pantry_items(self) -> list[dict]:
        """Return pantry items, including location and stock metadata."""
        return self._request("GET", "/v3/sync/pantry/")["result"]

    def save_pantry_items(self, items: list[dict]) -> dict:
        """Create, update or delete pantry items in one request.

        Each dict must be a complete pantry record (Paprika replaces the whole
        item). Set ``deleted: True`` on a record to delete it.
        """
        if not items:
            return {"result": True}
        response = self._post_gzip_array("/v3/sync/pantry/", items)
        if response.get("result") is not True:
            raise RuntimeError(f"Paprika did not accept the pantry change: {response!r}")
        return response

    def list_saved_searches(self) -> list[dict]:
        """Return Paprika 4 saved advanced searches."""
        return self._request("GET", "/v3/sync/recipesearches/")["result"]

    def save_saved_search(
        self,
        name: str,
        rules: dict,
        sort_order: int = 0,
        order_flag: int = 0,
        uid: str | None = None,
    ) -> dict:
        """Create or update a saved advanced search."""
        if not name.strip():
            raise ValueError("name must not be empty")
        if not isinstance(rules, dict) or rules.get("match") not in ("all", "any") or not isinstance(rules.get("nodes"), list):
            raise ValueError("rules must contain match ('all' or 'any') and nodes (list)")
        search = {
            "uid": uid or str(uuid.uuid4()).upper(),
            "name": name.strip(),
            "order_flag": order_flag,
            "sort_order": sort_order,
            "rules": json.dumps(rules),
        }
        response = self._post_gzip_array("/v3/sync/recipesearches/", [search])
        if response.get("result") is not True:
            raise RuntimeError(f"Paprika did not accept saved search: {response!r}")
        return {"result": True, "saved_search": search}

    def list_grocery_lists(self) -> list:
        """Return all grocery lists."""
        return self._request("GET", "/v2/sync/grocerylists/")["result"]

    def list_grocery_items(self) -> list:
        """Return all grocery items across all lists."""
        return self._request("GET", "/v2/sync/groceries/")["result"]

    def list_meal_plans(self) -> list:
        """Return all meal plan entries."""
        return self._request("GET", "/v2/sync/meals/")["result"]

    def list_meal_types(self) -> list[dict]:
        """Return the account's meal types (Breakfast, Lunch, Dinner, Snacks, custom ones)."""
        return self._request("GET", "/v2/sync/mealtypes/")["result"]

    def save_meal_plans(self, meals: list[dict]) -> dict:
        """Create, update or soft-delete meal plan entries in one request.

        Each dict must be a complete meal record (Paprika replaces the whole
        entry). Set ``deleted: True`` on a record to remove it from the plan.
        """
        if not meals:
            return {"result": True}
        response = self._post_gzip_array("/v2/sync/meals/", meals)
        if response.get("result") is not True:
            raise RuntimeError(f"Paprika did not accept the meal plan change: {response!r}")
        return response

    def list_menus(self) -> list:
        """Return all saved menus."""
        return self._request("GET", "/v2/sync/menus/")["result"]

    def list_menu_items(self) -> list:
        """Return all items across all saved menus."""
        return self._request("GET", "/v2/sync/menuitems/")["result"]

    def create_menu(
        self,
        name: str,
        days: int,
        notes: str = "",
        order_flag: int = 0,
    ) -> dict:
        """Create a saved menu and return its generated fields."""
        if days < 1:
            raise ValueError("days must be at least 1")
        menu = {
            "uid": str(uuid.uuid4()).upper(),
            "name": name,
            "notes": notes,
            "days": days,
            "order_flag": order_flag,
            "deleted": False,
        }
        response = self._post_gzip_array("/v2/sync/menus/", [menu])
        return {"result": response.get("result"), "menu": menu}

    def create_menu_item(
        self,
        menu_uid: str,
        name: str,
        day: int,
        recipe_uid: str | None = None,
        order_flag: int = 0,
        type_uid: str = "",
        scale: str | None = None,
        is_ingredient: bool = False,
    ) -> dict:
        """Create an item in a saved menu and return its generated fields."""
        if day < 1:
            raise ValueError("day must be at least 1")
        item = {
            "uid": str(uuid.uuid4()).upper(),
            "menu_uid": menu_uid,
            "recipe_uid": recipe_uid,
            "name": name,
            "day": day,
            "order_flag": order_flag,
            "type_uid": type_uid,
            "scale": scale,
            "is_ingredient": is_ingredient,
            "deleted": False,
        }
        response = self._post_gzip_array("/v2/sync/menuitems/", [item])
        return {"result": response.get("result"), "menu_item": item}

    def create_grocery_item(
        self,
        list_uid: str,
        name: str,
        quantity: str | None = None,
        instruction: str | None = None,
        purchased: bool = False,
        ingredient: str | None = None,
        order_flag: int = 0,
        separate: bool = False,
        recipe_uid: str | None = None,
    ) -> dict:
        """Create a new grocery item on the specified list."""
        item = {
            "uid": str(uuid.uuid4()).upper(),
            "recipe_uid": recipe_uid,
            "name": name,
            "order_flag": order_flag,
            "purchased": purchased,
            "aisle": "",
            "ingredient": ingredient if ingredient is not None else name.lower(),
            "recipe": None,
            "instruction": instruction or "",
            "quantity": quantity or "",
            "separate": separate,
            "list_uid": list_uid,
        }
        return self._post_gzip_array("/v2/sync/groceries/", [item])

    def save_grocery_items(self, items: list[dict]) -> dict:
        """Create or update grocery items in one request.

        Each dict must be a complete grocery record (Paprika replaces the whole
        item), so updates should start from the record returned by
        ``list_grocery_items``.
        """
        if not items:
            return {"result": True}
        return self._post_gzip_array("/v2/sync/groceries/", items)
