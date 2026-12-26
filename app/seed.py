import json
from pathlib import Path
from pymongo import UpdateOne
from app.db import dishes_col, ensure_indexes, restaurants_col

DATA_DIR = Path("data")

def normalize_diet(value) -> str:
    s = str(value or "veg").strip().lower()
    if "jain" in s: return "jain"
    if "egg" in s: return "eggetarian"
    if "non" in s or "meat" in s or "chicken" in s: return "nonveg"
    return "veg"

def parse_allergens(value) -> list[str]:
    if isinstance(value, list):
        return [str(x).strip().lower() for x in value if str(x).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith("["):
            try:
                return [str(x).strip().lower() for x in json.loads(raw) if str(x).strip()]
            except Exception:
                pass
        return [x.strip().lower() for x in raw.split(",") if x.strip() and x.strip().lower() != "none"]
    return []

def _load_list(filename: str, keys: tuple[str, ...]) -> list[dict]:
    path = DATA_DIR / filename
    if not path.exists(): path = Path(filename)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list): return raw
    for k in keys:
        if isinstance(raw.get(k), list): return raw[k]
    return []

def seed() -> None:
    ensure_indexes()
    restaurants = _load_list("restaurants.json", ("restaurants", "data"))
    dishes = _load_list("dishes.json", ("dishes", "data"))

    r_ops = []
    for r in restaurants:
        rid = str(r.get("id") or r.get("restaurant_id") or "").strip()
        if not rid: continue
        doc = {
            "_id": rid,
            "name": str(r.get("name") or "Restaurant").strip(),
            "cuisine": str(r.get("cuisine") or "Indian").strip(),
            "city": str(r.get("city") or "Bengaluru").strip(),
            "rating": float(r.get("rating") or 4.0),
            "is_open": str(r.get("is_open", r.get("open", True))).lower() in ("true", "1", "yes"),
            "description": str(r.get("description") or ""),
            "lat": float(r.get("lat") or r.get("latitude") or 12.9716),
            "lon": float(r.get("lon") or r.get("longitude") or 77.5946),
            "prep_time": int(float(r.get("prep_time") or r.get("avg_prep_time") or 20)),
        }
        r_ops.append(UpdateOne({"_id": rid}, {"$set": doc}, upsert=True))
    if r_ops: restaurants_col.bulk_write(r_ops, ordered=False)

    d_ops = []
    for d in dishes:
        did = str(d.get("id") or d.get("dish_id") or "").strip()
        rid = str(d.get("restaurant_id") or "").strip()
        if not did or not rid: continue
        diet = normalize_diet(d.get("diet") or d.get("veg_type") or d.get("type"))
        is_jain = str(d.get("is_jain", d.get("jain_friendly", diet == "jain"))).lower() in ("true", "1", "yes")
        doc = {
            "_id": did,
            "restaurant_id": rid,
            "name": str(d.get("name") or "Dish").strip(),
            "description": str(d.get("description") or ""),
            "price": float(d.get("price") or 200.0),
            "diet": diet,
            "is_jain": is_jain,
            "spice_level": str(d.get("spice_level") or d.get("spice") or "medium").strip().lower(),
            "allergens": parse_allergens(d.get("allergens")),
            "prep_time": int(float(d.get("prep_time") or 15)),
        }
        d_ops.append(UpdateOne({"_id": did}, {"$set": doc}, upsert=True))
    if d_ops: dishes_col.bulk_write(d_ops, ordered=False)

    print(f"Seeded {len(r_ops)} restaurants and {len(d_ops)} dishes.")

if __name__ == "__main__":
    seed()
