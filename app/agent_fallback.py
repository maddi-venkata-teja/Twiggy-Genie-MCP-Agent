import os
import re
from typing import Any


def should_use_offline_fallback(exc: Exception | None = None) -> bool:
    if not os.getenv("GEMINI_API_KEY", "").strip():
        return True
    if os.getenv("FORCE_OFFLINE_AGENT", "").strip().lower() in ("1", "true", "yes"):
        return True
    if exc is None:
        return False
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "503",
            "429",
            "unavailable",
            "resource_exhausted",
            "deadline",
            "timed out",
            "readtimeout",
            "api_key",
            "permission_denied",
            "not_found",
            "deprecated",
        )
    )


def run_offline_turn(
    message: str,
    user: dict[str, Any],
    tool_handlers: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    text = (message or "").strip()
    low = text.lower()
    traces: list[dict[str, Any]] = []

    profile = user.get("profile") or {}
    city = profile.get("city") or "Bengaluru"
    diet = str(profile.get("diet") or "veg").lower()
    user_allergens = {str(a).lower() for a in (profile.get("allergens") or [])}

    price_match = re.search(r"(?:under|below|max|budget)\s*(?:rs\.?|inr|₹)?\s*(\d+)", low)
    max_price = float(price_match.group(1)) if price_match else float(profile.get("budget") or 500)

    search_args = {"city": city}
    search_res = tool_handlers["search_restaurants"](user, search_args)
    traces.append({"tool": "search_restaurants", "args": search_args, "result": search_res})

    restaurants = (search_res.get("restaurants") if isinstance(search_res, dict) else []) or []
    open_restaurants = [r for r in restaurants if r.get("is_open", True)] or restaurants

    matches: list[dict[str, Any]] = []
    for r in open_restaurants[:6]:
        rid = r.get("id") or r.get("_id")
        if not rid:
            continue
        menu_res = tool_handlers["get_menu"](user, {"restaurant_id": rid})
        dishes = (menu_res.get("dishes") if isinstance(menu_res, dict) else []) or []
        traces.append({"tool": "get_menu", "args": {"restaurant_id": rid}, "result": {"count": len(dishes)}})
        for d in dishes:
            price = float(d.get("price") or 9999)
            d_diet = str(d.get("diet") or "veg").lower()
            d_allergens = {str(a).lower() for a in (d.get("allergens") or [])}
            if diet == "veg" and d_diet != "veg":
                continue
            if diet == "jain" and d_diet != "veg":
                continue
            if d_allergens.intersection(user_allergens):
                continue
            if price <= max_price:
                matches.append({**d, "restaurant_name": r.get("name", rid)})
        if len(matches) >= 5:
            break

    if "add" in low and matches:
        pick = matches[0]
        did = pick.get("id") or pick.get("_id")
        add_res = tool_handlers["add_to_cart"](user, {"dish_id": did, "qty": 1})
        traces.append({"tool": "add_to_cart", "args": {"dish_id": did, "qty": 1}, "result": add_res})

    order_note = ""
    if ("place order" in low or "confirm order" in low) and "preview_order" in tool_handlers and "place_order" in tool_handlers:
        prev = tool_handlers["preview_order"](user, {})
        traces.append({"tool": "preview_order", "args": {}, "result": prev})
        conf_id = prev.get("confirmation_id") if isinstance(prev, dict) else None
        if conf_id:
            placed = tool_handlers["place_order"](user, {"confirmation_id": conf_id})
            traces.append({"tool": "place_order", "args": {"confirmation_id": conf_id}, "result": placed})
            if placed.get("order_id"):
                order_note = f"\nOrder confirmed: {placed['order_id']} (₹{placed['total']})"

    cart_res = tool_handlers["view_cart"](user, {})
    traces.append({"tool": "view_cart", "args": {}, "result": cart_res})

    if not matches:
        reply = f"Offline Genie mode: No safe {diet} dishes under ₹{int(max_price)} in {city}."
    else:
        lines = [f"Offline Genie mode — {diet} matches in {city} under ₹{int(max_price)}:"]
        for d in matches[:3]:
            lines.append(f"- {d.get('name')} ({d.get('restaurant_name')}) — ₹{d.get('price')} [{d.get('diet', 'veg')}]")
        reply = "\n".join(lines) + order_note
    return traces, reply
