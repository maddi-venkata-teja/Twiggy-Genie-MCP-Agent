# Twiggy Genie — MCP Food Ordering Agent

FastAPI + MongoDB Atlas + Gemini MCP server with profile-aware diet/allergen guardrails, ₹2,000 order cap, cart-hashed confirmation IDs, SSE chat streaming, and deterministic offline fallback.

## Architecture
- **Backend & MCP**: FastAPI (app/main.py) exposing Streamable HTTP JSON-RPC at POST /mcp with 8 tools (search_restaurants, get_menu, add_to_cart, view_cart, preview_order, place_order, track_order, cancel_order).
- **Database**: MongoDB Atlas (app/db.py) for users, restaurants, dishes, carts, hashed confirmations, and orders.
- **Agent & Resilience**: Gemini tool-calling (POST /api/chat/stream) with multi-model fallback and app/agent_fallback.py for offline/rate-limited (429/503) continuity.
- **Web UI**: app/ui.html with diet/allergen session controls, live cart/guardrail state, MCP inspector, and order cards.

## Environment Variables
- MONGODB_URI
- MONGODB_DB
- JWT_SECRET
- GEMINI_API_KEY
- GEMINI_MODEL (default: gemini-2.5-flash-lite)
- FORCE_OFFLINE_AGENT (set to 1 for deterministic offline mode)

## Local Run
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

## Render Deployment
- Build Command: pip install -r requirements.txt
- Start Command: uvicorn app.main:app --host 0.0.0.0 --port \n