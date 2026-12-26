# Architecture

Client / MCP Inspector / Genie UI
   |  Authorization: Bearer <JWT>
   v
FastAPI (app/main.py)
 ├── /mcp                    -> Streamable HTTP JSON-RPC (8 tools)
 ├── /api/chat/stream        -> SSE Gemini Agent + tool trace + order memory
 ├── /api/orders/{id}/stream -> SSE lifecycle simulator
 └── /api/eval/token         -> Ephemeral test profile token
   |
   v
MongoDB Atlas (users, restaurants, dishes, carts, confirmations, orders)

## Key Trade-Offs
- Confirmation ID in DB (cart_hash + TTL): Prevents LLM replay/hallucination; any cart mutation invalidates the prior confirmation_id.
- Code-level guardrails: Diet, allergen, closed-restaurant, and Rs 2,000 gates execute in tool handlers rather than relying on prompts.
