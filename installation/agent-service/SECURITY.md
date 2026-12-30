# Local Agent Service — Security & Trust Boundary

## Network & Origin Isolation
- **Loopback-only bind:** `llama-agent-service` binds strictly to `127.0.0.1` (default port `8081`). It is never exposed to LAN or `0.0.0.0`.
- **Host & Origin enforcement:** Every HTTP request must carry a `127.0.0.1` or `localhost` `Host` header. Requests with an `Origin` header are accepted only from the loopback allowlist (`http://localhost:8080`, `http://127.0.0.1:8080`, and the service's own loopback origin); all other origins receive `403 Forbidden`.
- **Authentication & CSRF protection:**
  - CLI / local automation clients authenticate via `Authorization: Bearer <token>` using the per-user random hex token stored in `%LOCALAPPDATA%\llama-cpp-agent\session.token` (never passed in URLs, query parameters, browser bundles, CLI arguments, or logs).
  - Browser clients (`/agent` in Llama Chat) bootstrap a session via `POST /api/v1/auth/session` with custom header `X-Llama-Agent-Client: 1` (blocked for simple cross-site HTML forms via CORS preflight + `Origin`/`Sec-Fetch-Site` checks). The service sets an `HttpOnly; SameSite=Strict` session cookie and returns a CSRF token required in `X-CSRF-Token` on every mutating request (`POST`/`DELETE`).
  - SSE event subscriptions (`GET /api/v1/runs/:id/events`) authenticate via the `HttpOnly` cookie (or `Bearer` header), never via a token in the URL.

## Tool Execution & Legacy Endpoint Trust Boundary
- **Artifact regular expressions:** Both authenticated HTTP queries and model-facing `artifact_inspect` use a separate deadline-bound matcher (1 second, at most two concurrent workers, 8 MiB artifact limit, 50,000 scanned lines). Cancelling a run or disconnecting a request terminates its matcher. Timeouts, oversize artifacts and busy workers return explicit errors; literal search, range and other query modes remain available.
- **Managed runs:** All workspace file reads, edits, writes, shell commands, and optional MCP tool calls initiated by managed runs pass through the service-side port of `tool-permission-policy.ts` before dispatch, with `fs.realpathSync` workspace containment checks and SHA-256 stale-file validation.
- **Separately accessible legacy endpoints:** `llama-server.exe` on `127.0.0.1:8080` continues to expose its built-in `/tools` endpoint when started with `--tools all` so legacy in-browser chat remains fully compatible when the Agent Service is disabled. Local processes running as the same Windows user can reach `127.0.0.1:8080/tools` directly; keep `llama-server` bound to `127.0.0.1` and never expose port `8080` or `8081` to untrusted networks.
- **Conversation privacy:** The Agent Service stores only newly submitted runs in `%LOCALAPPDATA%\llama-cpp-agent\agent.db`. It never reads, imports, indexes, or queries Llama Chat's browser IndexedDB conversations.
