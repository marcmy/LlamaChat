# Hugging Face Credential Broker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Remove Hugging Face account secrets and PKCE from browser storage and account APIs while retaining authenticated account operations through the local agent service.
**Architecture:** Service-owned broker state and operation-specific fixed-destination HTTP client; authenticated, CSRF-protected UI transport; browser UI state/profile only. Windows protected remember-me; session RAM everywhere, no plaintext fallback.
**Tech Stack:** Node 26 TypeScript native tests; Svelte/TypeScript; existing agent-service HTTP server; Playwright.
**Spec:** docs/superpowers/specs/2026-12-30-hf-credential-broker-design.md

## Global constraints
- Work in isolated public repo branch only. No live local install changes. No real credentials in tests; no live provider connections in synthetic tests.
- No generic credential retrieval/forwarding proxy or agent tools, no browser credential-store fallback, no CodeQL suppression. All existing checks preserved.
- User-approved default session-only with explicit remember. Windows DPAPI, other platforms memory-only absent a verified vault. No auto-import of legacy cleartext.
- Every operation authorized to the initiating session and current credential generation. Bounded state and requests, sanitized errors, fail closed on unknown origin/destination.

## Review focus
- Stale OAuth callback/refresh/PAT result after sign-out, account switch, TTL expiry, or concurrent tab replacement: no credential resurrection or identity cross-use.
- Browser bootstrap/renewal creates new agent cookie: HF broker stays bound to independent authorized session + tab selection; no unauthorized adoption by unrelated browser tabs or origins.
- Vault write/deletion failure, restart, or malformed record: no silent plaintext fallback or silent remember success; no stale persisted identity restored.
- HF MCP transport must not accept arbitrary targets, upstream auth headers or redirects; preserve dedicated server authorization precedence and protocol streaming/cancellation.
- Legacy credentials in both account and HF-specific MCP configuration: remove targeted keys, preserve unrelated settings and public model browsing, no migration to persistence without new consent.

## Task 1: Broker state, provider transport and vault adapter
Files: installation/agent-service/src/hf-broker.ts, hf-provider.ts, hf-vault.ts; tests/hf-broker.test.ts.
Interfaces: HfProvider validates PAT, starts OAuth registration, exchanges code, refreshes and performs typed Hub operations; HfVault { available, read, write, clear }; HfBroker conveys no secret in status, tracks per-session/tab generation and pending flow. Explicit signout, cancel, restore, forget and PAT/OAuth claim API.
- [ ] RED: test fake provider and fake vault with synthetic tokens, pending/cancel/replay/generation/account switch, expiry, valid refresh, stale refresh and vault failure, serialized refresh, status DTO excludes secret.
- [ ] Run node --test tests/hf-broker.test.ts; verify absent broker or assertions fail.
- [ ] Implement broker memory state with bounds/expiry, server-held PKCE random S256 and one-time state, pending authenticated claim, sanitize provider failures, typed operation dispatch. Add exact endpoint provider fake fixture tests; no arbitrary outbound URL, no authenticated redirects.
- [ ] Add credential-specific persistence using DPAPI in Windows and fail closed unsupported; test injected vault and actual Windows encrypted files in hosted runner.
- [ ] Run focused tests and full agent-service suite, commit independent service module.

## Task 2: HTTP routes and UI transport
Files: installation/agent-service/src/http-server.ts, config.ts (only if necessary), tests/hf-broker-http.test.ts, package.json; ui/apps/chat/src/lib/services/agent-service.client.ts or dedicated hf-broker.client.ts.
Interfaces: authenticated /api/v1/hf/session bootstrap returns opaque browser session CSRF, selector bound to exact chat origin; /status, /oauth/start, /oauth/callback, /oauth/claim, /oauth/cancel, /pat, /remember, /signout, /datasets, /upload; callback accepts state/code only, anonymous no account install. All account operations require trusted-origin session, CSRF on mutating routes; no general agent API token credential access.
- [ ] RED: HTTP loopback fake provider with denied Host/origin/CSRF/unowned tab, wrong/replayed callback, no-cookie callback/authorized claim, no-store/sanitized status, bounds and expired session.
- [ ] Implement routes, independent HF cookie/session authorization and no-referrer callback completion; exact origin to cfg.llamaUrl or verified local UI allowlist, strict Host, no LAN exposure. Make auth errors generic and no token in response/log.
- [ ] Add UI transport with fixed relative endpoints and no secret-bearing storage. Session cookie HttpOnly/Strict; tab selector non-authorizing and no HF token. Test real fetch through HTTP fixture.
- [ ] Run focused and full service and client tests; commit.

## Task 3: Account UI and targeted migration
Files: ui/lib/huggingface/src/svelte/account.svelte.ts, HfAccountPanel.svelte, types/index exports, sign-in/storage browser code and tests; ui/apps/chat/src/lib/stores/huggingface.svelte.ts, huggingface-disabled.ts, DialogConversationShare.svelte, application tests.
- [ ] RED: no accessToken/freshToken exposed; status scope/profile, sign-in default false, remember explicit/unsupported, same-tab reload, broker down, OAuth popup poll/claim and cancellation, remove old HF secrets without reauth transfer, PAT field cleared; fixture browser storage contains no synthetic token.
- [ ] Inject broker into HfAccount, keep compatible display/share actions, eliminate direct browser OAuth/token store and raw account token APIs. Preserve public model search. Legacy storage cleanup only targeted keys. Handle typed refusal, missing broker, cross-tab generation.
- [ ] Execute library tests, real component browser tests, app type/build/unit, actual popup/cancel browser E2E with fake provider; commit.

## Task 4: Authenticated Hub MCP
Files: ui/apps/chat/src/lib/extensions/mcp/hf-account.ts, stores/index.svelte.ts and associated settings/transport/tests; agent-service provider and route; ui/lib/mcp transport as required.
- [ ] RED: exact approved HTTPS HF endpoint, rejected arbitrary target/query/port/userinfo/auth headers/redirect; no browser bearer for account; user server-specific auth wins; streamed protocol and cancellation; sign-out invalidates; no account PAT duplicated in persistent server settings.
- [ ] Implement typed broker-owned MCP transport preserving exact endpoint and permitted query keys, upstream session ID ownership, methods/limits, streaming/cancel. Adapt browser connection using broker path without token/header injection. Remove targeted legacy HF account PAT settings copies without altering unrelated MCP configurations.
- [ ] Run existing MCP package/app tests and real HTTP fixture, commit.

## Task 5: Complete branch verification and replacement PR
- [ ] Add targeted synthetic broker tests to existing agent-service CI including Windows DPAPI proof without bypassing old checks. Add exact Playwright tests to existing browser CI. Ensure no browser storage sink for HF secrets and no raw account token API remains in production.
- [ ] Run full agent service, HF library, MCP library, app unit/browser/type/build and security gates. Review scope, code and actual logs. Verify design/plan and diff.
- [ ] Push only reviewed replacement branch and open PR linked #140, keep old PR held until replacement verified. Merge solely exact all-green + reviews resolved + clean normal merge per user's established workflow. Verify main CodeQL rescan; no dismissal.

## Validation ledger

- Service broker: actual RED/GREEN tests cover expiry, claim/replay/cancel, cross-tab identity races, single-flight refresh, permanent versus transient refresh failure, vault failure, stale forget, signout during upload, fixed endpoints, MCP scope/session ownership. Windows DPAPI real roundtrip remains a hosted Windows gate; Linux memory-only behavior is tested locally.
- Actual full service Linux control at pre-change main: 89 pass / 13 fail / 2 pre-existing skips. Candidate run before final additions: 112 pass / same 13 named failures / same 2 skips. Failures concern Windows-specific DPAPI, PowerShell, desktop fixtures and pre-existing verification/Plan integration; exact pre-change control confirms no additional failures. Existing hosted phase34 + focused broker tests separately passed. No tests or protections disabled.
- Browser: real Chromium fake-provider COOP popup, same-tab reload, independent tab, vault opt-in/opt-out, cancellation after exchange starts passed; no real credentials. App account/share and MCP sign-out component tests passed on actual Chromium. New targeted migration and persistence tests require final rerun.
- HF library type checks and 34 tests, MCP precedence unit tests (9) and app Svelte check (0 errors, 158 baseline warnings) passed before final follow-up changes. Exact final branch checks remain mandatory.
