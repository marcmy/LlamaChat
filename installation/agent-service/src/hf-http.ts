import { randomBytes, timingSafeEqual } from 'node:crypto';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { HfBroker, HfBrokerError, type HfTraceUpload } from './hf-broker.ts';
import { validateHfMcpEndpoint } from './hf-provider.ts';

const PREFIX = '/api/v1/hf';
const COOKIE = 'llama_hf_sid';
const MAX_SESSIONS = 32;
const MAX_TABS = 32;
const IDLE_MS = 2 * 60 * 60_000;
const ABSOLUTE_MS = 12 * 60 * 60_000;
const MAX_REQUEST = 64 * 1024;
// JSON can escape a 10 MiB file up to 6x; independent lower bound and decoded-byte validation below.
const MAX_UPLOAD_REQUEST = 64 * 1024 * 1024;
const token = () => randomBytes(32).toString('base64url');
interface BrowserSession {
  origin: string; createdAt: number; touchedAt: number;
  tabs: Map<string, { owner: string; csrf: string }>;
}
function fixedEqual(a: string, b: string): boolean {
  const aa = Buffer.from(a); const bb = Buffer.from(b);
  return aa.length === bb.length && timingSafeEqual(aa, bb);
}
function cookie(req: IncomingMessage): string | null {
  const entries = (req.headers.cookie ?? '').split(';').map(part => part.trim()).filter(part => part.startsWith(COOKIE + '='));
  if (entries.length !== 1) return null;
  const sid = entries[0].slice(COOKIE.length + 1);
  return /^[\w-]{43}$/.test(sid) ? sid : null;
}
function json(res: ServerResponse, status: number, payload: unknown): void {
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'no-referrer'
  });
  res.end(JSON.stringify(payload));
}
function bad(res: ServerResponse, status: number, error: string, code?: string): void {
  json(res, status, { error, ...(code ? { code } : {}) });
}
async function readBody(req: IncomingMessage, max = MAX_REQUEST): Promise<Record<string, unknown>> {
  if (String(req.headers['content-type'] ?? '').split(';')[0].trim().toLowerCase() !== 'application/json') {
    throw new HfBrokerError('invalid_request');
  }
  if (Number(req.headers['content-length']) > max) throw new HfBrokerError('invalid_request');
  let size = 0;
  const parts: Buffer[] = [];
  for await (const part of req) {
    const bytes = Buffer.isBuffer(part) ? part : Buffer.from(part);
    size += bytes.length;
    if (size > max) throw new HfBrokerError('invalid_request');
    parts.push(bytes);
  }
  let value: unknown;
  try { value = JSON.parse(Buffer.concat(parts).toString('utf8')); }
  catch { throw new HfBrokerError('invalid_request'); }
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new HfBrokerError('invalid_request');
  return value as Record<string, unknown>;
}
function requireId(value: unknown): string {
  if (typeof value !== 'string' || !/^[A-Za-z0-9_-]{8,128}$/.test(value)) throw new HfBrokerError('invalid_request');
  return value;
}
function remember(value: unknown): boolean {
  if (value !== undefined && typeof value !== 'boolean') throw new HfBrokerError('invalid_request');
  return value === true;
}
function checkHost(req: IncomingMessage, port: number): boolean {
  const host = req.headers.host?.toLowerCase();
  return host === `127.0.0.1:${port}` || host === `localhost:${port}`;
}
function validOrigin(value: string): boolean {
  try {
    const parsed = new URL(value);
    return ['http:', 'https:'].includes(parsed.protocol) &&
      ['127.0.0.1', 'localhost'].includes(parsed.hostname) && parsed.origin === value;
  } catch { return false; }
}
function isCallback(path: string): boolean { return path === PREFIX + '/oauth/callback'; }

export interface HfHttpHandler {
  (req: IncomingMessage, res: ServerResponse): Promise<void>;
  close(): void;
}
export function createHfHttpHandler(options: {
  broker: HfBroker; port: number; trustedOrigin: string;
  authenticateBootstrap: (req: IncomingMessage) => boolean;
}): HfHttpHandler {
  const { broker, port, trustedOrigin, authenticateBootstrap } = options;
  const sessions = new Map<string, BrowserSession>();
  let activeUploads = 0;
  const mcpSessions = new Map<string, { owner: string; identity: string; endpoint: string; upstream: string; touchedAt: number }>();
  function remove(sid: string): void {
    const session = sessions.get(sid);
    if (session) for (const tab of session.tabs.values()) broker.expireOwner(tab.owner);
    sessions.delete(sid);
  }
  function prune(): void {
    const now = Date.now();
    for (const [sid, session] of sessions) {
      if (now - session.touchedAt >= IDLE_MS || now - session.createdAt >= ABSOLUTE_MS) remove(sid);
    }
    for (const [sid, session] of mcpSessions) if (now - session.touchedAt >= IDLE_MS) mcpSessions.delete(sid);
  }
  function cors(req: IncomingMessage, res: ServerResponse): boolean {
    if (!validOrigin(trustedOrigin) || req.headers.origin !== trustedOrigin) return false;
    res.setHeader('Access-Control-Allow-Origin', trustedOrigin);
    res.setHeader('Access-Control-Allow-Credentials', 'true');
    res.setHeader('Vary', 'Origin');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
    res.setHeader('Access-Control-Expose-Headers', 'Mcp-Session-Id');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, X-CSRF-Token, X-Llama-Agent-Client, X-HF-CSRF-Token, X-HF-Tab, Accept, Mcp-Session-Id, Mcp-Protocol-Version, Last-Event-ID');
    return true;
  }
  async function mcpRoute(req: IncomingMessage, res: ServerResponse, parsed: URL, owner: string): Promise<void> {
    const method = req.method;
    if (method !== 'POST' && method !== 'GET' && method !== 'DELETE') { bad(res, 405, 'Invalid MCP method.'); return; }
    const target = parsed.searchParams.getAll('endpoint');
    if (target.length !== 1 || [...parsed.searchParams.keys()].some(k => k !== 'endpoint')) throw new HfBrokerError('invalid_request');
    const endpoint = validateHfMcpEndpoint(target[0]);
    const identity = broker.mcpIdentity(owner);
    if (!identity) { bad(res, 401, 'Hugging Face sign-in required.'); return; }
    const incomingId = req.headers['mcp-session-id'];
    let localId: string | null = null;
    let binding: { owner: string; identity: string; endpoint: string; upstream: string; touchedAt: number } | undefined;
    if (incomingId !== undefined) {
      if (typeof incomingId !== 'string') throw new HfBrokerError('invalid_request');
      binding = mcpSessions.get(incomingId);
      if (!binding || binding.owner !== owner || binding.identity !== identity || binding.endpoint !== endpoint) {
        bad(res, 404, 'Unknown MCP session.'); return;
      }
      localId = incomingId;
      binding.touchedAt = Date.now();
    }
    const headers: Record<string, string> = {};
    for (const key of ['accept', 'content-type', 'mcp-protocol-version', 'last-event-id']) {
      const value = req.headers[key];
      if (typeof value === 'string') headers[key] = value;
    }
    if (binding) headers['mcp-session-id'] = binding.upstream;
    let body: string | undefined;
    if (method === 'POST') body = JSON.stringify(await readBody(req, 1024 * 1024));
    const controller = new AbortController();
    const onClose = () => controller.abort();
    res.once('close', onClose);
    let upstream: Awaited<ReturnType<HfBroker['mcp']>> | undefined;
    try {
      upstream = await broker.mcp(owner, { endpoint, method, headers, body, signal: controller.signal });
      const response = upstream.response;
      if (!response.ok) {
        void response.body?.cancel().catch(() => {});
        bad(res, response.status === 401 || response.status === 403 ? response.status : 502, 'Hub MCP request failed.');
        return;
      }
      const upstreamId = response.headers.get('mcp-session-id');
      if (upstreamId) {
        if (upstreamId.length > 1024 || /[\r\n]/.test(upstreamId)) throw new HfBrokerError('provider_rejected');
        if (!localId) {
          if (mcpSessions.size >= 128) { bad(res, 429, 'Too many MCP sessions.'); return; }
          localId = token();
        }
        mcpSessions.set(localId, { owner, identity, endpoint, upstream: upstreamId, touchedAt: Date.now() });
        res.setHeader('Mcp-Session-Id', localId);
      }
      if (method === 'DELETE' && localId) mcpSessions.delete(localId);
      const contentType = response.headers.get('content-type') ?? '';
      if (response.body && !/^(application\/json|text\/event-stream)(?:;|$)/i.test(contentType)) {
        void response.body.cancel().catch(() => {});
        bad(res, 502, 'Invalid Hub MCP response.'); return;
      }
      res.writeHead(response.status, {
        ...(contentType ? { 'Content-Type': contentType } : {}),
        'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer'
      });
      if (!response.body) { res.end(); return; }
      const reader = response.body.getReader();
      let total = 0;
      try {
        while (!controller.signal.aborted) {
          const next = await reader.read();
          if (next.done) break;
          total += next.value.byteLength;
          if (total > 16 * 1024 * 1024 || broker.mcpIdentity(owner) !== identity) throw new Error('MCP session ended');
          if (!res.write(next.value)) {
            await new Promise<void>(resolve => {
              const complete = () => { res.off('drain', complete); res.off('close', complete); resolve(); };
              res.once('drain', complete);
              res.once('close', complete);
              if (res.destroyed) complete();
            });
          }
          if (res.destroyed) break;
        }
        res.end();
      } finally { await reader.cancel().catch(() => {}); }
    } finally {
      res.removeListener('close', onClose);
      upstream?.dispose();
      controller.abort();
    }
  }

  const handler = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    try {
      if (!checkHost(req, port)) { bad(res, 403, 'Invalid host.'); return; }
      const parsed = new URL(req.url ?? '/', `http://127.0.0.1:${port}`);
      const pathname = parsed.pathname;
      const method = req.method ?? 'GET';
      if (isCallback(pathname) && method === 'GET') {
        // Provider navigation is cross-site: no cookie reliance, only one-time server-held state.
        const states = parsed.searchParams.getAll('state');
        const codes = parsed.searchParams.getAll('code');
        if (states.length !== 1 || codes.length > 1 || !/^[\w-]{43}$/.test(states[0])) {
          bad(res, 400, 'Invalid login callback.'); return;
        }
        await broker.callback(states[0], codes[0] ?? null);
        res.writeHead(200, {
          'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer',
          'Content-Security-Policy': "default-src 'none'; script-src 'sha256-8A+3er73YJf04rRHGhbZwZQACPiiipi9EPduIeAAIDk='; base-uri 'none'; frame-ancestors 'none'",
          'X-Content-Type-Options': 'nosniff'
        });
        // Remove the one-time query from browser history; no opener or cross-tab secret channel.
        const returnLink = validOrigin(trustedOrigin) ? '<p><a href="' + trustedOrigin + '/">Return to Llama Chat</a></p>' : '';
        res.end('<!doctype html><meta charset="utf-8"><title>Hugging Face sign-in</title><p>Return to Llama Chat to finish signing in. You may close this window.</p>' + returnLink + '<script>history.replaceState(null,"",location.pathname)</script>');
        return;
      }
      if (!cors(req, res)) { bad(res, 403, 'Origin not allowed.'); return; }
      if (method === 'OPTIONS') { res.writeHead(204); res.end(); return; }
      prune();
      let sid = cookie(req);
      let session = sid ? sessions.get(sid) : undefined;
      if (pathname === PREFIX + '/session' && method === 'POST') {
        if (req.headers['x-llama-agent-client'] !== '1' || !authenticateBootstrap(req)) { bad(res, 403, 'Agent browser session required.'); return; }
        const body = await readBody(req);
        const tabId = requireId(body.tabId);
        if (!session || session.origin !== trustedOrigin) {
          if (sessions.size >= MAX_SESSIONS) { bad(res, 429, 'Too many sessions.'); return; }
          sid = token();
          session = { origin: trustedOrigin, createdAt: Date.now(), touchedAt: Date.now(), tabs: new Map() };
          sessions.set(sid, session);
          res.setHeader('Set-Cookie', `${COOKIE}=${sid}; HttpOnly; SameSite=Strict; Path=${PREFIX}`);
        }
        let tab = session.tabs.get(tabId);
        if (!tab) {
          if (session.tabs.size >= MAX_TABS) { bad(res, 429, 'Too many tabs.'); return; }
          tab = { owner: token(), csrf: token() };
          session.tabs.set(tabId, tab);
        }
        session.touchedAt = Date.now();
        json(res, 200, { csrfToken: tab.csrf });
        return;
      }
      if (!session || session.origin !== trustedOrigin) { bad(res, 401, 'Hugging Face session required.'); return; }
      const tabId = req.headers['x-hf-tab'];
      const csrf = req.headers['x-hf-csrf-token'];
      const tab = typeof tabId === 'string' ? session.tabs.get(tabId) : undefined;
      if (!tab || typeof csrf !== 'string' || !fixedEqual(csrf, tab.csrf)) {
        bad(res, 403, 'Invalid Hugging Face session authorization.'); return;
      }
      session.touchedAt = Date.now();
      const owner = tab.owner;
      if (pathname === PREFIX + '/mcp') { await mcpRoute(req, res, parsed, owner); return; }
      if (pathname === PREFIX + '/oauth/pending' && method === 'GET') { json(res, 200, { flow: broker.pendingOAuth(owner) }); return; }
      if (pathname === PREFIX + '/status' && method === 'GET') { json(res, 200, broker.status(owner)); return; }
      if (pathname === PREFIX + '/datasets' && method === 'GET') { json(res, 200, await broker.listDatasets(owner)); return; }
      if (method !== 'POST') { bad(res, 404, 'Not found.'); return; }
      if (pathname === PREFIX + '/upload') {
        if (activeUploads >= 2) { bad(res, 429, 'Too many active trace uploads.'); return; }
        activeUploads++;
        try {
          const body = await readBody(req, MAX_UPLOAD_REQUEST);
          json(res, 200, { url: await broker.uploadTrace(owner, body as unknown as HfTraceUpload) });
        } finally { activeUploads--; }
        return;
      }
      const body = await readBody(req);
      switch (pathname) {
        case PREFIX + '/restore': json(res, 200, await broker.restore(owner)); return;
        case PREFIX + '/pat':
          if (typeof body.token !== 'string') throw new HfBrokerError('invalid_request');
          json(res, 200, await broker.signInPat(owner, body.token, remember(body.remember))); return;
        case PREFIX + '/oauth/start': json(res, 200, await broker.startOAuth(owner, remember(body.remember))); return;
        case PREFIX + '/oauth/claim': json(res, 200, await broker.claimOAuth(owner, requireId(body.id))); return;
        case PREFIX + '/oauth/cancel': broker.cancelOAuth(owner, requireId(body.id)); json(res, 200, { ok: true }); return;
        case PREFIX + '/forget': json(res, 200, broker.forget(owner)); return;
        case PREFIX + '/signout': json(res, 200, broker.signOut(owner)); return;
        default: bad(res, 404, 'Not found.'); return;
      }
    } catch (error) {
      // Do not log raw URL, body or upstream errors. All credential-sensitive request failures are sanitized here.
      if (res.headersSent || res.destroyed) { res.destroy(); return; }
      const known = error instanceof HfBrokerError ? error : new HfBrokerError('invalid_request');
      const status = known.code === 'expired' || known.code === 'conflict' ? 409 :
        known.code === 'unauthorized' ? 401 : known.code === 'forbidden' ? 403 :
        known.code === 'provider_unavailable' ? 502 : 400;
      bad(res, status, known.message, known.code);
    }
  };
  const sweeper = setInterval(() => { prune(); broker.sweep(); }, 60_000);
  sweeper.unref();
  return Object.assign(handler, { close() { clearInterval(sweeper); for (const sid of [...sessions.keys()]) remove(sid); mcpSessions.clear(); broker.close(); } });
}
