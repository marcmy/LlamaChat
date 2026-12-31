import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { queryArtifactContent, redactSensitiveText, type ArtifactQueryMode } from './artifacts.ts';
import { handleChats } from './chats/chat-http.ts';
import type { ChatStore } from './chats/chat-store.ts';
import type { RedactedLogger } from './config.ts';
import { AgentDatabase, StaleRevisionError, StorageQuotaExceededError } from './db.ts';
import { DICTATION_KEY_PATTERN, DictationKey } from './dictation-key.ts';
import type { EmergencyKey } from './emergency-key.ts';
import { PHONE_HEADER, phoneMayUse } from './phone/gate.ts';
import { PhoneAccessError, type PhoneAccess } from './phone/phone-access.ts';
import { buildRunExport } from './run-export.ts';
import { discoverProjectInstructions } from './instructions.ts';
import { HfBroker } from './hf-broker.ts';
import { createHfProvider } from './hf-provider.ts';
import { createHfVault } from './hf-vault.ts';
import { createHfHttpHandler, type HfHttpHandler } from './hf-http.ts';
import type { RunManager } from './runner.ts';
import { SERVICE_VERSION, type MemoryScope, type ServiceConfig, type ToolProfileName } from './types.ts';

interface BrowserSession {
  csrfToken: string;
  createdAt: number;
  lastUsedAt: number;
}

const SESSION_COOKIE_NAME = 'llama_agent_sid';
const SESSION_ABSOLUTE_TTL_MS = 12 * 60 * 60 * 1000;
const SESSION_IDLE_TTL_MS = 2 * 60 * 60 * 1000;
const MAX_BODY_BYTES = 8 * 1024 * 1024;
const MAX_ATTACHMENT_BODY_BYTES = 16 * 1024 * 1024;
const MAX_ATTACHMENT_BINARY_BYTES = 12 * 1024 * 1024;
const ALLOWED_ATTACHMENT_MIMES = new Set(['image/png', 'image/jpeg', 'image/webp', 'image/gif']);

function hasValidImageMagic(mime: string, buf: Buffer): boolean {
  if (mime === 'image/png') {
    return buf.byteLength >= 8 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47;
  }
  if (mime === 'image/jpeg') {
    return buf.byteLength >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff;
  }
  if (mime === 'image/gif') {
    return buf.byteLength >= 6 && buf.subarray(0, 6).toString('ascii').match(/^GIF8[79]a$/) !== null;
  }
  if (mime === 'image/webp') {
    return buf.byteLength >= 12 && buf.subarray(0, 4).toString('ascii') === 'RIFF' && buf.subarray(8, 12).toString('ascii') === 'WEBP';
  }
  return false;
}

function parseCookies(header: string | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (!header) return out;
  for (const part of header.split(';')) {
    const idx = part.indexOf('=');
    if (idx === -1) continue;
    const key = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    if (!key) continue;
    try {
      out[key] = decodeURIComponent(val);
    } catch {
      out[key] = val;
    }
  }
  return out;
}

function timingSafeEqualStr(a: string, b: string): boolean {
  const ba = Buffer.from(a, 'utf8');
  const bb = Buffer.from(b, 'utf8');
  if (ba.length !== bb.length) return false;
  return crypto.timingSafeEqual(ba, bb);
}

async function readJsonBody(
  req: http.IncomingMessage,
  maxBytes = MAX_BODY_BYTES
): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    total += buf.length;
    if (total > maxBytes) {
      throw new Error(`Request body too large (max ${maxBytes} bytes)`);
    }
    chunks.push(buf);
  }
  if (total === 0) return {};
  const text = Buffer.concat(chunks).toString('utf8');
  const parsed: unknown = JSON.parse(text);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('JSON body must be an object');
  }
  return parsed as Record<string, unknown>;
}

function sendJson(res: http.ServerResponse, status: number, payload: unknown): void {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
  });
  res.end(body);
}

export interface AgentHttpServer {
  server: http.Server;
  port: number;
  close(): Promise<void>;
}

export async function startHttpServer(params: {
  cfg: ServiceConfig;
  db: AgentDatabase;
  runner: RunManager;
  apiToken: string;
  logger: RedactedLogger;
  startedAt: number;
  dictationKey?: DictationKey;
  /** The stop key the user can press anywhere; it is started and ended with the server. */
  emergencyKey?: EmergencyKey;
  /** The chats the user's devices share. */
  chatStore?: ChatStore;
  /** Made once the port is known, because the phone gate passes requests on to it. */
  phoneAccess?: (agentUrl: string) => PhoneAccess;
}): Promise<AgentHttpServer> {
  const { cfg, db, runner, apiToken, logger, startedAt } = params;
  const browserSessions = new Map<string, BrowserSession>();
  const activeSseResponses = new Set<http.ServerResponse>();
  const allowedOrigins = new Set(cfg.allowedOrigins.map((o) => o.toLowerCase()));

  let actualPort = cfg.port;
  let hfHandler: HfHttpHandler | undefined;
  let phoneAccess: PhoneAccess | undefined;
  const dictationKey = params.dictationKey ?? new DictationKey();

  function isHostValid(hostHeader: string | undefined): boolean {
    if (!hostHeader) return false;
    const lower = hostHeader.trim().toLowerCase();
    return (
      lower === `127.0.0.1:${actualPort}` ||
      lower === `localhost:${actualPort}` ||
      lower === '127.0.0.1' ||
      lower === 'localhost'
    );
  }

  function validateOriginAndSetCors(
    req: http.IncomingMessage,
    res: http.ServerResponse
  ): { ok: boolean; origin: string | null } {
    const originHeader = req.headers.origin;
    if (!originHeader) {
      return { ok: true, origin: null };
    }
    const normOrigin = originHeader.trim().toLowerCase();
    if (!allowedOrigins.has(normOrigin)) {
      return { ok: false, origin: normOrigin };
    }
    res.setHeader('Access-Control-Allow-Origin', originHeader);
    res.setHeader('Vary', 'Origin');
    res.setHeader('Access-Control-Allow-Credentials', 'true');
    res.setHeader(
      'Access-Control-Allow-Headers',
      'Content-Type, Authorization, X-Agent-Token, X-CSRF-Token, X-Llama-Agent-Client'
    );
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PATCH, DELETE, OPTIONS');
    return { ok: true, origin: normOrigin };
  }

  function isBearerTokenValid(req: http.IncomingMessage): boolean {
    const authHeader = req.headers.authorization;
    const tokenHeader = req.headers['x-agent-token'];
    let bearer: string | null = null;
    if (typeof authHeader === 'string' && authHeader.toLowerCase().startsWith('bearer ')) {
      bearer = authHeader.slice(7).trim();
    } else if (typeof tokenHeader === 'string') {
      bearer = tokenHeader.trim();
    }
    return Boolean(bearer && timingSafeEqualStr(bearer, apiToken));
  }

  function authenticate(req: http.IncomingMessage, isMutating: boolean): { ok: boolean; via?: 'token' | 'cookie'; reason?: string } {
    if (isBearerTokenValid(req)) {
      return { ok: true, via: 'token' };
    }

    const cookies = parseCookies(req.headers.cookie);
    const sid = cookies[SESSION_COOKIE_NAME];
    if (sid && browserSessions.has(sid)) {
      const session = browserSessions.get(sid)!;
      const now = Date.now();
      if (now - session.createdAt > SESSION_ABSOLUTE_TTL_MS || now - session.lastUsedAt > SESSION_IDLE_TTL_MS) {
        browserSessions.delete(sid);
        return { ok: false, reason: 'Session expired' };
      }
      if (isMutating) {
        const csrf = req.headers['x-csrf-token'];
        if (typeof csrf !== 'string' || !timingSafeEqualStr(csrf, session.csrfToken)) {
          return { ok: false, reason: 'Missing or invalid X-CSRF-Token' };
        }
      }
      session.lastUsedAt = now;
      return { ok: true, via: 'cookie' };
    }

    return { ok: false, reason: 'Unauthorized' };
  }

  async function probeLlamaHealth(): Promise<{ reachable: boolean; status: string }> {
    try {
      const resp = await fetch(`${cfg.llamaUrl}/health`, { signal: AbortSignal.timeout(1200) });
      if (resp.ok) {
        const text = await resp.text().catch(() => 'ok');
        return { reachable: true, status: text.slice(0, 120) };
      }
      return { reachable: true, status: `http_${resp.status}` };
    } catch {
      return { reachable: false, status: 'unreachable' };
    }
  }

  const server = http.createServer(async (req, res) => {
    try {
      const rawTarget = req.url ?? '/';
      // The phone gate refuses these itself; asked here again, because a phone must never let in another one.
      if (req.headers[PHONE_HEADER] !== undefined && !phoneMayUse(new URL(rawTarget, 'http://127.0.0.1').pathname)) {
        sendJson(res, 403, { error: 'This can only be done on the PC.' });
        return;
      }
      // Dispatch credential routes (including malformed callback query strings) before the shared logger.
      if (rawTarget === '/api/v1/hf' || rawTarget.startsWith('/api/v1/hf/') || rawTarget.startsWith('/api/v1/hf?')) {
        if (!hfHandler) { sendJson(res, 503, { error: 'Hugging Face broker unavailable.' }); return; }
        await hfHandler(req, res);
        return;
      }
      if (!isHostValid(req.headers.host)) {
        sendJson(res, 403, { error: 'Invalid Host header' });
        return;
      }

      const cors = validateOriginAndSetCors(req, res);
      if (!cors.ok) {
        sendJson(res, 403, { error: 'Origin not allowed' });
        return;
      }

      if (req.method === 'OPTIONS') {
        res.writeHead(204);
        res.end();
        return;
      }

      const parsedUrl = new URL(req.url ?? '/', `http://127.0.0.1:${actualPort}`);
      const pathname = parsedUrl.pathname;
      const method = (req.method ?? 'GET').toUpperCase();

      // Health check (loopback + Origin validated, distinguishes service health from model health)
      if (method === 'GET' && pathname === '/api/v1/health') {
        const llama = await probeLlamaHealth();
        const qStats = runner.queue.stats();
        sendJson(res, 200, {
          ok: true,
          service: 'llama-agent-service',
          version: SERVICE_VERSION,
          pid: process.pid,
          port: actualPort,
          llamaUrl: cfg.llamaUrl,
          uptimeMs: Date.now() - startedAt,
          llamaServer: llama,
          activeRuns: runner.activeRunCount(),
          activeInferenceSlots: qStats.activeCount,
          queuedInference: qStats.queuedCount,
          waitingDecisions: db.countPendingDecisions(),
          storageBytes: db.totalArtifactBytes(),
          storageQuotaBytes: cfg.storageQuotaBytes,
          emergencyStop: {
            active: runner.getEmergencyStop().active,
            reason: runner.getEmergencyStop().reason,
            triggeredAt: runner.getEmergencyStop().triggeredAt,
            key: params.emergencyKey?.state ?? 'off',
          },
          mcp: runner.getMcpStatus(),
        });
        return;
      }

      // Loopback browser session bootstrap (SEC-003: requires allowlisted Origin OR apiToken + custom header)
      if (method === 'POST' && pathname === '/api/v1/auth/session') {
        const clientHeader = req.headers['x-llama-agent-client'];
        if (clientHeader !== '1') {
          sendJson(res, 403, { error: 'Missing X-Llama-Agent-Client header' });
          return;
        }
        const hasToken = isBearerTokenValid(req);
        if (!cors.origin && !hasToken) {
          sendJson(res, 403, { error: 'Origin header or bearer token required for session creation' });
          return;
        }
        const fetchSite = String(req.headers['sec-fetch-site'] ?? '').toLowerCase();
        if (fetchSite && fetchSite !== 'same-origin' && fetchSite !== 'same-site' && fetchSite !== 'none') {
          sendJson(res, 403, { error: 'Cross-site session request rejected' });
          return;
        }
        const sid = crypto.randomBytes(24).toString('hex');
        const csrfToken = crypto.randomBytes(24).toString('hex');
        const now = Date.now();
        browserSessions.set(sid, { csrfToken, createdAt: now, lastUsedAt: now });
        while (browserSessions.size > 32) {
          const oldest = browserSessions.keys().next().value;
          if (oldest) browserSessions.delete(oldest);
        }
        res.setHeader(
          'Set-Cookie',
          `${SESSION_COOKIE_NAME}=${sid}; HttpOnly; SameSite=Strict; Path=/; Max-Age=${Math.floor(SESSION_ABSOLUTE_TTL_MS / 1000)}`
        );
        sendJson(res, 200, { authenticated: true, csrfToken });
        return;
      }

      const isMutating = method !== 'GET' && method !== 'HEAD';
      const auth = authenticate(req, isMutating);
      if (!auth.ok) {
        sendJson(res, 401, { error: auth.reason ?? 'Unauthorized' });
        return;
      }

      // The user's dictation key, for the one page that listens
      if (method === 'GET' && pathname === '/api/v1/dictation-key/events') {
        const key = (parsedUrl.searchParams.get('key') ?? '').toLowerCase();
        if (!DICTATION_KEY_PATTERN.test(key)) {
          sendJson(res, 400, { error: 'This key cannot be the dictation key.' });
          return;
        }
        res.writeHead(200, {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-cache, no-transform',
          Connection: 'keep-alive',
        });
        res.flushHeaders?.();
        activeSseResponses.add(res);
        const unsubscribe = dictationKey.subscribe(key, (ev) => {
          res.write(`data: ${JSON.stringify(ev)}\n\n`);
        });
        const heartbeat = setInterval(() => res.write(': heartbeat\n\n'), 15_000);
        heartbeat.unref();
        req.on('close', () => {
          clearInterval(heartbeat);
          activeSseResponses.delete(res);
          unsubscribe();
        });
        return;
      }

      // Access from the user's phone, set up on this PC only
      if (phoneAccess && (pathname === '/api/v1/phone' || pathname.startsWith('/api/v1/phone/'))) {
        const deviceId = /^\/api\/v1\/phone\/devices\/([\w-]+)$/.exec(pathname)?.[1];
        try {
          if (pathname === '/api/v1/phone' && method === 'GET') {
            sendJson(res, 200, phoneAccess.status());
          } else if (pathname === '/api/v1/phone' && method === 'POST') {
            const body = await readJsonBody(req);
            if (typeof body.enabled !== 'boolean') throw new PhoneAccessError('"enabled" must be true or false.');
            sendJson(res, 200, phoneAccess.setEnabled(body.enabled, typeof body.address === 'string' ? body.address : undefined));
          } else if (pathname === '/api/v1/phone/pairing' && method === 'POST') {
            sendJson(res, 200, phoneAccess.startPairing());
          } else if (pathname === '/api/v1/phone/pairing' && method === 'DELETE') {
            sendJson(res, 200, phoneAccess.cancelPairing());
          } else if (deviceId && method === 'DELETE') {
            sendJson(res, 200, phoneAccess.removeDevice(deviceId));
          } else {
            sendJson(res, 404, { error: 'Not found' });
          }
        } catch (err) {
          if (err instanceof PhoneAccessError) {
            sendJson(res, 400, { error: err.message });
          } else {
            logger.error('Phone access', { error: String(err) });
            sendJson(res, 400, { error: 'The phone settings could not be read or changed.' });
          }
        }
        return;
      }

      // The chats the user's devices share
      if (
        params.chatStore &&
        (await handleChats({
          method,
          readBody: (maxBytes) => readJsonBody(req, maxBytes),
          req,
          res,
          send: (status, payload) => sendJson(res, status, payload),
          store: params.chatStore,
          streams: activeSseResponses,
          url: parsedUrl,
        }))
      ) {
        return;
      }

      // MCP discovery status, refresh & diagnostics
      if (method === 'GET' && pathname === '/api/v1/mcp/status') {
        const cur = runner.getMcpStatus();
        if (cur.status === 'uninitialized') {
          await runner.refreshMcpDiscovery({ retries: 1, backoffMs: 50, timeoutMs: 3000 });
        }
        sendJson(res, 200, { mcp: runner.getMcpStatus() });
        return;
      }
      if (method === 'POST' && pathname === '/api/v1/mcp/reconnect') {
        await runner.refreshMcpDiscovery({ retries: 3, backoffMs: 250, timeoutMs: 10_000 });
        sendJson(res, 200, { mcp: runner.getMcpStatus() });
        return;
      }

      // Provider roadmap & manager (DPAPI secrets never returned)
      if (method === 'GET' && pathname === '/api/v1/providers') {
        const providers = runner.providers.listProviders(runner.getMcpStatus().servers);
        sendJson(res, 200, { providers });
        return;
      }
      const provMatch = /^\/api\/v1\/providers\/([^/]+)\/(toggle|test|secret)$/.exec(pathname);
      if (provMatch) {
        const providerId = decodeURIComponent(provMatch[1]);
        const action = provMatch[2];
        if (action === 'toggle' && method === 'POST') {
          const body = await readJsonBody(req);
          const provider = runner.providers.toggleProvider(providerId, Boolean(body.enabled));
          sendJson(res, 200, { provider });
          return;
        }
        if (action === 'test' && method === 'POST') {
          const provider = await runner.providers.testProvider(providerId);
          sendJson(res, 200, { provider });
          return;
        }
        if (action === 'secret' && method === 'POST') {
          const body = await readJsonBody(req);
          const key = typeof body.key === 'string' ? body.key.trim() : '';
          const value = typeof body.value === 'string' ? body.value : '';
          if (!key || !value.trim()) {
            sendJson(res, 400, { error: 'Both "key" and non-empty "value" are required.' });
            return;
          }
          // SEC-022: scope secret writes strictly to the target provider's declared requiredSecrets
          if (!runner.providers.validateProviderSecretKey(providerId, key)) {
            sendJson(res, 403, { error: `Secret key "${key.toUpperCase()}" is not permitted for provider "${providerId}".` });
            return;
          }
          runner.providers.secrets.setSecret(key, value);
          const providers = runner.providers.listProviders(runner.getMcpStatus().servers);
          sendJson(res, 200, { ok: true, key: key.toUpperCase(), source: 'dpapi', providers });
          return;
        }
        if (action === 'secret' && method === 'DELETE') {
          const body = await readJsonBody(req).catch(() => ({}));
          const keyRaw =
            parsedUrl.searchParams.get('key') ??
            (typeof body.key === 'string' ? body.key : '');
          const key = keyRaw.trim();
          if (!key) {
            sendJson(res, 400, { error: 'Secret "key" is required.' });
            return;
          }
          if (!runner.providers.validateProviderSecretKey(providerId, key)) {
            sendJson(res, 403, { error: `Secret key "${key.toUpperCase()}" is not permitted for provider "${providerId}".` });
            return;
          }
          const deleted = runner.providers.secrets.deleteSecret(key);
          const providers = runner.providers.listProviders(runner.getMcpStatus().servers);
          sendJson(res, 200, { deleted, key: key.toUpperCase(), providers });
          return;
        }
      }

      // Bounded multimodal attachment upload & lookup (avoids repeated huge base64 payloads)
      if (method === 'POST' && pathname === '/api/v1/attachments') {
        const body = await readJsonBody(req, MAX_ATTACHMENT_BODY_BYTES);
        const wsPath = String(body.workspacePath ?? '').trim();
        const ws = wsPath ? db.ensureWorkspace(wsPath) : null;
        if (!ws) {
          sendJson(res, 400, { error: 'workspacePath is required for attachment upload.' });
          return;
        }
        const mimeRaw = String(body.mimeType ?? 'image/png').toLowerCase().trim();
        const mime = mimeRaw === 'image/jpg' ? 'image/jpeg' : mimeRaw;
        if (!ALLOWED_ATTACHMENT_MIMES.has(mime)) {
          sendJson(res, 400, { error: `Unsupported attachment mimeType: ${mime}` });
          return;
        }
        let b64 = String(body.dataBase64 ?? '').trim();
        const dataUriMatch = /^data:[^;]+;base64,(.+)$/is.exec(b64);
        if (dataUriMatch) b64 = dataUriMatch[1];
        if (!b64) {
          sendJson(res, 400, { error: 'dataBase64 is required.' });
          return;
        }
        const buf = Buffer.from(b64, 'base64');
        if (buf.byteLength === 0 || buf.byteLength > MAX_ATTACHMENT_BINARY_BYTES) {
          sendJson(res, 413, {
            error: `Attachment size out of bounds (max ${MAX_ATTACHMENT_BINARY_BYTES} bytes decoded).`,
          });
          return;
        }
        if (!hasValidImageMagic(mime, buf)) {
          sendJson(res, 400, { error: `Attachment bytes do not match declared MIME type (${mime}).` });
          return;
        }
        const att = db.storeAttachment({
          workspaceId: ws.id,
          name: typeof body.name === 'string' && body.name.trim() ? body.name.trim() : 'image.png',
          mimeType: mime,
          buffer: buf,
        });
        sendJson(res, 201, { attachment: att });
        return;
      }

      const attGetMatch = /^\/api\/v1\/attachments\/([^/]+)$/.exec(pathname);
      if (attGetMatch && method === 'GET') {
        const attId = decodeURIComponent(attGetMatch[1]);
        const loaded = db.readAttachmentBuffer(attId);
        if (!loaded) {
          sendJson(res, 404, { error: 'Attachment not found' });
          return;
        }
        res.writeHead(200, {
          'Content-Type': loaded.attachment.mimeType,
          'Content-Length': loaded.buffer.byteLength,
          'Cache-Control': 'private, max-age=3600',
          'X-Content-Type-Options': 'nosniff',
          'Content-Security-Policy': "sandbox; default-src 'none'",
          'Content-Disposition': `attachment; filename="${loaded.attachment.name.replace(/[^A-Za-z0-9._-]/g, '_')}"`,
        });
        res.end(loaded.buffer);
        return;
      }

      // Conversation cleanup sync
      const convDelMatch = /^\/api\/v1\/conversations\/([^/]+)\/runs$/.exec(pathname);
      if (convDelMatch && method === 'DELETE') {
        const convId = decodeURIComponent(convDelMatch[1]);
        const deletedCount = await runner.cancelAndDeleteConversationRuns(convId);
        sendJson(res, 200, { deletedCount });
        return;
      }

      // Emergency Stop latch
      if (method === 'POST' && pathname === '/api/v1/emergency-stop') {
        const body = await readJsonBody(req);
        const resStop = await runner.triggerEmergencyStop(
          typeof body.reason === 'string' && body.reason.trim() ? body.reason.trim() : undefined
        );
        sendJson(res, 200, resStop);
        return;
      }
      if (method === 'DELETE' && pathname === '/api/v1/emergency-stop') {
        const state = runner.clearEmergencyStop();
        sendJson(res, 200, { emergencyStop: state });
        return;
      }

      // Workspaces & project instructions provenance
      if (method === 'GET' && pathname === '/api/v1/workspaces/instructions') {
        const rawPath = parsedUrl.searchParams.get('path') ?? '';
        if (!rawPath.trim()) {
          sendJson(res, 400, { error: 'Query parameter "path" is required.' });
          return;
        }
        const resolved = fs.realpathSync(path.resolve(rawPath.trim()));
        if (!fs.statSync(resolved).isDirectory()) {
          sendJson(res, 400, { error: `Path is not a directory: ${resolved}` });
          return;
        }
        const info = discoverProjectInstructions(resolved);
        sendJson(res, 200, { workspacePath: resolved, ...info.summary });
        return;
      }
      if (method === 'GET' && pathname === '/api/v1/workspaces') {
        sendJson(res, 200, { workspaces: db.listWorkspaces() });
        return;
      }
      if (method === 'POST' && pathname === '/api/v1/workspaces') {
        const body = await readJsonBody(req);
        const ws = db.ensureWorkspace(
          String(body.rootPath ?? ''),
          typeof body.name === 'string' ? body.name : undefined
        );
        sendJson(res, 200, { workspace: ws });
        return;
      }

      // Memories CRUD (opt-in store, no chat mining)
      if (method === 'GET' && pathname === '/api/v1/memories') {
        const scopeRaw = parsedUrl.searchParams.get('scope');
        const scope =
          scopeRaw === 'workspace' || scopeRaw === 'personal' ? scopeRaw : 'all';
        const workspaceId = parsedUrl.searchParams.get('workspaceId') || null;
        const query = parsedUrl.searchParams.get('query') || undefined;
        const includeExpired = parsedUrl.searchParams.get('includeExpired') === '1';
        sendJson(res, 200, {
          memories: db.listMemories({ scope, workspaceId, query, includeExpired }),
        });
        return;
      }
      if (method === 'POST' && pathname === '/api/v1/memories') {
        const body = await readJsonBody(req);
        const content = String(body.content ?? '').trim();
        if (!content) {
          sendJson(res, 400, { error: 'Memory content is required.' });
          return;
        }
        const check = redactSensitiveText(content);
        if (check.redactedCount > 0) {
          sendJson(res, 400, {
            error: 'Refused to save memory containing secret or credential material.',
          });
          return;
        }
        const scope: MemoryScope = body.scope === 'personal' ? 'personal' : 'workspace';
        let workspaceId = typeof body.workspaceId === 'string' && body.workspaceId.trim()
          ? body.workspaceId.trim()
          : null;
        if (scope === 'workspace' && !workspaceId && typeof body.workspacePath === 'string' && body.workspacePath.trim()) {
          workspaceId = db.ensureWorkspace(body.workspacePath.trim()).id;
        }
        const memory = db.insertMemory({
          workspaceId,
          scope,
          category: typeof body.category === 'string' ? body.category : 'note',
          content,
          tags: Array.isArray(body.tags)
            ? body.tags.filter((t): t is string => typeof t === 'string')
            : [],
          source: typeof body.source === 'string' ? body.source : 'user',
          expiresAt: typeof body.expiresAt === 'string' ? body.expiresAt : null,
        });
        sendJson(res, 201, { memory });
        return;
      }
      const memMatch = /^\/api\/v1\/memories\/([^/]+)$/.exec(pathname);
      if (memMatch) {
        const memId = decodeURIComponent(memMatch[1]);
        if (method === 'PATCH') {
          const body = await readJsonBody(req);
          if (typeof body.content === 'string') {
            const check = redactSensitiveText(body.content);
            if (check.redactedCount > 0) {
              sendJson(res, 400, {
                error: 'Refused to save memory containing secret or credential material.',
              });
              return;
            }
          }
          const updated = db.updateMemory(memId, {
            content: typeof body.content === 'string' ? body.content : undefined,
            category: typeof body.category === 'string' ? body.category : undefined,
            tags: Array.isArray(body.tags)
              ? body.tags.filter((t): t is string => typeof t === 'string')
              : undefined,
            scope:
              body.scope === 'workspace' || body.scope === 'personal' ? body.scope : undefined,
            workspaceId:
              typeof body.workspaceId === 'string'
                ? body.workspaceId
                : body.workspaceId === null
                  ? null
                  : undefined,
            expiresAt:
              typeof body.expiresAt === 'string'
                ? body.expiresAt
                : body.expiresAt === null
                  ? null
                  : undefined,
          });
          if (!updated) {
            sendJson(res, 404, { error: 'Memory not found' });
            return;
          }
          sendJson(res, 200, { memory: updated });
          return;
        }
        if (method === 'DELETE') {
          const deleted = db.deleteMemory(memId);
          if (!deleted) {
            sendJson(res, 404, { error: 'Memory not found' });
            return;
          }
          sendJson(res, 200, { deleted: true });
          return;
        }
      }

      // Runs list & create
      if (method === 'GET' && pathname === '/api/v1/runs') {
        const limit = Number(parsedUrl.searchParams.get('limit') ?? '50');
        const convFilter = parsedUrl.searchParams.get('conversationId') || null;
        sendJson(res, 200, { runs: db.listRuns(limit, convFilter) });
        return;
      }

      if (method === 'POST' && pathname === '/api/v1/runs') {
        const body = await readJsonBody(req);
        if (body.permissionMode === 'bypass' && auth.via !== 'token') {
          sendJson(res, 403, { error: 'permissionMode "bypass" requires bearer token authentication.' });
          return;
        }
        const result = runner.createAndStartRun({
          goal: String(body.goal ?? ''),
          workspacePath: String(body.workspacePath ?? ''),
          clientRequestId: typeof body.clientRequestId === 'string' ? body.clientRequestId : null,
          parentRunId: typeof body.parentRunId === 'string' ? body.parentRunId : null,
          conversationId: typeof body.conversationId === 'string' ? body.conversationId : null,
          branchMessageId: typeof body.branchMessageId === 'string' ? body.branchMessageId : null,
          historyMessages: Array.isArray(body.historyMessages) ? body.historyMessages : undefined,
          continueFrom:
            typeof body.continueFrom?.runId === 'string' && Array.isArray(body.continueFrom.messages)
              ? { runId: body.continueFrom.runId, messages: body.continueFrom.messages }
              : null,
          mode: body.mode === 'plan' ? 'plan' : 'execute',
          notifyOnWait: Boolean(body.notifyOnWait),
          model: typeof body.model === 'string' && body.model.trim() ? body.model.trim() : null,
          profile: typeof body.profile === 'string' && body.profile.trim() ? body.profile.trim() : 'default',
          toolProfile:
            body.toolProfile === 'full' ||
            body.toolProfile === 'adaptive' ||
            body.toolProfile === 'coding' ||
            body.toolProfile === 'research' ||
            body.toolProfile === 'writing' ||
            body.toolProfile === 'desktop' ||
            body.toolProfile === 'rea' ||
            body.toolProfile === 'auto'
              ? (body.toolProfile as ToolProfileName)
              : 'full',
          pinnedTools: Array.isArray(body.pinnedTools)
            ? body.pinnedTools.filter((x): x is string => typeof x === 'string')
            : undefined,
          verifyEnabled: Boolean(body.verifyEnabled),
          verifyMaxRepairs:
            typeof body.verifyMaxRepairs === 'number' && Number.isFinite(body.verifyMaxRepairs)
              ? Math.max(0, Math.min(2, Math.floor(body.verifyMaxRepairs)))
              : undefined,
          enableMcpTools: Boolean(body.enableMcpTools),
          enableMemory: Boolean(body.enableMemory),
          inferenceParams:
            body.inferenceParams && typeof body.inferenceParams === 'object' && !Array.isArray(body.inferenceParams)
              ? (body.inferenceParams as Record<string, unknown>)
              : null,
          contextBudget:
            body.contextBudget && typeof body.contextBudget === 'object' && !Array.isArray(body.contextBudget)
              ? (body.contextBudget as Record<string, number | boolean>)
              : null,
          disabledTools: Array.isArray(body.disabledTools)
            ? body.disabledTools.filter((x): x is string => typeof x === 'string')
            : undefined,
          disabledToolCategories: Array.isArray(body.disabledToolCategories)
            ? body.disabledToolCategories.filter((x): x is string => typeof x === 'string')
            : undefined,
          permissionMode:
            body.permissionMode === 'ask' || body.permissionMode === 'bypass'
              ? body.permissionMode
              : 'auto',
          alwaysAllowedTools: Array.isArray(body.alwaysAllowedTools)
            ? body.alwaysAllowedTools.filter((x): x is string => typeof x === 'string')
            : undefined,
          priority: typeof body.priority === 'number' ? body.priority : 0,
          budget:
            body.budget && typeof body.budget === 'object' && !Array.isArray(body.budget)
              ? (body.budget as Record<string, number>)
              : null,
          policyOverride:
            body.policyOverride && typeof body.policyOverride === 'object' && !Array.isArray(body.policyOverride)
              ? (body.policyOverride as Record<string, unknown>)
              : null,
        });
        sendJson(res, result.created ? 201 : 200, {
          run: result.run,
          deduplicated: !result.created,
        });
        return;
      }

      if (pathname === '/api/v1/performance' && method === 'GET') {
        sendJson(res, 200, { metrics: runner.getPerformance() });
        return;
      }

      // Single run routes: /api/v1/runs/:id[...]
      const runMatch = /^\/api\/v1\/runs\/([^/]+)(?:\/(.*))?$/.exec(pathname);
      if (runMatch) {
        const runId = decodeURIComponent(runMatch[1]);
        const sub = runMatch[2] ?? '';

        if (sub === '' && method === 'GET') {
          const run = db.getRun(runId);
          if (!run) {
            sendJson(res, 404, { error: 'Run not found' });
            return;
          }
          sendJson(res, 200, {
            run,
            attempts: db.getToolAttempts(runId),
            decisions: db.getDecisions(runId),
            artifacts: db.listArtifacts(runId),
            steering: db.listSteering(runId),
            snapshots: db.listFileSnapshots(runId),
            activity: runner.getActivity(runId),
            pausing: runner.isPausing(runId),
          });
          return;
        }

        if (sub === 'follow-ups' && method === 'POST') {
          const gone = new AbortController();
          res.once('close', () => gone.abort());
          const text = await runner.getFollowUps(runId, gone.signal);
          if (gone.signal.aborted) return;
          if (text === null) sendJson(res, 404, { error: 'Run not found' });
          else sendJson(res, 200, { text });
          return;
        }

        if (sub === '' && method === 'DELETE') {
          const existing = db.getRun(runId);
          if (!existing) {
            sendJson(res, 404, { error: 'Run not found' });
            return;
          }
          if (
            existing.status !== 'completed' &&
            existing.status !== 'failed' &&
            existing.status !== 'cancelled'
          ) {
            await runner.controlRun(runId, { action: 'cancel' }).catch(() => {});
          }
          const deleted = db.deleteRun(runId);
          sendJson(res, 200, { deleted });
          return;
        }

        if (sub === 'export' && method === 'GET') {
          const wanted = new Set((parsedUrl.searchParams.get('include') ?? '').split(','));
          const exported = buildRunExport(db, runId, {
            payloads: wanted.has('payloads'),
            reasoning: wanted.has('reasoning'),
            artifacts: wanted.has('artifacts'),
          });
          if (!exported) {
            sendJson(res, 404, { error: 'Run not found' });
            return;
          }
          sendJson(res, 200, exported);
          return;
        }

        if (sub === 'events' && method === 'GET') {
          const run = db.getRun(runId);
          if (!run) {
            sendJson(res, 404, { error: 'Run not found' });
            return;
          }
          const afterSeqHeader = req.headers['last-event-id'];
          const afterSeqParam = parsedUrl.searchParams.get('afterSeq');
          const afterSeq = Number.parseInt(
            afterSeqParam ?? (typeof afterSeqHeader === 'string' ? afterSeqHeader : '0'),
            10
          ) || 0;

          res.writeHead(200, {
            'Content-Type': 'text/event-stream; charset=utf-8',
            'Cache-Control': 'no-cache, no-transform',
            Connection: 'keep-alive',
          });
          res.flushHeaders?.();
          activeSseResponses.add(res);

          let lastSentSeq = afterSeq;
          const sendEvent = (ev: { seq: number; type: string; payload: Record<string, unknown>; createdAt: string }) => {
            if (ev.seq <= lastSentSeq) return;
            lastSentSeq = ev.seq;
            res.write(`id: ${ev.seq}\nevent: ${ev.type}\ndata: ${JSON.stringify(ev)}\n\n`);
          };

          // Subscribe BEFORE replay so no event between replay and live is ever missed
          const liveBuffer: Array<{ seq: number; type: string; payload: Record<string, unknown>; createdAt: string }> = [];
          let replaying = true;
          const unsubscribe = runner.subscribe(runId, (ev) => {
            if (replaying) {
              liveBuffer.push(ev);
            } else {
              sendEvent(ev);
            }
          });

          const past = db.getEventsAfter(runId, afterSeq);
          for (const ev of past) sendEvent(ev);
          replaying = false;
          for (const ev of liveBuffer) sendEvent(ev);
          liveBuffer.length = 0;

          // no id: it must not move the client's place in the history
          const sendActivity = (activity: unknown) => {
            res.write(`event: run.activity\ndata: ${JSON.stringify(activity)}\n\n`);
          };
          const unsubscribeActivity = runner.subscribeActivity(runId, sendActivity);
          const activityNow = runner.getActivity(runId);
          if (activityNow) sendActivity(activityNow);

          const heartbeat = setInterval(() => {
            try {
              res.write(': heartbeat\n\n');
            } catch {
              // ignore
            }
          }, 15_000);
          heartbeat.unref();

          req.on('close', () => {
            clearInterval(heartbeat);
            unsubscribe();
            unsubscribeActivity();
            activeSseResponses.delete(res);
          });
          return;
        }

        if (sub === 'control' && method === 'POST') {
          const body = await readJsonBody(req);
          const updated = await runner.controlRun(runId, {
            action: body.action as
              | 'pause'
              | 'resume'
              | 'cancel'
              | 'steer'
              | 'steer_update'
              | 'steer_delete'
              | 'steer_reorder'
              | 'reprioritize'
              | 'approve_plan'
              | 'keep_going'
              | 'retry_with_evidence',
            now: body.now === true,
            message: typeof body.message === 'string' ? body.message : undefined,
            parts: Array.isArray(body.parts) ? body.parts : undefined,
            kind:
              typeof body.kind === 'string'
                ? (body.kind as 'immediate' | 'next_turn' | 'follow_up')
                : undefined,
            steeringId: typeof body.steeringId === 'string' ? body.steeringId : undefined,
            orderedIds: Array.isArray(body.orderedIds)
              ? body.orderedIds.filter((x): x is string => typeof x === 'string')
              : undefined,
            priority: typeof body.priority === 'number' ? body.priority : undefined,
            expectedRevision:
              typeof body.expectedRevision === 'number' ? body.expectedRevision : undefined,
            expectedPlanRevision:
              typeof body.expectedPlanRevision === 'number'
                ? body.expectedPlanRevision
                : undefined,
          });
          sendJson(res, 200, { run: updated, steering: db.listSteering(runId) });
          return;
        }

        const decMatch = /^decisions\/([^/]+)$/.exec(sub);
        if (decMatch && method === 'POST') {
          const decisionId = decodeURIComponent(decMatch[1]);
          const body = await readJsonBody(req);
          const decision = body.decision;
          if (decision !== 'approve' && decision !== 'deny' && decision !== 'answer') {
            sendJson(res, 400, { error: 'decision must be "approve", "deny", or "answer"' });
            return;
          }
          const actionRevision = Number(body.actionRevision);
          if (!Number.isInteger(actionRevision)) {
            sendJson(res, 400, { error: 'actionRevision integer is required' });
            return;
          }
          const result = await runner.resolveDecision(runId, decisionId, {
            decision,
            actionRevision,
            reason: typeof body.reason === 'string' ? body.reason : undefined,
            answer: body.answer,
            acceptedHunks: Array.isArray(body.acceptedHunks)
              ? body.acceptedHunks.filter((n): n is number => typeof n === 'number' && Number.isInteger(n))
              : undefined,
            editedMemory:
              body.editedMemory && typeof body.editedMemory === 'object' && !Array.isArray(body.editedMemory)
                ? (body.editedMemory as Record<string, unknown>)
                : undefined,
            grant: body.grant === 'app' || body.grant === 'desktop' || body.grant === 'shell' ? body.grant : undefined,
          });
          if (!result.accepted) {
            sendJson(res, 409, {
              accepted: false,
              error: result.reason ?? 'Decision already resolved or stale',
              decision: result.decision,
            });
            return;
          }
          sendJson(res, 200, result);
          return;
        }

        if (sub === 'context' && method === 'GET') {
          const breakdown = await runner.getRunContextBreakdown(runId);
          if (!breakdown) {
            sendJson(res, 404, { error: 'Run not found' });
            return;
          }
          sendJson(res, 200, breakdown);
          return;
        }

        if (sub === 'context' && method === 'POST') {
          const body = await readJsonBody(req);
          const action = body.action;
          if (action !== 'pin' && action !== 'unpin' && action !== 'exclude' && action !== 'restore') {
            sendJson(res, 400, { error: 'action must be "pin", "unpin", "exclude", or "restore"' });
            return;
          }
          const updated = await runner.updateRunContextControl(runId, {
            action,
            messageIndex:
              typeof body.messageIndex === 'number' && Number.isInteger(body.messageIndex)
                ? body.messageIndex
                : undefined,
            artifactId: typeof body.artifactId === 'string' ? body.artifactId : undefined,
          });
          if (!updated) {
            sendJson(res, 404, { error: 'Run not found' });
            return;
          }
          sendJson(res, 200, updated);
          return;
        }

        if (sub === 'snapshots' && method === 'GET') {
          const run = db.getRun(runId);
          if (!run) {
            sendJson(res, 404, { error: 'Run not found' });
            return;
          }
          sendJson(res, 200, { snapshots: db.listFileSnapshots(runId) });
          return;
        }

        if (sub === 'revert' && method === 'POST') {
          const body = await readJsonBody(req);
          const modeRaw = body.mode;
          const mode = modeRaw === 'check' || modeRaw === 'force' ? modeRaw : 'apply';
          const result = runner.revertTurn(runId, {
            turnIndex:
              typeof body.turnIndex === 'number' && Number.isInteger(body.turnIndex)
                ? body.turnIndex
                : undefined,
            snapshotId: typeof body.snapshotId === 'string' ? body.snapshotId : undefined,
            mode,
          });
          if (mode === 'apply' && result.hasConflicts) {
            sendJson(res, 409, result);
            return;
          }
          sendJson(res, 200, result);
          return;
        }

        const artPinMatch = /^artifacts\/([^/]+)\/pin$/.exec(sub);
        if (artPinMatch && method === 'POST') {
          const artifactId = decodeURIComponent(artPinMatch[1]);
          const body = await readJsonBody(req);
          const updated = db.setArtifactPinned(runId, artifactId, Boolean(body.pinned));
          if (!updated) {
            sendJson(res, 404, { error: 'Artifact not found' });
            return;
          }
          sendJson(res, 200, { artifact: updated });
          return;
        }

        const artMatch = /^artifacts\/([^/]+)$/.exec(sub);
        if (artMatch && method === 'DELETE') {
          const artifactId = decodeURIComponent(artMatch[1]);
          const force = parsedUrl.searchParams.get('force') === '1';
          const resDel = db.deleteArtifact(runId, artifactId, force);
          if (!resDel.deleted) {
            sendJson(res, resDel.reason?.includes('pinned') ? 409 : 404, {
              deleted: false,
              error: resDel.reason ?? 'Artifact not found',
            });
            return;
          }
          sendJson(res, 200, { deleted: true });
          return;
        }

        if (artMatch && method === 'GET') {
          const artifactId = decodeURIComponent(artMatch[1]);
          const modeParam = parsedUrl.searchParams.get('mode');
          if (!modeParam) {
            const offset = Number(parsedUrl.searchParams.get('offset') ?? '0');
            const limit = Number(parsedUrl.searchParams.get('limit') ?? '32768');
            const data = db.readArtifactRange(runId, artifactId, offset, limit);
            if (!data) {
              sendJson(res, 404, { error: 'Artifact not found' });
              return;
            }
            sendJson(res, 200, data);
            return;
          }

          const run = db.getRun(runId);
          if (!run) {
            sendJson(res, 404, { error: 'Run not found' });
            return;
          }
          const validModes = new Set<ArtifactQueryMode>(['range', 'search', 'regex', 'json_path', 'symbol']);
          if (!validModes.has(modeParam as ArtifactQueryMode)) {
            sendJson(res, 400, { error: `Invalid artifact query mode: ${modeParam}` });
            return;
          }
          const loaded = db.readArtifactFullText(run.workspaceId, artifactId);
          if (!loaded) {
            sendJson(res, 404, { error: 'Artifact not found in workspace' });
            return;
          }
          const parseOptInt = (key: string): number | undefined => {
            const v = parsedUrl.searchParams.get(key);
            if (v === null || v === '') return undefined;
            const n = Number.parseInt(v, 10);
            return Number.isFinite(n) ? n : undefined;
          };
          const aborter = new AbortController();
          const onClose = () => aborter.abort();
          res.once('close', onClose);
          try {
            if (res.destroyed) return;
            const queryRes = await queryArtifactContent(loaded.content, {
              mode: modeParam as ArtifactQueryMode,
              startLine: parseOptInt('startLine'),
              endLine: parseOptInt('endLine'),
              offset: parseOptInt('offset'),
              limit: parseOptInt('limit'),
              query: parsedUrl.searchParams.get('query') ?? undefined,
              pattern: parsedUrl.searchParams.get('pattern') ?? undefined,
              jsonPath: parsedUrl.searchParams.get('jsonPath') ?? undefined,
              symbol: parsedUrl.searchParams.get('symbol') ?? undefined,
              caseSensitive: parsedUrl.searchParams.get('caseSensitive') === '1',
              contextLines: parseOptInt('contextLines'),
              maxMatches: parseOptInt('maxMatches'),
            }, aborter.signal);
            if (res.destroyed) return;
            if (queryRes.error) {
              sendJson(res, 400, { artifact: loaded.artifact, ...queryRes });
              return;
            }
            sendJson(res, 200, { artifact: loaded.artifact, ...queryRes });
            return;
          } finally {
            res.removeListener('close', onClose);
          }
        }
      }

      sendJson(res, 404, { error: 'Not found' });
    } catch (err) {
      if (err instanceof StaleRevisionError) {
        sendJson(res, 409, { error: err.message });
        return;
      }
      if (err instanceof StorageQuotaExceededError) {
        sendJson(res, 507, { error: err.message });
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      logger.error('HTTP handler error', { path: req.url, error: msg });
      sendJson(res, 400, { error: redactSensitiveText(msg).text });
    }
  });

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(cfg.port, cfg.host, () => {
      server.off('error', reject);
      const addr = server.address();
      if (addr && typeof addr === 'object') {
        actualPort = addr.port;
        allowedOrigins.add(`http://127.0.0.1:${actualPort}`);
        allowedOrigins.add(`http://localhost:${actualPort}`);
        const callbackUrl = `http://127.0.0.1:${actualPort}/api/v1/hf/oauth/callback`;
        hfHandler = createHfHttpHandler({
          broker: new HfBroker({ provider: createHfProvider(), vault: createHfVault(cfg.dataDir), callbackUrl }),
          port: actualPort,
          trustedOrigin: new URL(cfg.llamaUrl).origin,
          authenticateBootstrap: (req) => {
            const auth = authenticate(req, true);
            return auth.ok && auth.via === 'cookie';
          }
        });
        phoneAccess = params.phoneAccess?.(`http://127.0.0.1:${actualPort}`);
        phoneAccess?.resume();
        params.emergencyKey?.start();
      }
      resolve();
    });
  });

  return {
    server,
    port: actualPort,
    async close(): Promise<void> {
      hfHandler?.close();
      dictationKey.stop();
      params.emergencyKey?.stop();
      phoneAccess?.stop();
      for (const sseRes of activeSseResponses) {
        try {
          sseRes.end();
        } catch {
          // ignore
        }
      }
      activeSseResponses.clear();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}
