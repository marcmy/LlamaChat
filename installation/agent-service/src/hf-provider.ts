import { HF_ACCOUNT_SCOPES, HfBrokerError, type HfDataset, type HfProvider, type HfMcpRequest, type HfTokens, type HfTraceUpload, type HfUser } from './hf-broker.ts';

const BASE = 'https://huggingface.co';
const RESPONSE_LIMIT = 2 * 1024 * 1024;
const MAX_TRACE_BYTES = 10 * 1024 * 1024;
const LOGO = 'https://cdn.jsdelivr.net/npm/@ggml-org/llama-brand@0.1.0/logo/svg/app/web/maskable-icon-512x512.svg';
type Fetcher = (url: string, init?: RequestInit) => Promise<Response>;
function invalid(): never { throw new HfBrokerError('invalid_request'); }
function rejected(): never { throw new HfBrokerError('provider_rejected'); }
function blocked(): never { throw new HfBrokerError('forbidden'); }
function segment(value: string): boolean {
  return value.length > 0 && value.length <= 128 && /^[\w.-]+$/.test(value) && value !== '.' && value !== '..';
}
function repoParts(value: string): [string, string] {
  if (typeof value !== 'string') return invalid();
  const parts = value.split('/');
  if (parts.length !== 2 || !parts.every(segment)) return invalid();
  return [parts[0], parts[1]];
}
function checkUpload(upload: HfTraceUpload): [string, string] {
  if (!upload || typeof upload.path !== 'string' || upload.path.length > 512 ||
      upload.path.split('/').some(p => !p || p === '.' || p === '..' || /[\\\x00-\x1f\x7f]/.test(p)) ||
      typeof upload.content !== 'string' || Buffer.byteLength(upload.content) > MAX_TRACE_BYTES ||
      typeof upload.commitMessage !== 'string' || upload.commitMessage.length > 512 ||
      typeof upload.isPrivate !== 'boolean') return invalid();
  return repoParts(upload.repoId);
}
function validateRedirect(url: string): void {
  let parsed: URL;
  try { parsed = new URL(url); } catch { return invalid(); }
  if (parsed.protocol !== 'http:' || parsed.hostname !== '127.0.0.1' ||
      !parsed.port || parsed.pathname !== '/api/v1/hf/oauth/callback' ||
      parsed.username || parsed.password || parsed.search || parsed.hash) invalid();
}
function bearer(token: string): Record<string, string> {
  if (typeof token !== 'string' || !token || token.length > 16_384 || /[\r\n]/.test(token)) invalid();
  return { Authorization: `Bearer ${token}` };
}
async function bodyJson(response: Response): Promise<unknown> {
  const reader = response.body?.getReader();
  if (!reader) rejected();
  let total = 0;
  const chunks: Uint8Array[] = [];
  try {
    for (;;) {
      const part = await reader!.read();
      if (part.done) break;
      total += part.value.byteLength;
      if (total > RESPONSE_LIMIT) {
        await reader!.cancel().catch(() => {});
        rejected();
      }
      chunks.push(part.value);
    }
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch { return rejected(); }
}
function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return rejected();
  return value as Record<string, unknown>;
}
function ensureOk(response: Response): void {
  if (response.ok) return;
  void response.body?.cancel().catch(() => {});
  if (response.status === 403 || response.status === 409) blocked();
  if (response.status >= 500 || response.status === 429) throw new HfBrokerError('provider_unavailable');
  rejected();
}

export function validateHfMcpEndpoint(value: string): string {
  let url: URL;
  try { url = new URL(value); } catch { return invalid(); }
  if (url.protocol !== 'https:' || !['hf.co', 'huggingface.co'].includes(url.hostname) ||
      url.port || url.username || url.password || url.hash || url.pathname !== '/mcp' ||
      [...url.searchParams.keys()].some(k => k !== 'login' && k !== 'bouquet') || url.href.length > 2048) return invalid();
  return url.href;
}
const MCP_METHODS = new Set([
  'server/discover', 'subscriptions/listen', 'initialize', 'notifications/initialized', 'notifications/cancelled', 'notifications/progress', 'ping',
  'tools/list', 'tools/call', 'prompts/list', 'prompts/get', 'resources/list', 'resources/read',
  'resources/templates/list', 'resources/subscribe', 'resources/unsubscribe', 'completion/complete', 'logging/setLevel'
]);
function validateMcpBody(body: string): void {
  if (Buffer.byteLength(body) > 1024 * 1024) invalid();
  let value: unknown;
  try { value = JSON.parse(body); } catch { return invalid(); }
  if (!value || typeof value !== 'object' || Array.isArray(value)) return invalid();
  const msg = value as Record<string, unknown>;
  if (msg.jsonrpc !== '2.0') return invalid();
  if (typeof msg.method === 'string') { if (!MCP_METHODS.has(msg.method)) invalid(); }
  else if (!('id' in msg) || (!('result' in msg) && !('error' in msg))) invalid();
}
/** Only fixed provider endpoints. The injected fetch is for synthetic tests, never request configuration. */
export function createHfProvider(fetcher: Fetcher = fetch): HfProvider {
  let registration: { redirectUrl: string; promise: Promise<string> } | undefined;
  async function request(path: string, init: RequestInit = {}): Promise<Response> {
    const url = new URL(path, BASE);
    if (url.origin !== BASE || url.username || url.password) return invalid();
    try {
      const bodyBytes = typeof init.body === 'string' ? Buffer.byteLength(init.body) : 0;
      const deadline = AbortSignal.timeout(60_000 + Math.ceil(bodyBytes / (32 * 1024)) * 1000);
      const signal = init.signal ? AbortSignal.any([deadline, init.signal]) : deadline;
      const response = await fetcher(url.href, { ...init, redirect: 'error', signal });
      if (response.status >= 300 && response.status < 400) {
        void response.body?.cancel().catch(() => {});
        rejected();
      }
      return response;
    } catch (error) {
      if (error instanceof HfBrokerError) throw error;
      throw new HfBrokerError('provider_unavailable');
    }
  }
  async function postJson(path: string, data: unknown, token?: string, signal?: AbortSignal): Promise<Response> {
    return request(path, { method: 'POST', headers: { ...(token ? bearer(token) : {}), 'Content-Type': 'application/json' }, body: JSON.stringify(data), signal });
  }
  async function tokenRequest(fields: Record<string, string>): Promise<HfTokens> {
    const now = Date.now();
    const response = await request('/oauth/token', {
      method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams(fields).toString()
    });
    ensureOk(response);
    const result = object(await bodyJson(response));
    if (typeof result.access_token !== 'string' || !result.access_token) return rejected();
    return {
      accessToken: result.access_token,
      ...(typeof result.refresh_token === 'string' ? { refreshToken: result.refresh_token } : {}),
      ...(typeof result.expires_in === 'number' && Number.isFinite(result.expires_in) && result.expires_in >= 0
        ? { expiresAt: now + result.expires_in * 1000 } : {}),
      ...(typeof result.scope === 'string' ? { scope: result.scope } : {})
    };
  }
  return {
    async mcp(token: string, request: HfMcpRequest) {
      const endpoint = new URL(validateHfMcpEndpoint(request.endpoint));
      if (endpoint.hostname === 'hf.co') endpoint.hostname = 'huggingface.co';
      if (!['GET', 'POST', 'DELETE'].includes(request.method)) return invalid();
      if (request.method === 'POST') {
        if (typeof request.body !== 'string') return invalid();
        validateMcpBody(request.body);
      } else if (request.body !== undefined) return invalid();
      const headers: Record<string, string> = bearer(token);
      const allowed = new Set(['accept', 'content-type', 'mcp-protocol-version', 'mcp-session-id', 'last-event-id']);
      for (const [key, value] of Object.entries(request.headers)) {
        if (!allowed.has(key.toLowerCase()) || typeof value !== 'string' || value.length > 1024 || /[\r\n]/.test(value)) return invalid();
        headers[key] = value;
      }
      try {
        const deadline = AbortSignal.timeout(5 * 60_000);
        const signal = request.signal ? AbortSignal.any([deadline, request.signal]) : deadline;
        const response = await fetcher(endpoint.href, { method: request.method, headers, body: request.body, redirect: 'error', signal });
        if (response.status >= 300 && response.status < 400) {
          void response.body?.cancel().catch(() => {});
          return rejected();
        }
        return response;
      } catch (error) {
        if (error instanceof HfBrokerError) throw error;
        throw new HfBrokerError('provider_unavailable');
      }
    },
    async register(redirectUrl) {
      validateRedirect(redirectUrl);
      if (registration?.redirectUrl === redirectUrl) return registration.promise;
      const promise = (async () => {
        const response = await postJson('/oauth/register', {
          client_name: 'Llama Chat',
          grant_types: ['authorization_code', 'refresh_token'],
          logo_uri: LOGO, redirect_uris: [redirectUrl], response_types: ['code'],
          scope: HF_ACCOUNT_SCOPES.join(' '), token_endpoint_auth_method: 'none'
        });
        ensureOk(response);
        const result = object(await bodyJson(response));
        if (typeof result.client_id !== 'string' || !result.client_id || result.client_id.length > 1024) return rejected();
        return result.client_id;
      })();
      const current = { redirectUrl, promise };
      registration = current;
      try { return await promise; } catch (error) {
        if (registration === current) registration = undefined;
        throw error;
      }
    },
    exchange(clientId, code, verifier, redirectUrl) {
      validateRedirect(redirectUrl);
      return tokenRequest({ client_id: clientId, code, code_verifier: verifier, redirect_uri: redirectUrl, grant_type: 'authorization_code' });
    },
    refresh(clientId, token) {
      return tokenRequest({ client_id: clientId, refresh_token: token, grant_type: 'refresh_token' });
    },
    async whoAmI(token) {
      const response = await request('/api/whoami-v2', { headers: bearer(token) });
      if (response.status === 401) { void response.body?.cancel().catch(() => {}); return null; }
      ensureOk(response);
      const data = object(await bodyJson(response));
      if (typeof data.name !== 'string' || !segment(data.name)) return rejected();
      const auth = data.auth && typeof data.auth === 'object' ? data.auth as Record<string, unknown> : {};
      const access = auth.accessToken && typeof auth.accessToken === 'object' ? auth.accessToken as Record<string, unknown> : {};
      const user: HfUser = { name: data.name };
      if (typeof data.fullname === 'string') user.fullname = data.fullname.slice(0, 512);
      if (typeof access.role === 'string') user.tokenRole = access.role.slice(0, 64);
      return user;
    },
    async listDatasets(token, author, signal): Promise<HfDataset[]> {
      if (!segment(author)) return invalid();
      const query = new URLSearchParams({ author, direction: '-1', limit: '100', sort: 'lastModified' });
      const response = await request('/api/datasets?' + query, { headers: bearer(token), signal });
      ensureOk(response);
      const data = await bodyJson(response);
      if (!Array.isArray(data)) return rejected();
      return data.slice(0, 100).flatMap((d) => {
        if (typeof d?.id !== 'string') return [];
        try { repoParts(d.id); return [{ id: d.id, isPrivate: d.private === true }]; } catch { return []; }
      });
    },
    async uploadTrace(token, upload, signal) {
      const [owner, name] = checkUpload(upload);
      const repo = owner + '/' + name;
      const api = '/api/datasets/' + repo;
      const bytes = Buffer.from(upload.content, 'utf8');
      const existing = await request(api, { headers: bearer(token), signal });
      if (existing.status === 404) {
        void existing.body?.cancel().catch(() => {});
        ensureOk(await postJson('/api/repos/create', { name, organization: owner, private: upload.isPrivate, type: 'dataset' }, token, signal));
      } else {
        ensureOk(existing);
        void existing.body?.cancel().catch(() => {});
      }
      const preupload = await postJson(api + '/preupload/main', {
        files: [{ path: upload.path, sample: bytes.subarray(0, 512).toString('base64'), size: bytes.length }]
      }, token, signal);
      ensureOk(preupload);
      const data = object(await bodyJson(preupload));
      if (!Array.isArray(data.files) || data.files[0]?.uploadMode !== 'regular') return blocked();
      const commit = await request(api + '/commit/main', {
        method: 'POST', headers: { ...bearer(token), 'Content-Type': 'application/x-ndjson' }, signal,
        body: [
          { key: 'header', value: { description: '', summary: upload.commitMessage } },
          { key: 'file', value: { content: bytes.toString('base64'), encoding: 'base64', path: upload.path } }
        ].map(line => JSON.stringify(line)).join('\n')
      });
      ensureOk(commit);
      void commit.body?.cancel().catch(() => {});
      return BASE + '/datasets/' + repo + '/blob/main/' + encodeURIComponent(upload.path);
    }
  };
}
