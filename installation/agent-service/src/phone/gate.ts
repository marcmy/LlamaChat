import crypto from 'node:crypto';
import http from 'node:http';
import http2 from 'node:http2';
import net from 'node:net';
import { pairingPage } from './pairing-page.ts';

/**
 * The door for the user's phone: the one part of LlamaChat that other devices on the home network
 * can reach. llama-server and the Agent Service stay on 127.0.0.1 and see only what passes here.
 *
 * It lets a request through when it comes from the same local network, over TLS, for this address,
 * from its own page, with the secret of a paired phone.
 */

export interface PhoneDevice {
  id: string;
  name: string;
  /** SHA-256 of the phone's secret; the secret itself is only on the phone. */
  secretHash: string;
  addedAt: number;
  lastSeenAt: number;
}

export interface PhoneGateOptions {
  address: string;
  netmask: string;
  port: number;
  /** Names besides the address that the gate answers to. */
  names: string[];
  ca: string;
  cert: string;
  key: string;
  routerUrl: string;
  agentUrl: string;
  devices: PhoneDevice[];
  onPaired(device: PhoneDevice): void;
  /** The code was used up, by a phone or by wrong tries. */
  onPairingEnded(reason: 'paired' | 'tries'): void;
  onSeen(id: string, at: number): void;
  onError(message: string): void;
}

export interface PhoneGate {
  port: number;
  close(): Promise<void>;
  removeDevice(id: string): void;
  setPairing(pairing: { codeHash: string; expiresAt: number } | null): void;
}

export const AGENT_PREFIX = '/agent-service';
/** Marks a phone's request for the Agent Service, which then refuses what only this PC may do. */
export const PHONE_HEADER = 'x-llama-phone';
export const MAX_DEVICES = 10;
const COOKIE = '__Host-llama-phone';
const AGENT_COOKIE = 'llama_agent_sid';
/** A phone that was not used for this long has to be paired again. */
export const IDLE_LIMIT_MS = 90 * 24 * 60 * 60 * 1000;
const PAIRING_TRIES = 5;
const SEEN_EVERY_MS = 60_000;
const MAX_CONNECTIONS = 200;
const TLS_HANDSHAKE = 0x16;
/** The one WebSocket of the page: the text that appears while the user dictates. */
const SOCKET_PATH = '/v1/realtime';

const NOT_FORWARDED = new Set([
  'connection', 'cookie', 'expect', 'forwarded', 'host', 'http2-settings', 'keep-alive', 'origin',
  'proxy-authorization', 'proxy-connection', 'referer', 'te', 'trailer', 'transfer-encoding',
  'upgrade', 'via', 'x-agent-token', PHONE_HEADER,
]);
const NOT_RETURNED = new Set([
  'connection', 'keep-alive', 'proxy-authenticate', 'proxy-connection', 'set-cookie', 'te',
  'trailer', 'transfer-encoding', 'upgrade',
]);
// browsers ask for these without the cookie, and they say nothing about the PC
const PUBLIC_FILE = /^\/(manifest\.webmanifest|favicon\.(ico|svg)|(apple-touch|maskable|pwa)-[\w-]+\.png)$/;

export const sha256 = (text: string) => crypto.createHash('sha256').update(text).digest('hex');

function sameHash(a: string, b: string): boolean {
  const left = Buffer.from(a, 'hex'), right = Buffer.from(b, 'hex');
  return left.length === 32 && right.length === 32 && crypto.timingSafeEqual(left, right);
}

const ipv4 = (address: string) =>
  address.split('.').reduce((all, part) => ((all << 8) | Number(part)) >>> 0, 0);

export function isSameNetwork(remote: string | undefined, address: string, netmask: string): boolean {
  const peer = (remote ?? '').replace(/^::ffff:/i, '');
  if (!net.isIPv4(peer)) return false;
  const mask = ipv4(netmask);
  return (ipv4(peer) & mask) >>> 0 === (ipv4(address) & mask) >>> 0;
}

/**
 * What a phone cannot do in the Agent Service: change who has access, hand in or remove keys and
 * accounts, and take the PC's dictation key.
 */
export function phoneMayUse(pathname: string): boolean {
  let path = pathname;
  try {
    path = decodeURIComponent(pathname);
  } catch {
    return false;
  }
  path = path.toLowerCase().replace(/[\\/]+/g, '/');
  return !path.includes('/../') && !/^\/api\/v1\/(phone|hf|dictation-key|chats\/setup|providers\/[^/]+\/secret)(\/|$)/.test(path);
}

function deviceName(agent: string): string {
  if (/iPhone/.test(agent)) return 'iPhone';
  if (/iPad/.test(agent)) return 'iPad';
  if (/Android/.test(agent)) return /Mobile/.test(agent) ? 'Android phone' : 'Android tablet';
  return 'Computer';
}

function cookiesOf(header: string | undefined): Map<string, string> {
  const out = new Map<string, string>();
  for (const part of (header ?? '').split(';')) {
    const at = part.indexOf('=');
    if (at > 0) out.set(part.slice(0, at).trim(), part.slice(at + 1).trim());
  }
  return out;
}

type Request = http2.Http2ServerRequest;
type Response = http2.Http2ServerResponse;

function answer(res: Response, status: number, type: string, body: string | Buffer, headers: http.OutgoingHttpHeaders = {}) {
  res.writeHead(status, {
    'cache-control': 'no-store',
    'content-type': type,
    'referrer-policy': 'no-referrer',
    'x-content-type-options': 'nosniff',
    ...headers,
  });
  res.end(res.req.method === 'HEAD' ? undefined : body);
}
const answerJson = (res: Response, status: number, body: unknown, headers?: http.OutgoingHttpHeaders) =>
  answer(res, status, 'application/json; charset=utf-8', JSON.stringify(body), headers);

/** Ends an answer that has begun, so that the page sees it broke off. */
function breakOff(res: Response) {
  if (res.stream) res.stream.destroy();
  else (res as unknown as http.ServerResponse).destroy();
}

export async function startPhoneGate(options: PhoneGateOptions): Promise<PhoneGate> {
  const devices = new Map(options.devices.map((device) => [device.id, { ...device }]));
  /** What ends each open connection of a phone. */
  const open = new Map<string, Set<() => void>>();
  const sockets = new Set<net.Socket>();
  const certificate = Buffer.from(options.ca.replace(/-----[^-]+-----|\s/g, ''), 'base64');
  const router = new URL(options.routerUrl), agent = new URL(options.agentUrl);
  const upstreamAgent = new http.Agent({ keepAlive: true });
  let pairing: { codeHash: string; expiresAt: number; tries: number } | null = null;
  let hosts = new Set<string>();

  function track(device: PhoneDevice, end: () => void): () => void {
    const mine = open.get(device.id) ?? new Set();
    open.set(device.id, mine.add(end));
    return () => void mine.delete(end);
  }

  function pairedDevice(req: { headers: http.IncomingHttpHeaders }): PhoneDevice | null {
    const [id, secret] = (cookiesOf(req.headers.cookie).get(COOKIE) ?? '').split('.');
    const device = id && secret ? devices.get(id) : undefined;
    if (!device || !sameHash(sha256(secret), device.secretHash)) return null;
    const now = Date.now();
    if (now - device.lastSeenAt > IDLE_LIMIT_MS) return null;
    if (now - device.lastSeenAt > SEEN_EVERY_MS) {
      device.lastSeenAt = now;
      options.onSeen(device.id, now);
    }
    return device;
  }

  async function pair(req: Request, res: Response) {
    let text = '';
    for await (const chunk of req) {
      text += chunk;
      if (text.length > 1024) return answerJson(res, 413, { error: 'Too long.' });
    }
    let code = '';
    try {
      code = String((JSON.parse(text) as { code?: unknown }).code ?? '').replace(/\D/g, '');
    } catch {
      // no code, answered below
    }
    if (!pairing || pairing.expiresAt < Date.now()) {
      return answerJson(res, 403, { error: 'No code is waiting. Choose Add a phone on the PC first.' });
    }
    if (!sameHash(sha256(code), pairing.codeHash)) {
      if (--pairing.tries > 0) return answerJson(res, 403, { error: 'That is not the code. Try again.' });
      pairing = null;
      options.onPairingEnded('tries');
      return answerJson(res, 403, { error: 'Too many wrong tries. Get a new code on the PC.' });
    }
    pairing = null;
    const secret = crypto.randomBytes(32).toString('base64url');
    const now = Date.now();
    const device: PhoneDevice = {
      addedAt: now,
      id: crypto.randomBytes(9).toString('base64url'),
      lastSeenAt: now,
      name: deviceName(String(req.headers['user-agent'] ?? '')),
      secretHash: sha256(secret),
    };
    devices.set(device.id, device);
    options.onPaired({ ...device });
    options.onPairingEnded('paired');
    answerJson(res, 200, { paired: true }, {
      'set-cookie': `${COOKIE}=${device.id}.${secret}; Path=/; Max-Age=${400 * 24 * 60 * 60}; Secure; HttpOnly; SameSite=Strict`,
    });
  }

  function headersFor(req: { headers: http.IncomingHttpHeaders }, target: URL, hasBody: boolean): http.OutgoingHttpHeaders {
    const dropped = new Set(String(req.headers.connection ?? '').toLowerCase().split(',').map((name) => name.trim()));
    const headers: http.OutgoingHttpHeaders = { host: target.host };
    for (const [name, value] of Object.entries(req.headers)) {
      if (name.startsWith(':') || name.startsWith('x-forwarded-') || NOT_FORWARDED.has(name) || dropped.has(name)) continue;
      if (name === 'content-length' && !hasBody) continue;
      headers[name] = value;
    }
    return headers;
  }

  function forward(req: Request, res: Response, target: URL, path: string, device: PhoneDevice | null) {
    const isAgent = target === agent;
    const hasBody = req.method !== 'GET' && req.method !== 'HEAD';
    const headers = headersFor(req, target, hasBody);
    if (isAgent) {
      delete headers.authorization;
      // the service knows the page by the address it has on this PC
      headers.origin = router.origin;
      headers[PHONE_HEADER] = device?.id ?? '-';
      const session = cookiesOf(req.headers.cookie).get(AGENT_COOKIE);
      if (session) headers.cookie = `${AGENT_COOKIE}=${session}`;
    }

    const up = http.request({
      agent: upstreamAgent,
      headers,
      hostname: target.hostname,
      method: req.method,
      path,
      port: target.port || 80,
    });
    let isOver = false;
    const fail = () => {
      if (isOver) return;
      isOver = true;
      if (res.headersSent) breakOff(res);
      else answerJson(res, 502, { error: 'LlamaChat on the PC did not answer.' });
    };

    const forget = device ? track(device, () => breakOff(res)) : undefined;
    // a page that is closed or presses Stop ends the work on the PC as well
    res.on('close', () => {
      isOver = true;
      up.destroy();
      forget?.();
    });
    up.on('error', fail);
    up.on('response', (from) => {
      if (isOver) return void from.destroy();
      const back: http.OutgoingHttpHeaders = { 'referrer-policy': 'same-origin', 'x-content-type-options': 'nosniff', 'x-frame-options': 'SAMEORIGIN' };
      for (const [name, value] of Object.entries(from.headers)) {
        if (value !== undefined && !NOT_RETURNED.has(name) && !name.startsWith('access-control-')) back[name] = value;
      }
      const session = isAgent && from.headers['set-cookie']?.find((cookie) => cookie.startsWith(`${AGENT_COOKIE}=`));
      if (session) back['set-cookie'] = `${session}; Secure`;
      res.writeHead(from.statusCode ?? 502, back);
      res.flushHeaders?.();
      from.on('error', fail);
      from.on('aborted', fail);
      from.pipe(res);
    });
    if (hasBody) req.pipe(up);
    else up.end();
  }

  /** A browser opens a WebSocket for any site, so here the page's own origin is what counts. */
  function forwardSocket(req: http.IncomingMessage, socket: net.Socket, first: Buffer) {
    socket.on('error', () => {});
    const host = String(req.headers.host ?? '').toLowerCase();
    const [path] = (req.url ?? '').split('?');
    const device = hosts.has(host) && req.headers.origin === `https://${host}` && path === SOCKET_PATH ? pairedDevice(req) : null;
    if (!device || String(req.headers.upgrade).toLowerCase() !== 'websocket') return void socket.destroy();

    const up = http.request({
      // its own connection: it does not go back to the others
      agent: false,
      headers: { ...headersFor(req, router, false), connection: 'Upgrade', upgrade: 'websocket' },
      hostname: router.hostname,
      path: req.url,
      port: router.port || 80,
    });
    const forget = track(device, () => socket.destroy());
    socket.on('close', () => {
      forget();
      up.destroy();
    });
    up.on('error', () => socket.destroy());
    up.on('response', () => socket.destroy());
    up.on('upgrade', (answered, inner: net.Socket, innerFirst: Buffer) => {
      inner.on('error', () => socket.destroy()).on('close', () => socket.destroy());
      socket.on('close', () => inner.destroy());
      const lines = ['HTTP/1.1 101 Switching Protocols', 'Connection: Upgrade', 'Upgrade: websocket'];
      for (const name of ['sec-websocket-accept', 'sec-websocket-protocol', 'sec-websocket-extensions']) {
        if (answered.headers[name]) lines.push(`${name}: ${answered.headers[name]}`);
      }
      socket.write(`${lines.join('\r\n')}\r\n\r\n`);
      if (innerFirst.length) socket.write(innerFirst);
      if (first.length) inner.write(first);
      socket.pipe(inner).pipe(socket);
    });
    up.end();
  }

  function handle(req: Request, res: Response) {
    const host = String(req.headers[':authority'] ?? req.headers.host ?? '').toLowerCase();
    if (!hosts.has(host)) return answerJson(res, 421, { error: 'Wrong address.' });
    if (!req.url.startsWith('/')) return answerJson(res, 400, { error: 'Bad request.' });
    let url: URL;
    try {
      url = new URL(`https://${host}${req.url}`);
    } catch {
      return answerJson(res, 400, { error: 'Bad request.' });
    }
    const path = url.pathname;
    const isRead = req.method === 'GET' || req.method === 'HEAD';

    // only the gate's own page may ask for anything but a plain read
    const origin = req.headers.origin;
    const isOwnPage = origin === `https://${host}`;
    if (origin ? !isOwnPage : !isRead) return answerJson(res, 403, { error: 'Not allowed from another site.' });
    const isPageLoad = isRead && (req.headers['sec-fetch-mode'] === 'navigate' || /text\/html/.test(String(req.headers.accept)));
    if (req.headers['sec-fetch-site'] === 'cross-site' && !isPageLoad) {
      return answerJson(res, 403, { error: 'Not allowed from another site.' });
    }

    if (path === '/phone-access/certificate' && isRead) {
      return answer(res, 200, 'application/x-x509-ca-cert', certificate, { 'content-disposition': 'attachment; filename="llamachat.crt"' });
    }
    if (path === '/phone-access/pair' && req.method === 'POST') return void pair(req, res).catch(() => breakOff(res));

    const device = pairedDevice(req);
    if (!device) {
      if (isRead && PUBLIC_FILE.test(path)) return forward(req, res, router, path, null);
      if (!isPageLoad) return answerJson(res, 401, { error: 'This phone is not paired.' });
      const nonce = crypto.randomBytes(16).toString('base64');
      return answer(res, 401, 'text/html; charset=utf-8', pairingPage(nonce), {
        'content-security-policy': `default-src 'none'; style-src 'nonce-${nonce}'; script-src 'nonce-${nonce}'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`,
      });
    }

    if (path === AGENT_PREFIX || path.startsWith(`${AGENT_PREFIX}/`)) {
      const rest = path.slice(AGENT_PREFIX.length) || '/';
      if (!phoneMayUse(rest)) return answerJson(res, 403, { error: 'This can only be done on the PC.' });
      return forward(req, res, agent, rest + url.search, device);
    }
    return forward(req, res, router, path + url.search, device);
  }

  const secure = http2.createSecureServer({
    allowHTTP1: true,
    cert: options.cert + options.ca,
    handshakeTimeout: 10_000,
    key: options.key,
    minVersion: 'TLSv1.2',
  });
  secure.on('request', (req, res) => {
    res.on('error', () => {});
    try {
      handle(req, res);
    } catch (error) {
      options.onError(error instanceof Error ? error.message : String(error));
      breakOff(res);
    }
  });
  secure.on('upgrade', (req: http.IncomingMessage, socket: net.Socket, first: Buffer) => forwardSocket(req, socket, first));
  secure.on('sessionError', () => {});
  secure.on('tlsClientError', (_error, socket) => socket.destroy());

  const front = net.createServer((socket) => {
    socket.on('error', () => {});
    if (!isSameNetwork(socket.remoteAddress, options.address, options.netmask)) return void socket.destroy();
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    socket.setNoDelay(true);
    socket.setTimeout(10_000, () => socket.destroy());
    socket.once('data', (first) => {
      socket.setTimeout(0);
      socket.pause();
      if (first[0] !== TLS_HANDSHAKE) {
        // an address typed without https:// ends here; it is sent on to the encrypted one
        socket.end(`HTTP/1.1 302 Found\r\nLocation: ${address()}/\r\nCache-Control: no-store\r\nContent-Length: 0\r\nConnection: close\r\n\r\n`);
        return;
      }
      socket.unshift(first);
      secure.emit('connection', socket);
    });
  });
  front.maxConnections = MAX_CONNECTIONS;
  const address = () => `https://${options.address}:${(front.address() as net.AddressInfo).port}`;

  await new Promise<void>((resolve, reject) => {
    front.once('error', reject);
    front.listen({ exclusive: true, host: options.address, port: options.port }, () => {
      front.off('error', reject);
      front.on('error', (error) => options.onError(error.message));
      resolve();
    });
  });
  const port = (front.address() as net.AddressInfo).port;
  hosts = new Set([options.address, ...options.names].map((name) => `${name.toLowerCase()}:${port}`));

  return {
    close: () =>
      new Promise((resolve) => {
        front.close(() => resolve());
        for (const socket of sockets) socket.destroy();
        upstreamAgent.destroy();
      }),
    port,
    removeDevice(id) {
      devices.delete(id);
      for (const end of open.get(id) ?? []) end();
      open.delete(id);
    },
    setPairing(next) {
      pairing = next ? { ...next, tries: PAIRING_TRIES } : null;
    },
  };
}
