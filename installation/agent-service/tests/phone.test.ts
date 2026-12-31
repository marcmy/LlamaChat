// The gate for the user's phone. Everything here runs on 127.0.0.1; llama-server and the pages are stand-ins.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import http2 from 'node:http2';
import https from 'node:https';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test, { after } from 'node:test';

import { createLogger } from '../src/config.ts';
import { startHttpServer } from '../src/http-server.ts';
import { createGateCertificate } from '../src/phone/certificate.ts';
import { IDLE_LIMIT_MS, isSameNetwork, phoneMayUse, sha256, startPhoneGate, type PhoneDevice, type PhoneGateOptions } from '../src/phone/gate.ts';
import { homeNetworks, PhoneAccess } from '../src/phone/phone-access.ts';

const certificate = createGateCertificate(['127.0.0.1', 'my-pc.local']);
const cleanups: Array<() => unknown> = [];
after(async () => {
  for (const clean of cleanups.reverse()) await clean();
});
async function until(what: () => boolean, label: string) {
  for (let i = 0; i < 400 && !what(); i++) await new Promise((r) => setTimeout(r, 25));
  assert.ok(what(), label);
}

interface Seen { body: string; closed: boolean; headers: http.IncomingHttpHeaders; method: string; url: string }

/** Stands in for llama-server and the Agent Service, and keeps what reached it. */
async function upstream() {
  const seen: Seen[] = [];
  const server = http.createServer(async (req, res) => {
    const entry: Seen = { body: '', closed: false, headers: req.headers, method: req.method ?? '', url: req.url ?? '' };
    seen.push(entry);
    res.on('close', () => (entry.closed = true));
    for await (const chunk of req) entry.body += chunk;
    if (req.url?.startsWith('/stream')) {
      res.writeHead(200, { 'Content-Type': 'text/event-stream', Connection: 'keep-alive' });
      res.write('data: 1\n\n');
      return;
    }
    if (req.url === '/broken') {
      res.writeHead(200, { 'Content-Length': '1000' });
      res.write('part');
      setTimeout(() => res.destroy(), 20);
      return;
    }
    res.writeHead(200, {
      'Access-Control-Allow-Origin': 'http://127.0.0.1:8080',
      'Content-Type': 'text/plain',
      'Set-Cookie': ['llama_agent_sid=abc; HttpOnly; SameSite=Strict; Path=/', 'other=1'],
    });
    res.end('from the PC');
  });
  const accept = (key: unknown) => crypto.createHash('sha1').update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`).digest('base64');
  const sockets = new Set<net.Socket>();
  server.on('upgrade', (req, socket: net.Socket) => {
    const entry: Seen = { body: '', closed: false, headers: req.headers, method: 'SOCKET', url: req.url ?? '' };
    seen.push(entry);
    sockets.add(socket);
    socket.on('error', () => {}).on('close', () => (entry.closed = true));
    // one text frame at once, then whatever comes in goes back
    socket.write(`HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Accept: ${accept(req.headers['sec-websocket-key'])}\r\n\r\n\x81\x02hi`, 'latin1');
    socket.pipe(socket);
  });
  cleanups.push(() => sockets.forEach((socket) => socket.destroy()));
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  cleanups.push(() => (server.closeAllConnections(), server.close()));
  return { seen, url: `http://127.0.0.1:${(server.address() as net.AddressInfo).port}` };
}

interface Answer { body: string; headers: http.IncomingHttpHeaders; status: number }
function ask(port: number, target: string, init: { agent?: https.Agent; body?: string; headers?: http.OutgoingHttpHeaders; method?: string } = {}): Promise<Answer> {
  return new Promise((resolve, reject) => {
    // the certificate is checked for real
    const req = https.request({ agent: init.agent, ca: certificate.ca, headers: init.headers, host: '127.0.0.1', method: init.method ?? 'GET', path: target, port, servername: 'my-pc.local' }, (res) => {
      let body = '';
      res.on('data', (chunk) => (body += chunk));
      res.on('error', reject);
      res.on('end', () => resolve({ body, headers: res.headers, status: res.statusCode ?? 0 }));
    });
    req.on('error', reject);
    req.end(init.body);
  });
}

async function setup(extra: Partial<PhoneGateOptions> = {}) {
  const router = await upstream(), agent = await upstream();
  const events: string[] = [], paired: PhoneDevice[] = [];
  const gate = await startPhoneGate({
    address: '127.0.0.1', agentUrl: agent.url, ca: certificate.ca, cert: certificate.cert, devices: [], key: certificate.key,
    names: ['my-pc.local'], netmask: '255.0.0.0', port: 0, routerUrl: router.url,
    onError: (message) => events.push(`error ${message}`),
    onPaired: (device) => paired.push(device),
    onPairingEnded: (reason) => events.push(reason),
    onSeen: (id) => events.push(`seen ${id}`),
    ...extra,
  });
  cleanups.push(() => gate.close());
  const origin = `https://127.0.0.1:${gate.port}`;
  const post = (target: string, body: unknown, headers: http.OutgoingHttpHeaders = {}) =>
    ask(gate.port, target, { body: JSON.stringify(body), headers: { 'Content-Type': 'application/json', Origin: origin, ...headers }, method: 'POST' });
  const wait = (code: string, ms = 60_000) => gate.setPairing({ codeHash: sha256(code), expiresAt: Date.now() + ms });
  const pair = async () => {
    wait('12345678');
    const answer = await post('/phone-access/pair', { code: '1234 5678' }, { 'User-Agent': 'Mozilla/5.0 (Linux; Android 16; K) Mobile Safari' });
    assert.equal(answer.status, 200);
    return String(answer.headers['set-cookie']?.[0]).split(';')[0];
  };
  return { agent, events, gate, origin, pair, paired, port: gate.port, post, router, wait };
}

test('the certificate is good for its addresses only, and its authority cannot sign again', () => {
  const ca = new crypto.X509Certificate(certificate.ca), cert = new crypto.X509Certificate(certificate.cert);
  assert.ok(ca.ca && !cert.ca && cert.verify(ca.publicKey) && cert.checkIssued(ca));
  assert.equal(cert.checkIP('127.0.0.1'), '127.0.0.1');
  assert.equal(cert.checkIP('127.0.0.2'), undefined);
  assert.equal(cert.checkHost('my-pc.local'), 'my-pc.local');
  assert.ok(cert.checkPrivateKey(crypto.createPrivateKey(certificate.key)));
  assert.ok(!ca.checkPrivateKey(crypto.createPrivateKey(certificate.key)), 'the kept key is not the authority\'s');
  assert.equal(JSON.stringify(certificate).match(/PRIVATE KEY-----\\n/g)?.length, 2, 'one key is kept');
});

test('only the home network counts: no VPN, virtual or public network, and no address outside it', () => {
  const entry = (address: string, netmask: string, mac = '00:d8:61:00:00:01') => [{ address, cidr: null, family: 'IPv4' as const, internal: false, mac, netmask }];
  const found = homeNetworks({
    Ethernet: entry('192.168.1.5', '255.255.255.0'),
    'Local Area Connection': entry('169.254.9.9', '255.255.0.0'),
    Loopback: [{ ...entry('127.0.0.1', '255.0.0.0')[0], internal: true }],
    Modem: entry('84.20.1.5', '255.255.255.0'),
    VPN: entry('10.2.0.2', '255.255.255.255', '00:00:00:00:00:00'),
    'Wi-Fi': entry('10.0.0.7', '255.255.255.0'),
    'vEthernet (WSL)': entry('172.20.0.1', '255.255.240.0'),
  });
  assert.deepEqual(found.map((network) => network.name), ['Ethernet', 'Wi-Fi']);
  assert.ok(isSameNetwork('192.168.1.200', '192.168.1.5', '255.255.255.0'));
  assert.ok(isSameNetwork('::ffff:192.168.1.200', '192.168.1.5', '255.255.255.0'));
  for (const other of ['192.168.2.1', '10.2.0.2', '8.8.8.8', 'fe80::1', '', undefined]) assert.ok(!isSameNetwork(other, '192.168.1.5', '255.255.255.0'));
});

test('without pairing nothing reaches the PC', async () => {
  const { agent, port, post, router } = await setup();
  const page = await ask(port, '/', { headers: { Accept: 'text/html' } });
  assert.equal(page.status, 401);
  assert.match(page.body, /Pair this phone/);
  assert.match(String(page.headers['content-security-policy']), /default-src 'none'/);
  for (const target of ['/v1/models', '/props', '/tools', '/config.json', '/index.html', '/storage/settings', '/agent-service/api/v1/health', '/_app/version.json', '/service-worker.js']) {
    assert.equal((await ask(port, target)).status, 401, target);
    assert.equal((await ask(port, target, { headers: { Cookie: '__Host-llama-phone=a.b' } })).status, 401, target);
  }
  for (const target of ['/tools', '/v1/chat/completions', '/agent-service/api/v1/auth/session', '/manifest.webmanifest']) {
    assert.equal((await post(target, {})).status, 401, target);
  }
  assert.equal(router.seen.length + agent.seen.length, 0);
  const file = await ask(port, '/phone-access/certificate');
  assert.equal(file.headers['content-type'], 'application/x-x509-ca-cert');
  // the app's name and pictures are the same for everyone
  assert.equal((await ask(port, '/manifest.webmanifest')).status, 200);
  assert.deepEqual(router.seen.map((entry) => entry.url), ['/manifest.webmanifest']);
});

test('a code works once, in time, and not after five wrong tries', async () => {
  const { events, paired, post, wait } = await setup();
  const tryCode = async (code: unknown, headers = {}) => (await post('/phone-access/pair', { code }, headers)).status;
  assert.equal(await tryCode('12345678'), 403, 'no code is waiting');
  wait('12345678', -1);
  assert.equal(await tryCode('12345678'), 403, 'too late');
  wait('12345678');
  assert.equal(await tryCode('12345678', { Origin: 'https://evil.example' }), 403, 'another site');
  assert.equal(await tryCode(''), 403);
  for (let i = 0; i < 4; i++) assert.equal(await tryCode('00000000'), 403);
  assert.equal(await tryCode('12345678'), 403, 'used up');
  assert.deepEqual(events, ['tries']);
  wait('12345678');
  assert.equal(await tryCode('12345678'), 200);
  assert.equal(await tryCode('12345678'), 403, 'once');
  assert.deepEqual(events, ['tries', 'paired']);
  assert.equal(paired.length, 1);
  assert.equal((await post('/phone-access/pair', { code: 'x'.repeat(5000) })).status, 413);
});

test('a paired phone reaches both services, and its secret stays between it and the gate', async () => {
  const { agent, origin, pair, paired, port, post, router } = await setup();
  const cookie = await pair();
  assert.equal(paired[0].name, 'Android phone');
  assert.ok(!JSON.stringify(paired).includes(cookie.split('.')[1]), 'only a hash is kept');

  const page = await ask(port, '/v1/models?x=1', { headers: { Authorization: 'Bearer router-key', Cookie: `${cookie}; llama_agent_sid=abc`, 'X-Forwarded-For': '1.2.3.4' } });
  assert.equal(page.body, 'from the PC');
  assert.equal(page.headers['set-cookie'], undefined);
  assert.equal(page.headers['access-control-allow-origin'], undefined);
  const plain = router.seen[0];
  assert.equal(plain.url, '/v1/models?x=1');
  assert.equal(plain.headers.host, new URL(router.url).host);
  assert.equal(plain.headers.authorization, 'Bearer router-key');
  for (const name of ['cookie', 'origin', 'x-forwarded-for']) assert.equal(plain.headers[name], undefined, name);

  const run = await post('/agent-service/api/v1/runs?a=b', { goal: 'ä' }, { Authorization: 'Bearer x', Cookie: `${cookie}; llama_agent_sid=abc`, 'X-Agent-Token': 'x', 'X-CSRF-Token': 'c', 'X-Llama-Phone': 'faked' });
  assert.deepEqual(run.headers['set-cookie'], ['llama_agent_sid=abc; HttpOnly; SameSite=Strict; Path=/; Secure']);
  const sent = agent.seen[0];
  assert.deepEqual([sent.method, sent.url, sent.body], ['POST', '/api/v1/runs?a=b', '{"goal":"ä"}']);
  assert.equal(sent.headers.origin, router.url);
  assert.equal(sent.headers.cookie, 'llama_agent_sid=abc');
  assert.equal(sent.headers['x-csrf-token'], 'c');
  assert.equal(sent.headers['x-llama-phone'], paired[0].id);
  for (const name of ['authorization', 'x-agent-token']) assert.equal(sent.headers[name], undefined, name);

  // other sites, other addresses, and a secret that is nearly right
  const before = router.seen.length + agent.seen.length;
  const from = async (headers: http.OutgoingHttpHeaders, target = '/tools', method = 'POST') => (await ask(port, target, { headers: { Cookie: cookie, ...headers }, method })).status;
  assert.equal(await from({ Origin: 'https://evil.example' }), 403);
  assert.equal(await from({ Origin: 'null' }), 403);
  assert.equal(await from({}), 403, 'a change without an origin');
  assert.equal(await from({ 'Sec-Fetch-Site': 'cross-site' }, '/v1/models', 'GET'), 403);
  assert.equal(await from({ Host: 'evil.example' }, '/', 'GET'), 421);
  assert.equal(await from({ Host: '127.0.0.1' }, '/', 'GET'), 421);
  assert.equal(await from({ Cookie: `${cookie}x`, Origin: origin }), 401);
  assert.equal(await from({ Cookie: cookie.slice(0, -1), Origin: origin }), 401);
  assert.equal(router.seen.length + agent.seen.length, before);
  assert.equal(await from({ Host: `my-pc.local:${port}` }, '/', 'GET'), 200);
});

test('what belongs to the PC is refused to a phone, however it is written', async () => {
  const { agent, origin, pair, port } = await setup();
  const Cookie = await pair();
  for (const target of [
    '/api/v1/phone', '/api/v1/phone/pairing', '/api/v1/phone?x', '/api/v1/hf/session', '/api/v1/dictation-key/events?key=f8',
    '/api/v1/providers/exa/secret', '/api/v1/%70hone', '//api/v1/phone', '/api//v1/phone', '/x/../api/v1/phone', '/x/%2e%2e/api/v1/phone', '/api\\v1\\phone',
    '/api/v1/PHONE', '/x%2f..%2fapi/v1/phone', '/api/v1/%zz',
  ]) {
    for (const method of ['GET', 'POST', 'DELETE']) {
      assert.equal((await ask(port, `/agent-service${target}`, { headers: { Cookie, Origin: origin }, method })).status, 403, `${method} ${target}`);
    }
  }
  assert.equal(agent.seen.length, 0);
  for (const allowed of ['/api/v1/runs', '/api/v1/health', '/api/v1/providers', '/api/v1/providers/exa/toggle', '/api/v1/phones']) assert.ok(phoneMayUse(allowed), allowed);
});

test('streams arrive piece by piece, over HTTP/2 too, and end on both sides', async () => {
  const { gate, pair, paired, port, router } = await setup();
  const cookie = await pair();
  const client = http2.connect(`https://127.0.0.1:${port}`, { ca: certificate.ca });
  cleanups.push(() => client.destroy());
  const open = (target: string) => {
    const stream = client.request({ ':path': target, cookie });
    const state = { closed: false, status: 0, stream, text: '' };
    stream.setEncoding('utf8').on('data', (chunk) => (state.text += chunk)).on('error', () => {}).on('close', () => (state.closed = true));
    stream.on('response', (headers) => (state.status = Number(headers[':status'])));
    return state;
  };
  // more than the six connections a browser would open without HTTP/2
  const streams = Array.from({ length: 10 }, (_, i) => open(`/stream${i}`));
  await until(() => streams.every((entry) => entry.text === 'data: 1\n\n'), 'first pieces, with the answers still open');
  streams[0].stream.close(http2.constants.NGHTTP2_CANCEL);
  await until(() => router.seen.find((entry) => entry.url === '/stream0')!.closed, 'Stop on the phone stops the PC');
  assert.ok(!router.seen.find((entry) => entry.url === '/stream1')!.closed);

  const broken = open('/broken');
  await until(() => broken.closed, 'an answer that breaks off is not taken for a whole one');
  assert.equal(broken.text, 'part');

  gate.removeDevice(paired[0].id);
  await until(() => streams.every((entry) => entry.closed) && router.seen.every((entry) => entry.closed), 'a removed phone is cut off at once');
  const later = open('/v1/models');
  await until(() => later.closed, 'answered');
  assert.equal(later.status, 401);
});

test('the live dictation socket works for a paired phone and its own page only', async () => {
  const { gate, origin, pair, paired, port, router } = await setup();
  const Cookie = await pair();
  const socket = (target: string, headers: http.OutgoingHttpHeaders) =>
    new Promise<{ data: string; socket: net.Socket | null }>((resolve) => {
      const req = https.request({
        ca: certificate.ca, host: '127.0.0.1', path: target, port, servername: 'my-pc.local',
        headers: { Connection: 'Upgrade', 'Sec-WebSocket-Key': 'dGhlIHNhbXBsZSBub25jZQ==', 'Sec-WebSocket-Version': '13', Upgrade: 'websocket', ...headers },
      });
      req.on('upgrade', (res, open: net.Socket, first) => {
        assert.equal(res.headers['sec-websocket-accept'], 's3pPLMBiTxaQ9kYGzzhZRbK+xOo=');
        const got = { data: first.toString('latin1'), socket: open };
        open.on('data', (chunk) => (got.data += chunk.toString('latin1'))).on('error', () => {});
        resolve(got);
      });
      req.on('response', (res) => (res.resume(), resolve({ data: '', socket: null })));
      req.on('error', () => resolve({ data: '', socket: null }));
      req.end();
    });
  const live = '/v1/realtime?intent=transcription';
  for (const [target, headers] of [
    [live, { Origin: origin }], [live, { Cookie: `${Cookie}x`, Origin: origin }], [live, { Cookie }], [live, { Cookie, Origin: 'https://evil.example' }],
    [live, { Cookie, Host: 'evil.example', Origin: 'https://evil.example' }], ['/tools', { Cookie, Origin: origin }], ['/agent-service/api/v1/phone', { Cookie, Origin: origin }],
    ['/x/../v1/realtime', { Cookie, Origin: origin }],
  ] as Array<[string, http.OutgoingHttpHeaders]>) assert.equal((await socket(target, headers)).socket, null, `${target} ${JSON.stringify(headers)}`);
  assert.equal(router.seen.length, 0);

  const good = await socket(live, { Cookie, Origin: origin });
  await until(() => good.data === '\x81\x02hi', 'the PC speaks first');
  good.socket!.write('\x81\x02yo', 'latin1');
  await until(() => good.data === '\x81\x02hi\x81\x02yo', 'both ways');
  assert.equal(router.seen[0].url, live);
  for (const name of ['cookie', 'origin']) assert.equal(router.seen[0].headers[name], undefined, name);
  gate.removeDevice(paired[0].id);
  await until(() => good.socket!.destroyed && router.seen[0].closed, 'a removed phone is cut off here too');
});

test('an address typed without https is sent on, and rubbish does no harm', async () => {
  const { events, port } = await setup();
  const res = await fetch(`http://127.0.0.1:${port}/anything`, { redirect: 'manual' });
  assert.deepEqual([res.status, res.headers.get('location')], [302, `https://127.0.0.1:${port}/`]);
  for (const bytes of [Buffer.from([0x16, 3, 1, 0, 5, 1, 2, 3, 4, 5]), crypto.randomBytes(500), Buffer.from('\r\n\r\n')]) {
    await new Promise<void>((resolve) => {
      const socket = net.connect(port, '127.0.0.1', () => socket.end(bytes));
      socket.on('error', () => {}).on('close', () => resolve()).resume();
    });
  }
  assert.equal((await ask(port, '/')).status, 401);
  assert.deepEqual(events, []);
});

test('a phone from another network, and one not used for months, are not let in', async () => {
  const away = await setup({ netmask: '255.255.255.255' });
  await new Promise<void>((resolve, reject) => {
    const socket = net.connect({ host: '127.0.0.1', localAddress: '127.0.0.9', port: away.port });
    socket.on('data', () => reject(new Error('answered'))).on('error', () => {}).on('close', () => resolve());
    socket.write('GET / HTTP/1.1\r\n\r\n');
  });
  const old = { addedAt: 0, id: 'old', lastSeenAt: Date.now() - IDLE_LIMIT_MS - 1000, name: 'iPhone', secretHash: sha256('s') };
  const fresh = { ...old, id: 'fresh', lastSeenAt: Date.now() - 3_600_000 };
  const { events, port } = await setup({ devices: [old, fresh] });
  assert.equal((await ask(port, '/x', { headers: { Cookie: '__Host-llama-phone=old.s' } })).status, 401);
  for (let i = 0; i < 2; i++) assert.equal((await ask(port, '/x', { headers: { Cookie: '__Host-llama-phone=fresh.s' } })).status, 200);
  assert.deepEqual(events, ['seen fresh']);
});

test('the switch: off until turned on, remembered, and gone when turned off', async () => {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-phone-'));
  cleanups.push(() => fs.rmSync(dataDir, { force: true, recursive: true }));
  const router = await upstream();
  let networks = [{ address: '127.0.0.1', name: 'Test', netmask: '255.0.0.0' }];
  const params = { agentUrl: router.url, dataDir, logger: createLogger(dataDir, () => []), networks: () => networks, port: 0, routerUrl: router.url };
  const access = new PhoneAccess(params);
  cleanups.push(() => access.stop());
  access.resume();
  assert.equal(access.status().state, 'off');
  assert.ok(!fs.existsSync(path.join(dataDir, 'phone')), 'nothing is made before it is wanted');
  assert.throws(() => access.startPairing(), /not on/);
  assert.throws(() => access.setEnabled(true, '192.168.99.1'), /address/);

  access.setEnabled(true);
  await until(() => access.status().state === 'on', 'open');
  const url = access.status().url!;
  const { ca } = JSON.parse(fs.readFileSync(path.join(dataDir, 'phone', 'certificate.json'), 'utf8')) as { ca: string };
  const call = (target: string, at: string, headers: http.OutgoingHttpHeaders, method = 'GET', body?: string) =>
    new Promise<http.IncomingMessage>((resolve, reject) => https.request(at + target, { ca, headers, method }, (res) => resolve(res.resume())).on('error', reject).end(body));
  const { code } = access.startPairing().pairing!;
  assert.match(code, /^\d{8}$/);
  const answer = await call('/phone-access/pair', url, { Origin: url, 'User-Agent': 'iPhone' }, 'POST', JSON.stringify({ code }));
  const Cookie = String(answer.headers['set-cookie']?.[0]).split(';')[0];
  await until(() => access.status().devices.length === 1, 'listed');
  const status = access.status();
  assert.deepEqual([status.devices[0].name, status.pairing, status.pairingEnded], ['iPhone', null, 'paired']);
  assert.ok(!JSON.stringify(status).includes('ecret'), 'no secret or hash is shown');

  // after a restart of the service the phone is still paired and the certificate the same
  access.stop();
  const again = new PhoneAccess(params);
  cleanups.push(() => again.stop());
  again.resume();
  await until(() => again.status().state === 'on', 'open again');
  assert.equal((await call('/x', again.status().url!, { Cookie })).statusCode, 200);

  const last = again.status().url!;
  again.removeDevice(again.status().devices[0].id);
  await until(() => again.status().devices.length === 0, 'removed');
  assert.equal((await call('/x', last, { Cookie })).statusCode, 401);
  networks = [];
  again.setEnabled(true);
  assert.equal(again.status().state, 'no-network');
  again.setEnabled(false);
  assert.equal(again.status().state, 'off');
  await assert.rejects(call('/x', last, { Cookie }));
  assert.equal(JSON.parse(fs.readFileSync(path.join(dataDir, 'phone', 'access.json'), 'utf8')).enabled, false);
  assert.doesNotMatch(fs.readFileSync(path.join(dataDir, 'agent-service.log'), 'utf8'), new RegExp(`${code}|PRIVATE`));

  fs.writeFileSync(path.join(dataDir, 'phone', 'access.json'), '{"enabled": tru');
  assert.equal(new PhoneAccess(params).status().enabled, false, 'a damaged file leaves it off');
});

test('a port in use is told', async () => {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-phone-'));
  cleanups.push(() => fs.rmSync(dataDir, { force: true, recursive: true }));
  const taken = await upstream();
  const access = new PhoneAccess({ agentUrl: taken.url, dataDir, logger: createLogger(dataDir, () => []), networks: () => [{ address: '127.0.0.1', name: 'Test', netmask: '255.0.0.0' }], port: Number(new URL(taken.url).port), routerUrl: taken.url });
  cleanups.push(() => access.stop());
  access.setEnabled(true);
  await until(() => access.status().state === 'failed', 'failed');
  assert.match(String(access.status().error), /Another program uses port/);
});

test('over HTTP: set up on the PC only', async () => {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-phone-'));
  cleanups.push(() => fs.rmSync(dataDir, { force: true, recursive: true }));
  const apiToken = 'test-token-of-this-test-only-0123456789';
  const logger = createLogger(dataDir, () => []);
  const cfg = { allowedOrigins: ['http://127.0.0.1:9'], dataDir, host: '127.0.0.1', llamaUrl: 'http://127.0.0.1:9', port: 0 };
  const svc = await startHttpServer({
    apiToken, cfg, db: {}, logger, runner: {}, startedAt: 0,
    phoneAccess: (agentUrl: string) => new PhoneAccess({ agentUrl, dataDir, logger, networks: () => [{ address: '127.0.0.1', name: 'Test', netmask: '255.0.0.0' }], port: 0, routerUrl: cfg.llamaUrl }),
  } as unknown as Parameters<typeof startHttpServer>[0]);
  cleanups.push(() => svc.close());
  const call = async (target: string, method = 'GET', headers: Record<string, string> = {}, body?: unknown) => {
    const res = await fetch(`http://127.0.0.1:${svc.port}/api/v1/phone${target}`, { body: body === undefined ? undefined : JSON.stringify(body), headers: { Authorization: `Bearer ${apiToken}`, ...headers }, method });
    return { body: (await res.json()) as { devices: unknown[]; error: string | null; pairing: { code: string } | null; state: string }, status: res.status };
  };
  assert.equal((await call('', 'GET', { Authorization: '' })).status, 401);
  assert.equal((await call('', 'GET', { Origin: 'https://evil.example' })).status, 403);
  for (const target of ['', '/pairing']) assert.equal((await call(target, 'POST', { 'X-Llama-Phone': 'some-phone' }, { enabled: true })).status, 403);
  assert.equal((await call('')).body.state, 'off');
  assert.equal((await call('', 'POST', {}, { enabled: 'yes' })).status, 400);
  assert.equal((await call('/pairing', 'POST')).status, 400);
  assert.equal((await call('/pairing', 'POST')).body.error, 'Phone access is not on.');
  // a reason that is not meant for the page stays in the log
  const unreadable = await fetch(`http://127.0.0.1:${svc.port}/api/v1/phone`, { body: '{"enabled": C:\\private', headers: { Authorization: `Bearer ${apiToken}` }, method: 'POST' });
  assert.equal(unreadable.status, 400);
  assert.deepEqual(await unreadable.json(), { error: 'The phone settings could not be read or changed.' });
  assert.equal((await call('', 'POST', {}, { enabled: true })).status, 200);
  for (let i = 0; i < 200 && (await call('')).body.state !== 'on'; i++) await new Promise((r) => setTimeout(r, 25));
  assert.match(String((await call('/pairing', 'POST')).body.pairing?.code), /^\d{8}$/);
  assert.equal((await call('/pairing', 'DELETE')).body.pairing, null);
  assert.equal((await call('/devices/none', 'DELETE')).status, 200);
  assert.equal((await call('/nonsense')).status, 404);
  assert.equal((await call('', 'POST', {}, { enabled: false })).body.state, 'off');
});
