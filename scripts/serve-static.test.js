const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const fs = require('node:fs/promises');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { before, after, test } = require('node:test');

let fixture;
let child;
let port;
let requestedHost;
let fileLinks = false;

before(async () => {
  fixture = await fs.mkdtemp(path.join(os.tmpdir(), 'wasm-static-test-'));
  const scripts = path.join(fixture, 'scripts');
  const root = path.join(fixture, 'build-wasm', 'bin');
  await fs.mkdir(scripts, { recursive: true });
  await fs.mkdir(path.join(root, 'nested&dir'), { recursive: true });
  await fs.mkdir(path.join(root, 'with-index'), { recursive: true });
  await fs.mkdir(path.join(root, 'index-link'), { recursive: true });
  await fs.mkdir(path.join(fixture, 'build-wasm', 'bin-other'), { recursive: true });
  await fs.copyFile(path.join(__dirname, 'serve-static.js'), path.join(scripts, 'serve-static.js'));
  await fs.writeFile(path.join(root, 'space file.js'), 'fixture javascript');
  await fs.writeFile(path.join(root, 'nested&dir', 'a&b.txt'), 'nested fixture');
  await fs.writeFile(path.join(root, 'with-index', 'index.html'), '<p>fixture index</p>');
  await fs.writeFile(path.join(root, 'a&b.txt'), 'fixture');
  if (process.platform !== 'win32') {
    await fs.mkdir(path.join(root, 'name<em>'));
    await fs.writeFile(path.join(root, 'name<em>', 'file<em>.txt'), 'markup fixture');
  }
  const outside = path.join(fixture, 'build-wasm', 'bin-other');
  await fs.writeFile(path.join(outside, 'sentinel.txt'), 'outside fixture');
  // Directory junctions on Windows do not require file-symlink privileges.
  // Keep that regression independent from file links.
  await fs.symlink(outside, path.join(root, 'external-dir'), process.platform === 'win32' ? 'junction' : 'dir');
  try {
    await fs.symlink(path.join(outside, 'sentinel.txt'), path.join(root, 'external-file'), 'file');
    await fs.symlink(path.join(outside, 'sentinel.txt'), path.join(root, 'index-link', 'index.html'), 'file');
    await fs.symlink(path.join(root, 'space file.js'), path.join(root, 'internal-file.js'), 'file');
    fileLinks = true;
  } catch (err) {
    if (!['EPERM', 'EACCES', 'ENOSYS'].includes(err.code)) throw err;
  }

  // Exercise the actual CLI and HTTP listener with disposable files. Only the
  // socket's port is substituted to avoid collisions; enforce loopback even
  // when testing an older version that binds all interfaces.
  const launch = `
    const http = require('node:http');
    const createServer = http.createServer;
    http.createServer = (...args) => {
      const server = createServer(...args);
      const listen = server.listen;
      server.listen = function (...listenArgs) {
        const host = typeof listenArgs[1] === 'string' ? listenArgs[1] : null;
        const callback = listenArgs.at(-1);
        return listen.call(this, 0, '127.0.0.1', () => {
          console.log('FIXTURE ' + JSON.stringify({port: this.address().port, host}));
          if (typeof callback === 'function') callback.call(this);
        });
      };
      return server;
    };
    require(process.argv[1]);
  `;
  child = spawn(process.execPath, ['-e', launch, path.join(scripts, 'serve-static.js')], {
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  await new Promise((resolve, reject) => {
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => reject(new Error('Fixture failed to start: ' + stderr)), 10000);
    child.stderr.on('data', chunk => { stderr += chunk; });
    child.on('error', err => { clearTimeout(timer); reject(err); });
    child.on('exit', code => { clearTimeout(timer); reject(new Error('Fixture exited: ' + code + ' ' + stderr)); });
    child.stdout.on('data', chunk => {
      stdout += chunk;
      const match = /^FIXTURE (.+)$/m.exec(stdout);
      if (match && stdout.includes('\n', match.index)) {
        ({ port, host: requestedHost } = JSON.parse(match[1]));
        clearTimeout(timer);
        resolve();
      }
    });
  });
});

after(async () => {
  if (child && child.exitCode === null && child.signalCode === null) {
    const stopped = new Promise(resolve => child.once('exit', resolve));
    child.kill();
    await stopped;
  }
  if (fixture) await fs.rm(fixture, { force: true, recursive: true });
});

function get(target) {
  return new Promise((resolve, reject) => {
    const req = http.get({ hostname: '127.0.0.1', port, path: target }, res => {
      res.setEncoding('utf8');
      let body = '';
      res.on('data', chunk => { body += chunk; });
      res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, body }));
      res.on('error', reject);
    });
    req.setTimeout(5000, () => req.destroy(new Error('Fixture request timed out')));
    req.on('error', reject);
  });
}

test('serves normal static files with WASM isolation headers', async () => {
  const res = await get('/space%20file.js');
  assert.equal(res.status, 200);
  assert.equal(res.body, 'fixture javascript');
  assert.equal(res.headers['content-type'], 'text/javascript');
  assert.equal(res.headers['cross-origin-opener-policy'], 'same-origin');
  assert.equal(res.headers['cross-origin-embedder-policy'], 'credentialless');
});

test('ignores a URL query rather than resolving it as a filename', async () => {
  const res = await get('/space%20file.js?v=1');
  assert.equal(res.status, 200);
  assert.equal(res.body, 'fixture javascript');
});

test('rejects requests whose lexical paths escape the root', async () => {
  for (const target of ['/../bin-other/sentinel.txt', '/%2e%2e/bin-other/sentinel.txt', '/..%2fbin-other/sentinel.txt', '/..%5cbin-other/sentinel.txt']) {
    const res = await get(target);
    assert.ok(res.status >= 400 && res.status < 500, target);
    assert.doesNotMatch(res.body, /outside fixture/);
  }
});

test('rejects malformed URL escapes as a client error', async () => {
  assert.equal((await get('/bad%xx')).status, 400);
});

test('renders directory names and filenames as text and generates usable links', async () => {
  const res = await get('/nested&dir');
  assert.equal(res.status, 200);
  assert.match(res.body, /Directory: \/nested&amp;dir/);
  assert.match(res.body, /href="\/nested%26dir\/a%26b\.txt">a&amp;b\.txt<\/a>/);
  assert.equal((await get('/nested%26dir/a%26b.txt')).body, 'nested fixture');
});

test('escapes angle brackets in directory titles and filenames', async t => {
  if (process.platform === 'win32') return t.skip('angle brackets cannot appear in Windows filenames');
  const res = await get('/name%3Cem%3E/');
  assert.equal(res.status, 200);
  assert.match(res.body, /Directory: \/name&lt;em&gt;\//);
  assert.match(res.body, /file&lt;em&gt;\.txt/);
  assert.doesNotMatch(res.body, /<em>/);
  assert.equal((await get('/name%3Cem%3E/file%3Cem%3E.txt')).body, 'markup fixture');
});

test('serves real directory indexes', async () => {
  const res = await get('/with-index/');
  assert.equal(res.status, 200);
  assert.equal(res.body, '<p>fixture index</p>');
});

test('keeps directory symlinks or junctions outside the served tree', async () => {
  const res = await get('/external-dir/sentinel.txt');
  assert.ok(res.status >= 400 && res.status < 500);
  assert.doesNotMatch(res.body, /outside fixture/);
  const listing = await get('/');
  assert.equal(listing.status, 200);
  assert.doesNotMatch(listing.body, /external-dir/);
});

test('keeps external file symlinks and symlink indexes outside the served tree', async t => {
  if (!fileLinks) return t.skip('file symlinks unavailable');
  for (const target of ['/external-file', '/index-link/']) {
    const res = await get(target);
    assert.ok(res.status >= 400 && res.status < 500, target);
    assert.doesNotMatch(res.body, /outside fixture/);
  }
  const listing = await get('/');
  assert.equal(listing.status, 200);
  assert.doesNotMatch(listing.body, /external-file/);
  assert.equal((await get('/internal-file.js')).body, 'fixture javascript');
});

test('binds the testing utility to loopback', () => {
  assert.equal(requestedHost, '127.0.0.1');
});
