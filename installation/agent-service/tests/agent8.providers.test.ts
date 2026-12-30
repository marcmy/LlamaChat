import { installationPath } from '../src/runtime-paths.ts';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { createLogger, ensureUserDataDirs, parseServiceConfig } from '../src/config.ts';
import { AgentDatabase } from '../src/db.ts';
import { startHttpServer } from '../src/http-server.ts';
import { ProviderManager } from '../src/providers.ts';
import { RunManager } from '../src/runner.ts';
import { SecretStore } from '../src/secrets.ts';
import {
  buildEffectivePolicy,
  executeServiceTool,
  isToolAllowedInPlanMode,
  isParallelSafeToolCall,
  authorizeToolCall,
} from '../src/tools.ts';

function withTempDir(fn: (dir: string) => Promise<void> | void) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-a8-prov-'));
  return Promise.resolve()
    .then(() => fn(dir))
    .finally(() => fs.rmSync(dir, { recursive: true, force: true }));
}

function makeFakeFetch(): typeof fetch {
  return (async (input: RequestInfo | URL, _init?: RequestInit) => {
    const url = input instanceof Request ? input.url : String(input);
    const notMocked = () => new Response('not mocked: ' + url, { status: 404 });
    const parsed = URL.parse(url);
    if (!parsed || parsed.username || parsed.password) return notMocked();
    const { origin, pathname } = parsed;
    const json = (obj: unknown, status = 200) =>
      new Response(JSON.stringify(obj), {
        status,
        headers: { 'Content-Type': 'application/json' },
      });

    if (origin === 'https://context7.com' && pathname === '/api/v2/libs/search') {
      return json({ results: [{ id: '/sveltejs/svelte', title: 'Svelte', description: 'UI compiler' }] });
    }
    if (origin === 'https://context7.com' && pathname === '/api/v2/context') {
      return new Response('Svelte 5 runes docs fixture.', { status: 200 });
    }
    if (origin === 'https://api.exa.ai' && pathname === '/search') {
      return json({ results: [{ title: 'Exa hit', url: 'https://example.com', highlights: ['semantic snippet'] }] });
    }
    if (origin === 'https://api.github.com') {
      if (pathname === '/repos/org/repo/issues') {
        return json([{ number: 7, title: 'Fix bug', state: 'open', html_url: 'https://github.com/a/b/issues/7' }]);
      }
      if (pathname === '/repos/org/repo/pulls/8') {
        return json({ number: 8, title: 'PR 8', state: 'open', merged: false, head: { ref: 'feat' }, base: { ref: 'main' }, additions: 5, deletions: 2, html_url: 'https://github.com/a/b/pull/8' });
      }
      if (pathname === '/repos/org/repo/actions/runs') {
        return json({ workflow_runs: [{ id: 1, name: 'CI', status: 'completed', conclusion: 'success', head_branch: 'main', html_url: 'https://github.com/a/b/actions/runs/1' }] });
      }
      if (pathname === '/repos/org/repo' || pathname === '/repos/ggml-org/llama.cpp') {
        return json({ full_name: 'org/repo', description: 'test', stargazers_count: 10, default_branch: 'main', open_issues_count: 1, license: { spdx_id: 'MIT' }, html_url: 'https://github.com/org/repo' });
      }
    }
    if (origin === 'https://registry.npmjs.org' && pathname === '/semver/latest') {
      return json({ name: 'semver', version: '7.6.3', license: 'ISC', description: 'semver parser' });
    }
    if (origin === 'https://api.osv.dev' && pathname === '/v1/query') {
      return json({ vulns: [] });
    }
    if (origin === 'https://huggingface.co' && pathname === '/api/models/org/model') {
      return json({ id: 'org/model', downloads: 100, likes: 5, cardData: { license: 'apache-2.0' }, pipeline_tag: 'text-generation', tags: ['gguf'] });
    }
    if (origin === 'https://api.wolframalpha.com' && pathname === '/v1/result') {
      return new Response('42', { status: 200 });
    }
    if (origin === 'https://api.openalex.org' && pathname === '/works') {
      return json({ results: [{ title: 'Attention Is All You Need', publication_year: 2017, doi: '10.1/test', cited_by_count: 1000 }] });
    }
    if (origin === 'https://export.arxiv.org' && pathname === '/api/query') {
      return new Response('<feed><entry><title>Test Paper</title><id>http://arxiv.org/abs/0000.0001</id><published>2025-01-01</published><summary>Abstract snippet.</summary></entry></feed>', { status: 200 });
    }
    if (origin === 'https://api.firecrawl.dev' && pathname === '/v1/scrape') {
      return json({ data: { markdown: '# Extracted Page\n\nContent.' } });
    }
    return notMocked();
  }) as typeof fetch;
}

test('Provider fixture routing only matches the expected HTTPS origin and path', async (t) => {
  const fakeFetch = makeFakeFetch();
  assert.equal((await fakeFetch('not a URL')).status, 404);
  for (const endpoint of [
    'https://context7.com/api/v2/libs/search?libraryName=svelte&query=svelte',
    'https://context7.com/api/v2/context?libraryId=%2Fsveltejs%2Fsvelte',
    'https://api.exa.ai/search',
    'https://api.github.com/repos/org/repo',
    'https://api.github.com/repos/org/repo/issues?state=open',
    'https://api.github.com/repos/org/repo/pulls/8',
    'https://api.github.com/repos/org/repo/actions/runs?per_page=5',
    'https://api.github.com/repos/ggml-org/llama.cpp',
    'https://registry.npmjs.org/semver/latest',
    'https://api.osv.dev/v1/query',
    'https://huggingface.co/api/models/org/model',
    'https://api.wolframalpha.com/v1/result?i=6*7',
    'https://api.openalex.org/works?search=attention',
    'https://export.arxiv.org/api/query?search_query=all%3Atransformer',
    'https://api.firecrawl.dev/v1/scrape',
  ]) {
    await t.test(endpoint, async () => {
      const expected = new URL(endpoint);
      assert.equal((await fakeFetch(endpoint)).status, 200, 'expected endpoint must still match');
      assert.equal((await fakeFetch(expected)).status, 200, 'URL inputs must match');
      assert.equal((await fakeFetch(new Request(expected))).status, 200, 'Request inputs must match');
      for (const unexpected of [
        `https://not-${expected.host}${expected.pathname}${expected.search}`,
        `https://example.invalid/${expected.host}${expected.pathname}${expected.search}`,
        `https://example.invalid/?target=${endpoint}`,
        `http://${expected.host}${expected.pathname}${expected.search}`,
        `https://${expected.host}:8443${expected.pathname}${expected.search}`,
        `https://fixture-user@${expected.host}${expected.pathname}${expected.search}`,
        `${expected.origin}${expected.pathname}/unexpected${expected.search}`,
      ]) {
        assert.equal((await fakeFetch(unexpected)).status, 404, `unexpected endpoint ${unexpected}`);
      }
    });
  }
});

async function assertRemoteProviderFixtures(mgr: ProviderManager, ws: string) {
  for (const [tool, args, expectSub] of [
    ['context7_resolve_library', { query: 'svelte' }, '/sveltejs/svelte'],
    ['context7_query_docs', { libraryId: '/sveltejs/svelte', query: 'runes' }, 'Svelte 5 runes'],
    ['exa_search', { query: 'llama.cpp' }, 'Exa hit'],
    ['github_repo_info', { owner: 'org', repo: 'repo' }, 'org/repo'],
    ['github_list_issues', { owner: 'org', repo: 'repo' }, 'Fix bug'],
    ['github_get_pr', { owner: 'org', repo: 'repo', number: 8 }, 'PR 8'],
    ['github_ci_status', { owner: 'org', repo: 'repo' }, 'CI'],
    ['pkg_metadata', { ecosystem: 'npm', name: 'semver' }, '7.6.3'],
    ['osv_check', { ecosystem: 'npm', name: 'semver', version: '7.6.3' }, '0 known advisories'],
    ['hf_metadata', { kind: 'model', id: 'org/model' }, 'org/model'],
    ['wolfram_query', { query: '6*7' }, '42'],
    ['openalex_search', { query: 'attention' }, 'Attention Is All You Need'],
    ['arxiv_search', { query: 'transformer' }, 'Test Paper'],
    ['firecrawl_extract', { url: 'https://example.com' }, 'Extracted Page'],
  ] as Array<[string, Record<string, unknown>, string]>) {
    const res = await mgr.executeAdapterTool(tool, args, ws);
    assert.equal(res.isError, false, `${tool} failed: ${res.content}`);
    assert.ok(res.content.includes(expectSub), `${tool} missing "${expectSub}" in ${res.content}`);
  }
}

// Remote adapter fixtures can also run without Windows DPAPI or external
// Python/browser installs. The integrated test below still exercises those.
test('Provider adapters reach exact fixture endpoints and health probes', async (t) => {
  for (const [key, value] of Object.entries({
    EXA_API_KEY: 'fixture_exa_key_12345',
    WOLFRAM_APP_ID: 'fixture_wolfram_12345',
    FIRECRAWL_API_KEY: 'fixture_firecrawl_12345',
    GITHUB_TOKEN: 'fixture_github_token',
    HF_TOKEN: 'fixture_hf_token',
    CONTEXT7_API_KEY: 'fixture_context_key',
  })) {
    const previous = process.env[key];
    process.env[key] = value;
    t.after(() => {
      if (previous === undefined) delete process.env[key];
      else process.env[key] = previous;
    });
  }
  await withTempDir(async (dir) => {
    const ws = path.join(dir, 'ws');
    fs.mkdirSync(ws);
    const mgr = new ProviderManager(dir, new SecretStore(dir), makeFakeFetch(), {
      resolveHost: async () => [{ address: '93.184.216.34' }],
      allowLoopbackForTests: true,
    });
    for (const id of ['exa', 'wolfram', 'firecrawl']) mgr.toggleProvider(id, true);
    await assertRemoteProviderFixtures(mgr, ws);
    for (const id of ['context7', 'github', 'pkg_advisories', 'scholarly']) {
      const provider = await mgr.testProvider(id);
      assert.equal(provider.statusLabel, 'live-tested', provider.lastError ?? id);
    }
  });
});

test('SecretStore DPAPI roundtrip never writes plaintext to disk', async () => {
  await withTempDir(async (dir) => {
    const secrets = new SecretStore(dir);
    const sentinel = 'unit_test_dummy_dpapi_value_9f8e7d6c';
    secrets.setSecret('EXA_API_KEY', sentinel);
    assert.equal(secrets.hasSecret('EXA_API_KEY'), true);
    assert.equal(secrets.sourceOf('EXA_API_KEY'), 'dpapi');
    const rawDisk = fs.readFileSync(secrets.filePath, 'utf8');
    assert.equal(rawDisk.includes(sentinel), false, 'Ciphertext file must never contain plaintext');

    const reloaded = new SecretStore(dir);
    assert.equal(reloaded.getSecret('EXA_API_KEY'), sentinel);
    assert.equal(reloaded.activeSecretValuesForRedaction().includes(sentinel), true);

    assert.equal(reloaded.deleteSecret('EXA_API_KEY'), true);
    assert.equal(reloaded.sourceOf('EXA_API_KEY'), 'missing');
  });
});

test('Permission boundaries keep sympy_compute, run_workspace_tests, and browser_* out of safe reads and Plan Mode', async () => {
  await withTempDir(async (ws) => {
    const policy = buildEffectivePolicy(null);
    for (const tool of ['sympy_compute', 'run_workspace_tests', 'browser_snapshot', 'browser_devtools_inspect']) {
      const plan = isToolAllowedInPlanMode(tool, '{}', ws, policy);
      assert.equal(plan.allowed, false, `${tool} must be blocked in Plan Mode`);
      const auth = authorizeToolCall({ toolName: tool, rawArgs: '{}', workspaceRoot: ws, policy, preState: null, permissionMode: 'auto' });
      assert.equal(auth.action, 'ask', `${tool} must require approval in auto mode`);
      const par = isParallelSafeToolCall({ toolName: tool, rawArgs: '{}', workspaceRoot: ws, policy, permissionMode: 'auto' });
      assert.equal(par, false, `${tool} must never run in parallel safe-read pool`);
    }

    // Strictly local read-only adapter tools inside cwd are allowed & parallel-safe
    const localAuth = authorizeToolCall({
      toolName: 'symbol_outline',
      rawArgs: JSON.stringify({ path: 'src/index.ts' }),
      workspaceRoot: ws,
      policy,
      preState: null,
      permissionMode: 'auto',
    });
    assert.equal(localAuth.action, 'allow');
    assert.equal(isToolAllowedInPlanMode('symbol_outline', '{"path":"src/index.ts"}', ws, policy).allowed, true);

    // Sensitive paths still trigger approval even for local adapter reads
    const sensAuth = authorizeToolCall({
      toolName: 'doc_to_markdown',
      rawArgs: JSON.stringify({ path: '.env.local' }),
      workspaceRoot: ws,
      policy,
      preState: null,
      permissionMode: 'auto',
    });
    assert.equal(sensAuth.action, 'ask');
    assert.ok(sensAuth.flaggedReason);

    // Group 5 optional integrations stay disabled by default and refuse enabling
    const mgr = new ProviderManager(ws, new SecretStore(ws), makeFakeFetch());
    const list = mgr.listProviders();
    for (const id of ['ssh', 'docker', 'email', 'calendar', 'cloud_storage']) {
      const rec = list.find((p) => p.id === id);
      assert.ok(rec, `Missing provider ${id}`);
      assert.equal(rec!.group, 'optional_integrations');
      assert.equal(rec!.enabled, false);
      assert.equal(rec!.statusLabel, 'deferred');
      assert.throws(() => mgr.toggleProvider(id, true), /deferred/i);
    }
  });
});

test('Provider adapters pass fixture remote tests and live local tool tests', async () => {
  await withTempDir(async (dir) => {
    const ws = path.join(dir, 'ws');
    const dataDir = path.join(dir, 'data');
    fs.mkdirSync(ws, { recursive: true });
    fs.mkdirSync(dataDir, { recursive: true });
    fs.writeFileSync(path.join(ws, 'sample.ts'), 'export function parseSemver(input: string) {\n  return input.trim();\n}\n', 'utf8');
    fs.writeFileSync(path.join(ws, 'data.csv'), 'name,count\nalpha,3\nbeta,7\n', 'utf8');
    fs.writeFileSync(path.join(ws, 'notes.md'), '# Release Notes\n\nAgent8 adds durable verification and DuckDB analytics.\n', 'utf8');

    const secrets = new SecretStore(dataDir);
    secrets.setSecret('EXA_API_KEY', 'fixture_exa_key_12345');
    secrets.setSecret('WOLFRAM_APP_ID', 'fixture_wolfram_12345');
    secrets.setSecret('FIRECRAWL_API_KEY', 'fixture_firecrawl_12345');

    const mgr = new ProviderManager(dataDir, secrets, makeFakeFetch(), {
      resolveHost: async () => [{ address: '93.184.216.34' }],
      allowLoopbackForTests: true,
    });
    mgr.toggleProvider('exa', true);
    mgr.toggleProvider('wolfram', true);
    mgr.toggleProvider('firecrawl', true);

    // Local live tools
    const sym = await mgr.executeAdapterTool('symbol_outline', { path: 'sample.ts' }, ws);
    assert.equal(sym.isError, false);
    assert.ok(sym.content.includes('parseSemver'));

    const sympy = await mgr.executeAdapterTool('sympy_compute', { code: 'import sympy as sp; print(sp.integrate(sp.Symbol("x")**2, (sp.Symbol("x"), 0, 3)))' }, ws);
    assert.equal(sympy.isError, false);
    assert.ok(sympy.content.includes('9'));

    const duck = await mgr.executeAdapterTool('duckdb_query', { path: 'data.csv', sql: 'SELECT SUM(count) AS total FROM t' }, ws);
    assert.equal(duck.isError, false);
    assert.ok(duck.content.includes('10'));

    const duckBad = await mgr.executeAdapterTool('duckdb_query', { path: 'data.csv', sql: 'DROP TABLE t' }, ws);
    assert.equal(duckBad.isError, true);

    const md = await mgr.executeAdapterTool('doc_to_markdown', { path: 'notes.md' }, ws);
    assert.equal(md.isError, false);
    assert.ok(md.content.includes('DuckDB analytics'));

    const lex = await mgr.executeAdapterTool('docs_lexical_search', { query: 'verification duckdb', paths: ['notes.md'] }, ws);
    assert.equal(lex.isError, false);
    assert.ok(lex.content.includes('notes.md'));

    await assertRemoteProviderFixtures(mgr, ws);

    // Isolated Playwright snapshot against ephemeral loopback page
    const pageSrv = http.createServer((_req, res) => {
      res.writeHead(200, { 'Content-Type': 'text/html' });
      res.end('<html><head><title>Agent8Fixture</title></head><body><h1>Fixture Ready</h1><button>Click Me</button></body></html>');
    });
    await new Promise<void>((r) => pageSrv.listen(0, '127.0.0.1', () => r()));
    const pagePort = (pageSrv.address() as { port: number }).port;
    try {
      const snap = await mgr.executeAdapterTool('browser_snapshot', { url: `http://127.0.0.1:${pagePort}/` }, ws);
      assert.equal(snap.isError, false, snap.content);
      assert.ok(snap.content.includes('Agent8Fixture'));
      assert.ok(snap.content.includes('Fixture Ready'));
      // Cloud metadata endpoint remains unconditionally blocked even with allowLoopbackForTests
      const metaBlocked = await mgr.executeAdapterTool('browser_snapshot', { url: 'http://169.254.169.254/latest/meta-data/' }, ws);
      assert.equal(metaBlocked.isError, true);
    } finally {
      await new Promise<void>((r) => pageSrv.close(() => r()));
    }
  });
});

test('HTTP provider endpoints, tool_catalog 3-point enforcement, and recovery controls', async () => {
  await withTempDir(async (dir) => {
    const ws = path.join(dir, 'ws');
    const dataDir = path.join(dir, 'data');
    fs.mkdirSync(ws, { recursive: true });
    fs.mkdirSync(dataDir, { recursive: true });

    let llmCalls = 0;
    const seenToolsPerCall: string[][] = [];
    const seenUserMsgs: string[] = [];

    const mockLlama = http.createServer(async (req, res) => {
      if (req.url === '/health') {
        res.writeHead(200); res.end('ok'); return;
      }
      if (req.url === '/v1/chat/completions') {
        let raw = '';
        for await (const c of req) raw += c;
        const body = JSON.parse(raw) as { tools?: Array<{ function: { name: string } }>; messages: Array<{ role: string; content: unknown }> };
        seenToolsPerCall.push((body.tools ?? []).map((t) => t.function.name));
        for (const m of body.messages) {
          if (m.role === 'user' && typeof m.content === 'string') seenUserMsgs.push(m.content);
        }
        llmCalls++;
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        const emit = (obj: unknown) => res.write(`data: ${JSON.stringify(obj)}\n\n`);
        if (llmCalls === 1) {
          // Try unconfirmed enable_all under adaptive profile (must fail!)
          emit({ choices: [{ delta: { tool_calls: [{ index: 0, id: 'tc1', type: 'function', function: { name: 'tool_catalog', arguments: '{"action":"enable","enable_all":true}' } }] }, finish_reason: null }] });
          emit({ choices: [{ delta: {}, finish_reason: 'tool_calls' }] });
        } else if (llmCalls === 2) {
          // Search docs category, inspect context7_resolve_library, enable temporarily (pin=false)
          emit({ choices: [{ delta: { tool_calls: [{ index: 0, id: 'tc2', type: 'function', function: { name: 'tool_catalog', arguments: '{"action":"search","category":"docs","limit":5}' } }, { index: 1, id: 'tc3', type: 'function', function: { name: 'tool_catalog', arguments: '{"action":"enable","tools":["context7_resolve_library"],"pin":false}' } }] }, finish_reason: null }] });
          emit({ choices: [{ delta: {}, finish_reason: 'tool_calls' }] });
        } else if (llmCalls === 3) {
          // Retire temporary tool on next turn
          emit({ choices: [{ delta: { tool_calls: [{ index: 0, id: 'tc4', type: 'function', function: { name: 'tool_catalog', arguments: '{"action":"retire","tools":["context7_resolve_library"]}' } }] }, finish_reason: null }] });
          emit({ choices: [{ delta: {}, finish_reason: 'tool_calls' }] });
        } else {
          emit({ choices: [{ delta: { content: 'Done cleanly.' }, finish_reason: null }] });
          emit({ choices: [{ delta: {}, finish_reason: 'stop' }], timings: { prompt_n: 50, predicted_n: 8 } });
        }
        res.write('data: [DONE]\n\n');
        res.end();
        return;
      }
      res.writeHead(404); res.end();
    });
    await new Promise<void>((r) => mockLlama.listen(0, '127.0.0.1', () => r()));
    const llamaPort = (mockLlama.address() as { port: number }).port;

    const cfg = parseServiceConfig(['--port', '0', '--data-dir', dataDir, '--llama-url', `http://127.0.0.1:${llamaPort}`]);
    ensureUserDataDirs(cfg);
    const secrets = new SecretStore(dataDir);
    const providers = new ProviderManager(dataDir, secrets, makeFakeFetch());
    const logger = createLogger(cfg.logsDir, () => ['api_tok_test', ...secrets.activeSecretValuesForRedaction()]);
    const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
    const runner = new RunManager(cfg, db, logger, providers);
    const httpSvc = await startHttpServer({ cfg, db, runner, apiToken: 'api_tok_test', logger, startedAt: Date.now() });

    const reqJson = async (method: string, route: string, body?: unknown) => {
      const r = await fetch(`http://127.0.0.1:${httpSvc.port}${route}`, {
        method,
        headers: {
          Authorization: 'Bearer api_tok_test',
          ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
        },
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
      return { status: r.status, json: await r.json() as Record<string, unknown> };
    };

    try {
      // Provider list + DPAPI secret save never leaks plaintext
      const secretVal = 'secret_never_echoed_abcdef1234';
      const setRes = await reqJson('POST', '/api/v1/providers/exa/secret', { key: 'EXA_API_KEY', value: secretVal });
      assert.equal(setRes.status, 200);
      assert.equal(JSON.stringify(setRes.json).includes(secretVal), false, 'HTTP response must never echo secret value');
      const listRes = await reqJson('GET', '/api/v1/providers');
      assert.equal(listRes.status, 200);
      assert.equal(JSON.stringify(listRes.json).includes(secretVal), false);
      assert.ok((listRes.json.providers as unknown[]).length >= 20);
      const delRes = await reqJson('DELETE', '/api/v1/providers/exa/secret?key=EXA_API_KEY');
      assert.equal(delRes.status, 200);
      assert.equal(delRes.json.deleted, true);

      // Run adaptive profile with disabled exa_search verifying 3-point enforcement & dynamic enable/retire
      const created = await reqJson('POST', '/api/v1/runs', {
        goal: 'Help improve workspace layout.',
        workspacePath: ws,
        toolProfile: 'adaptive',
        disabledTools: ['duckdb_query'],
        enableMcpTools: false,
      });
      assert.equal(created.status, 201);
      const runId = (created.json.run as { id: string }).id;

      let detail: { run: { status: string; stallMetrics?: { mode: string; turnCount: number; promptTokens: number } }; attempts: Array<{ toolName: string; isError: boolean; resultSummary: string }> } | null = null;
      const end = Date.now() + 10_000;
      while (Date.now() < end) {
        const d = await reqJson('GET', `/api/v1/runs/${runId}`);
        detail = d.json as typeof detail;
        if (detail!.run.status === 'completed' || detail!.run.status === 'failed') break;
        await new Promise((r) => setTimeout(r, 100));
      }
      assert.equal(detail?.run.status, 'completed');
      assert.equal(detail?.attempts[0]?.isError, true, 'Unconfirmed enable_all under adaptive must fail');
      // After tc3 enabled context7_resolve_library, call 3 MUST expose it; after tc4 retired it, call 4 must NOT
      assert.ok(seenToolsPerCall[2]?.includes('context7_resolve_library'), 'Temporarily enabled tool must appear on next turn');
      assert.equal(seenToolsPerCall[3]?.includes('context7_resolve_library'), false, 'Retired tool must be removed on next turn');
      assert.equal(seenToolsPerCall.flat().includes('duckdb_query'), false, 'Disabled tool must never appear');
      assert.equal(detail?.run.stallMetrics?.mode, 'observe');
      assert.ok((detail?.run.stallMetrics?.promptTokens ?? 0) >= 50);

      // Test keep_going & retry_with_evidence controls cleanly
      const kg = await reqJson('POST', `/api/v1/runs/${runId}/control`, { action: 'keep_going' });
      assert.equal(kg.status, 200);
      const rwe = await reqJson('POST', `/api/v1/runs/${runId}/control`, { action: 'retry_with_evidence', message: 'Try minimal unit check' });
      assert.equal(rwe.status, 200);
      const end2 = Date.now() + 6000;
      while (Date.now() < end2) {
        const d = await reqJson('GET', `/api/v1/runs/${runId}`);
        if ((d.json.run as { status: string }).status === 'completed') break;
        await new Promise((r) => setTimeout(r, 100));
      }
      assert.ok(seenUserMsgs.some((m) => m.includes('Retry with evidence') && m.includes('Try minimal unit check')));
    } finally {
      await runner.shutdown();
      await httpSvc.close();
      db.close();
      await new Promise<void>((r) => mockLlama.close(() => r()));
    }
  });
});

test('exec_shell_command preserves quoted Windows executable paths and duckdb testProvider passes', async () => {
  await withTempDir(async (dir) => {
    const ws = path.join(dir, 'ws');
    const dataDir = path.join(dir, 'data');
    fs.mkdirSync(ws, { recursive: true });
    fs.mkdirSync(dataDir, { recursive: true });
    const cfg = parseServiceConfig(['--port', '0', '--data-dir', dataDir, '--llama-url', 'http://127.0.0.1:18999']);
    ensureUserDataDirs(cfg);
    const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
    try {
      const wsRec = db.ensureWorkspace(ws);
      const res = await executeServiceTool(
        'exec_shell_command',
        JSON.stringify({ command: '"' + (process.env.LLAMACHAT_TOOLS_PYTHON ?? installationPath('agent-tools-venv','Scripts','python.exe')) + '" -I -c "print(6*7)"' }),
        {
          runId: 'run_quote_test',
          workspaceId: wsRec.id,
          workspaceRoot: ws,
          db,
          llamaUrl: cfg.llamaUrl,
          enableMcpTools: false,
          preState: null,
        }
      );
      assert.equal(res.isError, false, res.content);
      assert.ok(res.content.includes('42'), res.content);

      const mgr = new ProviderManager(dataDir, new SecretStore(dataDir));
      const dk = await mgr.testProvider('duckdb');
      assert.equal(dk.statusLabel, 'live-tested', dk.lastError ?? 'duckdb failed');
    } finally {
      db.close();
    }
  });
});
