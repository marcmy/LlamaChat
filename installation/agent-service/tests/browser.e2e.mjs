import { installationPath } from '../src/runtime-paths.ts';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { chromium } from '../../../ui/apps/chat/node_modules/playwright/index.mjs';

const NODE_EXE = process.execPath;
const SERVICE_ENTRY = installationPath('agent-service', 'src', 'index.ts');
const UI_DIR = process.env.LLAMACHAT_UI_DIR ?? installationPath('custom-ui');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.ico': 'image/x-icon',
  '.webmanifest': 'application/manifest+json',
};

function writeSseChunk(res, payload) {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

async function spawnAgentService(dataDir, llamaUrl, allowedOrigin, fixedPort = 0) {
  const proc = spawn(
    NODE_EXE,
    [SERVICE_ENTRY, '--port', String(fixedPort), '--data-dir', dataDir, '--llama-url', llamaUrl],
    {
      env: {
        ...process.env,
        AGENT_DISABLE_NATIVE_NOTIFY: '1',
        AGENT_ALLOWED_ORIGINS: allowedOrigin,
      },
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    }
  );
  let stderr = '';
  proc.stderr?.on('data', (c) => {
    stderr += c.toString('utf8');
  });

  const port = await new Promise((resolve, reject) => {
    let out = '';
    const timer = setTimeout(() => reject(new Error(`Timeout starting agent-service: ${stderr}`)), 12_000);
    proc.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`agent-service exited early (${code}): ${stderr}`));
    });
    proc.stdout?.on('data', (chunk) => {
      out += chunk.toString('utf8');
      const nl = out.indexOf('\n');
      if (nl !== -1) {
        const parsed = JSON.parse(out.slice(0, nl).trim());
        if (parsed.ready && parsed.port) {
          clearTimeout(timer);
          resolve(parsed.port);
        }
      }
    });
  });

  const token = fs.readFileSync(path.join(dataDir, 'session.token'), 'utf8').trim();
  const exitPromise = new Promise((resolve) => {
    if (proc.exitCode !== null) resolve(proc.exitCode);
    else proc.once('exit', (code) => resolve(code));
  });

  return {
    proc,
    port,
    url: `http://127.0.0.1:${port}`,
    token,
    async stop() {
      if (proc.exitCode === null) {
        proc.kill('SIGTERM');
        await Promise.race([exitPromise, new Promise((r) => setTimeout(r, 3000))]);
        if (proc.exitCode === null) {
          proc.kill('SIGKILL');
          await exitPromise;
        }
      }
    },
  };
}

async function api(svc, method, route, body) {
  const resp = await fetch(`${svc.url}${route}`, {
    method,
    headers: {
      Authorization: `Bearer ${svc.token}`,
      ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await resp.text();
  return { status: resp.status, data: text ? JSON.parse(text) : {} };
}

async function typeAndSend(page, text) {
  const editor = page.locator('[contenteditable="true"]').first();
  await editor.waitFor({ state: 'visible', timeout: 10_000 });
  await editor.click();
  await page.keyboard.press('Control+A');
  await page.keyboard.press('Backspace');
  await page.keyboard.insertText(text);
  await page.waitForTimeout(100);
  await page.keyboard.press('Enter');
}

async function main() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-e2e-'));
  const profileDir = path.join(tmp, 'chromium-profile');
  const dataDir = path.join(tmp, 'agent-data');
  const ws = path.join(tmp, 'workspace');
  fs.mkdirSync(profileDir, { recursive: true });
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(ws, { recursive: true });
  fs.writeFileSync(path.join(ws, 'app.txt'), 'line1\nOLD_VAL\nline3\n', 'utf8');

  const chatRequests = [];
  const toolExecs = [];
  let scenario = 'chat_pure';
  let scenarioStep = 0;

  const mockServer = http.createServer(async (req, res) => {
    const parsedUrl = new URL(req.url ?? '/', 'http://127.0.0.1');
    const pathname = parsedUrl.pathname;

    if (pathname === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }

    if (pathname === '/props') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          default_generation_settings: { n_ctx: 131072 },
          modalities: { vision: true },
          model_alias: 'mock-model',
          model_path: 'mock-model.gguf',
        })
      );
      return;
    }

    if (pathname === '/models' || pathname === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          data: [{ id: 'mock-model', object: 'model', status: { value: 'loaded' }, meta: { n_ctx_train: 131072 } }],
          object: 'list',
        })
      );
      return;
    }

    if (pathname === '/tools' && req.method === 'GET') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify([
          {
            tool: 'file_glob_search',
            type: 'server',
            uses_cwd: true,
            definition: {
              type: 'function',
              function: {
                name: 'file_glob_search',
                description: 'Glob search',
                parameters: { type: 'object', properties: { path: { type: 'string' }, limit: { type: 'integer' }, max_depth: { type: 'integer' }, type: { type: 'string' } } },
              },
            },
          },
          {
            tool: 'rea_execute',
            type: 'mcp',
            mcp_server: 'rea',
            definition: {
              type: 'function',
              function: {
                name: 'rea_execute',
                description: 'Execute REA subtool',
                parameters: { type: 'object', properties: { name: { type: 'string' } } },
              },
            },
          },
          {
            tool: 'skills_list',
            type: 'mcp',
            mcp_server: 'skills',
            definition: {
              type: 'function',
              function: {
                name: 'skills_list',
                description: 'List skills',
                parameters: { type: 'object', properties: {} },
              },
            },
          },
        ])
      );
      return;
    }

    const chunks = [];
    for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
    const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};

    if (pathname === '/tools' && req.method === 'POST') {
      toolExecs.push(body);
      if (body.tool === 'file_glob_search') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ base: ws, files: ['app.txt'] }));
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ plain_text_response: 'ok' }));
      return;
    }

    if (pathname === '/v1/chat/completions' && req.method === 'POST') {
      chatRequests.push({
        scenario,
        step: scenarioStep,
        toolNames: (body.tools ?? []).map((t) => t.function?.name),
        hasTools: Array.isArray(body.tools) && body.tools.length > 0,
        messages: body.messages,
      });

      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      if (scenario === 'chat_pure') {
        writeSseChunk(res, { choices: [{ delta: { content: 'PURE_CHAT_REPLY' }, finish_reason: 'stop' }] });
      } else if (scenario === 'clarify_and_edit') {
        scenarioStep++;
        if (scenarioStep === 1) {
          writeSseChunk(res, {
            choices: [
              {
                delta: {
                  tool_calls: [
                    {
                      index: 0,
                      id: 'tc_q1',
                      type: 'function',
                      function: {
                        name: 'ask_user_question',
                        arguments: JSON.stringify({
                          questions: [
                            {
                              id: 'q1',
                              question: 'Which replacement value?',
                              options: [
                                { label: 'NEW_VAL_A', recommended: true },
                                { label: 'NEW_VAL_B' },
                              ],
                              allow_free_text: false,
                            },
                          ],
                        }),
                      },
                    },
                  ],
                },
                finish_reason: 'tool_calls',
              },
            ],
          });
        } else if (scenarioStep === 2) {
          writeSseChunk(res, {
            choices: [
              {
                delta: {
                  tool_calls: [
                    {
                      index: 0,
                      id: 'tc_e1',
                      type: 'function',
                      function: {
                        name: 'edit_file',
                        arguments: JSON.stringify({
                          path: 'app.txt',
                          target: 'OLD_VAL',
                          replacement: 'NEW_VAL_A',
                        }),
                      },
                    },
                  ],
                },
                finish_reason: 'tool_calls',
              },
            ],
          });
        } else {
          writeSseChunk(res, { choices: [{ delta: { content: 'CLARIFIED_AND_EDITED_OK' }, finish_reason: 'stop' }] });
        }
      } else if (scenario === 'pause_for_reopen') {
        scenarioStep++;
        if (scenarioStep === 1) {
          writeSseChunk(res, {
            choices: [
              {
                delta: {
                  tool_calls: [
                    {
                      index: 0,
                      id: 'tc_w1',
                      type: 'function',
                      function: {
                        name: 'write_file',
                        arguments: JSON.stringify({ path: 'bg.txt', content: 'BG_SAVED', overwrite: true }),
                      },
                    },
                  ],
                },
                finish_reason: 'tool_calls',
              },
            ],
          });
        } else {
          writeSseChunk(res, { choices: [{ delta: { content: 'BG_RECONNECTED_DONE' }, finish_reason: 'stop' }] });
        }
      } else if (scenario === 'ask_and_mcp_filter') {
        scenarioStep++;
        if (scenarioStep === 1) {
          writeSseChunk(res, {
            choices: [
              {
                delta: {
                  tool_calls: [
                    {
                      index: 0,
                      id: 'tc_r1',
                      type: 'function',
                      function: { name: 'read_file', arguments: JSON.stringify({ path: 'app.txt' }) },
                    },
                  ],
                },
                finish_reason: 'tool_calls',
              },
            ],
          });
        } else {
          writeSseChunk(res, { choices: [{ delta: { content: 'ASK_READ_OK' }, finish_reason: 'stop' }] });
        }
      } else if (scenario === 'branch_b') {
        writeSseChunk(res, { choices: [{ delta: { content: 'BRANCH_B_DONE' }, finish_reason: 'stop' }] });
      } else {
        writeSseChunk(res, { choices: [{ delta: { content: 'MOCK_OK' }, finish_reason: 'stop' }] });
      }
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }

    // Static files from the generated UI directory with SPA fallback
    const safeRel = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
    let filePath = path.join(UI_DIR, safeRel);
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      filePath = path.join(UI_DIR, 'index.html');
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  });

  await new Promise((r) => mockServer.listen(0, '127.0.0.1', () => r()));
  const uiPort = mockServer.address().port;
  const uiUrl = `http://127.0.0.1:${uiPort}`;

  let svc = await spawnAgentService(dataDir, uiUrl, uiUrl);
  let context = null;

  try {
    const cachedChrome = process.env.LLAMACHAT_CHROMIUM_PATH ?? chromium.executablePath();
    context = await chromium.launchPersistentContext(profileDir, {
      headless: true,
      executablePath: fs.existsSync(cachedChrome) ? cachedChrome : undefined,
    });
    let page = await context.newPage();

    // Seed isolated localStorage BEFORE app boots
    await page.addInitScript(
      ({ agentUrl }) => {
        localStorage.setItem('llama_agent_service_url', agentUrl);
        localStorage.setItem(
          'LlamaUi.config',
          JSON.stringify({
            agenticAutoCompact: true,
            agenticAutoCompactBudgetPercent: 65,
            compactionPreservedSteps: 3,
            chatLegacyBrowserAgent: false,
            enableMcp: true,
          })
        );
      },
      { agentUrl: svc.url }
    );

    const createdRunPayloads = [];
    page.on('request', (req) => {
      if (req.url().includes('/api/v1/runs') && req.method() === 'POST' && !req.url().includes('/control') && !req.url().includes('/decisions')) {
        try {
          createdRunPayloads.push(JSON.parse(req.postData() || '{}'));
        } catch {
          // ignore
        }
      }
    });

    const consoleErrs = [];
    page.on('console', (m) => {
      if (m.type() === 'error') consoleErrs.push(m.text());
    });
    page.on('pageerror', (e) => consoleErrs.push(String(e)));
    page.on('requestfailed', (req) => consoleErrs.push(`REQ_FAIL ${req.url()} ${req.failure()?.errorText}`));
    page.on('response', (resp) => {
      if (resp.status() >= 400) consoleErrs.push(`HTTP ${resp.status()} ${resp.url()}`);
    });

    await page.goto(uiUrl, { waitUntil: 'networkidle' });
    await page.locator('[data-testid="composer-mode-chat"]').waitFor({ state: 'visible', timeout: 8_000 }).catch(async (e) => {
      const txt = await page.evaluate(() => document.body.innerText.slice(0, 500)).catch(() => '');
      const html = await page.content().catch(() => '');
      console.error('[e2e-diag] url=', page.url(), 'text=', JSON.stringify(txt), 'htmlLen=', html.length, 'errs=', JSON.stringify(consoleErrs));
      throw e;
    });

    // 1. Chat mode purity: standard inference with NO tools
    await page.locator('[data-testid="composer-mode-chat"]').click();
    await typeAndSend(page, 'Hello pure chat');
    await page.getByText('PURE_CHAT_REPLY').waitFor({ state: 'visible', timeout: 15_000 });
    const chatReq = chatRequests.find((r) => r.scenario === 'chat_pure');
    assert.ok(chatReq, 'Expected /v1/chat/completions call in Chat mode');
    assert.equal(chatReq.hasTools, false, 'Chat mode must NOT send tool definitions when chatLegacyBrowserAgent is false');
    console.log('[e2e] PASS 1: Chat mode purity');

    // 2 & 3. Agent mode + Memory toggle + compaction settings + Clarification Card + Diff Approval
    scenario = 'clarify_and_edit';
    scenarioStep = 0;
    await page.locator('[data-testid="composer-mode-agent"]').click();
    const memBtn = page.locator('[data-testid="composer-memory-toggle"]');
    await memBtn.waitFor({ state: 'visible', timeout: 5_000 });
    await memBtn.click();
    assert.equal(await memBtn.getAttribute('aria-pressed'), 'true');

    await typeAndSend(page, 'Ask me then edit app.txt');
    await page.getByRole('button', { name: 'Submit Answer' }).waitFor({ state: 'visible', timeout: 15_000 });
    assert.ok(createdRunPayloads.length >= 1, 'Expected POST /api/v1/runs');
    const run1Payload = createdRunPayloads[0];
    assert.equal(run1Payload.enableMemory, true, 'Memory toggle must be forwarded');
    assert.equal(run1Payload.contextBudget?.enabled, true, 'agenticAutoCompact must be forwarded');
    assert.equal(run1Payload.contextBudget?.autoCompactPercent, 65, 'agenticAutoCompactBudgetPercent must be forwarded');
    assert.equal(run1Payload.contextBudget?.preserveSteps, 3, 'compactionPreservedSteps must be forwarded');

    // Answer clarification card
    await page.getByLabel('NEW_VAL_A').click();
    await page.getByRole('button', { name: 'Submit Answer' }).click();

    // Approve edit_file diff inline
    await page.getByText(/Approve edit_file on app\.txt/i).first().waitFor({ state: 'visible', timeout: 15_000 });
    await page.getByRole('button', { name: 'Approve', exact: true }).click();
    await page.getByText('CLARIFIED_AND_EDITED_OK').waitFor({ state: 'visible', timeout: 15_000 });
    assert.ok(fs.readFileSync(path.join(ws, 'app.txt'), 'utf8').includes('NEW_VAL_A'));
    console.log('[e2e] PASS 2-3: Agent + Memory + Compaction parity + Clarification + Diff approval');

    // 4. Background execution + Tab close + Reconnect
    const convUrl = page.url();
    scenario = 'pause_for_reopen';
    scenarioStep = 0;
    await typeAndSend(page, 'Write bg.txt');
    await page.getByText(/Approve write_file on bg\.txt/i).first().waitFor({ state: 'visible', timeout: 15_000 });

    // Close the page completely while run waits in background!
    await page.close();
    page = await context.newPage();
    await page.addInitScript(
      ({ agentUrl }) => {
        localStorage.setItem('llama_agent_service_url', agentUrl);
      },
      { agentUrl: svc.url }
    );
    await page.goto(convUrl, { waitUntil: 'domcontentloaded' });
    await page.getByText(/Approve write_file on bg\.txt/i).first().waitFor({ state: 'visible', timeout: 15_000 });
    console.log('[e2e] PASS 4a: Background run survived tab close and reconnected');

    // 5. Agent -> Plan mid-run switch refusal (while run above is waiting_approval on Branch A)
    const runsBeforeRefusal = await api(svc, 'GET', '/api/v1/runs?limit=20');
    const activeRun = runsBeforeRefusal.data.runs.find((r) => r.status === 'waiting_approval');
    assert.ok(activeRun, 'Expected active waiting_approval run before Plan switch test');
    const convId = activeRun.conversationId;

    await page.locator('[data-testid="composer-mode-plan"]').click();
    await typeAndSend(page, 'Try injecting plan prompt into active execute run');
    await page.getByText(/Cannot send Plan instructions into an active Agent run/i).waitFor({ state: 'visible', timeout: 10_000 });
    const afterRefusalDetail = await api(svc, 'GET', `/api/v1/runs/${activeRun.id}`);
    assert.equal(afterRefusalDetail.data.steering.length, 0, 'Plan prompt must NOT be steered into active execute run');
    // Dismiss error dialog
    await page.getByRole('button', { name: /close/i }).first().click().catch(() => page.keyboard.press('Escape'));
    console.log('[e2e] PASS 5: Agent -> Plan mid-run steering refused cleanly');

    // Finish the waiting write_file run on Branch A
    await page.getByRole('button', { name: 'Approve', exact: true }).click();
    await page.getByText('BG_RECONNECTED_DONE').waitFor({ state: 'visible', timeout: 15_000 });
    assert.equal(fs.readFileSync(path.join(ws, 'bg.txt'), 'utf8'), 'BG_SAVED');
    console.log('[e2e] PASS 4b: Reconnected run completed cleanly');

    // 5b. Sibling branch isolation (fork "Write bg.txt" into Branch B)
    const runsBeforeBranch = (await api(svc, 'GET', `/api/v1/runs?conversationId=${encodeURIComponent(convId)}`)).data.runs;
    scenario = 'branch_b';
    scenarioStep = 0;
    await page.locator('[data-testid="composer-mode-agent"]').click();
    const bgUserMsg = page.getByText('Write bg.txt', { exact: true }).first();
    await bgUserMsg.hover();
    // Scope to the message wrapper containing the Edit button
    const editBtn = bgUserMsg.locator('xpath=ancestor::div[contains(@class,"group")][1]//button[@aria-label="Edit" or @title="Edit"]').first();
    await editBtn.click().catch(async () => {
      // Fallback: last visible Edit button above the composer corresponds to "Write bg.txt"
      await page.locator('button[aria-label="Edit"], button[title="Edit"]').last().click();
    });
    const editEditor = page.locator('[contenteditable="true"]').first();
    await editEditor.waitFor({ state: 'visible', timeout: 10_000 });
    await editEditor.click();
    await page.keyboard.press('Control+A');
    await page.keyboard.press('Backspace');
    await page.keyboard.insertText('Branch B isolated task');
    await page.waitForTimeout(100);
    await page.keyboard.press('Enter');
    await page.getByText('BRANCH_B_DONE').waitFor({ state: 'visible', timeout: 15_000 });

    const runsAfterBranch = (await api(svc, 'GET', `/api/v1/runs?conversationId=${encodeURIComponent(convId)}`)).data.runs;
    assert.ok(runsAfterBranch.length > runsBeforeBranch.length, 'Branch B must create a distinct managed run');
    const branchBRun = runsAfterBranch.find((r) => !runsBeforeBranch.some((old) => old.id === r.id));
    assert.ok(branchBRun && branchBRun.id !== activeRun.id);
    assert.notEqual(branchBRun.branchMessageId, activeRun.branchMessageId);

    // Switch back to Branch 1 (1/2) and confirm Branch A content returns with no Branch B bleed
    const prevBtn = page.locator('button[aria-label="Previous version"], button[title="Previous version"]').first();
    await prevBtn.click();
    await page.getByText('BG_RECONNECTED_DONE').waitFor({ state: 'visible', timeout: 10_000 });
    assert.equal(await page.getByText('BRANCH_B_DONE').isVisible().catch(() => false), false, 'Branch B reply must not bleed into Branch A');
    const nextBtn = page.locator('button[aria-label="Next version"], button[title="Next version"]').first();
    await nextBtn.click();
    await page.getByText('BRANCH_B_DONE').waitFor({ state: 'visible', timeout: 10_000 });
    console.log('[e2e] PASS 5b: Sibling branch isolation verified (distinct runs & no bleed)');

    // 6. Disabled MCP group (`mcp:llama-server:rea`) + Always Ask permission mode
    await page.evaluate(() => {
      localStorage.setItem('LlamaUi.disabledToolKeys', JSON.stringify(['mcp:llama-server:rea']));
      localStorage.setItem('LlamaUi.toolPermissionMode', 'ask');
    });
    await page.goto(uiUrl, { waitUntil: 'networkidle' });
    scenario = 'ask_and_mcp_filter';
    scenarioStep = 0;
    await page.locator('[data-testid="composer-mode-agent"]').click();
    // agent8 defaults to Adaptive (which defers skills_list behind tool_catalog); switch to Full to verify full-surface group filtering
    const profileToggle = page.locator('[data-testid="composer-tool-profile-toggle"]');
    if ((await profileToggle.count()) > 0 && (await profileToggle.textContent())?.trim() === 'Adaptive') {
      await profileToggle.click();
    }
    await typeAndSend(page, 'Read app.txt under Always Ask');
    await page.getByText(/Approve read_file/i).first().waitFor({ state: 'visible', timeout: 15_000 });
    const askReq = chatRequests.find((r) => r.scenario === 'ask_and_mcp_filter');
    assert.ok(askReq, 'Expected ask_and_mcp_filter chat request');
    assert.ok(!askReq.toolNames.includes('rea_execute'), 'rea_execute must be absent when mcp:llama-server:rea is disabled');
    assert.ok(askReq.toolNames.includes('skills_list'), 'skills_list must remain enabled');
    await page.getByRole('button', { name: 'Approve', exact: true }).click();
    await page.getByText('ASK_READ_OK').waitFor({ state: 'visible', timeout: 15_000 });
    console.log('[e2e] PASS 6: Disabled MCP group + Always Ask enforced in real browser');

    // 7. Offline conversation deletion retry queue (stop service -> queue delete -> restart on SAME port -> flush!)
    const preRuns = await api(svc, 'GET', `/api/v1/runs?conversationId=${encodeURIComponent(convId)}`);
    assert.ok(preRuns.data.runs.length >= 1);
    const samePort = svc.port;
    await svc.stop();
    await page.evaluate((cid) => {
      localStorage.setItem('llama_agent_pending_conv_deletes', JSON.stringify([cid]));
    }, convId);
    svc = await spawnAgentService(dataDir, uiUrl, uiUrl, samePort);
    await page.goto(uiUrl, { waitUntil: 'networkidle' });
    const deadline = Date.now() + 10_000;
    let remaining = -1;
    while (Date.now() < deadline) {
      const check = await api(svc, 'GET', `/api/v1/runs?conversationId=${encodeURIComponent(convId)}`);
      remaining = check.data.runs.length;
      if (remaining === 0) break;
      await new Promise((r) => setTimeout(r, 200));
    }
    assert.equal(remaining, 0, `Expected offline delete queue to flush conv ${convId} runs, got ${remaining}`);
    console.log('[e2e] PASS 7: Offline conversation deletion retry flushed cleanly');

    console.log('[e2e] ALL PLAYWRIGHT E2E SCENARIOS PASSED');
  } catch (err) {
    console.error('[e2e] FAILED:', err);
    try {
      const r = await api(svc, 'GET', '/api/v1/runs?limit=10');
      console.error('[e2e] RUNS:', JSON.stringify(r.data.runs?.map((x) => ({ id: x.id, status: x.status, goal: x.goal, err: x.errorText })), null, 2));
      console.error('[e2e] CHAT_REQS:', JSON.stringify(chatRequests.map((x) => ({ scenario: x.scenario, step: x.step }))));
    } catch {}
    process.exitCode = 1;
  } finally {
    await context?.close().catch(() => {});
    await svc.stop().catch(() => {});
    await new Promise((r) => mockServer.close(() => r()));
    fs.rmSync(tmp, { recursive: true, force: true });
    process.exit(process.exitCode ?? 0);
  }
}

main();
