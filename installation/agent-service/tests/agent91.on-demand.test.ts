import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import test from 'node:test';
import {
  createDefaultToolAutoApprovalPolicy,
  TOR_BROWSER_INTERACTIVE_TOOLS,
  TOR_BROWSER_READ_ONLY_TOOLS,
  COMPUTER_INPUT_TOOLS,
  COMPUTER_LAUNCH_TOOLS,
  COMPUTER_READ_ONLY_TOOLS,
} from '../../../ui/apps/chat/src/lib/utils/tool-permission-policy.ts';
import { buildContextBreakdown, measureToolSchemas } from '../src/compaction.ts';
import { buildEarlyTaskGuidance } from '../src/guidance.ts';
import { buildToolIndex, matchLocalSkills, searchToolIndex } from '../src/tool-index.ts';
import {
  authorizeToolCall, BUILTIN_TOOL_DEFINITIONS, filterDisabledTools, isHiddenInPlanMode, isToolAllowedInPlanMode,
  selectToolsForRun, TOOL_CATALOG_DEFINITION,
} from '../src/tools.ts';
import type { RunMode, RunRecord, ToolProfileName } from '../src/types.ts';

const COMPUTER = [...COMPUTER_READ_ONLY_TOOLS, ...COMPUTER_INPUT_TOOLS, ...COMPUTER_LAUNCH_TOOLS];
const TOR = [...TOR_BROWSER_READ_ONLY_TOOLS, ...TOR_BROWSER_INTERACTIVE_TOOLS];
const provider: Record<string, string> = {
  ...Object.fromEntries(COMPUTER.map((n) => [n, 'computer'])), ...Object.fromEntries(TOR.map((n) => [n, 'tor_browser'])),
  tor_search: 'tor', tor_execute: 'tor', brave_search: 'brave', skills_read: 'skills', skills_search: 'skills',
};
const def = (name: string) => ({ type: 'function' as const, function: { name, description: name.replace(/_/g, ' '), parameters: { type: 'object', properties: {} } } });
const defs = [...BUILTIN_TOOL_DEFINITIONS, ...Object.keys(provider).map(def)];
const ours = (names: string[]) => names.filter((n) => /^(computer|tor_browser)_/.test(n));
const pick = (goal: string, toolProfile: ToolProfileName, extra: { mode?: RunMode; activeTools?: string[]; from?: typeof defs } = {}) => {
  const from = extra.from ?? defs;
  return selectToolsForRun({
    permittedDefs: from, toolProfile, goal, mode: extra.mode, activeTools: extra.activeTools, mcpServerByTool: provider,
    toolIndex: buildToolIndex(defs, provider), matchedSkills: matchLocalSkills(goal, 2),
  }).activeDefs.map((d) => d.function.name);
};
const NEUTRAL = 'Summarize the notes in README.md';

test('the 30 capabilities all stay reachable, and an ordinary goal carries none of their definitions', () => {
  assert.equal(COMPUTER.length + TOR.length, 30);
  for (const profile of ['adaptive', 'auto'] as const) {
    assert.deepEqual(ours(pick(NEUTRAL, profile)), [], profile);
    assert.ok(pick(NEUTRAL, profile).includes('tool_catalog'), profile);
    for (const name of [...COMPUTER, ...TOR]) assert.ok(pick(NEUTRAL, profile, { activeTools: [name] }).includes(name), `${profile}: ${name}`);
  }
  assert.equal(ours(pick(NEUTRAL, 'full')).length, 30, 'Full was chosen by the user and stays full');
  assert.equal(ours(pick(NEUTRAL, 'desktop')).length, 17);
});

test('an onion goal gets goto first, and other uses of the word Tor get no Tor Browser tools', () => {
  for (const goal of ['Open this .onion page and read it', 'Use the Tor Browser to check the page', 'Fetch the page over Tor']) {
    const names = pick(goal, 'adaptive');
    for (const n of ['tor_browser_goto', 'tor_browser_extract', 'tor_browser_elements', 'tor_browser_click']) assert.ok(names.includes(n), `${goal}: ${n}`);
    assert.ok(!names.includes('tor_browser_new_identity'), goal);
    assert.ok(ours(pick(goal, 'auto')).includes('tor_browser_goto'), goal);
  }
  assert.deepEqual(ours(pick('Search the web for the latest tor release', 'adaptive')), []);
  assert.ok(pick('Search the web for the latest tor release', 'adaptive').includes('tor_search'));
});

test('a window named by its application counts as a desktop goal', () => {
  assert.ok(pick('Check the progress in the HandBrake window', 'adaptive').includes('computer_find_elements'));
  assert.deepEqual(ours(pick('Explain shifts in the Overton window', 'adaptive')), []);
});

test('Plan Mode sends only what it would run, blocks the rest at dispatch, and gives it back after approval', () => {
  const goal = 'Open Notepad and type a poem';
  for (const profile of ['adaptive', 'auto', 'full', 'desktop'] as const) {
    const plan = ours(pick(goal, profile, { mode: 'plan', activeTools: ['computer_click'] }));
    assert.ok(plan.length > 0 && plan.every((n) => COMPUTER_READ_ONLY_TOOLS.has(n)), `${profile}: ${plan}`);
    assert.ok(pick(goal, profile, { mode: 'execute', activeTools: ['computer_click'] }).includes('computer_click'), profile);
  }
  const policy = createDefaultToolAutoApprovalPolicy();
  for (const name of [...COMPUTER, ...TOR]) {
    assert.equal(isToolAllowedInPlanMode(name, '{}', 'C:/w', policy).allowed, !isHiddenInPlanMode(name), name);
  }
  const guide = (mode: RunMode) => buildEarlyTaskGuidance({ goal, mode, verifyEnabled: false, activeTools: COMPUTER, matchedSkills: [], workspaceSignals: null } as never) ?? '';
  assert.match(guide('plan'), /once the plan is approved/);
  assert.doesNotMatch(guide('plan'), /computer_element_action/);
  assert.match(guide('execute'), /computer_element_action/);
});

test('switched-off tools and groups are neither offered, found nor re-enabled', () => {
  for (const disabled of [['computer_click', 'computer_launch_app'], ['mcp:computer']]) {
    const from = filterDisabledTools(defs, disabled, [], provider) as typeof defs;
    assert.equal(defs.length - from.length, disabled.length === 2 ? 2 : 17);
    const names = pick('Open Notepad and click with the mouse', 'adaptive', { from, activeTools: ['computer_click'] });
    assert.ok(!names.includes('computer_click') && !names.includes('computer_launch_app'));
    const found = searchToolIndex({ entries: buildToolIndex(from, provider), query: 'click', activeSet: new Set(), pinnedSet: new Set(), offset: 0, limit: 20 });
    assert.ok(!found.items.some((i) => i.name === 'computer_click'));
  }
});

test('loading a tool changes nothing about its permission', () => {
  const policy = createDefaultToolAutoApprovalPolicy();
  const ask = (toolName: string) => authorizeToolCall({ toolName, rawArgs: '{}', workspaceRoot: 'C:/w', policy, permissionMode: 'auto', alwaysAllowedTools: [] } as never);
  const before = [...COMPUTER, ...TOR].map((n) => JSON.stringify(ask(n)));
  pick(NEUTRAL, 'adaptive', { activeTools: [...COMPUTER, ...TOR] });
  assert.deepEqual([...COMPUTER, ...TOR].map((n) => JSON.stringify(ask(n))), before);
  for (const n of ['computer_click', 'computer_launch_app', 'computer_type_text', 'tor_browser_type']) assert.notEqual((ask(n) as { action?: string }).action, 'allow', n);
});

test('the context breakdown counts the definitions a run sent, exactly with a tokenizer and roughly without', async () => {
  const tools = [{ def: def('computer_click'), provider: 'computer' }, { def: def('read_file'), provider: 'built-in' }, { def: TOOL_CATALOG_DEFINITION, provider: 'built-in' }];
  const server = http.createServer((req, res) => {
    let body = '';
    req.on('data', (c) => (body += c)).on('end', () => {
      const b = JSON.parse(body);
      // one "token" per character: messages are 100, tools add 350
      res.end(JSON.stringify(req.url!.startsWith('/apply-template') ? { prompt: 'x'.repeat(100 + (b.tools ? 350 : 0)) } : { tokens: [...b.content] }));
    });
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  const run = { id: 'r', messages: [{ role: 'user', content: 'hi' }], model: null } as unknown as RunRecord;
  try {
    const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    const counted = await buildContextBreakdown({ run, llamaUrl: url, tools });
    assert.equal(counted.tokenSource, 'tokenizer');
    assert.ok(Math.abs(counted.toolSchemas!.tokens - 350) <= 1);
    assert.equal(counted.totalTokens, 100 + counted.toolSchemas!.tokens);
    assert.deepEqual(counted.toolSchemas!.providers.map((p) => [p.provider, p.toolCount]), [['built-in', 2], ['computer', 1]]);
    assert.equal((await buildContextBreakdown({ run, llamaUrl: url })).toolSchemas, null, 'unknown before the first step');
  } finally {
    server.closeAllConnections();
    server.close();
  }
  const rough = await buildContextBreakdown({ run, llamaUrl: 'http://127.0.0.1:9', tools });
  assert.equal(rough.tokenSource, 'estimate');
  assert.equal(rough.toolSchemas!.tokens, measureToolSchemas(tools, null).tokens);
});

const schemaDir = process.env.LLAMACHAT_SCHEMA_FIXTURE_DIR;
test('real definitions: Adaptive opens at least 85% smaller than sending everything', { skip: !schemaDir }, () => {
  const real = ['computer', 'tor_browser'].flatMap((n) => JSON.parse(fs.readFileSync(`${schemaDir}/schema-${n}.json`, 'utf8')));
  assert.equal(real.length, 30);
  const size = (names: string[]) => real.filter((d) => names.includes(d.function.name)).reduce((s, d) => s + JSON.stringify(d).length, 0);
  const all = size(real.map((d) => d.function.name));
  assert.ok(size(pick(NEUTRAL, 'adaptive')) + JSON.stringify(TOOL_CATALOG_DEFINITION).length < all * 0.15);
  assert.ok(size(pick('Open Notepad and type a poem', 'adaptive')) < all * 0.3);
});
