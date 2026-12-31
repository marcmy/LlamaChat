import { installationPath } from '../src/runtime-paths.ts';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  COMPUTER_INPUT_TOOLS,
  COMPUTER_LAUNCH_TOOLS,
  COMPUTER_READ_ONLY_TOOLS,
  createDefaultToolAutoApprovalPolicy,
} from '../../../ui/apps/chat/src/lib/utils/tool-permission-policy.ts';
import { desktopIntent } from '../src/desktop-intent.ts';
import { buildEarlyTaskGuidance } from '../src/guidance.ts';
import { buildToolIndex, matchLocalSkills, searchToolIndex, selectAdaptiveTools } from '../src/tool-index.ts';
import { authorizeToolCall, BUILTIN_TOOL_DEFINITIONS, inferToolProfile, isToolAllowedInPlanMode, selectToolsForRun } from '../src/tools.ts';

const COMPUTER = [...COMPUTER_READ_ONLY_TOOLS, ...COMPUTER_INPUT_TOOLS, ...COMPUTER_LAUNCH_TOOLS];
const OTHER: Record<string, string> = {
  browser_snapshot: 'playwright_isolated', browser_click: 'playwright_isolated', browser_take_screenshot: 'playwright_isolated',
  brave_search: 'brave', context7_query_docs: 'context7', skills_read: 'skills', skills_search: 'skills',
  duckdb_query: 'duckdb', symbol_outline: 'local_symbols',
};
const providers: Record<string, string> = { ...OTHER, ...Object.fromEntries(COMPUTER.map((n) => [n, 'computer'])) };
const defs = [
  ...BUILTIN_TOOL_DEFINITIONS,
  ...Object.keys(providers).map((name) => ({
    type: 'function' as const,
    function: { name, description: name.replace(/_/g, ' '), parameters: { type: 'object', properties: {} } },
  })),
];
const entries = buildToolIndex(defs, providers);
const pick = (goal: string, from = entries) => selectAdaptiveTools({ entries: from, goal, matchedSkills: matchLocalSkills(goal, 2) }).selectedNames;

// The computer-use guide is a local skill (mcp-skills/roots.json) and not part of this repository.
const NO_GUIDE = matchLocalSkills('Open Calculator', 1)[0]?.id === 'computer-use' ? false : 'needs the local computer-use skill';

const DESKTOP_GOALS = [
  'Open Calculator', 'Open Notepad and write a poem', 'Interact with a Windows application',
  'Check what is displayed in a particular window', 'Click a button', 'Change a dropdown selection',
  'Fill in an editable field', "Inspect a background application's progress", 'Use computer use',
  'Take a screenshot of a specific application', 'Interact with a window without stealing focus',
];

test('every desktop prompt exposes desktop tools, no browser tools, and the local skill first', { skip: NO_GUIDE }, () => {
  for (const goal of DESKTOP_GOALS) {
    const names = pick(goal);
    assert.ok(names.includes('computer_find_apps') && names.includes('computer_find_elements'), goal);
    assert.deepEqual(names.filter((n) => n.startsWith('browser_')), [], goal);
    assert.ok(names.includes('skills_read'), `${goal}: skill reader`);
    assert.equal(matchLocalSkills(goal, 2)[0]?.id, 'computer-use', goal);
    assert.equal(inferToolProfile(goal), 'desktop', goal);
    assert.ok(names.filter((n) => n.startsWith('computer_')).length <= 7, `${goal}: stays compact`);
  }
  assert.ok(pick('Open Calculator').includes('computer_launch_app'));
  assert.ok(pick('Open Notepad and write a poem').includes('computer_type_text'));
  assert.ok(pick('Click a button').includes('computer_element_action'));
  assert.ok(pick('Take a screenshot of a specific application').includes('computer_screenshot'));
  assert.ok(pick("Inspect a background application's progress").includes('computer_wait'));
});

test('web, code and conceptual prompts do not load desktop tools or the desktop skill', () => {
  for (const goal of [
    'Take a screenshot of https://example.com', 'Click the login button on the website', 'What is idempotency?',
    'Write a SQL window function for running totals', 'How large is your context window?', 'Implement a calculator in Python',
    'Open src/app.ts and fix the click handler on the button', 'Build me a notepad app', 'Open an issue about the crash',
    'Look up this library docs, fix my app, and test the UI in a browser.', 'Write a story about a calculator',
  ]) {
    assert.equal(desktopIntent(goal), null, goal);
    assert.deepEqual(pick(goal).filter((n) => n.startsWith('computer_')), [], goal);
    assert.ok(!matchLocalSkills(goal, 3).some((s) => /computer-use/.test(s.id)), goal);
  }
  assert.ok(pick('Take a screenshot of https://example.com').some((n) => n.startsWith('browser_')));
  // A goal that needs both keeps both.
  const both = pick('Copy the table from the website https://example.com into Notepad');
  assert.ok(both.some((n) => n.startsWith('computer_')) && both.some((n) => n.startsWith('browser_')));
});

test('disabled or unavailable desktop tools are never re-added', () => {
  const noDesktop = entries.filter((e) => e.category !== 'desktop');
  assert.deepEqual(pick('Open Calculator', noDesktop).filter((n) => n.startsWith('computer_')), []);
  const permittedDefs = defs.filter((d) => !COMPUTER_LAUNCH_TOOLS.has(d.function.name) && d.function.name !== 'computer_element_action');
  const { activeDefs } = selectToolsForRun({ permittedDefs, toolProfile: 'adaptive', goal: 'Open Calculator', mcpServerByTool: providers, toolIndex: entries });
  const names = activeDefs.map((d) => d.function.name);
  assert.ok(names.includes('computer_find_apps'));
  assert.ok(!names.includes('computer_launch_app') && !names.includes('computer_element_action'));
});

test('Plan mode allows desktop reads and refuses every action', () => {
  const allowed = (tool: string) => isToolAllowedInPlanMode(tool, '{}', os.tmpdir(), createDefaultToolAutoApprovalPolicy()).allowed;
  for (const tool of COMPUTER_READ_ONLY_TOOLS) assert.equal(allowed(tool), true, tool);
  for (const tool of [...COMPUTER_INPUT_TOOLS, ...COMPUTER_LAUNCH_TOOLS]) assert.equal(allowed(tool), false, tool);
});

test('acting tools need approval in the managed service, and shortcuts do not cover them', () => {
  const decide = (toolName: string, extra: Record<string, unknown> = {}, overrides: Record<string, unknown> = {}) =>
    authorizeToolCall({
      toolName, rawArgs: '{"app":"Calculator"}', workspaceRoot: os.tmpdir(), preState: null, mcpServer: 'computer',
      policy: { ...createDefaultToolAutoApprovalPolicy(), ...overrides }, ...extra,
    }).action;
  for (const tool of COMPUTER_READ_ONLY_TOOLS) {
    assert.equal(decide(tool), 'allow', tool);
    assert.equal(decide(tool, { permissionMode: 'ask' }), 'ask', tool);
  }
  for (const tool of [...COMPUTER_INPUT_TOOLS, ...COMPUTER_LAUNCH_TOOLS]) {
    assert.equal(decide(tool), 'ask', tool);
    assert.equal(decide(tool, { alwaysAllowedTools: [tool, `mcp-llama-server:computer:${tool}`] }), 'ask', tool);
  }
  assert.equal(decide('computer_element_action', {}, { autoAllowComputerInput: true }), 'allow');
  assert.equal(decide('computer_launch_app', {}, { autoAllowComputerInput: true }), 'ask');
  assert.equal(decide('computer_launch_app', {}, { allowedMcpSubTools: ['computer:launch_app'] }), 'allow');
});

test('the policy classifies exactly the tools the MCP server publishes', () => {
  const dir = process.env.COMPUTER_USE_DIR ?? installationPath('mcp-computer-use');
  const python = process.env.LLAMACHAT_COMPUTER_PYTHON ?? installationPath('mcp-computer-use','.venv','Scripts','python.exe');
  const code = 'import json,server;print(json.dumps([[t.name,bool(t.annotations and t.annotations.read_only_hint)] for t in server.TOOLS]))';
  const out = execFileSync(python, ['-B', '-c', code], { cwd: path.resolve(dir), encoding: 'utf8', env: { ...process.env, PYTHONPATH: [path.resolve(dir), path.resolve(dir, 'winrt-pkgs')].join(';') } });
  const published = JSON.parse(out.trim().split('\n').at(-1)!) as Array<[string, boolean]>;
  assert.deepEqual(published.map(([n]) => `computer_${n}`).sort(), [...COMPUTER].sort());
  for (const [name, readOnly] of published) assert.equal(COMPUTER_READ_ONLY_TOOLS.has(`computer_${name}`), readOnly, name);
});

test('tool_catalog finds the right desktop tool by task wording', () => {
  const top = (query: string) => searchToolIndex({ entries, query, category: 'desktop', limit: 3 }).items.map((i) => i.name);
  assert.ok(top('open calculator').includes('computer_launch_app'));
  assert.ok(top('dropdown').some((n) => n === 'computer_element_action' || n === 'computer_find_elements'));
  assert.equal(top('screenshot')[0], 'computer_screenshot');
  const launch = searchToolIndex({ entries, query: 'computer_launch_app' }).items[0];
  assert.equal(launch.permission, 'desktop');
  assert.equal(searchToolIndex({ entries, query: 'computer_find_apps' }).items[0].permission, 'read');
});

test('early guidance names the semantic route, stays short, and never suggests acting when it cannot', { skip: NO_GUIDE }, () => {
  const make = (goal: string, activeTools: string[], mode: 'execute' | 'plan' = 'execute') =>
    buildEarlyTaskGuidance({ goal, mode, verifyEnabled: false, activeTools, matchedSkills: matchLocalSkills(goal, 1) });
  const hint = make('Open Notepad and write a poem', pick('Open Notepad and write a poem'));
  assert.ok(hint?.includes('computer_element_action') && hint.includes('computer-use'));
  assert.ok(hint!.length <= 520);
  const planHint = make('Open Notepad and write a poem', ['computer_find_apps', 'computer_find_elements', 'skills_read'], 'plan');
  assert.ok(planHint && !planHint.includes('computer_element_action') && !planHint.includes('computer_launch_app'));
  assert.equal(make('Open Calculator', ['read_file']), null);
});
