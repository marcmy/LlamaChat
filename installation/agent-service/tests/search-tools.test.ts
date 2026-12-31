// What the model is told about looking at files, and that a search says when it has not seen them all.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { authorizeToolCall, BUILTIN_TOOL_DEFINITIONS, buildEffectivePolicy, executeServiceTool } from '../src/tools.ts';

const description = (name: string) => BUILTIN_TOOL_DEFINITIONS.find((d) => d.function.name === name)!.function.description ?? '';

function folder(t: { after: (fn: () => void) => void }, count: number): (name: string, args: object) => Promise<string> {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'search-tools-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  fs.mkdirSync(path.join(root, 'a'));
  fs.mkdirSync(path.join(root, 'z'));
  for (let i = 0; i < count - 1; i++) fs.writeFileSync(path.join(root, 'a', `${i}.txt`), 'hay\n');
  fs.writeFileSync(path.join(root, 'z', 'last.txt'), 'hay\nNeedle | pin\n');
  const ctx = { runId: 'r', workspaceId: 'w', workspaceRoot: root, llamaUrl: '', enableMcpTools: false, preState: null, db: { storeArtifact: () => ({ id: 'art_1', byteSize: 1 }) } };
  return async (name, args) => (await executeServiceTool(name, JSON.stringify(args), ctx as never)).content;
}

test('a search that did not see every file says so', async (t) => {
  const run = folder(t, 1001);
  const missed = await run('grep_search', { pattern: 'needle' });
  assert.match(missed, /^Incomplete: only the first 1000 files .*"path"/);
  assert.match(missed, /No matches found\./);
  assert.equal(await run('grep_search', { pattern: 'needle', path: 'z' }), 'z/last.txt:2: Needle | pin');
  assert.equal(await run('grep_search', { pattern: 'needle', path: 'z/last.txt' }), 'z/last.txt:2: Needle | pin');
  // enough matches: the note would only be in the way
  assert.doesNotMatch(await run('grep_search', { pattern: 'hay', limit: 5 }), /Incomplete/);
  assert.equal(JSON.parse(await run('file_glob_search', { pattern: '**/last.txt' })).note, undefined);
});

test('a search that saw every file says nothing about it', async (t) => {
  const run = folder(t, 1000);
  assert.equal(await run('grep_search', { pattern: 'needle' }), 'z/last.txt:2: Needle | pin');
  assert.equal(await run('grep_search', { pattern: 'needle|pin' }), 'No matches found.');
});

test('a file list that is not whole says so', async (t) => {
  const run = folder(t, 2001);
  assert.match(JSON.parse(await run('file_glob_search', { pattern: '**/last.txt' })).note, /first 2000 files/);
});

test('the shell tool points to what needs no approval, and that is true', { skip: process.platform !== 'win32' }, () => {
  for (const name of ['read_file', 'grep_search', 'file_glob_search', 'findstr', 'dir', 'PowerShell']) assert.ok(description('exec_shell_command').includes(name), name);
  assert.match(description('grep_search'), /No regex/);
  const ask = (toolName: string, args: object) =>
    authorizeToolCall({ toolName, rawArgs: JSON.stringify(args), workspaceRoot: process.cwd(), mode: 'execute', permissionMode: 'smart', policy: buildEffectivePolicy(null) } as never).action;
  assert.equal(ask('read_file', { path: 'src/a.ts' }), 'allow');
  assert.equal(ask('grep_search', { pattern: 'x', path: 'src' }), 'allow');
  assert.equal(ask('file_glob_search', { pattern: '**/*.ts' }), 'allow');
  assert.equal(ask('exec_shell_command', { command: 'cd src && findstr /n /r "a b" tools.ts' }), 'allow');
  assert.equal(ask('exec_shell_command', { command: 'dir /b src' }), 'allow');
  assert.equal(ask('exec_shell_command', { command: 'powershell -Command "Get-ChildItem -Recurse | Select-String x"' }), 'ask');
});
