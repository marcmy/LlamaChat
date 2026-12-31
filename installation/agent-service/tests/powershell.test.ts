// PowerShell that runs without a card: what the service adds to the rules of the page, and that such commands work.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { authorizeToolCall, buildEffectivePolicy, executeServiceTool, isToolAllowedInPlanMode } from '../src/tools.ts';

const skip = process.platform !== 'win32';
const writes = buildEffectivePolicy({ autoAllowWritesInCwd: true });
// quoted the way Windows programs read it: backslashes count double before a quote
const quoted = (script: string) => `"${script.replace(/(\\*)("|$)/g, (_, slashes: string, end: string) => slashes + slashes + (end && '\\"'))}"`;
const args = (script: string) => JSON.stringify({ command: `powershell -NoProfile -Command ${quoted(script)}` });

function setUp(t: { after: (fn: () => void) => void }) {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'powershell-')));
  t.after(() => fs.rmSync(base, { recursive: true, force: true }));
  const root = path.join(base, 'proj');
  fs.mkdirSync(path.join(root, 'src'), { recursive: true });
  fs.mkdirSync(path.join(base, 'outside'));
  fs.writeFileSync(path.join(root, 'src', 'a.ts'), 'one foo\ntwo\nthree foo\n');
  const ctx = { runId: 'r', workspaceId: 'w', workspaceRoot: root, llamaUrl: '', enableMcpTools: false, preState: null, db: { storeArtifact: () => ({ id: 'art_1', byteSize: 1 }) } };
  return {
    root,
    ask: (script: string, policy = writes, permissionMode = 'auto') =>
      authorizeToolCall({ toolName: 'exec_shell_command', rawArgs: args(script), workspaceRoot: root, policy, preState: null, permissionMode } as never).action,
    run: async (script: string) => (await executeServiceTool('exec_shell_command', args(script), ctx as never)).content,
  };
}

test('reading and allowed writing run without a card, and do what they say', { skip }, async (t) => {
  const { ask, root, run } = setUp(t);
  const read = "Get-ChildItem src -Filter *.ts | Select-String 'foo' | ForEach-Object { \"$($_.LineNumber): $($_.Line)\" }";
  assert.equal(ask(read, buildEffectivePolicy(null)), 'allow');
  // a program of the same name in the folder is not started
  fs.writeFileSync(path.join(root, 'powershell.bat'), '@echo planted');
  assert.match(await run(read), /1: one foo\s+3: three foo/);
  const write = "(Get-Content src\\a.ts -Raw) -replace 'foo','bar' | Set-Content src\\b.ts -NoNewline";
  assert.equal(ask(write, buildEffectivePolicy(null)), 'ask');
  assert.equal(ask(write), 'allow');
  await run(write);
  assert.equal(fs.readFileSync(path.join(root, 'src', 'b.ts'), 'utf8').replace(/\r/g, ''), 'one bar\ntwo\nthree bar\n');
});

test('Always ask mode asks, and Plan mode reads but never writes', { skip }, (t) => {
  const { ask, root } = setUp(t);
  assert.equal(ask('Get-Content src\\a.ts', writes, 'ask'), 'ask');
  assert.equal(isToolAllowedInPlanMode('exec_shell_command', args('Get-Content src\\a.ts'), root, writes).allowed, true);
  for (const script of ["Set-Content a.ts 'x'", "'x' > a.ts", 'mkdir b', 'Copy-Item src\\a.ts b.ts']) {
    assert.equal(ask(script), 'allow', script);
    assert.equal(isToolAllowedInPlanMode('exec_shell_command', args(script), root, writes).allowed, false, script);
  }
});

test('a link out of the folder is no way to write there', { skip }, (t) => {
  const { ask, root } = setUp(t);
  fs.symlinkSync(path.join(root, '..', 'outside'), path.join(root, 'link'), 'junction');
  assert.equal(ask("Set-Content src\\new\\a.ts 'x'"), 'allow');
  for (const script of ["Set-Content link\\a.ts 'x'", "Set-Location link; 'x' > a.ts", 'Copy-Item src\\a.ts link\\new\\a.ts', 'mkdir link\\b']) assert.equal(ask(script), 'ask', script);
  // into a folder with such a link in it
  assert.equal(ask('Copy-Item src\\a.ts .\\src\\new'), 'allow');
  fs.mkdirSync(path.join(root, 'full'));
  assert.equal(ask('Copy-Item src\\a.ts full'), 'allow');
  fs.symlinkSync(path.join(root, '..', 'outside'), path.join(root, 'full', 'a.ts'), 'junction');
  assert.equal(ask('Copy-Item src\\a.ts full'), 'ask');
});
