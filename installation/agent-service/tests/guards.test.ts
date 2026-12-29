import assert from 'node:assert/strict';
import test from 'node:test';
import { createDefaultToolAutoApprovalPolicy } from '../../../ui/apps/chat/src/lib/utils/tool-permission-policy.ts';
import {
  classifyToolError,
  hashOutput,
  normalizeToolSignature,
  StuckLoopDetector,
} from '../src/guards.ts';
import { isToolAllowedInPlanMode } from '../src/tools.ts';

test('classifyToolError categorizes errors cleanly', () => {
  assert.equal(classifyToolError('Blocked by Plan Mode: edit_file'), 'plan_mode_blocked');
  assert.equal(classifyToolError('Stale file detected: math.mjs'), 'stale_file');
  assert.equal(classifyToolError('HTTP 503 Service Unavailable'), 'transient_network');
  assert.equal(classifyToolError('MCP server unavailable: offline'), 'tool_unavailable');
  assert.equal(classifyToolError('Cannot find module foo'), 'missing_dependency');
  assert.equal(classifyToolError('Artifact storage quota exceeded'), 'quota_exceeded');
});

test('normalizeToolSignature ignores JSON key ordering', () => {
  const s1 = normalizeToolSignature('read_file', null, '{"b":2,"a":1}');
  const s2 = normalizeToolSignature('read_file', null, '{"a":1,"b":2}');
  assert.equal(s1, s2);
});

test('StuckLoopDetector warns at 3, requires strategy at 5, pauses at 7', () => {
  const d = new StuckLoopDetector({ warnAt: 3, strategyAt: 5, pauseAt: 7 });
  const h = hashOutput('same error');
  const results = [];
  for (let i = 0; i < 7; i++) {
    results.push(
      d.record({
        signature: 'exec_shell_command::{"command":"bad"}',
        isError: true,
        errorClass: 'unknown',
        outputHash: h,
      }).action
    );
  }
  assert.deepEqual(results, ['none', 'none', 'warn', 'none', 'require_strategy', 'none', 'pause']);
});

test('StuckLoopDetector catches alternating 2-step failure cycles', () => {
  const d = new StuckLoopDetector({ warnAt: 3, strategyAt: 5, pauseAt: 7 });
  const actions = [];
  for (let i = 0; i < 6; i++) {
    const isA = i % 2 === 0;
    actions.push(
      d.record({
        signature: isA ? 'tool_a::{}' : 'tool_b::{}',
        isError: true,
        errorClass: 'unknown',
        outputHash: hashOutput(isA ? 'errA' : 'errB'),
      }).action
    );
  }
  assert.ok(actions.includes('require_strategy'));
  assert.equal(actions[actions.length - 1], 'pause');
});

test('StuckLoopDetector exempts progressing non-error calls', () => {
  const d = new StuckLoopDetector({ warnAt: 3, strategyAt: 5, pauseAt: 7 });
  for (let i = 0; i < 8; i++) {
    const res = d.record({
      signature: 'read_file::{"path":"build.log"}',
      isError: false,
      errorClass: 'unknown',
      outputHash: hashOutput(`line ${i} progress`),
      progressMarker: `offset=${i * 100}`,
    });
    assert.equal(res.action, 'none');
  }
});

test('isToolAllowedInPlanMode blocks writes, mutating shell, and live REA subtools', () => {
  const p = createDefaultToolAutoApprovalPolicy();
  const ws = 'C:\\tmp\\demo';

  assert.equal(isToolAllowedInPlanMode('read_file', '{"path":"a.ts"}', ws, p).allowed, true);
  assert.equal(isToolAllowedInPlanMode('update_plan', '{"steps":[]}', ws, p).allowed, true);
  assert.equal(isToolAllowedInPlanMode('ask_user_question', '{"questions":[]}', ws, p).allowed, true);
  assert.equal(isToolAllowedInPlanMode('edit_file', '{"path":"a.ts"}', ws, p).allowed, false);
  assert.equal(isToolAllowedInPlanMode('write_file', '{"path":"a.ts"}', ws, p).allowed, false);
  assert.equal(
    isToolAllowedInPlanMode('exec_shell_command', '{"command":"git status"}', ws, p).allowed,
    true
  );
  assert.equal(
    isToolAllowedInPlanMode('exec_shell_command', '{"command":"del a.ts"}', ws, p).allowed,
    false
  );
  assert.equal(
    isToolAllowedInPlanMode('rea_execute', '{"name":"inspect_pe_imports","input":{}}', ws, p)
      .allowed,
    true
  );
  assert.equal(
    isToolAllowedInPlanMode('rea_execute', '{"name":"start_frida_session","input":{}}', ws, p)
      .allowed,
    false
  );
  assert.equal(isToolAllowedInPlanMode('computer_click', '{"x":10,"y":20}', ws, p).allowed, false);
});
