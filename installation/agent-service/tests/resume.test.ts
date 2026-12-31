// The history a run goes on from after it was paused, or its service restarted, in the middle of a step.
import assert from 'node:assert/strict';
import test from 'node:test';

const SRC = process.env.AGENT_SRC ? `file:///${process.env.AGENT_SRC}` : '../src';
const { settleHistory } = await import(`${SRC}/resume-history.ts`);

const call = (...ids: string[]) => ({ role: 'assistant', content: '', tool_calls: ids.map((id) => ({ id, type: 'function', function: { name: 'exec_shell_command', arguments: '{}' } })) });
const result = (id: string) => ({ role: 'tool', tool_call_id: id, content: 'ok' });
const thought = (reasoning_content: string, content = '') => ({ role: 'assistant', content, reasoning_content });
const user = { role: 'user', content: 'go' };
const status = (s?: string) => () => (s ? { status: s, resultSummary: 'Shell exit 0' } : undefined) as never;

test('a finished step is left as it is', () => {
  for (const history of [[user], [user, call('a'), result('a')], [user, call('a'), result('a'), thought('half')], [user, call('a', 'b'), result('b'), result('a'), user]]) {
    const r = settleHistory(history, status());
    assert.equal(r.changed, false);
    assert.deepEqual(r.messages, history);
  }
});

test('every call without a result gets one that says what is known, right after its step', () => {
  const texts = { undefined: /was not run/, waiting_approval: /was not run/, dispatched: /check what is there/, failed: /check what is there/, completed: /finished just before.*Shell exit 0/, denied: /denied/ };
  for (const [s, expected] of Object.entries(texts)) {
    const r = settleHistory([user, call('a', 'b'), result('a'), user], status(s === 'undefined' ? undefined : s));
    assert.deepEqual(r.closed, ['b']);
    assert.deepEqual(r.messages.map((m) => (m as { role: string }).role), ['user', 'assistant', 'tool', 'tool', 'user']);
    assert.match((r.messages[3] as { content: string }).content, expected);
  }
});

test('a thought stopped more than once becomes one again', () => {
  const r = settleHistory([user, thought('one '), thought('two '), thought('three', 'So')], status());
  assert.deepEqual(r.messages, [user, thought('one two three', 'So')]);
});
