// The emergency stop key in the service. The listener is a stand-in; the real one is tested in
// mcp-computer-use/test_estop_listener.py.
import assert from 'node:assert/strict';
import { spawn, type ChildProcess } from 'node:child_process';
import test from 'node:test';

import { EmergencyKey } from '../src/emergency-key.ts';

const STAND_IN = `
  const say = (o) => console.log(JSON.stringify(o)), what = process.argv[1];
  if (what === 'taken') { say({ event: 'failed', reason: 'taken' }); process.exit(1); }
  say({ event: 'ready' }); console.log('not json'); say({ event: 'press' });
  if (what === 'dies') process.exit(3);
  process.stdin.on('end', () => process.exit(0)).resume();`;

function make(kinds: string[]) {
  const children: ChildProcess[] = [], states: string[] = [];
  let presses = 0;
  const key = new EmergencyKey({
    latchPath: 'unused',
    onPress: () => presses++,
    onState: (state) => states.push(state),
    restartDelaysMs: [10],
    start: () => {
      const child = spawn(process.execPath, ['-e', STAND_IN, kinds[Math.min(children.length, kinds.length - 1)]], { stdio: ['pipe', 'pipe', 'ignore'] });
      children.push(child);
      return child;
    },
  });
  return { children, key, presses: () => presses, states };
}
async function until(what: () => boolean, label: string) {
  for (let i = 0; i < 400 && !what(); i++) await new Promise((r) => setTimeout(r, 25));
  assert.ok(what(), label);
}

test('a press is passed on, and stopping the service ends the listener', async () => {
  const { children, key, presses, states } = make(['stays']);
  key.start();
  key.start();
  await until(() => presses() === 1, 'press');
  assert.equal(children.length, 1, 'one listener only');
  key.stop();
  await until(() => children[0].exitCode === 0, 'listener ended');
  assert.deepEqual(states, ['starting', 'ready']);
  assert.equal(key.state, 'off');
});

test('a listener that dies, or finds the key taken, is started again', async () => {
  const { children, key, presses, states } = make(['dies', 'taken', 'stays']);
  key.start();
  await until(() => children.length === 3 && key.state === 'ready' && presses() === 2, 'third listener');
  assert.deepEqual(states, ['starting', 'ready', 'failed', 'starting', 'taken', 'starting', 'ready']);
  key.stop();
});
