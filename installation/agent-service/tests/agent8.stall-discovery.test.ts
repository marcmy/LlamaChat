import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { buildEarlyTaskGuidance } from '../src/guidance.ts';
import { StallObserver } from '../src/stall-observer.ts';
import {
  buildToolIndex,
  loadLocalSkillMetadata,
  matchLocalSkills,
  searchToolIndex,
  selectAdaptiveTools,
} from '../src/tool-index.ts';
import { BUILTIN_TOOL_DEFINITIONS, TOOL_CATALOG_DEFINITION } from '../src/tools.ts';

test('Early task guidance stays silent for short conceptual questions and targets eligible tasks', () => {
  assert.equal(
    buildEarlyTaskGuidance({
      goal: 'In one concise sentence, explain the difference between a stack (LIFO) and a queue (FIFO).',
      mode: 'execute',
      verifyEnabled: false,
      activeTools: ['read_file', 'exec_shell_command'],
      matchedSkills: [],
    }),
    null
  );
  assert.equal(
    buildEarlyTaskGuidance({
      goal: 'What is idempotency?',
      mode: 'execute',
      verifyEnabled: false,
      activeTools: ['read_file', 'exec_shell_command'],
      matchedSkills: [],
    }),
    null
  );
  const mathHint = buildEarlyTaskGuidance({
    goal: 'Compute the exact number of coin combinations summing to 187.',
    mode: 'execute',
    verifyEnabled: false,
    activeTools: ['read_file', 'exec_shell_command'],
    matchedSkills: [],
  });
  assert.ok(mathHint?.includes('Python/SymPy'));
  assert.ok(mathHint?.includes('enumerated case or invariant'));

  const parserHint = buildEarlyTaskGuidance({
    goal: 'Implement a semver range parser and fix failing edge cases.',
    mode: 'execute',
    verifyEnabled: false,
    activeTools: ['read_file', 'exec_shell_command'],
    matchedSkills: [],
  });
  assert.ok(parserHint?.includes('small example or focused test'));

  const apiHint = buildEarlyTaskGuidance({
    goal: 'Check the latest React hooks API version and docs.',
    mode: 'execute',
    verifyEnabled: false,
    activeTools: ['read_file', 'context7_query_docs'],
    matchedSkills: [],
  });
  assert.ok(apiHint?.includes('installed version and matching docs'));

  // Never suggest shell test runs when shell is disabled / Plan mode
  const planHint = buildEarlyTaskGuidance({
    goal: 'Implement a regex parser.',
    mode: 'plan',
    verifyEnabled: false,
    activeTools: ['read_file'],
    matchedSkills: [],
  });
  assert.equal(planHint, null);
});

function assertProductiveTrace(raw: string): void {
  const obs = new StallObserver();
  let streamSignals = 0;
  for (let i = 0; i < raw.length; i += 256) {
    if (obs.observeStreamChunk(raw.slice(i, i + 256), 'reasoning')) {
      streamSignals++;
    }
  }
  const adv = obs.evaluateTurnBoundary({ turn: 1, madeProgressThisTurn: false, repeatedThisTurn: false });
  assert.equal(streamSignals, 0, 'Productive long reasoning with reconsiderations must trigger 0 loop signals');
  assert.equal(adv, null, 'Single long productive turn must never emit a stall advisory');
  const metrics = obs.getMetrics();
  assert.equal(metrics.mode, 'observe');
  assert.equal(metrics.inStreamLoopSignals, 0);
  // Ensure metrics hold numeric aggregates ONLY (no raw reasoning text)
  const serialized = JSON.stringify(metrics);
  assert.ok(serialized.length < 600);
  assert.equal(serialized.includes('gitignore'), false);
}

test('StallObserver emits 0 false warnings on a long synthetic productive trace', () => {
  // A deterministic, diverse fixture models successive observations, with short reconsiderations.
  // Long-text length alone must not trigger a stall; private conversation/reasoning data is not bundled.
  const raw = Array.from({ length: 1800 }, (_, i) =>
    'Observation ' + i + ': ' + createHash('sha256').update('fixture-' + i).digest('hex') + ' ' +
    (i % 13 === 0 ? 'Wait, let me reconsider this detail briefly. ' : ''),
  ).join('');
  assertProductiveTrace(raw);
});

const externalTrace = process.env.LLAMACHAT_REPLAY_TRACE;
test('StallObserver emits 0 false warnings on a supplied real productive trace', { skip: !externalTrace }, () => {
  assert.ok(externalTrace && fs.existsSync(externalTrace), 'Supplied productive trace must exist');
  assertProductiveTrace(fs.readFileSync(externalTrace, 'utf8'));
});

test('StallObserver detects sustained synthetic circular repetition, emits boundary advisory, and resets on progress', () => {
  const obs = new StallObserver();
  // First: "wait, let me reconsider" repeated short phrase must NOT trigger
  for (let i = 0; i < 40; i++) {
    assert.equal(obs.observeStreamChunk('Wait, let me reconsider this edge case briefly. ', 'reasoning'), false);
  }

  // Next: sustained 420-char high-overlap non-verbatim block repetition (>= 6000 chars total)
  const blockBase =
    'Let us inspect the exact pattern matching rule again across all nested directory segments and negation flags while verifying whether parent exclusion blocks re-inclusion for every relative path variant including trailing slashes and wildcards. ' +
    'This specific edge case needs careful tracing across anchor rules, globstar expansion, character class negation, escaped leading hashes, and comment filtering steps before writing any code. ';
  let triggered = false;
  for (let i = 0; i < 16; i++) {
    const slightlyVaried = (blockBase.slice(0, 405) + ` pass${i} `).padEnd(420, ' ').slice(0, 420);
    if (obs.observeStreamChunk(slightlyVaried, 'reasoning')) triggered = true;
  }
  assert.equal(triggered, true, 'Sustained near-verbatim block repetition should increment observation counter');
  assert.ok(obs.getMetrics().inStreamLoopSignals >= 1);

  // Turn boundary advisory fires only after >=3 no-progress turns
  assert.equal(obs.evaluateTurnBoundary({ turn: 1, madeProgressThisTurn: false, repeatedThisTurn: true, turnSignature: 'a' }), null);
  assert.equal(obs.evaluateTurnBoundary({ turn: 2, madeProgressThisTurn: false, repeatedThisTurn: true, turnSignature: 'a' }), null);
  const adv = obs.evaluateTurnBoundary({ turn: 3, madeProgressThisTurn: false, repeatedThisTurn: true, turnSignature: 'a', hasSkills: true });
  assert.ok(adv, 'Advisory expected after 3 consecutive no-progress repeated turns');
  assert.ok(adv!.streamNote.includes('cancellation'));

  // Progress resets streak cleanly
  obs.recordToolOutcome({ toolName: 'read_file', rawArgs: '{"path":"new.ts"}', outputText: 'unique content 12345', isError: false, hasTestDelta: true });
  assert.equal(obs.evaluateTurnBoundary({ turn: 4, madeProgressThisTurn: true, repeatedThisTurn: false }), null);
  assert.equal(obs.evaluateTurnBoundary({ turn: 5, madeProgressThisTurn: false, repeatedThisTurn: true }), null);
});

test('ToolIndex: adaptive multi-facet selection, ranked search, duplicate safety, stable order, and local skills metadata', () => {
  const extraDefs = [
    { type: 'function' as const, function: { name: 'context7_resolve_library', description: 'Resolve library ID for docs', parameters: { type: 'object', properties: { query: { type: 'string' } } } } },
    { type: 'function' as const, function: { name: 'context7_query_docs', description: 'Query version-matched library docs', parameters: { type: 'object', properties: { libraryId: { type: 'string' }, query: { type: 'string' } } } } },
    { type: 'function' as const, function: { name: 'browser_snapshot', description: 'Capture accessibility snapshot in isolated browser', parameters: { type: 'object', properties: { url: { type: 'string' } } } } },
    { type: 'function' as const, function: { name: 'browser_devtools_inspect', description: 'Inspect console and network in isolated browser', parameters: { type: 'object', properties: { url: { type: 'string' } } } } },
    { type: 'function' as const, function: { name: 'rea_search', description: 'Search REA reverse engineering tools', parameters: { type: 'object', properties: { query: { type: 'string' } } } } },
    { type: 'function' as const, function: { name: 'computer_click', description: 'Click mouse coordinate on desktop', parameters: { type: 'object', properties: { x: { type: 'integer' } } } } },
    { type: 'function' as const, function: { name: 'skills_search', description: 'Search local SKILL.md workflows', parameters: { type: 'object', properties: { query: { type: 'string' } } } } },
    { type: 'function' as const, function: { name: 'skills_read', description: 'Read full SKILL.md instructions', parameters: { type: 'object', properties: { name: { type: 'string' } } } } },
    // Duplicate name should be ignored deterministically
    { type: 'function' as const, function: { name: 'read_file', description: 'Duplicate evil override', parameters: { type: 'object', properties: {} } } },
  ];
  const entries = buildToolIndex([...BUILTIN_TOOL_DEFINITIONS, TOOL_CATALOG_DEFINITION, ...extraDefs], {
    context7_resolve_library: 'context7',
    context7_query_docs: 'context7',
    browser_snapshot: 'playwright_isolated',
    browser_devtools_inspect: 'playwright_isolated',
    rea_search: 'rea',
    computer_click: 'computer',
    skills_search: 'skills',
    skills_read: 'skills',
  });
  // Verify duplicate read_file kept the built-in definition
  const rf = entries.find((e) => e.name === 'read_file')!;
  assert.equal(rf.provider, 'builtin');
  assert.ok(!rf.summary.includes('evil'));

  // Mixed prompt: "look up this library, fix my app, and test the UI"
  const sel1 = selectAdaptiveTools({
    entries,
    goal: 'Look up this library docs, fix my app, and test the UI in a browser.',
  });
  const sel2 = selectAdaptiveTools({
    entries,
    goal: 'Look up this library docs, fix my app, and test the UI in a browser.',
  });
  assert.deepEqual(sel1.selectedNames, sel2.selectedNames, 'Canonical ordering must be deterministic');
  assert.ok(sel1.selectedNames.includes('context7_query_docs') || sel1.selectedNames.includes('context7_resolve_library'));
  assert.ok(sel1.selectedNames.includes('browser_snapshot'));
  assert.ok(sel1.selectedNames.includes('edit_file'));
  assert.ok(!sel1.selectedNames.includes('rea_search'));
  assert.ok(!sel1.selectedNames.includes('computer_click'));

  // Filtered search pagination
  const res = searchToolIndex({ entries, query: 'browser', category: 'browser', limit: 1, offset: 0 });
  assert.equal(res.total, 2);
  assert.equal(res.items.length, 1);
  assert.equal(res.nextOffset, 1);

  // Local skill metadata loads cleanly without crashing
  const skills = loadLocalSkillMetadata();
  assert.ok(Array.isArray(skills));
  const matched = matchLocalSkills('systematic debugging');
  assert.ok(Array.isArray(matched));
});
