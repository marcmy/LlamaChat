import { ReasoningOutcome } from '#lib/enums/index.ts';
import { AgenticSectionType } from '#lib/enums/index.ts';
import type { AgentRunActivity, AgentRunDetail } from '#lib/services/agent-service.client.ts';
import type { DatabaseMessage } from '#lib/types/database.js';
import { deriveAgenticSections, markRunningCalls } from '#lib/utils/agentic.ts';
import {
	describeActivity,
	isManagedNote,
	MANAGED_NOTES,
	managedCommand,
	managedReplyState,
	mergeReplySteps,
	pauseNote,
	pauseUpdates,
	replyStep,
	replySteps,
	runContextUsage,
	stepsAfterReading
} from '#lib/utils/managed-reply.ts';
import { describe, expect, it } from 'vitest';

const RUN = 'run_1';
const THOUGHT = { content: '', reasoning_content: 'hmm', role: 'assistant' };

function activity(overrides: Partial<AgentRunActivity>): AgentRunActivity {
	return {
		context: null,
		idleMs: 0,
		notice: null,
		prompt: null,
		runId: RUN,
		stage: 'reasoning',
		stageMs: 0,
		toolName: null,
		turn: 1,
		turnSeq: 1,
		...overrides
	};
}

function reply(
	status: string,
	{
		messages = [THOUGHT] as object[],
		...state
	}: Record<string, unknown> & { messages?: object[] } = {}
) {
	return managedReplyState(RUN, {
		activity: null,
		detail: {
			run: { currentAction: null, id: RUN, messages, status }
		} as unknown as AgentRunDetail,
		disconnected: false,
		livePhase: null,
		liveReasoning: '',
		liveText: '',
		runId: RUN,
		...state
	});
}

describe('the state of a managed reply', () => {
	it('is reasoning while the run thinks', () => {
		expect(reply('running', { activity: activity({}) })).toMatchObject({
			isStreaming: true,
			reasoning: ReasoningOutcome.ACTIVE
		});
	});

	it.each(['preparing_tool', 'executing_tool', 'waiting_approval', 'processing_prompt'] as const)(
		'is not cancelled in stage %s',
		(stage) => {
			const state = reply('running', { activity: activity({ stage, toolName: 'computer_click' }) });

			expect(state.reasoning).toBe(ReasoningOutcome.COMPLETED);
			expect(state.isStreaming).toBe(false);
			expect(state.statusText).not.toBe('');
		}
	);

	it('works with a service that reports no activity', () => {
		expect(reply('running', { livePhase: 'inferring', liveReasoning: 'hm' }).reasoning).toBe(
			ReasoningOutcome.ACTIVE
		);
		expect(reply('running', { livePhase: 'tool', liveReasoning: 'hm' }).reasoning).toBe(
			ReasoningOutcome.COMPLETED
		);
	});

	it.each([
		['completed', ReasoningOutcome.COMPLETED],
		['cancelled', ReasoningOutcome.CANCELLED],
		['failed', ReasoningOutcome.FAILED],
		['interrupted', ReasoningOutcome.INTERRUPTED],
		['paused', ReasoningOutcome.INTERRUPTED]
	])('ends a thought nothing followed as the run did: %s', (status, outcome) => {
		expect(reply(status).reasoning).toBe(outcome);
	});

	it('leaves a thought its tool call followed completed when the run is cancelled later', () => {
		const messages = [
			{ ...THOUGHT, tool_calls: [{}] },
			{ content: 'ok', role: 'tool' }
		];

		expect(reply('cancelled', { messages }).reasoning).toBe(ReasoningOutcome.COMPLETED);
	});

	it('claims nothing about a run it has not read', () => {
		expect(managedReplyState(RUN, null)).toMatchObject({
			isLive: false,
			reasoning: ReasoningOutcome.COMPLETED,
			statusText: null
		});
	});

	it('says it is reconnecting instead of streaming', () => {
		const state = reply('running', { activity: activity({}), disconnected: true });

		expect(state.isStreaming).toBe(false);
		expect(state.statusText).toMatch(/Reconnecting/);
	});
});

describe('what a run is doing', () => {
	it('counts only the part of the prompt that is not cached', () => {
		expect(
			describeActivity(
				activity({
					prompt: { cached: 500, processed: 750, total: 1000 },
					stage: 'processing_prompt'
				})
			)
		).toBe('Reading the context (50%)');
	});
});

describe('the context of a run', () => {
	it('is unknown, not empty, before the first request reports', () => {
		const detail = { run: { id: RUN, timings: { cache_n: 0, prompt_n: 0 } } };

		expect(runContextUsage(RUN, { activity: null, detail: detail as never })).toBeUndefined();
	});

	it("is never another run's", () => {
		const context = { cache_n: 1, predicted_n: 1, prompt_n: 1 };

		expect(
			runContextUsage('run_2', { activity: activity({ context }), detail: null })
		).toBeUndefined();
	});
});

describe('the steps of a managed reply', () => {
	const steps = (...names: string[]) => names.map((name) => replyStep(`think ${name}`, name)!);

	it('leaves out a step that only called a tool', () => {
		expect(replyStep('', ' ')).toBeNull();
		expect(replyStep('hm', null)).toEqual({ reasoning: 'hm' });
	});

	it('adds what the run has written since', () => {
		expect(mergeReplySteps(steps('a'), steps('a', 'b'))).toEqual(steps('a', 'b'));
		expect(mergeReplySteps([], steps('a'))).toEqual(steps('a'));
	});

	it('keeps the steps a run compacted away', () => {
		expect(mergeReplySteps(steps('a', 'b', 'c'), steps('c', 'd'))).toEqual(
			steps('a', 'b', 'c', 'd')
		);
		expect(mergeReplySteps(steps('a', 'b'), steps('c'))).toEqual(steps('a', 'b', 'c'));
		expect(mergeReplySteps(steps('a', 'b'), [])).toEqual(steps('a', 'b'));
	});

	it('drops the steps that were taken back', () => {
		expect(mergeReplySteps(steps('a', 'b', 'c'), steps('a'))).toEqual(steps('a'));
	});

	it('shows them above the step being written', () => {
		const message = {
			agentSteps: steps('a'),
			content: '',
			reasoningContent: 'think b'
		} as DatabaseMessage;

		expect(
			deriveAgenticSections(message, [], [], true).map(({ content, type }) => [type, content])
		).toEqual([
			[AgenticSectionType.REASONING, 'think a'],
			[AgenticSectionType.TEXT, 'a'],
			[AgenticSectionType.REASONING_PENDING, 'think b']
		]);
	});

	const call = (id: string, name: string, args: object) => ({
		function: { arguments: JSON.stringify(args), name },
		id,
		type: 'function'
	});
	const run = (...messages: object[]) => replySteps(messages).filter((step) => step !== null);

	it('has the calls of a step with their results', () => {
		const steps = run(
			{ content: 'look', role: 'assistant', tool_calls: [call('1', 'read_file', { path: 'a' })] },
			{ content: 'inside', role: 'tool', tool_call_id: '1' },
			{ content: null, role: 'assistant', tool_calls: [call('2', 'read_file', { path: 'b' })] }
		);

		expect(steps).toEqual([
			{
				calls: [{ args: '{"path":"a"}', id: '1', name: 'read_file', result: 'inside' }],
				text: 'look'
			},
			{ calls: [{ args: '{"path":"b"}', id: '2', name: 'read_file' }] }
		]);
	});

	it('leaves out typed text, pictures and most of what is long', () => {
		const [{ calls }] = run(
			{
				role: 'assistant',
				tool_calls: [
					call('1', 'computer_type_text', { expected_hwnd: 5, text: 'my words' }),
					call('2', 'computer_element_action', {
						action: 'set_value',
						ref: 'e1',
						value: 'my words'
					}),
					call('3', 'computer_element_action', { action: 'choose', ref: 'e2', value: 'Large' }),
					call('4', 'computer_screenshot', {}),
					call('5', 'some_tool', { password: 'hunter22', text: 'x'.repeat(9000) })
				]
			},
			{ content: 'typed "my words"', role: 'tool', tool_call_id: '1' },
			{
				content: [
					{ text: 'seen', type: 'text' },
					{ image_url: { url: 'data:image/png;base64,AAAA' }, type: 'image_url' }
				],
				role: 'tool',
				tool_call_id: '4'
			}
		);
		const text = JSON.stringify(calls);

		expect(text).not.toMatch(/my words|hunter22|AAAA/);
		expect(calls?.[2].args).toContain('Large');
		expect(calls?.[3].result).toBe('seen\n(1 picture, not shown)');
		expect(calls?.[4].args.length).toBeLessThan(3100);
	});

	it('adds a result when it comes and keeps it when the run drops it', () => {
		const step = (result?: string) => [
			{ calls: [{ args: '{}', id: '1', name: 't', ...(result ? { result } : {}) }] }
		];

		expect(mergeReplySteps(step(), step('done'))).toEqual(step('done'));

		const known = step('done');

		expect(mergeReplySteps(known, step('[Pruned]'))).toBe(known);
	});

	it('adds the calls to a reply that was saved without them', () => {
		const calls = [{ args: '{}', id: '1', name: 't', result: 'r' }];
		const current = [{ calls, text: 'a' }, { calls }, { text: 'b' }];

		expect(mergeReplySteps([{ text: 'a' }, { text: 'b' }], current)).toEqual(current);
	});

	it('shows the calls after what the step said, the last ones too', () => {
		const calls = [{ args: '{}', id: '1', name: 't', result: 'r' }];
		const message = {
			agentCalls: [{ args: '{}', id: '2', name: 'u' }],
			agentSteps: [{ calls, text: 'a' }],
			content: 'b'
		} as DatabaseMessage;
		const sections = deriveAgenticSections(message, [], [], false);

		expect(sections.map(({ content, toolName, type }) => [type, toolName ?? content])).toEqual([
			[AgenticSectionType.TEXT, 'a'],
			[AgenticSectionType.TOOL_CALL, 't'],
			[AgenticSectionType.TEXT, 'b'],
			[AgenticSectionType.TOOL_CALL, 'u']
		]);
		expect(markRunningCalls(sections).map(({ type }) => type)).toEqual([
			AgenticSectionType.TEXT,
			AgenticSectionType.TOOL_CALL,
			AgenticSectionType.TEXT,
			AgenticSectionType.TOOL_CALL_PENDING
		]);
	});
});

describe('a message sent to a run at work', () => {
	it('is a command only when it says nothing else', () => {
		for (const text of ['pause', 'Pause!', ' please pause ', 'pause when possible'])
			expect(managedCommand(text), text).toBe('pause');

		for (const text of ['pause now', 'Pause now!', 'please pause right now', 'pause now please'])
			expect(managedCommand(text), text).toBe('pause_now');

		for (const text of ['resume', 'Continue', 'carry on', 'unpause please'])
			expect(managedCommand(text), text).toBe('resume');

		for (const text of [
			'',
			'pause the video at 0:30',
			'add a pause button',
			'continue with the tests',
			'do not pause',
			'pause now and then',
			'why did you pause?'
		])
			expect(managedCommand(text), text).toBeNull();
	});

	it('says how far a pause has got', () => {
		const note = (status: string, pausing?: boolean) =>
			pauseNote({ pausing, run: { status } as never });

		expect(note('running', true)).toBe(MANAGED_NOTES.pausing);
		expect(note('paused', false)).toBe(MANAGED_NOTES.paused);
		expect(note('completed', false)).toBe(MANAGED_NOTES.endedFirst);
		expect(note('running', false)).toBe(MANAGED_NOTES.carriedOn);
		expect(isManagedNote(MANAGED_NOTES.pausing)).toBe(true);
	});

	it('makes way for the steps after a pause, however the run goes on', () => {
		const at = (status: string, content: string, key: string, total: number, isLast = true) =>
			pauseUpdates(
				{ pausing: status === 'pausing', run: { id: RUN, status: status === 'pausing' ? 'running' : status } } as never,
				{ agentStepKey: `${RUN}:${key}`, content },
				total,
				isLast
			);
		const { carriedOn, endedAtPause, endedFirst, paused, pausing } = MANAGED_NOTES;

		expect(at('pausing', pausing, 'pause', 3)).toBeNull();
		expect(at('paused', pausing, 'pause', 4)).toEqual({ agentStepKey: `${RUN}:pause:4`, content: paused });
		expect(at('paused', paused, 'pause:4', 4)).toBeNull();
		// a button, an approval or a restart: only the run itself tells
		expect(at('running', paused, 'pause:4', 4)).toEqual({ agentStepsFrom: 4, content: '' });
		expect(at('waiting_approval', paused, 'pause:4', 6)).toEqual({ agentStepsFrom: 4, content: '' });
		expect(at('completed', paused, 'pause:4', 6)).toEqual({ agentStepsFrom: 4, content: '' });
		// of an older version, which did not keep the number, or taken back before it paused
		expect(at('running', paused, 'pause', 9)).toEqual({ agentStepsFrom: 9, content: '' });
		expect(at('running', pausing, 'pause', 5)).toEqual({ agentStepsFrom: 5, content: '' });
		// another message was sent since: the steps stand below that one
		expect(at('running', paused, 'pause:4', 4, false)).toEqual({ content: carriedOn });
		expect(at('cancelled', paused, 'pause:4', 4)).toEqual({ content: endedAtPause });
		expect(at('completed', pausing, 'pause', 4)).toEqual({ content: endedFirst });
		expect(at('running', carriedOn, 'pause', 4)).toBeNull();
	});

	it('has a note below it, the one of older versions included', () => {
		expect(isManagedNote('[Queued as steering instruction on active run run_1a-2b]')).toBe(true);
		expect(isManagedNote(MANAGED_NOTES.queued)).toBe(true);
		expect(isManagedNote('All done.')).toBe(false);
		expect(isManagedNote('[Queued as steering instruction on active run x] and more')).toBe(false);
	});

	const step = (text: string) => ({ content: text, role: 'assistant' });
	const sent = (text: string) => ({ content: `[Steering:next_turn] ${text}`, role: 'user' });
	const item = (content: string) => ({ content, kind: 'next_turn' });

	it('is followed by the steps the run took after reading it', () => {
		const messages = [step('a'), step('b'), sent('one'), step('c'), sent('two'), step('d')];

		expect(stepsAfterReading(messages, [item('one'), item('two')], 4)).toEqual([2, 3]);
		// steps known from before a compaction count as well
		expect(stepsAfterReading(messages, [item('one'), item('two')], 10)).toEqual([8, 9]);
	});

	it('is told from another with the same words by its order', () => {
		const messages = [sent('go'), step('a'), sent('go'), step('b')];

		expect(stepsAfterReading(messages, [item('go'), item('go')], 2)).toEqual([0, 1]);
	});

	it('begins with the next step when a compaction took it away, never after a later one', () => {
		expect(stepsAfterReading([step('a')], [item('gone')], 5)).toEqual([5]);
		expect(stepsAfterReading([sent('two'), step('a')], [item('gone'), item('two')], 5)).toEqual([
			4, 4
		]);
	});

	it('is found when it came with a picture', () => {
		const messages = [
			{ content: [{ text: '[Steering:next_turn] look', type: 'text' }], role: 'user' },
			step('a')
		];

		expect(stepsAfterReading(messages, [item('look')], 3)).toEqual([2]);
	});
});
