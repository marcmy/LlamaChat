// Questions with choices, read from the saved messages alone, and suggestions read from an answer.

import { BuiltInTool, MessageRole, MessageType } from '#lib/enums/index.ts';
import { followUpsStore } from '#lib/stores/chat/follow-ups.svelte.ts';
import type { DatabaseMessage } from '#lib/types/index.ts';
import {
	answerResult,
	callsWithoutResult,
	openQuestionOf,
	readQuestions,
	resultsForOpenCalls,
	shownAnswer
} from '#lib/utils/ask-user.ts';
import { parseFollowUps } from '#lib/utils/follow-ups.ts';
import { describe, expect, it, vi } from 'vitest';

const ARGS = JSON.stringify({
	questions: [
		{
			options: [
				{ description: 'One file', label: 'SQLite', recommended: true },
				'Postgres',
				'SQLite'
			],
			question: 'Which database?'
		},
		{ multi_select: true, options: [], question: 'Which pages?' }
	]
});

function message(overrides: Partial<DatabaseMessage>): DatabaseMessage {
	return {
		children: [],
		content: '',
		convId: 'c',
		id: 'm',
		parent: null,
		role: MessageRole.ASSISTANT,
		timestamp: 0,
		type: MessageType.TEXT,
		...overrides
	};
}

const asks = (args = ARGS, ...others: string[]) =>
	message({
		id: 'asks',
		toolCalls: JSON.stringify([
			...others.map((name) => ({ function: { arguments: '{}', name }, id: name })),
			{ function: { arguments: args, name: BuiltInTool.BROWSER_ASK_USER }, id: 'q' }
		])
	});
const result = (toolCallId: string) =>
	message({ id: toolCallId, role: MessageRole.TOOL, toolCallId });

describe('questions with choices', () => {
	it('reads what the model wrote, each option once', () => {
		const [first, second] = readQuestions(ARGS);

		expect(first.options).toEqual([
			{ description: 'One file', label: 'SQLite', recommended: true },
			{ label: 'Postgres' }
		]);
		expect([first.id, second.id, second.multiSelect]).toEqual(['q_1', 'q_2', true]);
		expect(readQuestions('{"questions":[{"question":"Whi')).toEqual([]);
		expect(readQuestions('{"questions":"x"}')).toEqual([]);
	});

	it('is open only at the end of a branch, until it has its result', () => {
		const user = message({ role: MessageRole.USER });

		expect(openQuestionOf([user, asks()])).toMatchObject({ messageId: 'asks', toolCallId: 'q' });
		expect(openQuestionOf([asks(), result('q')])).toBeNull();
		expect(openQuestionOf([asks(), user])).toBeNull();
		expect(openQuestionOf([asks(ARGS, 'read_file'), result('read_file')])?.toolCallId).toBe('q');
		expect(openQuestionOf([])).toBeNull();
		expect(openQuestionOf([{ ...asks(), agentRunId: 'run' }])).toBeNull();
	});

	it('can be answered in words when it cannot be read', () => {
		expect(openQuestionOf([asks('{"questions":[{"que')])?.questions).toMatchObject([
			{ allowFreeText: true, options: [] }
		]);
	});

	it('gives every call of the reply a result', () => {
		const calls = callsWithoutResult(asks(ARGS, 'read_file'), []);
		const results = resultsForOpenCalls(calls, 'q', 'answer');

		expect(results.map((r) => r.toolCallId)).toEqual(['read_file', 'q']);
		expect(results[0].content).toContain('Not run');
		expect(results[1].content).toBe('answer');
	});

	it('writes the answers with their questions, and reads them back for the chat', () => {
		const written = answerResult(readQuestions(ARGS), [
			{ freeText: 'but small', questionId: 'q_1', selected: ['SQLite'] }
		]);

		expect(JSON.parse(written)).toEqual({
			answers: [
				{ freeText: 'but small', question: 'Which database?', selected: ['SQLite'] },
				{ question: 'Which pages?', skipped: true }
			]
		});
		expect(shownAnswer(written, 0)).toBe('SQLite, but small');
		expect(shownAnswer(written, 1)).toBe('Skipped');
		expect(shownAnswer(undefined, 0)).toBeNull();
		expect(shownAnswer('The user wrote a message', 0)).toBeNull();
	});
});

describe('follow-up suggestions', () => {
	const GO_ON = { isRecommended: false, text: 'Go on' };
	const texts = (answer: string) => parseFollowUps(answer).map((item) => item.text);

	it('takes up to four lines without what is around them', () => {
		expect(
			texts(
				'Here are some ideas:\n1. "Show me the code"\n- Why?\n\n* Why?\n• Test it\nMore\nAnd more'
			)
		).toEqual(['Show me the code', 'Why?', 'Test it', 'More']);
		expect(parseFollowUps('<tool_call>\n```\n{"a":1}')).toEqual([]);
		expect(parseFollowUps('x'.repeat(400))).toEqual([]);
		expect(texts('2 more like this')).toEqual(['2 more like this']);
	});

	it('marks the recommended one, and suggests nothing when the model says so', () => {
		expect(
			parseFollowUps('"Commit it" (recommended)\nShow the diff\nPush it (Recommended).')
		).toEqual([
			{ isRecommended: true, text: 'Commit it' },
			{ isRecommended: false, text: 'Show the diff' },
			{ isRecommended: false, text: 'Push it' }
		]);
		expect(texts('none')).toEqual([]);
		expect(texts('None.')).toEqual([]);
		expect(texts('None of these, start over')).toEqual(['None of these, start over']);
	});

	it('shows them only after the message they follow, and not once a message was sent', async () => {
		await followUpsStore.suggest('c', 'm1', async () => [GO_ON]);
		expect(followUpsStore.of('c', 'm1')).toEqual([GO_ON]);
		expect(followUpsStore.of('c', 'm2')).toEqual([]);
		followUpsStore.dismiss('c');
		expect(followUpsStore.of('c', 'm1')).toEqual([]);

		let signal: AbortSignal | undefined;

		const late = followUpsStore.suggest('c', 'm2', (s) => {
			signal = s;

			return new Promise((resolve) => setTimeout(() => resolve([GO_ON]), 5));
		});

		followUpsStore.cancel();
		await late;
		expect(signal?.aborted).toBe(true);
		expect(followUpsStore.of('c', 'm2')).toEqual([]);
	});

	it('shows nothing when the request fails', async () => {
		const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});

		await followUpsStore.suggest('c', 'm3', async () => {
			throw new Error('down');
		});
		expect(followUpsStore.of('c', 'm3')).toEqual([]);
		warn.mockRestore();
	});
});
