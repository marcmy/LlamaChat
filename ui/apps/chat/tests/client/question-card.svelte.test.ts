// The card a question is answered with, and what the reply shows of it before and after.

import ChatMessageAgentTrace from '#lib/components/app/chat/ChatMessages/ChatMessageAgentTrace.svelte';
import ChatQuestionCard from '#lib/components/app/chat/ChatQuestionCard.svelte';
import { BuiltInTool, MessageRole, MessageType } from '#lib/enums/index.ts';
import type { AgentClarificationQuestion } from '#lib/services/agent-service.client.ts';
import type { DatabaseMessage } from '#lib/types/index.ts';
import { answerResult, readQuestions } from '#lib/utils/ask-user.ts';
import { describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const question = (over: Partial<AgentClarificationQuestion> = {}): AgentClarificationQuestion => ({
	allowFreeText: true,
	allowSkip: true,
	id: 'q_1',
	multiSelect: false,
	options: [{ description: 'One file', label: 'SQLite', recommended: true }, { label: 'Postgres' }],
	question: 'Which database?',
	...over
});

describe('question card', () => {
	it('takes one click for one question, and only one', async () => {
		let finish = () => {};

		const onAnswer = vi.fn(() => new Promise<void>((resolve) => (finish = resolve)));

		await render(ChatQuestionCard, { onAnswer, questions: [question()] });
		await expect.element(page.getByText('Recommended')).toBeVisible();
		await expect.element(page.getByText('One file')).toBeVisible();
		await page.getByRole('button', { name: /SQLite/ }).click();
		await expect.element(page.getByRole('button', { name: /Postgres/ })).toBeDisabled();
		await expect.element(page.getByRole('button', { name: 'Skip' })).toBeDisabled();
		expect(onAnswer.mock.calls).toEqual([[[{ questionId: 'q_1', selected: ['SQLite'] }]]]);
		finish();
		await expect.element(page.getByRole('button', { name: /Postgres/ })).toBeEnabled();
	});

	it('takes an answer in words, and a skip', async () => {
		const onAnswer = vi.fn();

		await render(ChatQuestionCard, { onAnswer, questions: [question()] });
		await expect.element(page.getByRole('button', { name: 'Send answer' })).toBeDisabled();
		await page.getByRole('textbox').fill('DuckDB');
		await page.getByRole('button', { name: 'Send answer' }).click();
		await page.getByRole('button', { name: 'Skip' }).click();
		expect(onAnswer.mock.calls).toEqual([
			[[{ freeText: 'DuckDB', questionId: 'q_1' }]],
			[[{ questionId: 'q_1', skipped: true }]]
		]);
	});

	it('collects several picks and questions before it sends', async () => {
		const onAnswer = vi.fn();
		const questions = [
			question({ multiSelect: true }),
			question({ allowSkip: false, id: 'q_2', options: [{ label: 'Now' }, { label: 'Later' }], question: 'When?' })
		];

		await render(ChatQuestionCard, { onAnswer, questions });
		await page.getByRole('button', { name: /SQLite/ }).click();
		await page.getByRole('button', { name: /Postgres/ }).click();
		await expect.element(page.getByRole('button', { name: 'Send answer' })).toBeDisabled();
		await expect.element(page.getByRole('button', { name: 'Skip' })).not.toBeInTheDocument();
		await page.getByRole('button', { name: 'Now' }).click();
		await page.getByRole('button', { name: 'Later' }).click();
		await page.getByRole('button', { name: 'Send answer' }).click();
		expect(onAnswer.mock.calls).toEqual([
			[
				[
					{ questionId: 'q_1', selected: ['SQLite', 'Postgres'] },
					{ questionId: 'q_2', selected: ['Later'] }
				]
			]
		]);
	});
});

describe('a question in a reply', () => {
	const args = JSON.stringify({ questions: [{ options: ['SQLite', 'Postgres'], question: 'Which database?' }] });
	const base = { children: [], convId: 'c', parent: null, timestamp: 0, type: MessageType.TEXT };
	const reply: DatabaseMessage = {
		...base,
		content: '',
		id: 'a',
		role: MessageRole.ASSISTANT,
		toolCalls: JSON.stringify([
			{ function: { arguments: '{"path":"a"}', name: 'read_file' }, id: 'r1' },
			{ function: { arguments: '{"path":"b"}', name: 'read_file' }, id: 'r2' },
			{ function: { arguments: args, name: BuiltInTool.BROWSER_ASK_USER }, id: 'q' }
		])
	};

	it('has the card while it is open at the end of the chat, and not while it is written', async () => {
		const { container, rerender } = await render(ChatMessageAgentTrace, {
			isLastAssistantMessage: true,
			message: reply
		});

		expect(container.querySelectorAll('[data-slot="question-card"]')).toHaveLength(1);
		expect(container.querySelector('[data-slot="asked-question"]')).toBeNull();
		await rerender({ isLastAssistantMessage: false, message: reply });
		expect(container.querySelector('[data-slot="question-card"]')).toBeNull();
	});

	it('shows the question and the answer afterwards, outside the folded calls', async () => {
		const answered: DatabaseMessage = {
			...base,
			content: answerResult(readQuestions(args), [{ questionId: 'q_1', selected: ['Postgres'] }]),
			id: 't',
			role: MessageRole.TOOL,
			toolCallId: 'q'
		};
		const { container } = await render(ChatMessageAgentTrace, {
			isLastAssistantMessage: true,
			message: reply,
			toolMessages: [answered]
		});

		expect(container.querySelector('[data-slot="question-card"]')).toBeNull();
		expect(container.querySelector('[data-slot="asked-question"]')?.textContent).toMatch(
			/Which database\?\s*Postgres/
		);
		expect(container.textContent).toContain('Read 2 files');
	});
});
