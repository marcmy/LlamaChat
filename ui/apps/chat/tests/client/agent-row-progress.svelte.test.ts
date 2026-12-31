// A run can take many steps without a word between them. They share one folded row, which has to
// say how far it is while the run waits for the model: with the status alone it looked stuck.

import ChatMessageAgentTrace from '#lib/components/app/chat/ChatMessages/ChatMessageAgentTrace.svelte';
import { MessageRole, MessageType } from '#lib/enums/index.ts';
import type { DatabaseMessage } from '#lib/types/index.ts';
import { describe, expect, it } from 'vitest';
import { render } from 'vitest-browser-svelte';

const STATUS = 'Reading the context (8%)';

function reply(done: number, isLastRunning = false): DatabaseMessage {
	const calls = Array.from({ length: done + (isLastRunning ? 1 : 0) }, (_, i) => ({
		args: `{"command":"echo ${i}"}`,
		id: `c${i}`,
		name: 'exec_shell_command',
		...(i < done ? { result: 'ok' } : {})
	}));

	return {
		agentRunId: 'run-1',
		agentSteps: calls.map((call) => ({ calls: [call] })),
		children: [],
		content: '',
		convId: 'conv-1',
		id: 'assistant-1',
		parent: null,
		role: MessageRole.ASSISTANT,
		timestamp: 0,
		type: MessageType.TEXT
	};
}

async function rowText(message: DatabaseMessage, statusText: string | null): Promise<string> {
	const { container } = await render(ChatMessageAgentTrace, {
		isLastAssistantMessage: false,
		message,
		statusText
	});

	return container.textContent ?? '';
}

describe('the folded row of a run at work', () => {
	it('counts the finished calls beside the status', async () => {
		expect(await rowText(reply(4), STATUS)).toContain(`Ran 4 commands · ${STATUS}`);
		expect(await rowText(reply(9), STATUS)).toContain(`Ran 9 commands · ${STATUS}`);
	});

	it('does not count the call that still runs', async () => {
		expect(await rowText(reply(4, true), 'Running: exec_shell_command')).toContain('Ran 4 commands · ');
	});

	it('is only the count once the run has ended', async () => {
		const text = await rowText(reply(4), null);

		expect(text).toContain('Ran 4 commands');
		expect(text).not.toContain('·');
	});
});
