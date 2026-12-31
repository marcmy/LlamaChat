// Only what really stopped a thought is said to have: a stop, a failure or an interrupted run.
import ChatMessageReasoningBlock from '#lib/components/app/chat/ChatMessages/ChatMessageReasoningBlock.svelte';
import { AgenticSectionType, ReasoningOutcome } from '#lib/enums/index.ts';
import type { AgenticSection } from '#lib/types/index.ts';
import { describe, expect, it } from 'vitest';
import { render } from 'vitest-browser-svelte';

async function text(section: Partial<AgenticSection>, outcome?: ReasoningOutcome): Promise<string> {
	const screen = await render(ChatMessageReasoningBlock, {
		isStreaming: outcome === ReasoningOutcome.ACTIVE,
		open: false,
		outcome,
		section: { content: 'hmm', type: AgenticSectionType.REASONING, ...section }
	});
	const shown = screen.container.textContent ?? '';

	await screen.unmount();

	return shown;
}

describe('a finished thought', () => {
	it('says how a run ended it', async () => {
		const ended = { wasInterrupted: true };

		expect(await text(ended, ReasoningOutcome.COMPLETED)).not.toMatch(/Cancelled|Interrupted|Failed/);
		expect(await text(ended, ReasoningOutcome.CANCELLED)).toContain('Cancelled');
		expect(await text(ended, ReasoningOutcome.INTERRUPTED)).toContain('Interrupted');
		expect(await text(ended, ReasoningOutcome.FAILED)).toContain('Failed');
	});

	it('is cancelled in a chat only when the reply was stopped', async () => {
		expect(await text({ wasInterrupted: true })).not.toContain('Cancelled');
		expect(await text({ wasInterrupted: true, wasStopped: true })).toContain('Cancelled');
	});
});
