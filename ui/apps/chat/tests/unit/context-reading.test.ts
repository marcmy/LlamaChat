import { MessageRole, MessageType } from '#lib/enums/index.ts';
import type { DatabaseMessage } from '#lib/types/database.js';
import type { ApiProcessingState } from '#lib/types/index.ts';
import { deriveLiveReading, summarizeAssistantTimings } from '#lib/utils/context-reading.ts';
import { describe, expect, it } from 'vitest';

const reply = (overrides: Partial<DatabaseMessage>) =>
	({ role: MessageRole.ASSISTANT, type: 'text', ...overrides }) as DatabaseMessage;
const last = (messages: DatabaseMessage[]) =>
	summarizeAssistantTimings(messages, (message) => message.contextUsage).lastReading;
const live = (state: Partial<ApiProcessingState>) => deriveLiveReading(state as ApiProcessingState);

describe('the context reading of a branch', () => {
	const measured = reply({ agentRunId: 'run_1', contextUsage: { cache_n: 900, predicted_n: 50, prompt_n: 100 } });

	it('stands while the next run has measured nothing', () => {
		expect(last([measured, reply({ agentRunId: 'run_2' })])).toMatchObject({
			cache_n: 900,
			isCarriedOver: true,
			prompt_n: 100
		});
	});

	it('is not replaced by timings that count nothing', () => {
		const empty = reply({ timings: { cache_n: 0, predicted_n: 0, prompt_n: 0 } });

		expect(last([measured, empty])?.cache_n).toBe(900);
	});

	it('gets smaller with a newer, smaller one', () => {
		const smaller = reply({ agentRunId: 'run_1', contextUsage: { cache_n: 10, predicted_n: 5, prompt_n: 200 } });

		expect(last([measured, smaller])).toMatchObject({
			cache_n: 10,
			isCarriedOver: false,
			prompt_n: 200
		});
	});

	it('is what a compaction left, and out of the totals', () => {
		const node = reply({
			timings: { cache_n: 0, prompt_n: 300 },
			type: MessageType.COMPACTION as DatabaseMessage['type']
		});
		const summary = summarizeAssistantTimings(
			[reply({ timings: { prompt_n: 5000 } }), node],
			() => undefined
		);

		expect(summary.lastReading?.prompt_n).toBe(300);
		expect(summary.read).toBe(5000);
	});

	it('is unknown for a branch that has none', () => {
		expect(last([reply({ agentRunId: 'run_1' })])).toBeUndefined();
	});
});

describe('the live reading', () => {
	it('waits until the server says how long the prompt is', () => {
		expect(live({ cacheTokens: 0, promptTokens: 0, status: 'preparing' })).toBeNull();
		expect(live({ cacheTokens: 0, promptTokens: 0, status: 'idle' })).toBeNull();
	});

	it('takes the whole prompt while it is read, not the part done', () => {
		expect(
			live({
				promptProgress: { cache: 400, processed: 500, time_ms: 1, total: 1000 },
				status: 'preparing'
			})
		).toMatchObject({ cache_n: 400, predicted_n: 0, prompt_n: 600 });
	});
});
