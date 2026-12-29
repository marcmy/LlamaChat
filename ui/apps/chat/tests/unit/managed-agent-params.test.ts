import {
	buildServiceContextBudget,
	buildServiceInferenceParams,
	extractGoalText,
	parseImageDataUrl,
	resolveManagedPermissionMode
} from '#lib/utils/managed-agent-params.ts';
import { describe, expect, it } from 'vitest';

describe('managed-agent-params', () => {
	it('translates Llama Chat apiOptions to OpenAI-compatible inferenceParams', () => {
		const params = buildServiceInferenceParams({
			backend_sampling: true,
			custom: '{"seed": 42}',
			disableReasoningParsing: true,
			enableThinking: true,
			max_tokens: 0,
			min_p: 0.0,
			presence_penalty: 1.5,
			reasoningEffort: 'medium',
			repeat_penalty: 1.0,
			samplers: 'top_k;top_p;temperature',
			temperature: 0.7,
			thinkingBudgetTokens: 2048,
			top_k: 20,
			top_p: 0.8
		});

		expect(params).toEqual({
			backend_sampling: true,
			chat_template_kwargs: { enable_thinking: true },
			max_tokens: -1,
			min_p: 0.0,
			presence_penalty: 1.5,
			reasoning_effort: 'medium',
			reasoning_format: 'none',
			repeat_penalty: 1.0,
			samplers: ['top_k', 'top_p', 'temperature'],
			seed: 42,
			temperature: 0.7,
			thinking_budget_tokens: 2048,
			top_k: 20,
			top_p: 0.8
		});
	});

	it('defaults reasoning_format to auto and parses image data URLs cleanly', () => {
		expect(buildServiceInferenceParams({ temperature: 1.0 })).toEqual({
			reasoning_format: 'auto',
			temperature: 1.0
		});

		expect(parseImageDataUrl('data:image/jpg;base64,AAAA BBBB')).toEqual({
			dataBase64: 'AAAABBBB',
			mimeType: 'image/jpeg'
		});
		expect(parseImageDataUrl('https://example.com/a.png')).toBeNull();
	});

	it('extracts plain goal text from string or multimodal content parts', () => {
		expect(extractGoalText('  fix tests  ')).toBe('fix tests');
		expect(
			extractGoalText([
				{ text: 'Inspect this image', type: 'text' },
				{ image_url: { url: 'data:image/png;base64,AA==' }, type: 'image_url' }
			])
		).toBe('Inspect this image');
	});

	it('honors agenticAutoCompact, custom percent, preserved steps, and output token reservation', () => {
		expect(
			buildServiceContextBudget(
				{
					agenticAutoCompact: false,
					agenticAutoCompactBudgetPercent: 65,
					compactionPreservedSteps: 4,
					max_tokens: 2048
				},
				131072
			)
		).toEqual({
			autoCompactPercent: 65,
			enabled: false,
			maxContextTokens: 131072,
			preserveSteps: 4,
			reserveOutputTokens: 2048
		});

		expect(
			buildServiceContextBudget(
				{
					agenticAutoCompact: true,
					agenticAutoCompactBudgetPercent: 72
				},
				65536,
				{ max_tokens: 4096 }
			)
		).toEqual({
			autoCompactPercent: 72,
			enabled: true,
			maxContextTokens: 65536,
			preserveSteps: 10,
			reserveOutputTokens: 4096
		});

		expect(
			buildServiceContextBudget({ agenticAutoCompact: true, max_tokens: -1 }, 131072)
		).toEqual({
			autoCompactPercent: 80,
			enabled: true,
			maxContextTokens: 131072,
			preserveSteps: 10,
			reserveOutputTokens: 0
		});
	});

	it('preserves Always Ask permission mode even when prefMode falls back to auto', () => {
		expect(resolveManagedPermissionMode('ask', 'auto')).toBe('ask');
		expect(resolveManagedPermissionMode('auto', 'ask')).toBe('ask');
		expect(resolveManagedPermissionMode('bypass', 'bypass')).toBe('bypass');
		expect(resolveManagedPermissionMode('auto', 'auto')).toBe('auto');
	});
});
