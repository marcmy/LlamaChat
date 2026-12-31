import { VoiceService } from '#lib/services/voice.service.ts';
import { wouldEvictLoadedChatModel } from '#lib/utils/voice-mode.ts';
import { describe, expect, it } from 'vitest';

describe('wouldEvictLoadedChatModel', () => {
	it('returns true on router --models-max 1 when chat model is loaded and transcription model is different & unloaded', () => {
		expect(
			wouldEvictLoadedChatModel({
				chatModel: 'SC117-UD-Q4_K_M',
				isRouter: true,
				loadedModelIds: ['SC117-UD-Q4_K_M'],
				maxInstances: 1,
				transcriptionModel: 'whisper-large-v3'
			})
		).toBe(true);
	});

	it('returns false for a model the router keeps outside --models-max, and does not count it', () => {
		const input = {
			chatModel: 'SC117-UD-Q4_K_M',
			exemptModelIds: ['Qwen3-ASR-0.6B'],
			isRouter: true
		};

		expect(
			wouldEvictLoadedChatModel({
				...input,
				loadedModelIds: ['SC117-UD-Q4_K_M'],
				maxInstances: 1,
				transcriptionModel: 'Qwen3-ASR-0.6B'
			})
		).toBe(false);

		expect(
			wouldEvictLoadedChatModel({
				...input,
				loadedModelIds: ['SC117-UD-Q4_K_M', 'Qwen3-ASR-0.6B'],
				maxInstances: 2,
				transcriptionModel: 'whisper-large-v3'
			})
		).toBe(false);
	});

	it('is conservative when router maxInstances is unknown', () => {
		expect(
			wouldEvictLoadedChatModel({
				chatModel: 'SC117-UD-Q4_K_M',
				isRouter: true,
				loadedModelIds: ['SC117-UD-Q4_K_M'],
				maxInstances: null,
				transcriptionModel: 'whisper-large-v3'
			})
		).toBe(true);
	});

	it('returns false when maxInstances > 1 and capacity remains, true when full', () => {
		expect(
			wouldEvictLoadedChatModel({
				chatModel: 'SC117-UD-Q4_K_M',
				isRouter: true,
				loadedModelIds: ['SC117-UD-Q4_K_M'],
				maxInstances: 2,
				transcriptionModel: 'whisper-large-v3'
			})
		).toBe(false);

		expect(
			wouldEvictLoadedChatModel({
				chatModel: 'SC117-UD-Q4_K_M',
				isRouter: true,
				loadedModelIds: ['SC117-UD-Q4_K_M', 'other-model'],
				maxInstances: 2,
				transcriptionModel: 'whisper-large-v3'
			})
		).toBe(true);
	});

	it('returns false for same-model audio, already-loaded transcription model, non-router mode, or unloaded chat model', () => {
		expect(
			wouldEvictLoadedChatModel({
				chatModel: 'omni-model',
				isRouter: true,
				loadedModelIds: ['omni-model'],
				maxInstances: 1,
				transcriptionModel: 'omni-model'
			})
		).toBe(false);

		expect(
			wouldEvictLoadedChatModel({
				chatModel: 'SC117',
				isRouter: true,
				loadedModelIds: ['SC117', 'whisper'],
				maxInstances: 1,
				transcriptionModel: 'whisper'
			})
		).toBe(false);

		expect(
			wouldEvictLoadedChatModel({
				chatModel: 'SC117',
				isRouter: false,
				loadedModelIds: ['SC117'],
				maxInstances: 1,
				transcriptionModel: 'whisper'
			})
		).toBe(false);

		expect(
			wouldEvictLoadedChatModel({
				chatModel: 'SC117',
				isRouter: true,
				loadedModelIds: [],
				maxInstances: 1,
				transcriptionModel: 'whisper'
			})
		).toBe(false);
	});
});

describe('VoiceService.sessionOptions autoload forwarding', () => {
	it('forwards autoload: false into transcribe options when provided', async () => {
		const wiring = await VoiceService.sessionOptions({} as never, {
			autoload: false,
			isRouter: true,
			model: 'whisper-large-v3'
		});

		expect(wiring.transcribe?.autoload).toBe(false);
		expect(wiring.transcribe?.model).toBe('whisper-large-v3');
	});
});
