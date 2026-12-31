// A page behind other windows gets no animation frames, and the pauses in speech are found by its
// level: without one, nothing said there was written down until the recording ended.

import { VoiceCapture } from '@ggml-org/llama-voice';
import { afterEach, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

afterEach(() => vi.restoreAllMocks());

it('follows the input level while the page is given no frames', async () => {
	vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(1);

	// browsers play and record nothing before a first click
	await userEvent.click(document.body);

	const context = new AudioContext();
	const tone = new OscillatorNode(context, { frequency: 220 });
	const speaker = context.createMediaStreamDestination();

	tone.connect(speaker);
	tone.start();

	const capture = new VoiceCapture({ stream: speaker.stream });
	const levels: number[] = [];

	capture.onLevels((all) => levels.push(all[all.length - 1]));
	await capture.start();

	await expect.poll(() => levels.filter((level) => level > 0.1).length).toBeGreaterThan(5);

	capture.cancel();

	const heard = levels.length;

	await new Promise((resolve) => setTimeout(resolve, 200));
	expect(levels.length).toBe(heard);
	await context.close();
});
