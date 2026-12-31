/** Short sounds that tell what the dictation key did while another program is in front. */
export type DictationSound = 'start' | 'sent' | 'discarded' | 'problem';

/** The notes of each sound, in Hz, played one after the other. */
const NOTES: Record<DictationSound, readonly number[]> = {
	discarded: [440, 294],
	problem: [220, 220],
	sent: [660, 880],
	start: [880]
};
const NOTE_S = 0.09;
const VOLUME = 0.08;

let context: AudioContext | null = null;

export async function playDictationSound(sound: DictationSound): Promise<void> {
	try {
		context ??= new AudioContext();
		await context.resume();

		NOTES[sound].forEach((frequency, i) => {
			const at = context!.currentTime + i * NOTE_S;
			const tone = new OscillatorNode(context!, { frequency });
			const volume = new GainNode(context!, { gain: 0 });

			// eased in and out, so it does not click
			volume.gain.setValueAtTime(0, at);
			volume.gain.linearRampToValueAtTime(VOLUME, at + 0.01);
			volume.gain.linearRampToValueAtTime(0, at + NOTE_S);
			tone.connect(volume).connect(context!.destination);
			tone.start(at);
			tone.stop(at + NOTE_S);
		});
	} catch {
		// no sound output: the key works without it
	}
}
