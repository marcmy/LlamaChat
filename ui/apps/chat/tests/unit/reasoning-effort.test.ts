import { ReasoningEffort } from '#lib/enums/index.ts';
import {
	detectDefaultEffort,
	nearestEffort,
	presetReasoningEffort
} from '#lib/utils/reasoning-effort.ts';
import { describe, expect, it } from 'vitest';

const { HIGH, LOW, MAX, MEDIUM, MINIMAL, OFF, XHIGH } = ReasoningEffort;

describe('nearestEffort', () => {
	it('keeps a level the model offers', () => {
		expect(nearestEffort([LOW, HIGH, XHIGH], LOW)).toBe(LOW);
	});

	it('takes the closest one otherwise, the higher of two', () => {
		expect(nearestEffort([LOW, HIGH, XHIGH], MAX)).toBe(XHIGH);
		expect(nearestEffort([LOW, HIGH, XHIGH], MEDIUM)).toBe(HIGH);
		expect(nearestEffort([LOW, HIGH, XHIGH], MINIMAL)).toBe(LOW);
		expect(nearestEffort([LOW, MEDIUM, HIGH], XHIGH)).toBe(HIGH);
		expect(nearestEffort([XHIGH, LOW, HIGH], MEDIUM)).toBe(HIGH);
	});
});

describe('detectDefaultEffort', () => {
	it.each([
		// Qwen4, Solar
		["{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}", HIGH],
		['{%- set e = reasoning_effort if reasoning_effort is defined else "low" %}', LOW],
		// Muse Glimmer, K2 Horizon
		["{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}", XHIGH],
		["{%- set effort = reasoning_effort|default('high') -%}", HIGH],
		// gpt-oss
		[
			'{%- if reasoning_effort is not defined %}\n  {%- set reasoning_effort = "medium" %}\n{%- endif %}',
			MEDIUM
		]
	])('reads the default of %s', (template, level) => {
		expect(detectDefaultEffort(template, [LOW, MEDIUM, HIGH, XHIGH])).toBe(level);
	});

	it('is unknown when the template names none, or one the model does not list', () => {
		expect(detectDefaultEffort('{{ reasoning_effort }}', [LOW, HIGH])).toBeUndefined();
		expect(
			detectDefaultEffort('{%- set e = reasoning_effort | default(none) -%}', [LOW, HIGH])
		).toBeUndefined();
		expect(
			detectDefaultEffort("{%- set e = reasoning_effort | default('medium') -%}", [LOW, HIGH])
		).toBeUndefined();
		expect(detectDefaultEffort('', [LOW, HIGH])).toBeUndefined();
	});
});

describe('presetReasoningEffort', () => {
	it('is Off for a preset that turns reasoning off', () => {
		expect(presetReasoningEffort(['--temp', '0.7', '--reasoning', 'off'])).toBe(OFF);
		expect(presetReasoningEffort(['-rea', '0', '--reasoning-effort', 'high'])).toBe(OFF);
	});

	it('is the level a preset names', () => {
		expect(presetReasoningEffort(['--reasoning-effort', 'xhigh'])).toBe(XHIGH);
	});

	it('is unknown when the flags name none', () => {
		expect(presetReasoningEffort(undefined)).toBeUndefined();
		expect(presetReasoningEffort([])).toBeUndefined();
		expect(presetReasoningEffort(['--no-reasoning-preserve', '--reasoning', 'on'])).toBeUndefined();
		expect(presetReasoningEffort(['--reasoning-effort', 'default'])).toBeUndefined();
		expect(presetReasoningEffort(['--reasoning'])).toBeUndefined();
	});
});
