// Guards when a finished run may say "Completed" rather than "Unverified".

import { hadNothingToVerify } from '#lib/utils/agent-verification.ts';
import { describe, expect, it } from 'vitest';

const untouched = { filesModified: [], status: 'unverified' as const, unverifiedChanges: false };

describe('hadNothingToVerify', () => {
	it('is true for a run without Verify that changed no file and ran no check', () => {
		expect(hadNothingToVerify({ verifyEnabled: false }, untouched)).toBe(true);
		expect(hadNothingToVerify({}, { ...untouched, status: undefined })).toBe(true);
	});

	it('keeps "unverified" when Verify was asked for', () => {
		expect(hadNothingToVerify({ verifyEnabled: true }, untouched)).toBe(false);
	});

	it('keeps "unverified" when files changed without a check', () => {
		expect(
			hadNothingToVerify(
				{ verifyEnabled: false },
				{ filesModified: ['calc.js'], status: 'unverified', unverifiedChanges: true }
			)
		).toBe(false);
	});

	it('never hides the result of a check that ran', () => {
		for (const status of ['passed', 'partially_checked', 'failed', 'blocked'] as const) {
			expect(hadNothingToVerify({ verifyEnabled: false }, { ...untouched, status })).toBe(false);
		}
	});
});
