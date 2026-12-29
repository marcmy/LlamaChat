import {
	getGenericNotificationCopy,
	shouldDispatchNotification
} from '#lib/utils/agent-notifications.ts';
import { describe, expect, it } from 'vitest';

describe('agent-notifications', () => {
	it('deduplicates repeated alerts inside TTL window across tabs via shared storage', () => {
		const map = new Map<string, string>();
		const fakeStorage = {
			getItem: (k: string) => map.get(k) ?? null,
			setItem: (k: string, v: string) => {
				map.set(k, v);
			}
		};

		expect(shouldDispatchNotification('run1:5:decision.created', 10_000, fakeStorage, 1000)).toBe(
			true
		);
		// Second tab sees the same key within TTL -> suppressed
		expect(shouldDispatchNotification('run1:5:decision.created', 10_000, fakeStorage, 4000)).toBe(
			false
		);
		// After TTL expires -> allowed again
		expect(shouldDispatchNotification('run1:5:decision.created', 10_000, fakeStorage, 12_000)).toBe(
			true
		);
	});

	it('uses privacy-safe generic notification copy with no task content', () => {
		const approval = getGenericNotificationCopy('approval_needed');
		const clar = getGenericNotificationCopy('clarification_needed');

		expect(approval.title).toContain('Approval');
		expect(clar.body).toContain('question');
	});
});
