import { describe, expect, it } from 'vite-plus/test';
import { cn, tv } from '../../src/lib/components/ui/utils.js';

describe('variant token merge rules', () => {
	it.each([
		['text-label text-foreground', 'text-title', 'text-foreground text-title'],
		['h-control-sm', 'h-control-lg', 'h-control-lg'],
		['size-icon-sm', 'size-icon-lg', 'size-icon-lg'],
		['ease-sheet', 'ease-out-quint', 'ease-out-quint']
	])('merges %s with %s without losing token roles', (base, overrides, expected) => {
		const variant = tv({ base });

		expect(variant({ class: overrides })).toBe(expected);
		expect(variant({ class: overrides })).toBe(cn(base, overrides));
	});
});
