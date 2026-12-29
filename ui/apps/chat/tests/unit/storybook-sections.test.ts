import { STORYBOOK_SECTIONS } from '../stories/introduction/sections';
import storybookConfig from '../../.storybook/main';
import { describe, expect, it } from 'vitest';

// the Introduction's Sections figure lists the sidebar's sections and their groups; the sidebar takes its order from
// storySorts in .storybook/main.ts, so the figure keeps its own copy.

type Order = (string | Order)[];

/** The names at one level of a storySort order, without the nested orders that follow them. */
function sections(order: Order): { name: string; children: Order }[] {
	return order.flatMap((entry, index) => {
		if (typeof entry !== 'string') return [];

		const next = order[index + 1];

		return [{ children: Array.isArray(next) ? next : [], name: entry }];
	});
}

describe("the Introduction's Sections figure", () => {
	it("lists the sidebar's sections and their groups, in sidebar order", () => {
		const storySorts = storybookConfig.storySorts;
		if (!Array.isArray(storySorts)) {
			throw new Error('Expected Storybook to use a static array of sorters');
		}
		const storySort = storySorts[0];
		expect(storySort).toBeDefined();
		if (!storySort || typeof storySort === 'function' || !('order' in storySort)) {
			throw new Error('Expected the first Storybook sorter to define the sidebar order');
		}
		const sidebar = sections(storySort.order as Order).map(({ children, name }) => ({
			name,
			pages: sections(children).map((child) => child.name)
		}));

		expect(STORYBOOK_SECTIONS.map(({ name, pages }) => ({ name, pages }))).toEqual(sidebar);
	});
});
