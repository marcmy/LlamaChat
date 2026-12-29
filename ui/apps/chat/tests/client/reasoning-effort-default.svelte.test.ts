import {
	REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY,
	REASONING_EFFORTS_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import { ReasoningEffort, ServerRole } from '#lib/enums/index.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { ConversationPreferences } from '#lib/stores/conversations/preferences.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { ModelPropsManager } from '#lib/stores/models/props.svelte.ts';
import type { ApiLlamaCppServerProps } from '#lib/types/index.ts';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

function createPreferences(): ConversationPreferences {
	return new ConversationPreferences({
		activeConversation: null,
		activeMessages: [],
		applyConversationUpdate: () => {},
		conversations: []
	});
}

function createPropsManager(): ModelPropsManager {
	return new ModelPropsManager({
		isModelLoaded: () => false,
		loadedModelIds: [],
		models: [],
		selectedModelName: null
	});
}

function makeProps(levels: string[]): ApiLlamaCppServerProps {
	return { chat_template_caps: { reasoning_effort_levels: levels } } as ApiLlamaCppServerProps;
}

describe('reasoning effort default', () => {
	const KEYS = [REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY, REASONING_EFFORTS_LOCALSTORAGE_KEY];

	let previous: (string | null)[];

	beforeEach(() => {
		previous = KEYS.map((key) => localStorage.getItem(key));
		KEYS.forEach((key) => localStorage.removeItem(key));
	});

	afterEach(() => {
		KEYS.forEach((key, i) => {
			const value = previous[i];

			if (value === null) localStorage.removeItem(key);
			else localStorage.setItem(key, value);
		});
	});

	it('leaves the effort to the model when there is no saved choice', () => {
		expect(createPreferences().getReasoningEffort('a')).toBeUndefined();
	});

	it('keeps a choice saved before efforts were kept per model, for every model', () => {
		localStorage.setItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY, ReasoningEffort.XHIGH);

		expect(createPreferences().getReasoningEffort('a')).toBe(ReasoningEffort.XHIGH);
		expect(createPreferences().getReasoningEffort('b')).toBe(ReasoningEffort.XHIGH);
	});

	it('saves a choice for its model and leaves the others', async () => {
		localStorage.setItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY, ReasoningEffort.XHIGH);
		await createPreferences().setReasoningEffort(ReasoningEffort.LOW, 'a');

		expect(createPreferences().getReasoningEffort('a')).toBe(ReasoningEffort.LOW);
		expect(createPreferences().getReasoningEffort('b')).toBe(ReasoningEffort.XHIGH);
		expect(localStorage.getItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY)).toBe('xhigh');
	});

	it('keeps the choice another tab saved for another model', async () => {
		const [tab, otherTab] = [createPreferences(), createPreferences()];

		await tab.setReasoningEffort(ReasoningEffort.LOW, 'a');
		await otherTab.setReasoningEffort(ReasoningEffort.HIGH, 'b');

		expect(createPreferences().getReasoningEffort('a')).toBe(ReasoningEffort.LOW);
		expect(createPreferences().getReasoningEffort('b')).toBe(ReasoningEffort.HIGH);
	});

	it.each(['not json', 'null', '[]', '{"a":"default","b":7}'])('ignores a save of %s', (raw) => {
		localStorage.setItem(REASONING_EFFORT_DEFAULT_LOCALSTORAGE_KEY, 'garbage');
		localStorage.setItem(REASONING_EFFORTS_LOCALSTORAGE_KEY, raw);

		expect(createPreferences().getReasoningEffort('a')).toBeUndefined();
		expect(createPreferences().getReasoningEffort('b')).toBeUndefined();
	});

	it('goes with a chat into its fork', async () => {
		const source = await DatabaseService.createConversation('source', {
			reasoningEffort: ReasoningEffort.HIGH,
			reasoningEfforts: { a: ReasoningEffort.XHIGH }
		});
		const rootId = await DatabaseService.createRootMessage(source.id);
		const { id } = await DatabaseService.forkConversation(source.id, rootId, {
			includeAttachments: false,
			name: 'fork'
		});

		expect(await DatabaseService.getConversation(id)).toMatchObject({
			reasoningEffort: ReasoningEffort.HIGH,
			reasoningEfforts: { a: ReasoningEffort.XHIGH }
		});
	});

	it('snapshots reasoningEffortSnapshotted onto forks and isolates from later global picks', async () => {
		const source = await DatabaseService.createConversation('source', {
			reasoningEffortSnapshotted: true,
			reasoningEfforts: {}
		});
		const rootId = await DatabaseService.createRootMessage(source.id);
		const forked = await DatabaseService.forkConversation(source.id, rootId, {
			includeAttachments: false,
			name: 'fork-snap'
		});
		expect(forked.reasoningEffortSnapshotted).toBe(true);

		const prefs = createPreferences();
		await prefs.setReasoningEffort(ReasoningEffort.LOW, 'a');
		expect(prefs.getReasoningEffort('a', forked)).toBeUndefined();
		expect(prefs.getPickedReasoningEffort('a', forked)).toBeUndefined();
		expect(prefs.getReasoningEffort('a', null)).toBe(ReasoningEffort.LOW);
	});
});

describe('reasoning effort levels', () => {
	let previousRole: typeof serverStore.role;
	let previousProps: typeof serverStore.props;

	beforeEach(() => {
		previousRole = serverStore.role;
		previousProps = serverStore.props;
		serverStore.role = ServerRole.MODEL;
	});

	afterEach(() => {
		serverStore.role = previousRole;
		serverStore.props = previousProps;
	});

	it('omits Default and resolves legacy default values to Medium', () => {
		serverStore.props = makeProps(['default', 'low', 'medium', 'high']);
		const manager = createPropsManager();

		expect(manager.getReasoningLevels('model').map((level) => level.value)).not.toContain(
			ReasoningEffort.DEFAULT
		);
		expect(manager.resolveReasoningEffort('model', ReasoningEffort.DEFAULT)).toBe(
			ReasoningEffort.MEDIUM
		);
	});

	it('uses the level closest to Medium when the model has no Medium', () => {
		serverStore.props = makeProps(['low', 'high']);
		const manager = createPropsManager();

		expect(manager.resolveReasoningEffort('model', ReasoningEffort.DEFAULT)).toBe(
			ReasoningEffort.HIGH
		);
	});
});
