// A request carries the effort the composer shows, for the model it goes to. A lookup of the model's
// levels that is pending, expired or failed must never turn the chosen level into another one, and
// only a model known to take no levels gets a token budget in their place.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/services/database.service.ts', () => ({
	DatabaseService: { updateConversation: vi.fn() }
}));

import { MODEL_PROPS_CACHE } from '#lib/constants/index.ts';
import { MessageRole, ReasoningEffort, ServerModelStatus } from '#lib/enums/index.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import { PropsService } from '#lib/services/props.service.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type {
	ApiLlamaCppServerProps,
	ApiModelDataEntry,
	DatabaseConversation
} from '#lib/types/index.ts';

const QWEN_TEMPLATE =
	"{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}";
const QWEN_LEVELS = ['low', 'high', 'xhigh'];
const BUDGET_TEMPLATE = '{%- if enable_thinking is false -%}<think></think>{%- endif -%}';

// the props cache lives as long as the store, so each test gets models of its own
let run = 0;
let qwen: string;
let otherQwen: string;
let nonThinking: string;
let budgetOnly: string;

function row(id: string, args: string[] = []): ApiModelDataEntry {
	return { id, status: { args, value: ServerModelStatus.LOADED } } as ApiModelDataEntry;
}

function answerWith(levels: string[], template: string) {
	return {
		chat_template: template,
		chat_template_caps: { reasoning_effort_levels: levels }
	} as ApiLlamaCppServerProps;
}

/** What the props endpoint says: Qwen4 takes three levels, the budget-only model none. */
async function answer(modelId: string): Promise<ApiLlamaCppServerProps> {
	return modelId === budgetOnly
		? answerWith([], BUDGET_TEMPLATE)
		: answerWith(QWEN_LEVELS, QWEN_TEMPLATE);
}

/** The reasoning fields of a request to a model. */
function sent(model?: string) {
	const { enableThinking, reasoningEffort, thinkingBudgetTokens } = chatStore.getApiOptions(model);

	return { budget: thinkingBudgetTokens, effort: reasoningEffort, thinking: enableThinking };
}

function choose(effort: ReasoningEffort, model: string) {
	return conversationsStore.preferences.setReasoningEffort(effort, model);
}

function openChat(fields: Partial<DatabaseConversation> = {}) {
	conversationsStore.activeConversation = {
		currNode: '',
		id: 'chat',
		lastModified: 0,
		name: 'chat',
		...fields
	};
	conversationsStore.conversations = [conversationsStore.activeConversation];
}

describe('reasoning effort of a request', () => {
	beforeEach(() => {
		run++;
		qwen = `qwen-${run}`;
		otherQwen = `other-qwen-${run}`;
		nonThinking = `qwen-non-thinking-${run}`;
		budgetOnly = `budget-${run}`;

		vi.spyOn(serverStore, 'isRouterMode', 'get').mockReturnValue(true);
		vi.spyOn(console, 'warn').mockImplementation(() => {});
		vi.spyOn(PropsService, 'fetchForModel').mockImplementation(answer);

		modelsStore.routerModels = [
			row(qwen),
			row(otherQwen),
			row(nonThinking, ['--temp', '0.7', '--reasoning', 'off']),
			row(budgetOnly)
		];
		modelsStore.models = modelsStore.routerModels.map(({ id }) => ({
			capabilities: [],
			id,
			model: id,
			name: id
		}));
		modelsStore.selectedModelId = modelsStore.selectedModelName = qwen;
		conversationsStore.preferences.pendingReasoningEffort = undefined;
		conversationsStore.preferences.reasoningEfforts = {};
		conversationsStore.activeMessages = [];
		openChat();
	});

	afterEach(() => {
		vi.useRealTimers();
		vi.restoreAllMocks();
		conversationsStore.activeConversation = null;
		conversationsStore.conversations = [];
		modelsStore.models = [];
		modelsStore.routerModels = [];
		modelsStore.clearSelection();
	});

	it('sends a chosen Extra High as it is, with no token budget', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		await choose(ReasoningEffort.XHIGH, qwen);

		expect(sent(qwen)).toEqual({ budget: undefined, effort: 'xhigh', thinking: true });
	});

	it('keeps Extra High while the levels are unknown, and when their lookup fails', async () => {
		vi.mocked(PropsService.fetchForModel).mockRejectedValue(new Error('outage'));
		await choose(ReasoningEffort.XHIGH, qwen);

		expect(sent(qwen)).toEqual({ budget: undefined, effort: 'xhigh', thinking: true });

		await modelsStore.props.fetchModelProps(qwen);

		expect(sent(qwen)).toEqual({ budget: undefined, effort: 'xhigh', thinking: true });
	});

	it('remembers the levels past the cache lifetime', async () => {
		vi.useFakeTimers();
		await modelsStore.props.fetchModelProps(qwen);
		await choose(ReasoningEffort.MAX, qwen);

		vi.mocked(PropsService.fetchForModel).mockRejectedValue(new Error('outage'));
		vi.advanceTimersByTime(MODEL_PROPS_CACHE.TTL_MS + 1000);

		expect(sent(qwen)).toEqual({ budget: undefined, effort: 'xhigh', thinking: true });
	});

	it('gives a token budget only to a model known to take no levels', async () => {
		await choose(ReasoningEffort.MEDIUM, budgetOnly);

		expect(sent(budgetOnly).budget).toBeUndefined();

		await modelsStore.props.fetchModelProps(budgetOnly);

		expect(sent(budgetOnly)).toEqual({ budget: 2048, effort: undefined, thinking: true });
	});

	it('takes the closest level a model offers, the higher of two', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		await modelsStore.props.fetchModelProps(budgetOnly);

		await choose(ReasoningEffort.MAX, qwen);
		expect(sent(qwen).effort).toBe('xhigh');

		await choose(ReasoningEffort.MEDIUM, qwen);
		expect(sent(qwen).effort).toBe('high');

		// Max is no limit, which is what a model without levels has for Extra High
		await choose(ReasoningEffort.XHIGH, budgetOnly);
		expect(sent(budgetOnly)).toEqual({ budget: undefined, effort: undefined, thinking: true });
	});

	it('reads the levels of the model the request goes to, not the selected one', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		await modelsStore.props.fetchModelProps(budgetOnly);
		openChat({ reasoningEffort: ReasoningEffort.HIGH });

		expect(sent(qwen)).toEqual({ budget: undefined, effort: 'high', thinking: true });
		expect(sent(budgetOnly)).toEqual({ budget: 8192, effort: undefined, thinking: true });
	});

	it('targets the model of the chat while none is selected', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		await choose(ReasoningEffort.XHIGH, qwen);
		modelsStore.clearSelection();
		conversationsStore.activeMessages = [
			{ id: 'a', model: qwen, role: 'assistant' }
		] as typeof conversationsStore.activeMessages;

		expect(chatStore.getApiOptions().model).toBe(qwen);
		expect(sent().effort).toBe('xhigh');
	});

	it('keeps the level of each model across a switch and back', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		await modelsStore.props.fetchModelProps(otherQwen);
		openChat({ reasoningEffort: ReasoningEffort.XHIGH });
		conversationsStore.activeMessages = [
			{ id: 'a', model: qwen, role: 'assistant' }
		] as typeof conversationsStore.activeMessages;

		await modelsStore.selectModelById(otherQwen);
		expect(sent().effort).toBe('xhigh');

		await choose(ReasoningEffort.LOW, otherQwen);
		expect(sent().effort).toBe('low');

		await modelsStore.selectModelById(qwen);
		expect(sent().effort).toBe('xhigh');
	});

	it('leaves a chat without a choice on the default its template documents', async () => {
		expect(sent(qwen)).toEqual({ budget: undefined, effort: undefined, thinking: undefined });

		await modelsStore.props.fetchModelProps(qwen);
		expect(sent(qwen)).toEqual({ budget: undefined, effort: 'high', thinking: true });

		await modelsStore.props.fetchModelProps(budgetOnly);
		expect(sent(budgetOnly)).toEqual({ budget: 2048, effort: undefined, thinking: true });
	});

	it('treats a saved value it does not know as no choice', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		openChat({ reasoningEffort: 'garbage' as ReasoningEffort });

		expect(sent(qwen).effort).toBe('high');
	});

	it('keeps Off as Off', async () => {
		await choose(ReasoningEffort.OFF, qwen);
		expect(sent(qwen)).toEqual({ budget: undefined, effort: undefined, thinking: false });

		await modelsStore.props.fetchModelProps(qwen);
		expect(sent(qwen)).toEqual({ budget: undefined, effort: undefined, thinking: false });

		openChat({ thinkingEnabled: false });
		expect(sent(qwen).thinking).toBe(false);
	});

	it('leaves a non-thinking preset off unless a level was picked for it', async () => {
		await modelsStore.props.fetchModelProps(nonThinking);
		conversationsStore.preferences.pendingReasoningEffort = ReasoningEffort.XHIGH;
		openChat({ reasoningEffort: ReasoningEffort.XHIGH });

		expect(sent(nonThinking)).toEqual({ budget: undefined, effort: undefined, thinking: false });

		await choose(ReasoningEffort.HIGH, nonThinking);
		expect(sent(nonThinking)).toEqual({ budget: undefined, effort: 'high', thinking: true });
	});

	it('starts from the effort a preset names', async () => {
		modelsStore.routerModels = [row(qwen, ['--reasoning-effort', 'xhigh'])];
		await modelsStore.props.fetchModelProps(qwen);

		expect(sent(qwen).effort).toBe('xhigh');

		await choose(ReasoningEffort.LOW, qwen);
		expect(sent(qwen).effort).toBe('low');
	});

	it('is not moved by the late answer of another model', async () => {
		let answerLate = (_: ApiLlamaCppServerProps) => {};

		vi.mocked(PropsService.fetchForModel).mockImplementation((modelId) =>
			modelId === qwen ? new Promise((resolve) => (answerLate = resolve)) : answer(modelId)
		);
		openChat({ reasoningEffort: ReasoningEffort.HIGH });

		const late = modelsStore.props.fetchModelProps(qwen);

		await modelsStore.selectModelById(budgetOnly);
		await modelsStore.props.fetchModelProps(budgetOnly);
		expect(sent()).toEqual({ budget: 8192, effort: undefined, thinking: true });

		answerLate(answerWith(QWEN_LEVELS, QWEN_TEMPLATE));
		await late;
		expect(sent()).toEqual({ budget: 8192, effort: undefined, thinking: true });
	});

	it('waits for the levels of the model, whatever the state of its props', async () => {
		await choose(ReasoningEffort.MAX, qwen);

		expect(await chatStore.loadApiOptions(qwen)).toMatchObject({
			enableThinking: true,
			reasoningEffort: 'xhigh'
		});
	});

	it('warms the prefix of the effort the next turn runs at', async () => {
		const fetchSpy = vi.fn(async () => new Response('{}'));

		vi.stubGlobal('fetch', fetchSpy);
		await modelsStore.props.fetchModelProps(qwen);
		await choose(ReasoningEffort.XHIGH, qwen);
		await ChatService.preEncode(
			[{ content: 'hi', role: MessageRole.USER }],
			qwen,
			false,
			undefined,
			undefined,
			chatStore.getApiOptions(qwen)
		);
		vi.unstubAllGlobals();

		const [, init] = fetchSpy.mock.calls[0] as unknown as [string, RequestInit];

		expect(JSON.parse(init.body as string)).toMatchObject({
			chat_template_kwargs: { enable_thinking: true },
			n_predict: 0,
			reasoning_effort: 'xhigh'
		});
	});

	it('shows the level the request carries', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		await choose(ReasoningEffort.MAX, qwen);

		expect(modelsStore.reasoningEffortFor(qwen)).toBe(sent(qwen).effort);
	});

	it('isolates an existing chat from later New Chat per-model picks (thinking & NonThinking)', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		await modelsStore.props.fetchModelProps(nonThinking);
		openChat({ id: 'chat-a', reasoningEffortSnapshotted: true });
		expect(sent(qwen).effort).toBe('high');
		expect(sent(nonThinking)).toEqual({ budget: undefined, effort: undefined, thinking: false });

		// Simulate opening New Chat and picking Low globally
		conversationsStore.activeConversation = null;
		await choose(ReasoningEffort.LOW, qwen);
		await choose(ReasoningEffort.LOW, nonThinking);
		expect(sent(qwen).effort).toBe('low');
		expect(sent(nonThinking).effort).toBe('low');

		// Return to chat A: neither preset drifts to Low
		conversationsStore.activeConversation = conversationsStore.conversations[0];
		expect(sent(qwen).effort).toBe('high');
		expect(sent(nonThinking)).toEqual({ budget: undefined, effort: undefined, thinking: false });
	});

	it('preserves pendingReasoningEffort fallback for legacy pre-snapshot chats on other models', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		await modelsStore.props.fetchModelProps(otherQwen);
		conversationsStore.preferences.pendingReasoningEffort = ReasoningEffort.XHIGH;
		// Legacy row without reasoningEffortSnapshotted
		openChat({ id: 'legacy-chat' });

		// Pick Low on qwen (creates conv.reasoningEfforts map without setting snapshotted flag)
		await choose(ReasoningEffort.LOW, qwen);
		expect(sent(qwen).effort).toBe('low');
		// Legacy fallback still applies to otherQwen
		expect(sent(otherQwen).effort).toBe('xhigh');
		// Global per-model pick on nonThinking must still NOT leak into legacy chat
		conversationsStore.preferences.reasoningEfforts[nonThinking] = ReasoningEffort.LOW;
		expect(sent(nonThinking)).toEqual({ budget: undefined, effort: undefined, thinking: false });
	});

	it('drops minimal and aligns unknown-capability Medium/Max labels with outgoing payload', async () => {
		vi.mocked(PropsService.fetchForModel).mockRejectedValue(new Error('outage'));
		for (const level of [ReasoningEffort.MINIMAL, ReasoningEffort.MEDIUM, ReasoningEffort.MAX]) {
			await choose(level, qwen);
			expect(modelsStore.reasoningEffortFor(qwen)).toBeUndefined();
			expect(sent(qwen)).toEqual({ budget: undefined, effort: undefined, thinking: undefined });
		}
		// Supported assumed levels stay sent and labeled
		for (const level of [ReasoningEffort.LOW, ReasoningEffort.HIGH, ReasoningEffort.XHIGH]) {
			await choose(level, qwen);
			expect(modelsStore.reasoningEffortFor(qwen)).toBe(level);
			expect(sent(qwen)).toEqual({ budget: undefined, effort: level, thinking: true });
		}
	});

	it('passes owning conversation options in preEncodeBranch even after active chat switches', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		const chatA: DatabaseConversation = {
			currNode: 'm1',
			id: 'chat-a',
			lastModified: 0,
			name: 'A',
			reasoningEfforts: { [qwen]: ReasoningEffort.XHIGH },
			reasoningEffortSnapshotted: true
		};
		const chatB: DatabaseConversation = {
			currNode: 'm2',
			id: 'chat-b',
			lastModified: 0,
			name: 'B',
			reasoningEfforts: { [qwen]: ReasoningEffort.LOW },
			reasoningEffortSnapshotted: true
		};
		conversationsStore.conversations = [chatA, chatB];
		conversationsStore.activeConversation = chatB;
		vi.spyOn(conversationsStore, 'getConversationMessages').mockResolvedValue([
			{
				children: [],
				content: 'hello A',
				convId: 'chat-a',
				id: 'm1',
				parent: null,
				role: MessageRole.USER,
				timestamp: 1,
				toolCalls: '',
				type: 'text'
			} as never
		]);
		const preSpy = vi.spyOn(ChatService, 'preEncode').mockResolvedValue(null);

		await (
			chatStore as unknown as {
				preEncodeBranch(
					convId: string,
					leafId: string,
					model: string,
					signal: AbortSignal
				): Promise<unknown>;
			}
		).preEncodeBranch('chat-a', 'm1', qwen, new AbortController().signal);

		expect(preSpy).toHaveBeenCalledTimes(1);
		const passedOpts = preSpy.mock.calls[0][5] as Record<string, unknown>;
		expect(passedOpts).toMatchObject({
			enableThinking: true,
			model: qwen,
			reasoningEffort: 'xhigh'
		});
	});

	it('switches thinking/non-thinking sampler presets for xhigh -> Off -> xhigh while honoring userOverrides & customJson', async () => {
		await modelsStore.props.fetchModelProps(qwen);
		settingsStore.userOverrides.clear();
		settingsStore.config.temperature = '';
		settingsStore.config.top_p = '';
		settingsStore.config.top_k = '';
		settingsStore.config.min_p = '';
		settingsStore.config.presence_penalty = '';
		settingsStore.config.repeat_penalty = '';
		settingsStore.config.customJson = '';

		await choose(ReasoningEffort.XHIGH, qwen);
		expect(chatStore.getApiOptions(qwen)).toMatchObject({
			min_p: 0,
			presence_penalty: 0,
			reasoningEffort: 'xhigh',
			repeat_penalty: 1.0,
			temperature: 1.0,
			top_k: 20,
			top_p: 0.95
		});

		await choose(ReasoningEffort.OFF, qwen);
		expect(chatStore.getApiOptions(qwen)).toMatchObject({
			enableThinking: false,
			min_p: 0,
			presence_penalty: 1.5,
			repeat_penalty: 1.0,
			temperature: 0.7,
			top_k: 20,
			top_p: 0.8
		});

		await choose(ReasoningEffort.XHIGH, qwen);
		expect(chatStore.getApiOptions(qwen)).toMatchObject({
			enableThinking: true,
			presence_penalty: 0,
			reasoningEffort: 'xhigh',
			temperature: 1.0,
			top_p: 0.95
		});

		// Explicit user override wins over preset
		settingsStore.config.temperature = 0.35;
		settingsStore.userOverrides.add('temperature');
		expect(chatStore.getApiOptions(qwen).temperature).toBe(0.35);
		expect(chatStore.getApiOptions(qwen).top_p).toBe(0.95);

		// Per-conversation isolation: chat B on Off uses non-thinking preset while chat A stays xhigh
		const chatA: DatabaseConversation = {
			currNode: '',
			id: 'iso-a',
			lastModified: 0,
			name: 'A',
			reasoningEfforts: { [qwen]: ReasoningEffort.XHIGH },
			reasoningEffortSnapshotted: true
		};
		const chatB: DatabaseConversation = {
			currNode: '',
			id: 'iso-b',
			lastModified: 0,
			name: 'B',
			reasoningEfforts: { [qwen]: ReasoningEffort.OFF },
			reasoningEffortSnapshotted: true
		};
		expect(chatStore.getApiOptions(qwen, chatA).presence_penalty).toBe(0);
		expect(chatStore.getApiOptions(qwen, chatB).presence_penalty).toBe(1.5);
		expect(chatStore.getApiOptions(qwen, chatA).temperature).toBe(0.35);

		// Clean up
		settingsStore.userOverrides.clear();
		settingsStore.config.temperature = '';
	});
});
