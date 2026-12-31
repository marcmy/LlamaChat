import { ReasoningOutcome } from '#lib/enums/index.ts';
import type {
	AgentRunActivity,
	AgentRunDetail,
	AgentRunStage
} from '#lib/services/agent-service.client.ts';
import type {
	AgentReplyCall,
	AgentReplyStep,
	ContextUsage,
	DatabaseMessage
} from '#lib/types/database.js';

/**
 * What a reply written by an Agent Service run is doing. Taken from the run and the service, never
 * guessed from the shape of the message: a turn that ends in a tool call has no answer after its
 * thought, and is not cancelled.
 */

export interface ManagedReplyState {
	/** The run has not ended: the reply is still being worked on. */
	isLive: boolean;
	/** Tokens of this reply are streaming now. */
	isStreaming: boolean;
	reasoning: ReasoningOutcome;
	/** What the run is waiting on, empty while tokens stream, null once the run has ended. */
	statusText: string | null;
}

interface ManagedReplySource {
	runId: string;
	activity: AgentRunActivity | null;
	detail: AgentRunDetail | null;
	disconnected: boolean;
	livePhase: 'inferring' | 'tool' | null;
	liveReasoning: string;
	liveText: string;
}

const STAGE_LABELS: Record<AgentRunStage, string> = {
	checking_permission: 'Checking permission',
	compacting: 'Compacting the context',
	executing_tool: 'Running',
	preparing_tool: 'Preparing',
	processing_prompt: 'Reading the context',
	processing_result: 'Processing the result',
	queued: 'Waiting for the model',
	reasoning: 'Reasoning',
	responding: 'Writing the answer',
	starting: 'Starting',
	waiting_approval: 'Waiting for your approval',
	waiting_input: 'Waiting for your answer'
};
const STAGES_WITH_TOOL: ReadonlySet<AgentRunStage> = new Set([
	'checking_permission',
	'executing_tool',
	'preparing_tool',
	'processing_result',
	'waiting_approval'
]);
const ENDED = new Set(['completed', 'failed', 'cancelled']);

/** Share of the uncached part of the prompt read so far, 0 to 100; null before there is any to tell. */
export function promptPercent(prompt: AgentRunActivity['prompt']): number | null {
	if (!prompt) return null;

	const fresh = prompt.total - prompt.cached;

	if (fresh <= 0) return null;

	const percent = Math.round(((prompt.processed - prompt.cached) / fresh) * 100);

	return Math.max(0, Math.min(100, percent));
}

export function describeActivity(activity: AgentRunActivity): string {
	const label = STAGE_LABELS[activity.stage] ?? 'Working';

	if (activity.stage === 'processing_prompt') {
		const percent = promptPercent(activity.prompt);

		return percent === null ? label : `${label} (${percent}%)`;
	}

	return activity.toolName && STAGES_WITH_TOOL.has(activity.stage)
		? `${label}: ${activity.toolName}`
		: label;
}

/** How long the run has been in its stage: as measured by the service, plus the time since it said so. */
export function stageSeconds(activity: AgentRunActivity, receivedAt: number, now: number): number {
	return Math.max(0, Math.floor((activity.stageMs + Math.max(0, now - receivedAt)) / 1000));
}

/** Whether the run's last thought was followed by an answer or a tool call. */
function lastThoughtWasFinished(detail: AgentRunDetail): boolean {
	for (let i = detail.run.messages.length - 1; i >= 0; i--) {
		const message = detail.run.messages[i] as {
			role: string;
			content?: unknown;
			reasoning_content?: unknown;
			tool_calls?: unknown[];
		};

		if (message.role !== 'assistant' || !message.reasoning_content) continue;

		return (
			(message.tool_calls?.length ?? 0) > 0 ||
			(typeof message.content === 'string' && message.content.trim() !== '')
		);
	}

	return false;
}

function reasoningOutcome(state: ManagedReplySource, detail: AgentRunDetail): ReasoningOutcome {
	const { status } = detail.run;

	if (!ENDED.has(status) && status !== 'interrupted' && status !== 'paused') {
		const isThinking = state.activity
			? state.activity.stage === 'reasoning'
			: state.livePhase === 'inferring' && state.liveReasoning !== '' && state.liveText === '';

		return isThinking ? ReasoningOutcome.ACTIVE : ReasoningOutcome.COMPLETED;
	}

	if (status === 'completed' || lastThoughtWasFinished(detail)) return ReasoningOutcome.COMPLETED;

	if (status === 'cancelled') return ReasoningOutcome.CANCELLED;

	return status === 'failed' ? ReasoningOutcome.FAILED : ReasoningOutcome.INTERRUPTED;
}

/**
 * The state of the reply linked to run `runId`. When the run in `state` is another one, or its
 * details have not been read, nothing is known about how the reply ended and nothing is claimed.
 */
export function managedReplyState(
	runId: string,
	state: ManagedReplySource | null
): ManagedReplyState {
	const detail = state?.runId === runId ? state.detail : null;

	if (!state || !detail || detail.run.id !== runId) {
		return {
			isLive: false,
			isStreaming: false,
			reasoning: ReasoningOutcome.COMPLETED,
			statusText: null
		};
	}

	const { status } = detail.run;
	const isLive = !ENDED.has(status);
	const pausing = detail.pausing ? ' · pauses after this step' : '';

	if (!isLive || status === 'paused' || status === 'interrupted') {
		return {
			isLive,
			isStreaming: false,
			reasoning: reasoningOutcome(state, detail),
			statusText: isLive ? (status === 'paused' ? 'Paused' : 'Interrupted') : null
		};
	}

	const reasoning = reasoningOutcome(state, detail);
	const stage = state.activity?.stage;
	const isStreaming =
		!state.disconnected &&
		(stage
			? stage === 'reasoning' || stage === 'responding'
			: reasoning === ReasoningOutcome.ACTIVE || state.liveText !== '');

	return {
		isLive,
		isStreaming,
		reasoning,
		statusText: state.disconnected
			? 'Reconnecting to the Agent Service'
			: isStreaming
				? ''
				: state.activity
					? describeActivity(state.activity) + pausing
					: (detail.run.currentAction ?? 'Working') + pausing
	};
}

/** The context size of a run, as the server reported it: the live reading, else its stored one. */
export function runContextUsage(
	runId: string,
	state: Pick<ManagedReplySource, 'activity' | 'detail'> | null
): ContextUsage | undefined {
	const live = state?.activity?.runId === runId ? state.activity.context : null;

	if (live) return live;

	const run = state?.detail?.run;

	if (run?.id !== runId) return undefined;

	const { cache_n, predicted_n, prompt_n } = (run.timings ?? {}) as Partial<ContextUsage>;

	// nothing measured yet, which is not the same as an empty context
	if (prompt_n == null || prompt_n + (cache_n ?? 0) <= 0) return undefined;

	return { cache_n: cache_n ?? 0, predicted_n: predicted_n ?? 0, prompt_n };
}

/** Longest arguments and result kept with a reply; the run itself has them whole. */
const MAX_CALL_CHARS = 3000;
/** Shorter typed text is not looked for in a result: it would match by chance. */
const MIN_ECHO_CHARS = 4;
const INPUT_TOOL = /(^|[._-])(computer|tor_browser)_/;
const SECRET_NAME = /passw|secret|token|api_?key|credential/i;

function shorten(text: string): string {
	return text.length > MAX_CALL_CHARS ? `${text.slice(0, MAX_CALL_CHARS)}\n... (shortened)` : text;
}

/** The arguments without what was typed into a window or field, and the texts that were taken out. */
function withoutTypedText(name: string, args: string): { args: string; typed: string[] } {
	let parsed: unknown;

	try {
		parsed = JSON.parse(args || '{}');
	} catch {
		// cannot be told apart, so for a tool that types nothing of it is kept
		return { args: INPUT_TOOL.test(name) ? '{}' : args, typed: [] };
	}

	if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return { args, typed: [] };

	const fields = parsed as Record<string, unknown>;
	const typed: string[] = [];
	const isTyped = (key: string) =>
		INPUT_TOOL.test(name) &&
		(key === 'text' || (key === 'value' && (!fields.action || fields.action === 'set_value')));
	const kept = Object.entries(fields).map(([key, value]) => {
		if (typeof value !== 'string' || !value) return [key, value];

		if (!isTyped(key) && !SECRET_NAME.test(key)) return [key, value];

		typed.push(value);

		return [key, `(${value.length} characters, not shown)`];
	});

	return typed.length > 0
		? { args: JSON.stringify(Object.fromEntries(kept)), typed }
		: { args, typed };
}

/** What a tool returned, as text; pictures are only counted. */
function resultText(content: unknown): string {
	if (!Array.isArray(content)) return typeof content === 'string' ? content : '';

	const parts = content as { text?: unknown; type?: string }[];
	const texts = parts.flatMap((part) =>
		part.type === 'text' && typeof part.text === 'string' ? part.text : []
	);
	const pictures = parts.filter((part) => part.type !== 'text').length;

	if (pictures > 0)
		texts.push(`(${pictures === 1 ? '1 picture' : `${pictures} pictures`}, not shown)`);

	return texts.join('\n');
}

/** What a step said and called, or null for one that did neither. */
export function replyStep(
	reasoning: unknown,
	text: unknown,
	calls: AgentReplyCall[] = []
): AgentReplyStep | null {
	const step: AgentReplyStep = {};

	if (typeof reasoning === 'string' && reasoning.trim()) step.reasoning = reasoning;

	if (typeof text === 'string' && text.trim()) step.text = text;

	if (calls.length > 0) step.calls = calls;

	return step.reasoning || step.text || step.calls ? step : null;
}

/** One entry per answer of the model among a run's messages, with the results of what it called. */
export function replySteps(messages: readonly object[]): (AgentReplyStep | null)[] {
	const all = messages as {
		content?: unknown;
		reasoning_content?: unknown;
		role?: string;
		tool_call_id?: string;
		tool_calls?: { function?: { arguments?: string; name?: string }; id?: string }[];
	}[];
	const results = new Map<string, string>();

	for (const { content, role, tool_call_id } of all) {
		if (role === 'tool' && tool_call_id) results.set(tool_call_id, resultText(content));
	}

	return all
		.filter(({ role }) => role === 'assistant')
		.map(({ content, reasoning_content, tool_calls }) =>
			replyStep(
				reasoning_content,
				content,
				(tool_calls ?? []).map((call): AgentReplyCall => {
					const id = call.id ?? '';
					const name = call.function?.name ?? '';
					const { args, typed } = withoutTypedText(name, call.function?.arguments ?? '');
					const result = results.get(id);
					// a tool may say back what it typed
					const shown = typed
						.filter((text) => text.length >= MIN_ECHO_CHARS)
						.reduce((rest, text) => rest?.replaceAll(text, '(not shown)'), result);

					return {
						args: shorten(args),
						id,
						name,
						...(shown === undefined ? {} : { result: shorten(shown) })
					};
				})
			)
		);
}

/** Whether a step as it was streamed is the one the run stored. */
export function isSameStep(
	stored: AgentReplyStep | null | undefined,
	live: AgentReplyStep
): boolean {
	return (
		stored != null &&
		(stored.reasoning ?? '').trim() === (live.reasoning ?? '').trim() &&
		(stored.text ?? '').trim() === (live.text ?? '').trim()
	);
}

/**
 * The steps of a run: those known here and those the run has now. A run that compacted its context
 * no longer has the first ones or some of their results, and one that was taken back has fewer.
 */
export function mergeReplySteps(
	known: AgentReplyStep[],
	current: AgentReplyStep[]
): AgentReplyStep[] {
	if (current.length === 0) return known;

	// a reply saved before its calls were kept has none, nor the steps that only called a tool
	const hasCalls = known.length === 0 || known.some(({ calls }) => calls);
	const comparable = hasCalls
		? current
		: current.filter(({ reasoning, text }) => reasoning || text);
	const ids = (step: AgentReplyStep) => step.calls?.map(({ id }) => id).join() ?? '';
	const isSame = (a: AgentReplyStep, b: AgentReplyStep) =>
		a.reasoning === b.reasoning && a.text === b.text && (!hasCalls || ids(a) === ids(b));
	// a result that was read once stays, also after the run replaced it with a note
	const keep = (step: AgentReplyStep, before: AgentReplyStep | undefined) =>
		hasCalls &&
		before &&
		isSame(before, step) &&
		(before.calls ?? []).every(({ result }) => result !== undefined)
			? before
			: step;

	if (comparable.length < known.length && comparable.every((step, i) => isSame(step, known[i]))) {
		return current.map((step, i) => keep(step, known[i]));
	}

	// where the run's steps begin among the known ones
	const start = known.findIndex((_, i) =>
		known.slice(i).every((step, j) => j < comparable.length && isSame(step, comparable[j]))
	);
	const merged =
		start === -1
			? [...known, ...current]
			: [...known.slice(0, start), ...current.map((step, j) => keep(step, known[start + j]))];

	return merged.length === known.length && merged.every((step, i) => step === known[i])
		? known
		: merged;
}

/** What stands below a message sent to a run at work, until the run's next steps take its place. */
export const MANAGED_NOTES = {
	carriedOn: 'The job carried on after this.',
	ended: 'Not read: the job ended first.',
	endedAtPause: 'The job was ended while it was paused.',
	endedFirst: 'The job had ended, so there was nothing left to pause.',
	paused: 'Paused. Type "resume" or press the resume button to carry on.',
	pausing:
		'Pausing once this step is finished. Type "pause now" to stop it right away, or "resume" to carry on.',
	queued: 'Queued: the model reads this before its next step.',
	read: 'The model has read this.'
} as const;
const NOTE_TEXTS: ReadonlySet<string> = new Set(Object.values(MANAGED_NOTES));
/** The note of versions before agent9.8.7, which never changed. */
const OLD_NOTE = /^\[Queued as steering instruction on active run [\w-]+\]$/;
const PAUSE =
	/^(?:please )?pause(?: (?:here|it|please|for now|when possible|when you can))?[.!]*$/i;
const PAUSE_NOW = /^(?:please )?pause (?:right )?now(?: please)?[.!]*$/i;
const RESUME = /^(?:please )?(?:resume|unpause|continue|carry on|go on)(?: (?:now|please))?[.!]*$/i;

export function isManagedNote(content: string | undefined): boolean {
	const text = (content ?? '').trim();

	return NOTE_TEXTS.has(text) || OLD_NOTE.test(text);
}

/** A message that is nothing but the word for a button of the run: to the model it would only be text. */
export function managedCommand(text: string): 'pause' | 'pause_now' | 'resume' | null {
	const said = text.trim().replace(/\s+/g, ' ');

	if (PAUSE_NOW.test(said)) return 'pause_now';

	return PAUSE.test(said) ? 'pause' : RESUME.test(said) ? 'resume' : null;
}

/** What stands below a typed "pause", as far as the run has got with it. */
export function pauseNote({ pausing, run }: Pick<AgentRunDetail, 'pausing' | 'run'>): string {
	if (run.status === 'paused' || run.status === 'interrupted') return MANAGED_NOTES.paused;

	if (pausing) return MANAGED_NOTES.pausing;

	return ENDED.has(run.status) ? MANAGED_NOTES.endedFirst : MANAGED_NOTES.carriedOn;
}

/**
 * What changes in the message below a typed "pause", null for nothing. Once the run is paused, its key keeps
 * how many steps there were. When it goes on, the steps from there on take the place of the note; if something
 * was sent after the pause, they stand below that instead.
 */
export function pauseUpdates(
	detail: Pick<AgentRunDetail, 'pausing' | 'run'>,
	{ agentStepKey = '', content }: Pick<DatabaseMessage, 'agentStepKey' | 'content'>,
	total: number,
	isLast: boolean
): Partial<DatabaseMessage> | null {
	const key = `${detail.run.id}:pause`;
	const note = pauseNote(detail);

	if (note === MANAGED_NOTES.paused) {
		return agentStepKey === key || content !== note
			? { agentStepKey: `${key}:${total}`, content: note }
			: null;
	}

	const wasPaused = content === MANAGED_NOTES.paused;

	if (!wasPaused && content !== MANAGED_NOTES.pausing) return null;

	// it ended without ever having paused, or still works on the step
	if (!wasPaused && note !== MANAGED_NOTES.carriedOn) return note === content ? null : { content: note };

	if (!isLast) return { content: MANAGED_NOTES.carriedOn };

	const from = Math.min(Number(agentStepKey.slice(key.length + 1) || total), total);

	return ENDED.has(detail.run.status) && from === total
		? { content: MANAGED_NOTES.endedAtPause }
		: { agentStepsFrom: from, content: '' };
}

function firstText(content: unknown): string {
	if (typeof content === 'string') return content;

	const part = Array.isArray(content)
		? (content as { text?: unknown; type?: string }[]).find(({ type }) => type === 'text')
		: undefined;

	return typeof part?.text === 'string' ? part.text : '';
}

/**
 * With which of a run's `total` steps the reply below each message begins, for messages the model has
 * read, in that order. One that a compaction took out of the history begins with the next step known.
 */
export function stepsAfterReading(
	messages: readonly object[],
	read: readonly { content: string; kind: string }[],
	total: number
): number[] {
	const all = messages as { content?: unknown; role?: string }[];

	let at = -1;

	const starts = read.map(({ content, kind }) => {
		const found = all.findIndex(
			(m, i) =>
				i > at &&
				m.role === 'user' &&
				firstText(m.content).startsWith(`[Steering:${kind}] ${content}`)
		);

		if (found === -1) return total;

		at = found;

		const after = replySteps(all.slice(found + 1)).filter((step) => step !== null).length;

		return Math.max(0, total - after);
	});

	return starts.map((_, i) => Math.min(...starts.slice(i)));
}
