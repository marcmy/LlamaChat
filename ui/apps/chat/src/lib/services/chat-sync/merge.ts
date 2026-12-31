/**
 * The rules by which two devices' versions of a chat become one. Pure functions; the engine reads and
 * writes. Nothing the user wrote is dropped: two versions of one message end up side by side, as branches.
 */

import type { DatabaseMessage } from '#lib/types/database.js';

export type SyncRowKind = 'c' | 'g' | 'm';

/** A row as the shared copy holds it: `del` is 1 for deleted, 2 for a chat taken back by the user. */
export interface SyncRow {
	k: SyncRowKind;
	id: string;
	conv?: string;
	rev: number;
	del?: 1 | 2;
	body?: Record<string, unknown>;
	msgRev?: number;
	bytes?: number;
}

/** Stays on the device: `children` follows from `parent`, and `deviceOnly` chats are not shared at all. */
const LOCAL_FIELDS: Record<SyncRowKind, readonly string[]> = {
	c: ['deviceOnly'],
	g: [],
	m: ['children']
};

/** What of a row is shared, without the fields that are undefined. */
export function sharedBody(kind: SyncRowKind, row: object): Record<string, unknown> {
	return Object.fromEntries(
		Object.entries(row).filter(
			([key, value]) => value !== undefined && !LOCAL_FIELDS[kind].includes(key)
		)
	);
}

function canonical(value: unknown): string {
	if (Array.isArray(value)) return `[${value.map((entry) => canonical(entry ?? null)).join(',')}]`;

	if (value && typeof value === 'object') {
		const entries = Object.entries(value).filter(([, entry]) => entry !== undefined);

		entries.sort(([a], [b]) => (a < b ? -1 : 1));

		return `{${entries.map(([key, entry]) => `${JSON.stringify(key)}:${canonical(entry)}`).join(',')}}`;
	}

	return JSON.stringify(value) ?? 'null';
}

/** Two 32-bit halves and the length: tells versions of one row apart, and is not a safeguard. */
export function bodyHash(kind: SyncRowKind, row: object): string {
	const text = canonical(sharedBody(kind, row));

	let a = 0xdeadbeef;
	let b = 0x41c6ce57;

	for (let i = 0; i < text.length; i++) {
		const code = text.charCodeAt(i);

		a = Math.imul(a ^ code, 2654435761);
		b = Math.imul(b ^ code, 1597334677);
	}

	a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909);
	b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);

	return `${(a >>> 0).toString(36)}.${(b >>> 0).toString(36)}.${text.length}`;
}

/**
 * Field by field: what only one side changed since `base` is taken from that side, and this device's
 * value wins where both did. Without a `base` the chat used last wins as a whole.
 */
export function mergeFields<T extends object>(
	base: object | undefined,
	mine: T,
	theirs: Record<string, unknown>
): T {
	const my = mine as Record<string, unknown>;

	if (!base) {
		const isMineNewer = Number(my.lastModified ?? 0) >= Number(theirs.lastModified ?? 0);

		return (isMineNewer ? { ...theirs, ...my } : { ...my, ...theirs }) as T;
	}

	const old = base as Record<string, unknown>;
	const merged: Record<string, unknown> = { ...my };

	for (const key of new Set([...Object.keys(old), ...Object.keys(theirs)])) {
		if (canonical(my[key]) !== canonical(old[key])) continue;

		if (theirs[key] === undefined) delete merged[key];
		else merged[key] = theirs[key];
	}

	const lastModified = Math.max(Number(my.lastModified ?? 0), Number(theirs.lastModified ?? 0));

	if (lastModified) merged.lastModified = lastModified;

	return merged as T;
}

const TEXT_FIELDS = ['content', 'reasoningContent', 'toolCalls'] as const;
const textOf = (message: Partial<DatabaseMessage>) =>
	TEXT_FIELDS.map((field) => message[field] ?? '');

/** Whether `longer` is `shorter` written further, as an answer that was still being streamed. */
function continues(longer: Partial<DatabaseMessage>, shorter: Partial<DatabaseMessage>): boolean {
	const long = textOf(longer);

	return textOf(shorter).every((text, i) => long[i].startsWith(text));
}

export type MessageChoice = 'both' | 'mine' | 'theirs';

/** Which version of a message stays when this device and the shared copy both changed it. */
export function chooseMessage(
	mine: DatabaseMessage,
	theirs: Partial<DatabaseMessage>
): MessageChoice {
	const isSameExtra = canonical(mine.extra ?? []) === canonical(theirs.extra ?? []);

	// both pages write what one agent run says, so neither is a version of its own
	if (mine.agentRunId && mine.agentRunId === theirs.agentRunId) {
		return continues(theirs, mine) ? 'theirs' : 'mine';
	}

	if (isSameExtra && continues(theirs, mine)) return 'theirs';

	if (isSameExtra && continues(mine, theirs)) return 'mine';

	return 'both';
}
