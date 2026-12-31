/** What a fork of a conversation is made of; the storage writes it. */

import { filterByLeafNodeId } from './branching.ts';
import { uuid } from './uuid.ts';
import type {
	DatabaseConversation,
	DatabaseMessage,
	McpServerOverride
} from '#lib/types/database.js';

/**
 * A new conversation with the messages of `sourceConv` from the root up to and including
 * `atMessageId`, under ids of their own.
 */
export function forkOf(
	sourceConv: DatabaseConversation,
	allMessages: DatabaseMessage[],
	atMessageId: string,
	options: { name: string; includeAttachments: boolean }
): { conv: DatabaseConversation; messages: DatabaseMessage[] } {
	const pathMessages = filterByLeafNodeId(allMessages, atMessageId, true) as DatabaseMessage[];

	if (pathMessages.length === 0) {
		throw new Error(`Could not resolve message path to ${atMessageId}`);
	}

	const idMap = new Map<string, string>();

	for (const msg of pathMessages) {
		idMap.set(msg.id, uuid());
	}

	const newConvId = uuid();
	const clonedMessages: DatabaseMessage[] = pathMessages.map((msg) => {
		const newId = idMap.get(msg.id)!;
		const newParent = msg.parent ? (idMap.get(msg.parent) ?? null) : null;
		const newChildren = msg.children
			.filter((childId: string) => idMap.has(childId))
			.map((childId: string) => idMap.get(childId)!);

		return {
			...msg,
			children: newChildren,
			convId: newConvId,
			extra: options.includeAttachments ? msg.extra : undefined,
			id: newId,
			parent: newParent
		};
	});
	const lastClonedMessage = clonedMessages[clonedMessages.length - 1];
	const newConv: DatabaseConversation = {
		currNode: lastClonedMessage.id,
		cwd: sourceConv.cwd,
		deviceOnly: sourceConv.deviceOnly,
		disabledToolCategories: sourceConv.disabledToolCategories
			? [...sourceConv.disabledToolCategories]
			: undefined,
		disabledTools: sourceConv.disabledTools ? [...sourceConv.disabledTools] : undefined,
		forkedFromConversationId: sourceConv.id,
		groupId: sourceConv.groupId,
		id: newConvId,
		lastModified: Date.now(),
		mcpServerOverrides: sourceConv.mcpServerOverrides
			? sourceConv.mcpServerOverrides.map((o: McpServerOverride) => ({
					enabled: o.enabled,
					serverId: o.serverId
				}))
			: undefined,
		name: options.name,
		reasoningEffort: sourceConv.reasoningEffort,
		reasoningEfforts: sourceConv.reasoningEfforts ? { ...sourceConv.reasoningEfforts } : undefined,
		reasoningEffortSnapshotted: sourceConv.reasoningEffortSnapshotted,
		thinkingEnabled: sourceConv.thinkingEnabled
	};

	return { conv: newConv, messages: clonedMessages };
}
