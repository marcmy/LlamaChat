/**
 * Questions with choices the model asks (`ask_user_question`): reading them from the call, and the
 * answer as the model reads it. The Agent Service writes the same shape, so both read alike.
 */

import {
	ASK_USER_DESCRIPTION_MAX_CHARS,
	ASK_USER_MAX_QUESTIONS,
	ASK_USER_NOT_RUN_NOTE,
	ASK_USER_OPTION_MAX_CHARS,
	ASK_USER_QUESTION_MAX_CHARS,
	ASK_USER_UNREADABLE
} from '#lib/constants/index.ts';
import { BuiltInTool, MessageRole } from '#lib/enums/index.ts';
import type {
	AgentClarificationAnswerEntry,
	AgentClarificationOption,
	AgentClarificationQuestion
} from '#lib/services/agent-service.client.ts';
import type { ApiChatCompletionToolCall } from '#lib/types/api.js';
import type { DatabaseMessage } from '#lib/types/database.js';
import { parseToolCalls } from '#lib/utils/agentic.ts';

function record(value: unknown): Record<string, unknown> | null {
	return value && typeof value === 'object' && !Array.isArray(value)
		? (value as Record<string, unknown>)
		: null;
}

function parsed(json: string | undefined): Record<string, unknown> | null {
	try {
		return record(JSON.parse(json ?? ''));
	} catch {
		return null;
	}
}

function text(value: unknown, max: number): string {
	return typeof value === 'string' ? value.trim().slice(0, max) : '';
}

function optionsOf(raw: unknown): AgentClarificationOption[] {
	const options: AgentClarificationOption[] = [];

	for (const item of Array.isArray(raw) ? raw : []) {
		const fields: Record<string, unknown> = record(item) ?? { label: item };
		const label = text(fields.label, ASK_USER_OPTION_MAX_CHARS);

		// the label is the answer: two alike could not be told apart
		if (!label || options.some((option) => option.label === label)) continue;

		const description = text(fields.description, ASK_USER_DESCRIPTION_MAX_CHARS);

		options.push({
			...(description ? { description } : {}),
			label,
			...(fields.recommended === true ? { recommended: true } : {})
		});
	}

	return options;
}

/** The questions of a call as far as they can be read, none while its arguments are incomplete. */
export function readQuestions(args: string | undefined): AgentClarificationQuestion[] {
	const raw = parsed(args)?.questions;
	const questions: AgentClarificationQuestion[] = [];

	for (const item of Array.isArray(raw) ? raw.slice(0, ASK_USER_MAX_QUESTIONS) : []) {
		const fields = record(item);
		const question = text(fields?.question, ASK_USER_QUESTION_MAX_CHARS);

		if (!fields || !question) continue;

		questions.push({
			allowFreeText: true,
			allowSkip: true,
			id: `q_${questions.length + 1}`,
			multiSelect: fields.multi_select === true,
			options: optionsOf(fields.options),
			question
		});
	}

	return questions;
}

/** A question that waits for the user: the call that asks it, and the reply it ends. */
export interface OpenQuestion {
	messageId: string;
	questions: AgentClarificationQuestion[];
	toolCallId: string;
}

/** The calls of a reply that have no result among the messages after it. */
export function callsWithoutResult(
	message: DatabaseMessage,
	following: readonly DatabaseMessage[]
): ApiChatCompletionToolCall[] {
	const answered = new Set(following.map((m) => m.toolCallId).filter(Boolean));

	return parseToolCalls(message.toolCalls).filter((call) => call.id && !answered.has(call.id));
}

/**
 * The question a branch ends with, or null. It is read from the saved messages alone, so it is
 * there again after a reload and on another device. Agent Service runs keep their own.
 */
export function openQuestionOf(messages: readonly DatabaseMessage[]): OpenQuestion | null {
	const at = messages.findLastIndex((m) => m.role !== MessageRole.TOOL);
	const message = messages[at];

	if (message?.role !== MessageRole.ASSISTANT || message.agentRunId) return null;

	const call = callsWithoutResult(message, messages.slice(at + 1)).find(
		(c) => c.function?.name === BuiltInTool.BROWSER_ASK_USER
	);

	if (!call?.id) return null;

	const questions = readQuestions(call.function?.arguments);

	return {
		messageId: message.id,
		questions: questions.length
			? questions
			: [
					{
						allowFreeText: true,
						allowSkip: true,
						id: 'q_1',
						multiSelect: false,
						options: [],
						question: ASK_USER_UNREADABLE
					}
				],
		toolCallId: call.id
	};
}

/** The answers as the tool's result: with each question's text, as the model wrote no ids. */
export function answerResult(
	questions: readonly AgentClarificationQuestion[],
	answers: readonly AgentClarificationAnswerEntry[]
): string {
	return JSON.stringify({
		answers: questions.map((q) => {
			const { freeText, selected } = answers.find((a) => a.questionId === q.id) ?? {};
			const isAnswered = Boolean(selected?.length || freeText);

			return {
				question: q.question,
				...(selected?.length ? { selected } : {}),
				...(freeText ? { freeText } : {}),
				...(isAnswered ? {} : { skipped: true })
			};
		})
	});
}

/** The result of every call the question's reply still owes one: `result` for the question. */
export function resultsForOpenCalls(
	calls: readonly ApiChatCompletionToolCall[],
	questionCallId: string,
	result: string
): { content: string; toolCallId: string }[] {
	return calls.map((call) => ({
		content: call.id === questionCallId ? result : ASK_USER_NOT_RUN_NOTE,
		toolCallId: call.id!
	}));
}

/** What the user answered to the question at `index`, for the chat: null when it is not known. */
export function shownAnswer(result: string | undefined, index: number): string | null {
	const answers = parsed(result)?.answers;
	const answer = record(Array.isArray(answers) ? answers[index] : null);

	if (!answer) return null;

	const selected = Array.isArray(answer.selected)
		? answer.selected.filter((s): s is string => typeof s === 'string')
		: [];
	const all = [...selected, ...(typeof answer.freeText === 'string' ? [answer.freeText] : [])];

	return all.length > 0 ? all.join(', ') : 'Skipped';
}
