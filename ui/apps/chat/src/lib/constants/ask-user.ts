import { BuiltInTool, JsonSchemaType, ToolCallType } from '#lib/enums/index.ts';
import type { OpenAIToolDefinition } from '#lib/types/index.ts';

export const ASK_USER_MAX_QUESTIONS = 6;
export const ASK_USER_QUESTION_MAX_CHARS = 600;
export const ASK_USER_OPTION_MAX_CHARS = 200;
export const ASK_USER_DESCRIPTION_MAX_CHARS = 300;

/** Shown in place of a question whose arguments cannot be read, so the chat can still go on. */
export const ASK_USER_UNREADABLE = 'The model asked something that could not be read.';

/** What the model reads when the user sends a message while a question is open. */
export const ASK_USER_REPLIED_NOTE =
	'The user did not pick an option and wrote a message instead. It follows.';

/** What the model reads for a call of any other tool made along with a question. */
export const ASK_USER_NOT_RUN_NOTE = 'Not run: the reply stopped at the question.';

const DESCRIPTION =
	'Ask the user a question and wait for the answer. Use it when the request is ambiguous or a choice that is the user\'s to make changes the result. Give 2 to 4 short options per question, the best one first with "recommended": true; the user can also type an answer. Do not use it for what you can work out yourself, or to ask whether to go on.';

export function buildAskUserToolDefinition(): OpenAIToolDefinition {
	return {
		function: {
			description: DESCRIPTION,
			name: BuiltInTool.BROWSER_ASK_USER,
			parameters: {
				properties: {
					questions: {
						items: {
							properties: {
								multi_select: {
									description: 'Several options may be picked',
									type: JsonSchemaType.BOOLEAN
								},
								options: {
									items: {
										properties: {
											description: {
												description: 'What picking it means, one short sentence',
												type: JsonSchemaType.STRING
											},
											label: { description: '1 to 5 words', type: JsonSchemaType.STRING },
											recommended: { type: JsonSchemaType.BOOLEAN }
										},
										required: ['label'],
										type: JsonSchemaType.OBJECT
									},
									type: JsonSchemaType.ARRAY
								},
								question: { type: JsonSchemaType.STRING }
							},
							required: ['question', 'options'],
							type: JsonSchemaType.OBJECT
						},
						type: JsonSchemaType.ARRAY
					}
				},
				required: ['questions'],
				type: JsonSchemaType.OBJECT
			}
		},
		type: ToolCallType.FUNCTION
	};
}
