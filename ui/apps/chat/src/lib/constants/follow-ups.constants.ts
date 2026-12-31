export const FOLLOW_UPS = {
	MAX_CHARS: 160,
	MAX_COUNT: 4,
	MAX_TOKENS: 200,
	/** Goes after the conversation as it is, so the server reuses what it has read. The Agent Service sends the same. */
	PROMPT:
		'[Not from a tool: a note from the app the user reads this in.] Below your reply the app can offer messages that the user sends with one click. Write the ones that the user is really likely to send next, as the user would write them: an answer to what you asked, or the obvious next step. That is often one or two, never more than four; do not fill up the list, and leave out questions that the user would have no reason to ask. If nothing is likely, write only: none. Each is specific to this conversation, at most 12 words, in the language of the user. If one is clearly the best next step, put it first and end it with (recommended). One per line and nothing else: no numbers, no introduction, no tool calls.'
} as const;
