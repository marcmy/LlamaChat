import { FOLLOW_UPS } from '#lib/constants/index.ts';

const LIST_MARK = /^(?:[-*•–]\s+|\d+[.)]\s+)/;
const RECOMMENDED = /\s*\(recommended\)[.\s]*$/i;
const QUOTED = /^["“”'‘’«](.+)["“”'‘’»]$/;

/** Something the user might say next. */
export interface FollowUp {
	/** The one the model would pick; at most one of them. */
	isRecommended: boolean;
	text: string;
}

/** The suggestions in the model's answer: one a line, without what it put around them. */
export function parseFollowUps(answer: string): FollowUp[] {
	const found: FollowUp[] = [];

	for (const line of answer.split('\n')) {
		const written = line.trim().replace(LIST_MARK, '').trim();
		const text = written.replace(RECOMMENDED, '').replace(QUOTED, '$1').trim();

		// a line that ends in a colon introduces the list
		if (text.length < 2 || text.length > FOLLOW_UPS.MAX_CHARS || text.endsWith(':')) continue;

		// it was told to say so when nothing fits
		if (/^none\W*$/i.test(text)) continue;

		// markup is not something to say: a fence, a tag or a tool call written as text
		if (/^[`<{[]/.test(text) || found.some((item) => item.text === text)) continue;

		found.push({
			isRecommended: RECOMMENDED.test(written) && !found.some((item) => item.isRecommended),
			text
		});

		if (found.length === FOLLOW_UPS.MAX_COUNT) break;
	}

	return found;
}
