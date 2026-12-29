/**
 * One shared decision: is this goal about operating Windows applications, or a page in Tor Browser?
 * CPU-only and deterministic. Used by the chat's tool selection and by the Agent Service (tool
 * selection, skill matching, early guidance, profile inference) so they can never disagree.
 *
 * 'strong'  - names an application, a window or Computer Use itself
 * 'generic' - only UI wording ("click a button") with no sign of a web page or code
 */
export type DesktopIntent = 'strong' | 'generic' | null;

// Phrases that contain desktop words but mean something else.
const NOT_DESKTOP_RX =
	/\b(?:context|sliding|rolling|time|maintenance|attention|tumbling|hopping)[ -]windows?\b|\bwindow(?:ed)?\s+functions?\b|\bwindow\s*\.\s*\w+|\bscreen\s*(?:readers?|sizes?|resolutions?)\b|\bdesktop\s+(?:linux|environment|publishing)\b|\boverton\s+window\b/gi;
const WEB_RX =
	/\b(?:browsers?|web\s*(?:site|page|app)s?|url|https?|localhost|playwright|dom|devtools|css|html|front\s*end|onion|\btor)\b|\bwww\.|\b[\w-]+\.(?:com|org|net|io|dev|edu|gov)\b/i;
const CODE_RX =
	/\b(?:implement|refactor|debug|repo(?:sitory)?|codebase|typescript|javascript|python|rust|react|svelte|vue|electron|component|handler|function|class|unit\s+tests?|compile|architecture|algorithm|sql)\b|\b[\w/-]+\.(?:ts|tsx|js|jsx|py|rs|cs|cpp|go|java|svelte|html|json)\b/i;
const EXPLICIT_RX =
	/\bcomputer[ -]use\b|\bcomputer_[a-z_]+\b|\bhwnd\b|\b(?:steal(?:ing)?|taking|changing)\s+(?:the\s+)?focus\b/i;
// Names distinctive enough to mean the application wherever they appear.
const APP_NAMES =
	'notepad(?:\\+\\+)?|calculator|ms\\s*paint|file\\s+explorer|task\\s+manager|control\\s+panel|snipping\\s+tool|microsoft\\s+(?:word|excel|edge|store|teams)|powerpoint|outlook|visual\\s+studio(?:\\s+code)?|vs\\s*code|spotify|discord|steam|vlc|obs(?:\\s+studio)?|photoshop|blender|libreoffice|onenote|google\\s+chrome|firefox';
// Ordinary words that are applications only right after an opening verb.
const COMMON_APP_NAMES =
	'paint|explorer|settings|word|excel|teams|slack|photos|camera|clock|chrome|edge|terminal|store|mail|calendar';
const OPEN_VERBS =
	'open(?:\\s+up)?|launch|start(?:\\s+up)?|run|close|quit|switch\\s+to|go\\s+to|bring\\s+up|focus|minimi[sz]e|maximi[sz]e|restore';
const MAKE_APP_RX = new RegExp(
	`\\b(?:build|implement|create|make|write|code|design|develop|program)\\s+(?:me\\s+)?(?:an?|my|the|our)\\s+(?:(?!(?:in|into|on|with|using)\\b)[\\w-]+\\s+){0,3}(?:${APP_NAMES}|app|application|program)\\b`,
	'i'
);
const APP_REFERENCE_RX = new RegExp(
	`\\b(?:${OPEN_VERBS}|use|using|in|into|inside|from|with)\\s+(?:the\\s+|my\\s+)?(?:${APP_NAMES})\\b(?!\\.\\w)`,
	'i'
);
const COMMON_APP_RX = new RegExp(
	`\\b(?:${OPEN_VERBS})\\s+(?:the\\s+|my\\s+)?(?:${COMMON_APP_NAMES})(?:\\s+app)?\\s*(?:$|[.,;!?](?:\\s|$)|and\\b|then\\b|to\\b|on\\b)`,
	'i'
);
const BARE_APP_RX = new RegExp(
	`\\b(?:${APP_NAMES})\\s+(?:window|app|application)\\b|\\bwhat\\b.*\\b(?:in|on)\\s+(?:the\\s+)?(?:${APP_NAMES})\\b`,
	'i'
);
// Capitalized on purpose: "use Paint" is the program, "use paint" may not be.
const USE_PAINT_RX = /\b[Uu]s(?:e|ing)\s+Paint\b/;
const OPEN_ANY_APP_RX =
	/\b(?:open|launch|start|close|switch\s+to)\s+(?:the\s+|my\s+|an?\s+)?(?:[\w+.-]+\s+){0,3}(?:app|application|program)\b(?!\s*(?:server|in\b|on\b|with\b|code|file|config|\.))/i;
const WINDOW_RX =
	/\b(?:particular|specific|certain|active|current|foreground|background|another|other|running|open|app(?:lication)?|program|this|that)(?:'s)?\s+windows?\b|\b(?:background|running|desktop|windows|native)\s+(?:app|application|program)s?\b|\b(?:interact|work)\s+with\s+(?:an?|the|my)\s+(?:[\w-]+\s+){0,2}(?:window|app|application|program)\b|\b(?:on|of)\s+my\s+(?:screen|desktop|monitor)\b|\bmy\s+(?:open\s+)?windows\b/i;
// "in the HandBrake window": capitalized on purpose, so "in the next window" does not count.
const NAMED_WINDOW_RX =
	/\b(?:in|on|of|from|at|inside)\s+(?:the|my)\s+(?:[A-Z][\w+.-]*\s+){1,3}window\b/;
const SCREENSHOT_RX =
	/\bscreen\s*shots?\b.*\b(?:app|application|window|program|desktop|screen|monitor)s?\b|\b(?:capture|screenshot)\s+(?:the\s+|my\s+)?(?:desktop|screen|monitor|window)\b/i;
const INPUT_RX =
	/\b(?:move|use|drag|click)\b.*\bmouse\b|\bmouse\s+(?:click|pointer|cursor)\b|\bpress\s+(?:the\s+)?(?:enter|escape|tab|ctrl|alt|win)\b/i;
const CONTROL_RX =
	/\b(?:click|press|push|tap)\b.{0,40}\b(?:button|icon|link|menu|tab|checkbox)\b|\b(?:drop\s*-?down|combo\s*box|check\s*box|radio\s+button|text\s*(?:box|field)|input\s+field|editable\s+field|list\s*box)\b|\b(?:fill\s+(?:in|out)|type\s+into)\b.{0,40}\b(?:field|form|box)\b|\bmenu\s+item\b/i;

export function desktopIntent(goal: string): DesktopIntent {
	const text = (goal || '').replace(NOT_DESKTOP_RX, ' ');

	if (!text.trim()) return null;

	if (EXPLICIT_RX.test(text)) return 'strong';

	const making = MAKE_APP_RX.test(text);

	if (
		!making &&
		(APP_REFERENCE_RX.test(text) ||
			COMMON_APP_RX.test(text) ||
			USE_PAINT_RX.test(text) ||
			BARE_APP_RX.test(text))
	)
		return 'strong';

	if (making || WEB_RX.test(text) || CODE_RX.test(text)) return null;

	if (
		OPEN_ANY_APP_RX.test(text) ||
		WINDOW_RX.test(text) ||
		NAMED_WINDOW_RX.test(text) ||
		SCREENSHOT_RX.test(text) ||
		INPUT_RX.test(text)
	)
		return 'strong';

	return CONTROL_RX.test(text) ? 'generic' : null;
}

/** True when a web page is part of the goal, so browser tools stay useful next to desktop tools. */
export function mentionsWeb(goal: string): boolean {
	return WEB_RX.test(goal || '');
}

/**
 * Desktop tools to expose first, best first. The rest stay one tool_catalog call away.
 * Semantic tools always come before physical input.
 */
export function desktopToolPicks(goal: string, max = 7): string[] {
	const g = goal || '';
	const looking =
		/\b(?:check|inspect|see|read|show|displayed?|progress|status|monitor|watch|screenshot|capture|what)\b/i.test(
			g
		);
	const acting =
		/\b(?:click|change|select|choose|fill|enter|set|toggle|press|write|type|save|close|open|launch|interact|use|move|drag)\b/i.test(
			g
		);
	const typing = /\b(?:write|type|keyboard|hotkey|shortcut|press|paste)\b/i.test(g);
	const pointing =
		/\b(?:mouse|drag|draw|double[- ]click|right[- ]click|hover|coordinates?)\b/i.test(g);
	const picks = ['computer_find_apps', 'computer_find_elements'];

	if (acting || !looking) picks.push('computer_element_action', 'computer_launch_app');

	if (looking) picks.push('computer_screenshot', 'computer_inspect_element');

	if (/\b(?:progress|wait|until|finish(?:ed)?|done|monitor|watch|background)\b/i.test(g))
		picks.push('computer_wait');

	if (pointing) picks.push('computer_focus_window', 'computer_click', 'computer_drag');

	if (typing) picks.push('computer_focus_window', 'computer_type_text');

	picks.push('computer_list_windows', 'computer_screenshot', 'computer_wait');

	return [...new Set(picks)].slice(0, max);
}

const TOR_BROWSER_RX =
	/\.onion\b|\bonion\s+(?:site|page|link|address|url|service)s?\b|\btor[ _]browser\b|\b(?:via|over|through|using|with)\s+tor\b|\b(?:dark\s*(?:web|net))\b/i;

/** Tor Browser tools to expose first for a goal about an onion page, best first; none for other goals. */
export function torBrowserToolPicks(goal: string): string[] {
	const g = goal || '';

	if (!TOR_BROWSER_RX.test(g)) return [];

	const picks = [
		'tor_browser_goto',
		'tor_browser_extract',
		'tor_browser_elements',
		'tor_browser_click'
	];

	if (/\b(?:type|fill|enter|search|log\s*in|sign\s*in|form|post|submit)\b/i.test(g))
		picks.push('tor_browser_type');

	if (/\b(?:screenshot|see|look|image|picture|captcha|visual)\b/i.test(g))
		picks.push('tor_browser_screenshot');

	return picks;
}
