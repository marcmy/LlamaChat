// A shell command can press keys, click and move focus too, but without what the computer_* tools check:
// which window is in front, the user's approval for that input, and the emergency stop. Typing meant for
// Calculator once landed in the chat itself that way. Chat and the Agent Service both refuse such commands.
//
// This stops a model that falls back to the shell. It is not a sandbox against a script made to hide.

const GUI_INPUT_RULES: readonly (readonly [RegExp, string])[] = [
	[/\bsendkeys\b\s*\]?\s*(?:::|\()|\.\s*sendkeys\b|\bsendwait\s*\(/i, 'send keystrokes (SendKeys)'],
	[
		/\b(?:SendInput|keybd_event|mouse_event|SetCursorPos)\b|\bCursor\s*\]\s*::\s*Position\s*=/i,
		'simulate mouse or keyboard input'
	],
	[
		/\b(?:AppActivate|SetForegroundWindow|BringWindowToTop|SwitchToThisWindow|AttachThreadInput|ShowWindowAsync)\b/i,
		'change which window is in front'
	],
	[/\buser32\b[\s\S]*\b(?:Post|Send)Message/i, 'send window messages to another application'],
	[
		/\b(?:InvokePattern|ValuePattern|UIAutomationClient|System\.Windows\.Automation)\b/i,
		'operate application controls (UI Automation)'
	],
	[
		/\b(?:import|from)\s+(?:pyautogui|pynput|pywinauto|pydirectinput|uiautomation)\b|\b(?:pyautogui|pydirectinput)\s*\.|\brequire\(\s*['"](?:robotjs|@nut-tree)/i,
		'simulate mouse or keyboard input'
	],
	[
		/\b(?:autohotkey|autoit3?)\w*(?:\.exe)?["']?\s|\.(?:ahk|au3)\b|\bnircmdc?(?:\.exe)?["']?\s+(?:sendkey|sendmouse|movecursor|setcursor|win\s)/i,
		'run an input automation tool'
	]
];
const SCRIPT_FILE_RX =
	/"([^"]+\.(?:ps1|py|pyw|vbs|js|mjs|cjs|wsf|bat|cmd))"|'([^']+\.(?:ps1|py|pyw|vbs|js|mjs|cjs|wsf|bat|cmd))'|([^\s"'&|;<>()]+\.(?:ps1|py|pyw|vbs|js|mjs|cjs|wsf|bat|cmd))(?=$|[\s"'&|;<>()])/gi;

/** What a script or command text would do to the desktop, or null. */
export function guiInputReason(text: string): string | null {
	// ^ and ` only escape characters in cmd and PowerShell
	const plain = text.replace(/[\^`]/g, '');

	return GUI_INPUT_RULES.find(([pattern]) => pattern.test(plain))?.[1] ?? null;
}

/** Searching for or reading such code runs none of it. */
function onlyReadsText(command: string): boolean {
	// cmd.exe does not treat single quotes or backslash-escaped quotes as string delimiters.
	let quote = false;
	let unquoted = '';

	for (let i = 0; i < command.length; i++) {
		const ch = command[i];

		if (ch === '\r' || ch === '\n') return false;
		if (ch === '"') {
			quote = !quote;
			continue;
		}
		if (!quote) unquoted += ch;
	}

	if (quote) return false;

	return (
		/^\s*(?:git\s+(?:grep|log|diff|show|blame|commit|status)|rg|grep|findstr|type|cat|more)\b/i.test(
			command
		) && !/[;&|<>`^%!\n\r]|\$\(/.test(unquoted)
	);
}

function decodedCommands(command: string): string[] {
	const results: string[] = [];
	const rx = /\s-e(?:nc|ncodedcommand|c)?\s+["']?([A-Za-z0-9+/=]{16,})/gi;

	for (const match of command.matchAll(rx)) {
		try {
			results.push(atob(match[1]).replace(/\0/g, ''));
		} catch {
			// Ignore malformed base64 segments
		}
	}

	return results;
}

/** Why a shell command must not run, or null. `readScript` returns the text of a script the command names. */
export function shellGuiInputReason(
	command: string,
	readScript?: (path: string) => string | null
): string | null {
	if (onlyReadsText(command)) return null;

	const direct =
		guiInputReason(command) ??
		decodedCommands(command)
			.map((decoded) => guiInputReason(decoded))
			.find((r): r is string => Boolean(r)) ??
		null;

	if (direct || !readScript) return direct;

	for (const match of command.matchAll(SCRIPT_FILE_RX)) {
		const scriptPath = match[1] ?? match[2] ?? match[3];
		const text = readScript(scriptPath);

		if (text && text.length > 512 * 1024) {
			return 'run an oversized script (>512 KB) that could not be inspected for desktop input';
		}

		const reason = text && guiInputReason(text);

		if (reason) return reason;
	}

	return null;
}

/** The answer the model gets instead: what was refused, and what to do now. */
export function shellGuiInputMessage(reason: string): string {
	return (
		`Blocked: this command would ${reason} from the shell, without the window check, approval and emergency stop of the desktop tools. Nothing was run. ` +
		'Use computer_element_action, which needs no focus, or computer_type_text and computer_press_keys with expected_hwnd. ' +
		'If those are missing, refused or failing, stop and tell the user what is in the way. Do not try another command or script for this.'
	);
}
