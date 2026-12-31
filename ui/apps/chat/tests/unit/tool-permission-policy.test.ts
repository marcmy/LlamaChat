import { ToolPermissionMode } from '#lib/enums/index.ts';
import { permissionsStore } from '#lib/stores/permissions.svelte.ts';
import {
	createDefaultToolAutoApprovalPolicy,
	evaluateShellCommand,
	evaluateToolAutoApproval,
	isPathInsideCwd,
	needsNoLocalProgram,
	normalizeFsPath,
	normalizeToolAutoApprovalPolicy
} from '#lib/utils/tool-permission-policy.ts';
import { beforeEach, describe, expect, it } from 'vitest';

const WIN_CWD = 'C:\\Tools\\llama-cpp';

function json(value: unknown): string {
	return JSON.stringify(value);
}

describe('tool-permission-policy', () => {
	describe('path normalization and cwd scoping', () => {
		it('normalizes Windows and POSIX paths cleanly', () => {
			expect(normalizeFsPath('C:\\Tools\\llama-cpp\\..\\other\\')).toBe('c:/Tools/other');
			expect(normalizeFsPath('/home/user/repo/./src/../README.md')).toBe('/home/user/repo/README.md');
		});

		it('checks cwd containment strictly and blocks traversal', () => {
			expect(isPathInsideCwd('src/index.ts', WIN_CWD)).toBe(true);
			expect(isPathInsideCwd('C:\\Tools\\llama-cpp\\models\\a.gguf', WIN_CWD)).toBe(true);
			expect(isPathInsideCwd('..\\secret.txt', WIN_CWD)).toBe(false);
			expect(isPathInsideCwd('C:\\Tools\\llama-cpp2\\file.txt', WIN_CWD)).toBe(false);
			expect(isPathInsideCwd('~/.ssh/id_rsa', WIN_CWD)).toBe(false);
			expect(isPathInsideCwd('src/index.ts', undefined)).toBe(false);
		});
	});

	describe('evaluateShellCommand', () => {
		const policy = createDefaultToolAutoApprovalPolicy();

		it.each([
			'dir',
			'dir /b C:\\Users\\example-user\\AppData\\Local\\Temp | findstr rea-ghidra',
			'cmd /c "dir /b C:\\Users\\example-user\\AppData\\Local\\Temp 2>&1 | findstr /i rea"',
			'git status',
			'git diff HEAD~1',
			'git -C C:\\Tools\\llama-cpp log -n 5',
			'git config --list',
			'Get-ChildItem -Path C:\\Tools | Select-String foo',
			'certutil -hashfile target.exe SHA256',
			'node --check C:\\Tools\\llama-cpp\\mcp-proxy\\proxy.cjs',
			'python --version',
			'npm ls'
		])('auto-allows safe read-only command: %s', (command) => {
			expect(evaluateShellCommand(command, policy, WIN_CWD).action).toBe('allow');
		});

		it.each([
			['del temp.txt', 'del'],
			['rm -rf ./build', 'rm'],
			['dir && del temp.txt', 'del'],
			['git push origin main', 'git push'],
			['certutil -urlcache -f https://example.com/a.exe a.exe', 'certutil -urlcache'],
			['powershell -Command Get-Process', 'powershell'],
			['cat ~/.ssh/id_rsa', '.ssh'],
			['type C:\\Tools\\llama-cpp\\.env', '.env']
		])('flags dangerous or sensitive command: %s', (command, expectedFlag) => {
			const result = evaluateShellCommand(command, policy, WIN_CWD);

			expect(result.action).toBe('ask');
			expect(result.flaggedReason).toContain(expectedFlag);
			expect(result.ruleSuggestion).toBeUndefined();
		});

		it.each([
			'echo hello > output.txt',
			'dir && echo done',
			'dir || echo fail',
			'dir; echo done',
			'echo $(whoami)',
			'Get-ChildItem | ForEach-Object { $_.Name }',
			'git -c core.sshCommand=evil status',
			'git branch -D feature',
			'find . -delete',
			'nvidia-smi -pl 150',
			'node -p 1+1'
		])('prompts on unsafe chaining, redirection, or flags: %s', (command) => {
			expect(evaluateShellCommand(command, policy, WIN_CWD).action).toBe('ask');
		});

		it('uses token boundaries so harmless words do not match denied patterns', () => {
			expect(evaluateShellCommand('findstr model notes.txt', policy, WIN_CWD).action).toBe(
				'allow'
			);
			expect(evaluateShellCommand('findstr inform notes.txt', policy, WIN_CWD).action).toBe(
				'allow'
			);
			expect(
				evaluateShellCommand(
					'findstr format notes.txt',
					{ ...policy, deniedShellPatterns: ['rm'] },
					WIN_CWD
				).action
			).toBe('allow');
			expect(evaluateShellCommand('findstr script notes.txt', policy, WIN_CWD).action).toBe(
				'allow'
			);
			expect(evaluateShellCommand('findstr internet notes.txt', policy, WIN_CWD).action).toBe(
				'allow'
			);
			expect(evaluateShellCommand('findstr word notes.txt', policy, WIN_CWD).action).toBe('allow');
		});

		it('respects user allowedShellPrefixes while still blocking chaining and denied patterns', () => {
			const custom = {
				...createDefaultToolAutoApprovalPolicy(),
				allowedShellPrefixes: ['pytest', 'npm test']
			};

			expect(evaluateShellCommand('pytest tests/unit', custom, WIN_CWD).action).toBe('allow');
			expect(evaluateShellCommand('npm test -- --run', custom, WIN_CWD).action).toBe('allow');
			expect(evaluateShellCommand('pytest && del foo.txt', custom, WIN_CWD).action).toBe('ask');
			expect(evaluateShellCommand('pytest > out.log', custom, WIN_CWD).action).toBe('ask');
			expect(evaluateShellCommand('pytest --version; rm -rf /', custom, WIN_CWD).action).toBe('ask');
		});

		it('suggests scoped prefixes for non-wrapper commands only', () => {
			const pytestRes = evaluateShellCommand('pytest tests/unit', policy, WIN_CWD);

			expect(pytestRes.action).toBe('ask');
			expect(pytestRes.ruleSuggestion).toEqual({
				kind: 'shell_prefix',
				label: '"pytest" commands',
				value: 'pytest'
			});

			const npmRes = evaluateShellCommand('npm run build', policy, WIN_CWD);

			expect(npmRes.ruleSuggestion).toEqual({
				kind: 'shell_prefix',
				label: '"npm run" commands',
				value: 'npm run'
			});

			const pyRes = evaluateShellCommand('python script.py', policy, WIN_CWD);

			expect(pyRes.ruleSuggestion).toBeUndefined();
		});
	});

	describe('file, background task, and MCP tools', () => {
		const policy = createDefaultToolAutoApprovalPolicy();

		it('handles read/search tools with sensitive paths and restrictReadsToCwd', () => {
			expect(
				evaluateToolAutoApproval({
					cwd: WIN_CWD,
					policy,
					rawArgs: json({ path: 'D:\\other\\notes.md' }),
					toolName: 'read_file'
				}).action
			).toBe('allow');

			expect(
				evaluateToolAutoApproval({
					cwd: WIN_CWD,
					policy,
					rawArgs: json({ path: 'C:\\Users\\example-user\\.env.local' }),
					toolName: 'read_file'
				})
			).toMatchObject({
				action: 'ask',
				flaggedReason: 'References sensitive path: ".env"'
			});

			const restricted = { ...policy, restrictReadsToCwd: true };

			expect(
				evaluateToolAutoApproval({
					cwd: WIN_CWD,
					policy: restricted,
					rawArgs: json({ path: 'src/app.ts' }),
					toolName: 'read_file'
				}).action
			).toBe('allow');

			expect(
				evaluateToolAutoApproval({
					cwd: WIN_CWD,
					policy: restricted,
					rawArgs: json({ path: '..\\outside.txt' }),
					toolName: 'grep_search'
				}).action
			).toBe('ask');
		});

		it('gates write_file and edit_file by default and scopes to cwd when enabled', () => {
			expect(
				evaluateToolAutoApproval({
					cwd: WIN_CWD,
					policy,
					rawArgs: json({ path: 'notes.md' }),
					toolName: 'write_file'
				}).action
			).toBe('ask');

			const writeInCwd = { ...policy, autoAllowWritesInCwd: true };

			expect(
				evaluateToolAutoApproval({
					cwd: WIN_CWD,
					policy: writeInCwd,
					rawArgs: json({ path: 'C:\\Tools\\llama-cpp\\notes.md' }),
					toolName: 'write_file'
				}).action
			).toBe('allow');

			expect(
				evaluateToolAutoApproval({
					cwd: WIN_CWD,
					policy: writeInCwd,
					rawArgs: json({ path: '..\\outside.md' }),
					toolName: 'edit_file'
				}).action
			).toBe('ask');

			expect(
				evaluateToolAutoApproval({
					cwd: undefined,
					policy: writeInCwd,
					rawArgs: json({ path: 'notes.md' }),
					toolName: 'write_file'
				}).action
			).toBe('ask');

			expect(
				evaluateToolAutoApproval({
					cwd: WIN_CWD,
					policy: writeInCwd,
					rawArgs: json({ path: 'C:\\Tools\\llama-cpp\\.env' }),
					toolName: 'write_file'
				})
			).toMatchObject({
				action: 'ask',
				flaggedReason: 'References sensitive path: ".env"'
			});
		});

		it('classifies rea_execute sub-tools accurately', () => {
			for (const name of [
				'search_strings',
				'procedure_pseudo_code',
				'binary_session',
				'binary_overview'
			]) {
				expect(
					evaluateToolAutoApproval({
						policy,
						rawArgs: json({ input: { pattern: '4000' }, name }),
						toolName: 'rea_execute'
					}).action
				).toBe('allow');
			}

			for (const name of [
				'open_binary',
				'reset_investigation',
				'import_evidence_bundle',
				'comment',
				'gdb_console',
				'execute_rizin_command',
				'instrument_with_frida',
				'capture_process_scenario',
				'push_adb_file',
				'annotate_native_function'
			]) {
				const res = evaluateToolAutoApproval({
					policy,
					rawArgs: json({ input: {}, name }),
					toolName: 'rea_execute'
				});

				expect(res.action).toBe('ask');
				expect(res.flaggedReason).toBe('Side-effect or live-execution REA action');
				expect(res.ruleSuggestion).toEqual({
					kind: 'mcp_subtool',
					label: `rea:${name}`,
					value: `rea:${name}`
				});
			}

			const extract = evaluateToolAutoApproval({
				policy,
				rawArgs: json({ input: { path: 'a.zip' }, name: 'extract_artifact' }),
				toolName: 'rea_execute'
			});

			expect(extract.action).toBe('ask');
			expect(extract.flaggedReason).toBeUndefined();

			const withExtract = { ...policy, allowedMcpSubTools: ['rea:extract_artifact'] };

			expect(
				evaluateToolAutoApproval({
					policy: withExtract,
					rawArgs: json({ input: { path: 'a.zip' }, name: 'extract_artifact' }),
					toolName: 'rea_execute'
				}).action
			).toBe('allow');

			expect(
				evaluateToolAutoApproval({
					policy,
					rawArgs: json({ input: {}, name: 'some_future_rea_tool' }),
					toolName: 'rea_execute'
				}).action
			).toBe('ask');
		});

		it('allows read-only background_task actions and prompts on stop', () => {
			expect(
				evaluateToolAutoApproval({
					policy,
					rawArgs: json({ action: 'list' }),
					toolName: 'background_task'
				}).action
			).toBe('allow');

			expect(
				evaluateToolAutoApproval({
					policy,
					rawArgs: json({ action: 'output' }),
					toolName: 'background_task'
				}).action
			).toBe('allow');

			expect(
				evaluateToolAutoApproval({
					policy,
					rawArgs: json({ action: 'stop' }),
					toolName: 'background_task'
				}).action
			).toBe('ask');
		});

		it('normalizes malformed stored policy safely', () => {
			const normalized = normalizeToolAutoApprovalPolicy({
				allowedShellPrefixes: ['  pytest ', 42, '', 'pytest'],
				enabled: 'yes'
			});

			expect(normalized.enabled).toBe(true);
			expect(normalized.allowedShellPrefixes).toEqual(['pytest']);
			expect(normalized.deniedShellPatterns.length).toBeGreaterThan(10);
			expect(normalized.autoAllowSkills).toBe(true);
			expect(normalized.autoAllowComputerReadOnly).toBe(true);
			expect(normalized.autoAllowComputerInput).toBe(false);
		});

		it('allows Skills MCP read-only tools by default and respects toggle', () => {
			for (const toolName of ['skills_search', 'skills_list', 'skills_read', 'skills_read_file']) {
				expect(evaluateToolAutoApproval({ policy, rawArgs: json({}), toolName }).action).toBe(
					'allow'
				);
			}

			const disabledPolicy = { ...policy, autoAllowSkills: false };

			expect(
				evaluateToolAutoApproval({ policy: disabledPolicy, rawArgs: json({}), toolName: 'skills_read' })
					.action
			).toBe('ask');
		});

		it('allows Computer Use inspection tools and prompts on input tools by default', () => {
			for (const toolName of [
				'computer_screenshot',
				'computer_list_windows',
				'computer_ui_tree',
				'computer_cursor_info',
				'computer_wait',
				'computer_find_apps',
				'computer_find_elements',
				'computer_inspect_element'
			]) {
				expect(evaluateToolAutoApproval({ policy, rawArgs: json({}), toolName }).action).toBe(
					'allow'
				);
			}

			for (const [toolName, shortName] of [
				['computer_click', 'click'],
				['computer_move', 'move'],
				['computer_drag', 'drag'],
				['computer_scroll', 'scroll'],
				['computer_type_text', 'type_text'],
				['computer_press_keys', 'press_keys'],
				['computer_focus_window', 'focus_window'],
				['computer_element_action', 'element_action'],
				['computer_launch_app', 'launch_app']
			] as const) {
				const res = evaluateToolAutoApproval({
					policy,
					rawArgs: json({ x: 500, y: 500 }),
					toolName
				});

				expect(res.action).toBe('ask');
				expect(res.flaggedReason).toBeTruthy();
				expect(res.detail).toContain(shortName);
				expect(res.ruleSuggestion).toEqual({
					kind: 'mcp_subtool',
					label: `computer:${shortName}`,
					value: `computer:${shortName}`
				});
			}
		});

		it('honors Computer Use toggles and scoped computer:* sub-tool rules', () => {
			const noReadPolicy = { ...policy, autoAllowComputerReadOnly: false };

			expect(
				evaluateToolAutoApproval({
					policy: noReadPolicy,
					rawArgs: json({ max_width: 1024 }),
					toolName: 'computer_screenshot'
				}).action
			).toBe('ask');

			const inputAllowedPolicy = { ...policy, autoAllowComputerInput: true };

			expect(
				evaluateToolAutoApproval({
					policy: inputAllowedPolicy,
					rawArgs: json({ x: 10, y: 20 }),
					toolName: 'computer_click'
				}).action
			).toBe('allow');

			const scopedPolicy = { ...policy, allowedMcpSubTools: ['computer:click'] };

			expect(
				evaluateToolAutoApproval({
					policy: scopedPolicy,
					rawArgs: json({ x: 10, y: 20 }),
					toolName: 'computer_click'
				}).action
			).toBe('allow');

			expect(
				evaluateToolAutoApproval({
					policy: scopedPolicy,
					rawArgs: json({ text: 'hello' }),
					toolName: 'computer_type_text'
				}).action
			).toBe('ask');
		});

		it('keeps starting an app separate from the mouse and keyboard toggle', () => {
			const evaluate = (overrides: Partial<typeof policy>, toolName: string) =>
				evaluateToolAutoApproval({
					policy: { ...policy, ...overrides },
					rawArgs: json({ app: 'Calculator' }),
					toolName
				}).action;

			expect(evaluate({ autoAllowComputerInput: true }, 'computer_element_action')).toBe('allow');
			expect(evaluate({ autoAllowComputerInput: true }, 'computer_launch_app')).toBe('ask');
			expect(
				evaluate({ allowedMcpSubTools: ['computer:launch_app'] }, 'computer_launch_app')
			).toBe('allow');
			expect(
				evaluate({ allowedMcpSubTools: ['computer:element_action'] }, 'computer_launch_app')
			).toBe('ask');
			expect(evaluate({ autoAllowComputerReadOnly: false }, 'computer_find_elements')).toBe('ask');
			// An unknown computer tool is never treated as a read.
			expect(evaluate({}, 'computer_something_new')).toBe('ask');
		});

		it('handles Tor Browser read-only and interactive tools with scoped rules', () => {
			for (const toolName of [
				'tor_browser_goto',
				'tor_browser_extract',
				'tor_browser_elements',
				'tor_browser_screenshot',
				'tor_browser_scroll',
				'tor_browser_navigate',
				'tor_browser_tabs'
			]) {
				const res = evaluateToolAutoApproval({ policy, rawArgs: json({ url: 'https://example.com' }), toolName });

				expect(res.action).toBe('ask');
				expect(res.ruleSuggestion?.kind).toBe('mcp_subtool');
			}

			const readOn = { ...policy, autoAllowTorReadOnly: true };

			expect(
				evaluateToolAutoApproval({
					policy: readOn,
					rawArgs: json({ url: 'https://example.com' }),
					toolName: 'tor_browser_goto'
				}).action
			).toBe('allow');

			const clickDefault = evaluateToolAutoApproval({
				policy: readOn,
				rawArgs: json({ ref: 1 }),
				toolName: 'tor_browser_click'
			});

			expect(clickDefault.action).toBe('ask');
			expect(clickDefault.flaggedReason).toBeTruthy();
			expect(clickDefault.ruleSuggestion).toEqual({
				kind: 'mcp_subtool',
				label: 'tor_browser:click',
				value: 'tor_browser:click'
			});

			const scoped = { ...readOn, allowedMcpSubTools: ['tor_browser:click'] };

			expect(
				evaluateToolAutoApproval({ policy: scoped, rawArgs: json({ ref: 1 }), toolName: 'tor_browser_click' })
					.action
			).toBe('allow');
			expect(
				evaluateToolAutoApproval({ policy: scoped, rawArgs: json({ text: 'abc' }), toolName: 'tor_browser_type' })
					.action
			).toBe('ask');

			const interactiveOn = { ...policy, autoAllowTorBrowserInteractive: true };

			expect(
				evaluateToolAutoApproval({
					policy: interactiveOn,
					rawArgs: json({}),
					toolName: 'tor_browser_new_identity'
				}).action
			).toBe('allow');
		});

		it('handles agent store safe read-only tools (artifact_list, artifact_inspect, memory_recall)', () => {
			const policy = createDefaultToolAutoApprovalPolicy();
			const disabled = { ...policy, autoAllowSafeReads: false };

			for (const toolName of ['artifact_list', 'artifact_inspect', 'memory_recall']) {
				expect(evaluateToolAutoApproval({ policy, rawArgs: json({}), toolName })).toEqual({
					action: 'allow',
					reason: 'Safe read-only agent store tool'
				});
				expect(evaluateToolAutoApproval({ policy: disabled, rawArgs: json({}), toolName })).toEqual({
					action: 'ask',
					reason: 'Read auto-approval disabled'
				});
			}
		});
	});

	describe('permissionsStore.evaluateToolCall modes', () => {
		beforeEach(() => {
			permissionsStore.resetPolicy();
		});

		it('respects ASK, AUTO, and BYPASS modes', () => {
			const askRes = permissionsStore.evaluateToolCall({
				key: 'server:exec_shell_command',
				mode: ToolPermissionMode.ASK,
				rawArgs: json({ command: 'del foo.txt' }),
				toolName: 'exec_shell_command'
			});

			expect(askRes.action).toBe('ask');
			expect(askRes.flaggedReason).toContain('del');
			expect(askRes.ruleSuggestion).toBeUndefined();

			const autoRes = permissionsStore.evaluateToolCall({
				key: 'server:exec_shell_command',
				mode: ToolPermissionMode.AUTO,
				rawArgs: json({ command: 'git status' }),
				toolName: 'exec_shell_command'
			});

			expect(autoRes.action).toBe('allow');

			const bypassRes = permissionsStore.evaluateToolCall({
				key: 'server:exec_shell_command',
				mode: ToolPermissionMode.BYPASS,
				rawArgs: json({ command: 'del foo.txt' }),
				toolName: 'exec_shell_command'
			});

			expect(bypassRes.action).toBe('allow');
		});
	});
});

describe('a chain of commands in a run', () => {
	const policy = createDefaultToolAutoApprovalPolicy();
	const CWD = 'C:\\Users\\me\\src\\proj';
	const check = (command: string, runPrefixes: string[] = [], cwd = CWD) =>
		evaluateShellCommand(command, policy, cwd, { chains: true, runPrefixes });

	it.each([
		'cd C:\\Users\\me\\src\\Some-Repo && type plugins\\api\\Storage.ts & echo ==== & type plugins\\api\\Files.ts | more +0',
		'cd src && dir /b',
		'cd /d D:\\other && git status',
		'cd "C:\\Program Files" && dir',
		'cd.. & dir',
		'chdir ..\\lib && findstr /n "a & b" x.ts',
		'git status && git diff 2>&1 | more',
		'dir x 2>nul || echo none',
		'type a.ts & echo. & type b.ts',
		'"C:\\Program Files\\Git\\cmd\\git.exe" status && dir',
		'git --version',
		'cd',
		'dir'
	])('runs what only reads: %s', (command) => {
		expect(check(command).action).toBe('allow');
		expect(needsNoLocalProgram(command)).toBe(true);
	});

	it.each([
		// one part that does more is enough
		'dir & del a.txt',
		'dir && del a.txt',
		'dir || del a.txt',
		'dir&del a.txt',
		'type a | more & rmdir /s /q x',
		'cd src && npm test',
		'type a & copy a b',
		'dir & start x',
		'dir & call x.bat',
		'dir & if exist a type b',
		// what cmd reads in another way than it looks
		'type a & (del b)',
		'type a & %COMSPEC% /c x',
		'type a & !x!',
		'type a & d^el b',
		'dir\ndel a',
		'type a & echo x > b',
		'type a & more < b',
		"type a & echo 'x & copy a b'",
		'type "a & copy a b',
		'type "a\\" & copy a b"',
		'dir &',
		'& dir',
		'dir &&& dir',
		'dir &| more',
		'cmd /c "dir & copy a b"',
		// a program that only has the name of a known one
		'cd src && tools\\git status',
		'tools\\git.exe status',
		'.\\more.com a',
		'C:\\Users\\me\\findstr.exe x',
		'"C:\\Program Files\\..\\Users\\me\\git.exe" status',
		// places
		'cd C:\\Users\\me\\.ssh && type config',
		'cd C:\\Users\\me & cd .ssh & dir',
		'cd C:\\Users\\me\\.ss* && type config',
		'cd C:\\Users\\me\\SSH~1 && type config',
		'cd C:\\Users\\me\\AppData && cd Roaming && type Microsoft\\x',
		'cd C:\\Windows && type System32\\config',
		'cd nowhere & cd C:\\Windows & cd nowhere & type System32\\x',
		'cd \\\\host\\share && dir',
		'dir & type \\\\host\\share\\x',
		'cd src && type .env',
		'cd src && powershell -Command "Remove-Item a"',
		'dir && curl http://x',
		// a reading command that writes or starts something
		'sort a.txt /output b.txt',
		'sort -ro b.txt a.txt',
		'git diff --outpu=x',
		'uniq a.txt b.txt',
		'fd -Hx node',
		'rg --hostname-bin=x.exe a',
		'dumpbin /all /out:x a.exe',
		'git status && git push'
	])('asks about: %s', (command) => {
		expect(check(command).action).toBe('ask');
	});

	it('knows when a program of the folder may be meant', () => {
		expect(needsNoLocalProgram('mkdir a & git status')).toBe(true);
		expect(needsNoLocalProgram('build.bat')).toBe(false);
		expect(needsNoLocalProgram('git status && npm test')).toBe(false);
		expect(needsNoLocalProgram('echo x > a & git status')).toBe(false);
	});

	it('offers what would be enough, and then does not ask again', () => {
		const first = check('cd src && npm test 2>&1 | more');

		expect(first.runPrefixes).toEqual(['npm test']);
		expect(check('cd src && npm test 2>&1 | more', first.runPrefixes).action).toBe('allow');
		expect(check('npm test -- --run x', first.runPrefixes).action).toBe('allow');
		expect(check('npm test & python a.py', first.runPrefixes).runPrefixes).toEqual(['python']);
		expect(check('npm run build -- x').runPrefixes).toEqual(['npm run build']);
		expect(check('npm run deploy', ['npm run build']).action).toBe('ask');
		expect(check('git add a.ts').runPrefixes).toEqual(['git add']);
		expect(check('python a.py').runPrefixes).toEqual(['python']);
		expect(check('mkdir a && copy x a').runPrefixes).toEqual(['mkdir', 'copy']);
	});

	it('an allowed beginning covers only its own command', () => {
		for (const command of [
			'npm testing',
			'npm install x',
			'npm test & del a',
			'npm test & copy a b',
			'npm test | node x.js',
			'npm test > out.txt',
			'npm test && type .env',
			'python -c "x"'
		]) {
			expect(check(command, ['npm test', 'python']).action, command).toBe('ask');
		}
	});

	it.each([
		'del a',
		'git push',
		'git -C x push',
		'npm --prefix x run y',
		'powershell -File x.ps1',
		'cmd /k x',
		'call x.bat',
		'start x',
		'wsl ls',
		'cmd/c x.bat',
		'@cmd /c x.bat',
		'del/q a',
		'dir & del/q a',
		'dir & rd/s x',
		'pushd C:\\x',
		'npm run',
		'git restore .',
		'git stash drop',
		'git branch -D x',
		'git config core.pager x',
		'npm publish',
		'npm uninstall x',
		'npm.cmd publish',
		'docker run x',
		'gh repo delete x',
		'robocopy a b /mir',
		'dir > a.txt',
		'dir | python x.py',
		'cd src && type .env'
	])('offers nothing for the whole run for: %s', (command) => {
		expect(check(command).action).toBe('ask');
		expect(check(command).runPrefixes).toBeUndefined();
	});

	it('leaves chains to be asked about where they are not judged part by part', () => {
		expect(evaluateShellCommand('cd src && dir', policy, CWD).action).toBe('ask');
	});
});
