/**
 * permissionsStore - Allowed tool permissions
 *
 * Owns the set of tools the user has permanently allowed and the
 * argument-aware smart auto-approval policy, persisted to localStorage.
 * The agentic loop's permission gates consult it to run safe calls
 * without prompting.
 */

import {
	ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY,
	TOOL_AUTO_APPROVAL_POLICY_LOCALSTORAGE_KEY,
	TOOL_PERMISSION_MODE_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import { ToolPermissionMode } from '#lib/enums/index.ts';
import {
	createDefaultToolAutoApprovalPolicy,
	evaluateToolAutoApproval,
	normalizeToolAutoApprovalPolicy,
	type ToolAutoApprovalPolicy,
	type ToolPolicyEvaluation
} from '#lib/utils/tool-permission-policy.ts';
import { browser } from '$app/env';
import { SvelteSet } from 'svelte/reactivity';

function addUniqueCaseInsensitive(list: string[], value: string): string[] {
	const trimmed = value.trim();

	if (!trimmed) return list;

	const lower = trimmed.toLowerCase();

	if (list.some((item) => item.toLowerCase() === lower)) return list;

	return [...list, trimmed];
}

function removeCaseInsensitive(list: string[], value: string): string[] {
	const lower = value.trim().toLowerCase();

	return list.filter((item) => item.toLowerCase() !== lower);
}

class PermissionsStore {
	private _mode = $state(ToolPermissionMode.AUTO);
	private _policy = $state<ToolAutoApprovalPolicy>(createDefaultToolAutoApprovalPolicy());
	private _tools = $state(new SvelteSet<string>());

	/** When a tool call waits for the user's approval. */
	get mode(): ToolPermissionMode {
		return this._mode;
	}

	/** Argument-aware smart auto-approval policy (active in AUTO mode). */
	get policy(): ToolAutoApprovalPolicy {
		return this._policy;
	}

	get tools(): ReadonlySet<string> {
		return this._tools;
	}

	addDeniedShellPattern(pattern: string): void {
		const next = addUniqueCaseInsensitive(this._policy.deniedShellPatterns, pattern);

		if (next === this._policy.deniedShellPatterns) return;

		this.updatePolicy({ deniedShellPatterns: next });
	}

	addSensitivePathPattern(pattern: string): void {
		const next = addUniqueCaseInsensitive(this._policy.sensitivePathPatterns, pattern);

		if (next === this._policy.sensitivePathPatterns) return;

		this.updatePolicy({ sensitivePathPatterns: next });
	}

	allowMcpSubTool(rule: string): void {
		const next = addUniqueCaseInsensitive(this._policy.allowedMcpSubTools, rule);

		if (next === this._policy.allowedMcpSubTools) return;

		this.updatePolicy({ allowedMcpSubTools: next });
	}

	allowShellPrefix(prefix: string): void {
		const next = addUniqueCaseInsensitive(this._policy.allowedShellPrefixes, prefix);

		if (next === this._policy.allowedShellPrefixes) return;

		this.updatePolicy({ allowedShellPrefixes: next });
	}

	allowTool(key: string): void {
		this._tools.add(key);
		this.persist();
	}

	allowTools(keys: string[]): void {
		for (const key of keys) this._tools.add(key);
		this.persist();
	}

	/** Evaluate whether a tool call runs automatically or prompts the user. */
	evaluateToolCall(params: {
		key: string | null;
		toolName: string;
		rawArgs?: string;
		cwd?: string;
		mode?: ToolPermissionMode;
	}): ToolPolicyEvaluation {
		const effectiveMode = params.mode ?? this._mode;

		if (effectiveMode === ToolPermissionMode.BYPASS) {
			return { action: 'allow', reason: 'Bypass mode' };
		}

		if (effectiveMode === ToolPermissionMode.ASK) {
			const inspection = evaluateToolAutoApproval({
				cwd: params.cwd,
				policy: this._policy,
				rawArgs: params.rawArgs,
				toolName: params.toolName
			});

			return {
				action: 'ask',
				...(inspection.detail ? { detail: inspection.detail } : {}),
				...(inspection.flaggedReason ? { flaggedReason: inspection.flaggedReason } : {}),
				reason: 'Always ask mode'
			};
		}

		if (this.runsWithoutAsking(params.key, effectiveMode)) {
			const inspection = evaluateToolAutoApproval({
				cwd: params.cwd,
				policy: this._policy,
				rawArgs: params.rawArgs,
				toolName: params.toolName
			});

			if (inspection.flaggedReason) {
				return {
					action: 'ask',
					...(inspection.detail ? { detail: inspection.detail } : {}),
					flaggedReason: inspection.flaggedReason,
					reason: inspection.reason
				};
			}

			return { action: 'allow', reason: 'Tool always allowed' };
		}

		return evaluateToolAutoApproval({
			cwd: params.cwd,
			policy: this._policy,
			rawArgs: params.rawArgs,
			toolName: params.toolName
		});
	}

	hasTool(key: string): boolean {
		return this._tools.has(key);
	}

	/**
	 * Load persisted permissions. Called by initStores() after migrations
	 * have run.
	 */
	initialize(): void {
		// browser-only init: skip on SSR to avoid localStorage side effects
		if (!browser) return;

		try {
			const mode = localStorage.getItem(TOOL_PERMISSION_MODE_LOCALSTORAGE_KEY);

			if (Object.values(ToolPermissionMode).includes(mode as ToolPermissionMode)) {
				this._mode = mode as ToolPermissionMode;
			}

			const stored = localStorage.getItem(ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY);

			if (stored) {
				for (const name of JSON.parse(stored) as string[]) {
					if (typeof name === 'string') this._tools.add(name);
				}
			}

			const storedPolicy = localStorage.getItem(TOOL_AUTO_APPROVAL_POLICY_LOCALSTORAGE_KEY);

			if (storedPolicy) {
				this._policy = normalizeToolAutoApprovalPolicy(JSON.parse(storedPolicy));
			}
		} catch (err) {
			console.error(
				`Failed to load permissions from localStorage ("${ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY}"):`,
				err
			);
		}
	}

	removeDeniedShellPattern(pattern: string): void {
		this.updatePolicy({
			deniedShellPatterns: removeCaseInsensitive(this._policy.deniedShellPatterns, pattern)
		});
	}

	removeMcpSubTool(rule: string): void {
		this.updatePolicy({
			allowedMcpSubTools: removeCaseInsensitive(this._policy.allowedMcpSubTools, rule)
		});
	}

	removeSensitivePathPattern(pattern: string): void {
		this.updatePolicy({
			sensitivePathPatterns: removeCaseInsensitive(this._policy.sensitivePathPatterns, pattern)
		});
	}

	removeShellPrefix(prefix: string): void {
		this.updatePolicy({
			allowedShellPrefixes: removeCaseInsensitive(this._policy.allowedShellPrefixes, prefix)
		});
	}

	resetPolicy(): void {
		this._policy = createDefaultToolAutoApprovalPolicy();
		this.persistPolicy();
	}

	revokeTool(key: string): void {
		this._tools.delete(key);
		this.persist();
	}

	/** Whether a call of the tool runs without asking, under the given mode. */
	runsWithoutAsking(key: string | null, mode: ToolPermissionMode = this._mode): boolean {
		if (mode === ToolPermissionMode.BYPASS) return true;

		if (mode === ToolPermissionMode.ASK) return false;

		return !!key && this.hasTool(key);
	}

	setMode(mode: ToolPermissionMode): void {
		this._mode = mode;

		try {
			localStorage.setItem(TOOL_PERMISSION_MODE_LOCALSTORAGE_KEY, mode);
		} catch (err) {
			console.error(`Failed to persist ("${TOOL_PERMISSION_MODE_LOCALSTORAGE_KEY}"):`, err);
		}
	}

	updatePolicy(patch: Partial<ToolAutoApprovalPolicy>): void {
		this._policy = normalizeToolAutoApprovalPolicy({
			...this._policy,
			...patch
		});
		this.persistPolicy();
	}

	private persist(): void {
		try {
			localStorage.setItem(ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY, JSON.stringify([...this._tools]));
		} catch (err) {
			console.error(
				`Failed to persist to localStorage ("${ALWAYS_ALLOWED_TOOLS_LOCALSTORAGE_KEY}"):`,
				err
			);
		}
	}

	private persistPolicy(): void {
		if (!browser) return;

		try {
			localStorage.setItem(
				TOOL_AUTO_APPROVAL_POLICY_LOCALSTORAGE_KEY,
				JSON.stringify(this._policy)
			);
		} catch (err) {
			console.error(
				`Failed to persist to localStorage ("${TOOL_AUTO_APPROVAL_POLICY_LOCALSTORAGE_KEY}"):`,
				err
			);
		}
	}
}

export const permissionsStore = new PermissionsStore();
