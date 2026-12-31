<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { ChevronDown, ChevronRight, Plus, RotateCcw, ShieldCheck, X } from '@lucide/svelte';
	import SettingsGroup from '#lib/components/app/settings/SettingsGroup.svelte';
	import { permissionsStore } from '#lib/stores/permissions.svelte.ts';
	import type { ToolAutoApprovalPolicy } from '#lib/utils/tool-permission-policy.ts';

	const policy = $derived(permissionsStore.policy);

	let newShellPrefix = $state('');
	let newMcpSubTool = $state('');
	let newDeniedPattern = $state('');
	let newSensitivePattern = $state('');
	let blocklistsOpen = $state(false);

	type BooleanPolicyKey = {
		[K in keyof ToolAutoApprovalPolicy]: ToolAutoApprovalPolicy[K] extends boolean ? K : never;
	}[keyof ToolAutoApprovalPolicy];

	const ruleToggles: Array<{
		key: Exclude<BooleanPolicyKey, 'enabled'>;
		label: string;
		description: string;
	}> = [
		{
			key: 'autoAllowSafeReads',
			label: 'Safe read-only tools',
			description: 'Allow read_file, file_glob_search, grep_search, and get_info (sensitive paths still prompt).'
		},
		{
			key: 'restrictReadsToCwd',
			label: 'Restrict reads to working directory',
			description: 'When enabled, read/search calls outside the conversation cwd require approval.'
		},
		{
			key: 'autoAllowWritesInCwd',
			label: 'Allow file writes inside working directory',
			description: 'Auto-allow write_file and edit_file only when the target stays inside cwd (blocks .. escapes and sensitive paths). In Agent mode also simple PowerShell writes there, which have no undo; deleting, moving and renaming still prompt.'
		},
		{
			key: 'autoAllowReadOnlyShell',
			label: 'Read-only shell commands',
			description: 'Allow non-destructive inspection commands & pipelines (no chaining, redirection, or substitution). In Agent mode also chains of them, and PowerShell that only reads inside the working directory.'
		},
		{
			key: 'autoAllowStaticRea',
			label: 'Static REA reverse-engineering',
			description: 'Allow rea_search/describe/page and static read-only rea_execute sub-tools (live execution & mutations still prompt).'
		},
		{
			key: 'autoAllowBraveSearch',
			label: 'Brave Search MCP tools',
			description: 'Auto-allow brave_search, brave_describe, brave_page, and brave_execute.'
		},
		{
			key: 'autoAllowTorReadOnly',
			label: 'Tor MCP & read-only browser tools',
			description: 'Auto-allow tor_search/describe/page, tor_execute, and read-only tor_browser_* navigation/inspection.'
		},
		{
			key: 'autoAllowTorBrowserInteractive',
			label: 'Tor Browser: clicks, typing & identity reset',
			description: 'Auto-allow interactive clicks, form typing, dropdown selection, and circuit resets in the Tor browser (off by default).'
		},
		{
			key: 'autoAllowBackgroundTaskRead',
			label: 'Read-only background task queries',
			description: 'Auto-allow background_task list and output actions (stop still prompts).'
		},
		{
			key: 'autoAllowSkills',
			label: 'Skills MCP tools (SKILL.md)',
			description: 'Auto-allow on-demand skill search and reading (skills_search, skills_list, skills_read, skills_read_file).'
		},
		{
			key: 'autoAllowComputerReadOnly',
			label: 'Computer Use: screen & UI inspection',
			description: 'Auto-allow read-only desktop screenshots, app and window lists, element search and inspection, UI tree, cursor info, and wait.'
		},
		{
			key: 'autoAllowComputerInput',
			label: 'Computer Use: mouse, keyboard & app controls',
			description: 'Auto-allow clicks, drags, scrolling, typing, hotkeys, focusing windows, and changing controls inside apps without prompting (off by default). Starting an app still asks unless you allow computer:launch_app.'
		}
	];

	function addShellPrefix() {
		if (!newShellPrefix.trim()) return;

		permissionsStore.allowShellPrefix(newShellPrefix);
		newShellPrefix = '';
	}

	function addMcpSubTool() {
		if (!newMcpSubTool.trim()) return;

		permissionsStore.allowMcpSubTool(newMcpSubTool);
		newMcpSubTool = '';
	}

	function addDeniedPattern() {
		if (!newDeniedPattern.trim()) return;

		permissionsStore.addDeniedShellPattern(newDeniedPattern);
		newDeniedPattern = '';
	}

	function addSensitivePattern() {
		if (!newSensitivePattern.trim()) return;

		permissionsStore.addSensitivePathPattern(newSensitivePattern);
		newSensitivePattern = '';
	}
</script>

<SettingsGroup title="Smart auto-approval">
	<div class="space-y-4">
		<div class="flex items-start justify-between gap-4">
			<div class="space-y-1">
				<div class="flex items-center gap-1.5 text-body-sm font-medium">
					<ShieldCheck class="size-icon-sm text-muted-foreground" />
					<span>Enable smart auto-approval rules</span>
				</div>

				<p class="text-caption text-muted-foreground">
					Applies in <span class="font-medium">Auto</span> mode only. <span class="font-medium">Always ask</span>
					overrides all rules, and safety blocklists always prompt.
				</p>
			</div>

			<Switch
				checked={policy.enabled}
				onCheckedChange={(checked) => permissionsStore.updatePolicy({ enabled: checked })}
			/>
		</div>

		<div class={['space-y-3 border-t border-border/50 pt-3', !policy.enabled && 'opacity-50']}>
			{#each ruleToggles as toggle (toggle.key)}
				<div class="flex items-start justify-between gap-4">
					<div class="space-y-0.5">
						<div class="text-body-sm font-medium">{toggle.label}</div>

						<p class="text-caption text-muted-foreground">{toggle.description}</p>
					</div>

					<Switch
						checked={policy[toggle.key]}
						disabled={!policy.enabled}
						onCheckedChange={(checked) =>
							permissionsStore.updatePolicy({ [toggle.key]: checked })}
					/>
				</div>
			{/each}
		</div>

		<div class="space-y-3 border-t border-border/50 pt-3">
			<div class="space-y-1.5">
				<div class="text-body-sm font-medium">Allowed shell prefixes</div>

				<p class="text-caption text-muted-foreground">
					Extra command prefixes allowed without prompting (still checked against blocklists and chaining rules).
				</p>

				<div class="flex flex-wrap gap-1.5">
					{#each policy.allowedShellPrefixes as prefix (prefix)}
						<span
							class="inline-flex items-center gap-1 rounded-md border border-border bg-muted/50 px-2 py-0.5 font-mono text-caption"
						>
							{prefix}
							<button
								aria-label="Remove shell prefix {prefix}"
								class="text-muted-foreground hover:text-foreground"
								onclick={() => permissionsStore.removeShellPrefix(prefix)}
								type="button"
							>
								<X class="size-3" />
							</button>
						</span>
					{:else}
						<span class="text-caption text-muted-foreground">None configured.</span>
					{/each}
				</div>

				<form
					class="flex gap-2"
					onsubmit={(event) => {
						event.preventDefault();
						addShellPrefix();
					}}
				>
					<Input
						bind:value={newShellPrefix}
						class="h-8 font-mono text-caption"
						placeholder="e.g. npm test"
					/>
					<Button size="sm" type="submit" variant="outline">
						<Plus class="size-icon-sm" />
						Add
					</Button>
				</form>
			</div>

			<div class="space-y-1.5">
				<div class="text-body-sm font-medium">Allowed MCP sub-tools</div>

				<p class="text-caption text-muted-foreground">
					Scoped proxy rules in <span class="font-mono">server:subtool</span> format (for example <span class="font-mono">rea:extract_artifact</span>).
				</p>

				<div class="flex flex-wrap gap-1.5">
					{#each policy.allowedMcpSubTools as rule (rule)}
						<span
							class="inline-flex items-center gap-1 rounded-md border border-border bg-muted/50 px-2 py-0.5 font-mono text-caption"
						>
							{rule}
							<button
								aria-label="Remove MCP sub-tool {rule}"
								class="text-muted-foreground hover:text-foreground"
								onclick={() => permissionsStore.removeMcpSubTool(rule)}
								type="button"
							>
								<X class="size-3" />
							</button>
						</span>
					{:else}
						<span class="text-caption text-muted-foreground">None configured.</span>
					{/each}
				</div>

				<form
					class="flex gap-2"
					onsubmit={(event) => {
						event.preventDefault();
						addMcpSubTool();
					}}
				>
					<Input
						bind:value={newMcpSubTool}
						class="h-8 font-mono text-caption"
						placeholder="e.g. rea:extract_artifact"
					/>
					<Button size="sm" type="submit" variant="outline">
						<Plus class="size-icon-sm" />
						Add
					</Button>
				</form>
			</div>
		</div>

		<Collapsible.Root bind:open={blocklistsOpen} class="border-t border-border/50 pt-3">
			<Collapsible.Trigger
				class="flex w-full items-center gap-1.5 text-body-sm font-medium text-muted-foreground hover:text-foreground"
			>
				{#if blocklistsOpen}
					<ChevronDown class="size-icon-sm shrink-0" />
				{:else}
					<ChevronRight class="size-icon-sm shrink-0" />
				{/if}
				<span>Safety blocklists</span>
				<span class="ml-auto text-caption tabular-nums">
					{policy.deniedShellPatterns.length} shell · {policy.sensitivePathPatterns.length} paths
				</span>
			</Collapsible.Trigger>

			<Collapsible.Content class="space-y-4 pt-3">
				<div class="space-y-1.5">
					<div class="text-body-sm font-medium">Denied shell patterns</div>

					<p class="text-caption text-muted-foreground">
						Commands matching these tokens always prompt with a warning banner and cannot be added as a prefix rule.
					</p>

					<div class="flex max-h-40 flex-wrap gap-1.5 overflow-auto">
						{#each policy.deniedShellPatterns as pattern (pattern)}
							<span
								class="inline-flex items-center gap-1 rounded-md border border-border bg-muted/50 px-2 py-0.5 font-mono text-caption"
							>
								{pattern}
								<button
									aria-label="Remove denied shell pattern {pattern}"
									class="text-muted-foreground hover:text-foreground"
									onclick={() => permissionsStore.removeDeniedShellPattern(pattern)}
									type="button"
								>
									<X class="size-3" />
								</button>
							</span>
						{/each}
					</div>

					<form
						class="flex gap-2"
						onsubmit={(event) => {
							event.preventDefault();
							addDeniedPattern();
						}}
					>
						<Input
							bind:value={newDeniedPattern}
							class="h-8 font-mono text-caption"
							placeholder="Add shell pattern"
						/>
						<Button size="sm" type="submit" variant="outline">
							<Plus class="size-icon-sm" />
							Add
						</Button>
					</form>
				</div>

				<div class="space-y-1.5">
					<div class="text-body-sm font-medium">Sensitive path patterns</div>

					<p class="text-caption text-muted-foreground">
						File reads, writes, and shell commands referencing these paths always prompt.
					</p>

					<div class="flex max-h-40 flex-wrap gap-1.5 overflow-auto">
						{#each policy.sensitivePathPatterns as pattern (pattern)}
							<span
								class="inline-flex items-center gap-1 rounded-md border border-border bg-muted/50 px-2 py-0.5 font-mono text-caption"
							>
								{pattern}
								<button
									aria-label="Remove sensitive path pattern {pattern}"
									class="text-muted-foreground hover:text-foreground"
									onclick={() => permissionsStore.removeSensitivePathPattern(pattern)}
									type="button"
								>
									<X class="size-3" />
								</button>
							</span>
						{/each}
					</div>

					<form
						class="flex gap-2"
						onsubmit={(event) => {
							event.preventDefault();
							addSensitivePattern();
						}}
					>
						<Input
							bind:value={newSensitivePattern}
							class="h-8 font-mono text-caption"
							placeholder="Add path pattern"
						/>
						<Button size="sm" type="submit" variant="outline">
							<Plus class="size-icon-sm" />
							Add
						</Button>
					</form>
				</div>

				<div class="flex justify-end pt-1">
					<Button onclick={() => permissionsStore.resetPolicy()} size="sm" variant="outline">
						<RotateCcw class="size-icon-sm" />
						Reset rules to defaults
					</Button>
				</div>
			</Collapsible.Content>
		</Collapsible.Root>
	</div>
</SettingsGroup>
