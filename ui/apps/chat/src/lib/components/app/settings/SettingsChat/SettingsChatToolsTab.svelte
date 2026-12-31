<script lang="ts">
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import * as Collapsible from '@ggml-org/llama-ui/ui/collapsible';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { ChevronDown, ChevronRight, RefreshCw, Server, ShieldCheck } from '@lucide/svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import type { DesktopProfile } from '#lib/services/agent-service.client.ts';
	import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
	import { onMount } from 'svelte';
	import { TruncatedText } from '#lib/components/app/index.ts';
	import {
		ICON_CLASS_DEFAULT,
		TOOL_ENVIRONMENT_UI,
		TOOL_SETTINGS_TEXT,
		TOOL_SHOWN_ARG_PICK
	} from '#lib/constants/index.ts';
	import { toolEnvironment, useToolSettings } from '#lib/hooks/use-tool-settings.svelte.ts';
	import { conversationsStore, permissionsStore, toolsStore } from '#lib/stores/index.ts';
	import { getToolArgNames, getToolDisplay } from '#lib/utils/index.ts';
	import { SvelteSet } from 'svelte/reactivity';

	const toolSettings = useToolSettings();

	const PROVIDER_GROUP_LABELS: Record<string, string> = {
		coding_search: 'Coding & Search',
		testing_compute: 'Testing & Computation',
		browser_research: 'Browser & Research',
		documents_knowledge: 'Documents & Knowledge',
		optional_integrations: 'Optional Integrations (disabled by default)'
	};
	const PROVIDER_GROUPS = [
		'coding_search',
		'testing_compute',
		'browser_research',
		'documents_knowledge',
		'optional_integrations'
	] as const;

	const DESKTOP_PROFILE_HINTS: Record<DesktopProfile, string> = {
		adaptive: 'looks once after each action that needs it, with smaller pictures.',
		precision: 'looks after every action, with large, sharp pictures. Slowest.',
		standard: 'looks only when the model asks, with full-size pictures. As before.',
		turbo: 'looks after every action in the same step, with smaller pictures.'
	};

	let expandedGroups = new SvelteSet<string>();
	let mcpDiagOpen = $state(false);
	let mcpRefreshing = $state(false);
	let testingProviderId = $state<string | null>(null);
	let secretDrafts = $state<Record<string, string>>({});
	let savingSecretKey = $state<string | null>(null);
	const mcpInfo = $derived(managedAgentStore.mcpStatus ?? managedAgentStore.health?.mcp ?? null);
	const providersList = $derived(managedAgentStore.providers);
	let groups = $derived(toolSettings.groups);

	onMount(() => {
		void managedAgentStore.checkHealth().then((h) => {
			if (h) {
				void managedAgentStore.refreshMcpStatus();
				void managedAgentStore.loadProviders();
			}
		});
	});

	async function handleReconnectMcp() {
		mcpRefreshing = true;
		try {
			await managedAgentStore.reconnectMcp();
			await managedAgentStore.loadProviders();
		} finally {
			mcpRefreshing = false;
		}
	}

	async function handleTestProvider(id: string) {
		testingProviderId = id;
		try {
			await managedAgentStore.testProvider(id);
		} finally {
			testingProviderId = null;
		}
	}

	async function handleSaveSecret(providerId: string, key: string) {
		const val = (secretDrafts[key] ?? '').trim();
		if (!val) return;
		savingSecretKey = key;
		try {
			const ok = await managedAgentStore.setProviderSecret(providerId, key, val);
			if (ok) {
				secretDrafts = { ...secretDrafts, [key]: '' };
			}
		} finally {
			savingSecretKey = null;
		}
	}

	function statusTone(label: string): string {
		if (label === 'live-tested') return 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300';
		if (label === 'fixture-tested') return 'bg-sky-500/15 text-sky-700 dark:text-sky-300';
		if (label === 'needs-setup') return 'bg-amber-500/15 text-amber-700 dark:text-amber-300';
		return 'bg-muted text-muted-foreground';
	}
	const policy = $derived(permissionsStore.policy);
	const policySummary = $derived.by(() => {
		if (!policy.enabled) return 'Off — prompting per tool';

		const active: string[] = [];

		if (policy.autoAllowSafeReads) active.push(policy.restrictReadsToCwd ? 'reads (cwd)' : 'reads');
		if (policy.autoAllowWritesInCwd) active.push('writes (cwd)');
		if (policy.autoAllowReadOnlyShell) active.push('ro shell');
		if (policy.autoAllowStaticRea) active.push('static REA');
		if (policy.autoAllowBraveSearch) active.push('Brave');
		if (policy.autoAllowTorReadOnly) active.push('Tor');
		if (policy.autoAllowTorBrowserInteractive) active.push('Tor interactive');
		if (policy.autoAllowBackgroundTaskRead) active.push('bg read');
		if (policy.autoAllowSkills) active.push('skills');
		if (policy.autoAllowComputerReadOnly) active.push('computer read');
		if (policy.autoAllowComputerInput) active.push('computer input');

		return active.length > 0 ? active.join(', ') : 'No categories auto-allowed';
	});

	function toggleExpanded(key: string) {
		if (expandedGroups.has(key)) {
			expandedGroups.delete(key);
		} else {
			expandedGroups.add(key);
		}
	}
</script>

{#if groups.length === 0}
	<div class="py-8 text-center text-body-sm text-muted-foreground">
		{TOOL_SETTINGS_TEXT.NO_TOOLS}
	</div>
{:else}
	<div class="space-y-2">
		<div
			class="flex items-center justify-between gap-3 rounded-lg border border-border/60 bg-muted/30 px-3 py-2"
		>
			<div class="min-w-0 space-y-0.5">
				<div class="flex items-center gap-1.5 text-body-sm font-medium">
					<ShieldCheck class="size-icon-sm shrink-0 text-muted-foreground" />
					<span>Smart auto-approval</span>
				</div>

				<p class="truncate text-caption text-muted-foreground">
					{policySummary} · Edit rules in Settings → Agent
				</p>
			</div>

			<Switch
				aria-label="Enable smart auto-approval rules"
				checked={policy.enabled}
				onCheckedChange={(checked) => permissionsStore.updatePolicy({ enabled: checked })}
			/>
		</div>

		{#if managedAgentStore.serviceOnline}
			<Collapsible.Root bind:open={mcpDiagOpen}>
				<div class="rounded-lg border border-border/60 bg-muted/20 px-3 py-2" data-testid="providers-mcp-manager">
					<Collapsible.Trigger class="flex w-full items-center gap-2 text-left text-body-sm">
						{#if mcpDiagOpen}
							<ChevronDown class="size-icon-sm shrink-0" />
						{:else}
							<ChevronRight class="size-icon-sm shrink-0" />
						{/if}
						<Server class="size-icon-sm shrink-0 text-muted-foreground" />
						<span class="font-medium">Providers &amp; MCP Manager</span>
						<span class="ml-auto text-caption text-muted-foreground">
							{providersList.length > 0 ? `${providersList.length} providers · ` : ''}{mcpInfo ? `${mcpInfo.status} · ${mcpInfo.toolCount} MCP tools` : 'checking'}
							{#if mcpInfo?.lastLatencyMs != null}
								· {mcpInfo.lastLatencyMs} ms
							{/if}
						</span>
					</Collapsible.Trigger>
					<Collapsible.Content>
						<div class="mt-2 space-y-3 border-t border-border/50 pt-2 text-caption">
							<!-- Agent defaults -->
							<div class="flex flex-wrap items-center justify-between gap-2 rounded bg-background px-2.5 py-1.5">
								<span class="font-medium">New Agent run defaults</span>
								<div class="flex flex-wrap items-center gap-3">
									<label class="flex items-center gap-1.5">
										<span class="text-muted-foreground">Tool profile</span>
										<select
											aria-label="Default Agent tool profile"
											class="h-8 rounded border border-input bg-background px-2 py-0.5 text-caption leading-normal"
											onchange={(e) =>
												managedAgentStore.setToolProfile(
													(e.target as HTMLSelectElement).value as typeof managedAgentStore.toolProfile
												)}
											value={managedAgentStore.toolProfile}
										>
											<option value="full">Full</option>
											<option value="adaptive">Adaptive</option>
											<option value="auto">Auto (keyword)</option>
											<option value="coding">Coding</option>
											<option value="research">Research</option>
										</select>
									</label>
									<label
										class="flex items-center gap-1.5"
										title={DESKTOP_PROFILE_HINTS[managedAgentStore.desktopProfile]}
									>
										<span class="text-muted-foreground">Computer Use</span>
										<select
											aria-label="Computer Use performance profile"
											class="h-8 rounded border border-input bg-background px-2 py-0.5 text-caption leading-normal"
											data-testid="desktop-profile"
											onchange={(e) =>
												managedAgentStore.setDesktopProfile(
													(e.target as HTMLSelectElement).value as typeof managedAgentStore.desktopProfile
												)}
											value={managedAgentStore.desktopProfile}
										>
											<option value="standard">Standard</option>
											<option value="adaptive">Adaptive</option>
											<option value="turbo">Turbo</option>
											<option value="precision">Precision</option>
										</select>
									</label>
									<label class="flex items-center gap-1.5">
										<Switch
											aria-label="Default Verify workflow for new Agent runs"
											checked={managedAgentStore.verifyEnabled}
											onCheckedChange={(v) => managedAgentStore.setVerifyEnabled(v)}
										/>
										<span class="text-muted-foreground">Verify (opt-in)</span>
									</label>
								</div>
								<p class="w-full text-caption-sm text-muted-foreground">
									Computer Use, {managedAgentStore.desktopProfile}: {DESKTOP_PROFILE_HINTS[
										managedAgentStore.desktopProfile
									]}
								</p>
							</div>

							{#if managedAgentStore.providersError}
								<p class="rounded bg-destructive/10 px-2 py-1 text-destructive">{managedAgentStore.providersError}</p>
							{/if}
							{#if mcpInfo?.error}
								<p class="rounded bg-destructive/10 px-2 py-1 text-destructive">{mcpInfo.error}</p>
							{/if}

							{#if mcpInfo?.servers && mcpInfo.servers.length > 0}
								<div class="grid gap-1 sm:grid-cols-2">
									{#each mcpInfo.servers as srv (srv.name)}
										<div class="flex items-center justify-between rounded bg-background px-2 py-1">
											<span class="font-mono font-medium">{srv.name}</span>
											<span class="text-muted-foreground tabular-nums">
												{srv.toolCount} tools · {(srv.schemaBytes / 1024).toFixed(1)} KB
											</span>
										</div>
									{/each}
								</div>
							{/if}

							{#each PROVIDER_GROUPS as gKey (gKey)}
								{@const items = providersList.filter((p) => p.group === gKey)}
								{#if items.length > 0}
									<div class="space-y-1.5" data-testid="provider-group-{gKey}">
										<div class="font-semibold text-foreground">{PROVIDER_GROUP_LABELS[gKey]}</div>
										{#each items as prov (prov.id)}
											<div class="space-y-1 rounded border border-border/50 bg-background p-2" data-testid="provider-card-{prov.id}">
												<div class="flex flex-wrap items-center gap-2">
													<span class="font-medium text-foreground">{prov.name}</span>
													<span class="rounded px-1.5 py-0.5 text-caption-sm font-medium {statusTone(prov.statusLabel)}">
														{prov.statusLabel}
													</span>
													<span class="rounded bg-muted px-1.5 py-0.5 text-caption-sm text-muted-foreground">
														{prov.locality}
													</span>
													<span class="text-caption-sm text-muted-foreground tabular-nums">
														{prov.toolCount} tools · {(prov.schemaBytes / 1024).toFixed(1)} KB
														{#if prov.latencyMs != null}· {prov.latencyMs} ms{/if}
													</span>
													<div class="ml-auto flex items-center gap-2">
														<Button
															disabled={testingProviderId === prov.id}
															onclick={() => void handleTestProvider(prov.id)}
															size="sm"
															variant="outline"
														>
															{testingProviderId === prov.id ? 'Testing...' : 'Test'}
														</Button>
														<Switch
															aria-label="Enable provider {prov.name}"
															checked={prov.enabled}
															disabled={gKey === 'optional_integrations' && prov.statusLabel === 'deferred'}
															onCheckedChange={(v) => void managedAgentStore.toggleProvider(prov.id, v)}
														/>
													</div>
												</div>
												<div class="text-caption-sm text-muted-foreground">
													{prov.dataDisclosure} · Perms: {prov.permissions.join(', ')}
												</div>
												{#if prov.lastError}
													<div class="text-caption-sm text-destructive">{prov.lastError}</div>
												{/if}
												{#if prov.requiredSecrets.length > 0}
													<div class="flex flex-wrap items-center gap-2 pt-0.5">
														{#each prov.requiredSecrets as sec (sec.key)}
															<div class="flex flex-wrap items-center gap-1.5">
																<span class="font-mono text-caption-sm">
																	{sec.key} ({sec.source})
																</span>
																{#if gKey !== 'optional_integrations'}
																	<input
																		aria-label="Secret value for {sec.key}"
																		autocomplete="off"
																		class="h-6 w-36 rounded border border-input bg-background px-1.5 font-mono text-caption-sm"
																		oninput={(e) =>
																			(secretDrafts = {
																				...secretDrafts,
																				[sec.key]: (e.target as HTMLInputElement).value
																			})}
																		placeholder="DPAPI secret..."
																		type="password"
																		value={secretDrafts[sec.key] ?? ''}
																	/>
																	<Button
																		disabled={savingSecretKey === sec.key || !(secretDrafts[sec.key] ?? '').trim()}
																		onclick={() => void handleSaveSecret(prov.id, sec.key)}
																		size="sm"
																		variant="outline"
																	>
																		Save
																	</Button>
																	{#if sec.source === 'dpapi'}
																		<Button
																			onclick={() => void managedAgentStore.deleteProviderSecret(prov.id, sec.key)}
																			size="sm"
																			variant="ghost"
																		>
																			Delete
																		</Button>
																	{/if}
																{/if}
															</div>
														{/each}
													</div>
												{/if}
												{#if prov.statusLabel === 'needs-setup' || prov.statusLabel === 'deferred'}
													<div class="text-caption-sm text-muted-foreground">
														Setup: {prov.setupSteps.join(' ')}
													</div>
												{/if}
											</div>
										{/each}
									</div>
								{/if}
							{/each}

							<div class="flex items-center gap-2">
								<Button
									disabled={mcpRefreshing}
									onclick={() => void handleReconnectMcp()}
									size="sm"
									variant="outline"
								>
									<RefreshCw class="size-3.5 {mcpRefreshing ? 'animate-spin' : ''}" />
									{mcpRefreshing ? 'Reconnecting...' : 'Reconnect MCP'}
								</Button>
							</div>
						</div>
					</Collapsible.Content>
				</div>
			</Collapsible.Root>
		{/if}

		<p class="text-body-sm text-muted-foreground">
			{toolSettings.scopeNote}
		</p>

		{#each groups as group (group.key)}
			{@const isExpanded = expandedGroups.has(group.key)}
			<Collapsible.Root onOpenChange={() => toggleExpanded(group.key)} open={isExpanded}>
				<Collapsible.Trigger
					class="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-body-sm hover:bg-muted/50"
				>
					{#if isExpanded}
						<ChevronDown class="size-icon-sm shrink-0" />
					{:else}
						<ChevronRight class="size-icon-sm shrink-0" />
					{/if}

					{@const member = group.members[0]}
					{@const GroupIdentity = toolsStore.getGroupIdentity(member)}

					<span class="inline-flex min-w-0 items-center gap-1.5 font-medium">
						{#if GroupIdentity && member.serverId}
							<GroupIdentity groupId={member.serverId} label={group.label} />
						{:else}
							<TruncatedText class="font-medium" text={group.label} />
						{/if}
					</span>

					<!-- the tools that will run, of all the group's tools -->
					<span class="ml-auto shrink-0 text-caption text-muted-foreground tabular-nums">
						{group.tools.filter((entry) => conversationsStore.preferences.isToolActive(entry))
							.length}/{group.tools.length} tools
					</span>

					<!-- the category is switched on and off as a whole; its tools keep their checkboxes -->
					<Switch
						bind:checked={
							() => toolSettings.isGroupChecked(group), () => toolSettings.toggleGroup(group)
						}
						aria-label="Enable {group.label}"
						onclick={(event) => event.stopPropagation()}
					/>
				</Collapsible.Trigger>

				<Collapsible.Content>
					<div class="ml-4 border-l border-border/50 pl-2">
						<!-- Header row -->
						<div class="flex items-center gap-2 px-2 py-1 text-caption text-muted-foreground">
							<span class="min-w-0 flex-1">Tool</span>

							<span class="w-16 shrink-0 text-center">Enabled</span>

							<span class="w-20 shrink-0 text-center">Always allow</span>

							<span
								class="w-32 shrink-0"
								title="The argument a call's line shows when the call has it"
							>
								Shown argument
							</span>
						</div>

						{#each group.tools as entry (entry.key)}
							{@const toolName = entry.definition.function.name}
							{@const display = getToolDisplay(entry)}
							{@const displayLabel = display.label}
							{@const IconComponent = display.icon}
							<!-- a tool whose Computer or MCP server is off is off too, and waits for it -->
							{@const isParentOff = conversationsStore.preferences.isToolParentDisabled(entry)}
							{@const isEnabled = conversationsStore.preferences.isToolActive(entry)}
							{@const permissionKey = entry.key}
							{@const isAlwaysAllowed = permissionsStore.hasTool(permissionKey)}
							{@const shownArg = toolSettings.shownArgPick(toolName)}
							{@const environment = toolEnvironment(entry)}

							<div
								class="flex items-center gap-2 rounded px-2 py-1.5 text-body-sm hover:bg-muted/50"
							>
								<span class="flex min-w-0 flex-1 items-center gap-1.5">
									{#if IconComponent}
										<IconComponent class={ICON_CLASS_DEFAULT} />
									{/if}

									<TruncatedText class="min-w-0" showTooltip={true} text={displayLabel} />

									{#if environment}
										{@const where = TOOL_ENVIRONMENT_UI[environment]}

										<span
											class="flex shrink-0 items-center gap-1 text-caption text-muted-foreground"
											title={where.description}
										>
											<where.icon class="size-icon-sm" />

											{where.label}
										</span>
									{/if}
								</span>

								<div class="flex w-16 shrink-0 justify-center">
									<Checkbox
										bind:checked={
											() => isEnabled,
											() => void conversationsStore.preferences.toggleTool(entry.key)
										}
										class={ICON_CLASS_DEFAULT}
										disabled={isParentOff}
									/>
								</div>

								<div class="flex w-20 shrink-0 justify-center">
									<Checkbox
										checked={isAlwaysAllowed}
										class={ICON_CLASS_DEFAULT}
										onCheckedChange={() => {
											if (isAlwaysAllowed) {
												permissionsStore.revokeTool(permissionKey);
											} else {
												permissionsStore.allowTool(permissionKey);
											}
										}}
									/>
								</div>

								<div class="w-32 shrink-0">
									<Select.Root
										onValueChange={(value) => toolSettings.setShownArg(toolName, value)}
										type="single"
										value={shownArg}
									>
										<Select.Trigger
											aria-label="Argument shown for {displayLabel}"
											class="h-7 w-full px-2 text-caption"
											size="sm"
										>
											<span class="truncate">
												{shownArg === TOOL_SHOWN_ARG_PICK.DEFAULT
													? TOOL_SETTINGS_TEXT.SHOWN_ARG_DEFAULT
													: toolSettings.shownArgLabel(shownArg)}
											</span>
										</Select.Trigger>

										<Select.Content>
											<Select.Item
												label={toolSettings.shownArgLabel(TOOL_SHOWN_ARG_PICK.DEFAULT)}
												value={TOOL_SHOWN_ARG_PICK.DEFAULT}
											>
												{toolSettings.shownArgLabel(TOOL_SHOWN_ARG_PICK.DEFAULT)}
											</Select.Item>

											<Select.Item
												label={TOOL_SETTINGS_TEXT.SHOWN_ARG_NONE}
												value={TOOL_SHOWN_ARG_PICK.NONE}
											>
												{TOOL_SETTINGS_TEXT.SHOWN_ARG_NONE}
											</Select.Item>

											{#each getToolArgNames(entry.definition) as arg (arg)}
												<Select.Item label={arg} value={arg}>
													<span class="font-mono">{arg}</span>
												</Select.Item>
											{/each}
										</Select.Content>
									</Select.Root>
								</div>
							</div>
						{/each}
					</div>
				</Collapsible.Content>
			</Collapsible.Root>
		{/each}
	</div>
{/if}
