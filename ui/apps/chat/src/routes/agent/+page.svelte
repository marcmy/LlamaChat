<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import {
		AlertTriangle,
		ArrowDown,
		ArrowUp,
		Bell,
		Bookmark,
		Bot,
		Check,
		CheckCircle2,
		ChevronDown,
		ChevronRight,
		Download,
		HelpCircle,
		Pause,
		Pin,
		Play,
		RefreshCw,
		RotateCcw,
		Search,
		Send,
		ShieldAlert,
		Square,
		Trash2,
		Volume2,
		X
	} from '@lucide/svelte';
	import { ChatAgentDiagnostics } from '#lib/components/app/chat/index.ts';
	import { DialogAgentRunExport } from '#lib/components/app/dialogs/index.ts';
	import type {
		AgentArtifactQueryMode,
		AgentClarificationAnswerEntry,
		AgentClarificationQuestion,
		AgentDecision,
		AgentDiffHunk,
		AgentFileSnapshot,
		AgentMemoryScope,
		AgentSteeringItem
	} from '#lib/services/agent-service.client.ts';
	import { agentServiceStore } from '#lib/stores/agent-service.svelte.ts';
	import { describeActivity, stageSeconds } from '#lib/utils/managed-reply.ts';
	import { onDestroy, onMount } from 'svelte';

	let goal = $state('');
	let nowMs = $state(Date.now());
	let exportOpen = $state(false);
	let workspacePath = $state('');
	let modelOverride = $state('');
	let enableMcpTools = $state(false);
	let enableMemory = $state(false);
	let startInPlanMode = $state(false);
	let maxToolCallsInput = $state('');
	let steerText = $state('');
	let steerKind = $state<AgentSteeringItem['kind']>('next_turn');
	let editingSteerId = $state<string | null>(null);
	let editingSteerText = $state('');
	let urlInput = $state(agentServiceStore.serviceUrl);
	let planOpen = $state(true);
	let artifactPreview = $state<{ id: string; name: string; content: string } | null>(null);
	let artifactMode = $state<AgentArtifactQueryMode>('range');
	let artifactQueryText = $state('');
	let questionDrafts = $state<Record<string, { selected: string[]; freeText: string }>>({});
	let selectedHunksByDecision = $state<Record<string, number[]>>({});
	let memoryDraftByDecision = $state<Record<string, { content: string; scope: AgentMemoryScope }>>({});
	let memoryFilterScope = $state<'all' | AgentMemoryScope>('all');
	let newMemoryContent = $state('');
	let newMemoryScope = $state<AgentMemoryScope>('workspace');
	let editingMemoryId = $state<string | null>(null);
	let editingMemoryText = $state('');

	const selected = $derived(agentServiceStore.selectedDetail);
	const pendingDecisions = $derived(
		selected?.decisions.filter((d) => d.status === 'pending') ?? []
	);
	const pendingApprovals = $derived(
		pendingDecisions.filter((d) => d.kind !== 'clarification' && d.kind !== 'memory_proposal')
	);
	const pendingMemoryProposals = $derived(
		pendingDecisions.filter((d) => d.kind === 'memory_proposal')
	);
	const pendingClarifications = $derived(
		pendingDecisions.filter((d) => d.kind === 'clarification')
	);
	const unconsumedSteering = $derived(selected?.steering.filter((s) => !s.consumed) ?? []);
	const consumedSteering = $derived(selected?.steering.filter((s) => s.consumed) ?? []);
	const verification = $derived(selected?.run.timings?.verification ?? null);
	const estopActive = $derived(Boolean(agentServiceStore.health?.emergencyStop?.active));
	const isTerminal = $derived(
		selected
			? selected.run.status === 'completed' ||
					selected.run.status === 'failed' ||
					selected.run.status === 'cancelled'
			: true
	);

	const live = $derived(isTerminal ? null : agentServiceStore.selectedActivity);
	const activityText = $derived.by(() => {
		if (!live) return '';

		const seconds = stageSeconds(live.activity, live.at, nowMs);

		return `${describeActivity(live.activity)}${seconds < 3 ? '' : ` · ${seconds} s`}`;
	});

	$effect(() => {
		if (!live) return;

		nowMs = Date.now();
		const id = setInterval(() => (nowMs = Date.now()), 1000);

		return () => clearInterval(id);
	});

	const snapshotsByTurn = $derived.by(() => {
		const grouped = new Map<number, AgentFileSnapshot[]>();

		for (const snap of selected?.snapshots ?? []) {
			const bucket = grouped.get(snap.turnIndex) ?? [];

			bucket.push(snap);
			grouped.set(snap.turnIndex, bucket);
		}

		return [...grouped.entries()].sort((a, b) => b[0] - a[0]);
	});

	onMount(() => {
		void agentServiceStore.connect();
	});

	onDestroy(() => {
		agentServiceStore.disconnect();
	});

	async function handleConnect() {
		agentServiceStore.setServiceUrl(urlInput);
		await agentServiceStore.connect();
	}

	async function handleCreateRun(event: SubmitEvent) {
		event.preventDefault();

		if (!goal.trim() || !workspacePath.trim()) return;

		const parsedMax = Number.parseInt(maxToolCallsInput.trim(), 10);
		const budget = Number.isFinite(parsedMax) && parsedMax > 0 ? { maxToolCalls: parsedMax } : undefined;

		const created = await agentServiceStore.createRun({
			budget,
			enableMcpTools,
			enableMemory,
			goal: goal.trim(),
			mode: startInPlanMode ? 'plan' : 'execute',
			model: modelOverride.trim() || undefined,
			notifyOnWait: agentServiceStore.desktopNotifications,
			workspacePath: workspacePath.trim()
		});

		if (created) {
			goal = '';
		}
	}

	async function handleSteer(event: SubmitEvent) {
		event.preventDefault();

		if (!steerText.trim()) return;

		await agentServiceStore.controlSelected('steer', {
			kind: steerKind,
			message: steerText.trim()
		});
		steerText = '';
	}

	async function moveSteer(index: number, delta: -1 | 1) {
		const ids = unconsumedSteering.map((s) => s.id);
		const target = index + delta;

		if (target < 0 || target >= ids.length) return;

		[ids[index], ids[target]] = [ids[target], ids[index]];
		await agentServiceStore.reorderSteering(ids);
	}

	function hunksOf(dec: AgentDecision): AgentDiffHunk[] {
		return Array.isArray(dec.payload.hunks) ? (dec.payload.hunks as AgentDiffHunk[]) : [];
	}

	function getSelectedHunks(dec: AgentDecision): number[] {
		const all = hunksOf(dec);

		return selectedHunksByDecision[dec.id] ?? all.map((h) => h.index);
	}

	function toggleHunk(dec: AgentDecision, hunkIndex: number) {
		const cur = new Set(getSelectedHunks(dec));

		if (cur.has(hunkIndex)) cur.delete(hunkIndex);
		else cur.add(hunkIndex);

		selectedHunksByDecision = {
			...selectedHunksByDecision,
			[dec.id]: [...cur].sort((a, b) => a - b)
		};
	}

	function getMemoryDraft(dec: AgentDecision): { content: string; scope: AgentMemoryScope } {
		return (
			memoryDraftByDecision[dec.id] ?? {
				content: String(dec.payload.content ?? dec.detail ?? ''),
				scope: dec.payload.scope === 'personal' ? 'personal' : 'workspace'
			}
		);
	}

	function setMemoryDraft(dec: AgentDecision, patch: Partial<{ content: string; scope: AgentMemoryScope }>) {
		const cur = getMemoryDraft(dec);

		memoryDraftByDecision = {
			...memoryDraftByDecision,
			[dec.id]: { ...cur, ...patch }
		};
	}

	function questionsOf(dec: AgentDecision): AgentClarificationQuestion[] {
		return Array.isArray(dec.payload.questions)
			? (dec.payload.questions as AgentClarificationQuestion[])
			: [];
	}

	function draftKey(decId: string, qId: string): string {
		return `${decId}:${qId}`;
	}

	function getDraft(decId: string, qId: string) {
		return questionDrafts[draftKey(decId, qId)] ?? { freeText: '', selected: [] };
	}

	function toggleOption(decId: string, q: AgentClarificationQuestion, label: string) {
		const key = draftKey(decId, q.id);
		const cur = getDraft(decId, q.id);
		const nextSelected = q.multiSelect
			? cur.selected.includes(label)
				? cur.selected.filter((x) => x !== label)
				: [...cur.selected, label]
			: [label];

		questionDrafts = {
			...questionDrafts,
			[key]: { ...cur, selected: nextSelected }
		};
	}

	function setFreeText(decId: string, qId: string, text: string) {
		const key = draftKey(decId, qId);
		const cur = getDraft(decId, qId);

		questionDrafts = {
			...questionDrafts,
			[key]: { ...cur, freeText: text }
		};
	}

	async function submitClarification(dec: AgentDecision) {
		const qs = questionsOf(dec);
		const answers: AgentClarificationAnswerEntry[] = qs.map((q) => {
			const d = getDraft(dec.id, q.id);

			if (d.selected.length === 0 && !d.freeText.trim()) {
				return { questionId: q.id, skipped: true };
			}

			return {
				...(d.freeText.trim() ? { freeText: d.freeText.trim() } : {}),
				questionId: q.id,
				...(d.selected.length > 0 ? { selected: d.selected } : {})
			};
		});

		await agentServiceStore.answerClarification(dec.id, dec.actionRevision, answers);
	}

	async function openArtifact(runId: string, artifactId: string, name: string) {
		try {
			const content = await agentServiceStore.readArtifact(runId, artifactId);

			artifactPreview = { content, id: artifactId, name };
			agentServiceStore.artifactQueryResult = null;
		} catch (err) {
			artifactPreview = {
				content: err instanceof Error ? err.message : 'Failed to load artifact',
				id: artifactId,
				name
			};
		}
	}

	async function runArtifactQuery(event: SubmitEvent) {
		event.preventDefault();

		if (!selected || !artifactPreview) return;

		const q = artifactQueryText.trim();
		const params: Parameters<typeof agentServiceStore.queryArtifact>[2] = { mode: artifactMode };

		if (artifactMode === 'search') params.query = q;
		else if (artifactMode === 'regex') params.pattern = q;
		else if (artifactMode === 'json_path') params.jsonPath = q || '$';
		else if (artifactMode === 'symbol') params.symbol = q;
		else if (q.includes('-')) {
			const [s, e] = q.split('-').map((x) => Number.parseInt(x.trim(), 10));

			if (Number.isFinite(s)) params.startLine = s;
			if (Number.isFinite(e)) params.endLine = e;
		} else if (q) {
			const s = Number.parseInt(q, 10);

			if (Number.isFinite(s)) {
				params.startLine = s;
				params.endLine = s + 199;
			}
		}

		const res = await agentServiceStore.queryArtifact(selected.run.id, artifactPreview.id, params);

		if (res) {
			artifactPreview = { ...artifactPreview, content: res.content };
		}
	}

	async function toggleMemoryPanel() {
		agentServiceStore.memoryPanelOpen = !agentServiceStore.memoryPanelOpen;

		if (agentServiceStore.memoryPanelOpen) {
			await agentServiceStore.loadMemories(memoryFilterScope);
		}
	}

	async function handleAddMemory(event: SubmitEvent) {
		event.preventDefault();

		if (!newMemoryContent.trim()) return;

		const ok = await agentServiceStore.saveMemory({
			content: newMemoryContent.trim(),
			scope: newMemoryScope,
			workspaceId: newMemoryScope === 'workspace' ? selected?.run.workspaceId ?? null : null,
			workspacePath: newMemoryScope === 'workspace' ? workspacePath.trim() || selected?.run.workspacePath : undefined
		});

		if (ok) newMemoryContent = '';
	}

	async function saveSteeringAsMemory(text: string) {
		newMemoryContent = text;
		newMemoryScope = 'workspace';
		agentServiceStore.memoryPanelOpen = true;
		await agentServiceStore.loadMemories(memoryFilterScope);
	}

	function statusBadgeVariant(status: string): 'default' | 'secondary' | 'destructive' | 'outline' {
		if (status === 'completed' || status === 'verified') return 'default';

		if (status === 'failed' || status === 'cancelled' || status === 'blocked') return 'destructive';

		if (status === 'waiting_approval' || status === 'waiting_input' || status === 'active') {
			return 'outline';
		}

		return 'secondary';
	}
</script>

<div class="flex h-full min-h-0 flex-col overflow-hidden bg-background">
	<header class="flex flex-wrap items-center gap-3 border-b border-border px-4 py-3">
		<div class="flex items-center gap-2">
			<Bot class="size-5 text-primary" />
			<h1 class="text-body font-semibold">Durable Agent Runs</h1>
			<Badge variant={agentServiceStore.connectionState === 'connected' ? 'default' : 'destructive'}>
				{agentServiceStore.connectionState}
			</Badge>
			{#if agentServiceStore.health}
				<Badge variant={agentServiceStore.health.llamaServer.reachable ? 'secondary' : 'outline'}>
					llama-server: {agentServiceStore.health.llamaServer.reachable ? 'online' : 'offline'}
				</Badge>
			{/if}
		</div>

		<div class="ml-auto flex flex-wrap items-center gap-2">
			{#if agentServiceStore.connectionState === 'connected'}
				<Button onclick={() => void toggleMemoryPanel()} size="sm" variant="outline">
					<Bookmark class="size-3.5" />
					Memory
				</Button>
				<Button
					onclick={() => void agentServiceStore.triggerEmergencyStop('Triggered from Agent UI header')}
					size="sm"
					variant="destructive"
				>
					<AlertTriangle class="size-3.5" />
					Emergency Stop
				</Button>
			{/if}
			<label class="flex items-center gap-1.5 text-caption text-muted-foreground" title="Desktop notifications (generic status only)">
				<Bell class="size-3.5" />
				<Switch
					checked={agentServiceStore.desktopNotifications}
					onCheckedChange={(v) => void agentServiceStore.setDesktopNotifications(v)}
				/>
			</label>
			<label class="flex items-center gap-1.5 text-caption text-muted-foreground" title="Gentle chime on completion or wait">
				<Volume2 class="size-3.5" />
				<Switch
					checked={agentServiceStore.chimeNotifications}
					onCheckedChange={(v) => agentServiceStore.setChimeNotifications(v)}
				/>
			</label>
			<Input bind:value={urlInput} class="h-8 w-48 font-mono text-caption" placeholder="http://127.0.0.1:8081" />
			<Button onclick={handleConnect} size="sm" variant="outline">
				<RefreshCw class="size-3.5" />
				Connect
			</Button>
		</div>
	</header>

	{#if estopActive}
		<div class="flex items-center justify-between gap-3 border-b border-destructive/40 bg-destructive/15 px-4 py-2 text-caption text-destructive">
			<span>
				<strong>Emergency Stop active:</strong>
				{agentServiceStore.health?.emergencyStop?.reason ?? 'All new runs and controlled input are halted.'}
			</span>
			<Button onclick={() => void agentServiceStore.clearEmergencyStop()} size="sm" variant="outline">
				Clear Emergency Stop
			</Button>
		</div>
	{/if}

	{#if agentServiceStore.error}
		<div class="border-b border-destructive/30 bg-destructive/10 px-4 py-2 text-caption text-destructive">
			{agentServiceStore.error}
		</div>
	{/if}

	{#if agentServiceStore.connectionState !== 'connected'}
		<div class="m-6 max-w-2xl space-y-3 rounded-xl border border-border bg-card p-6">
			<h2 class="text-body-sm font-semibold">Local Agent Service is offline</h2>
			<p class="text-caption text-muted-foreground">
				Ordinary Llama Chat still works normally. To launch durable runs that survive closing the browser,
				start the local Agent Service from your LlamaChat installation directory, then click Connect:
			</p>
			<pre class="overflow-x-auto rounded-md bg-muted p-3 font-mono text-caption">.\agent-service.ps1 -Action Start</pre>
			<p class="text-caption text-muted-foreground">
				Or start the router with <span class="font-mono">-WithAgentService</span>. Runs stay isolated from
				your legacy Llama Chat conversations.
			</p>
		</div>
	{:else}
		<div class="grid min-h-0 flex-1 grid-cols-1 md:grid-cols-[340px_1fr]">
			<aside class="flex min-h-0 flex-col border-r border-border">
				<form class="space-y-2.5 border-b border-border p-3" onsubmit={handleCreateRun}>
					<div class="text-caption font-semibold uppercase tracking-wide text-muted-foreground">New durable run</div>
					<Input
						bind:value={workspacePath}
						class="h-8 font-mono text-caption"
						onblur={() => void agentServiceStore.loadWorkspaceInstructions(workspacePath)}
						placeholder="Workspace path (e.g. C:\dev\my-project)"
						required
					/>
					{#if agentServiceStore.workspaceInstructions && (agentServiceStore.workspaceInstructions.files.length > 0 || agentServiceStore.workspaceInstructions.warnings.length > 0)}
						<div class="space-y-1 rounded border border-border bg-muted/40 p-2 text-caption-sm">
							{#if agentServiceStore.workspaceInstructions.files.length > 0}
								<div class="font-medium text-foreground">
									Instructions: {agentServiceStore.workspaceInstructions.files.map((f) => f.relPath).join(', ')}
								</div>
							{/if}
							{#each agentServiceStore.workspaceInstructions.warnings as warn (warn)}
								<div class="text-amber-600 dark:text-amber-400">{warn}</div>
							{/each}
						</div>
					{/if}
					<textarea
						bind:value={goal}
						class="min-h-20 w-full rounded-md border border-input bg-background px-2.5 py-2 text-caption focus:outline-none focus:ring-1 focus:ring-ring"
						placeholder="Describe the task to run in the background..."
						required
					></textarea>
					<div class="grid grid-cols-2 gap-2">
						<Input
							bind:value={modelOverride}
							class="h-8 font-mono text-caption"
							placeholder="Model preset (opt)"
						/>
						<Input
							bind:value={maxToolCallsInput}
							class="h-8 font-mono text-caption"
							placeholder="Max tools (opt)"
							type="number"
						/>
					</div>
					<div class="flex flex-wrap items-center justify-between gap-2 text-caption text-muted-foreground">
						<label class="flex items-center gap-1.5">
							<Switch bind:checked={startInPlanMode} />
							Plan
						</label>
						<label class="flex items-center gap-1.5">
							<Switch bind:checked={enableMcpTools} />
							MCP
						</label>
						<label class="flex items-center gap-1.5" title="Enable opt-in memory tools (always requires approval to save)">
							<Switch bind:checked={enableMemory} />
							Memory
						</label>
					</div>
					<Button class="w-full" disabled={agentServiceStore.busy || estopActive} size="sm" type="submit">
						<Play class="size-3.5" />
						Start durable run
					</Button>
				</form>

				<div class="min-h-0 flex-1 space-y-1.5 overflow-y-auto p-3">
					<div class="mb-1 flex items-center justify-between text-caption text-muted-foreground">
						<span>Runs ({agentServiceStore.runs.length})</span>
						<button
							class="underline hover:text-foreground"
							onclick={() => void agentServiceStore.refreshRuns()}
							type="button"
						>
							Refresh
						</button>
					</div>
					{#each agentServiceStore.runs as run (run.id)}
						<div
							class={[
								'cursor-pointer rounded-lg border p-2.5 transition-colors',
								agentServiceStore.selectedRunId === run.id
									? 'border-primary bg-accent/50'
									: 'border-border hover:bg-muted/40'
							]}
							onclick={() => void agentServiceStore.selectRun(run.id)}
							onkeydown={(e) => e.key === 'Enter' && void agentServiceStore.selectRun(run.id)}
							role="button"
							tabindex="0"
						>
							<div class="flex items-center justify-between gap-2">
								<div class="flex items-center gap-1">
									<Badge variant={statusBadgeVariant(run.status)}>{run.status}</Badge>
									{#if run.mode === 'plan'}
										<Badge variant="outline">plan</Badge>
									{/if}
								</div>
								<div class="flex items-center gap-1.5">
									{#if (run.pendingDecisionCount ?? 0) > 0}
										<Badge variant="destructive">{run.pendingDecisionCount}</Badge>
									{/if}
									<button
										aria-label="Delete run"
										class="text-muted-foreground hover:text-destructive"
										onclick={(e) => {
											e.stopPropagation();
											void agentServiceStore.deleteRun(run.id);
										}}
										type="button"
									>
										<Trash2 class="size-3.5" />
									</button>
								</div>
							</div>
							<p class="mt-1.5 line-clamp-2 text-caption font-medium">{run.goal}</p>
							<p class="mt-1 truncate font-mono text-caption-sm text-muted-foreground">{run.workspacePath}</p>
							{#if run.conversationId}
								<a
									class="mt-1 inline-block text-caption-sm text-primary underline"
									href={`#/chat/${encodeURIComponent(run.conversationId)}`}
									onclick={(e) => e.stopPropagation()}
								>
									Open conversation
								</a>
							{/if}
						</div>
					{:else}
						<p class="text-caption text-muted-foreground">No durable runs yet.</p>
					{/each}
				</div>
			</aside>

			<main class="flex min-h-0 flex-col overflow-hidden">
				{#if agentServiceStore.memoryPanelOpen}
					<section class="border-b border-border bg-card/60 p-4 text-caption">
						<div class="mb-2 flex flex-wrap items-center gap-2">
							<h2 class="flex items-center gap-1.5 font-semibold uppercase tracking-wide">
								<Bookmark class="size-3.5" />
								Opt-In Memory Store
							</h2>
							<select
								bind:value={memoryFilterScope}
								class="h-7 rounded border border-input bg-background px-2 text-caption"
								onchange={() => void agentServiceStore.loadMemories(memoryFilterScope)}
							>
								<option value="all">All</option>
								<option value="workspace">Workspace</option>
								<option value="personal">Personal</option>
							</select>
							<button
								class="ml-auto text-muted-foreground hover:text-foreground"
								onclick={() => (agentServiceStore.memoryPanelOpen = false)}
								type="button"
							>
								Close
							</button>
						</div>
						<form class="mb-3 flex flex-wrap gap-2" onsubmit={handleAddMemory}>
							<select
								bind:value={newMemoryScope}
								class="h-8 rounded border border-input bg-background px-2 text-caption"
							>
								<option value="workspace">workspace</option>
								<option value="personal">personal</option>
							</select>
							<Input
								bind:value={newMemoryContent}
								class="h-8 flex-1 text-caption"
								placeholder="Add a concise non-secret memory note..."
							/>
							<Button size="sm" type="submit">Save</Button>
						</form>
						<div class="max-h-48 space-y-1.5 overflow-y-auto">
							{#each agentServiceStore.memories as mem (mem.id)}
								<div class="flex items-center gap-2 rounded border border-border bg-background px-2.5 py-1.5">
									<Badge variant="outline">{mem.scope}</Badge>
									{#if editingMemoryId === mem.id}
										<Input bind:value={editingMemoryText} class="h-7 flex-1 text-caption" />
										<Button
											onclick={async () => {
												await agentServiceStore.updateMemory(mem.id, { content: editingMemoryText });
												editingMemoryId = null;
											}}
											size="sm"
										>
											Save
										</Button>
									{:else}
										<span class="flex-1">{mem.content}</span>
										<span class="font-mono text-caption-sm text-muted-foreground">{mem.source}</span>
										<button
											onclick={() => {
												editingMemoryId = mem.id;
												editingMemoryText = mem.content;
											}}
											type="button"
										>
											Edit
										</button>
										<button
											class="text-destructive"
											onclick={() => void agentServiceStore.deleteMemory(mem.id)}
											type="button"
										>
											<Trash2 class="size-3.5" />
										</button>
									{/if}
								</div>
							{:else}
								<p class="text-muted-foreground">No saved memories yet.</p>
							{/each}
						</div>
					</section>
				{/if}

				{#if selected}
					<div class="flex flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-3">
						<div class="min-w-0">
							<div class="flex items-center gap-2">
								<Badge variant={statusBadgeVariant(selected.run.status)}>{selected.run.status}</Badge>
								<Badge variant={selected.run.mode === 'plan' ? 'outline' : 'secondary'}>
									{selected.run.mode} mode
								</Badge>
								{#if selected.run.verifyEnabled && verification}
									<Badge
										title={verification.status === 'passed'
											? 'Observed verification checks passed (scoped only to checks actually run)'
											: undefined}
										variant={verification.status === 'passed'
											? 'default'
											: verification.status === 'failed' || verification.status === 'blocked'
												? 'destructive'
												: 'outline'}
									>
										{verification.status === 'passed'
											? 'Checks passed'
											: verification.status === 'partially_checked'
												? 'Partially checked'
												: verification.status === 'failed'
													? 'Failed'
													: verification.status === 'blocked'
														? 'Blocked'
														: 'Unverified'}
									</Badge>
								{/if}
								{#if selected.run.enableMemory}
									<Badge variant="outline">memory on</Badge>
								{/if}
								<span class="font-mono text-caption text-muted-foreground">{selected.run.id}</span>
								<span class="text-caption text-muted-foreground">seq #{selected.run.lastSeq}</span>
							</div>
							<p class="mt-1 text-body-sm font-medium">{selected.run.goal}</p>
							{#if activityText || selected.run.currentAction}
								<p class="text-caption text-muted-foreground" data-testid="run-activity">
									{activityText || selected.run.currentAction}
								</p>
							{/if}
							{#if live?.activity.notice}
								<p class="mt-1 text-caption" role="status">{live.activity.notice.message}</p>
							{/if}
						</div>

						<div class="flex items-center gap-1.5">
							<Button onclick={() => (exportOpen = true)} size="sm" variant="outline">
								<Download class="size-3.5" />
								Export
							</Button>
							{#if selected.run.mode === 'plan' && !isTerminal}
								<Button
									onclick={() =>
										void agentServiceStore.controlSelected('approve_plan', {
											expectedPlanRevision: selected.run.planRevision
										})}
									size="sm"
								>
									<Check class="size-3.5" />
									Approve Plan rev {selected.run.planRevision} & Execute
								</Button>
							{/if}
							{#if selected.run.status === 'paused' || selected.run.status === 'interrupted'}
								<Button onclick={() => void agentServiceStore.controlSelected('resume')} size="sm" variant="outline">
									<Play class="size-3.5" />
									Resume
								</Button>
							{:else if !isTerminal}
								<Button onclick={() => void agentServiceStore.controlSelected('pause')} size="sm" variant="outline">
									<Pause class="size-3.5" />
									Pause
								</Button>
							{/if}
							{#if !isTerminal}
								<Button onclick={() => void agentServiceStore.controlSelected('cancel')} size="sm" variant="destructive">
									<Square class="size-3.5" />
									Cancel
								</Button>
							{/if}
						</div>
					</div>

					<div class="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
						<ChatAgentDiagnostics
							performance={selected.run.timings?.performance}
							totals={live?.activity.totals ?? selected.run.timings?.totals}
						/>
						{#if selected.run.instructionsInfo && (selected.run.instructionsInfo.files.length > 0 || selected.run.instructionsInfo.warnings.length > 0)}
							<section class="rounded-lg border border-border bg-card p-3 text-caption">
								<div class="font-semibold">
									Loaded Project Instructions:
									<span class="font-mono font-normal">
										{selected.run.instructionsInfo.files.map((f) => f.relPath).join(', ') || 'none'}
									</span>
								</div>
								{#each selected.run.instructionsInfo.warnings as warn (warn)}
									<p class="mt-1 text-amber-600 dark:text-amber-400">{warn}</p>
								{/each}
							</section>
						{/if}

						{#if selected.run.plan}
							<section class="rounded-lg border border-border bg-card p-3">
								<button
									class="flex w-full items-center gap-2 text-left text-caption font-semibold uppercase tracking-wide"
									onclick={() => (planOpen = !planOpen)}
									type="button"
								>
									{#if planOpen}
										<ChevronDown class="size-4" />
									{:else}
										<ChevronRight class="size-4" />
									{/if}
									<span>Plan Checklist (rev {selected.run.plan.revision})</span>
									<span class="ml-auto font-normal text-muted-foreground">
										{selected.run.plan.steps.filter((s) => s.status === 'verified').length}/{selected.run.plan.steps.length} verified
									</span>
								</button>
								{#if planOpen}
									{#if selected.run.plan.summary}
										<p class="mt-2 text-caption text-muted-foreground">{selected.run.plan.summary}</p>
									{/if}
									<ul class="mt-2 space-y-1.5">
										{#each selected.run.plan.steps as step (step.id)}
											<li class="flex items-start justify-between gap-2 rounded bg-muted/40 px-2.5 py-1.5 text-caption">
												<span>{step.title}</span>
												<Badge class="shrink-0" variant={statusBadgeVariant(step.status)}>{step.status}</Badge>
											</li>
										{/each}
									</ul>
								{/if}
							</section>
						{/if}

						{#if verification}
							<section class="rounded-lg border border-border bg-card p-3 text-caption">
								<div class="flex items-center gap-2 font-semibold">
									{#if verification.unverifiedChanges}
										<AlertTriangle class="size-4 text-amber-500" />
										<span>Completion check — unverified edits remain</span>
									{:else}
										<CheckCircle2 class="size-4 text-emerald-500" />
										<span>Completion verification</span>
									{/if}
								</div>
								<div class="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-3">
									<div>
										<div class="text-muted-foreground">Modified ({verification.filesModified.length})</div>
										<div class="font-mono">{verification.filesModified.join(', ') || 'none'}</div>
									</div>
									<div>
										<div class="text-muted-foreground">Passed checks ({verification.verifiedChecks.length})</div>
										<div class="font-mono">{verification.verifiedChecks.join('; ') || 'none'}</div>
									</div>
									<div>
										<div class="text-muted-foreground">Failed checks ({verification.failedChecks.length})</div>
										<div class="font-mono">{verification.failedChecks.join('; ') || 'none'}</div>
									</div>
								</div>
							</section>
						{/if}

						{#if pendingMemoryProposals.length > 0}
							<section class="space-y-3">
								<h2 class="flex items-center gap-1.5 text-caption font-semibold uppercase tracking-wide text-primary">
									<Bookmark class="size-4" />
									Memory Proposals ({pendingMemoryProposals.length})
								</h2>
								{#each pendingMemoryProposals as dec (dec.id)}
									{@const mdraft = getMemoryDraft(dec)}
									<div class="space-y-2 rounded-lg border border-primary/40 bg-primary/5 p-3 text-caption">
										<div class="flex items-center justify-between gap-2">
											<span class="font-semibold">{dec.title}</span>
											<span class="font-mono text-caption-sm text-muted-foreground">
												source: {String(dec.payload.source ?? dec.runId)}
											</span>
										</div>
										<textarea
											class="min-h-16 w-full rounded border border-input bg-background px-2 py-1.5 text-caption"
											oninput={(e) => setMemoryDraft(dec, { content: (e.target as HTMLTextAreaElement).value })}
											value={mdraft.content}
										></textarea>
										<div class="flex flex-wrap items-center gap-2">
											<select
												class="h-8 rounded border border-input bg-background px-2 text-caption"
												onchange={(e) =>
													setMemoryDraft(dec, {
														scope: (e.target as HTMLSelectElement).value === 'personal' ? 'personal' : 'workspace'
													})}
												value={mdraft.scope}
											>
												<option value="workspace">workspace</option>
												<option value="personal">personal</option>
											</select>
											<Button
												onclick={() =>
													void agentServiceStore.resolveDecision(
														dec.id,
														dec.actionRevision,
														'approve',
														undefined,
														{ editedMemory: { content: mdraft.content, scope: mdraft.scope } }
													)}
												size="sm"
											>
												<Check class="size-3.5" />
												Save Memory
											</Button>
											<Button
												onclick={() =>
													void agentServiceStore.resolveDecision(dec.id, dec.actionRevision, 'deny', 'Rejected by user')}
												size="sm"
												variant="outline"
											>
												<X class="size-3.5" />
												Reject
											</Button>
										</div>
									</div>
								{/each}
							</section>
						{/if}

						{#if pendingClarifications.length > 0}
							<section class="space-y-3">
								<h2 class="flex items-center gap-1.5 text-caption font-semibold uppercase tracking-wide text-primary">
									<HelpCircle class="size-4" />
									Questions ({pendingClarifications.length})
								</h2>
								{#each pendingClarifications as dec (dec.id)}
									<div class="space-y-3 rounded-lg border border-primary/40 bg-primary/5 p-3">
										{#if dec.flaggedReason}
											<p class="text-caption font-medium text-amber-600 dark:text-amber-400">
												{dec.flaggedReason}
											</p>
										{/if}
										{#each questionsOf(dec) as q (q.id)}
											{@const draft = getDraft(dec.id, q.id)}
											<div class="space-y-1.5">
												<div class="text-body-sm font-medium">{q.question}</div>
												{#if q.dependsOnNote}
													<p class="text-caption text-muted-foreground">{q.dependsOnNote}</p>
												{/if}
												{#if q.options.length > 0}
													<div class="space-y-1">
														{#each q.options as opt (opt.label)}
															{@const checked = draft.selected.includes(opt.label)}
															<label class="flex cursor-pointer items-start gap-2 rounded border border-border/60 bg-background px-2.5 py-1.5 text-caption hover:bg-muted/40">
																<input
																	checked={checked}
																	name={`${dec.id}-${q.id}`}
																	onchange={() => toggleOption(dec.id, q, opt.label)}
																	type={q.multiSelect ? 'checkbox' : 'radio'}
																/>
																<div class="min-w-0">
																	<span class="font-medium">{opt.label}</span>
																	{#if opt.recommended}
																		<Badge class="ml-1.5" variant="outline">Recommended</Badge>
																	{/if}
																	{#if opt.description}
																		<p class="text-muted-foreground">{opt.description}</p>
																	{/if}
																</div>
															</label>
														{/each}
													</div>
												{/if}
												{#if q.allowFreeText}
													<Input
														class="h-8 text-caption"
														oninput={(e) => setFreeText(dec.id, q.id, (e.target as HTMLInputElement).value)}
														placeholder="Custom answer..."
														value={draft.freeText}
													/>
												{/if}
											</div>
										{/each}
										<div class="flex gap-2">
											<Button onclick={() => void submitClarification(dec)} size="sm">
												Submit Answer
											</Button>
										</div>
									</div>
								{/each}
							</section>
						{/if}

						{#if pendingApprovals.length > 0}
							<section class="space-y-3">
								<h2 class="flex items-center gap-1.5 text-caption font-semibold uppercase tracking-wide text-amber-500">
									<ShieldAlert class="size-4" />
									Pending Approvals ({pendingApprovals.length})
								</h2>
								{#each pendingApprovals as dec (dec.id)}
									{@const hunks = hunksOf(dec)}
									{@const chosen = getSelectedHunks(dec)}
									<div class="space-y-2 rounded-lg border border-amber-500/40 bg-amber-500/5 p-3">
										<div class="flex items-center justify-between gap-2">
											<span class="text-body-sm font-semibold">{dec.title}</span>
											<Badge variant="outline">rev {dec.actionRevision}</Badge>
										</div>
										{#if dec.flaggedReason}
											<p class="text-caption font-medium text-amber-600 dark:text-amber-400">
												{dec.flaggedReason}
											</p>
										{/if}
										{#if hunks.length > 0}
											<div class="space-y-2">
												{#each hunks as h (h.index)}
													<div class="overflow-hidden rounded border border-border bg-background">
														<label class="flex cursor-pointer items-center gap-2 border-b border-border bg-muted/50 px-2.5 py-1 font-mono text-caption-sm">
															<input
																checked={chosen.includes(h.index)}
																onchange={() => toggleHunk(dec, h.index)}
																type="checkbox"
															/>
															<span>Hunk {h.index + 1}: {h.header}</span>
														</label>
														<pre class="max-h-48 overflow-auto p-2 font-mono text-caption">{#each h.lines as line, li (li)}<div class={line.startsWith('+') ? 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300' : line.startsWith('-') ? 'bg-destructive/10 text-destructive' : ''}>{line}</div>{/each}</pre>
													</div>
												{/each}
											</div>
										{:else if dec.detail}
											<pre class="max-h-72 overflow-auto rounded-md bg-muted p-2.5 font-mono text-caption">{dec.detail}</pre>
										{/if}
										<div class="flex flex-wrap items-center gap-2 pt-1">
											{#if hunks.length > 1}
												<Button
													disabled={chosen.length === 0}
													onclick={() =>
														void agentServiceStore.resolveDecision(
															dec.id,
															dec.actionRevision,
															'approve',
															undefined,
															{ acceptedHunks: chosen }
														)}
													size="sm"
												>
													<Check class="size-3.5" />
													Approve selected ({chosen.length}/{hunks.length})
												</Button>
												<Button
													onclick={() => void agentServiceStore.resolveDecision(dec.id, dec.actionRevision, 'approve')}
													size="sm"
													variant="outline"
												>
													Approve all
												</Button>
											{:else}
												<Button
													onclick={() => void agentServiceStore.resolveDecision(dec.id, dec.actionRevision, 'approve')}
													size="sm"
												>
													<Check class="size-3.5" />
													Approve once
												</Button>
											{/if}
											<Button
												onclick={() =>
													void agentServiceStore.resolveDecision(dec.id, dec.actionRevision, 'deny', 'Denied in UI')}
												size="sm"
												variant="outline"
											>
												<X class="size-3.5" />
												Deny
											</Button>
										</div>
									</div>
								{/each}
							</section>
						{/if}

						{#if agentServiceStore.revertConflict}
							<section class="space-y-2 rounded-lg border border-destructive/40 bg-destructive/5 p-3 text-caption">
								<div class="flex items-center justify-between gap-2 font-semibold text-destructive">
									<span>Revert conflict on Turn {agentServiceStore.revertConflict.turnIndex}</span>
									<button
										class="text-muted-foreground hover:text-foreground"
										onclick={() => agentServiceStore.clearRevertConflict()}
										type="button"
									>
										Keep my edits
									</button>
								</div>
								{#each agentServiceStore.revertConflict.files as rf (rf.relPath)}
									<div class="space-y-1.5 rounded border border-border bg-background p-2">
										<div class="flex items-center justify-between">
											<span class="font-mono font-semibold">{rf.relPath}</span>
											<Badge variant={rf.status === 'conflict' ? 'destructive' : 'secondary'}>{rf.status}</Badge>
										</div>
										<p class="text-muted-foreground">{rf.message}</p>
										{#if rf.diffUserVsAgent}
											<div class="text-caption-sm font-medium">Diff vs Agent (your edits on disk):</div>
											<pre class="max-h-40 overflow-auto rounded bg-muted p-2 font-mono text-caption-sm">{rf.diffUserVsAgent}</pre>
										{/if}
										{#if rf.mergedPreview}
											<div class="text-caption-sm font-medium">3-Way Merged Preview:</div>
											<pre class="max-h-48 overflow-auto rounded bg-muted p-2 font-mono text-caption-sm">{rf.mergedPreview}</pre>
										{/if}
									</div>
								{/each}
								<div class="flex gap-2">
									<Button onclick={() => agentServiceStore.clearRevertConflict()} size="sm" variant="outline">
										Keep my edits
									</Button>
									<Button
										onclick={() =>
											void agentServiceStore.revertTurn(agentServiceStore.revertConflict!.turnIndex, 'force')}
										size="sm"
										variant="destructive"
									>
										Force restore pre-turn snapshot
									</Button>
								</div>
							</section>
						{/if}

						{#if snapshotsByTurn.length > 0}
							<section class="space-y-2 rounded-lg border border-border bg-card p-3 text-caption">
								<h2 class="font-semibold uppercase tracking-wide text-muted-foreground">
									File Changes & Revert Turn
								</h2>
								{#each snapshotsByTurn as [turnIdx, snaps] (turnIdx)}
									{@const hasPendingRevert = snaps.some((s) => !s.revertedAt)}
									<div class="flex flex-wrap items-center justify-between gap-2 rounded bg-muted/40 px-2.5 py-2">
										<div class="min-w-0">
											<span class="font-semibold">Turn {turnIdx}</span>
											<span class="ml-2 font-mono text-muted-foreground">
												{snaps.map((s) => `${s.relPath} (${s.action}${s.revertedAt ? ', reverted' : ''})`).join(', ')}
											</span>
										</div>
										{#if hasPendingRevert}
											<Button
												onclick={() => void agentServiceStore.revertTurn(turnIdx, 'apply')}
												size="sm"
												variant="outline"
											>
												<RotateCcw class="size-3.5" />
												Revert Turn
											</Button>
										{:else}
											<Badge variant="secondary">reverted</Badge>
										{/if}
									</div>
								{/each}
							</section>
						{/if}

						{#if unconsumedSteering.length > 0 || consumedSteering.length > 0}
							<section class="space-y-2 rounded-lg border border-border bg-card p-3 text-caption">
								<h2 class="font-semibold uppercase tracking-wide text-muted-foreground">
									Steering Queue ({unconsumedSteering.length} queued, {consumedSteering.length} consumed)
								</h2>
								{#each unconsumedSteering as item, idx (item.id)}
									<div class="flex items-center gap-2 rounded bg-muted/40 px-2.5 py-1.5">
										<Badge variant="outline">{item.kind}</Badge>
										{#if editingSteerId === item.id}
											<Input bind:value={editingSteerText} class="h-7 flex-1 text-caption" />
											<Button
												onclick={async () => {
													await agentServiceStore.updateSteering(item.id, { content: editingSteerText });
													editingSteerId = null;
												}}
												size="sm"
											>
												Save
											</Button>
										{:else}
											<span class="flex-1">{item.content}</span>
											<button
												class="text-muted-foreground hover:text-primary"
												onclick={() => void saveSteeringAsMemory(item.content)}
												title="Save as memory (requires confirmation)"
												type="button"
											>
												<Bookmark class="size-3.5" />
											</button>
											<button onclick={() => void moveSteer(idx, -1)} title="Move up" type="button">
												<ArrowUp class="size-3.5" />
											</button>
											<button onclick={() => void moveSteer(idx, 1)} title="Move down" type="button">
												<ArrowDown class="size-3.5" />
											</button>
											<button
												onclick={() => {
													editingSteerId = item.id;
													editingSteerText = item.content;
												}}
												type="button"
											>
												Edit
											</button>
											<button
												class="text-destructive"
												onclick={() => void agentServiceStore.deleteSteering(item.id)}
												type="button"
											>
												<Trash2 class="size-3.5" />
											</button>
										{/if}
									</div>
								{/each}
								{#each consumedSteering as item (item.id)}
									<div class="flex items-center gap-2 text-muted-foreground opacity-70">
										<Badge variant="secondary">consumed · {item.kind}</Badge>
										<span class="flex-1 truncate">{item.content}</span>
										<button
											class="hover:text-primary"
											onclick={() => void saveSteeringAsMemory(item.content)}
											title="Save as memory (requires confirmation)"
											type="button"
										>
											<Bookmark class="size-3.5" />
										</button>
									</div>
								{/each}
							</section>
						{/if}

						{#if selected.artifacts.length > 0}
							<section class="space-y-2 rounded-lg border border-border bg-card p-3 text-caption">
								<h2 class="font-semibold uppercase tracking-wide text-muted-foreground">
									Artifacts ({selected.artifacts.length})
								</h2>
								<div class="space-y-1.5">
									{#each selected.artifacts as art (art.id)}
										<div class="flex flex-wrap items-center gap-2 rounded bg-muted/40 px-2.5 py-1.5">
											<button
												class="font-mono font-semibold text-primary underline"
												onclick={() => void openArtifact(selected.run.id, art.id, art.name)}
												type="button"
											>
												{art.name}
											</button>
											<Badge variant="secondary">{art.kind}</Badge>
											<span class="text-muted-foreground">{art.byteSize} B</span>
											{#if art.pinned}
												<Badge variant="outline">pinned</Badge>
											{/if}
											<div class="ml-auto flex items-center gap-2">
												<button
													class="hover:text-primary"
													onclick={() => void agentServiceStore.pinArtifact(selected.run.id, art.id, !art.pinned)}
													title={art.pinned ? 'Unpin artifact' : 'Pin artifact'}
													type="button"
												>
													<Pin class="size-3.5" />
												</button>
												<button
													class="text-destructive"
													onclick={() => void agentServiceStore.deleteArtifact(selected.run.id, art.id)}
													title="Delete artifact"
													type="button"
												>
													<Trash2 class="size-3.5" />
												</button>
											</div>
										</div>
									{/each}
								</div>
							</section>
						{/if}

						{#if selected.attempts.length > 0}
							<section class="space-y-2">
								<h2 class="text-caption font-semibold uppercase tracking-wide text-muted-foreground">
									Tool Attempts ({selected.attempts.length})
								</h2>
								<div class="space-y-1.5">
									{#each selected.attempts as att (att.id)}
										<div class="rounded-md border border-border bg-card p-2.5 text-caption">
											<div class="flex items-center justify-between gap-2">
												<span class="font-mono font-semibold">
													{att.unwrappedTarget ?? att.toolName}
												</span>
												<Badge variant={att.isError ? 'destructive' : 'secondary'}>{att.status}</Badge>
											</div>
											{#if att.resultSummary}
												<p class="mt-1 text-muted-foreground">{att.resultSummary}</p>
											{/if}
											{#if att.artifactId}
												<button
													class="mt-1 font-mono text-caption-sm text-primary underline"
													onclick={() => void openArtifact(selected.run.id, att.artifactId!, att.toolName)}
													type="button"
												>
													Inspect artifact {att.artifactId}
												</button>
											{/if}
										</div>
									{/each}
								</div>
							</section>
						{/if}

						<section class="space-y-2">
							<h2 class="text-caption font-semibold uppercase tracking-wide text-muted-foreground">
								Transcript & Live Output
							</h2>
							<div class="space-y-2">
								{#each selected.run.messages.filter((m) => m.role !== 'system') as msg, idx (idx)}
									<div class="rounded-md border border-border/70 bg-muted/30 p-3 text-caption">
										<div class="mb-1 font-mono text-caption-sm font-semibold uppercase text-muted-foreground">
											{msg.role}
										</div>
										<div class="whitespace-pre-wrap break-words">
											{typeof msg.content === 'string' ? msg.content : JSON.stringify(msg.content ?? '')}
										</div>
									</div>
								{/each}
								{#each Object.entries(agentServiceStore.liveTextByMessage) as [msgId, text] (msgId)}
									{#if text}
										<div class="rounded-md border border-primary/40 bg-primary/5 p-3 text-caption">
											<div class="mb-1 font-mono text-caption-sm text-primary">Streaming ({msgId})</div>
											<div class="whitespace-pre-wrap break-words">{text}</div>
										</div>
									{/if}
								{/each}
							</div>
						</section>

						{#if artifactPreview}
							<section class="space-y-2 rounded-lg border border-border bg-card p-3">
								<div class="flex flex-wrap items-center justify-between gap-2">
									<span class="font-mono text-caption font-semibold">{artifactPreview.name} ({artifactPreview.id})</span>
									<button
										class="text-caption text-muted-foreground hover:text-foreground"
										onclick={() => {
											artifactPreview = null;
											agentServiceStore.artifactQueryResult = null;
										}}
										type="button"
									>
										Close
									</button>
								</div>
								<form class="flex flex-wrap gap-2" onsubmit={runArtifactQuery}>
									<select
										bind:value={artifactMode}
										class="h-8 rounded border border-input bg-background px-2 text-caption"
									>
										<option value="range">range (e.g. 1-100)</option>
										<option value="search">search</option>
										<option value="regex">regex</option>
										<option value="json_path">json_path</option>
										<option value="symbol">symbol</option>
									</select>
									<Input
										bind:value={artifactQueryText}
										class="h-8 flex-1 font-mono text-caption"
										placeholder="Query / pattern / $.path / line range / symbol..."
									/>
									<Button size="sm" type="submit" variant="outline">
										<Search class="size-3.5" />
										Query
									</Button>
								</form>
								{#if agentServiceStore.artifactQueryResult}
									<div class="text-caption-sm text-muted-foreground">
										{agentServiceStore.artifactQueryResult.totalBytes} B · {agentServiceStore.artifactQueryResult.totalLines} lines
										{#if agentServiceStore.artifactQueryResult.matchCount !== undefined}
											· {agentServiceStore.artifactQueryResult.matchCount} match(es)
										{/if}
									</div>
								{/if}
								<pre class="max-h-72 overflow-auto rounded bg-muted p-2 font-mono text-caption">{artifactPreview.content}</pre>
							</section>
						{/if}
					</div>

					<form class="flex flex-wrap gap-2 border-t border-border p-3" onsubmit={handleSteer}>
						<select
							bind:value={steerKind}
							class="h-9 rounded-md border border-input bg-background px-2 text-caption"
						>
							<option value="next_turn">Next turn</option>
							<option value="immediate">Immediate</option>
							<option value="follow_up">Follow-up</option>
						</select>
						<Input
							bind:value={steerText}
							class="h-9 flex-1 text-caption"
							placeholder="Queue a correction or follow-up instruction..."
						/>
						<Button size="sm" type="submit" variant="outline">
							<Send class="size-3.5" />
							Queue
						</Button>
					</form>
				{:else}
					<div class="flex flex-1 items-center justify-center p-8 text-body-sm text-muted-foreground">
						Select a run on the left or start a new durable run.
					</div>
				{/if}
			</main>
		</div>
	{/if}
</div>

{#if selected}
	<DialogAgentRunExport
		bind:open={exportOpen}
		client={agentServiceStore.serviceClient}
		conversationId={selected.run.conversationId}
		runId={selected.run.id}
	/>
{/if}
