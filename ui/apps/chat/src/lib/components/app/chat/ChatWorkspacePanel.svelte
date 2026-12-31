<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import {
		Activity,
		AlertTriangle,
		Check,
		CheckCircle2,
		ChevronDown,
		ChevronRight,
		EyeOff,
		FileCode2,
		FileText,
		ListTodo,
		Pin,
		RefreshCw,
		RotateCcw,
		Search,
		ShieldAlert,
		X
	} from '@lucide/svelte';
	import { ChatAgentDiagnostics, ChatAgentGrantButtons } from '#lib/components/app/chat/index.ts';
	import { ROUTES } from '#lib/constants/index.ts';
	import type {
		AgentArtifactQueryMode,
		AgentDecision,
		AgentDiffHunk,
		AgentFileSnapshot
	} from '#lib/services/agent-service.client.ts';
	import {
		managedAgentStore,
		type WorkspacePanelTab
	} from '#lib/stores/chat/managed-agent.svelte.ts';
	import { hadNothingToVerify } from '#lib/utils/agent-verification.ts';
	import { resolve } from '$app/paths';

	interface Props {
		convId: string;
	}

	let { convId }: Props = $props();

	const TABS: Array<{ id: WorkspacePanelTab; label: string }> = [
		{ id: 'plan', label: 'Plan' },
		{ id: 'changes', label: 'Changes' },
		{ id: 'artifacts', label: 'Artifacts' },
		{ id: 'activity', label: 'Activity' }
	];

	let artifactMode = $state<AgentArtifactQueryMode>('search');
	let artifactQuery = $state('');
	let provenanceOpen = $state(false);
	let contextOpen = $state(false);
	let diagOpen = $state(false);
	let selectedHunksByDecision = $state<Record<string, number[]>>({});
	let dragging = $state(false);

	const st = $derived(managedAgentStore.stateFor(convId));
	const detail = $derived(st?.detail ?? null);
	const isOpen = $derived(managedAgentStore.panelOpen && Boolean(detail));
	const activeTab = $derived(managedAgentStore.panelTab);
	const widthPx = $derived(managedAgentStore.panelWidth);
	const verification = $derived(
		detail?.run.timings?.verification ?? detail?.run.verificationState ?? null
	);
	const stallMetrics = $derived(detail?.run.stallMetrics ?? null);
	const pendingApprovals = $derived(
		detail?.decisions.filter(
			(d) =>
				d.status === 'pending' && d.kind !== 'clarification' && d.kind !== 'memory_proposal'
		) ?? []
	);
	const snapshotsByTurn = $derived.by(() => {
		const map = new Map<number, AgentFileSnapshot[]>();

		for (const snap of detail?.snapshots ?? []) {
			const list = map.get(snap.turnIndex) ?? [];

			list.push(snap);
			map.set(snap.turnIndex, list);
		}

		return [...map.entries()].sort((a, b) => b[0] - a[0]);
	});
	const ctxBreakdown = $derived(managedAgentStore.contextBreakdownByConv.get(convId) ?? null);
	const ctxError = $derived(managedAgentStore.contextErrorByConv.get(convId) ?? null);
	const mcpInfo = $derived(managedAgentStore.mcpStatus ?? managedAgentStore.health?.mcp ?? null);

	function hunksOf(dec: AgentDecision): AgentDiffHunk[] {
		return Array.isArray(dec.payload.hunks) ? (dec.payload.hunks as AgentDiffHunk[]) : [];
	}

	function chosenHunks(dec: AgentDecision): number[] {
		return selectedHunksByDecision[dec.id] ?? hunksOf(dec).map((h) => h.index);
	}

	function toggleHunk(dec: AgentDecision, idx: number) {
		const cur = new Set(chosenHunks(dec));

		if (cur.has(idx)) cur.delete(idx);
		else cur.add(idx);

		selectedHunksByDecision = {
			...selectedHunksByDecision,
			[dec.id]: [...cur].sort((a, b) => a - b)
		};
	}

	function statusBadge(status: string): 'default' | 'secondary' | 'destructive' | 'outline' {
		if (status === 'completed' || status === 'verified') return 'default';

		if (status === 'failed' || status === 'cancelled' || status === 'blocked' || status === 'denied')
			return 'destructive';

		if (status === 'active' || status === 'waiting_approval' || status === 'waiting_input')
			return 'outline';

		return 'secondary';
	}

	function durationLabel(startedAt: string, finishedAt: string | null): string {
		if (!finishedAt) return 'running';

		const ms = Math.max(0, Date.parse(finishedAt) - Date.parse(startedAt));

		if (!Number.isFinite(ms)) return '';

		return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`;
	}

	function handleTabKeydown(e: KeyboardEvent, idx: number) {
		let next = -1;

		if (e.key === 'ArrowRight') next = (idx + 1) % TABS.length;
		else if (e.key === 'ArrowLeft') next = (idx - 1 + TABS.length) % TABS.length;
		else if (e.key === 'Home') next = 0;
		else if (e.key === 'End') next = TABS.length - 1;

		if (next >= 0) {
			e.preventDefault();
			const tab = TABS[next].id;

			void managedAgentStore.openWorkspaceTab(tab, { convId });
		}
	}

	function handlePanelKeydown(e: KeyboardEvent) {
		if (e.key === 'Escape' && isOpen) {
			e.stopPropagation();
			managedAgentStore.toggleWorkspacePanel(false);
		}
	}

	function startResize(e: PointerEvent) {
		e.preventDefault();
		dragging = true;
		const startX = e.clientX;
		const startW = widthPx;
		const move = (ev: PointerEvent) => {
			managedAgentStore.setPanelWidth(startW + (startX - ev.clientX));
		};
		const up = () => {
			dragging = false;
			window.removeEventListener('pointermove', move);
			window.removeEventListener('pointerup', up);
		};

		window.addEventListener('pointermove', move);
		window.addEventListener('pointerup', up);
	}

	function handleResizeKeydown(e: KeyboardEvent) {
		if (e.key === 'ArrowLeft') {
			e.preventDefault();
			managedAgentStore.setPanelWidth(widthPx + 24);
		} else if (e.key === 'ArrowRight') {
			e.preventDefault();
			managedAgentStore.setPanelWidth(widthPx - 24);
		}
	}

	function toggleContextDisclosure() {
		contextOpen = !contextOpen;
		if (contextOpen) {
			void managedAgentStore.loadContextBreakdown(convId);
		}
	}

	const isTerminal = $derived(
		detail
			? detail.run.status === 'completed' ||
					detail.run.status === 'failed' ||
					detail.run.status === 'cancelled'
			: true
	);
</script>

{#if isOpen && detail}
	<!-- Narrow-screen backdrop (< 1024px) -->
	<button
		aria-label="Close workspace panel"
		class="fixed inset-0 z-30 bg-background/60 backdrop-blur-[1px] lg:hidden"
		onclick={() => managedAgentStore.toggleWorkspacePanel(false)}
		tabindex="-1"
		type="button"
	></button>

	<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
	<aside
		aria-label="Run workspace panel"
		class="fixed inset-y-0 right-0 z-40 flex h-dvh w-[min(100vw,28rem)] min-w-0 flex-col overflow-hidden border-l border-border bg-card text-caption shadow-(--elevation-raised) transition-transform motion-reduce:transition-none lg:sticky lg:top-0 lg:z-10 lg:h-[calc(100dvh-var(--titlebar-area-height,0px)-var(--chat-tabs-offset,0px))] lg:w-[var(--ws-panel-w)] lg:shrink-0 lg:shadow-none"
		data-testid="workspace-panel"
		onkeydown={handlePanelKeydown}
		style:--ws-panel-w={`${widthPx}px`}
	>
		<!-- Desktop drag/keyboard resize handle -->
		<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
		<div
			aria-label="Resize workspace panel"
			aria-orientation="vertical"
			aria-valuemax={680}
			aria-valuemin={320}
			aria-valuenow={widthPx}
			class="absolute inset-y-0 -left-1 z-20 hidden w-2 cursor-col-resize hover:bg-primary/30 focus-visible:bg-primary/50 focus-visible:outline-none lg:block {dragging ? 'bg-primary/40' : ''}"
			onkeydown={handleResizeKeydown}
			onpointerdown={startResize}
			role="separator"
			tabindex="0"
		></div>

		<!-- Panel header -->
		<div class="flex items-center justify-between gap-2 border-b border-border px-3 py-2">
			<div class="min-w-0">
				<div class="truncate font-semibold">Workspace</div>
				<div class="truncate font-mono text-caption-sm text-muted-foreground">
					{detail.run.id} · {detail.run.status}
				</div>
			</div>
			<Button
				aria-label="Close workspace panel"
				onclick={() => managedAgentStore.toggleWorkspacePanel(false)}
				size="sm"
				variant="ghost"
			>
				<X class="size-4" />
			</Button>
		</div>

		<!-- Accessible tab bar -->
		<div
			aria-label="Workspace views"
			class="flex min-w-0 shrink-0 overflow-x-auto border-b border-border px-2 pt-1"
			role="tablist"
		>
			{#each TABS as t, idx (t.id)}
				<button
					aria-controls={`ws-panel-${t.id}`}
					aria-selected={activeTab === t.id}
					class="flex shrink-0 items-center gap-1.5 whitespace-nowrap border-b-2 px-2 py-2 text-caption font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring motion-reduce:transition-none {activeTab === t.id
						? 'border-primary text-foreground'
						: 'border-transparent text-muted-foreground hover:text-foreground'}"
					data-testid={`workspace-tab-${t.id}`}
					id={`ws-tab-${t.id}`}
					onclick={() => void managedAgentStore.openWorkspaceTab(t.id, { convId })}
					onkeydown={(e) => handleTabKeydown(e, idx)}
					role="tab"
					tabindex={activeTab === t.id ? 0 : -1}
					type="button"
				>
					{#if t.id === 'plan'}
						<ListTodo class="size-3.5" />
					{:else if t.id === 'changes'}
						<FileCode2 class="size-3.5" />
					{:else if t.id === 'artifacts'}
						<FileText class="size-3.5" />
					{:else}
						<Activity class="size-3.5" />
					{/if}
					<span>{t.label}</span>
				</button>
			{/each}
		</div>

		<!-- Tab content -->
		<div class="min-w-0 flex-1 overflow-y-auto p-3">
			{#if activeTab === 'plan'}
				<div aria-labelledby="ws-tab-plan" class="space-y-3" id="ws-panel-plan" role="tabpanel">
					{#if detail.run.plan}
						<div class="space-y-2 rounded-lg border border-border bg-muted/20 p-2.5">
							<div class="flex items-center justify-between gap-2">
								<span class="font-semibold">Plan revision {detail.run.plan.revision}</span>
								<span class="text-muted-foreground tabular-nums">
									{detail.run.plan.steps.filter((s) => s.status === 'verified').length}/{detail.run.plan.steps.length} verified
								</span>
							</div>
							{#if detail.run.plan.summary}
								<p class="text-muted-foreground">{detail.run.plan.summary}</p>
							{/if}
							<ul class="space-y-1.5">
								{#each detail.run.plan.steps as step (step.id)}
									<li class="rounded border border-border/60 bg-background px-2.5 py-1.5">
										<div class="flex items-center justify-between gap-2">
											<span class="font-medium">{step.title}</span>
											<Badge variant={statusBadge(step.status)}>{step.status}</Badge>
										</div>
										{#if step.note}
											<p class="mt-1 text-caption-sm text-muted-foreground">{step.note}</p>
										{/if}
									</li>
								{/each}
							</ul>
							{#if detail.run.mode === 'plan' && !isTerminal}
								<Button onclick={() => void managedAgentStore.approvePlan(convId)} size="sm">
									<Check class="size-3.5" />
									Approve Plan rev {detail.run.planRevision} & Execute
								</Button>
							{/if}
						</div>
					{:else}
						<p class="text-muted-foreground">No structured plan published for this run yet.</p>
					{/if}

					{#if detail.run.instructionsInfo && detail.run.instructionsInfo.files.length > 0}
						<div class="rounded-lg border border-border bg-muted/15 px-2.5 py-2">
							<button
								class="flex w-full items-center gap-1.5 text-left font-medium"
								onclick={() => (provenanceOpen = !provenanceOpen)}
								type="button"
							>
								{#if provenanceOpen}
									<ChevronDown class="size-3.5" />
								{:else}
									<ChevronRight class="size-3.5" />
								{/if}
								<span>
									Project instructions ({detail.run.instructionsInfo.files.length} file{detail.run.instructionsInfo.files.length === 1 ? '' : 's'})
								</span>
							</button>
							{#if provenanceOpen}
								<ul class="mt-1.5 space-y-1 font-mono text-caption-sm text-muted-foreground">
									{#each detail.run.instructionsInfo.files as f (f.relPath)}
										<li>{f.relPath} · {f.byteSize} B · {f.sha256.slice(0, 10)}</li>
									{/each}
								</ul>
							{/if}
						</div>
					{/if}
				</div>
			{:else if activeTab === 'changes'}
				<div aria-labelledby="ws-tab-changes" class="space-y-3" id="ws-panel-changes" role="tabpanel">
					{#if verification}
						<div class="space-y-2 rounded-lg border border-border bg-muted/20 p-2.5" data-testid="workspace-verify-evidence">
							<div class="flex items-center justify-between gap-2 font-semibold">
								<span
									class="flex items-center gap-1.5"
									title={verification.status === 'passed'
										? 'Observed verification checks passed (scoped only to checks actually run)'
										: undefined}
								>
									{#if verification.status === 'passed'}
										<CheckCircle2 class="size-3.5 text-emerald-500" />
										<span>Checks passed</span>
									{:else if verification.status === 'partially_checked'}
										<AlertTriangle class="size-3.5 text-amber-500" />
										<span>Partially checked</span>
									{:else if verification.status === 'failed'}
										<AlertTriangle class="size-3.5 text-destructive" />
										<span>Failed</span>
									{:else if verification.status === 'blocked'}
										<AlertTriangle class="size-3.5 text-destructive" />
										<span>Blocked</span>
									{:else if detail && hadNothingToVerify(detail.run, verification)}
										<span>No checks ran</span>
									{:else}
										<AlertTriangle class="size-3.5 text-amber-500" />
										<span>Unverified</span>
									{/if}
								</span>
								{#if verification.repairsUsed !== undefined && verification.maxRepairs !== undefined}
									<span class="text-caption-sm font-normal text-muted-foreground tabular-nums">
										Repairs {verification.repairsUsed}/{verification.maxRepairs}
									</span>
								{/if}
							</div>
							<div class="text-caption-sm text-muted-foreground">
								Modified: <span class="font-mono text-foreground">{verification.filesModified.join(', ') || 'none'}</span>
								· Passed: {verification.verifiedChecks.length}
								· Failed: {verification.failedChecks.length}
								· <span title="Only checks actually executed in this run were evaluated">Scoped to observed checks only</span>
							</div>
							{#if verification.checks && verification.checks.length > 0}
								<ul class="space-y-1">
									{#each verification.checks as chk (chk.checkId)}
										<li class="rounded border border-border/60 bg-background px-2 py-1 text-caption-sm">
											<div class="flex items-center justify-between gap-2">
												<span class="truncate font-mono">#{chk.attempt} rev {chk.candidateRevision} · {chk.toolName}</span>
												<Badge variant={chk.passed && !chk.stale ? 'default' : chk.stale ? 'secondary' : 'destructive'}>
													{chk.stale ? 'stale' : chk.outcome}
												</Badge>
											</div>
											<div class="truncate text-muted-foreground">{chk.failureSummary ?? chk.summary}</div>
											{#if chk.evidenceArtifactId}
												<button
													class="mt-0.5 font-mono text-primary underline"
													onclick={() =>
														void managedAgentStore.openWorkspaceTab('artifacts', {
															artifactId: chk.evidenceArtifactId!,
															artifactName: `verify_${chk.attempt}.txt`,
															convId
														})}
													type="button"
												>
													Open evidence {chk.evidenceArtifactId}
												</button>
											{/if}
										</li>
									{/each}
								</ul>
							{/if}
						</div>
					{/if}

					{#if pendingApprovals.length > 0}
						<div class="space-y-2">
							<div class="font-semibold">Pending approvals</div>
							{#each pendingApprovals as dec (dec.id)}
								{@const hunks = hunksOf(dec)}
								{@const chosen = chosenHunks(dec)}
								<div class="space-y-2 rounded-lg border border-amber-500/40 bg-amber-500/5 p-2">
									<div class="flex items-center gap-1.5 font-medium text-amber-700 dark:text-amber-300">
										<ShieldAlert class="size-3.5" />
										<span class="truncate">{dec.title}</span>
									</div>
									{#if dec.flaggedReason}
										<div class="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-caption-sm font-medium text-amber-800 dark:text-amber-200">
											{dec.flaggedReason}
										</div>
									{/if}
									{#if hunks.length > 0}
										<div class="space-y-1">
											{#each hunks as h (h.index)}
												<div class="rounded border border-border bg-background">
													<label class="flex cursor-pointer items-center gap-2 bg-muted/50 px-2 py-0.5 font-mono text-caption-sm">
														<input
															checked={chosen.includes(h.index)}
															onchange={() => toggleHunk(dec, h.index)}
															type="checkbox"
														/>
														<span>Hunk {h.index + 1}: {h.header}</span>
													</label>
													<pre class="overflow-x-auto p-1.5 font-mono text-caption-sm">{h.lines.join('\n')}</pre>
												</div>
											{/each}
										</div>
									{:else if dec.detail}
										<pre class="max-h-36 overflow-auto rounded bg-muted p-1.5 font-mono text-caption-sm">{dec.detail}</pre>
									{/if}
									<div class="flex flex-wrap gap-1.5">
										{#if hunks.length > 1}
											<Button
												disabled={chosen.length === 0}
												onclick={() =>
													void managedAgentStore.resolveDecision(convId, dec.id, dec.actionRevision, 'approve', {
														acceptedHunks: chosen
													})}
												size="sm"
											>
												Approve selected ({chosen.length}/{hunks.length})
											</Button>
										{:else}
											<Button
												onclick={() =>
													void managedAgentStore.resolveDecision(convId, dec.id, dec.actionRevision, 'approve')}
												size="sm"
											>
												Approve
											</Button>
										{/if}
										<ChatAgentGrantButtons {convId} decision={dec} />
										<Button
											onclick={() =>
												void managedAgentStore.resolveDecision(convId, dec.id, dec.actionRevision, 'deny')}
											size="sm"
											variant="outline"
										>
											Deny
										</Button>
									</div>
								</div>
							{/each}
						</div>
					{/if}

					{#if snapshotsByTurn.length > 0}
						<div class="space-y-1.5">
							<div class="font-semibold">Recorded file snapshots</div>
							{#each snapshotsByTurn as [turnIdx, snaps] (turnIdx)}
								{@const canRevert = snaps.some((s) => !s.revertedAt)}
								<div class="rounded-lg border border-border bg-background p-2">
									<div class="flex items-center justify-between gap-2">
										<span class="font-medium">Turn {turnIdx}</span>
										{#if canRevert}
											<Button
												data-testid={`revert-turn-${turnIdx}`}
												onclick={() => void managedAgentStore.revertTurn(convId, turnIdx, 'apply')}
												size="sm"
												variant="outline"
											>
												<RotateCcw class="size-3" />
												Revert Turn
											</Button>
										{:else}
											<Badge variant="secondary">reverted</Badge>
										{/if}
									</div>
									<ul class="mt-1 space-y-0.5 font-mono text-caption-sm text-muted-foreground">
										{#each snaps as snap (snap.id)}
											<li>{snap.action}: {snap.relPath} ({snap.sha256After?.slice(0, 8) ?? 'del'})</li>
										{/each}
									</ul>
								</div>
							{/each}
						</div>
					{:else if pendingApprovals.length === 0}
						<p class="text-muted-foreground">No file changes recorded for this run yet.</p>
					{/if}
				</div>
			{:else if activeTab === 'artifacts'}
				<div aria-labelledby="ws-tab-artifacts" class="space-y-3" id="ws-panel-artifacts" role="tabpanel">
					{#if detail.artifacts.length === 0}
						<p class="text-muted-foreground">No artifacts captured in this run.</p>
					{:else}
						<ul class="space-y-1">
							{#each detail.artifacts as art (art.id)}
								<li
									class="flex items-center gap-2 rounded border px-2 py-1.5 {st?.artifactPreview?.id === art.id
										? 'border-primary bg-primary/5'
										: 'border-border bg-background'}"
								>
									<button
										class="min-w-0 flex-1 truncate text-left font-mono text-caption-sm text-primary hover:underline"
										onclick={() => void managedAgentStore.inspectArtifact(convId, art.id, art.name)}
										type="button"
									>
										{art.name}
									</button>
									<span class="shrink-0 text-caption-sm text-muted-foreground tabular-nums">
										{art.byteSize} B
									</span>
									<button
										aria-label={art.pinned ? `Unpin ${art.name}` : `Pin ${art.name}`}
										class="shrink-0 {art.pinned ? 'text-primary' : 'text-muted-foreground hover:text-foreground'}"
										onclick={() => void managedAgentStore.pinArtifact(convId, art.id, !art.pinned)}
										type="button"
									>
										<Pin class="size-3.5" />
									</button>
								</li>
							{/each}
						</ul>

						{#if st?.artifactPreview}
							<div class="space-y-2 rounded-lg border border-border bg-muted/20 p-2">
								<div class="flex items-center justify-between gap-2">
									<span class="truncate font-mono text-caption-sm font-semibold">
										{st.artifactPreview.name}
									</span>
									<button
										class="text-caption-sm underline"
										onclick={() => managedAgentStore.closeArtifactPreview(convId)}
										type="button"
									>
										Close
									</button>
								</div>
								<form
									class="flex gap-1.5"
									onsubmit={(e) => {
										e.preventDefault();
										void managedAgentStore.inspectArtifact(
											convId,
											st.artifactPreview!.id,
											st.artifactPreview!.name,
											{ mode: artifactMode, query: artifactQuery }
										);
									}}
								>
									<select
										aria-label="Artifact query mode"
										bind:value={artifactMode}
										class="h-7 rounded border border-input bg-background px-1.5 text-caption-sm"
									>
										<option value="search">search</option>
										<option value="regex">regex</option>
										<option value="json_path">json_path</option>
										<option value="symbol">symbol</option>
										<option value="range">range</option>
									</select>
									<Input
										bind:value={artifactQuery}
										class="h-7 flex-1 font-mono text-caption-sm"
										placeholder="Search artifact..."
									/>
									<Button aria-label="Run artifact query" size="sm" type="submit" variant="outline">
										<Search class="size-3" />
									</Button>
								</form>
								<pre class="max-h-72 overflow-auto rounded bg-background p-2 font-mono text-caption-sm" data-testid="artifact-preview-content">{st.artifactPreview.content}</pre>
							</div>
						{/if}
					{/if}
				</div>
			{:else}
				<div aria-labelledby="ws-tab-activity" class="space-y-3" id="ws-panel-activity" role="tabpanel">
					<!-- Concise tool timeline: NO raw secrets, NO private reasoning -->
					{#if detail.attempts.length === 0}
						<p class="text-muted-foreground">No tool calls recorded yet.</p>
					{:else}
						<ul class="space-y-1.5">
							{#each detail.attempts as att (att.id)}
								<li class="rounded border border-border bg-background p-2">
									<div class="flex items-center justify-between gap-2">
										<span class="truncate font-mono font-medium">
											{att.unwrappedTarget ?? att.toolName}
										</span>
										<div class="flex shrink-0 items-center gap-1.5">
											<span class="text-caption-sm text-muted-foreground tabular-nums">
												{durationLabel(att.startedAt, att.finishedAt)}
											</span>
											<Badge variant={statusBadge(att.status)}>{att.status}</Badge>
										</div>
									</div>
									{#if att.resultSummary}
										<p class="mt-1 truncate text-caption-sm text-muted-foreground" title={att.resultSummary}>
											{att.resultSummary}
										</p>
									{/if}
									{#if att.artifactId}
										{@const linked = detail.artifacts.find((a) => a.id === att.artifactId)}
										<button
											class="mt-1 font-mono text-caption-sm text-primary underline"
											onclick={() =>
												void managedAgentStore.openWorkspaceTab('artifacts', {
													artifactId: att.artifactId!,
													artifactName: linked?.name ?? att.artifactId!,
													convId
												})}
											type="button"
										>
											Open artifact {att.artifactId}
										</button>
									{/if}
								</li>
							{/each}
						</ul>
					{/if}

					<ChatAgentDiagnostics
						performance={detail.run.timings?.performance}
						totals={managedAgentStore.stateFor(convId)?.activity?.totals ?? detail.run.timings?.totals}
					/>

					<!-- Context Breakdown disclosure -->
					<div class="rounded-lg border border-border bg-muted/15 px-2.5 py-2">
						<button
							class="flex w-full items-center gap-1.5 text-left font-medium"
							data-testid="context-breakdown-toggle"
							onclick={toggleContextDisclosure}
							type="button"
						>
							{#if contextOpen}
								<ChevronDown class="size-3.5" />
							{:else}
								<ChevronRight class="size-3.5" />
							{/if}
							<span>Context Breakdown</span>
							{#if ctxBreakdown}
								<span class="ml-auto text-caption-sm text-muted-foreground tabular-nums">
									{ctxBreakdown.totalTokens.toLocaleString()} tok ({ctxBreakdown.tokenSource})
								</span>
							{/if}
						</button>
						{#if contextOpen}
							<div class="mt-2 space-y-2 border-t border-border/50 pt-2">
								{#if ctxError}
									<p class="text-caption-sm text-muted-foreground">{ctxError}</p>
								{:else if ctxBreakdown}
									<div class="grid grid-cols-2 gap-1 text-caption-sm">
										<span>System: <strong class="tabular-nums">{ctxBreakdown.groups.system}</strong></span>
										<span>User: <strong class="tabular-nums">{ctxBreakdown.groups.user}</strong></span>
										<span>Assistant: <strong class="tabular-nums">{ctxBreakdown.groups.assistant}</strong></span>
										<span>Tool results: <strong class="tabular-nums">{ctxBreakdown.groups.tools}</strong></span>
										{#if ctxBreakdown.toolSchemas}
											<span>Tool definitions: <strong class="tabular-nums">{ctxBreakdown.toolSchemas.tokens}</strong> ({ctxBreakdown.toolSchemas.toolCount})</span>
										{/if}
										<span>Images: <strong class="tabular-nums">{ctxBreakdown.groups.images}</strong></span>
										<span>Artifacts: <strong class="tabular-nums">{ctxBreakdown.groups.artifacts}</strong></span>
									</div>
									<div class="text-caption-sm text-muted-foreground">
										Budget: {ctxBreakdown.autoCompactPercent}% of {ctxBreakdown.maxContextTokens.toLocaleString()}
										· Source: <strong>{ctxBreakdown.tokenSource}</strong>
										· Preview pruning savings: <strong class="tabular-nums">{ctxBreakdown.estimatedPruningSavingsTokens} tok</strong> ({ctxBreakdown.prunableCount} stale tool output{ctxBreakdown.prunableCount === 1 ? '' : 's'})
									</div>
									<ul class="max-h-48 space-y-1 overflow-auto">
										{#each ctxBreakdown.items as item (item.index)}
											<li class="flex items-center gap-1.5 rounded bg-background px-2 py-1 text-caption-sm {item.excluded ? 'opacity-60' : ''}">
												<span class="w-16 shrink-0 truncate font-mono text-muted-foreground">{item.role}</span>
												<span class="min-w-0 flex-1 truncate">{item.preview}</span>
												<span class="shrink-0 tabular-nums text-muted-foreground">{item.estTokens}</span>
												<button
													aria-label={item.pinned ? `Unpin item ${item.index}` : `Pin item ${item.index}`}
													class="shrink-0 {item.pinned ? 'text-primary' : 'text-muted-foreground hover:text-foreground'}"
													onclick={() =>
														void managedAgentStore.updateContextItem(
															convId,
															item.pinned ? 'unpin' : 'pin',
															{ messageIndex: item.index }
														)}
													type="button"
												>
													<Pin class="size-3" />
												</button>
												<button
													aria-label={item.excluded ? `Restore item ${item.index}` : `Exclude item ${item.index}`}
													class="shrink-0 {item.excluded ? 'text-amber-600' : 'text-muted-foreground hover:text-foreground'}"
													data-testid={item.excluded ? `ctx-restore-${item.index}` : `ctx-exclude-${item.index}`}
													onclick={() =>
														void managedAgentStore.updateContextItem(
															convId,
															item.excluded ? 'restore' : 'exclude',
															{ messageIndex: item.index }
														)}
													type="button"
												>
													{#if item.excluded}
														<RotateCcw class="size-3" />
													{:else}
														<EyeOff class="size-3" />
													{/if}
												</button>
											</li>
										{/each}
									</ul>
								{:else}
									<p class="text-caption-sm text-muted-foreground">Loading context breakdown...</p>
								{/if}
							</div>
						{/if}
					</div>

					<!-- Diagnostics disclosure -->
					<div class="rounded-lg border border-border bg-muted/15 px-2.5 py-2">
						<button
							class="flex w-full items-center gap-1.5 text-left font-medium"
							onclick={() => (diagOpen = !diagOpen)}
							type="button"
						>
							{#if diagOpen}
								<ChevronDown class="size-3.5" />
							{:else}
								<ChevronRight class="size-3.5" />
							{/if}
							<span>Diagnostics</span>
						</button>
						{#if diagOpen}
							<div class="mt-2 space-y-1.5 border-t border-border/50 pt-2 text-caption-sm text-muted-foreground">
								<div>Model: <span class="font-mono text-foreground">{detail.run.model ?? 'default'}</span></div>
								<div>Mode: {detail.run.mode} · Permission: {detail.run.permissionMode ?? 'auto'}</div>
								<div>
									Tool profile: <span class="font-mono text-foreground">{detail.run.toolProfile ?? 'full'}</span>
									· Active: {detail.run.activeTools?.length ?? 0}
									· Pinned: {detail.run.pinnedTools?.length ?? 0}
								</div>
								{#if stallMetrics}
									<div class="tabular-nums">
										Observer ({stallMetrics.mode}): turns={stallMetrics.turnCount}
										· repeats={stallMetrics.repeatedActionCount}
										· evidence={stallMetrics.newEvidenceCount}
										· loopSig={stallMetrics.inStreamLoopSignals}
										· adv={stallMetrics.boundaryAdvisoriesIssued}
									</div>
								{/if}
								<div>MCP: {mcpInfo ? `${mcpInfo.status} (${mcpInfo.toolCount} tools${mcpInfo.lastLatencyMs != null ? `, ${mcpInfo.lastLatencyMs}ms` : ''})` : 'unknown'}</div>
								<div class="flex items-center gap-2 pt-1">
									<Button
										onclick={() => void managedAgentStore.reconnectMcp(convId)}
										size="sm"
										variant="outline"
									>
										<RefreshCw class="size-3" />
										Retry MCP
									</Button>
									<a class="underline hover:text-foreground" href={resolve(ROUTES.AGENT)}>
										Open /agent inbox
									</a>
								</div>
							</div>
						{/if}
					</div>
				</div>
			{/if}
		</div>
	</aside>
{/if}
