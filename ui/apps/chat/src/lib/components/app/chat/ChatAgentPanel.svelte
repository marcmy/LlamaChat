<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import {
		AlertTriangle,
		Bookmark,
		Check,
		CheckCircle2,
		Clock,
		Cpu,
		Download,
		HelpCircle,
		PanelRight,
		Pause,
		Play,
		RefreshCw,
		ShieldAlert,
		Square,
		Wrench,
		X
	} from '@lucide/svelte';
	import { ChatAgentGrantButtons } from '#lib/components/app/chat/index.ts';
	import { DialogAgentRunExport } from '#lib/components/app/dialogs/index.ts';
	import { ROUTES } from '#lib/constants/index.ts';
	import type {
		AgentClarificationAnswerEntry,
		AgentClarificationQuestion,
		AgentDecision,
		AgentDiffHunk,
		AgentMemoryScope
	} from '#lib/services/agent-service.client.ts';
	import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
	import { hadNothingToVerify } from '#lib/utils/agent-verification.ts';
	import { describeActivity, stageSeconds } from '#lib/utils/managed-reply.ts';
	import { resolve } from '$app/paths';

	interface Props {
		convId: string;
	}

	let { convId }: Props = $props();

	let selectedHunksByDecision = $state<Record<string, number[]>>({});
	let questionDrafts = $state<Record<string, { selected: string[]; freeText: string }>>({});
	let memoryDraftByDecision = $state<Record<string, { content: string; scope: AgentMemoryScope }>>(
		{}
	);
	let nowMs = $state<number>(Date.now());
	let retryGuidanceDraft = $state('');
	let queueGuidanceOpen = $state(false);
	let queueGuidanceDraft = $state('');
	let exportOpen = $state(false);

	const st = $derived(managedAgentStore.stateFor(convId));
	const detail = $derived(st?.detail ?? null);
	const stallAdvisory = $derived(st?.stallAdvisory ?? null);
	const activity = $derived(st?.disconnected ? null : (st?.activity ?? null));
	const estopActive = $derived(Boolean(managedAgentStore.health?.emergencyStop?.active));
	const pendingDecisions = $derived(detail?.decisions.filter((d) => d.status === 'pending') ?? []);
	const pendingApprovals = $derived(
		pendingDecisions.filter((d) => d.kind !== 'clarification' && d.kind !== 'memory_proposal')
	);
	const pendingClarifications = $derived(
		pendingDecisions.filter((d) => d.kind === 'clarification')
	);
	const pendingMemories = $derived(pendingDecisions.filter((d) => d.kind === 'memory_proposal'));
	const verification = $derived(
		detail?.run.timings?.verification ?? detail?.run.verificationState ?? null
	);
	const verificationPill = $derived.by(() => {
		if (!verification) return null;

		const stVal = verification.status;

		if (stVal === 'passed') {
			return { label: 'Checks passed', variant: 'default' as const };
		}

		if (stVal === 'partially_checked') {
			return { label: 'Partially checked', variant: 'outline' as const };
		}

		if (stVal === 'failed') {
			return { label: 'Failed', variant: 'destructive' as const };
		}

		if (stVal === 'blocked') {
			return { label: 'Blocked', variant: 'destructive' as const };
		}

		return { label: 'Unverified', variant: 'outline' as const };
	});
	const isTerminal = $derived(
		detail
			? detail.run.status === 'completed' ||
					detail.run.status === 'failed' ||
					detail.run.status === 'cancelled'
			: true
	);

	// Live elapsed timer ticks only while a run is active
	$effect(() => {
		if (!detail || isTerminal) return;

		nowMs = Date.now();
		const id = setInterval(() => {
			nowMs = Date.now();
		}, 1000);

		return () => clearInterval(id);
	});

	const elapsedText = $derived.by(() => {
		if (!detail) return '';

		const start = Date.parse(detail.run.createdAt);

		if (!Number.isFinite(start)) return '';

		const end =
			isTerminal && detail.run.completedAt ? Date.parse(detail.run.completedAt) : nowMs;
		const totalSec = Math.max(0, Math.floor((end - start) / 1000));
		const m = Math.floor(totalSec / 60);
		const s = totalSec % 60;

		return `${m}:${String(s).padStart(2, '0')}`;
	});

	const isPaused = $derived(
		detail?.run.status === 'paused' || detail?.run.status === 'interrupted'
	);

	// Distinct human-readable status (never conflates inference, tool exec, waiting, or unverified completion)
	const statusInfo = $derived.by(() => {
		if (!detail) {
			if (st?.disconnected) {
				return { label: 'Reconnecting', variant: 'destructive' as const, icon: 'warn' };
			}

			return { label: 'Idle', variant: 'secondary' as const, icon: 'idle' };
		}

		const s = detail.run.status;

		if (st?.disconnected && !isTerminal) {
			return { label: 'Reconnecting', variant: 'destructive' as const, icon: 'warn' };
		}

		if (detail.pausing) {
			return { label: 'Pausing', variant: 'outline' as const, icon: 'pause' };
		}

		if (s === 'waiting_approval') {
			return { label: 'Approval needed', variant: 'outline' as const, icon: 'approval' };
		}

		if (s === 'waiting_input') {
			return { label: 'Input needed', variant: 'outline' as const, icon: 'input' };
		}

		if (s === 'running') {
			if (activity ? activity.stage === 'executing_tool' : st?.livePhase === 'tool') {
				return { label: 'Running tool', variant: 'secondary' as const, icon: 'tool' };
			}

			return { label: 'Working', variant: 'secondary' as const, icon: 'infer' };
		}

		if (s === 'queued') {
			return { label: 'Queued', variant: 'secondary' as const, icon: 'clock' };
		}

		if (s === 'paused') {
			return { label: 'Paused', variant: 'outline' as const, icon: 'pause' };
		}

		if (s === 'cancelled') {
			return { label: 'Cancelled', variant: 'destructive' as const, icon: 'fail' };
		}

		if (s === 'failed') {
			return { label: 'Failed', variant: 'destructive' as const, icon: 'fail' };
		}

		if (s === 'completed') {
			if (verificationPill && verification && !hadNothingToVerify(detail.run, verification)) {
				const icon =
					verificationPill.label === 'Checks passed'
						? 'ok'
						: verificationPill.label === 'Failed' || verificationPill.label === 'Blocked'
							? 'warn'
							: 'warn';

				return { label: verificationPill.label, variant: verificationPill.variant, icon };
			}

			return { label: 'Completed', variant: 'default' as const, icon: 'ok' };
		}

		return { label: s, variant: 'secondary' as const, icon: 'clock' };
	});

	// Meaningful factual counts — NEVER a guessed completion percentage
	const progressText = $derived.by(() => {
		if (!detail) return '';

		const parts: string[] = [];

		if (detail.run.plan && detail.run.plan.steps.length > 0) {
			const verified = detail.run.plan.steps.filter((s) => s.status === 'verified').length;

			parts.push(`${verified}/${detail.run.plan.steps.length} steps verified`);
		}

		if (detail.attempts.length > 0) {
			parts.push(`${detail.attempts.length} tool${detail.attempts.length === 1 ? '' : 's'}`);
		}

		const editedCount = new Set(detail.snapshots.map((s) => s.relPath)).size;

		if (editedCount > 0) {
			parts.push(`${editedCount} file${editedCount === 1 ? '' : 's'}`);
		}

		return parts.join(' · ');
	});

	const waitingReason = $derived.by(() => {
		if (!detail) return st?.disconnected ? 'Agent Service offline' : '';

		if (detail.run.status === 'waiting_approval') {
			return pendingApprovals[0]?.title ?? pendingMemories[0]?.title ?? 'Awaiting confirmation';
		}

		if (detail.run.status === 'waiting_input') {
			return pendingClarifications[0]?.title ?? 'Awaiting your answer';
		}

		if (st?.disconnected && !isTerminal) return 'Event stream disconnected';

		if (activity && !isTerminal) {
			const seconds = stageSeconds(activity, st?.activityAt ?? nowMs, nowMs);

			// a stage that just began needs no clock
			return seconds < 3 ? describeActivity(activity) : `${describeActivity(activity)} · ${seconds} s`;
		}

		return detail.run.currentAction ?? '';
	});

	const workspaceBadgeCount = $derived(
		(detail?.snapshots.length ? new Set(detail.snapshots.map((s) => s.relPath)).size : 0) +
			(detail?.artifacts.length ?? 0)
	);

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

	function questionsOf(dec: AgentDecision): AgentClarificationQuestion[] {
		return Array.isArray(dec.payload.questions)
			? (dec.payload.questions as AgentClarificationQuestion[])
			: [];
	}

	function draftOf(decId: string, qId: string) {
		return questionDrafts[`${decId}:${qId}`] ?? { freeText: '', selected: [] };
	}

	function toggleOpt(decId: string, q: AgentClarificationQuestion, label: string) {
		const key = `${decId}:${q.id}`;
		const cur = draftOf(decId, q.id);
		const selected = q.multiSelect
			? cur.selected.includes(label)
				? cur.selected.filter((x) => x !== label)
				: [...cur.selected, label]
			: [label];

		questionDrafts = { ...questionDrafts, [key]: { ...cur, selected } };
	}

	function setFree(decId: string, qId: string, freeText: string) {
		const key = `${decId}:${qId}`;
		const cur = draftOf(decId, qId);

		questionDrafts = { ...questionDrafts, [key]: { ...cur, freeText } };
	}

	async function submitClarification(dec: AgentDecision) {
		const answers: AgentClarificationAnswerEntry[] = questionsOf(dec).map((q) => {
			const d = draftOf(dec.id, q.id);

			if (d.selected.length === 0 && !d.freeText.trim()) {
				return { questionId: q.id, skipped: true };
			}

			return {
				...(d.freeText.trim() ? { freeText: d.freeText.trim() } : {}),
				questionId: q.id,
				...(d.selected.length > 0 ? { selected: d.selected } : {})
			};
		});

		await managedAgentStore.answerClarification(convId, dec.id, dec.actionRevision, answers);
	}

	function memDraft(dec: AgentDecision) {
		return (
			memoryDraftByDecision[dec.id] ?? {
				content: String(dec.payload.content ?? dec.detail ?? ''),
				scope: (dec.payload.scope === 'personal' ? 'personal' : 'workspace') as AgentMemoryScope
			}
		);
	}

	function openSmartTab() {
		if (pendingApprovals.length > 0 || (detail?.snapshots.length ?? 0) > 0) {
			void managedAgentStore.openWorkspaceTab('changes', { convId });
		} else if (detail?.run.plan) {
			void managedAgentStore.openWorkspaceTab('plan', { convId });
		} else if ((detail?.artifacts.length ?? 0) > 0) {
			void managedAgentStore.openWorkspaceTab('artifacts', { convId });
		} else {
			void managedAgentStore.openWorkspaceTab('activity', { convId });
		}
	}
</script>

{#if estopActive || st}
	<div
		class="pointer-events-auto mx-auto mb-2 w-full max-w-[var(--chat-content-max-width,48rem)] space-y-2 rounded-2xl border border-border bg-card/95 px-3 py-2 text-caption shadow-(--elevation-surface) backdrop-blur"
		data-testid="agent-summary-bar"
	>
		{#if estopActive}
			<div
				class="flex items-center justify-between gap-2 rounded-md border border-destructive/40 bg-destructive/15 px-2.5 py-1.5 text-destructive"
			>
				<span>
					<strong>Emergency Stop active:</strong>
					{managedAgentStore.health?.emergencyStop?.reason ?? 'Managed runs halted.'}
				</span>
				<Button
					onclick={() => void managedAgentStore.clearEmergencyStop()}
					size="sm"
					variant="outline"
				>
					Clear
				</Button>
			</div>
		{/if}

		{#if st}
			<!-- Compact single-row run summary bar (no guessed percentages) -->
			<div class="flex flex-wrap items-center gap-2">
				<Badge
					class="gap-1"
					title={statusInfo.label === 'Checks passed'
						? 'Observed verification checks passed (scoped only to checks actually run)'
						: statusInfo.label === 'Unverified'
							? 'The run finished, but no check confirmed its result'
							: undefined}
					variant={statusInfo.variant}
				>
					{#if statusInfo.icon === 'infer'}
						<Cpu class="size-3" />
					{:else if statusInfo.icon === 'tool'}
						<Wrench class="size-3" />
					{:else if statusInfo.icon === 'approval'}
						<ShieldAlert class="size-3" />
					{:else if statusInfo.icon === 'input'}
						<HelpCircle class="size-3" />
					{:else if statusInfo.icon === 'ok'}
						<CheckCircle2 class="size-3" />
					{:else if statusInfo.icon === 'warn'}
						<AlertTriangle class="size-3" />
					{:else if statusInfo.icon === 'clock' || statusInfo.icon === 'pause'}
						<Clock class="size-3" />
					{/if}
					<span>{statusInfo.label}</span>
				</Badge>

				{#if detail?.run.mode === 'plan'}
					<Badge variant="outline">Plan</Badge>
				{/if}

				{#if verificationPill && detail?.run.verifyEnabled && detail.run.status !== 'completed'}
					<Badge
						data-testid="agent-verify-status-pill"
						title={verificationPill.label === 'Checks passed'
							? 'Observed verification checks passed (scoped only to checks actually run)'
							: undefined}
						variant={verificationPill.variant}
					>
						{verificationPill.label}
					</Badge>
				{/if}

				{#if progressText}
					<span class="font-medium text-foreground/90 tabular-nums">{progressText}</span>
				{/if}

				{#if waitingReason}
					<span class="min-w-0 max-w-xs truncate text-muted-foreground" title={waitingReason}>
						{waitingReason}
					</span>
				{/if}

				{#if elapsedText}
					<span class="inline-flex items-center gap-1 text-muted-foreground tabular-nums">
						<Clock class="size-3" />
						{elapsedText}
					</span>
				{/if}

				<div class="ml-auto flex flex-wrap items-center gap-1.5">
					{#if detail?.run.mode === 'plan' && !isTerminal}
						<Button onclick={() => void managedAgentStore.approvePlan(convId)} size="sm">
							<Check class="size-3.5" />
							Approve Plan rev {detail.run.planRevision}
						</Button>
					{/if}
					{#if isPaused || detail?.pausing}
						<Button
							aria-label={detail?.pausing ? 'Carry on without pausing' : 'Resume run'}
							onclick={() => void managedAgentStore.resume(convId)}
							size="sm"
							title={detail?.pausing ? 'Carry on without pausing' : undefined}
							variant="outline"
						>
							<Play class="size-3.5" />
						</Button>
					{/if}
					{#if detail?.pausing}
						<Button
							onclick={() => void managedAgentStore.pause(convId, true)}
							size="sm"
							title="Stops the step at work instead of waiting for it"
							variant="outline"
						>
							Pause now
						</Button>
					{:else if detail && !isTerminal && !isPaused}
						<Button
							aria-label="Pause run"
							onclick={() => void managedAgentStore.pause(convId)}
							size="sm"
							title="Pauses once the step at work is finished"
							variant="outline"
						>
							<Pause class="size-3.5" />
						</Button>
					{/if}
					{#if detail && !isTerminal}
						<Button
							aria-label="Stop run"
							onclick={() => void managedAgentStore.cancelRun(convId)}
							size="sm"
							variant="destructive"
						>
							<Square class="size-3.5" />
						</Button>
					{/if}
					{#if st.disconnected}
						<Button
							onclick={() => void managedAgentStore.reattachConversation(convId)}
							size="sm"
							variant="outline"
						>
							<RefreshCw class="size-3.5" />
							Reconnect
						</Button>
					{/if}
					{#if detail}
						<Button
							aria-expanded={managedAgentStore.panelOpen}
							data-testid="workspace-panel-toggle"
							onclick={() => {
								if (managedAgentStore.panelOpen) managedAgentStore.toggleWorkspacePanel(false);
								else openSmartTab();
							}}
							size="sm"
							variant={managedAgentStore.panelOpen ? 'default' : 'outline'}
						>
							<PanelRight class="size-3.5" />
							<span>Workspace</span>
							{#if workspaceBadgeCount > 0}
								<span class="rounded bg-background/20 px-1 tabular-nums">{workspaceBadgeCount}</span>
							{/if}
						</Button>
					{/if}
					{#if detail}
						<Button
							aria-label="Export run"
							onclick={() => (exportOpen = true)}
							size="sm"
							title="Export run"
							variant="outline"
						>
							<Download class="size-3.5" />
						</Button>
					{/if}
					<a
						class="px-1 text-muted-foreground underline hover:text-foreground"
						href={resolve(ROUTES.AGENT)}
					>
						All runs
					</a>
				</div>
			</div>

			{#if st.error && st.disconnected}
				<p class="rounded bg-destructive/10 px-2.5 py-1.5 text-destructive">{st.error}</p>
			{/if}

			{#if activity?.notice && !isTerminal}
				<p
					class="flex items-start gap-2 rounded border border-border bg-muted/40 px-2.5 py-1.5"
					data-testid="agent-activity-notice"
					role="status"
				>
					<Clock class="mt-0.5 size-3.5 shrink-0" />
					<span>{activity.notice.message}</span>
				</p>
			{/if}

			{#if st.mcpWarning}
				<div
					class="flex items-center justify-between gap-2 rounded bg-amber-500/10 px-2.5 py-1.5 text-amber-700 dark:text-amber-300"
				>
					<span>{st.mcpWarning}</span>
					<Button
						onclick={() => void managedAgentStore.reconnectMcp(convId)}
						size="sm"
						variant="outline"
					>
						<RefreshCw class="size-3" />
						Retry MCP
					</Button>
				</div>
			{/if}

			{#if stallAdvisory}
				<div
					class="space-y-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-caption"
					data-testid="agent-stall-advisory"
				>
					<div class="flex items-start gap-2 text-amber-800 dark:text-amber-200">
						<AlertTriangle class="mt-0.5 size-3.5 shrink-0" />
						<div class="min-w-0 space-y-0.5">
							<div class="font-semibold">Safe boundary suggestion (Turn {stallAdvisory.turn})</div>
							<div>{stallAdvisory.reason} {stallAdvisory.suggestion}</div>
							<div class="text-caption-sm opacity-80">{stallAdvisory.streamNote}</div>
						</div>
					</div>
					<div class="flex flex-wrap items-center gap-1.5">
						<Button
							onclick={() => void managedAgentStore.keepGoing(convId)}
							size="sm"
							variant="outline"
						>
							Keep going
						</Button>
						<Button
							onclick={() => (queueGuidanceOpen = !queueGuidanceOpen)}
							size="sm"
							variant="outline"
						>
							Queue guidance
						</Button>
						<Button
							onclick={() =>
								void managedAgentStore.retryWithEvidence(convId, retryGuidanceDraft || undefined)}
							size="sm"
						>
							Stop &amp; retry with evidence
						</Button>
					</div>
					{#if queueGuidanceOpen}
						<form
							class="flex gap-1.5"
							onsubmit={(e) => {
								e.preventDefault();
								if (!queueGuidanceDraft.trim()) return;
								void managedAgentStore.steer(convId, queueGuidanceDraft.trim(), 'next_turn');
								queueGuidanceDraft = '';
								queueGuidanceOpen = false;
							}}
						>
							<Input
								bind:value={queueGuidanceDraft}
								class="h-7 flex-1 text-caption"
								placeholder="Guidance for next turn..."
							/>
							<Button size="sm" type="submit">Send</Button>
						</form>
					{/if}
				</div>
			{/if}

			{#if verification && detail?.run.verifyEnabled && (verification.blockedReason || verification.uncertaintyNote || verification.failedChecks.length > 0)}
				<div
					class="rounded-md border border-border/60 bg-muted/30 px-2.5 py-1.5 text-caption-sm text-muted-foreground"
					data-testid="agent-verify-summary"
				>
					{#if verification.blockedReason}
						<span class="font-medium text-destructive">Blocked:</span> {verification.blockedReason}
					{:else if verification.failedChecks.length > 0}
						<span class="font-medium text-destructive">Latest failure:</span>
						{verification.failedChecks[verification.failedChecks.length - 1]}
					{:else if verification.uncertaintyNote}
						<span class="font-medium text-foreground">Note:</span> {verification.uncertaintyNote}
					{/if}
					{#if verification.repairsUsed !== undefined && verification.maxRepairs !== undefined}
						<span class="ml-2 tabular-nums">
							Repairs: {verification.repairsUsed}/{verification.maxRepairs}
						</span>
					{/if}
				</div>
			{/if}

			<!-- Pending clarifications always render inline even when the right workspace panel is closed -->
			{#each pendingClarifications as dec (dec.id)}
				<div class="space-y-2 rounded-lg border border-primary/40 bg-primary/5 p-2.5">
					<div class="flex items-center gap-1.5 font-semibold text-primary">
						<HelpCircle class="size-3.5" />
						<span>Question</span>
					</div>
					{#each questionsOf(dec) as q (q.id)}
						{@const d = draftOf(dec.id, q.id)}
						<div class="space-y-1">
							<div class="font-medium">{q.question}</div>
							{#each q.options as opt (opt.label)}
								<label
									class="flex cursor-pointer items-center gap-2 rounded border border-border/60 bg-background px-2 py-1"
								>
									<input
										checked={d.selected.includes(opt.label)}
										name={`inline-${dec.id}-${q.id}`}
										onchange={() => toggleOpt(dec.id, q, opt.label)}
										type={q.multiSelect ? 'checkbox' : 'radio'}
									/>
									<span>{opt.label}</span>
									{#if opt.recommended}
										<Badge variant="outline">Recommended</Badge>
									{/if}
								</label>
							{/each}
							{#if q.allowFreeText}
								<Input
									class="h-7 text-caption"
									oninput={(e) => setFree(dec.id, q.id, (e.target as HTMLInputElement).value)}
									placeholder="Custom answer..."
									value={d.freeText}
								/>
							{/if}
						</div>
					{/each}
					<Button onclick={() => void submitClarification(dec)} size="sm">Submit Answer</Button>
				</div>
			{/each}

			{#each pendingMemories as dec (dec.id)}
				{@const md = memDraft(dec)}
				<div class="space-y-1.5 rounded-lg border border-primary/40 bg-primary/5 p-2.5">
					<div class="flex items-center gap-1.5 font-semibold text-primary">
						<Bookmark class="size-3.5" />
						<span>{dec.title}</span>
					</div>
					<textarea
						class="min-h-12 w-full rounded border border-input bg-background px-2 py-1 text-caption"
						oninput={(e) =>
							(memoryDraftByDecision = {
								...memoryDraftByDecision,
								[dec.id]: { ...md, content: (e.target as HTMLTextAreaElement).value }
							})}
						value={md.content}
					></textarea>
					<div class="flex items-center gap-2">
						<Button
							onclick={() =>
								void managedAgentStore.resolveDecision(
									convId,
									dec.id,
									dec.actionRevision,
									'approve',
									{ editedMemory: md }
								)}
							size="sm"
						>
							Save Memory
						</Button>
						<Button
							onclick={() =>
								void managedAgentStore.resolveDecision(convId, dec.id, dec.actionRevision, 'deny')}
							size="sm"
							variant="outline"
						>
							Reject
						</Button>
					</div>
				</div>
			{/each}

			<!-- Pending approvals (with per-hunk selection) always render inline even when panel is closed -->
			{#each pendingApprovals as dec (dec.id)}
				{@const hunks = hunksOf(dec)}
				{@const chosen = chosenHunks(dec)}
				<div class="space-y-2 rounded-lg border border-amber-500/40 bg-amber-500/5 p-2.5">
					<div
						class="flex items-center justify-between gap-2 font-semibold text-amber-700 dark:text-amber-300"
					>
						<span class="flex items-center gap-1.5">
							<ShieldAlert class="size-3.5" />
							{dec.title}
						</span>
						<div class="flex items-center gap-1.5">
							<Badge variant="outline">rev {dec.actionRevision}</Badge>
							{#if dec.flaggedReason}
						<div class="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-caption-sm font-medium text-amber-800 dark:text-amber-200">
							{dec.flaggedReason}
						</div>
					{/if}
					{#if hunks.length > 0}
								<button
									class="text-caption-sm underline hover:text-foreground"
									onclick={() => void managedAgentStore.openWorkspaceTab('changes', { convId })}
									type="button"
								>
									Inspect in panel
								</button>
							{/if}
						</div>
					</div>
					{#if dec.flaggedReason}
						<div class="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-caption-sm font-medium text-amber-800 dark:text-amber-200">
							{dec.flaggedReason}
						</div>
					{/if}
					{#if hunks.length > 0}
						<div class="max-h-48 space-y-1 overflow-auto">
							{#each hunks as h (h.index)}
								<div class="rounded border border-border bg-background">
									<label
										class="flex cursor-pointer items-center gap-2 bg-muted/50 px-2 py-0.5 font-mono text-caption-sm"
									>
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
						<pre class="max-h-40 overflow-auto rounded bg-muted p-2 font-mono text-caption-sm">{dec.detail}</pre>
					{/if}
					<div class="flex flex-wrap gap-1.5">
						{#if hunks.length > 1}
							<Button
								disabled={chosen.length === 0}
								onclick={() =>
									void managedAgentStore.resolveDecision(
										convId,
										dec.id,
										dec.actionRevision,
										'approve',
										{ acceptedHunks: chosen }
									)}
								size="sm"
							>
								Approve selected ({chosen.length}/{hunks.length})
							</Button>
							<Button
								onclick={() =>
									void managedAgentStore.resolveDecision(
										convId,
										dec.id,
										dec.actionRevision,
										'approve'
									)}
								size="sm"
								variant="outline"
							>
								Approve all
							</Button>
						{:else}
							<Button
								onclick={() =>
									void managedAgentStore.resolveDecision(
										convId,
										dec.id,
										dec.actionRevision,
										'approve'
									)}
								size="sm"
							>
								<Check class="size-3.5" />
								Approve
							</Button>
						{/if}
						<ChatAgentGrantButtons {convId} decision={dec} />
						<Button
							onclick={() =>
								void managedAgentStore.resolveDecision(convId, dec.id, dec.actionRevision, 'deny', {
									reason: 'Denied inline'
								})}
							size="sm"
							variant="outline"
						>
							<X class="size-3.5" />
							Deny
						</Button>
					</div>
				</div>
			{/each}

			{#if st.revertConflict}
				<div class="space-y-1.5 rounded-lg border border-destructive/40 bg-destructive/5 p-2.5">
					<div class="font-semibold text-destructive">
						Revert conflict on Turn {st.revertConflict.turnIndex}
					</div>
					{#each st.revertConflict.files as rf (rf.relPath)}
						<div class="rounded bg-background p-2 font-mono text-caption-sm">
							<div class="font-semibold">{rf.relPath}: {rf.status}</div>
							{#if rf.mergedPreview}
								<pre class="mt-1 max-h-32 overflow-auto rounded bg-muted p-1.5">{rf.mergedPreview}</pre>
							{/if}
						</div>
					{/each}
					<div class="flex gap-2">
						<Button
							onclick={() => managedAgentStore.clearRevertConflict(convId)}
							size="sm"
							variant="outline"
						>
							Keep my edits
						</Button>
						<Button
							onclick={() =>
								void managedAgentStore.revertTurn(convId, st.revertConflict!.turnIndex, 'force')}
							size="sm"
							variant="destructive"
						>
							Force restore
						</Button>
					</div>
				</div>
			{/if}
		{/if}
	</div>
{/if}

{#if detail}
	<DialogAgentRunExport
		bind:open={exportOpen}
		client={managedAgentStore.serviceClient}
		conversationId={convId}
		runId={detail.run.id}
	/>
{/if}
