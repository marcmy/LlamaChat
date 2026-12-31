<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Checkbox } from '@ggml-org/llama-ui/ui/checkbox';
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { Loader2 } from '@lucide/svelte';
	import {
		type AgentRunExportSelection,
		buildAgentRunExport
	} from '#lib/services/agent-run-export.service.ts';
	import type { AgentServiceClient } from '#lib/services/agent-service.client.ts';
	import { ConversationTransferService } from '#lib/services/conversation-transfer.service.ts';
	import { toast } from 'svelte-sonner';

	interface Props {
		open: boolean;
		client: AgentServiceClient;
		runId: string;
		/** Set where the run belongs to a chat, to offer the chat's other runs too. */
		conversationId?: string | null;
	}

	let { client, conversationId = null, open = $bindable(), runId }: Props = $props();

	const NOTHING: AgentRunExportSelection = {
		artifacts: false,
		payloads: false,
		reasoning: false,
		screenshots: false
	};
	const OPTIONS: Array<{ hint: string; key: keyof AgentRunExportSelection; label: string }> = [
		{
			hint: 'What each tool was asked and answered, including text the agent typed and file paths.',
			key: 'payloads',
			label: 'Tool arguments and results'
		},
		{ hint: 'What the model thought between the steps.', key: 'reasoning', label: 'Reasoning' },
		{
			hint: 'Pictures of your windows as the agent saw them, and pictures you attached.',
			key: 'screenshots',
			label: 'Screenshots and pictures'
		},
		{ hint: 'Long outputs the tools stored as files.', key: 'artifacts', label: 'Stored files' }
	];

	let selection = $state<AgentRunExportSelection>({ ...NOTHING });
	let allRuns = $state(false);
	let conversationRuns = $state<string[]>([]);
	let busy = $state(false);

	const isZip = $derived(
		selection.screenshots || selection.artifacts || (allRuns && conversationRuns.length > 1)
	);

	$effect(() => {
		if (!open) return;

		// asked for anew each time: private parts are never on because they were on before
		selection = { ...NOTHING };
		allRuns = false;
		conversationRuns = [];

		const wanted = conversationId;

		if (!wanted) return;

		void client
			.listRuns(200, wanted)
			.then((runs) => {
				if (open && conversationId === wanted) conversationRuns = runs.map((run) => run.id);
			})
			.catch(() => {});
	});

	async function handleExport() {
		busy = true;

		try {
			const ids = allRuns && conversationRuns.length > 1 ? conversationRuns.toReversed() : [runId];
			const file = await buildAgentRunExport(client, ids, { ...selection });

			ConversationTransferService.triggerDownload(file.blob, file.name);

			if (file.missing > 0) {
				toast.warning(`${file.missing} pictures are no longer stored and were left out.`);
			}

			open = false;
		} catch (err) {
			toast.error(err instanceof Error ? err.message : 'The export failed');
		} finally {
			busy = false;
		}
	}
</script>

<Dialog.Root bind:open>
	<Dialog.Content class="max-w-md">
		<Dialog.Header>
			<Dialog.Title>Export Agent run</Dialog.Title>

			<Dialog.Description>
				Always included: messages, the steps in order, times, token counts, errors and approvals.
				Known passwords and keys are removed. Tick what else you want.
			</Dialog.Description>
		</Dialog.Header>

		<div class="space-y-3" data-testid="agent-export-options">
			{#each OPTIONS as option (option.key)}
				<label class="flex cursor-pointer items-start gap-2.5">
					<Checkbox bind:checked={selection[option.key]} class="mt-0.5" />

					<span>
						<span class="block text-body-sm">{option.label}</span>

						<span class="block text-caption text-muted-foreground">{option.hint}</span>
					</span>
				</label>
			{/each}

			{#if conversationRuns.length > 1}
				<label class="flex cursor-pointer items-center gap-2.5 border-t border-border/60 pt-3">
					<Checkbox bind:checked={allRuns} />

					<span class="text-body-sm">All {conversationRuns.length} runs of this chat</span>
				</label>
			{/if}
		</div>

		<Dialog.Footer>
			<Button disabled={busy} onclick={() => (open = false)} variant="outline">Cancel</Button>

			<Button disabled={busy} onclick={() => void handleExport()}>
				{#if busy}
					<Loader2 class="animate-spin" />
				{/if}

				Export as {isZip ? 'ZIP' : 'JSON'}
			</Button>
		</Dialog.Footer>
	</Dialog.Content>
</Dialog.Root>
