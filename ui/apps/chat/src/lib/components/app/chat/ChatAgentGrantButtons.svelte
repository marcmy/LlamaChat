<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import type { AgentDecision, AgentGrantOffer } from '#lib/services/agent-service.client.ts';
	import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';

	interface Props {
		convId: string;
		decision: AgentDecision;
	}

	let { convId, decision }: Props = $props();

	const offers = $derived(
		Array.isArray(decision.payload.grants) ? (decision.payload.grants as AgentGrantOffer[]) : []
	);
</script>

{#each offers as offer (offer.scope)}
	{#if offer.scope === 'app' && offer.sensitive}
		<p class="w-full text-caption">{offer.name} can run any command that is typed into it.</p>
	{/if}

	<Button
		class="max-w-full"
		onclick={() =>
			void managedAgentStore.resolveDecision(
				convId,
				decision.id,
				decision.actionRevision,
				'approve',
				{ grant: offer.scope }
			)}
		size="sm"
		title={offer.scope === 'app'
			? 'Click, type, press keys and use controls in this app until this run ends'
			: 'Open apps, click, type and press keys in any app until this run ends. Terminals, code editors and the Run dialog still ask.'}
		variant="outline"
	>
		<span class="truncate">
			{offer.scope === 'app'
				? `Allow ${offer.name} for this run`
				: 'Allow all desktop use for this run'}
		</span>
	</Button>
{/each}
