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
	/** Beginnings of the shell commands that would not ask again, such as `npm test`. */
	const shellPrefixes = $derived(
		Array.isArray(decision.payload.shellPrefixes)
			? (decision.payload.shellPrefixes as string[])
			: []
	);
	const RUNS_SCRIPTS = /^(?:python3?|py|node|deno|bun|ruby|perl|php)(?:\.exe)?$/i;
	const scriptRunner = $derived(shellPrefixes.find((prefix) => RUNS_SCRIPTS.test(prefix)));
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

{#if shellPrefixes.length > 0}
	{#if scriptRunner}
		<p class="w-full text-caption">{scriptRunner} can run any script it is given.</p>
	{/if}

	<Button
		class="max-w-full"
		onclick={() =>
			void managedAgentStore.resolveDecision(
				convId,
				decision.id,
				decision.actionRevision,
				'approve',
				{ grant: 'shell' }
			)}
		size="sm"
		title="Commands that begin like this run without asking until this run ends. Deleting, downloading and the like still ask."
		variant="outline"
	>
		<span class="truncate">Allow {shellPrefixes.join(', ')} for this run</span>
	</Button>
{/if}
