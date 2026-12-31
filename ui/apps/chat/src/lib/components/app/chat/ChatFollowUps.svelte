<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { X } from '@lucide/svelte';
	import { followUpsStore } from '#lib/stores/chat/follow-ups.svelte.ts';
	import { conversationsStore } from '#lib/stores/index.ts';

	const convId = $derived(conversationsStore.activeConversation?.id);
	const lastMessageId = $derived(conversationsStore.activeMessages.at(-1)?.id);
	const items = $derived(followUpsStore.of(convId, lastMessageId));

	function dismiss() {
		if (convId) followUpsStore.dismiss(convId);
	}
</script>

{#if items.length > 0}
	<div
		aria-label="Suggested messages"
		class="mt-4 flex w-full items-start gap-2"
		data-slot="follow-ups"
		role="group"
	>
		<div class="flex min-w-0 flex-1 flex-wrap gap-2">
			{#each items as { isRecommended, text } (text)}
				<Button
					class={[
						'h-auto max-w-full py-1.5 text-left font-normal whitespace-normal',
						isRecommended && 'border-primary'
					]}
					onclick={() => {
						followUpsStore.onPick?.(text);
						dismiss();
					}}
					size="sm"
					variant="outline"
				>
					<span class="min-w-0 break-words">{text}</span>

					{#if isRecommended}
						<Badge variant="outline">Recommended</Badge>
					{/if}
				</Button>
			{/each}
		</div>

		<Button
			aria-label="Hide the suggestions"
			class="shrink-0"
			onclick={dismiss}
			size="icon-sm"
			variant="ghost"
		>
			<X class="size-icon-sm" />
		</Button>
	</div>
{/if}
