<script lang="ts">
	import { CircleQuestionMark } from '@lucide/svelte';
	import type { AgenticSection } from '#lib/types/index.ts';
	import { readQuestions, shownAnswer } from '#lib/utils/ask-user.ts';

	interface Props {
		section: AgenticSection;
		/** The question waits for its answer: the card that takes it shows the question itself. */
		isOpen?: boolean;
	}

	let { isOpen = false, section }: Props = $props();

	const questions = $derived(readQuestions(section.toolArgs));
</script>

{#if !isOpen}
	{#each questions as q, index (q.id)}
		{@const answer = shownAnswer(section.toolResult, index)}
		<div class="my-2 flex items-start gap-2 text-body-sm" data-slot="asked-question">
			<CircleQuestionMark class="mt-0.5 size-icon-sm shrink-0 text-muted-foreground" />

			<div class="min-w-0 break-words">
				<span class="text-muted-foreground">{q.question}</span>

				{#if answer}
					<div class="font-medium whitespace-pre-wrap">{answer}</div>
				{/if}
			</div>
		</div>
	{/each}
{/if}
