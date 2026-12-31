<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Check, CircleQuestionMark } from '@lucide/svelte';
	import type {
		AgentClarificationAnswerEntry,
		AgentClarificationQuestion
	} from '#lib/services/agent-service.client.ts';
	import { SvelteMap } from 'svelte/reactivity';

	interface Props {
		questions: AgentClarificationQuestion[];
		/** Sends the answers. The card takes no second answer until this settles. */
		onAnswer: (answers: AgentClarificationAnswerEntry[]) => void | Promise<void>;
	}

	let { onAnswer, questions }: Props = $props();

	const picked = new SvelteMap<string, string[]>();
	const typed = new SvelteMap<string, string>();

	let isSending = $state(false);

	// one question with one pick: the click on an option is the whole answer
	const answersOnClick = $derived(questions.length === 1 && !questions[0].multiSelect);
	const canSkip = $derived(questions.every((q) => q.allowSkip));

	function isAnswered(q: AgentClarificationQuestion): boolean {
		return Boolean(picked.get(q.id)?.length || typed.get(q.id)?.trim());
	}

	// what may be skipped can stay empty, but an answer with nothing in it is the Skip button's
	const canSend = $derived(
		questions.some(isAnswered) && questions.every((q) => q.allowSkip || isAnswered(q))
	);

	async function send(answers: AgentClarificationAnswerEntry[]) {
		if (isSending) return;

		isSending = true;

		try {
			await onAnswer(answers);
		} finally {
			isSending = false;
		}
	}

	function sendAll() {
		if (!canSend) return;

		void send(
			questions.map((q) => {
				const freeText = typed.get(q.id)?.trim();
				const selected = picked.get(q.id);

				return isAnswered(q)
					? {
							questionId: q.id,
							...(selected?.length ? { selected } : {}),
							...(freeText ? { freeText } : {})
						}
					: { questionId: q.id, skipped: true };
			})
		);
	}

	function pick(q: AgentClarificationQuestion, label: string) {
		if (answersOnClick) {
			void send([{ questionId: q.id, selected: [label] }]);

			return;
		}

		const now = picked.get(q.id) ?? [];

		if (now.includes(label)) {
			picked.set(
				q.id,
				now.filter((l) => l !== label)
			);
		} else {
			picked.set(q.id, q.multiSelect ? [...now, label] : [label]);
		}
	}
</script>

<div
	aria-label="Question"
	class="my-2 space-y-4 rounded-lg border border-(--action-card-border) bg-card p-3"
	data-slot="question-card"
	role="group"
>
	{#each questions as q, index (index)}
		<div class="space-y-2">
			<div class="flex items-start gap-2 text-body-sm">
				<CircleQuestionMark class="mt-0.5 size-icon-sm shrink-0 text-muted-foreground" />

				<span class="min-w-0 font-medium break-words whitespace-pre-wrap">{q.question}</span>
			</div>

			{#if q.dependsOnNote}
				<p class="text-caption text-muted-foreground">{q.dependsOnNote}</p>
			{/if}

			{#if q.multiSelect && q.options.length > 0}
				<p class="text-caption text-muted-foreground">Pick as many as fit.</p>
			{/if}

			{#each q.options as option, index (index)}
				{const isPicked = $derived(picked.get(q.id)?.includes(option.label) ?? false)}
				<button
					aria-pressed={answersOnClick ? undefined : isPicked}
					class={[
						'flex w-full cursor-pointer items-start gap-2 rounded-md border px-3 py-2 text-left text-body-sm transition-colors hover:bg-muted disabled:cursor-default disabled:opacity-60',
						isPicked ? 'border-primary bg-muted' : 'border-border'
					]}
					disabled={isSending}
					onclick={() => pick(q, option.label)}
					type="button"
				>
					<span class="min-w-0 flex-1 break-words">
						<span class="font-medium">{option.label}</span>

						{#if option.recommended}
							<Badge class="ml-1.5" variant="outline">Recommended</Badge>
						{/if}

						{#if option.description}
							<span class="block text-caption text-muted-foreground">{option.description}</span>
						{/if}
					</span>

					{#if isPicked}
						<Check class="mt-0.5 size-icon-sm shrink-0" />
					{/if}
				</button>
			{/each}

			{#if q.allowFreeText}
				<Input
					bind:value={() => typed.get(q.id) ?? '', (value) => typed.set(q.id, value)}
					aria-label="Your own answer to: {q.question}"
					disabled={isSending}
					onkeydown={(event) => {
						// Enter also confirms a word in an input method, which must not send it
						if (event.key !== 'Enter' || event.isComposing) return;

						event.preventDefault();
						sendAll();
					}}
					placeholder={q.options.length > 0 ? 'Or type your own answer' : 'Type your answer'}
				/>
			{/if}
		</div>
	{/each}

	<div class="flex flex-wrap items-center gap-2">
		{#if !answersOnClick || questions.some((q) => q.allowFreeText)}
			<Button disabled={!canSend || isSending} onclick={sendAll} size="sm">Send answer</Button>
		{/if}

		{#if canSkip}
			<Button
				disabled={isSending}
				onclick={() => void send(questions.map((q) => ({ questionId: q.id, skipped: true })))}
				size="sm"
				variant="outline"
			>
				Skip
			</Button>
		{/if}
	</div>
</div>
