<script lang="ts">
	import { CollapsibleContentBlock, MarkdownContent } from '#lib/components/app/index.ts';
	import { REASONING_SCROLL_AT_BOTTOM_THRESHOLD_PX } from '#lib/constants/index.ts';
	import { AgenticSectionType, ReasoningOutcome } from '#lib/enums/index.ts';
	import type { AgenticSection, DatabaseMessageExtra } from '#lib/types/index.ts';

	interface Props {
		section: AgenticSection;
		open: boolean;
		isStreaming: boolean;
		hasReasoningError?: boolean;
		/** How the thought ended as the run that wrote it reports it; left out for a reply the browser wrote. */
		outcome?: ReasoningOutcome;
		attachments?: DatabaseMessageExtra[];
		onToggle?: () => void;
	}

	let {
		attachments,
		hasReasoningError = false,
		isStreaming,
		onToggle,
		open,
		outcome,
		section
	}: Props = $props();

	const REASONING_HEADER = 'Reasoning';
	const REASONING_HEADER_PENDING = 'Reasoning...';
	const REASONING_SUBTITLE_ERROR = 'Error';
	const REASONING_SUBTITLE_CANCELLED = 'Cancelled';
	const REASONING_SUBTITLE_BY_OUTCOME: Partial<Record<ReasoningOutcome, string>> = {
		[ReasoningOutcome.CANCELLED]: REASONING_SUBTITLE_CANCELLED,
		[ReasoningOutcome.FAILED]: 'Failed',
		[ReasoningOutcome.INTERRUPTED]: 'Interrupted'
	};

	const isPending = $derived(section.type === AgenticSectionType.REASONING_PENDING);
	const title = $derived(isPending && isStreaming ? REASONING_HEADER_PENDING : REASONING_HEADER);
	const subtitle = $derived.by(() => {
		if (outcome !== undefined) {
			return REASONING_SUBTITLE_BY_OUTCOME[outcome] ?? (isStreaming ? '' : undefined);
		}

		if (section.wasInterrupted) {
			if (hasReasoningError) return REASONING_SUBTITLE_ERROR;

			// a reply may end in a thought and be finished: only a stop makes it cancelled
			if (section.wasStopped) return REASONING_SUBTITLE_CANCELLED;
		}

		return isStreaming ? '' : undefined;
	});
	const shimmerTitle = $derived(isPending && isStreaming);

	let scrollEl: HTMLDivElement | undefined = $state();

	const SCROLL_BOTTOM_THRESHOLD_PX = REASONING_SCROLL_AT_BOTTOM_THRESHOLD_PX;

	let userScrolledUp = $state(false);
	let lastScrollTop = 0;
	let pendingFrame: number | null = null;

	function isAtBottom(): boolean {
		if (!scrollEl) return false;

		return (
			scrollEl.scrollHeight - scrollEl.clientHeight - scrollEl.scrollTop <=
			SCROLL_BOTTOM_THRESHOLD_PX
		);
	}

	function scrollToBottomOnFrame() {
		if (pendingFrame !== null || !scrollEl || userScrolledUp) return;

		pendingFrame = requestAnimationFrame(() => {
			pendingFrame = null;

			// User may scroll between scheduling and paint.
			if (scrollEl && !userScrolledUp) {
				scrollEl.scrollTop = scrollEl.scrollHeight;
			}
		});
	}

	function handleScrollEvent() {
		if (!scrollEl) return;

		const isScrollingUp = scrollEl.scrollTop < lastScrollTop;

		if (isScrollingUp && !isAtBottom()) {
			userScrolledUp = true;
		} else if (isAtBottom()) {
			userScrolledUp = false;
		}

		lastScrollTop = scrollEl.scrollTop;
	}

	$effect(() => {
		void section.content;

		if (!scrollEl || !isPending || !isStreaming) return;

		scrollToBottomOnFrame();
	});

	$effect(() => {
		// Layout shifts that don't change section.content (markdown re-parse,
		// syntax-highlight settle, image loads).
		if (!scrollEl || !isPending || !isStreaming) return;

		const observer = new MutationObserver(() => scrollToBottomOnFrame());

		observer.observe(scrollEl, {
			characterData: true,
			childList: true,
			subtree: true
		});

		return () => observer.disconnect();
	});

	$effect(() => {
		// Pin to bottom at the start of each round.
		if (!isPending) {
			userScrolledUp = false;
			lastScrollTop = 0;
		}
	});
</script>

<CollapsibleContentBlock
	class="my-2"
	{onToggle}
	{open}
	pinnedChevron
	{shimmerTitle}
	{subtitle}
	{title}
>
	<div bind:this={scrollEl} class="reasoning-content" onscroll={handleScrollEvent}>
		<MarkdownContent {attachments} class="text-muted-foreground" content={section.content} />
	</div>
</CollapsibleContentBlock>

<style>
	.reasoning-content {
		/* page zoom shrinks the viewport, keep the box inside it */
		max-height: min(28rem, 50dvh);
		overflow-y: auto;
		scrollbar-gutter: stable;
		padding-right: 0.25rem;
	}
</style>
