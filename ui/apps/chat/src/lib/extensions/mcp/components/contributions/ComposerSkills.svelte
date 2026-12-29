<script lang="ts">
	import { Badge } from '@ggml-org/llama-ui/ui/badge';
	import {
		ChatFormPickerList,
		ChatFormPickerListItem,
		ChatFormPickerListItemSkeleton,
		ChatFormPickerPopover
	} from '#lib/components/app/chat/index.ts';
	import { KeyboardKey } from '#lib/enums/index.ts';
	import {
		addLoadingSkill,
		loadSkillIntoChip,
		searchSkills,
		type SkillSummary
	} from '#lib/extensions/mcp/composer-skills.ts';
	import type { ComposerPickerProps } from '#lib/extensions/points/composer.ts';
	import { uuid } from '#lib/utils/index.ts';

	let { anchor, composer, isOpen, onClose, query }: ComposerPickerProps = $props();

	let skills = $state<SkillSummary[]>([]);
	let isLoading = $state(false);
	let loadError = $state<string | null>(null);
	let selectedIndex = $state(0);
	let internalSearchQuery = $state('');
	let scrollTrigger = $state(0);
	let wasOpen = $state(false);

	$effect(() => {
		if (isOpen && !wasOpen) {
			wasOpen = true;
			internalSearchQuery = query;
			selectedIndex = 0;
			loadError = null;
		} else if (!isOpen && wasOpen) {
			wasOpen = false;
			internalSearchQuery = '';
			loadError = null;
			skills = [];
		}
	});

	$effect(() => {
		if (!isOpen) return;

		const currentQuery = internalSearchQuery;
		const controller = new AbortController();
		const timer = setTimeout(async () => {
			isLoading = true;
			loadError = null;

			try {
				const result = await searchSkills(currentQuery, 40, controller.signal);

				if (controller.signal.aborted) return;

				skills = result.skills;
				loadError = result.error ?? null;
				selectedIndex = 0;
			} catch (err) {
				if (controller.signal.aborted) return;

				skills = [];
				loadError = err instanceof Error ? err.message : 'Failed to search skills.';
			} finally {
				if (!controller.signal.aborted) {
					isLoading = false;
				}
			}
		}, 150);

		return () => {
			clearTimeout(timer);
			controller.abort();
		};
	});

	$effect(() => {
		if (skills.length > 0 && selectedIndex >= skills.length) {
			selectedIndex = 0;
		}
	});

	function selectSkill(skill: SkillSummary) {
		const placeholderId = uuid();

		addLoadingSkill(composer, placeholderId, skill);
		onClose();
		void loadSkillIntoChip(composer, placeholderId, skill);
	}

	export function handleKeydown(event: KeyboardEvent): boolean {
		if (!isOpen) return false;

		if (event.key === KeyboardKey.ESCAPE) {
			event.preventDefault();
			onClose();

			return true;
		}

		if (event.key === KeyboardKey.ARROW_DOWN) {
			event.preventDefault();

			if (skills.length > 0) {
				selectedIndex = (selectedIndex + 1) % skills.length;
				scrollTrigger++;
			}

			return true;
		}

		if (event.key === KeyboardKey.ARROW_UP) {
			event.preventDefault();

			if (skills.length > 0) {
				selectedIndex = selectedIndex === 0 ? skills.length - 1 : selectedIndex - 1;
				scrollTrigger++;
			}

			return true;
		}

		if (event.key === KeyboardKey.ENTER) {
			event.preventDefault();

			if (skills[selectedIndex]) {
				selectSkill(skills[selectedIndex]);
			}

			return true;
		}

		return false;
	}
</script>

<ChatFormPickerPopover
	bind:isOpen
	customAnchor={anchor}
	{onClose}
	onKeydown={handleKeydown}
	srLabel="Open skill picker"
>
	<ChatFormPickerList
		bind:searchQuery={internalSearchQuery}
		emptyMessage={loadError ?? 'No matching skills found'}
		{isLoading}
		itemKey={(skill) => skill.id}
		items={skills}
		{scrollTrigger}
		searchPlaceholder="Search skills (e.g. rea, debugging, superpowers)..."
		{selectedIndex}
		showSearchInput={true}
	>
		{#snippet item(skill, index, isSelected)}
			<ChatFormPickerListItem
				dataIndex={index}
				{isSelected}
				onclick={() => selectSkill(skill)}
			>
				<div class="min-w-0 flex-1 space-y-0.5">
					<div class="flex items-center gap-2">
						<span class="truncate text-body-sm font-medium">{skill.name}</span>
						<Badge class="shrink-0" variant="secondary">{skill.source}</Badge>
					</div>

					{#if skill.description}
						<p class="line-clamp-2 text-caption text-muted-foreground">{skill.description}</p>
					{/if}
				</div>
			</ChatFormPickerListItem>
		{/snippet}

		{#snippet skeleton()}
			<ChatFormPickerListItemSkeleton showBadge titleWidth="w-40" />
		{/snippet}
	</ChatFormPickerList>
</ChatFormPickerPopover>
