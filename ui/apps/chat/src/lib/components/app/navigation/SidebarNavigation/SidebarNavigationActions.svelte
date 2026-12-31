<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { KeyboardShortcutInfo } from '#lib/components/app/index.ts';
	import {
		ICON_CLASS_DEFAULT,
		KEY_HOVER_FILL_CLASS,
		SIDEBAR_ACTIONS_ITEMS,
		SIDEBAR_ROW_HOVER_CLASS
	} from '#lib/constants/index.ts';
	import { SidebarAction, TooltipSide } from '#lib/enums/index.ts';
	import { deviceStore, uiStore } from '#lib/stores/index.ts';
	import type { DesktopIconStripItem } from '#lib/types/index.ts';
	import { hapticTap } from '#lib/utils/index.ts';
	import { goto } from '#lib/utils/navigation.ts';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import type { Component } from 'svelte';

	interface Props {
		class: string;
		/** The items to show: the sidebar's own actions unless given. */
		items?: DesktopIconStripItem[];
		/** Show the items as bare icon keys, for the collapsed sidebar's rail. */
		rail?: boolean;
		onAction?: (action: SidebarAction) => void;
		/** Follows a route item, so a phone can open its page behind the sidebar and then close it. */
		onNavigate?: (go: () => Promise<unknown>) => void;
	}

	/** What a tooltip hands its trigger: attributes and handlers, the click handler among them. */
	type TriggerProps = Record<string, unknown> & { onclick?: (event: MouseEvent) => void };

	// each one answers the pointer over half the gap above and below it too, so the hover fill
	// passes straight to the next one
	const ROW_CLASS =
		'relative md:h-(--sidebar-action-height) md:after:absolute md:after:inset-x-0 md:after:inset-y-[calc(var(--row-gap)/-2)]';
	const RAIL_KEY_CLASS =
		'relative size-(--rail-key-size) md:after:absolute md:after:inset-x-0 md:after:inset-y-[calc(var(--rail-gap)/-2)]';

	let {
		class: className,
		items = SIDEBAR_ACTIONS_ITEMS,
		onAction,
		onNavigate,
		rail = false
	}: Props = $props();

	// the models manager stays desktop-only: a phone picks its models in the selector; a phone
	// reaches search from the round key at the top of the sidebar instead. Models and Settings wait
	// behind their settings
	const actions = $derived(
		items.filter(
			(item) =>
				uiStore.isSidebarActionShown(item.action) &&
				(!deviceStore.isMobile ||
					(item.action !== SidebarAction.MANAGE_MODELS && item.action !== SidebarAction.SEARCH))
		)
	);
	/** The address a route item links to: `#/agent` with the hash router, never the bare route id. */
	function itemHref(item: DesktopIconStripItem): ReturnType<typeof resolve> | undefined {
		return item.route ? resolve(item.route) : undefined;
	}

	/** Runs one icon strip item: a sidebar action or a route. */
	function runItem(item: DesktopIconStripItem, event: MouseEvent): void {
		if (item.action) {
			onAction?.(item.action);

			return;
		}

		const href = itemHref(item);

		// the browser opens a new tab or window itself
		if (
			!href ||
			event.button !== 0 ||
			event.ctrlKey ||
			event.metaKey ||
			event.shiftKey ||
			event.altKey
		)
			return;

		// the link would navigate too, before a phone has its page ready behind the sidebar
		event.preventDefault();

		if (onNavigate) onNavigate(() => goto(href));
		else void goto(href);
	}

	function isItemActive(item: DesktopIconStripItem): boolean {
		if (item.activeRouteId) {
			return page.route.id === item.activeRouteId;
		}

		if (item.activeRoutePrefix) {
			return !!page.route.id?.startsWith(item.activeRoutePrefix);
		}

		if (item.activeUrlIncludes) {
			return page.url?.hash?.includes(item.activeUrlIncludes) ?? false;
		}

		return false;
	}
</script>

{#snippet itemIcon(IconComponent: Component)}
	<IconComponent class="{ICON_CLASS_DEFAULT} max-md:size-5.5" />
{/snippet}

<!-- one action: a row in the open sidebar, a round key on the rail, where it is the tooltip's trigger -->
{#snippet actionButton(item: DesktopIconStripItem, triggerProps: TriggerProps = {})}
	{@const isActive = isItemActive(item)}

	<Button
		{...triggerProps}
		aria-label={rail ? item.tooltip : undefined}
		class="transition-[scale] backdrop-blur-none! {rail
			? `${RAIL_KEY_CLASS} rounded-full ${KEY_HOVER_FILL_CLASS}`
			: `${ROW_CLASS} ${SIDEBAR_ROW_HOVER_CLASS} w-full min-w-9 justify-between px-2 md:px-(--sidebar-row-padding) hover:[&>kbd]:opacity-100 rounded-(--surface-row-radius) max-md:h-12 max-md:rounded-2xl max-md:px-3 max-md:text-body`} {isActive
			? 'selected-row-surface text-accent-foreground'
			: ''}"
		href={itemHref(item)}
		onclick={(event: MouseEvent) => {
			triggerProps.onclick?.(event);

			// a phone confirms the tap by feel, as a native list does
			if (deviceStore.isMobile) hapticTap();

			runItem(item, event);
		}}
		size={rail ? 'icon' : 'default'}
		variant="ghost"
	>
		{#if rail}
			{@render itemIcon(item.icon)}
		{:else}
			<span class="flex min-w-0 items-center gap-2.5 max-md:gap-3.5 max-md:px-0.5">
				{@render itemIcon(item.icon)}

				<span class="min-w-0 truncate opacity-(--sidebar-fade)">{item.tooltip}</span>
			</span>

			{#if item.keys}
				<KeyboardShortcutInfo keys={item.keys} />
			{/if}
		{/if}
	</Button>
{/snippet}

<!-- the rail pads its end by what its rows lack, so both are as tall and what follows stays in place -->
<div
	class="{className} sidebar-actions flex flex-col {rail
		? 'md:gap-(--rail-gap) md:pt-[calc(var(--rail-gap)/2)] md:pb-[calc((var(--rail-gap)-var(--row-gap))/2)]'
		: 'md:gap-(--row-gap) md:pt-[calc(var(--row-gap)/2)]'}"
>
	{#each actions as item (item.tooltip)}
		<div>
			{#if rail}
				<Tooltip.Root>
					<Tooltip.Trigger>
						{#snippet child({ props })}
							{@render actionButton(item, props)}
						{/snippet}
					</Tooltip.Trigger>

					<Tooltip.Content side={TooltipSide.RIGHT}>
						<p>{item.tooltip}</p>
					</Tooltip.Content>
				</Tooltip.Root>
			{:else}
				{@render actionButton(item)}
			{/if}
		</div>
	{/each}
</div>

<style>
	.sidebar-actions {
		--row-gap: 0.125rem;
		--rail-key-size: 2.25rem;
		/* a rail key is smaller than a row: its gap takes the difference, which keeps each icon in one place */
		--rail-gap: calc(var(--sidebar-action-height) + var(--row-gap) - var(--rail-key-size));
	}
</style>
