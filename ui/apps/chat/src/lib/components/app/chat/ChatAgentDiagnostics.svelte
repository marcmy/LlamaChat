<script lang="ts">
	import type { AgentMetricSummary, AgentRunTotals } from '#lib/services/agent-service.client.ts';
	import { cacheSharePercent, performanceRows } from '#lib/utils/agent-performance.ts';

	interface Props {
		performance?: Record<string, AgentMetricSummary> | null;
		totals?: AgentRunTotals | null;
	}

	let { performance = null, totals = null }: Props = $props();

	const rows = $derived(performanceRows(performance));
	const cacheShare = $derived(cacheSharePercent(totals));
	const images = $derived(performance?.images_in_request);
</script>

{#if rows.length > 0 || (totals && totals.requests > 0)}
	<details
		class="rounded-lg border border-border bg-muted/15 px-2.5 py-2 text-caption"
		data-testid="agent-diagnostics"
	>
		<summary class="cursor-pointer font-medium">Performance</summary>

		<div class="mt-2 space-y-2 border-t border-border/50 pt-2">
			{#if totals && totals.requests > 0}
				<p class="text-caption-sm text-muted-foreground">
					Whole run, all {totals.requests} model requests together:
					{totals.prompt_n.toLocaleString()} tokens read{#if cacheShare !== null}, another
						{totals.cache_n.toLocaleString()} reused ({cacheShare}%){/if},
					{totals.predicted_n.toLocaleString()} written.
					{#if images}Pictures in the last request: {images.last}.{/if}
				</p>
			{/if}

			{#if rows.length > 0}
				<table class="w-full text-caption-sm">
					<thead class="text-muted-foreground">
						<tr>
							<th class="py-0.5 text-left font-normal">Recent steps</th>

							<th class="py-0.5 pl-2 text-right font-normal">Typical</th>

							<th class="py-0.5 pl-2 text-right font-normal">Slowest 5%</th>

							<th class="py-0.5 pl-2 text-right font-normal">Count</th>
						</tr>
					</thead>

					<tbody class="tabular-nums">
						{#each rows as row (row.label)}
							<tr>
								<td class="py-0.5">{row.label}</td>

								<td class="py-0.5 pl-2 text-right whitespace-nowrap">{row.typical}</td>

								<td class="py-0.5 pl-2 text-right whitespace-nowrap">{row.slow}</td>

								<td class="py-0.5 pl-2 text-right">{row.count}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/if}
		</div>
	</details>
{/if}
