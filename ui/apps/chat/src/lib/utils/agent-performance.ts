import type { AgentMetricSummary, AgentRunTotals } from '#lib/services/agent-service.client.ts';

export interface PerformanceRow {
	label: string;
	/** The middle value: half of the recent ones were faster. */
	typical: string;
	/** Only one in twenty was slower. */
	slow: string;
	count: number;
}

// in the order they happen in a step; names as the Agent Service records them
const ROWS: Array<[metric: string, label: string]> = [
	['between_actions_ms', 'From one desktop action to the next'],
	['queue_wait_ms', 'Waiting for the model'],
	['prompt_ms', 'Reading the context and pictures'],
	['generation_ms', 'Reasoning and writing'],
	['reasoning_ms', '… of that, reasoning'],
	['approval_wait_ms', 'Waiting for your approval'],
	['desktop_action_ms', 'Desktop action, look included'],
	['desktop_look_ms', 'Separate look at the desktop'],
	['desktop_capture_ms', 'Capturing the window'],
	['desktop_settle_ms', 'Until the window stood still'],
	['desktop_controls_ms', 'Reading the controls'],
	['desktop_encode_ms', 'Encoding the picture'],
	['other_tool_ms', 'Other tools']
];

export function formatMs(ms: number): string {
	if (ms < 1000) return `${Math.round(ms)} ms`;

	const seconds = ms / 1000;

	if (seconds < 60) return `${seconds.toFixed(1)} s`;

	return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')} min`;
}

export function performanceRows(
	metrics: Record<string, AgentMetricSummary> | null | undefined
): PerformanceRow[] {
	return ROWS.flatMap(([metric, label]) => {
		const values = metrics?.[metric];

		return values && values.count > 0
			? [{ count: values.count, label, slow: formatMs(values.p95), typical: formatMs(values.p50) }]
			: [];
	});
}

/** Share of all tokens read that came from the cache, 0 to 100; null before anything was read. */
export function cacheSharePercent(totals: AgentRunTotals | null | undefined): number | null {
	const read = (totals?.cache_n ?? 0) + (totals?.prompt_n ?? 0);

	return totals && read > 0 ? Math.round((totals.cache_n / read) * 100) : null;
}
