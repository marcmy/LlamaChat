import { isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
import { MCP_SERVER_ID_PREFIX } from '#lib/constants/index.ts';
import type { MCPServerSettingsEntry } from '#lib/types/index.ts';

/**
 * Parses MCP server settings from a JSON string or array.
 * @param rawServers - The raw servers to parse
 * @returns An empty array if the input is invalid.
 */
export function parseMcpServerSettings(rawServers: unknown): MCPServerSettingsEntry[] {
	if (!rawServers) return [];

	let parsed: unknown;

	if (typeof rawServers === 'string') {
		const trimmed = rawServers.trim();

		if (!trimmed) return [];

		try {
			parsed = JSON.parse(trimmed);
		} catch (error) {
			console.warn('[MCP] Failed to parse mcpServers JSON, ignoring value:', error);

			return [];
		}
	} else {
		parsed = rawServers;
	}

	if (!Array.isArray(parsed)) return [];

	return parsed.map((entry, index) => {
		const url = typeof entry?.url === 'string' ? entry.url.trim() : '';
		const headers = typeof entry?.headers === 'string' ? entry.headers.trim() : undefined;
		const id =
			typeof (entry as { id?: unknown })?.id === 'string' && (entry as { id?: string }).id?.trim()
				? (entry as { id: string }).id.trim()
				: `${MCP_SERVER_ID_PREFIX}-${index + 1}`;

		return {
			displayName: (entry as { displayName?: string })?.displayName,
			enabled: Boolean((entry as { enabled?: unknown })?.enabled),
			headers: headers || undefined,
			id,
			name: (entry as { name?: string })?.name,
			url,
			useProxy: Boolean((entry as { useProxy?: unknown })?.useProxy)
		} satisfies MCPServerSettingsEntry;
	});
}


/** Last-line persistence guard for HF account PATs, including settings imports and old backups.
 * Only exact Hub endpoint bearer headers are removed; unrelated headers/settings remain untouched.
 */
export function sanitizeHfMcpSettings(raw: unknown): unknown {
	let parsed: unknown = raw;
	if (typeof raw === 'string') {
		try { parsed = JSON.parse(raw); } catch { return raw; }
	}
	if (!Array.isArray(parsed)) return raw;
	let changed = false;
	const cleaned = parsed.map(entry => {
		if (!entry || typeof entry !== 'object' || typeof entry.url !== 'string' || !isHuggingFaceMcpUrl(entry.url)) return entry;
		const original = entry.headers;
		let headers = original;
		if (typeof original === 'string') {
			try { headers = JSON.parse(original); } catch { return entry; }
		}
		if (!headers || typeof headers !== 'object' || Array.isArray(headers)) return entry;
		const kept = Object.fromEntries(Object.entries(headers).filter(([key, value]) =>
			!(key.trim().toLowerCase() === 'authorization' && typeof value === 'string' && /^bearer\s+/i.test(value.trim()))
		));
		if (Object.keys(kept).length === Object.keys(headers).length) return entry;
		changed = true;
		return { ...entry, headers: typeof original === 'string' ? JSON.stringify(kept) : kept };
	});
	return changed ? (typeof raw === 'string' ? JSON.stringify(cleaned) : cleaned) : raw;
}
