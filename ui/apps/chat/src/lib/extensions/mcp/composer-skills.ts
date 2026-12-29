/**
 * On-demand SKILL.md search and attachment helpers for the `/skill` slash command.
 * Fetches skills lazily through llama-server's `skills_search` and `skills_read`
 * MCP tools and attaches the chosen skill as a plain-text composer chip.
 */

import { INITIAL_FILE_SIZE } from '#lib/constants/index.ts';
import { MimeTypeText, ServerToolType } from '#lib/enums/index.ts';
import type { ComposerHandle } from '#lib/extensions/points/composer.ts';
import { ToolsService } from '#lib/services/tools.service.ts';
// direct import of the store, not via the barrel, to avoid circular deps
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { ChatUploadedFile } from '#lib/types/index.ts';

export interface SkillSummary {
	id: string;
	name: string;
	source: string;
	description: string;
}

export interface SkillSearchResult {
	skills: SkillSummary[];
	total: number;
	error?: string;
}

/** Whether llama-server has the `skills` MCP server loaded (`skills_read`). */
export function hasSkillsTools(): boolean {
	return toolsStore
		.serverToolsOfType(ServerToolType.MCP)
		.some((info) => info.tool === 'skills_read');
}

/** Parse the JSON text returned by `skills_search` safely. */
export function parseSkillSearchOutput(content: string): SkillSearchResult {
	try {
		const parsed: unknown = JSON.parse(content);

		if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
			return { error: 'Unexpected skills_search response format.', skills: [], total: 0 };
		}

		const obj = parsed as Record<string, unknown>;
		const rawSkills = Array.isArray(obj.skills) ? obj.skills : [];
		const skills: SkillSummary[] = [];

		for (const item of rawSkills) {
			if (!item || typeof item !== 'object' || Array.isArray(item)) continue;

			const rec = item as Record<string, unknown>;
			const id = typeof rec.id === 'string' ? rec.id.trim() : '';
			const name = typeof rec.name === 'string' ? rec.name.trim() : id;

			if (!id || !name) continue;

			skills.push({
				description: typeof rec.description === 'string' ? rec.description : '',
				id,
				name,
				source: typeof rec.source === 'string' ? rec.source : 'unknown'
			});
		}

		const total = typeof obj.total === 'number' && Number.isFinite(obj.total) ? obj.total : skills.length;

		return { skills, total };
	} catch {
		return { error: 'Failed to parse skills search response.', skills: [], total: 0 };
	}
}

/** Query installed skills via `skills_search` on llama-server. */
export async function searchSkills(
	query: string,
	limit = 40,
	signal?: AbortSignal
): Promise<SkillSearchResult> {
	const result = await ToolsService.executeTool(
		'skills_search',
		{ limit, query: query.trim() || '*' },
		signal
	);

	if (result.isError) {
		return { error: result.content || 'Failed to search skills.', skills: [], total: 0 };
	}

	return parseSkillSearchOutput(result.content);
}

/** Close the picker and insert a loading text chip for the chosen skill. */
export function addLoadingSkill(
	composer: ComposerHandle,
	placeholderId: string,
	skill: SkillSummary
): void {
	composer.closePicker();

	const fileName = `${skill.name}.skill.md`;
	const placeholder: ChatUploadedFile = {
		file: new File([], fileName, { type: MimeTypeText.PLAIN }),
		id: placeholderId,
		isLoading: true,
		name: fileName,
		size: INITIAL_FILE_SIZE,
		type: MimeTypeText.PLAIN
	};

	composer.addUploadedFile(placeholder);
	composer.focusInput();
}

/** Fetch the full SKILL.md via `skills_read` and populate the composer chip. */
export async function loadSkillIntoChip(
	composer: ComposerHandle,
	placeholderId: string,
	skill: SkillSummary
): Promise<void> {
	const fileName = `${skill.name}.skill.md`;

	try {
		const result = await ToolsService.executeTool('skills_read', { name: skill.id });

		if (result.isError) {
			composer.updateUploadedFile(placeholderId, (f) => ({
				...f,
				isLoading: false,
				loadError: result.content || 'Failed to load skill.'
			}));

			return;
		}

		const content = result.content;

		if (!content.trim()) {
			composer.updateUploadedFile(placeholderId, (f) => ({
				...f,
				isLoading: false,
				loadError: `Skill "${skill.id}" returned empty content.`
			}));

			return;
		}

		composer.updateUploadedFile(placeholderId, (f) => ({
			...f,
			file: new File([content], fileName, { type: MimeTypeText.PLAIN }),
			isLoading: false,
			size: content.length,
			textContent: content
		}));
	} catch (error) {
		const message = error instanceof Error ? error.message : 'Failed to load skill.';

		composer.updateUploadedFile(placeholderId, (f) => ({
			...f,
			isLoading: false,
			loadError: message
		}));
	}
}
