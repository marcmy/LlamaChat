import { MimeTypeText } from '#lib/enums/index.ts';
import {
	addLoadingSkill,
	loadSkillIntoChip,
	parseSkillSearchOutput,
	type SkillSummary
} from '#lib/extensions/mcp/composer-skills.ts';
import type { ComposerHandle } from '#lib/extensions/points/composer.ts';
import { ToolsService } from '#lib/services/tools.service.ts';
import type { ChatUploadedFile } from '#lib/types/index.ts';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const SAMPLE_SKILL: SkillSummary = {
	description: 'Reverse engineer binaries and packages with REA.',
	id: 'reverse-engineer-anything',
	name: 'reverse-engineer-anything',
	source: 'rea'
};

function createFakeComposer() {
	let files: ChatUploadedFile[] = [];
	const composer: ComposerHandle = {
		addUploadedFile: vi.fn((file: ChatUploadedFile) => {
			files = [...files, file];
		}),
		closePicker: vi.fn(),
		focusInput: vi.fn(),
		openPicker: vi.fn(),
		updateUploadedFile: vi.fn((id: string, update: (file: ChatUploadedFile) => ChatUploadedFile) => {
			files = files.map((file) => (file.id === id ? update(file) : file));
		})
	};

	return {
		composer,
		getFiles: () => files
	};
}

describe('composer-skills', () => {
	beforeEach(() => {
		vi.restoreAllMocks();
	});

	it('parses valid, partial, and malformed skills_search responses', () => {
		const valid = parseSkillSearchOutput(
			JSON.stringify({
				skills: [
					SAMPLE_SKILL,
					{ description: 123, id: 'partial-id' },
					{ name: 'missing-id' },
					null
				],
				total: 42
			})
		);

		expect(valid.error).toBeUndefined();
		expect(valid.total).toBe(42);
		expect(valid.skills).toEqual([
			SAMPLE_SKILL,
			{ description: '', id: 'partial-id', name: 'partial-id', source: 'unknown' }
		]);

		const badJson = parseSkillSearchOutput('{not json');

		expect(badJson.skills).toEqual([]);
		expect(badJson.error).toBeTruthy();

		const badShape = parseSkillSearchOutput('[]');

		expect(badShape.skills).toEqual([]);
		expect(badShape.error).toBeTruthy();
	});

	it('adds a loading plain-text chip when a skill is selected', () => {
		const { composer, getFiles } = createFakeComposer();

		addLoadingSkill(composer, 'chip-1', SAMPLE_SKILL);

		expect(composer.closePicker).toHaveBeenCalledTimes(1);
		expect(composer.focusInput).toHaveBeenCalledTimes(1);
		expect(getFiles()).toHaveLength(1);
		expect(getFiles()[0]).toMatchObject({
			id: 'chip-1',
			isLoading: true,
			name: 'reverse-engineer-anything.skill.md',
			type: MimeTypeText.PLAIN
		});
	});

	it('populates the chip on skills_read success and surfaces errors on failure', async () => {
		const executeSpy = vi.spyOn(ToolsService, 'executeTool');
		const ok = createFakeComposer();

		addLoadingSkill(ok.composer, 'chip-ok', SAMPLE_SKILL);
		executeSpy.mockResolvedValueOnce({ content: '# Skill: REA\nInstructions here.', isError: false });

		await loadSkillIntoChip(ok.composer, 'chip-ok', SAMPLE_SKILL);

		expect(executeSpy).toHaveBeenCalledWith('skills_read', { name: 'reverse-engineer-anything' });
		expect(ok.getFiles()[0].isLoading).toBe(false);
		expect(ok.getFiles()[0].loadError).toBeUndefined();
		expect(ok.getFiles()[0].textContent).toBe('# Skill: REA\nInstructions here.');
		expect(ok.getFiles()[0].size).toBe('# Skill: REA\nInstructions here.'.length);

		const fail = createFakeComposer();

		addLoadingSkill(fail.composer, 'chip-err', SAMPLE_SKILL);
		executeSpy.mockResolvedValueOnce({ content: 'Skill not found', isError: true });

		await loadSkillIntoChip(fail.composer, 'chip-err', SAMPLE_SKILL);

		expect(fail.getFiles()[0].isLoading).toBe(false);
		expect(fail.getFiles()[0].loadError).toBe('Skill not found');
	});
});
