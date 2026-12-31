import {
	type AgentRunExportSelection,
	buildAgentRunExport
} from '#lib/services/agent-run-export.service.ts';
import type { AgentRunExport } from '#lib/services/agent-service.client.ts';
import { cacheSharePercent, formatMs, performanceRows } from '#lib/utils/agent-performance.ts';
import { strFromU8, unzipSync } from 'fflate';
import { describe, expect, it } from 'vitest';

const none: AgentRunExportSelection = {
	artifacts: false,
	payloads: false,
	reasoning: false,
	screenshots: false
};
const picture = new Uint8Array([1, 2, 3]);

function fakeClient() {
	const asked: string[] = [];

	return {
		asked,
		exportRun: async (runId: string, include: string[]): Promise<AgentRunExport> => {
			asked.push(`${runId}:${include.join(',')}`);

			return {
				artifacts: [
					{
						content: include.includes('artifacts') ? 'log' : undefined,
						id: 'art_1',
						name: '../a b'
					}
				],
				attachments: [
					{ id: 'att_1', mimeType: 'image/jpeg', stored: true },
					{ id: 'att_2', stored: false }
				],
				complete: false,
				run: { id: runId, status: 'interrupted' },
				steps: []
			};
		},
		fetchAttachment: async (id: string) => {
			asked.push(id);

			return picture;
		}
	};
}

const unzip = async (blob: Blob) => unzipSync(new Uint8Array(await blob.arrayBuffer()));

describe('agent run export', () => {
	it('is one JSON file and asks for nothing private by default', async () => {
		const client = fakeClient();
		const file = await buildAgentRunExport(client, ['run_1'], none);

		expect(client.asked).toEqual(['run_1:']);
		expect(file.name).toMatch(/_agent_run_1\.json$/);
		expect(JSON.parse(await file.blob.text()).run.status).toBe('interrupted');
	});

	it('puts pictures and files into a ZIP with a manifest', async () => {
		const client = fakeClient();
		const file = await buildAgentRunExport(client, ['run_1'], {
			...none,
			artifacts: true,
			screenshots: true
		});
		const files = await unzip(file.blob);
		const manifest = JSON.parse(strFromU8(files['manifest.json']));

		expect(file.missing).toBe(1);
		expect(Object.keys(files).toSorted()).toEqual([
			'files/art_1_.._a_b.txt',
			'manifest.json',
			'run.json',
			'screenshots/att_1.jpg'
		]);
		expect(files['screenshots/att_1.jpg']).toEqual(picture);
		expect(manifest.files.map((f: { path: string }) => f.path)).toContain('screenshots/att_1.jpg');
		expect(manifest.files[0].sha256).toMatch(/^[0-9a-f]{64}$/);
		expect(JSON.parse(strFromU8(files['run.json'])).artifacts[0]).toEqual({
			file: 'files/art_1_.._a_b.txt',
			id: 'art_1',
			name: '../a b'
		});
	});

	it('keeps several runs apart', async () => {
		const file = await buildAgentRunExport(fakeClient(), ['run_1', 'run_2'], none);

		expect(Object.keys(await unzip(file.blob)).toSorted()).toEqual([
			'manifest.json',
			'run_1/run.json',
			'run_2/run.json'
		]);
	});
});

describe('agent performance', () => {
	it('shows only what was measured', () => {
		const rows = performanceRows({
			prompt_ms: { avg: 1, count: 4, last: 1, p50: 16_400, p95: 75_000 },
			unknown_ms: { avg: 1, count: 1, last: 1, p50: 1, p95: 1 }
		});

		expect(rows).toEqual([
			{ count: 4, label: 'Reading the context and pictures', slow: '1:15 min', typical: '16.4 s' }
		]);
		expect(performanceRows(null)).toEqual([]);
		expect(formatMs(84)).toBe('84 ms');
	});

	it('does not claim a cache share before anything was read', () => {
		const totals = {
			cache_n: 0,
			predicted_ms: 0,
			predicted_n: 0,
			prompt_ms: 0,
			prompt_n: 0,
			requests: 0
		};

		expect(cacheSharePercent(totals)).toBeNull();
		expect(cacheSharePercent({ ...totals, cache_n: 900, prompt_n: 100 })).toBe(90);
	});
});
