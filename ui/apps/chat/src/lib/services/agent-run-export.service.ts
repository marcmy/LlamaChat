import { FileExtensionText, MimeTypeApplication } from '#lib/enums/index.ts';
import type { AgentRunExport, AgentServiceClient } from '#lib/services/agent-service.client.ts';
import { strToU8, type Zippable,zipSync } from 'fflate';

/** What goes into an export of Agent runs. Everything is off unless the user ticks it. */
export interface AgentRunExportSelection {
	artifacts: boolean;
	payloads: boolean;
	reasoning: boolean;
	screenshots: boolean;
}

export interface AgentRunExportFile {
	blob: Blob;
	name: string;
	/** Pictures that were asked for and could not be read. */
	missing: number;
}

const IMAGE_EXTENSIONS: Record<string, string> = {
	'image/gif': 'gif',
	'image/jpeg': 'jpg',
	'image/png': 'png',
	'image/webp': 'webp'
};
// pictures are compressed already
const STORED = { level: 0 } as const;

async function sha256(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
	const digest = await crypto.subtle.digest('SHA-256', bytes);

	return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

const safeName = (name: string) => name.replace(/[^A-Za-z0-9._-]+/g, '_').slice(0, 80);

/**
 * One run without files is a single JSON file. Several runs, screenshots or stored files make a ZIP with a manifest
 * that lists every file with its size and hash.
 */
export async function buildAgentRunExport(
	client: Pick<AgentServiceClient, 'exportRun' | 'fetchAttachment'>,
	runIds: string[],
	selection: AgentRunExportSelection
): Promise<AgentRunExportFile> {
	const include = (['payloads', 'reasoning', 'artifacts'] as const).filter((key) => selection[key]);
	const files: Zippable = {};
	const manifest: Array<{ bytes: number; path: string; sha256: string }> = [];
	const runs: AgentRunExport[] = [];

	let missing = 0;

	const addFile = async (path: string, bytes: Uint8Array<ArrayBuffer>, stored = false) => {
		files[path] = stored ? [bytes, STORED] : bytes;
		manifest.push({ bytes: bytes.byteLength, path, sha256: await sha256(bytes) });
	};

	for (const runId of runIds) {
		const run = await client.exportRun(runId, include);
		const folder = runIds.length > 1 ? `${safeName(runId)}/` : '';

		if (selection.artifacts) {
			for (const artifact of run.artifacts) {
				if (typeof artifact.content !== 'string') continue;

				artifact.file = `files/${safeName(artifact.id)}_${safeName(artifact.name ?? 'file')}.txt`;
				await addFile(
					`${folder}${artifact.file}`,
					strToU8(artifact.content) as Uint8Array<ArrayBuffer>
				);
				delete artifact.content;
			}
		}

		if (selection.screenshots) {
			for (const picture of run.attachments) {
				if (!picture.stored) {
					missing++;

					continue;
				}

				try {
					const bytes = await client.fetchAttachment(picture.id);
					const extension = IMAGE_EXTENSIONS[picture.mimeType ?? ''] ?? 'bin';

					picture.file = `screenshots/${safeName(picture.id)}.${extension}`;
					await addFile(`${folder}${picture.file}`, bytes, true);
				} catch {
					missing++;
				}
			}
		}

		await addFile(
			`${folder}run.json`,
			strToU8(JSON.stringify(run, null, 2)) as Uint8Array<ArrayBuffer>
		);
		runs.push(run);
	}

	const stamp = new Date().toISOString().slice(0, 19).replaceAll(':', '-').replace('T', '_');
	const base = `${stamp}_agent_${runIds.length > 1 ? `${runIds.length}_runs` : safeName(runIds[0])}`;

	if (runs.length === 1 && manifest.length === 1) {
		const blob = new Blob([JSON.stringify(runs[0], null, 2)], { type: MimeTypeApplication.JSON });

		return { blob, missing, name: `${base}${FileExtensionText.JSON}` };
	}

	files['manifest.json'] = strToU8(
		JSON.stringify(
			{
				createdAt: new Date().toISOString(),
				files: manifest,
				format: 'llamachat-agent-export',
				included: selection,
				missingPictures: missing,
				runs: runs.map((run) => ({
					complete: run.complete,
					id: run.run.id,
					status: run.run.status
				})),
				version: 1
			},
			null,
			2
		)
	);

	return {
		blob: new Blob([zipSync(files)], { type: MimeTypeApplication.ZIP }),
		missing,
		name: `${base}${FileExtensionText.ZIP}`
	};
}
