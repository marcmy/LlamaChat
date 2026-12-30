import { demoSection } from '../../../../lib/demo/src/cli.ts';
import { LLAMA_UI_ALIASES, llamaUiPaths } from '../../scripts/llama-ui.js';
import { execFile } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';
import { remark } from 'remark';
import remarkGfm from 'remark-gfm';
import { describe, expect, it } from 'vitest';

const execute = promisify(execFile);

describe('Llama UI Vite aliases', () => {
	it('maps every existing exact and wildcard entry to the same source as TypeScript', () => {
		const paths = Object.entries(llamaUiPaths('node_modules')).slice(0, LLAMA_UI_ALIASES.length);
		for (const [specifier, [target]] of paths) {
			const id = specifier.includes('*') ? specifier.replaceAll('*', 'nested/example') : specifier;
			const alias = LLAMA_UI_ALIASES.find((entry) => entry.find.test(id));
			expect(alias, specifier).toBeDefined();
			expect(id.replace(alias!.find, alias!.replacement)).toBe(
				target.replaceAll('*', 'nested/example')
			);
		}
		expect(LLAMA_UI_ALIASES.some(({ find }) => find.test('@ggml-org/llama-ui/themeXcss'))).toBe(
			false
		);
		expect(LLAMA_UI_ALIASES.some(({ find }) => find.test('@ggml-org/llama-ui/ui/'))).toBe(false);
	});

	it('treats checkout path characters as literal rather than replacement syntax', async () => {
		const fixture = mkdtempSync(join(tmpdir(), 'llama-ui-alias-'));
		try {
			// The wildcard is also legal in POSIX filenames.
			const root = join(
				fixture,
				process.platform === 'win32' ? 'checkout-$&-$1' : 'checkout-$&-$1-*'
			);
			const scripts = join(root, 'ui/apps/chat/scripts');
			const library = join(root, 'ui/lib/ui');
			mkdirSync(scripts, { recursive: true });
			mkdirSync(library, { recursive: true });
			const script = join(scripts, 'llama-ui.js');
			copyFileSync(fileURLToPath(new URL('../../scripts/llama-ui.js', import.meta.url)), script);
			writeFileSync(join(scripts, 'package.json'), '{"type":"module"}');
			writeFileSync(join(library, 'package.json'), '{}');
			const { stdout } = await execute(process.execPath, [
				'--input-type=module',
				'-e',
				`const { LLAMA_UI_ALIASES } = await import(process.argv[1]);
				const ids = ['@ggml-org/llama-ui', '@ggml-org/llama-ui/ui/nested/example'];
				console.log(JSON.stringify(ids.map(id => { const a = LLAMA_UI_ALIASES.find(e => e.find.test(id)); return id.replace(a.find, a.replacement); })))`,
				pathToFileURL(script).href
			]);
			const source = join(library, 'src/lib').replace(/\\/g, '/');
			expect(JSON.parse(stdout)).toEqual([
				source + '/index.ts',
				source + '/components/ui/nested/example/index.ts'
			]);
		} finally {
			rmSync(fixture, { recursive: true, force: true });
		}
	});
});

describe('demo Markdown tables', () => {
	const video = { gif: 'https://example.com/preview.gif', mp4: 'https://example.com/video.mp4' };
	const markdown = remark().use(remarkGfm);

	it('preserves backslashes and literal pipes without changing table cells or preview links', () => {
		const description = String.raw`C:\Temp \\| explanation \| and \*literal\*` + '\r\nnext';
		const title = String.raw`A \| B` + '\\';
		const section = demoSection([{ ...video, title, description }], '1234567890', 1);
		const table = markdown.parse(section).children.find((node) => node.type === 'table');
		expect(table?.children).toHaveLength(2);
		const cells = table?.children[1].children;
		expect(cells).toHaveLength(2);
		expect(cells?.[0].children[0]).toMatchObject({
			type: 'link',
			url: video.mp4,
			children: [{ type: 'image', url: video.gif, alt: String.raw`A \ B` + '\\' }]
		});
		expect(cells?.[1].children[0]).toMatchObject({
			type: 'strong',
			children: [{ type: 'text', value: title }]
		});
		expect(cells?.[1].children).toEqual(
			expect.arrayContaining([
				expect.objectContaining({
					type: 'text',
					value: String.raw`C:\Temp \| explanation | and *literal*`
				}),
				expect.objectContaining({ type: 'text', value: 'next' })
			])
		);
	});

	it('keeps multiline titles inside their table row and leaves ordinary descriptions formatted', () => {
		const section = demoSection(
			[
				{ ...video, title: 'A\r\nB', description: '**bold**\nnext' },
				{ ...video, title: 'second', description: 'plain' }
			],
			'1234567890',
			2
		);
		const table = markdown.parse(section).children.find((node) => node.type === 'table');
		expect(table?.children).toHaveLength(3);
		expect(table?.children[1].children).toHaveLength(2);
		expect(table?.children[1].children[0].children[0]).toMatchObject({
			type: 'link',
			children: [{ type: 'image', alt: 'A B' }]
		});
		expect(table?.children[1].children[1].children).toEqual(
			expect.arrayContaining([
				expect.objectContaining({
					type: 'strong',
					children: [expect.objectContaining({ value: 'bold' })]
				})
			])
		);
	});
});

describe('npm version-check registry paths', () => {
	it('requests exactly one package and rejects malformed paths before contacting the registry', async () => {
		const fixture = mkdtempSync(join(tmpdir(), 'llama-version-check-'));
		const requests: string[] = [];
		const server = createServer((req, res) => {
			requests.push(req.url ?? '');
			res.setHeader('content-type', 'application/json');
			res.end(JSON.stringify({ 'dist-tags': { latest: '0.1.0' }, versions: { '0.1.0': {} } }));
		});
		try {
			await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
			const address = server.address();
			if (!address || typeof address === 'string') throw new Error('expected TCP address');
			const script = fileURLToPath(
				new URL('../../../../lib/ui/scripts/npm-version-check.mjs', import.meta.url)
			);
			const registry = `http://127.0.0.1:${address.port}`;
			const output = join(fixture, 'github-output');
			const run = (name: string, version: string) => {
				writeFileSync(join(fixture, 'package.json'), JSON.stringify({ name, version }));
				return execute(process.execPath, [script, fixture], {
					env: { ...process.env, NPM_REGISTRY_URL: registry, GITHUB_OUTPUT: output },
					timeout: 10_000
				});
			};
			await run('@ggml-org/llama-ui', '0.1.0');
			await run('ordinary-name', '0.2.0-beta.1');
			expect(requests).toEqual(['/@ggml-org%2Fllama-ui', '/ordinary-name']);
			const before = readFileSync(output, 'utf8');
			expect(before).toContain('verdict=published');
			expect(before).toContain('tag=next');
			for (const invalid of [
				'@scope/pkg/extra',
				'a?query',
				'a#fragment',
				'a\\path',
				'%2fescape',
				'..',
				'pkg\n'
			]) {
				await expect(run(invalid, '0.1.0')).rejects.toMatchObject({ code: 1 });
			}
			expect(requests).toHaveLength(2);
			expect(readFileSync(output, 'utf8')).toBe(before);
		} finally {
			await new Promise<void>((resolve) => server.close(() => resolve()));
			rmSync(fixture, { recursive: true, force: true });
		}
	}, 20_000);
});
