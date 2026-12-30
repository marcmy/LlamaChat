// The Hugging Face account signs in the Hub's MCP server, and only that one: what counts as the
// Hub's MCP endpoint fails closed, and the token never replaces an Authorization the user set.

import { isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
import { sanitizeHubServer } from '#lib/extensions/mcp/hf-account.ts';
import { describe, expect, it } from 'vitest';

const HUB = 'https://huggingface.co/mcp';

describe('isHuggingFaceMcpUrl', () => {
	it('takes the Hub MCP endpoint, with a login or a bouquet', () => {
		expect(isHuggingFaceMcpUrl(HUB)).toBe(true);
		expect(isHuggingFaceMcpUrl('https://hf.co/mcp')).toBe(true);
		expect(isHuggingFaceMcpUrl(`${HUB}?login`)).toBe(true);
		expect(isHuggingFaceMcpUrl(`${HUB}?login&bouquet=search`)).toBe(true);
	});

	it('refuses anything else', () => {
		for (const url of [
			'http://huggingface.co/mcp',
			'https://huggingface.co/mcp/',
			'https://huggingface.co/mcp/other',
			'https://huggingface.co/',
			'https://evil.example/mcp',
			'https://huggingface.co.evil.example/mcp',
			'https://user@huggingface.co/mcp',
			'https://huggingface.co:8443/mcp',
			`${HUB}?gradio=owner/space`,
			`${HUB}?login&gradio=owner/space`,
			'not a url'
		]) {
			expect(isHuggingFaceMcpUrl(url), url).toBe(false);
		}
	});
});

describe('sanitizeHubServer', () => {
	it('removes only a Hub bearer credential before persisting settings', () => {
		const server = { url: HUB, headers: '{"Authorization":"Bearer hf_fixture","X-Other":"1"}' };
		expect(sanitizeHubServer(server).headers).not.toContain('hf_fixture');
		expect(sanitizeHubServer(server).headers).toContain('X-Other');
	});
	it('leaves another server and explicit non-bearer authorization alone', () => {
		const other = { url: 'https://mcp.example.com/mcp', headers: '{"Authorization":"Bearer fixture"}' };
		expect(sanitizeHubServer(other)).toBe(other);
		const custom = { url: HUB, headers: '{"Authorization":"Basic fixture"}' };
		expect(sanitizeHubServer(custom)).toBe(custom);
	});
});

describe('Hugging Face account persistence boundary', () => {
	it('sanitizes imported / persisted HF bearer headers without modifying other servers or config', async () => {
		const { sanitizeHfMcpSettings } = await import('#lib/utils/mcp.ts');
		const config = JSON.stringify([
			{ id: 'hub', url: HUB, headers: '{"authorization":"Bearer hf_fixture","X-Other":"1"}', custom: true },
			{ id: 'other', url: 'https://mcp.example.com/mcp', headers: '{"Authorization":"Bearer unrelated"}' }
		]);
		const clean = JSON.parse(sanitizeHfMcpSettings(config) as string);
		expect(clean[0].headers).not.toContain('hf_fixture');
		expect(clean[0].headers).toContain('X-Other');
		expect(clean[0].custom).toBe(true);
		expect(clean[1].headers).toContain('unrelated');
	});
});
