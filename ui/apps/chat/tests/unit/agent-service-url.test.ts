import { defaultAgentServiceUrl, isPageOnThisPc } from '#lib/utils/agent-service-url.ts';
import { describe, expect, it } from 'vitest';

describe('where the page finds the Agent Service', () => {
	it.each(['http://127.0.0.1:8080/', 'http://localhost:8080/#/chat/x', 'http://[::1]:8080/'])(
		'%s is the PC itself',
		(href) => {
			expect(isPageOnThisPc(new URL(href) as unknown as Location)).toBe(true);
			expect(defaultAgentServiceUrl(new URL(href) as unknown as Location)).toBe(
				'http://127.0.0.1:8081'
			);
		}
	);

	it.each([
		'https://192.168.1.5:8443/',
		'https://my-pc.local:8443/#/',
		'https://127.0.0.1.evil.example/'
	])('%s is another device, served by the phone gate', (href) => {
		const page = new URL(href);

		expect(isPageOnThisPc(page as unknown as Location)).toBe(false);
		expect(defaultAgentServiceUrl(page as unknown as Location)).toBe(
			`${page.origin}/agent-service`
		);
	});

	it('has the local address where there is no page', () => {
		expect(defaultAgentServiceUrl(undefined)).toBe('http://127.0.0.1:8081');
	});
});
