import { defineConfig } from '@playwright/test';
export default defineConfig({
	testDir: 'tests/e2e',
	testMatch: '**/huggingface-credentials.e2e.ts',
	timeout: 45000,
	workers: 1,
	use: { browserName: 'chromium', launchOptions: { args: ['--no-sandbox'] } }
});
