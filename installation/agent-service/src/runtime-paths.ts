import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

export const installationRoot = path.resolve(import.meta.dirname, '..', '..');
export const repoRoot = path.resolve(installationRoot, '..');
export function installationPath(...parts: string[]): string {
  return path.join(installationRoot, ...parts);
}
export function appPath(...parts: string[]): string {
  return path.join(repoRoot, 'ui', 'apps', 'chat', ...parts);
}
export const playwrightModuleUrl = pathToFileURL(appPath('node_modules', 'playwright', 'index.mjs')).href;

// Optional provider: absence of Playwright or Chromium should remain a needs-setup state.
export function playwrightChromePath(): string {
  if (process.env.LLAMACHAT_CHROMIUM_PATH) return process.env.LLAMACHAT_CHROMIUM_PATH;
  try {
    const require = createRequire(import.meta.url);
    const { chromium } = require(appPath('node_modules', 'playwright'));
    return chromium.executablePath();
  } catch {
    return '';
  }
}
