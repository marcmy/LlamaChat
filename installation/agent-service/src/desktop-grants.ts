import type { ToolExecContext } from './tools.ts';

/** An app a desktop call would reach, as the computer-use server names it. */
export interface DesktopApp {
  key: string;
  name: string;
  /** Runs whatever is typed (a terminal, the Run dialog). Covered only by an approval for this app. */
  sensitive?: boolean;
}

/** What the user can allow for the rest of the run instead of one call. */
export type DesktopGrantOffer = ({ scope: 'app' } & DesktopApp) | { scope: 'desktop' };

/** Approvals of one run. They live in memory only: a finished, cancelled or restarted run asks again. */
export interface DesktopGrants {
  desktop: boolean;
  apps: Map<string, string>;
}

const SYSTEM_KEYS = 'shell:keys';

export function grantsCover(grants: DesktopGrants | undefined, target: DesktopApp[]): boolean {
  return (
    grants !== undefined &&
    target.length > 0 &&
    target.every((app) => grants.apps.has(app.key) || (grants.desktop && app.sensitive !== true))
  );
}

export function grantOffers(grants: DesktopGrants | undefined, target: DesktopApp[]): DesktopGrantOffer[] {
  const offers: DesktopGrantOffer[] = [];
  // two apps at once, or keys that leave the app, cannot be allowed by naming one app
  if (target.length === 1 && target[0].key !== SYSTEM_KEYS) {
    offers.push({ scope: 'app', ...target[0] });
  }
  // offered only where it would cover this very call
  if (!grants?.desktop && !target.some((app) => app.sensitive)) offers.push({ scope: 'desktop' });
  return offers;
}

/**
 * Asks the computer-use server which app a call would reach. Nothing is done to the desktop.
 *
 * - `known`: the apps.
 * - `failed`: the call itself cannot work, such as an outdated ref. The user need not be asked about it.
 * - `unknown`: no answer, or a server from before this existed. Approvals then cover one call, as before.
 */
export async function describeDesktopTarget(
  toolName: string,
  args: Record<string, unknown>,
  ctx: Pick<ToolExecContext, 'llamaUrl' | 'workspaceRoot' | 'signal'>
): Promise<{ status: 'known'; apps: DesktopApp[] } | { status: 'failed' | 'unknown' }> {
  try {
    const resp = await fetch(`${ctx.llamaUrl}/tools`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-tool-cwd': ctx.workspaceRoot },
      body: JSON.stringify({ tool: toolName, params: { ...args, _scope: { describe: true } } }),
      signal: AbortSignal.any([AbortSignal.timeout(20_000), ...(ctx.signal ? [ctx.signal] : [])]),
    });
    if (!resp.ok) return { status: 'unknown' };
    const data = (await resp.json()) as { error?: unknown; plain_text_response?: unknown };
    if (typeof data.error === 'string') {
      const problem = JSON.parse(data.error) as { error?: unknown; unknown?: unknown };
      const oldServer = Array.isArray(problem.unknown) && problem.unknown.includes('_scope');
      return { status: typeof problem.error === 'string' && !oldServer ? 'failed' : 'unknown' };
    }
    const { apps } = JSON.parse(String(data.plain_text_response)) as { apps?: DesktopApp[] };
    const valid = Array.isArray(apps) && apps.length > 0 && apps.every((a) => typeof a.key === 'string' && typeof a.name === 'string');
    return valid ? { status: 'known', apps } : { status: 'unknown' };
  } catch {
    ctx.signal?.throwIfAborted();
    return { status: 'unknown' };
  }
}
