import type { ContextBudgetConfig } from './types.ts';

/**
 * How much the desktop server looks after each action, and how large its pictures are.
 * The model can still ask for more or less with observe_after.
 */
export const DESKTOP_PROFILES = ['standard', 'adaptive', 'turbo', 'precision'] as const;
export type DesktopProfile = (typeof DESKTOP_PROFILES)[number];

/** Used when a run names none. 'standard' brings back separate looks and full-size pictures. */
export const DEFAULT_DESKTOP_PROFILE: DesktopProfile = 'adaptive';

/** 1024 visual tokens. A smaller picture is scaled up to this again, so going lower saves nothing. */
const ONE_LOOK_PIXELS = 1024 * 32 * 32;

const HOST_SETTINGS: Record<DesktopProfile, Record<string, unknown>> = {
  standard: {},
  adaptive: { observe: 'light', max_pixels: ONE_LOOK_PIXELS },
  turbo: { observe: 'auto', max_pixels: ONE_LOOK_PIXELS },
  precision: { observe: 'auto', precise: true, max_pixels: 2 * ONE_LOOK_PIXELS, quality: 90 },
};

export function desktopProfileOf(budget: ContextBudgetConfig | null | undefined): DesktopProfile {
  const asked = budget?.desktopProfile;
  return DESKTOP_PROFILES.includes(asked as DesktopProfile) ? (asked as DesktopProfile) : DEFAULT_DESKTOP_PROFILE;
}

/**
 * The server answers "looks exactly like capture X" instead of sending the same picture again. X must still be in the
 * model's history, so the key changes whenever the history is reduced.
 */
export function desktopHostSettings(profile: DesktopProfile, runId: string, historyRevision: number): Record<string, unknown> {
  if (profile === 'standard') return { timing: true };
  return { timing: true, run: `${runId}:${historyRevision}`, ...HOST_SETTINGS[profile] };
}
