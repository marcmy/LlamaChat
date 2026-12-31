import { desktopIntent } from './desktop-intent.ts';
import type { RunMode } from './types.ts';

export interface WorkspaceSignals {
  hasPackageJson: boolean;
  hasTsConfig: boolean;
  hasPyProject: boolean;
  hasRequirementsTxt: boolean;
  hasCargoToml: boolean;
  hasCsproj: boolean;
  hasDataFiles: boolean;
  hasGit: boolean;
  hasUiTests: boolean;
  hasBinaries: boolean;
}

export interface MatchedSkillHint {
  id: string;
  summary: string;
}

const SHORT_DIRECT_CONCEPT_RX =
  /^(?:in\s+(?:one|a\s+few|two|three)\s+(?:sentence|line|word)s?|explain|what\s+is|what\s+are|define|compare|difference\s+between|summarize\s+the\s+concept|why\s+(?:does|is|do))\b/i;

const ACTION_OR_WORK_RX =
  /\b(?:fix|edit|write|create|update|refactor|debug|implement|build|compile|test|run|check|verify|parser|semver|gitignore|regex|cron|algorithm|compute|calculate|exact|sum|count|ways|combinations|mod\s+\d+|integral|derivative|solve|matrix|query|csv|parquet|json|sqlite|docs?|documentation|api|library|version|latest|search|look\s*up|browse|screenshot|click|browser|playwright|devtools|ghidra|disassembl|binary|elf|apk|skill|file|repo|workspace|package\.json|error|traceback|bug|issue|pr\b|github)\b/i;

/**
 * Emit concise, capability-gated guidance before generation ONLY when a tool,
 * skill, or early check is genuinely likely to help. Returns null for short
 * direct/conceptual questions so fast answers stay uncluttered.
 */
export function buildEarlyTaskGuidance(params: {
  goal: string;
  mode: RunMode;
  verifyEnabled: boolean;
  activeTools: string[];
  matchedSkills: MatchedSkillHint[];
  workspaceSignals?: WorkspaceSignals | null;
}): string | null {
  const goal = (params.goal || '').trim();
  if (!goal) return null;

  // Preserve fast direct answers for short conceptual questions with no action/file/tool cues.
  const hasDoNotUseTools = /\b(?:do\s+not|don't)\s+(?:call|use)\s+(?:any\s+)?tools?\b/i.test(goal);
  if (hasDoNotUseTools) return null;
  const toolSet = new Set(params.activeTools);
  const desktop = desktopIntent(goal) !== null && toolSet.has('computer_find_elements');
  if (
    !desktop &&
    goal.length < 220 &&
    SHORT_DIRECT_CONCEPT_RX.test(goal) &&
    !ACTION_OR_WORK_RX.test(goal) &&
    !/(?:\.[a-z0-9]{1,6}\b|[\\/])/.test(goal)
  ) {
    return null;
  }

  const canShell = toolSet.has('exec_shell_command') && params.mode === 'execute';
  const canRead = toolSet.has('read_file') || toolSet.has('grep_search');
  const canSympy = toolSet.has('sympy_compute');
  const canDocs =
    toolSet.has('context7_resolve_library') ||
    toolSet.has('context7_query_docs') ||
    toolSet.has('brave_search') ||
    toolSet.has('exa_search');
  const canSkills = toolSet.has('skills_read') || toolSet.has('skills_search');
  const lower = goal.toLowerCase();

  const hints: string[] = [];

  if (desktop) {
    hints.push(
      toolSet.has('computer_element_action') && params.mode !== 'plan'
        ? 'Windows app task: computer_find_apps or computer_launch_app, then computer_find_elements, then computer_element_action (needs no focus). Screenshot only for visual content. Read "after" in an action\'s result before looking again. Verify the result. The user sees neither screenshots nor steps: answer with the result in a sentence or two, without listing actions.'
        : 'Windows app task: find the window with computer_find_apps, read it with computer_find_elements or computer_screenshot (hwnd). Read-only unless asked to change something.' +
          (params.mode === 'plan' ? ' Launch, control and input tools join once the plan is approved.' : '')
    );
  }

  if (
    canSkills &&
    params.matchedSkills.length > 0 &&
    !/\b(explain|difference between)\b/.test(lower)
  ) {
    const top = params.matchedSkills
      .slice(0, 2)
      .map((s) => `${s.id} (${s.summary.slice(0, 70)})`)
      .join('; ');
    hints.push(`Relevant local skill(s) available via skills_read: ${top}. Load only if useful.`);
  }

  if (
    (canShell || canSympy) &&
    /\b(?:exact|how many|combinations?|ways|sum\b|mod\s+\d+|modulo|count\b|probability|integral|derivative|solve|matrix|factorial|fibonacci|prime|polynomial)\b/i.test(
      goal
    )
  ) {
    hints.push(
      'Use a short calculation (Python/SymPy) for an exact count or result, and confirm with a small enumerated case or invariant.'
    );
  } else if (
    canShell &&
    /\b(?:parser|regex|cron|semver|gitignore|format|lexer|tokenizer|algorithm|bug|fix|test|refactor|implement|function|class)\b/i.test(
      goal
    )
  ) {
    hints.push('Run a small example or focused test before committing to a full implementation.');
  }

  if (
    canDocs &&
    /\b(?:api|library|sdk|docs?|documentation|version|package|latest|release|breaking|changelog|deprecated)\b/i.test(
      goal
    )
  ) {
    hints.push('Check the installed version and matching docs before guessing an API; avoid redundant searches.');
  } else if (
    canRead &&
    params.workspaceSignals &&
    (params.workspaceSignals.hasPackageJson ||
      params.workspaceSignals.hasTsConfig ||
      params.workspaceSignals.hasPyProject ||
      params.workspaceSignals.hasCargoToml) &&
    /\b(?:this\s+(?:repo|project|app|code|file)|config|workspace|bug|error|failing)\b/i.test(goal)
  ) {
    hints.push('Prefer reading project files and local tests directly over guessing.');
  }

  if (hints.length === 0) return null;
  // Cap concisely so guidance stays crisp and cache-friendly
  return `TASK GUIDANCE:\n${hints
    .slice(0, 3)
    .map((h) => `- ${h}`)
    .join('\n')}`.slice(0, 520);
}
