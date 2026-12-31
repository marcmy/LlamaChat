import fs from 'node:fs';
import { installationPath } from './runtime-paths.ts';
import { createRequire } from 'node:module';
import type { ToolDefinition } from '../../../ui/lib/harness/dist/index.js';
import { COMPUTER_READ_ONLY_TOOLS } from '../../../ui/apps/chat/src/lib/utils/tool-permission-policy.ts';
import { desktopIntent, desktopToolPicks, mentionsWeb, torBrowserToolPicks } from './desktop-intent.ts';
import type { MatchedSkillHint, WorkspaceSignals } from './guidance.ts';

export type ToolPermissionTier = 'read' | 'write' | 'shell' | 'network' | 'desktop' | 'external';

export interface IndexedToolEntry {
  name: string;
  provider: string;
  category: string;
  permission: ToolPermissionTier;
  summary: string;
  aliases: string[];
  example: string;
  tokens: Set<string>;
  def: ToolDefinition;
  groupRank: number;
}

const CORE_BUILTINS = new Set([
  'read_file',
  'file_glob_search',
  'grep_search',
  'edit_file',
  'write_file',
  'exec_shell_command',
  'update_plan',
  'ask_user_question',
  'artifact_list',
  'artifact_inspect',
  'tool_catalog',
]);

const TOOL_METADATA_HINTS: Record<
  string,
  { category: string; permission: ToolPermissionTier; aliases: string[]; example: string; groupRank: number }
> = {
  read_file: { category: 'files', permission: 'read', aliases: ['open', 'view', 'inspect', 'file'], example: '{"path":"src/index.ts"}', groupRank: 10 },
  file_glob_search: { category: 'files', permission: 'read', aliases: ['glob', 'find', 'list', 'files'], example: '{"pattern":"**/*.ts"}', groupRank: 10 },
  grep_search: { category: 'files', permission: 'read', aliases: ['search', 'grep', 'ripgrep', 'text'], example: '{"pattern":"TODO"}', groupRank: 10 },
  edit_file: { category: 'files', permission: 'write', aliases: ['modify', 'patch', 'replace', 'fix'], example: '{"path":"a.ts","target":"x","replacement":"y"}', groupRank: 11 },
  write_file: { category: 'files', permission: 'write', aliases: ['create', 'save', 'write'], example: '{"path":"a.ts","content":"..."}', groupRank: 11 },
  exec_shell_command: { category: 'shell', permission: 'shell', aliases: ['run', 'shell', 'command', 'test', 'python', 'node', 'script', 'build', 'compile', 'compute'], example: '{"command":"node --test"}', groupRank: 12 },
  update_plan: { category: 'meta', permission: 'read', aliases: ['plan', 'steps', 'checklist'], example: '{"steps":[{"title":"Step 1","status":"active"}]}', groupRank: 1 },
  ask_user_question: { category: 'meta', permission: 'read', aliases: ['clarify', 'ask', 'question'], example: '{"questions":[{"question":"Which database?","options":[{"label":"SQLite","description":"One file, no server","recommended":true},{"label":"Postgres","description":"For many users at once"}]}]}', groupRank: 1 },
  artifact_list: { category: 'artifacts', permission: 'read', aliases: ['artifact', 'outputs'], example: '{"scope":"run"}', groupRank: 13 },
  artifact_inspect: { category: 'artifacts', permission: 'read', aliases: ['artifact', 'inspect', 'search'], example: '{"artifact_id":"art_...","mode":"search","query":"foo"}', groupRank: 13 },
  tool_catalog: { category: 'meta', permission: 'read', aliases: ['discover', 'catalog', 'tools', 'enable'], example: '{"action":"search","query":"docs"}', groupRank: 2 },
  memory_recall: { category: 'memory', permission: 'read', aliases: ['memory', 'recall', 'remembered'], example: '{"query":"preference"}', groupRank: 14 },
  memory_remember: { category: 'memory', permission: 'write', aliases: ['memory', 'save', 'note'], example: '{"content":"...","scope":"workspace"}', groupRank: 14 },
  memory_forget: { category: 'memory', permission: 'write', aliases: ['memory', 'delete', 'forget'], example: '{"memory_id":"mem_..."}', groupRank: 14 },
};

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'into', 'your', 'about', 'what', 'when',
  'where', 'which', 'will', 'would', 'should', 'could', 'have', 'has', 'had', 'are', 'was',
  'were', 'been', 'not', 'but', 'can', 'use', 'using', 'all', 'any', 'one', 'two', 'our', 'you',
  'please', 'help', 'make', 'just', 'like', 'also', 'then', 'than', 'need', 'want', 'does',
]);

// Per-tool search words and a real example, so tool_catalog finds the right desktop tool by task wording.
const DESKTOP_HINTS: Record<string, { aliases: string[]; example: string }> = {
  computer_find_apps: { aliases: ['app', 'application', 'program', 'installed', 'running', 'open', 'start', 'calculator', 'notepad'], example: '{"query":"calculator"}' },
  computer_launch_app: { aliases: ['open', 'start', 'run', 'launch', 'app', 'application', 'program', 'calculator', 'notepad'], example: '{"app":"Calculator"}' },
  computer_find_elements: { aliases: ['button', 'field', 'textbox', 'checkbox', 'dropdown', 'list', 'tab', 'menu', 'control', 'label'], example: '{"hwnd":123456,"name":"Save","role":"Button"}' },
  computer_inspect_element: { aliases: ['read', 'value', 'text', 'state', 'content', 'progress', 'control'], example: '{"ref":"abc12","text":true}' },
  computer_element_action: { aliases: ['click', 'press', 'button', 'select', 'dropdown', 'checkbox', 'toggle', 'fill', 'field', 'set', 'choose', 'expand', 'background', 'focus'], example: '{"action":"invoke","ref":"abc12"}' },
  computer_ui_tree: { aliases: ['controls', 'accessibility', 'outline', 'layout', 'explore'], example: '{"hwnd":123456}' },
  computer_screenshot: { aliases: ['screenshot', 'capture', 'image', 'see', 'look', 'displayed', 'visual', 'app', 'application'], example: '{"hwnd":123456}' },
  computer_wait: { aliases: ['wait', 'until', 'progress', 'finish', 'finished', 'appear', 'monitor'], example: '{"until":"text","ref":"abc12","text":"Done","seconds":30}' },
  computer_list_windows: { aliases: ['windows', 'open', 'running', 'title', 'hwnd'], example: '{"query":"notepad"}' },
  computer_focus_window: { aliases: ['focus', 'foreground', 'activate', 'switch', 'front'], example: '{"hwnd":123456}' },
  computer_type_text: { aliases: ['type', 'keyboard', 'write', 'enter', 'text'], example: '{"text":"Hello","expected_hwnd":123456}' },
  computer_press_keys: { aliases: ['key', 'hotkey', 'shortcut', 'keyboard', 'enter'], example: '{"keys":"ctrl+s","expected_hwnd":123456}' },
  computer_click: { aliases: ['mouse', 'click', 'double', 'right', 'coordinates'], example: '{"ref":"abc12"}' },
  computer_drag: { aliases: ['mouse', 'drag', 'draw', 'slider', 'move'], example: '{"x1":100,"y1":100,"x2":300,"y2":100}' },
};

function tokenize(text: string): string[] {
  return (text || '')
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length >= 2 && !STOP_WORDS.has(t));
}

export function scanWorkspaceSignals(workspaceRoot: string): WorkspaceSignals {
  const signals: WorkspaceSignals = {
    hasPackageJson: false,
    hasTsConfig: false,
    hasPyProject: false,
    hasRequirementsTxt: false,
    hasCargoToml: false,
    hasCsproj: false,
    hasDataFiles: false,
    hasGit: false,
    hasUiTests: false,
    hasBinaries: false,
  };
  try {
    const entries = fs.readdirSync(workspaceRoot, { withFileTypes: true });
    for (const e of entries) {
      const n = e.name.toLowerCase();
      if (n === 'package.json') signals.hasPackageJson = true;
      else if (n === 'tsconfig.json') signals.hasTsConfig = true;
      else if (n === 'pyproject.toml') signals.hasPyProject = true;
      else if (n === 'requirements.txt') signals.hasRequirementsTxt = true;
      else if (n === 'cargo.toml') signals.hasCargoToml = true;
      else if (n.endsWith('.csproj') || n.endsWith('.sln')) signals.hasCsproj = true;
      else if (n === '.git') signals.hasGit = true;
      else if (n.endsWith('.csv') || n.endsWith('.parquet') || n.endsWith('.tsv')) signals.hasDataFiles = true;
      else if (n.includes('playwright') || n.includes('cypress') || n.endsWith('.e2e.mjs')) signals.hasUiTests = true;
      else if (n.endsWith('.exe') || n.endsWith('.dll') || n.endsWith('.elf') || n.endsWith('.apk')) signals.hasBinaries = true;
    }
  } catch {
    // ignore unreadable workspace
  }
  return signals;
}

function inferCategoryAndMeta(name: string, provider: string): {
  category: string;
  permission: ToolPermissionTier;
  aliases: string[];
  example: string;
  groupRank: number;
} {
  const preset = TOOL_METADATA_HINTS[name];
  if (preset) return preset;
  const n = name.toLowerCase();
  const p = provider.toLowerCase();
  if (p === 'skills' || n.startsWith('skills_')) {
    return { category: 'skills', permission: 'read', aliases: ['skill', 'workflow', 'guide', 'instructions', 'skill.md'], example: '{"query":"debug"}', groupRank: 20 };
  }
  if (p === 'context7' || n.startsWith('context7_')) {
    return { category: 'docs', permission: 'network', aliases: ['docs', 'documentation', 'library', 'api', 'version', 'sdk', 'framework'], example: '{"query":"react hooks"}', groupRank: 25 };
  }
  if (p === 'brave' || n.startsWith('brave_')) {
    return { category: 'search', permission: 'network', aliases: ['web', 'search', 'internet', 'lookup', 'online', 'news', 'docs'], example: '{"query":"..."}', groupRank: 26 };
  }
  if (p === 'exa' || n.startsWith('exa_')) {
    return { category: 'search', permission: 'network', aliases: ['semantic', 'web', 'code', 'search', 'lookup'], example: '{"query":"..."}', groupRank: 27 };
  }
  if (p === 'local_symbols' || n.startsWith('symbol_')) {
    return { category: 'code_nav', permission: 'read', aliases: ['symbol', 'definition', 'reference', 'outline', 'ast', 'function', 'class', 'refactor', 'code'], example: '{"path":"src/index.ts"}', groupRank: 18 };
  }
  if (p === 'github' || n.startsWith('github_')) {
    return { category: 'github', permission: 'network', aliases: ['github', 'repo', 'issue', 'pr', 'pull', 'ci', 'actions'], example: '{"owner":"org","repo":"name"}', groupRank: 28 };
  }
  if (p === 'python_sympy' || n === 'sympy_compute' || n === 'run_workspace_tests') {
    return { category: 'compute', permission: 'shell', aliases: ['math', 'sympy', 'exact', 'algebra', 'equation', 'integral', 'test', 'pytest', 'vitest', 'node'], example: '{"expression":"integrate(x**2, x)"}', groupRank: 19 };
  }
  if (p === 'duckdb' || n.startsWith('duckdb_')) {
    return { category: 'data', permission: 'read', aliases: ['sql', 'duckdb', 'csv', 'parquet', 'json', 'table', 'query', 'analytics'], example: '{"path":"data.csv","sql":"SELECT COUNT(*) FROM t"}', groupRank: 21 };
  }
  if (p === 'pkg_advisories' || n === 'pkg_metadata' || n === 'osv_check' || n === 'hf_metadata') {
    return { category: 'packages', permission: 'network', aliases: ['npm', 'pypi', 'crates', 'nuget', 'package', 'version', 'cve', 'osv', 'advisory', 'security', 'huggingface', 'model', 'dataset'], example: '{"ecosystem":"npm","name":"vite"}', groupRank: 29 };
  }
  if (p === 'wolfram' || n.startsWith('wolfram_')) {
    return { category: 'compute', permission: 'network', aliases: ['wolfram', 'math', 'alpha', 'calculation', 'physics'], example: '{"query":"..."}', groupRank: 30 };
  }
  if (p === 'playwright_isolated' || n.startsWith('browser_')) {
    return { category: 'browser', permission: 'external', aliases: ['browser', 'ui', 'playwright', 'dom', 'accessibility', 'snapshot', 'console', 'network', 'devtools', 'page', 'render', 'test'], example: '{"url":"http://127.0.0.1:8080"}', groupRank: 31 };
  }
  if (p === 'scholarly' || n.startsWith('openalex_') || n.startsWith('arxiv_')) {
    return { category: 'research', permission: 'network', aliases: ['paper', 'arxiv', 'openalex', 'scholarly', 'citation', 'doi', 'research', 'academic'], example: '{"query":"..."}', groupRank: 32 };
  }
  if (p === 'firecrawl' || n.startsWith('firecrawl_')) {
    return { category: 'browser', permission: 'network', aliases: ['crawl', 'scrape', 'extract', 'markdown', 'webpage'], example: '{"url":"https://..."}', groupRank: 33 };
  }
  if (p === 'markitdown' || n === 'doc_to_markdown') {
    return { category: 'documents', permission: 'read', aliases: ['pdf', 'docx', 'pptx', 'xlsx', 'document', 'markdown', 'convert', 'extract'], example: '{"path":"doc.pdf"}', groupRank: 22 };
  }
  if (p === 'ocr_local' || n.startsWith('ocr_')) {
    return { category: 'documents', permission: 'read', aliases: ['ocr', 'image', 'scan', 'tesseract', 'paddle', 'text'], example: '{"path":"scan.png"}', groupRank: 23 };
  }
  if (p === 'workspace_docs_kg' || n.startsWith('docs_') || n.startsWith('kg_')) {
    return { category: 'knowledge', permission: n.includes('save') || n.includes('delete') ? 'write' : 'read', aliases: ['knowledge', 'graph', 'entity', 'doc', 'retrieval', 'notes', 'bm25'], example: '{"query":"..."}', groupRank: 24 };
  }
  if (p === 'rea' || n.startsWith('rea_')) {
    return { category: 'reverse_engineering', permission: n === 'rea_execute' ? 'external' : 'read', aliases: ['rea', 'ghidra', 'binary', 'decompile', 'disassemble', 'xref', 'elf', 'pe', 'apk', 'firmware', 'reverse'], example: '{"query":"*"}', groupRank: 35 };
  }
  if (p === 'computer' || n.startsWith('computer_')) {
    const hint = DESKTOP_HINTS[name];
    return {
      category: 'desktop',
      permission: COMPUTER_READ_ONLY_TOOLS.has(name) ? 'read' : 'desktop',
      aliases: ['desktop', 'window', 'windows', 'gui', 'computer', 'app', ...(hint?.aliases ?? ['mouse', 'keyboard', 'screen'])],
      example: hint?.example ?? '{}',
      groupRank: 36,
    };
  }
  if (p === 'tor' || p === 'tor_browser' || n.startsWith('tor_')) {
    return { category: 'tor', permission: 'network', aliases: ['tor', 'onion', 'anonymous', 'ahmia', 'darknet'], example: '{"query":"..."}', groupRank: 38 };
  }
  return { category: p || 'other', permission: 'external', aliases: [], example: '{}', groupRank: 40 };
}

export function buildToolIndex(
  defs: ToolDefinition[],
  providerByTool: Record<string, string> = {}
): IndexedToolEntry[] {
  const seenNames = new Map<string, IndexedToolEntry>();
  for (const def of defs) {
    const origName = def.function.name;
    const provider = providerByTool[origName] ?? (TOOL_METADATA_HINTS[origName] ? 'builtin' : origName.includes('_') ? origName.slice(0, origName.indexOf('_')) : 'other');
    const meta = inferCategoryAndMeta(origName, provider);
    const summary = String(def.function.description ?? origName).replace(/\s+/g, ' ').trim().slice(0, 140);
    const tokens = new Set([
      ...tokenize(origName.replace(/_/g, ' ')),
      ...tokenize(provider),
      ...tokenize(meta.category),
      ...tokenize(summary),
      ...meta.aliases.flatMap(tokenize),
    ]);
    // Deterministic duplicate handling: prefer built-in, otherwise keep first registration.
    if (seenNames.has(origName)) continue;
    seenNames.set(origName, {
      name: origName,
      provider,
      category: meta.category,
      permission: meta.permission,
      summary,
      aliases: meta.aliases,
      example: meta.example,
      tokens,
      def,
      groupRank: meta.groupRank,
    });
  }
  return [...seenNames.values()].sort(
    (a, b) => a.groupRank - b.groupRank || a.name.localeCompare(b.name)
  );
}

export function searchToolIndex(params: {
  entries: IndexedToolEntry[];
  query?: string;
  category?: string;
  provider?: string;
  activeSet?: Set<string>;
  pinnedSet?: Set<string>;
  offset?: number;
  limit?: number;
}): {
  total: number;
  nextOffset: number | null;
  items: Array<{
    name: string;
    provider: string;
    category: string;
    permission: ToolPermissionTier;
    active: boolean;
    pinned: boolean;
    summary: string;
    example: string;
  }>;
} {
  const cat = params.category?.trim().toLowerCase() || '';
  const prov = params.provider?.trim().toLowerCase() || '';
  const qRaw = params.query?.trim().toLowerCase() || '';
  const qTerms = tokenize(qRaw);
  const offset = Math.max(0, Math.floor(params.offset ?? 0));
  const limit = Math.max(1, Math.min(20, Math.floor(params.limit ?? 8)));

  const filtered = params.entries.filter((e) => {
    if (cat && e.category.toLowerCase() !== cat) return false;
    if (prov && e.provider.toLowerCase() !== prov) return false;
    return true;
  });

  let ranked: Array<{ entry: IndexedToolEntry; score: number }>;
  if (!qRaw || qRaw === '*') {
    ranked = filtered.map((entry) => ({ entry, score: 1 }));
  } else {
    ranked = [];
    for (const entry of filtered) {
      let score = 0;
      const lowerName = entry.name.toLowerCase();
      if (lowerName === qRaw) score += 100;
      else if (lowerName.includes(qRaw)) score += 30;
      for (const term of qTerms) {
        if (lowerName.split('_').includes(term)) score += 20;
        else if (lowerName.includes(term)) score += 12;
        else if (entry.aliases.includes(term)) score += 14;
        else if (entry.category.toLowerCase().includes(term)) score += 10;
        else if (entry.provider.toLowerCase().includes(term)) score += 8;
        else if (entry.tokens.has(term)) score += 4;
      }
      if (score > 0) ranked.push({ entry, score });
    }
    ranked.sort((a, b) => b.score - a.score || a.entry.groupRank - b.entry.groupRank || a.entry.name.localeCompare(b.entry.name));
  }

  const slice = ranked.slice(offset, offset + limit).map(({ entry }) => ({
    name: entry.name,
    provider: entry.provider,
    category: entry.category,
    permission: entry.permission,
    active: Boolean(params.activeSet?.has(entry.name)),
    pinned: Boolean(params.pinnedSet?.has(entry.name)),
    summary: entry.summary,
    example: entry.example,
  }));
  return {
    total: ranked.length,
    nextOffset: offset + limit < ranked.length ? offset + limit : null,
    items: slice,
  };
}

// Local skill frontmatter metadata cache (30s TTL; reads frontmatter ONLY, never full SKILL.md bodies!)
interface SkillMeta {
  id: string;
  name: string;
  priority: number;
  summary: string;
  tokens: Set<string>;
}

const requireSkillIndex = createRequire(import.meta.url);

export function loadLocalSkillMetadata(rootsFile = installationPath('mcp-skills', 'roots.json')): SkillMeta[] {
  try {
    const { buildIndex } = requireSkillIndex(installationPath('mcp-skills', 'skill-index.cjs')) as {
      buildIndex: (rootsPath: string) => Array<{ id: string; name: string; summary: string; priority: number }>;
    };
    return buildIndex(rootsFile).map(s => ({
      id: s.id,
      name: s.name,
      priority: s.priority,
      summary: s.summary.slice(0, 140),
      tokens: new Set([...tokenize(s.name.replace(/[-_]/g, ' ')), ...tokenize(s.summary)]),
    }));
  } catch {
    return [];
  }
}

/** The local desktop skill. Imported skills with the same purpose describe tools this installation does not have. */
const DESKTOP_SKILL_ID = 'computer-use';
const isDesktopSkill = (id: string) => /(?:^|[/:])(?:openai-)?computer-use$/i.test(id);

export function matchLocalSkills(goal: string, limit = 3): MatchedSkillHint[] {
  const gTokens = tokenize(goal);
  const desktop = desktopIntent(goal) !== null;
  if (gTokens.length === 0 && !desktop) return [];
  const all = loadLocalSkillMetadata().filter((s) => !isDesktopSkill(s.id) || (desktop && s.id === DESKTOP_SKILL_ID));
  const scored: Array<{ s: SkillMeta; score: number }> = [];
  for (const s of all) {
    let score = isDesktopSkill(s.id) ? 100 : 0;
    const idLower = s.id.toLowerCase();
    const idWords = idLower.split(/[^a-z0-9]+/);
    for (const t of gTokens) {
      if (idLower === t) score += 20;
      // Whole words, or a clear stem ("debug" in "debugging"). A bare substring made "open" match "openai".
      else if (idWords.some((w) => w === t || (t.length >= 5 && w.startsWith(t)))) score += 8;
      else if (s.tokens.has(t)) score += 2;
    }
    // Opening an app is not a reason to read an unrelated skill.
    if (desktop && !isDesktopSkill(s.id) && score < 16) continue;
    if (score >= 4) scored.push({ s, score });
  }
  scored.sort((a, b) => b.score - a.score || b.s.priority - a.s.priority || a.s.id.localeCompare(b.s.id));
  return scored.slice(0, limit).map(({ s }) => ({ id: s.id, summary: s.summary }));
}

const FACET_RULES: Array<{ test: RegExp; categories: string[]; maxPick: number }> = [
  { test: /\b(doc|docs|documentation|library|api|version|package|sdk|react|svelte|vue|next|vite|node|python|changelog|deprecated)\b/i, categories: ['docs', 'search'], maxPick: 2 },
  { test: /\b(ui|browser|page|dom|click|playwright|devtools|console|network|css|render|screenshot|localhost|frontend|website)\b/i, categories: ['browser'], maxPick: 2 },
  { test: /\b(search|web|online|look\s*up|news|internet|current|latest)\b/i, categories: ['search'], maxPick: 2 },
  { test: /\b(ghidra|disassembl|decompil|reverse\s*engineer|binary|xref|apk|elf|pe\b|firmware)\b/i, categories: ['reverse_engineering', 'skills'], maxPick: 4 },
    { test: /\b(onion|ahmia|darknet|\btor\b)\b/i, categories: ['tor'], maxPick: 3 },
  { test: /\b(math|sympy|integral|derivative|equation|matrix|exact|algebra|combinatorics|factorial|prime|polynomial)\b/i, categories: ['compute'], maxPick: 2 },
  { test: /\b(csv|parquet|duckdb|sql|table|dataset|analytics)\b/i, categories: ['data'], maxPick: 1 },
  { test: /\b(pdf|docx|pptx|xlsx|convert|markdown|ocr|scan)\b/i, categories: ['documents'], maxPick: 2 },
  { test: /\b(paper|arxiv|openalex|scholarly|citation|doi|academic|study)\b/i, categories: ['research'], maxPick: 2 },
  { test: /\b(github|issue|pull\s*request|\bpr\b|ci\b|actions|repository)\b/i, categories: ['github'], maxPick: 2 },
  { test: /\b(npm|pypi|crates|nuget|cve|osv|advisory|vulnerability|huggingface|hf\b)\b/i, categories: ['packages'], maxPick: 2 },
  { test: /\b(symbol|reference|outline|definition|navigate|codebase|refactor)\b/i, categories: ['code_nav'], maxPick: 2 },
  { test: /\b(skill|workflow|superpowers)\b/i, categories: ['skills'], maxPick: 2 },
  { test: /\b(knowledge|graph|notes?|memory|remember)\b/i, categories: ['knowledge', 'memory'], maxPick: 2 },
];

/**
 * Multi-facet adaptive tool selector (CPU-only, zero LLM calls).
 * Always starts with core controls + tool_catalog, adds a compact set of
 * relevant tools per matched facet (handling mixed prompts cleanly), honors
 * explicit pins and temporary activeTools, and returns definitions in stable
 * canonical order to minimize prompt-cache churn.
 */
export function selectAdaptiveTools(params: {
  entries: IndexedToolEntry[];
  goal: string;
  pinnedTools?: string[];
  activeTools?: string[];
  matchedSkills?: MatchedSkillHint[];
  workspaceSignals?: WorkspaceSignals | null;
  maxExtra?: number;
}): { activeDefs: ToolDefinition[]; selectedNames: string[]; extraMatched: string[] } {
  const maxExtra = Math.max(2, Math.min(12, params.maxExtra ?? 8));
  const byName = new Map(params.entries.map((e) => [e.name, e]));
  const selected = new Set<string>();

  // 1. Core controls + explicit pins + temporary per-run activations
  for (const e of params.entries) {
    if (CORE_BUILTINS.has(e.name)) selected.add(e.name);
  }
  for (const t of params.pinnedTools ?? []) {
    if (byName.has(t)) selected.add(t);
  }
  for (const t of params.activeTools ?? []) {
    if (byName.has(t)) selected.add(t);
  }

  // 2. Multi-facet matching across mixed prompts (e.g. "look up library, fix app, test UI")
  const extraMatched: string[] = [];
  const addExtra = (name: string) => {
    if (selected.has(name) || !byName.has(name) || extraMatched.length >= maxExtra) return;
    selected.add(name);
    extraMatched.push(name);
  };

  // Desktop goals get a curated set in task order. Generic facet scoring cannot tell "click" in an
  // application from "click" on a page and used to expose only browser tools for both.
  const desktop = desktopIntent(params.goal);
  if (desktop) {
    for (const name of desktopToolPicks(params.goal, Math.max(2, maxExtra - 1))) addExtra(name);
  }
  // The same for an onion page: word scoring used to pick new_identity or close without goto.
  for (const name of torBrowserToolPicks(params.goal)) addExtra(name);

  for (const rule of FACET_RULES) {
    if (!rule.test.test(params.goal)) continue;
    if (desktop && rule.categories.includes('browser') && !mentionsWeb(params.goal)) continue;
    const catSet = new Set(rule.categories);
    let picked = 0;
    // Prefer direct local / non-facade tools matching the facet category & goal tokens
    const ranked = params.entries
      .filter((e) => catSet.has(e.category) && !selected.has(e.name) && !e.name.startsWith('tor_browser_'))
      .map((e) => {
        let s = e.category === 'docs' || e.category === 'code_nav' ? 4 : 2;
        for (const t of tokenize(params.goal)) {
          if (e.name.toLowerCase().includes(t)) s += 5;
          else if (e.aliases.includes(t)) s += 3;
          else if (e.tokens.has(t)) s += 1;
        }
        return { e, s };
      })
      .sort((a, b) => b.s - a.s || a.e.groupRank - b.e.groupRank || a.e.name.localeCompare(b.e.name));
    for (const { e } of ranked) {
      if (picked >= rule.maxPick || extraMatched.length >= maxExtra) break;
      addExtra(e.name);
      picked++;
    }
  }

  // 3. Surface skills_search/skills_read compactly if local skill metadata matched
  if (params.matchedSkills && params.matchedSkills.length > 0) {
    if (byName.has('skills_read')) addExtra('skills_read');
    if (byName.has('skills_search')) addExtra('skills_search');
  }

  // 4. Workspace signals (only if user hasn't hit maxExtra and task mentions files/data/code)
  if (params.workspaceSignals && extraMatched.length < maxExtra) {
    if (params.workspaceSignals.hasDataFiles && /\b(data|query|file|analyze|table|row|column)\b/i.test(params.goal)) {
      if (byName.has('duckdb_query')) addExtra('duckdb_query');
    }
    if (params.workspaceSignals.hasBinaries && /\b(file|analyze|inspect|string|header)\b/i.test(params.goal)) {
      if (byName.has('rea_search')) addExtra('rea_search');
    }
  }

  // 5. Ambiguous/unmatched fallback: expose skills_search (if permitted) so discovery stays smooth
  if (extraMatched.length === 0 && byName.has('skills_search')) {
    addExtra('skills_search');
  }

  // Stable canonical ordering minimizes prompt-cache churn across turns
  const activeEntries = params.entries.filter((e) => selected.has(e.name));
  return {
    activeDefs: activeEntries.map((e) => e.def),
    selectedNames: activeEntries.map((e) => e.name),
    extraMatched,
  };
}
