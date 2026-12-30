import { Worker } from 'node:worker_threads';
import type { ArtifactRegexWorkerInput, ArtifactRegexWorkerResult } from './artifact-regex-worker.ts';

export type ArtifactQueryMode = 'range' | 'search' | 'regex' | 'json_path' | 'symbol';

export interface ArtifactQuery {
  mode: ArtifactQueryMode;
  startLine?: number;
  endLine?: number;
  offset?: number;
  limit?: number;
  query?: string;
  pattern?: string;
  jsonPath?: string;
  symbol?: string;
  caseSensitive?: boolean;
  contextLines?: number;
  maxMatches?: number;
}

export interface ArtifactQueryResult {
  mode: ArtifactQueryMode;
  content: string;
  totalBytes: number;
  totalLines: number;
  startLine?: number;
  endLine?: number;
  offset?: number;
  nextOffset?: number | null;
  matchCount?: number;
  truncated?: boolean;
  error?: string;
}

const MAX_RANGE_CHARS = 32_768;
const MAX_JSON_CHARS = 32_768;
const DEFAULT_JSON_CHARS = 16_384;
const MAX_REGEX_LEN = 200;
const MAX_REGEX_LINES = 50_000;
// Bound the worker's input copy, wall-clock time and simultaneous isolates.
const MAX_REGEX_BYTES = 8 * 1024 * 1024;
const REGEX_TIMEOUT_MS = 1_000;
const MAX_ACTIVE_REGEX_WORKERS = 2;
let activeRegexWorkers = 0;
const MAX_MATCHES_CAP = 100;
const MAX_CONTEXT_LINES = 20;

let dynamicSecretProvider: (() => string[]) | null = null;

export function setDynamicSecretProvider(provider: (() => string[]) | null): void {
  dynamicSecretProvider = provider;
}

const SECRET_RULES: ReadonlyArray<{ rx: RegExp; replacement: string }> = [
  {
    rx: /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g,
    replacement: '[REDACTED_PRIVATE_KEY]',
  },
  {
    rx: /\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}/gi,
    replacement: '[REDACTED_AUTH_HEADER]',
  },
  {
    rx: /\bsk-[A-Za-z0-9_-]{16,}/g,
    replacement: '[REDACTED_API_KEY]',
  },
  {
    rx: /\b(?:gh[psor]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})/g,
    replacement: '[REDACTED_GH_TOKEN]',
  },
  {
    rx: /\bhf_[A-Za-z0-9]{20,}/g,
    replacement: '[REDACTED_HF_TOKEN]',
  },
  {
    rx: /\bglpat-[A-Za-z0-9_-]{20,}/g,
    replacement: '[REDACTED_GITLAB_TOKEN]',
  },
  {
    rx: /\bxox[baprs]-[A-Za-z0-9-]{10,}/g,
    replacement: '[REDACTED_SLACK_TOKEN]',
  },
  {
    rx: /\bAIza[0-9A-Za-z_-]{35}\b/g,
    replacement: '[REDACTED_GOOGLE_KEY]',
  },
  {
    rx: /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g,
    replacement: '[REDACTED_AWS_KEY]',
  },
  {
    rx: /([A-Za-z0-9_.-]*(?:api[_-]?key|secret|password|passwd|access[_-]?token|auth[_-]?token|client[_-]?secret|private[_-]?key|cookie))(["']?\s*[:=]\s*["']?)([^\s"',;]{6,})(["']?)/gi,
    replacement: '$1$2[REDACTED]$4',
  },
];

export function redactSensitiveText(text: string): { text: string; redactedCount: number } {
  let out = text;
  let redactedCount = 0;

  if (dynamicSecretProvider) {
    let values: string[] = [];
    try {
      values = dynamicSecretProvider();
    } catch {
      values = [];
    }
    for (const secret of values) {
      if (!secret || secret.length < 8) continue;
      const variants = new Set<string>([secret, encodeURIComponent(secret)]);
      const jsonEsc = JSON.stringify(secret).slice(1, -1);
      if (jsonEsc && jsonEsc !== secret) variants.add(jsonEsc);
      for (const variant of variants) {
        if (variant.length >= 8 && out.includes(variant)) {
          const parts = out.split(variant);
          redactedCount += parts.length - 1;
          out = parts.join('[REDACTED]');
        }
      }
    }
  }

  for (const rule of SECRET_RULES) {
    out = out.replace(rule.rx, (...args) => {
      redactedCount++;
      if (rule.replacement.includes('$1')) {
        return `${args[1]}${args[2]}[REDACTED]${args[4]}`;
      }
      return rule.replacement;
    });
  }

  return { text: out, redactedCount };
}

export function redactUnknownPayload<T>(value: T): T {
  if (typeof value === 'string') {
    if (value.startsWith('data:image/') || value.startsWith('data:audio/')) {
      return value;
    }
    return redactSensitiveText(value).text as unknown as T;
  }
  if (Array.isArray(value)) {
    return value.map((item) => redactUnknownPayload(item)) as unknown as T;
  }
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = redactUnknownPayload(v);
    }
    return out as T;
  }
  return value;
}

function isLikelyUnsafeRegex(pattern: string): string | null {
  if (pattern.length > MAX_REGEX_LEN) {
    return `Regex pattern exceeds maximum length of ${MAX_REGEX_LEN} characters.`;
  }
  // Reject obvious nested quantifiers such as (a+)+, (a*)*, ([a-z]+){2,}, (a+)+?
  if (/\((?:[^()\\]|\\.)*(?:[+*]|\{\d+,\d*\})(?:[^()\\]|\\.)*\)[+*?{]/.test(pattern)) {
    return 'Regex rejected: nested quantifiers are not allowed for safety.';
  }
  if (/(\\[1-9]).*[+*]/.test(pattern)) {
    return 'Regex rejected: quantified backreferences are not allowed.';
  }
  return null;
}

function scanRegexLines(
  input: ArtifactRegexWorkerInput,
  signal?: AbortSignal
): Promise<ArtifactRegexWorkerResult> {
  if (signal?.aborted) return Promise.resolve({ error: 'Regex query cancelled.' });
  if (activeRegexWorkers >= MAX_ACTIVE_REGEX_WORKERS) {
    return Promise.resolve({ error: 'Regex queries are busy; retry shortly.' });
  }

  return new Promise((resolve) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL('./artifact-regex-worker.ts', import.meta.url), {
        workerData: input,
        resourceLimits: { maxOldGenerationSizeMb: 96, maxYoungGenerationSizeMb: 16 },
        // The matcher only needs its explicit input, not service credentials/environment.
        env: {},
        execArgv: [],
      });
    } catch {
      resolve({ error: 'Unable to start regex query worker.' });
      return;
    }
    activeRegexWorkers++;
    let outcome: ArtifactRegexWorkerResult | undefined;
    const finish = (result: ArtifactRegexWorkerResult) => {
      if (outcome) return;
      outcome = result;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      // Release the concurrency slot only after the worker actually exits.
      void worker.terminate().catch(() => {
        // The exit handler still owns cleanup and the slot.
      });
    };
    const onAbort = () => finish({ error: 'Regex query cancelled.' });
    const timer = setTimeout(
      () => finish({ error: 'Regex query timed out; simplify the expression or use literal search.' }),
      REGEX_TIMEOUT_MS
    );
    worker.once('message', (result: ArtifactRegexWorkerResult) => finish(result));
    worker.once('error', () => finish({ error: 'Regex query worker failed.' }));
    worker.once('exit', () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      activeRegexWorkers--;
      resolve(outcome ?? { error: 'Regex query worker exited without a result.' });
    });
    signal?.addEventListener('abort', onAbort, { once: true });
    if (signal?.aborted) onAbort();
  });
}

function clampInt(val: number | undefined, fallback: number, min: number, max: number): number {
  if (val === undefined || !Number.isFinite(val)) return fallback;
  return Math.max(min, Math.min(max, Math.floor(val)));
}

function collectContextHunks(
  lines: string[],
  matchIndices: number[],
  contextLines: number
): { content: string; truncated: boolean } {
  if (matchIndices.length === 0) {
    return { content: 'No matches found.', truncated: false };
  }

  const blocks: string[] = [];
  let i = 0;
  while (i < matchIndices.length) {
    const start = Math.max(0, matchIndices[i] - contextLines);
    let end = Math.min(lines.length - 1, matchIndices[i] + contextLines);
    while (i + 1 < matchIndices.length && matchIndices[i + 1] - contextLines <= end + 1) {
      i++;
      end = Math.min(lines.length - 1, matchIndices[i] + contextLines);
    }
    const blockLines: string[] = [];
    for (let ln = start; ln <= end; ln++) {
      const marker = matchIndices.includes(ln) ? '>' : ' ';
      blockLines.push(`${marker} ${ln + 1}: ${lines[ln]}`);
    }
    blocks.push(blockLines.join('\n'));
    i++;
  }

  const joined = blocks.join('\n---\n');
  if (joined.length > MAX_RANGE_CHARS) {
    return {
      content: `${joined.slice(0, MAX_RANGE_CHARS)}\n... [truncated at ${MAX_RANGE_CHARS} chars]`,
      truncated: true,
    };
  }
  return { content: joined, truncated: false };
}

type PathToken = { kind: 'prop'; key: string } | { kind: 'index'; index: number } | { kind: 'wildcard' };

function parseJsonPath(rawPath: string): PathToken[] {
  let src = rawPath.trim();
  if (!src || src === '$') return [];
  if (src.startsWith('$.')) src = src.slice(2);
  else if (src.startsWith('$')) src = src.slice(1);

  const tokens: PathToken[] = [];
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    if (ch === '.') {
      i++;
      continue;
    }
    if (ch === '[') {
      const close = src.indexOf(']', i + 1);
      if (close === -1) throw new Error(`Unclosed "[" in JSON path: ${rawPath}`);
      const inner = src.slice(i + 1, close).trim();
      if (inner === '*') {
        tokens.push({ kind: 'wildcard' });
      } else if (/^\d+$/.test(inner)) {
        tokens.push({ kind: 'index', index: Number.parseInt(inner, 10) });
      } else if (
        (inner.startsWith('"') && inner.endsWith('"')) ||
        (inner.startsWith("'") && inner.endsWith("'"))
      ) {
        tokens.push({ kind: 'prop', key: inner.slice(1, -1) });
      } else {
        throw new Error(`Unsupported JSON path bracket expression: [${inner}]`);
      }
      i = close + 1;
      continue;
    }
    let j = i;
    while (j < src.length && src[j] !== '.' && src[j] !== '[') j++;
    const key = src.slice(i, j).trim();
    if (key) tokens.push({ kind: 'prop', key });
    i = j;
  }
  return tokens;
}

function evaluateJsonPath(root: unknown, tokens: PathToken[]): { found: boolean; value: unknown } {
  let current: Array<{ value: unknown }> = [{ value: root }];
  let hasWildcard = false;

  for (const tok of tokens) {
    const next: Array<{ value: unknown }> = [];
    if (tok.kind === 'wildcard') {
      hasWildcard = true;
      for (const item of current) {
        if (Array.isArray(item.value)) {
          for (const el of item.value) next.push({ value: el });
        } else if (item.value && typeof item.value === 'object') {
          for (const el of Object.values(item.value as Record<string, unknown>)) {
            next.push({ value: el });
          }
        }
      }
    } else if (tok.kind === 'index') {
      for (const item of current) {
        if (Array.isArray(item.value) && tok.index >= 0 && tok.index < item.value.length) {
          next.push({ value: item.value[tok.index] });
        }
      }
    } else {
      for (const item of current) {
        if (
          item.value !== null &&
          typeof item.value === 'object' &&
          !Array.isArray(item.value) &&
          Object.prototype.hasOwnProperty.call(item.value, tok.key)
        ) {
          next.push({ value: (item.value as Record<string, unknown>)[tok.key] });
        }
      }
    }
    current = next;
    if (current.length === 0) return { found: false, value: undefined };
  }

  return {
    found: true,
    value: hasWildcard ? current.map((c) => c.value) : current[0].value,
  };
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export async function queryArtifactContent(
  fullText: string,
  query: ArtifactQuery,
  signal?: AbortSignal
): Promise<ArtifactQueryResult> {
  const totalBytes = Buffer.byteLength(fullText, 'utf8');
  if (query.mode === 'regex' && totalBytes > MAX_REGEX_BYTES) {
    // Keep the normal response metadata without allocating an oversized line array.
    let totalLines = 1;
    for (let i = fullText.indexOf('\n'); i !== -1; i = fullText.indexOf('\n', i + 1)) totalLines++;
    return {
      mode: 'regex',
      content: '',
      totalBytes,
      totalLines,
      matchCount: 0,
      error: 'Regex query exceeds the 8 MiB artifact limit; use literal search or range instead.',
    };
  }
  const normalized = fullText.replace(/\r\n/g, '\n');
  const lines = normalized.split('\n');
  const totalLines = lines.length;

  if (query.mode === 'range') {
    if (query.startLine !== undefined || query.endLine !== undefined) {
      const startLine = clampInt(query.startLine, 1, 1, Math.max(1, totalLines));
      const endLine = clampInt(query.endLine, Math.min(totalLines, startLine + 199), startLine, totalLines);
      const numbered = lines
        .slice(startLine - 1, endLine)
        .map((ln, idx) => `${startLine + idx}: ${ln}`)
        .join('\n');
      const truncated = numbered.length > MAX_RANGE_CHARS;
      const content = truncated
        ? `${numbered.slice(0, MAX_RANGE_CHARS)}\n... [truncated at ${MAX_RANGE_CHARS} chars]`
        : numbered;
      return {
        mode: 'range',
        content,
        totalBytes,
        totalLines,
        startLine,
        endLine,
        truncated,
      };
    }

    const offset = clampInt(query.offset, 0, 0, fullText.length);
    const limit = clampInt(query.limit, MAX_RANGE_CHARS, 1, MAX_RANGE_CHARS);
    // Use Array.from-safe boundary adjustment to avoid splitting UTF-16 surrogate pairs
    let end = Math.min(fullText.length, offset + limit);
    if (end < fullText.length) {
      const code = fullText.charCodeAt(end - 1);
      if (code >= 0xd800 && code <= 0xdbff) {
        end = Math.max(offset + 1, end - 1);
      }
    }
    const content = fullText.slice(offset, end);
    const nextOffset = end < fullText.length ? end : null;
    return {
      mode: 'range',
      content,
      totalBytes,
      totalLines,
      offset,
      nextOffset,
      truncated: nextOffset !== null,
    };
  }

  if (query.mode === 'search') {
    const needle = (query.query ?? query.pattern ?? '');
    if (!needle) {
      return {
        mode: 'search',
        content: '',
        totalBytes,
        totalLines,
        matchCount: 0,
        error: 'search mode requires a non-empty "query" string.',
      };
    }
    const caseSensitive = Boolean(query.caseSensitive);
    const maxMatches = clampInt(query.maxMatches, 25, 1, MAX_MATCHES_CAP);
    const contextLines = clampInt(query.contextLines, 2, 0, 10);
    const cmpNeedle = caseSensitive ? needle : needle.toLowerCase();
    const matchIndices: number[] = [];

    for (let i = 0; i < lines.length && matchIndices.length < maxMatches; i++) {
      const hay = caseSensitive ? lines[i] : lines[i].toLowerCase();
      if (hay.includes(cmpNeedle)) {
        matchIndices.push(i);
      }
    }

    const { content, truncated } = collectContextHunks(lines, matchIndices, contextLines);
    return {
      mode: 'search',
      content,
      totalBytes,
      totalLines,
      matchCount: matchIndices.length,
      truncated: truncated || matchIndices.length >= maxMatches,
    };
  }

  if (query.mode === 'regex') {
    const pattern = query.pattern ?? query.query ?? '';
    if (!pattern) {
      return {
        mode: 'regex',
        content: '',
        totalBytes,
        totalLines,
        matchCount: 0,
        error: 'regex mode requires a non-empty "pattern".',
      };
    }
    const unsafeReason = isLikelyUnsafeRegex(pattern);
    if (unsafeReason) {
      return {
        mode: 'regex',
        content: '',
        totalBytes,
        totalLines,
        matchCount: 0,
        error: unsafeReason,
      };
    }
    const maxMatches = clampInt(query.maxMatches, 25, 1, MAX_MATCHES_CAP);
    const contextLines = clampInt(query.contextLines, 2, 0, 10);
    const scanLimit = Math.min(lines.length, MAX_REGEX_LINES);
    const result = await scanRegexLines({
      pattern,
      caseSensitive: Boolean(query.caseSensitive),
      lines: lines.slice(0, scanLimit),
      maxMatches,
    }, signal);
    if ('error' in result) {
      return { mode: 'regex', content: '', totalBytes, totalLines, matchCount: 0, error: result.error };
    }
    const { matchIndices } = result;

    const { content, truncated } = collectContextHunks(lines, matchIndices, contextLines);
    return {
      mode: 'regex',
      content,
      totalBytes,
      totalLines,
      matchCount: matchIndices.length,
      truncated: truncated || scanLimit < lines.length || matchIndices.length >= maxMatches,
    };
  }

  if (query.mode === 'json_path') {
    const rawPath = (query.jsonPath ?? query.query ?? '$').trim();
    const limit = clampInt(query.limit, DEFAULT_JSON_CHARS, 1, MAX_JSON_CHARS);
    let parsed: unknown;
    try {
      parsed = JSON.parse(fullText);
    } catch (err) {
      return {
        mode: 'json_path',
        content: '',
        totalBytes,
        totalLines,
        error: `Artifact is not valid JSON: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
    let tokens: PathToken[];
    try {
      tokens = parseJsonPath(rawPath);
    } catch (err) {
      return {
        mode: 'json_path',
        content: '',
        totalBytes,
        totalLines,
        error: err instanceof Error ? err.message : String(err),
      };
    }
    const res = evaluateJsonPath(parsed, tokens);
    if (!res.found) {
      return {
        mode: 'json_path',
        content: '',
        totalBytes,
        totalLines,
        error: `JSON path not found: ${rawPath}`,
      };
    }
    const formatted =
      typeof res.value === 'string' ? res.value : JSON.stringify(res.value, null, 2);
    const truncated = formatted.length > limit;
    return {
      mode: 'json_path',
      content: truncated
        ? `${formatted.slice(0, limit)}\n... [truncated at ${limit} chars]`
        : formatted,
      totalBytes,
      totalLines,
      matchCount: Array.isArray(res.value) ? res.value.length : 1,
      truncated,
    };
  }

  // symbol lookup
  const symbol = (query.symbol ?? query.query ?? '').trim();
  if (!symbol || !/^[A-Za-z_$][A-Za-z0-9_$]*$/.test(symbol)) {
    return {
      mode: 'symbol',
      content: '',
      totalBytes,
      totalLines,
      matchCount: 0,
      error: 'symbol mode requires a valid identifier name.',
    };
  }
  const sym = escapeRegExp(symbol);
  const patterns: RegExp[] = [
    new RegExp(`\\bfunction\\s+${sym}\\b`),
    new RegExp(`\\bclass\\s+${sym}\\b`),
    new RegExp(`\\bdef\\s+${sym}\\b`),
    new RegExp(`\\b(?:export\\s+)?(?:const|let|var)\\s+${sym}\\s*=`),
    new RegExp(`\\bfn\\s+${sym}\\b`),
    new RegExp(`\\bfunc\\s+(?:\\([^)]*\\)\\s*)?${sym}\\b`),
    new RegExp(`\\b(?:public|private|protected|static|async|\\s)+${sym}\\s*\\([^)]*\\)\\s*(?::\\s*[^{]+)?\\{`),
    new RegExp(`^\\s*(?:async\\s+)?${sym}\\s*\\([^)]*\\)\\s*(?::\\s*[^{]+)?\\{`),
  ];

  const maxMatches = clampInt(query.maxMatches, 15, 1, 50);
  const contextLines = clampInt(query.contextLines, 6, 0, MAX_CONTEXT_LINES);
  const matchIndices: number[] = [];
  for (let i = 0; i < lines.length && matchIndices.length < maxMatches; i++) {
    if (patterns.some((rx) => rx.test(lines[i]))) {
      matchIndices.push(i);
    }
  }
  const { content, truncated } = collectContextHunks(lines, matchIndices, contextLines);
  return {
    mode: 'symbol',
    content,
    totalBytes,
    totalLines,
    matchCount: matchIndices.length,
    truncated,
  };
}
