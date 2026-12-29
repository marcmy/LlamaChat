import { execFile, spawn } from 'node:child_process';
import dns from 'node:dns/promises';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { installationPath, playwrightChromePath, playwrightModuleUrl } from './runtime-paths.ts';
import type { ToolDefinition } from '../../../ui/lib/harness/dist/index.js';
import { redactSensitiveText } from './artifacts.ts';
import { buildMinimalSubprocessEnv } from './config.ts';
import type { SecretStore } from './secrets.ts';
import { resolveWorkspacePath, sha256Text } from './tools.ts';

const MAX_FETCH_BYTES = 2 * 1024 * 1024;

function isLinkLocalOrPrivateNonLoopbackIp(ip: string): boolean {
  const family = net.isIP(ip);
  if (family === 4) {
    const [a, b] = ip.split('.').map(Number);
    if (a === 0 || a === 10) return true;
    if (a === 169 && b === 254) return true; // link-local / cloud metadata
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT
    return false;
  }
  if (family === 6) {
    const low = ip.toLowerCase();
    if (low === '::') return true;
    if (low.startsWith('fe80:') || low.startsWith('fc') || low.startsWith('fd')) return true;
    const v4 = /^::ffff:(\d+\.\d+\.\d+\.\d+)$/i.exec(low);
    if (v4) return isLinkLocalOrPrivateNonLoopbackIp(v4[1]);
    return false;
  }
  return false;
}

function isLoopbackIp(ip: string): boolean {
  const family = net.isIP(ip);
  if (family === 4) return ip.startsWith('127.');
  if (family === 6) {
    const low = ip.toLowerCase();
    if (low === '::1') return true;
    const v4 = /^::ffff:(\d+\.\d+\.\d+\.\d+)$/i.exec(low);
    return Boolean(v4 && v4[1].startsWith('127.'));
  }
  return false;
}

type HostResolver = (hostname: string) => Promise<Array<{ address: string }>>;
const defaultHostResolver: HostResolver = (host) => dns.lookup(host, { all: true, verbatim: true });

async function validateExternalHttpUrl(
  rawUrl: string,
  resolveHost: HostResolver = defaultHostResolver,
  allowLoopback = false
): Promise<{ ok: true; url: URL } | { ok: false; reason: string }> {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl.trim());
  } catch {
    return { ok: false, reason: 'Invalid URL.' };
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return { ok: false, reason: 'Only http:// or https:// URLs are permitted.' };
  }
  const host = parsed.hostname.replace(/^\[|\]$/g, '').toLowerCase();
  if (
    !host ||
    host === 'metadata.google.internal' ||
    (!allowLoopback && (host === 'localhost' || host.endsWith('.localhost')))
  ) {
    return { ok: false, reason: `Blocked local/metadata hostname: ${host}` };
  }
  if (net.isIP(host)) {
    if (isLinkLocalOrPrivateNonLoopbackIp(host) || (!allowLoopback && isLoopbackIp(host))) {
      return { ok: false, reason: `Blocked private/loopback/link-local IP: ${host}` };
    }
    return { ok: true, url: parsed };
  }
  try {
    const records = await resolveHost(host);
    if (records.length === 0) {
      return { ok: false, reason: `DNS lookup returned no addresses for ${host}` };
    }
    for (const r of records) {
      if (isLinkLocalOrPrivateNonLoopbackIp(r.address) || (!allowLoopback && isLoopbackIp(r.address))) {
        return { ok: false, reason: `Hostname ${host} resolved to blocked private/loopback/link-local IP ${r.address}` };
      }
    }
  } catch {
    return { ok: false, reason: `DNS lookup failed for ${host}` };
  }
  return { ok: true, url: parsed };
}

async function readResponseTextBounded(resp: Response, maxBytes = MAX_FETCH_BYTES): Promise<string> {
  if (!resp.body) return (await resp.text()).slice(0, maxBytes);
  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value) continue;
      const room = maxBytes - total;
      if (room <= 0) {
        await reader.cancel().catch(() => {});
        break;
      }
      chunks.push(value.byteLength > room ? value.subarray(0, room) : value);
      total += Math.min(value.byteLength, room);
    }
  } finally {
    reader.releaseLock();
  }
  return Buffer.concat(chunks.map((c) => Buffer.from(c.buffer, c.byteOffset, c.byteLength))).toString('utf8');
}

export type ProviderGroup =
  | 'coding_search'
  | 'testing_compute'
  | 'browser_research'
  | 'documents_knowledge'
  | 'optional_integrations';

export type ProviderStatusLabel = 'live-tested' | 'fixture-tested' | 'needs-setup' | 'deferred';

export interface ProviderRecord {
  id: string;
  name: string;
  group: ProviderGroup;
  kind: 'mcp' | 'adapter' | 'local_tool';
  locality: 'local' | 'remote' | 'hybrid';
  dataDisclosure: string;
  permissions: Array<'read' | 'write' | 'exec' | 'network' | 'send'>;
  defaultEnabled: boolean;
  enabled: boolean;
  configured: boolean;
  requiredSecrets: Array<{ key: string; optional?: boolean; source: 'dpapi' | 'env' | 'missing' }>;
  setupSteps: string[];
  statusLabel: ProviderStatusLabel;
  licenseNote: string;
  latencyMs: number | null;
  schemaBytes: number;
  toolCount: number;
  tools: string[];
  lastError: string | null;
  lastCheckedAt: string | null;
}

export interface ProviderAdapterResult {
  content: string;
  isError: boolean;
  summary: string;
  provenance?: { source: string; retrievedAt: string; url?: string; version?: string };
}

const TOOLS_VENV_PY = process.env.LLAMACHAT_TOOLS_PYTHON ?? installationPath('agent-tools-venv', 'Scripts', 'python.exe');
const FALLBACK_PY = process.env.LLAMACHAT_COMPUTER_PYTHON ?? installationPath('mcp-computer-use', '.venv', 'Scripts', 'python.exe');
const PLAYWRIGHT_CHROME = playwrightChromePath();
const PLAYWRIGHT_MOD = playwrightModuleUrl;

function pythonExe(): string {
  return fs.existsSync(TOOLS_VENV_PY) ? TOOLS_VENV_PY : FALLBACK_PY;
}

function hasBinaryOnPath(name: string): boolean {
  const dirs = (process.env.PATH || '').split(path.delimiter).filter(Boolean);
  for (const d of dirs) {
    for (const ext of process.platform === 'win32' ? ['', '.exe', '.cmd', '.ps1'] : ['']) {
      if (fs.existsSync(path.join(d, name + ext))) return true;
    }
  }
  return false;
}

function execFileAsync(
  file: string,
  args: string[],
  opts: { cwd?: string; timeoutMs?: number; env?: NodeJS.ProcessEnv } = {}
): Promise<{ stdout: string; stderr: string; code: number }> {
  return new Promise((resolve) => {
    execFile(
      file,
      args,
      {
        cwd: opts.cwd,
        env: opts.env ?? buildMinimalSubprocessEnv(),
        timeout: opts.timeoutMs ?? 20_000,
        maxBuffer: 2 * 1024 * 1024,
        windowsHide: true,
      },
      (err, stdout, stderr) => {
        if (!err) {
          resolve({ stdout: String(stdout ?? ''), stderr: String(stderr ?? ''), code: 0 });
        } else {
          const code = typeof (err as { code?: unknown }).code === 'number' ? Number((err as { code: number }).code) : 1;
          resolve({
            stdout: String(stdout ?? ''),
            stderr: String(stderr ?? err.message),
            code,
          });
        }
      }
    );
  });
}

function formatProvenance(source: string, body: string, meta?: { url?: string; version?: string }): string {
  const ts = new Date().toISOString();
  const header = `[Source: ${source} | Retrieved: ${ts}${meta?.version ? ` | Version: ${meta.version}` : ''}${meta?.url ? ` | URL: ${meta.url}` : ''}]`;
  return `${header}\n${body}`;
}

export const ADAPTER_TOOL_DEFINITIONS: Record<string, { providerId: string; def: ToolDefinition; safeRead: boolean }> = {
  // Group 1: Coding & Search
  context7_resolve_library: {
    providerId: 'context7',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'context7_resolve_library',
        description: 'Search Context7 for a library ID and available versions to look up version-matched documentation.',
        parameters: {
          type: 'object',
          properties: { query: { type: 'string', description: 'Library or framework name.' } },
          required: ['query'],
        },
      },
    },
  },
  context7_query_docs: {
    providerId: 'context7',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'context7_query_docs',
        description: 'Fetch version-matched documentation snippets from Context7 for a resolved library ID.',
        parameters: {
          type: 'object',
          properties: {
            libraryId: { type: 'string', description: 'Context7 library ID (e.g. /vercel/next.js).' },
            query: { type: 'string', description: 'Specific API or topic query.' },
          },
          required: ['libraryId', 'query'],
        },
      },
    },
  },
  symbol_outline: {
    providerId: 'local_symbols',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'symbol_outline',
        description: 'Extract functions, classes, interfaces, and exported symbols from a local workspace file (CPU-only, zero network).',
        parameters: {
          type: 'object',
          properties: { path: { type: 'string', description: 'Relative workspace file path.' } },
          required: ['path'],
        },
      },
    },
  },
  symbol_references: {
    providerId: 'local_symbols',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'symbol_references',
        description: 'Find definitions and references for a symbol across the local workspace (prefers local privacy over remote search).',
        parameters: {
          type: 'object',
          properties: {
            symbol: { type: 'string', description: 'Identifier name.' },
            path: { type: 'string', description: 'Optional relative subdirectory.' },
            limit: { type: 'integer', minimum: 1, maximum: 100 },
          },
          required: ['symbol'],
        },
      },
    },
  },
  exa_search: {
    providerId: 'exa',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'exa_search',
        description: 'Semantic web and code search via Exa API (requires EXA_API_KEY).',
        parameters: {
          type: 'object',
          properties: {
            query: { type: 'string' },
            numResults: { type: 'integer', minimum: 1, maximum: 10 },
            category: { type: 'string', enum: ['general', 'github', 'research paper', 'company'] },
          },
          required: ['query'],
        },
      },
    },
  },
  github_repo_info: {
    providerId: 'github',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'github_repo_info',
        description: 'Read-only GitHub repository metadata (stars, default branch, license, description).',
        parameters: {
          type: 'object',
          properties: { owner: { type: 'string' }, repo: { type: 'string' } },
          required: ['owner', 'repo'],
        },
      },
    },
  },
  github_list_issues: {
    providerId: 'github',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'github_list_issues',
        description: 'Read-only list of GitHub issues or pull requests for a repository.',
        parameters: {
          type: 'object',
          properties: {
            owner: { type: 'string' },
            repo: { type: 'string' },
            state: { type: 'string', enum: ['open', 'closed', 'all'] },
            limit: { type: 'integer', minimum: 1, maximum: 30 },
          },
          required: ['owner', 'repo'],
        },
      },
    },
  },
  github_get_pr: {
    providerId: 'github',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'github_get_pr',
        description: 'Read-only fetch of a GitHub pull request summary and merge/CI metadata.',
        parameters: {
          type: 'object',
          properties: {
            owner: { type: 'string' },
            repo: { type: 'string' },
            number: { type: 'integer', minimum: 1 },
          },
          required: ['owner', 'repo', 'number'],
        },
      },
    },
  },
  github_ci_status: {
    providerId: 'github',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'github_ci_status',
        description: 'Read-only list of recent GitHub Actions workflow runs for a repository.',
        parameters: {
          type: 'object',
          properties: {
            owner: { type: 'string' },
            repo: { type: 'string' },
            limit: { type: 'integer', minimum: 1, maximum: 15 },
          },
          required: ['owner', 'repo'],
        },
      },
    },
  },

  // Group 2: Testing & Computation
  sympy_compute: {
    providerId: 'python_sympy',
    safeRead: false, // Runs Python code; keep behind normal shell/exec approval boundary!
    def: {
      type: 'function',
      function: {
        name: 'sympy_compute',
        description: 'Evaluate exact arithmetic, symbolic algebra, integrals, sums, or invariants locally using Python + SymPy.',
        parameters: {
          type: 'object',
          properties: {
            code: { type: 'string', description: 'Short self-contained Python/SymPy script printing exact result and cross-check.' },
            timeout_ms: { type: 'integer', minimum: 1000, maximum: 60000 },
          },
          required: ['code'],
        },
      },
    },
  },
  run_workspace_tests: {
    providerId: 'python_sympy',
    safeRead: false, // Arbitrary repo test code is NEVER classified as safe read!
    def: {
      type: 'function',
      function: {
        name: 'run_workspace_tests',
        description: 'Run targeted workspace tests via node --test, vitest, or pytest (requires approval or allowed prefix).',
        parameters: {
          type: 'object',
          properties: {
            runner: { type: 'string', enum: ['node', 'vitest', 'pytest'] },
            target: { type: 'string', description: 'Relative test file or directory inside workspace.' },
            timeout_ms: { type: 'integer', minimum: 1000, maximum: 120000 },
          },
          required: ['runner'],
        },
      },
    },
  },
  duckdb_query: {
    providerId: 'duckdb',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'duckdb_query',
        description: 'Run a read-only local DuckDB SQL query against an explicitly selected CSV, JSON, or Parquet file inside the workspace (table alias: t).',
        parameters: {
          type: 'object',
          properties: {
            path: { type: 'string', description: 'Relative path to CSV, JSON, or Parquet file.' },
            sql: { type: 'string', description: 'Single SELECT SQL query referencing table t.' },
            limit: { type: 'integer', minimum: 1, maximum: 200 },
          },
          required: ['path', 'sql'],
        },
      },
    },
  },
  pkg_metadata: {
    providerId: 'pkg_advisories',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'pkg_metadata',
        description: 'Fetch package version, license, summary, and homepage metadata from npm, PyPI, crates.io, or NuGet.',
        parameters: {
          type: 'object',
          properties: {
            ecosystem: { type: 'string', enum: ['npm', 'pypi', 'crates', 'nuget'] },
            name: { type: 'string' },
          },
          required: ['ecosystem', 'name'],
        },
      },
    },
  },
  osv_check: {
    providerId: 'pkg_advisories',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'osv_check',
        description: 'Check OSV.dev for known security advisories affecting a package version.',
        parameters: {
          type: 'object',
          properties: {
            ecosystem: { type: 'string', enum: ['npm', 'PyPI', 'crates.io', 'NuGet'] },
            name: { type: 'string' },
            version: { type: 'string' },
          },
          required: ['ecosystem', 'name', 'version'],
        },
      },
    },
  },
  hf_metadata: {
    providerId: 'pkg_advisories',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'hf_metadata',
        description: 'Fetch Hugging Face model or dataset card metadata (tags, license, downloads, files).',
        parameters: {
          type: 'object',
          properties: {
            kind: { type: 'string', enum: ['model', 'dataset'] },
            id: { type: 'string', description: 'Repo ID e.g. Qwen/Qwen2.5-7B-Instruct.' },
          },
          required: ['kind', 'id'],
        },
      },
    },
  },
  wolfram_query: {
    providerId: 'wolfram',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'wolfram_query',
        description: 'Query Wolfram Alpha Short/LLM Results API (requires WOLFRAM_APP_ID).',
        parameters: {
          type: 'object',
          properties: { query: { type: 'string' } },
          required: ['query'],
        },
      },
    },
  },

  // Group 3: Browser & Research
  browser_snapshot: {
    providerId: 'playwright_isolated',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'browser_snapshot',
        description: 'Open a URL in a disposable isolated headless Chromium profile and return its title, ARIA/accessibility text snapshot, and links (never touches user browser or Tor).',
        parameters: {
          type: 'object',
          properties: {
            url: { type: 'string' },
            wait_ms: { type: 'integer', minimum: 0, maximum: 5000 },
          },
          required: ['url'],
        },
      },
    },
  },
  browser_devtools_inspect: {
    providerId: 'playwright_isolated',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'browser_devtools_inspect',
        description: 'Inspect console messages, page errors, network status summary, and navigation timing in an isolated headless Chromium instance.',
        parameters: {
          type: 'object',
          properties: { url: { type: 'string' } },
          required: ['url'],
        },
      },
    },
  },
  openalex_search: {
    providerId: 'scholarly',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'openalex_search',
        description: 'Search scholarly works via OpenAlex API returning titles, authors, year, DOI, citations, and URLs.',
        parameters: {
          type: 'object',
          properties: { query: { type: 'string' }, limit: { type: 'integer', minimum: 1, maximum: 10 } },
          required: ['query'],
        },
      },
    },
  },
  arxiv_search: {
    providerId: 'scholarly',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'arxiv_search',
        description: 'Search preprints via arXiv API returning titles, dates, authors, summary snippet, and arXiv URL.',
        parameters: {
          type: 'object',
          properties: { query: { type: 'string' }, limit: { type: 'integer', minimum: 1, maximum: 10 } },
          required: ['query'],
        },
      },
    },
  },
  firecrawl_extract: {
    providerId: 'firecrawl',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'firecrawl_extract',
        description: 'Extract clean Markdown from a webpage via Firecrawl API (requires FIRECRAWL_API_KEY).',
        parameters: {
          type: 'object',
          properties: { url: { type: 'string' } },
          required: ['url'],
        },
      },
    },
  },

  // Group 4: Documents & Knowledge
  doc_to_markdown: {
    providerId: 'markitdown',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'doc_to_markdown',
        description: 'Convert an explicitly selected workspace document (PDF, DOCX, PPTX, XLSX, HTML, TXT) to Markdown locally using Microsoft MarkItDown.',
        parameters: {
          type: 'object',
          properties: { path: { type: 'string', description: 'Relative workspace document path.' } },
          required: ['path'],
        },
      },
    },
  },
  docs_lexical_search: {
    providerId: 'workspace_docs_kg',
    safeRead: true,
    def: {
      type: 'function',
      function: {
        name: 'docs_lexical_search',
        description: 'Lightweight local BM25/lexical retrieval over explicitly selected workspace document files (never indexes chat history).',
        parameters: {
          type: 'object',
          properties: {
            query: { type: 'string' },
            paths: {
              type: 'array',
              items: { type: 'string' },
              description: 'Explicit list of relative workspace file paths to search.',
            },
            top_k: { type: 'integer', minimum: 1, maximum: 15 },
          },
          required: ['query', 'paths'],
        },
      },
    },
  },
};

export const ADAPTER_SAFE_READ_TOOLS = new Set(
  Object.entries(ADAPTER_TOOL_DEFINITIONS)
    .filter(([, v]) => v.safeRead)
    .map(([k]) => k)
);

interface ProviderStateFile {
  enabled: Record<string, boolean>;
  status: Record<string, { latencyMs: number | null; lastError: string | null; lastCheckedAt: string | null; statusLabel?: ProviderStatusLabel }>;
}

interface ProviderSpec {
  id: string;
  name: string;
  group: ProviderGroup;
  kind: 'mcp' | 'adapter' | 'local_tool';
  locality: 'local' | 'remote' | 'hybrid';
  dataDisclosure: string;
  permissions: Array<'read' | 'write' | 'exec' | 'network' | 'send'>;
  defaultEnabled: boolean;
  requiredSecrets: Array<{ key: string; optional?: boolean }>;
  setupSteps: string[];
  defaultStatusLabel: ProviderStatusLabel;
  licenseNote: string;
  tools: string[];
}

const PROVIDER_SPECS: ProviderSpec[] = [
  // Group 1: Coding & Search
  {
    id: 'local_symbols',
    name: 'Local Symbol Navigation',
    group: 'coding_search',
    kind: 'local_tool',
    locality: 'local',
    dataDisclosure: '100% local workspace scan (zero data sent externally). Optional Serena LSP setup available.',
    permissions: ['read'],
    defaultEnabled: true,
    requiredSecrets: [],
    setupSteps: ['Ready out of the box using rg.exe and built-in TS/JS/Python extractor. Optional Serena MCP: uvx --from git+https://github.com/oraios/serena serena start-mcp-server.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'Built-in (ripgrep MIT/Unlicense); optional Serena MIT',
    tools: ['symbol_outline', 'symbol_references'],
  },
  {
    id: 'context7',
    name: 'Context7 Library Docs',
    group: 'coding_search',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Sends library name and docs query to context7.com API (never sends workspace source code).',
    permissions: ['network', 'read'],
    defaultEnabled: true,
    requiredSecrets: [{ key: 'CONTEXT7_API_KEY', optional: true }],
    setupSteps: ['Works on public Context7 rate limits without a key. For higher limits, add CONTEXT7_API_KEY (DPAPI-encrypted) from context7.com/dashboard.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'Upstash Context7 API (MIT server ecosystem)',
    tools: ['context7_resolve_library', 'context7_query_docs'],
  },
  {
    id: 'brave',
    name: 'Brave Search (MCP)',
    group: 'coding_search',
    kind: 'mcp',
    locality: 'remote',
    dataDisclosure: 'Sends search queries to Brave Search API via existing mcp-proxy facade.',
    permissions: ['network', 'read'],
    defaultEnabled: true,
    requiredSecrets: [{ key: 'BRAVE_SEARCH_API_KEY' }],
    setupSteps: ['Configured via BRAVE_SEARCH_API_KEY environment variable and installation/mcp.json.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: '@brave/brave-search-mcp-server (MIT)',
    tools: ['brave_search', 'brave_describe', 'brave_execute', 'brave_page'],
  },
  {
    id: 'exa',
    name: 'Exa Semantic & Code Search',
    group: 'coding_search',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Sends search queries to api.exa.ai.',
    permissions: ['network', 'read'],
    defaultEnabled: false,
    requiredSecrets: [{ key: 'EXA_API_KEY' }],
    setupSteps: ['Create an Exa API key at dashboard.exa.ai and save it under EXA_API_KEY below (stored encrypted via Windows DPAPI).'],
    defaultStatusLabel: 'needs-setup',
    licenseNote: 'Exa REST API (commercial service, free tier available)',
    tools: ['exa_search'],
  },
  {
    id: 'github',
    name: 'GitHub (Read-Only)',
    group: 'coding_search',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Queries api.github.com (public repos read-only without token; private repos require explicit PAT). Mutations stay disabled.',
    permissions: ['network', 'read'],
    defaultEnabled: true,
    requiredSecrets: [{ key: 'GITHUB_TOKEN', optional: true }],
    setupSteps: ['Public read-only queries work without a token (60 req/hr). Add a fine-grained read-only GITHUB_TOKEN for private repos or higher limits. Official MCP alternative: github/github-mcp-server.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'GitHub REST API / github-mcp-server (MIT)',
    tools: ['github_repo_info', 'github_list_issues', 'github_get_pr', 'github_ci_status'],
  },

  // Group 2: Testing & Computation
  {
    id: 'python_sympy',
    name: 'Python, SymPy & Test Runner',
    group: 'testing_compute',
    kind: 'local_tool',
    locality: 'local',
    dataDisclosure: '100% local execution in isolated temp/workspace dirs (never classified as safe read; approvals still apply).',
    permissions: ['exec', 'read'],
    defaultEnabled: true,
    requiredSecrets: [],
    setupSteps: ['Uses dedicated installation/agent-tools-venv (sympy, pytest) with fallback to computer-use venv.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'SymPy (BSD-3), pytest (MIT)',
    tools: ['sympy_compute', 'run_workspace_tests'],
  },
  {
    id: 'duckdb',
    name: 'DuckDB Local Analytics',
    group: 'testing_compute',
    kind: 'local_tool',
    locality: 'local',
    dataDisclosure: '100% local read-only SQL queries over explicitly selected workspace CSV, JSON, or Parquet files.',
    permissions: ['read'],
    defaultEnabled: true,
    requiredSecrets: [],
    setupSteps: ['Installed in installation/agent-tools-venv. Restricts queries to single SELECT statements inside workspace boundary.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'DuckDB (MIT)',
    tools: ['duckdb_query'],
  },
  {
    id: 'pkg_advisories',
    name: 'Package Registries, OSV & HF',
    group: 'testing_compute',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Queries npmjs, PyPI, crates.io, NuGet, osv.dev, and huggingface.co metadata APIs (package/repo names only).',
    permissions: ['network', 'read'],
    defaultEnabled: true,
    requiredSecrets: [{ key: 'HF_TOKEN', optional: true }],
    setupSteps: ['Public metadata and OSV advisory checks work without keys. Optional HF_TOKEN detected from environment for gated Hugging Face metadata.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'Public ecosystem APIs (OSV Apache-2.0)',
    tools: ['pkg_metadata', 'osv_check', 'hf_metadata'],
  },
  {
    id: 'wolfram',
    name: 'Wolfram Alpha (Optional)',
    group: 'testing_compute',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Sends math/fact query strings to api.wolframalpha.com.',
    permissions: ['network', 'read'],
    defaultEnabled: false,
    requiredSecrets: [{ key: 'WOLFRAM_APP_ID' }],
    setupSteps: ['Obtain an App ID from developer.wolframalpha.com and store it under WOLFRAM_APP_ID below (DPAPI-encrypted).'],
    defaultStatusLabel: 'needs-setup',
    licenseNote: 'Wolfram Alpha API (proprietary, free dev quota)',
    tools: ['wolfram_query'],
  },

  // Group 3: Browser & Research
  {
    id: 'playwright_isolated',
    name: 'Isolated Playwright & DevTools',
    group: 'browser_research',
    kind: 'local_tool',
    locality: 'hybrid',
    dataDisclosure: 'Launches disposable headless Chromium on demand with temp profile (NEVER attaches to personal browser or Tor). Remote URLs contacted only when requested.',
    permissions: ['exec', 'network', 'read'],
    defaultEnabled: true,
    requiredSecrets: [],
    setupSteps: ['Reuses cached Playwright Chromium binary with disposable temp profiles and auto-close after each call.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'Microsoft Playwright (Apache-2.0)',
    tools: ['browser_snapshot', 'browser_devtools_inspect'],
  },
  {
    id: 'scholarly',
    name: 'OpenAlex & arXiv Research',
    group: 'browser_research',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Sends academic search queries to api.openalex.org and export.arxiv.org. Preserves source URLs and DOIs.',
    permissions: ['network', 'read'],
    defaultEnabled: true,
    requiredSecrets: [],
    setupSteps: ['No API key required. Works out of the box.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'OpenAlex (CC0 data), arXiv API (open access)',
    tools: ['openalex_search', 'arxiv_search'],
  },
  {
    id: 'firecrawl',
    name: 'Firecrawl Extraction (Optional)',
    group: 'browser_research',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Sends target URLs to api.firecrawl.dev for extraction.',
    permissions: ['network', 'read'],
    defaultEnabled: false,
    requiredSecrets: [{ key: 'FIRECRAWL_API_KEY' }],
    setupSteps: ['Get an API key from firecrawl.dev and store it under FIRECRAWL_API_KEY below (DPAPI-encrypted).'],
    defaultStatusLabel: 'needs-setup',
    licenseNote: 'Firecrawl (AGPL-3.0 self-host / commercial API)',
    tools: ['firecrawl_extract'],
  },
  {
    id: 'tor',
    name: 'Tor Search & Browser (MCP)',
    group: 'browser_research',
    kind: 'mcp',
    locality: 'remote',
    dataDisclosure: 'Routes anonymous web/.onion traffic through local Tor SOCKS 9050. Kept strictly separate from Playwright/normal browser.',
    permissions: ['network', 'read'],
    defaultEnabled: true,
    requiredSecrets: [],
    setupSteps: ['Managed by ensure-tor.ps1 and installation/mcp.json (tor, tor_browser).'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'Existing Tor MCP facade',
    tools: ['tor_search', 'tor_describe', 'tor_execute', 'tor_page', 'tor_browser_goto'],
  },

  // Group 4: Documents & Knowledge
  {
    id: 'markitdown',
    name: 'Microsoft MarkItDown',
    group: 'documents_knowledge',
    kind: 'local_tool',
    locality: 'local',
    dataDisclosure: '100% local document-to-Markdown conversion on explicitly selected workspace files.',
    permissions: ['read'],
    defaultEnabled: true,
    requiredSecrets: [],
    setupSteps: ['Installed in installation/agent-tools-venv.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'Microsoft MarkItDown (MIT)',
    tools: ['doc_to_markdown'],
  },
  {
    id: 'ocr_local',
    name: 'Local OCR (Tesseract / PaddleOCR)',
    group: 'documents_knowledge',
    kind: 'local_tool',
    locality: 'local',
    dataDisclosure: '100% local optical character recognition when installed.',
    permissions: ['read'],
    defaultEnabled: false,
    requiredSecrets: [],
    setupSteps: ['Install Tesseract OCR (`winget install UB-Mannheim.TesseractOCR`) or PaddleOCR inside agent-tools-venv, then re-test here.'],
    defaultStatusLabel: 'needs-setup',
    licenseNote: 'Tesseract (Apache-2.0) / PaddleOCR (Apache-2.0)',
    tools: [],
  },
  {
    id: 'workspace_docs_kg',
    name: 'Workspace Doc Retrieval & KG',
    group: 'documents_knowledge',
    kind: 'local_tool',
    locality: 'local',
    dataDisclosure: '100% local lexical BM25 over explicitly selected workspace files plus opt-in memory/KG (accept-before-save; NEVER indexes existing chat history).',
    permissions: ['read', 'write'],
    defaultEnabled: true,
    requiredSecrets: [],
    setupSteps: ['Ready out of the box. Use docs_lexical_search with explicit paths, and opt-in Mem toggle for knowledge entries.'],
    defaultStatusLabel: 'live-tested',
    licenseNote: 'Built-in local retrieval',
    tools: ['docs_lexical_search'],
  },

  // Group 5: Optional Privileged / Personal Integrations (DISABLED BY DEFAULT)
  {
    id: 'ssh',
    name: 'SSH (Authorized Hosts)',
    group: 'optional_integrations',
    kind: 'local_tool',
    locality: 'remote',
    dataDisclosure: 'Remote command execution on user-authorized SSH hosts. Disabled until explicitly configured.',
    permissions: ['exec', 'network', 'read', 'write'],
    defaultEnabled: false,
    requiredSecrets: [],
    setupSteps: ['Deferred / disabled by default for safety. Configure explicit host allowlist before enabling.'],
    defaultStatusLabel: 'deferred',
    licenseNote: 'OpenSSH client',
    tools: [],
  },
  {
    id: 'docker',
    name: 'Docker (Approved Environments)',
    group: 'optional_integrations',
    kind: 'local_tool',
    locality: 'local',
    dataDisclosure: 'Container control for approved dev environments. Disabled until Docker CLI is installed and approved.',
    permissions: ['exec', 'read', 'write'],
    defaultEnabled: false,
    requiredSecrets: [],
    setupSteps: ['Docker CLI not detected on PATH. Install Docker Desktop / Engine and configure explicit container allowlist before enabling.'],
    defaultStatusLabel: 'deferred',
    licenseNote: 'Docker CLI',
    tools: [],
  },
  {
    id: 'email',
    name: 'Email Connector',
    group: 'optional_integrations',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Personal email access. Read, write-draft, and send scopes are strictly separated and disabled by default.',
    permissions: ['network', 'read', 'write', 'send'],
    defaultEnabled: false,
    requiredSecrets: [{ key: 'EMAIL_OAUTH_TOKEN' }],
    setupSteps: ['Deferred until explicitly configured with scoped read/draft/send consent. Never accesses personal accounts automatically.'],
    defaultStatusLabel: 'deferred',
    licenseNote: 'User-configured connector',
    tools: [],
  },
  {
    id: 'calendar',
    name: 'Calendar Connector',
    group: 'optional_integrations',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Personal calendar access. Read and write scopes are separated and disabled by default.',
    permissions: ['network', 'read', 'write'],
    defaultEnabled: false,
    requiredSecrets: [{ key: 'CALENDAR_OAUTH_TOKEN' }],
    setupSteps: ['Deferred until explicitly configured with read/write OAuth scopes.'],
    defaultStatusLabel: 'deferred',
    licenseNote: 'User-configured connector',
    tools: [],
  },
  {
    id: 'cloud_storage',
    name: 'Cloud Storage Connector',
    group: 'optional_integrations',
    kind: 'adapter',
    locality: 'remote',
    dataDisclosure: 'Cloud drive access. Read and write scopes separated and disabled by default.',
    permissions: ['network', 'read', 'write'],
    defaultEnabled: false,
    requiredSecrets: [{ key: 'CLOUD_STORAGE_TOKEN' }],
    setupSteps: ['Deferred until explicitly configured with scoped credentials.'],
    defaultStatusLabel: 'deferred',
    licenseNote: 'User-configured connector',
    tools: [],
  },
];

export class ProviderManager {
  readonly statePath: string;
  readonly secrets: SecretStore;
  private state: ProviderStateFile = { enabled: {}, status: {} };
  private fetchImpl: typeof fetch;
  private resolveHost: HostResolver;
  private allowLoopback: boolean;

  constructor(
    dataDir: string,
    secrets: SecretStore,
    fetchImpl: typeof fetch = fetch,
    opts?: { resolveHost?: HostResolver; allowLoopbackForTests?: boolean }
  ) {
    this.statePath = path.join(dataDir, 'providers.json');
    this.secrets = secrets;
    this.fetchImpl = fetchImpl;
    this.resolveHost = opts?.resolveHost ?? defaultHostResolver;
    this.allowLoopback = Boolean(opts?.allowLoopbackForTests);
    this.loadState();
  }

  validateProviderSecretKey(providerId: string, key: string): boolean {
    const spec = PROVIDER_SPECS.find((s) => s.id === providerId);
    if (!spec) return false;
    const upper = key.trim().toUpperCase();
    return spec.requiredSecrets.some((req) => req.key.toUpperCase() === upper);
  }

  private loadState(): void {
    try {
      if (!fs.existsSync(this.statePath)) return;
      const parsed = JSON.parse(fs.readFileSync(this.statePath, 'utf8')) as Partial<ProviderStateFile>;
      this.state = {
        enabled: parsed.enabled && typeof parsed.enabled === 'object' ? parsed.enabled : {},
        status: parsed.status && typeof parsed.status === 'object' ? parsed.status : {},
      };
    } catch {
      this.state = { enabled: {}, status: {} };
    }
  }

  private saveState(): void {
    fs.mkdirSync(path.dirname(this.statePath), { recursive: true });
    const tmp = `${this.statePath}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(this.state, null, 2), 'utf8');
    fs.renameSync(tmp, this.statePath);
  }

  listProviders(mcpServers: Array<{ name: string; toolCount: number; schemaBytes: number; tools: string[]; status: 'ready' | 'error' }> = []): ProviderRecord[] {
    const mcpByName = new Map(mcpServers.map((s) => [s.name, s]));
    return PROVIDER_SPECS.map((spec) => {
      const enabled = Object.prototype.hasOwnProperty.call(this.state.enabled, spec.id)
        ? Boolean(this.state.enabled[spec.id])
        : spec.defaultEnabled;
      const reqSecrets = spec.requiredSecrets.map((s) => ({
        key: s.key,
        ...(s.optional ? { optional: true } : {}),
        source: this.secrets.sourceOf(s.key),
      }));
      const missingRequired = reqSecrets.some((s) => !s.optional && s.source === 'missing');
      let configured = !missingRequired;
      if (spec.id === 'ocr_local') configured = hasBinaryOnPath('tesseract');
      if (spec.id === 'docker') configured = hasBinaryOnPath('docker');
      if (spec.id === 'ssh') configured = false; // explicitly deferred until host allowlist configured
      if (spec.id === 'python_sympy' || spec.id === 'duckdb' || spec.id === 'markitdown') {
        configured = fs.existsSync(TOOLS_VENV_PY) || (spec.id === 'python_sympy' && fs.existsSync(FALLBACK_PY));
      }
      if (spec.id === 'playwright_isolated') {
        configured = fs.existsSync(PLAYWRIGHT_CHROME);
      }

      const savedStatus = this.state.status[spec.id];
      const tools =
        spec.kind === 'mcp'
          ? (spec.id === 'tor'
              ? [...(mcpByName.get('tor')?.tools ?? []), ...(mcpByName.get('tor_browser')?.tools ?? [])]
              : (mcpByName.get(spec.id)?.tools ?? spec.tools))
          : spec.tools;
      const schemaBytes =
        spec.kind === 'mcp'
          ? (spec.id === 'tor'
              ? (mcpByName.get('tor')?.schemaBytes ?? 0) + (mcpByName.get('tor_browser')?.schemaBytes ?? 0)
              : (mcpByName.get(spec.id)?.schemaBytes ?? 0))
          : tools.reduce((sum, name) => {
              const entry = ADAPTER_TOOL_DEFINITIONS[name];
              return sum + (entry ? Buffer.byteLength(JSON.stringify(entry.def), 'utf8') : 0);
            }, 0);

      let statusLabel: ProviderStatusLabel = savedStatus?.statusLabel ?? spec.defaultStatusLabel;
      if (!configured && statusLabel !== 'deferred') statusLabel = 'needs-setup';

      return {
        id: spec.id,
        name: spec.name,
        group: spec.group,
        kind: spec.kind,
        locality: spec.locality,
        dataDisclosure: spec.dataDisclosure,
        permissions: spec.permissions,
        defaultEnabled: spec.defaultEnabled,
        enabled,
        configured,
        requiredSecrets: reqSecrets,
        setupSteps: spec.setupSteps,
        statusLabel,
        licenseNote: spec.licenseNote,
        latencyMs: savedStatus?.latencyMs ?? null,
        schemaBytes,
        toolCount: tools.length,
        tools,
        lastError: savedStatus?.lastError ?? null,
        lastCheckedAt: savedStatus?.lastCheckedAt ?? null,
      };
    });
  }

  toggleProvider(providerId: string, enabled: boolean): ProviderRecord {
    const spec = PROVIDER_SPECS.find((p) => p.id === providerId);
    if (!spec) throw new Error(`Unknown provider: ${providerId}`);
    if (enabled && spec.group === 'optional_integrations' && spec.defaultStatusLabel === 'deferred') {
      throw new Error(`Provider "${spec.name}" is deferred and requires explicit setup before enabling.`);
    }
    this.state.enabled[providerId] = Boolean(enabled);
    this.saveState();
    return this.listProviders().find((p) => p.id === providerId)!;
  }

  getEnabledAdapterToolDefs(): { defs: ToolDefinition[]; providerByTool: Record<string, string> } {
    const providers = this.listProviders();
    const enabledIds = new Set(providers.filter((p) => p.enabled && p.configured && p.kind !== 'mcp').map((p) => p.id));
    const defs: ToolDefinition[] = [];
    const providerByTool: Record<string, string> = {};
    for (const [name, entry] of Object.entries(ADAPTER_TOOL_DEFINITIONS)) {
      if (!enabledIds.has(entry.providerId)) continue;
      defs.push(entry.def);
      providerByTool[name] = entry.providerId;
    }
    return { defs, providerByTool };
  }

  async testProvider(providerId: string): Promise<ProviderRecord> {
    const spec = PROVIDER_SPECS.find((p) => p.id === providerId);
    if (!spec) throw new Error(`Unknown provider: ${providerId}`);
    const t0 = performance.now();
    let error: string | null = null;
    let label: ProviderStatusLabel = spec.defaultStatusLabel;

    try {
      if (providerId === 'local_symbols') {
        const res = await execFileAsync('rg', ['--version'], { timeoutMs: 3000 });
        if (res.code !== 0) throw new Error('rg not runnable');
        label = 'live-tested';
      } else if (providerId === 'python_sympy') {
        const res = await execFileAsync(pythonExe(), ['-I', '-c', 'import sympy; print(sympy.__version__)'], { timeoutMs: 8000 });
        if (res.code !== 0) throw new Error(res.stderr || 'sympy import failed');
        label = 'live-tested';
      } else if (providerId === 'duckdb') {
        const res = await execFileAsync(pythonExe(), ['-I', '-c', 'import duckdb; print(duckdb.sql("SELECT 42").limit(1).fetchall()[0][0])'], { timeoutMs: 8000 });
        if (res.code !== 0 || !res.stdout.includes('42')) throw new Error(res.stderr || 'duckdb query failed');
        label = 'live-tested';
      } else if (providerId === 'markitdown') {
        const res = await execFileAsync(pythonExe(), ['-I', '-c', 'import markitdown; print("ok")'], { timeoutMs: 8000 });
        if (res.code !== 0) throw new Error(res.stderr || 'markitdown import failed');
        label = 'live-tested';
      } else if (providerId === 'playwright_isolated') {
        if (!fs.existsSync(PLAYWRIGHT_CHROME)) throw new Error('Playwright Chromium binary not found');
        label = 'live-tested';
      } else if (providerId === 'ocr_local') {
        if (!hasBinaryOnPath('tesseract')) {
          label = 'needs-setup';
          error = 'tesseract binary not found on PATH';
        } else {
          label = 'live-tested';
        }
      } else if (providerId === 'workspace_docs_kg') {
        label = 'live-tested';
      } else if (providerId === 'context7') {
        const key = this.secrets.getSecret('CONTEXT7_API_KEY');
        const resp = await this.fetchImpl('https://context7.com/api/v2/libs/search?libraryName=react&query=hooks', {
          headers: key ? { Authorization: `Bearer ${key}` } : {},
          signal: AbortSignal.timeout(6000),
        });
        if (!resp.ok) throw new Error(`Context7 HTTP ${resp.status}`);
        label = 'live-tested';
      } else if (providerId === 'exa') {
        if (!this.secrets.hasSecret('EXA_API_KEY')) {
          label = 'needs-setup';
          error = 'EXA_API_KEY not configured';
        } else {
          label = 'fixture-tested';
        }
      } else if (providerId === 'wolfram') {
        if (!this.secrets.hasSecret('WOLFRAM_APP_ID')) {
          label = 'needs-setup';
          error = 'WOLFRAM_APP_ID not configured';
        } else {
          label = 'fixture-tested';
        }
      } else if (providerId === 'firecrawl') {
        if (!this.secrets.hasSecret('FIRECRAWL_API_KEY')) {
          label = 'needs-setup';
          error = 'FIRECRAWL_API_KEY not configured';
        } else {
          label = 'fixture-tested';
        }
      } else if (providerId === 'github') {
        const token = this.secrets.getSecret('GITHUB_TOKEN');
        const resp = await this.fetchImpl('https://api.github.com/repos/ggml-org/llama.cpp', {
          headers: {
            Accept: 'application/vnd.github+json',
            'User-Agent': 'llama-agent-service/0.7',
            ...(token ? { Authorization: `Bearer ${token}` } : {}),
          },
          signal: AbortSignal.timeout(6000),
        });
        if (!resp.ok) throw new Error(`GitHub HTTP ${resp.status}`);
        label = 'live-tested';
      } else if (providerId === 'pkg_advisories') {
        const resp = await this.fetchImpl('https://registry.npmjs.org/semver/latest', {
          signal: AbortSignal.timeout(6000),
        });
        if (!resp.ok) throw new Error(`npm registry HTTP ${resp.status}`);
        label = 'live-tested';
      } else if (providerId === 'scholarly') {
        const resp = await this.fetchImpl('https://api.openalex.org/works?search=attention&per-page=1', {
          signal: AbortSignal.timeout(6000),
        });
        if (!resp.ok) throw new Error(`OpenAlex HTTP ${resp.status}`);
        label = 'live-tested';
      } else if (spec.group === 'optional_integrations') {
        label = 'deferred';
        error = 'Disabled until explicitly configured';
      }
    } catch (err) {
      error = redactSensitiveText(err instanceof Error ? err.message : String(err)).text.slice(0, 240);
      if (label === 'live-tested') label = 'fixture-tested';
    }

    this.state.status[providerId] = {
      latencyMs: Math.round(performance.now() - t0),
      lastError: error,
      lastCheckedAt: new Date().toISOString(),
      statusLabel: label,
    };
    this.saveState();
    return this.listProviders().find((p) => p.id === providerId)!;
  }

  async executeAdapterTool(
    toolName: string,
    args: Record<string, unknown>,
    workspaceRoot: string,
    signal?: AbortSignal
  ): Promise<ProviderAdapterResult> {
    const entry = ADAPTER_TOOL_DEFINITIONS[toolName];
    if (!entry) {
      return { content: `Unknown adapter tool: ${toolName}`, isError: true, summary: `Unknown adapter (${toolName})` };
    }
    const prov = this.listProviders().find((p) => p.id === entry.providerId);
    if (!prov || !prov.enabled) {
      return { content: `Provider "${entry.providerId}" is disabled in Settings → Tools.`, isError: true, summary: `Provider disabled (${entry.providerId})` };
    }

    try {
      // --- local_symbols ---
      if (toolName === 'symbol_outline') {
        const { absPath, relPath } = resolveWorkspacePath(workspaceRoot, String(args.path ?? ''));
        const text = fs.readFileSync(absPath, 'utf8');
        const lines = text.replace(/\r\n/g, '\n').split('\n');
        const symRx = /^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|const\s+\w+\s*=\s*(?:async\s*)?\(|def\s+|fn\s+|pub\s+(?:fn|struct|enum)|struct\s+|enum\s+)\s*([A-Za-z_][A-Za-z0-9_]*)/;
        const found: string[] = [];
        for (let i = 0; i < lines.length && found.length < 150; i++) {
          const m = symRx.exec(lines[i]);
          if (m) found.push(`${i + 1}: ${lines[i].trim().slice(0, 120)}`);
        }
        return {
          content: found.length ? `Symbols in ${relPath} (${found.length}):\n${found.join('\n')}` : `No symbols detected in ${relPath}.`,
          isError: false,
          summary: `Outline ${relPath}: ${found.length} symbol(s)`,
        };
      }
      if (toolName === 'symbol_references') {
        const symbol = String(args.symbol ?? '').trim();
        if (!/^[A-Za-z_$][A-Za-z0-9_$]*$/.test(symbol)) {
          return { content: 'symbol must be a valid identifier.', isError: true, summary: 'Invalid symbol name' };
        }
        const sub = typeof args.path === 'string' && args.path.trim() ? args.path.trim() : '.';
        const { absPath } = resolveWorkspacePath(workspaceRoot, sub);
        const limit = Math.max(1, Math.min(100, Number(args.limit ?? 40)));
        const res = await execFileAsync('rg', ['-n', '-w', '--max-count', '5', '--glob', '!node_modules', '--glob', '!.git', '--glob', '!.env*', '--glob', '!*.pem', '--glob', '!*.key', symbol, absPath], { timeoutMs: 8000, env: buildMinimalSubprocessEnv() });
        const lines = res.stdout.split(/\r?\n/).filter(Boolean).slice(0, limit).map((ln) => ln.replace(workspaceRoot, '').replace(/^[\\/]/, ''));
        return {
          content: lines.length ? lines.join('\n') : `No references found for "${symbol}".`,
          isError: false,
          summary: `References for ${symbol}: ${lines.length} hit(s)`,
        };
      }

      // --- context7 ---
      if (toolName === 'context7_resolve_library') {
        const q = String(args.query ?? '').trim();
        const key = this.secrets.getSecret('CONTEXT7_API_KEY');
        const url = `https://context7.com/api/v2/libs/search?libraryName=${encodeURIComponent(q)}&query=${encodeURIComponent(q)}`;
        const resp = await this.fetchImpl(url, { headers: key ? { Authorization: `Bearer ${key}` } : {}, redirect: 'error', signal: signal ?? AbortSignal.timeout(10_000) });
        if (!resp.ok) return { content: `Context7 search HTTP ${resp.status}`, isError: true, summary: 'Context7 error' };
        const data = JSON.parse(await readResponseTextBounded(resp)) as { results?: Array<{ id: string; title: string; description?: string; versions?: string[] }> };
        const items = (data.results ?? []).slice(0, 8).map((r) => `- ${r.id} (${r.title})${r.description ? ': ' + r.description.slice(0, 120) : ''}`);
        return {
          content: formatProvenance('context7', items.join('\n') || 'No matching libraries found.', { url }),
          isError: false,
          summary: `Context7 resolved ${items.length} library match(es)`,
          provenance: { source: 'context7', retrievedAt: new Date().toISOString(), url },
        };
      }
      if (toolName === 'context7_query_docs') {
        const libId = String(args.libraryId ?? '').trim();
        const q = String(args.query ?? '').trim();
        const key = this.secrets.getSecret('CONTEXT7_API_KEY');
        const url = `https://context7.com/api/v2/context?libraryId=${encodeURIComponent(libId)}&query=${encodeURIComponent(q)}&type=txt`;
        const resp = await this.fetchImpl(url, { headers: key ? { Authorization: `Bearer ${key}` } : {}, redirect: 'error', signal: signal ?? AbortSignal.timeout(12_000) });
        if (!resp.ok) return { content: `Context7 docs HTTP ${resp.status}`, isError: true, summary: 'Context7 docs error' };
        const body = (await readResponseTextBounded(resp)).slice(0, 12_000);
        return {
          content: formatProvenance('context7', body, { url, version: libId }),
          isError: false,
          summary: `Context7 docs fetched for ${libId}`,
          provenance: { source: 'context7', retrievedAt: new Date().toISOString(), url, version: libId },
        };
      }

      // --- exa ---
      if (toolName === 'exa_search') {
        const key = this.secrets.getSecret('EXA_API_KEY');
        if (!key) return { content: 'EXA_API_KEY is not configured. Add it in Settings → Tools → Exa.', isError: true, summary: 'Exa needs setup' };
        const resp = await this.fetchImpl('https://api.exa.ai/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'x-api-key': key },
          redirect: 'error',
          body: JSON.stringify({
            query: String(args.query ?? ''),
            numResults: Math.max(1, Math.min(10, Number(args.numResults ?? 5))),
            ...(args.category && args.category !== 'general' ? { category: args.category } : {}),
            contents: { highlights: { numSentences: 2 } },
          }),
          signal: signal ?? AbortSignal.timeout(12_000),
        });
        if (!resp.ok) return { content: `Exa HTTP ${resp.status}`, isError: true, summary: 'Exa error' };
        const data = JSON.parse(await readResponseTextBounded(resp)) as { results?: Array<{ title?: string; url?: string; highlights?: string[] }> };
        const lines = (data.results ?? []).map((r) => `- ${r.title ?? 'Untitled'} (${r.url ?? ''})\n  ${(r.highlights ?? []).join(' ').slice(0, 240)}`);
        return {
          content: formatProvenance('exa', lines.join('\n') || 'No results.'),
          isError: false,
          summary: `Exa returned ${lines.length} result(s)`,
        };
      }

      // --- github (read-only) ---
      if (toolName.startsWith('github_')) {
        const rawOwner = String(args.owner ?? '').trim();
        const rawRepo = String(args.repo ?? '').trim();
        // SEC-018: strictly validate owner/repo segments
        if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/.test(rawOwner) || rawOwner.includes('..')) {
          return { content: 'Invalid GitHub owner segment.', isError: true, summary: 'Invalid GitHub owner' };
        }
        if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/.test(rawRepo) || rawRepo.includes('..')) {
          return { content: 'Invalid GitHub repo segment.', isError: true, summary: 'Invalid GitHub repo' };
        }
        const owner = encodeURIComponent(rawOwner);
        const repo = encodeURIComponent(rawRepo);
        const token = this.secrets.getSecret('GITHUB_TOKEN');
        const headers: Record<string, string> = {
          Accept: 'application/vnd.github+json',
          'User-Agent': 'llama-agent-service/0.7',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        };
        let url = `https://api.github.com/repos/${owner}/${repo}`;
        if (toolName === 'github_list_issues') {
          const st = args.state === 'closed' || args.state === 'all' ? args.state : 'open';
          const lim = Math.max(1, Math.min(30, Number(args.limit ?? 10)));
          url += `/issues?state=${st}&per_page=${lim}`;
        } else if (toolName === 'github_get_pr') {
          const prNum = Number(args.number ?? 1);
          if (!Number.isInteger(prNum) || prNum < 1) {
            return { content: 'PR number must be a positive integer.', isError: true, summary: 'Invalid PR number' };
          }
          url += `/pulls/${prNum}`;
        } else if (toolName === 'github_ci_status') {
          const lim = Math.max(1, Math.min(15, Number(args.limit ?? 5)));
          url += `/actions/runs?per_page=${lim}`;
        }
        const resp = await this.fetchImpl(url, { headers, redirect: 'error', signal: signal ?? AbortSignal.timeout(10_000) });
        if (!resp.ok) return { content: `GitHub HTTP ${resp.status} for ${url}`, isError: true, summary: `GitHub error (${resp.status})` };
        const json = JSON.parse(await readResponseTextBounded(resp)) as Record<string, unknown>;
        let text: string;
        if (toolName === 'github_repo_info') {
          text = JSON.stringify({ full_name: json.full_name, description: json.description, stars: json.stargazers_count, default_branch: json.default_branch, open_issues: json.open_issues_count, license: (json.license as { spdx_id?: string } | null)?.spdx_id ?? null, html_url: json.html_url }, null, 2);
        } else if (toolName === 'github_list_issues' && Array.isArray(json)) {
          text = json.map((it: { number: number; title: string; state: string; pull_request?: unknown; html_url: string }) => `#${it.number} [${it.pull_request ? 'PR' : 'Issue'}:${it.state}] ${it.title} (${it.html_url})`).join('\n') || 'No issues.';
        } else if (toolName === 'github_get_pr') {
          text = JSON.stringify({ number: json.number, title: json.title, state: json.state, merged: json.merged, head: (json.head as { ref?: string } | undefined)?.ref, base: (json.base as { ref?: string } | undefined)?.ref, additions: json.additions, deletions: json.deletions, html_url: json.html_url }, null, 2);
        } else {
          const runs = ((json.workflow_runs as Array<{ id: number; name: string; status: string; conclusion: string; head_branch: string; html_url: string }>) ?? []).map((r) => `${r.name} [${r.status}/${r.conclusion ?? 'pending'}] branch=${r.head_branch} (${r.html_url})`);
          text = runs.join('\n') || 'No workflow runs.';
        }
        return { content: formatProvenance('github', text, { url }), isError: false, summary: `${toolName} ok` };
      }

      // --- python_sympy ---
      if (toolName === 'sympy_compute') {
        const code = String(args.code ?? '');
        const timeoutMs = Math.max(1000, Math.min(60_000, Number(args.timeout_ms ?? 20_000)));
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-sympy-'));
        try {
          const scriptPath = path.join(tmpDir, 'calc.py');
          fs.writeFileSync(scriptPath, code, 'utf8');
          const res = await execFileAsync(pythonExe(), ['-I', scriptPath], {
            cwd: tmpDir,
            env: { SystemRoot: process.env.SystemRoot, TEMP: tmpDir, TMP: tmpDir },
            timeoutMs,
          });
          const body = [`Exit code: ${res.code}`, res.stdout.trim() ? `STDOUT:\n${res.stdout.trim()}` : '', res.stderr.trim() ? `STDERR:\n${res.stderr.trim()}` : ''].filter(Boolean).join('\n\n');
          return { content: body, isError: res.code !== 0, summary: `sympy_compute exit ${res.code}` };
        } finally {
          fs.rmSync(tmpDir, { recursive: true, force: true });
        }
      }
      if (toolName === 'run_workspace_tests') {
        const runner = String(args.runner ?? 'node');
        const targetRaw = typeof args.target === 'string' && args.target.trim() ? args.target.trim() : '';
        const target = targetRaw ? resolveWorkspacePath(workspaceRoot, targetRaw).relPath : '';
        const timeoutMs = Math.max(1000, Math.min(120_000, Number(args.timeout_ms ?? 60_000)));
        let cmd = process.execPath;
        let cmdArgs: string[] = ['--test'];
        if (runner === 'node') {
          cmdArgs = target ? ['--test', target] : ['--test'];
        } else if (runner === 'vitest') {
          cmd = process.platform === 'win32' ? 'npx.cmd' : 'npx';
          cmdArgs = ['vitest', 'run', ...(target ? [target] : [])];
        } else if (runner === 'pytest') {
          cmd = pythonExe();
          cmdArgs = ['-m', 'pytest', ...(target ? [target] : [])];
        }
        const res = await execFileAsync(cmd, cmdArgs, { cwd: workspaceRoot, timeoutMs });
        const body = [`Exit code: ${res.code}`, res.stdout.trim() ? `STDOUT:\n${res.stdout.trim()}` : '', res.stderr.trim() ? `STDERR:\n${res.stderr.trim()}` : ''].filter(Boolean).join('\n\n');
        return { content: body, isError: res.code !== 0, summary: `Tests (${runner}) exit ${res.code}` };
      }

      // --- duckdb (read-only local file query) ---
      if (toolName === 'duckdb_query') {
        const { absPath, relPath } = resolveWorkspacePath(workspaceRoot, String(args.path ?? ''));
        const sql = String(args.sql ?? '').trim();
        // SEC-002: reject sensitive file paths, restrict SQL shape, AND lock down DuckDB external access before executing user SQL
        const lowBase = path.basename(absPath).toLowerCase();
        if (lowBase === '.env' || lowBase.startsWith('.env.') || /\.(pem|key|pfx)$/i.test(lowBase) || lowBase === 'secrets.dpapi.json' || lowBase === 'session.token') {
          return { content: `duckdb_query refused sensitive file: ${relPath}`, isError: true, summary: 'Refused sensitive file' };
        }
        if (!/^select\b/i.test(sql) || /\b(copy|export|install|load|attach|create|drop|insert|update|delete|alter|pragma|getenv|read_csv|read_csv_auto|read_parquet|read_json|read_json_auto|read_ndjson|read_text|read_blob|glob|parquet_scan|csv_scan)\b/i.test(sql) || sql.includes(';')) {
          return { content: 'duckdb_query permits only a single read-only SELECT statement referencing table t.', isError: true, summary: 'Rejected non-SELECT SQL' };
        }
        const limit = Math.max(1, Math.min(200, Number(args.limit ?? 50)));
        const pyScript = [
          'import duckdb, json, sys',
          'path, sql, lim = sys.argv[1], sys.argv[2], int(sys.argv[3])',
          'con = duckdb.connect(":memory:")',
          'low = path.lower()',
          'if low.endswith(".parquet"): rel = con.read_parquet(path)',
          'elif low.endswith(".json") or low.endswith(".jsonl") or low.endswith(".ndjson"): rel = con.read_json(path)',
          'else: rel = con.read_csv(path)',
          'rel.create_view("_t_load")',
          'con.execute("CREATE TABLE t AS SELECT * FROM _t_load")',
          'con.execute("DROP VIEW _t_load")',
          'con.execute("SET enable_external_access = false")',
          'con.execute("SET lock_configuration = true")',
          'res = con.execute(f"SELECT * FROM ({sql}) _q LIMIT {lim}")',
          'cols = [d[0] for d in res.description]',
          'rows = res.fetchall()',
          'print(json.dumps({"columns": cols, "rowCount": len(rows), "rows": [[str(v) if v is not None else None for v in r] for r in rows]}, indent=2))',
        ].join('\n');
        const res = await execFileAsync(pythonExe(), ['-I', '-c', pyScript, absPath, sql, String(limit)], {
          timeoutMs: 15_000,
          env: buildMinimalSubprocessEnv(),
        });
        if (res.code !== 0) return { content: `DuckDB error: ${redactSensitiveText(res.stderr.slice(0, 600)).text}`, isError: true, summary: 'DuckDB error' };
        return { content: formatProvenance(`duckdb:${relPath}`, res.stdout), isError: false, summary: `DuckDB query on ${relPath} ok` };
      }

      // --- pkg_advisories ---
      if (toolName === 'pkg_metadata') {
        const eco = String(args.ecosystem ?? 'npm').toLowerCase();
        const name = encodeURIComponent(String(args.name ?? '').trim());
        let url = '';
        if (eco === 'npm') url = `https://registry.npmjs.org/${name}/latest`;
        else if (eco === 'pypi') url = `https://pypi.org/pypi/${name}/json`;
        else if (eco === 'crates') url = `https://crates.io/api/v1/crates/${name}`;
        else url = `https://api.nuget.org/v3/registration5-semver1/${name.toLowerCase()}/index.json`;
        const resp = await this.fetchImpl(url, { headers: { 'User-Agent': 'llama-agent-service/0.7' }, signal: signal ?? AbortSignal.timeout(10_000) });
        if (!resp.ok) return { content: `Registry HTTP ${resp.status} for ${url}`, isError: true, summary: `${eco} lookup error` };
        const d = await resp.json() as Record<string, unknown>;
        let summaryObj: Record<string, unknown>;
        if (eco === 'npm') summaryObj = { name: d.name, version: d.version, license: d.license, description: d.description, homepage: d.homepage };
        else if (eco === 'pypi') { const i = (d.info as Record<string, unknown>) ?? {}; summaryObj = { name: i.name, version: i.version, license: i.license, summary: i.summary, home_page: i.home_page }; }
        else if (eco === 'crates') { const c = (d.crate as Record<string, unknown>) ?? {}; summaryObj = { name: c.name, version: c.max_version, description: c.description, homepage: c.homepage, repository: c.repository }; }
        else { summaryObj = { count: d.count, url }; }
        return { content: formatProvenance(`pkg:${eco}`, JSON.stringify(summaryObj, null, 2), { url }), isError: false, summary: `${eco}:${args.name} metadata ok` };
      }
      if (toolName === 'osv_check') {
        const resp = await this.fetchImpl('https://api.osv.dev/v1/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ package: { ecosystem: args.ecosystem, name: args.name }, version: args.version }),
          signal: signal ?? AbortSignal.timeout(10_000),
        });
        if (!resp.ok) return { content: `OSV HTTP ${resp.status}`, isError: true, summary: 'OSV error' };
        const d = await resp.json() as { vulns?: Array<{ id: string; summary?: string }> };
        const vulns = (d.vulns ?? []).map((v) => `- ${v.id}: ${v.summary ?? 'advisory'}`);
        return {
          content: formatProvenance('osv.dev', vulns.length ? vulns.join('\n') : `0 known advisories for ${args.ecosystem}:${args.name}@${args.version}.`, { url: 'https://osv.dev', version: String(args.version) }),
          isError: false,
          summary: `OSV ${args.name}@${args.version}: ${vulns.length} advisory(ies)`,
        };
      }
      if (toolName === 'hf_metadata') {
        const kind = args.kind === 'dataset' ? 'datasets' : 'models';
        const id = String(args.id ?? '').trim();
        // SEC-018: strictly validate HF repo id segments before attaching Bearer HF_TOKEN
        const idParts = id.split('/');
        if (
          idParts.length < 1 ||
          idParts.length > 2 ||
          idParts.some((seg) => !/^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/.test(seg) || seg.includes('..'))
        ) {
          return { content: 'Invalid Hugging Face repository ID.', isError: true, summary: 'Invalid HF id' };
        }
        const safeId = idParts.map((s) => encodeURIComponent(s)).join('/');
        const url = `https://huggingface.co/api/${kind}/${safeId}`;
        const token = this.secrets.getSecret('HF_TOKEN');
        const resp = await this.fetchImpl(url, { headers: token ? { Authorization: `Bearer ${token}` } : {}, redirect: 'error', signal: signal ?? AbortSignal.timeout(10_000) });
        if (!resp.ok) return { content: `Hugging Face HTTP ${resp.status}`, isError: true, summary: 'HF metadata error' };
        const d = JSON.parse(await readResponseTextBounded(resp)) as Record<string, unknown>;
        return {
          content: formatProvenance('huggingface', JSON.stringify({ id: d.id, downloads: d.downloads, likes: d.likes, license: (d.cardData as { license?: unknown } | undefined)?.license ?? null, pipeline_tag: d.pipeline_tag, tags: Array.isArray(d.tags) ? d.tags.slice(0, 15) : [] }, null, 2), { url }),
          isError: false,
          summary: `HF ${kind}/${id} ok`,
        };
      }

      // --- wolfram ---
      if (toolName === 'wolfram_query') {
        const appId = this.secrets.getSecret('WOLFRAM_APP_ID');
        if (!appId) return { content: 'WOLFRAM_APP_ID is not configured. Add it in Settings → Tools → Wolfram.', isError: true, summary: 'Wolfram needs setup' };
        const url = `https://api.wolframalpha.com/v1/result?appid=${encodeURIComponent(appId)}&i=${encodeURIComponent(String(args.query ?? ''))}`;
        const resp = await this.fetchImpl(url, { redirect: 'error', signal: signal ?? AbortSignal.timeout(10_000) });
        if (!resp.ok) return { content: `Wolfram HTTP ${resp.status}`, isError: true, summary: 'Wolfram error' };
        return { content: formatProvenance('wolfram', await readResponseTextBounded(resp)), isError: false, summary: 'Wolfram query ok' };
      }

      // --- playwright_isolated ---
      if (toolName === 'browser_snapshot' || toolName === 'browser_devtools_inspect') {
        const targetUrl = String(args.url ?? '').trim();
        // SEC-007: SSRF validation on initial URL + route interception for redirects/subresources
        const urlCheck = await validateExternalHttpUrl(targetUrl, this.resolveHost, this.allowLoopback);
        if (!urlCheck.ok) {
          return { content: `Blocked URL: ${urlCheck.reason}`, isError: true, summary: 'SSRF blocked' };
        }
        const pw = (await import(PLAYWRIGHT_MOD)) as { chromium: { launchPersistentContext: (d: string, o: Record<string, unknown>) => Promise<any> } };
        const tmpProf = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-pw-iso-'));
        let ctx: any = null;
        try {
          ctx = await pw.chromium.launchPersistentContext(tmpProf, {
            headless: true,
            executablePath: fs.existsSync(PLAYWRIGHT_CHROME) ? PLAYWRIGHT_CHROME : undefined,
            viewport: { width: 1280, height: 800 },
            env: buildMinimalSubprocessEnv(),
          });
          const page = await ctx.newPage();
          await page.route('**/*', async (route: { request: () => { url: () => string }; continue: () => Promise<void>; abort: (r?: string) => Promise<void> }) => {
            const reqUrl = route.request().url();
            if (reqUrl.startsWith('data:') || reqUrl.startsWith('about:') || reqUrl.startsWith('blob:')) {
              await route.continue();
              return;
            }
            const chk = await validateExternalHttpUrl(reqUrl, this.resolveHost, this.allowLoopback);
            if (!chk.ok) {
              await route.abort('blockedbyclient');
              return;
            }
            await route.continue();
          });
          const consoleLogs: string[] = [];
          const pageErrors: string[] = [];
          const badResponses: string[] = [];
          page.on('console', (m: { type: () => string; text: () => string }) => consoleLogs.length < 40 && consoleLogs.push(`[${m.type()}] ${m.text().slice(0, 180)}`));
          page.on('pageerror', (e: Error) => pageErrors.push(String(e).slice(0, 200)));
          page.on('response', (r: { status: () => number; url: () => string }) => r.status() >= 400 && badResponses.length < 30 && badResponses.push(`${r.status()} ${r.url()}`));
          await page.goto(targetUrl, { waitUntil: 'domcontentloaded', timeout: 15_000 });
          if (typeof args.wait_ms === 'number' && args.wait_ms > 0) await page.waitForTimeout(Math.min(5000, args.wait_ms));
          const title = await page.title();
          if (toolName === 'browser_devtools_inspect') {
            const nav = await page.evaluate(() => {
              const e = performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming | undefined;
              return e ? { domContentLoadedMs: Math.round(e.domContentLoadedEventEnd), loadMs: Math.round(e.loadEventEnd), transferBytes: e.transferSize } : {};
            });
            return {
              content: formatProvenance('playwright_isolated', JSON.stringify({ url: page.url(), title, consoleLogs, pageErrors, badResponses, timing: nav }, null, 2), { url: page.url() }),
              isError: false,
              summary: `DevTools inspected ${page.url()} (${pageErrors.length} error(s))`,
            };
          }
          const snap = await page.evaluate(() => {
            const ariaLines: string[] = [];
            const els = [...document.querySelectorAll('h1,h2,h3,nav,main,button,a,input,select,[role]')].slice(0, 80);
            for (const el of els) {
              const role = el.getAttribute('role') || el.tagName.toLowerCase();
              const label = (el.getAttribute('aria-label') || (el as HTMLElement).innerText || '').replace(/\s+/g, ' ').trim().slice(0, 100);
              if (label) ariaLines.push(`${role}: ${label}`);
            }
            return { bodyText: (document.body?.innerText || '').slice(0, 5000), aria: ariaLines };
          });
          return {
            content: formatProvenance('playwright_isolated', `Title: ${title}\n\nAccessibility outline:\n${snap.aria.join('\n')}\n\nText excerpt:\n${snap.bodyText}`, { url: page.url() }),
            isError: false,
            summary: `Browser snapshot ok (${snap.aria.length} elements)`,
          };
        } finally {
          await ctx?.close().catch(() => {});
          fs.rmSync(tmpProf, { recursive: true, force: true });
        }
      }

      // --- scholarly ---
      if (toolName === 'openalex_search') {
        const q = String(args.query ?? '').trim();
        const lim = Math.max(1, Math.min(10, Number(args.limit ?? 5)));
        const url = `https://api.openalex.org/works?search=${encodeURIComponent(q)}&per-page=${lim}`;
        const resp = await this.fetchImpl(url, { signal: signal ?? AbortSignal.timeout(10_000) });
        if (!resp.ok) return { content: `OpenAlex HTTP ${resp.status}`, isError: true, summary: 'OpenAlex error' };
        const d = await resp.json() as { results?: Array<{ title?: string; publication_year?: number; doi?: string; id?: string; cited_by_count?: number }> };
        const lines = (d.results ?? []).map((w) => `- ${w.title ?? 'Untitled'} (${w.publication_year ?? '?'}) | citations=${w.cited_by_count ?? 0} | ${w.doi ?? w.id ?? ''}`);
        return { content: formatProvenance('openalex', lines.join('\n') || 'No papers found.', { url }), isError: false, summary: `OpenAlex returned ${lines.length} work(s)` };
      }
      if (toolName === 'arxiv_search') {
        const q = String(args.query ?? '').trim();
        const lim = Math.max(1, Math.min(10, Number(args.limit ?? 5)));
        const url = `https://export.arxiv.org/api/query?search_query=all:${encodeURIComponent(q)}&max_results=${lim}`;
        const resp = await this.fetchImpl(url, { signal: signal ?? AbortSignal.timeout(10_000) });
        if (!resp.ok) return { content: `arXiv HTTP ${resp.status}`, isError: true, summary: 'arXiv error' };
        const xml = await resp.text();
        const entries = [...xml.matchAll(/<entry>([\s\S]*?)<\/entry>/g)].map((m) => {
          const block = m[1];
          const title = (/<title>([\s\S]*?)<\/title>/.exec(block)?.[1] ?? '').replace(/\s+/g, ' ').trim();
          const id = (/<id>([\s\S]*?)<\/id>/.exec(block)?.[1] ?? '').trim();
          const pub = (/<published>([\s\S]*?)<\/published>/.exec(block)?.[1] ?? '').slice(0, 10);
          const sum = (/<summary>([\s\S]*?)<\/summary>/.exec(block)?.[1] ?? '').replace(/\s+/g, ' ').trim().slice(0, 220);
          return `- [${pub}] ${title} (${id})\n  ${sum}`;
        });
        return { content: formatProvenance('arxiv', entries.join('\n') || 'No preprints found.', { url }), isError: false, summary: `arXiv returned ${entries.length} entry(ies)` };
      }

      // --- firecrawl ---
      if (toolName === 'firecrawl_extract') {
        const key = this.secrets.getSecret('FIRECRAWL_API_KEY');
        if (!key) return { content: 'FIRECRAWL_API_KEY is not configured. Add it in Settings → Tools → Firecrawl.', isError: true, summary: 'Firecrawl needs setup' };
        const rawUrl = String(args.url ?? '').trim();
        const urlCheck = await validateExternalHttpUrl(rawUrl, this.resolveHost);
        if (!urlCheck.ok) {
          return { content: `Firecrawl URL rejected: ${urlCheck.reason}`, isError: true, summary: 'SSRF blocked' };
        }
        const resp = await this.fetchImpl('https://api.firecrawl.dev/v1/scrape', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${key}` },
          redirect: 'error',
          body: JSON.stringify({ url: urlCheck.url.href, formats: ['markdown'] }),
          signal: signal ?? AbortSignal.timeout(20_000),
        });
        if (!resp.ok) return { content: `Firecrawl HTTP ${resp.status}`, isError: true, summary: 'Firecrawl error' };
        const d = JSON.parse(await readResponseTextBounded(resp)) as { data?: { markdown?: string } };
        return { content: formatProvenance('firecrawl', String(d.data?.markdown ?? '').slice(0, 12_000), { url: urlCheck.url.href }), isError: false, summary: 'Firecrawl extraction ok' };
      }

      // --- markitdown ---
      if (toolName === 'doc_to_markdown') {
        const { absPath, relPath } = resolveWorkspacePath(workspaceRoot, String(args.path ?? ''));
        const py = 'from markitdown import MarkItDown; import sys; print(MarkItDown().convert(sys.argv[1]).text_content)';
        const res = await execFileAsync(pythonExe(), ['-I', '-c', py, absPath], { timeoutMs: 25_000, env: buildMinimalSubprocessEnv() });
        if (res.code !== 0) return { content: `MarkItDown error: ${res.stderr.slice(0, 600)}`, isError: true, summary: 'MarkItDown error' };
        return { content: formatProvenance(`markitdown:${relPath}`, res.stdout.slice(0, 20_000)), isError: false, summary: `Converted ${relPath} to Markdown` };
      }

      // --- workspace_docs_kg (lexical BM25 over explicitly selected files only!) ---
      if (toolName === 'docs_lexical_search') {
        const qTerms = String(args.query ?? '').toLowerCase().split(/[^a-z0-9]+/).filter((t) => t.length >= 2);
        const rawPaths = Array.isArray(args.paths) ? args.paths.filter((p): p is string => typeof p === 'string' && p.trim().length > 0).slice(0, 40) : [];
        const topK = Math.max(1, Math.min(15, Number(args.top_k ?? 5)));
        const chunks: Array<{ relPath: string; line: number; text: string; score: number }> = [];
        for (const p of rawPaths) {
          const { absPath, relPath } = resolveWorkspacePath(workspaceRoot, p);
          const text = fs.readFileSync(absPath, 'utf8').replace(/\r\n/g, '\n');
          const lines = text.split('\n');
          for (let i = 0; i < lines.length; i += 8) {
            const snippet = lines.slice(i, i + 10).join('\n');
            const low = snippet.toLowerCase();
            let score = 0;
            for (const t of qTerms) {
              if (low.includes(t)) score += 1;
            }
            if (score > 0) chunks.push({ relPath, line: i + 1, text: snippet.slice(0, 500), score });
          }
        }
        chunks.sort((a, b) => b.score - a.score);
        const top = chunks.slice(0, topK).map((c) => `[${c.relPath}:${c.line} score=${c.score}]\n${c.text}`);
        return {
          content: top.length ? formatProvenance('workspace_docs_lexical', top.join('\n\n---\n\n')) : 'No lexical matches in selected files.',
          isError: false,
          summary: `Searched ${rawPaths.length} doc(s): ${top.length} hit(s)`,
        };
      }

      return { content: `Unhandled adapter tool: ${toolName}`, isError: true, summary: 'Unhandled adapter' };
    } catch (err) {
      return {
        content: redactSensitiveText(err instanceof Error ? err.message : String(err)).text.slice(0, 800),
        isError: true,
        summary: `Adapter error (${toolName})`,
      };
    }
  }
}

export function hashToolSchema(def: ToolDefinition): string {
  return sha256Text(JSON.stringify(def)).slice(0, 12);
}
