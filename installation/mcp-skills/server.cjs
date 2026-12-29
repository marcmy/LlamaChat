'use strict';

const fs = require('node:fs');
const path = require('node:path');

const sdkBase = path.resolve(__dirname, '..', 'mcp-proxy', 'node_modules', '@modelcontextprotocol', 'sdk', 'dist', 'cjs');
const { Server } = require(path.join(sdkBase, 'server', 'index.js'));
const { StdioServerTransport } = require(path.join(sdkBase, 'server', 'stdio.js'));
const { ListToolsRequestSchema, CallToolRequestSchema } = require(path.join(sdkBase, 'types.js'));

const { buildIndex, FEATURED_SOURCES, MAX_COMPANION_FILES } = require('./skill-index.cjs');
const SKIP_DIRS = new Set(['node_modules', '.git', '.venv', '__pycache__', 'dist', 'build']);

function normalizeSourceCounts(skills) {
  const counts = new Map();
  for (const s of skills) {
    counts.set(s.source, (counts.get(s.source) || 0) + 1);
  }
  return Array.from(counts.entries())
    .map(([source, count]) => ({ source, count }))
    .sort((a, b) => {
      const af = FEATURED_SOURCES.has(a.source) ? 0 : 1;
      const bf = FEATURED_SOURCES.has(b.source) ? 0 : 1;
      if (af !== bf) return af - bf;
      return a.source.localeCompare(b.source);
    });
}

function matchesSourceFilter(skill, sourceFilter) {
  if (!sourceFilter) return true;
  const norm = sourceFilter.trim().toLowerCase();
  if (!norm) return true;
  return (
    skill.source.toLowerCase() === norm ||
    (skill.pluginShort && skill.pluginShort.toLowerCase() === norm) ||
    skill.source.toLowerCase() === `plugin:${norm}`
  );
}

function toCompactEntry(s) {
  return {
    id: s.id,
    name: s.name,
    source: s.source,
    description: s.summary
  };
}

function sortBrowseOrder(a, b) {
  if (a.featured !== b.featured) return a.featured ? -1 : 1;
  if (a.featured && b.featured && b.priority !== a.priority) return b.priority - a.priority;
  if (a.source !== b.source) return a.source.localeCompare(b.source);
  return a.name.localeCompare(b.name);
}

function searchSkills(query, sourceFilter, limit) {
  const all = buildIndex();
  const cappedLimit = Math.max(1, Math.min(50, Number.isFinite(limit) ? Math.floor(limit) : 20));
  const q = String(query || '').trim().toLowerCase();
  const pool = all.filter((s) => matchesSourceFilter(s, sourceFilter));

  let matched;
  if (!q || q === '*') {
    matched = [...pool].sort(sortBrowseOrder);
  } else {
    const words = q.match(/[a-z0-9]+/g) || [];
    const scored = [];
    for (const s of pool) {
      const idLower = s.id.toLowerCase();
      const nameLower = s.name.toLowerCase();
      const srcLower = s.source.toLowerCase();
      const descLower = s.description.toLowerCase();
      const nameWords = new Set(nameLower.split(/[-_./:\s]+/));

      let score = 0;
      if (idLower === q || nameLower === q) score += 1000;
      else if (nameLower.includes(q) || idLower.includes(q)) score += 120;
      else if (srcLower.includes(q)) score += 40;

      for (const w of words) {
        if (nameWords.has(w)) score += 30;
        else if (nameLower.includes(w)) score += 12;
        else if (srcLower.includes(w)) score += 6;
        else if (descLower.includes(w)) score += 2;
      }

      if (score > 0) {
        if (s.featured) score += 5;
        scored.push({ score, s });
      }
    }
    scored.sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      return sortBrowseOrder(a.s, b.s);
    });
    matched = scored.map((entry) => entry.s);
  }

  const sliced = matched.slice(0, cappedLimit).map(toCompactEntry);
  return {
    total: matched.length,
    showing: sliced.length,
    sources: normalizeSourceCounts(matched),
    skills: sliced
  };
}

function listSkills(sourceFilter, offset, limit) {
  const all = buildIndex();
  const safeOffset = Math.max(0, Number.isFinite(offset) ? Math.floor(offset) : 0);
  const cappedLimit = Math.max(1, Math.min(50, Number.isFinite(limit) ? Math.floor(limit) : 25));

  if (!sourceFilter || !String(sourceFilter).trim()) {
    const featured = all
      .filter((s) => s.featured)
      .sort(sortBrowseOrder)
      .slice(0, 20)
      .map(toCompactEntry);

    return {
      total_skills: all.length,
      featured,
      sources: normalizeSourceCounts(all),
      hint: 'Pass source (e.g. "rea" or "plugin:superpowers") to list skills in a category, or use skills_search.'
    };
  }

  const filtered = all.filter((s) => matchesSourceFilter(s, sourceFilter)).sort(sortBrowseOrder);
  const page = filtered.slice(safeOffset, safeOffset + cappedLimit).map(toCompactEntry);
  const result = {
    source: sourceFilter.trim(),
    total: filtered.length,
    offset: safeOffset,
    skills: page
  };
  if (safeOffset + cappedLimit < filtered.length) {
    result.next_offset = safeOffset + cappedLimit;
  }
  return result;
}

function resolveSkill(ref) {
  const all = buildIndex();
  const q = String(ref || '').trim().toLowerCase();
  if (!q) return { skill: null, suggestions: all.filter((s) => s.featured).slice(0, 5) };

  const byId = all.find((s) => s.id.toLowerCase() === q);
  if (byId) return { skill: byId, suggestions: [] };

  const byName = all.find((s) => s.name.toLowerCase() === q);
  if (byName) return { skill: byName, suggestions: [] };

  const bySourceName = all.find((s) => {
    const full = `${s.source}/${s.name}`.toLowerCase();
    const shortFull = s.pluginShort ? `${s.pluginShort}/${s.name}`.toLowerCase() : '';
    return full === q || (shortFull && shortFull === q);
  });
  if (bySourceName) return { skill: bySourceName, suggestions: [] };

  const fuzzy = searchSkills(q, '', 5).skills.map((s) => s.id);
  return { skill: null, suggestions: fuzzy };
}

function listCompanionFiles(skillDir, rootDir, relPrefix, out) {
  if (out.length >= MAX_COMPANION_FILES) return;
  let entries;
  try {
    entries = fs.readdirSync(skillDir, { withFileTypes: true });
  } catch {
    return;
  }
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (out.length >= MAX_COMPANION_FILES) break;
    const rel = relPrefix ? `${relPrefix}/${entry.name}` : entry.name;
    const full = path.join(skillDir, entry.name);
    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name)) continue;
      listCompanionFiles(full, rootDir, rel, out);
    } else if (entry.isFile()) {
      if (relPrefix === '' && entry.name.toLowerCase() === 'skill.md') continue;
      out.push(rel);
    }
  }
}

function readSkillSlice(rawText, offset, maxChars, defaultMax) {
  const safeOffset = Math.max(0, Number.isFinite(offset) ? Math.floor(offset) : 0);
  const safeMax = Math.max(500, Math.min(200_000, Number.isFinite(maxChars) ? Math.floor(maxChars) : defaultMax));
  const slice = rawText.slice(safeOffset, safeOffset + safeMax);
  const nextOffset = safeOffset + slice.length;
  const truncated = nextOffset < rawText.length;
  return { slice, truncated, nextOffset, totalChars: rawText.length, offset: safeOffset };
}

function handleReadSkill(args) {
  const { skill, suggestions } = resolveSkill(args.name);
  if (!skill) {
    const hint = suggestions.length ? ` Did you mean: ${suggestions.join(', ')}?` : '';
    return {
      isError: true,
      content: [{ type: 'text', text: `Skill not found: "${args.name}".${hint}` }]
    };
  }

  let body;
  try {
    body = fs.readFileSync(skill.filePath, 'utf8');
  } catch (err) {
    return {
      isError: true,
      content: [{ type: 'text', text: `Failed to read SKILL.md for "${skill.id}": ${err.message}` }]
    };
  }

  const companions = [];
  listCompanionFiles(skill.dir, skill.dir, '', companions);
  const { slice, truncated, nextOffset, totalChars, offset } = readSkillSlice(
    body,
    args.offset,
    args.max_chars,
    40_000
  );

  const lines = [
    `# Skill: ${skill.name}`,
    `ID: ${skill.id}`,
    `Source: ${skill.source}`,
    `Directory: ${skill.dir}`
  ];

  if (companions.length > 0) {
    lines.push('');
    lines.push(`## Companion files (${companions.length}${companions.length >= MAX_COMPANION_FILES ? '+' : ''})`);
    for (const rel of companions) {
      lines.push(`- ${rel}`);
    }
    lines.push(`Use skills_read_file(name="${skill.id}", path="<rel>") to read referenced files on demand.`);
  }

  lines.push('');
  lines.push('---');
  lines.push('');
  lines.push(slice);

  if (truncated) {
    lines.push('');
    lines.push(`[Truncated: showing chars ${offset}-${nextOffset} of ${totalChars}. Call skills_read(name="${skill.id}", offset=${nextOffset}) to continue.]`);
  }

  return { content: [{ type: 'text', text: lines.join('\n') }] };
}

function handleReadSkillFile(args) {
  const { skill, suggestions } = resolveSkill(args.name);
  if (!skill) {
    const hint = suggestions.length ? ` Did you mean: ${suggestions.join(', ')}?` : '';
    return {
      isError: true,
      content: [{ type: 'text', text: `Skill not found: "${args.name}".${hint}` }]
    };
  }

  const relPath = String(args.path || '');
  if (!relPath || relPath.includes('\0')) {
    return { isError: true, content: [{ type: 'text', text: 'Invalid file path.' }] };
  }
  if (path.isAbsolute(relPath) || /^[A-Za-z]:/.test(relPath) || relPath.startsWith('/') || relPath.startsWith('\\')) {
    return { isError: true, content: [{ type: 'text', text: 'Path must be relative to the skill directory.' }] };
  }

  let realRoot;
  let realTarget;
  try {
    realRoot = fs.realpathSync(skill.dir);
    const candidate = path.resolve(realRoot, relPath);
    realTarget = fs.realpathSync(candidate);
  } catch (err) {
    return { isError: true, content: [{ type: 'text', text: `File not found in skill "${skill.id}": ${relPath}` }] };
  }

  const rootCmp = process.platform === 'win32' ? realRoot.toLowerCase() : realRoot;
  const targetCmp = process.platform === 'win32' ? realTarget.toLowerCase() : realTarget;
  const prefix = rootCmp.endsWith(path.sep) ? rootCmp : rootCmp + path.sep;
  if (!targetCmp.startsWith(prefix)) {
    return { isError: true, content: [{ type: 'text', text: 'Access denied: path escapes the skill directory.' }] };
  }

  const normalizedRel = path.relative(realRoot, realTarget).replace(/\\/g, '/');
  // SK-001: block SKIP_DIRS segments and sensitive dotfiles/key files inside skill folders
  const relSegments = normalizedRel.split('/');
  const sensitiveNameRx = /^(?:\.env(?:\..+)?|credentials.*|secrets.*|id_rsa|id_ed25519|.*\.(?:pem|key|pfx|p12))$/i;
  if (
    relSegments.some((seg) => (typeof SKIP_DIRS !== 'undefined' && SKIP_DIRS.has(seg)) || seg.toLowerCase() === '.git' || seg.toLowerCase() === 'node_modules' || seg.toLowerCase() === '.venv') ||
    sensitiveNameRx.test(path.basename(normalizedRel))
  ) {
    return { isError: true, content: [{ type: 'text', text: `Access denied: sensitive or excluded path in skill: ${normalizedRel}` }] };
  }

  let stat;
  try {
    stat = fs.statSync(realTarget);
  } catch {
    return { isError: true, content: [{ type: 'text', text: `Cannot access file: ${relPath}` }] };
  }
  if (!stat.isFile()) {
    return { isError: true, content: [{ type: 'text', text: `Path is not a file: ${relPath}` }] };
  }
  // SK-002: cap file size before readFileSync to prevent OOM
  const MAX_SKILL_FILE_BYTES = 2 * 1024 * 1024;
  if (stat.size > MAX_SKILL_FILE_BYTES) {
    return { isError: true, content: [{ type: 'text', text: `Refusing to read oversized skill file (${stat.size} bytes > 2 MiB): ${relPath}` }] };
  }

  let rawBuf;
  try {
    rawBuf = fs.readFileSync(realTarget);
  } catch (err) {
    return { isError: true, content: [{ type: 'text', text: `Failed to read file: ${err.message}` }] };
  }

  const probe = rawBuf.subarray(0, Math.min(4096, rawBuf.length));
  if (probe.includes(0)) {
    return { isError: true, content: [{ type: 'text', text: `Refusing to read binary file: ${relPath}` }] };
  }

  const text = rawBuf.toString('utf8');
  const { slice, truncated, nextOffset, totalChars, offset } = readSkillSlice(
    text,
    args.offset,
    args.max_chars,
    24_000
  );

  const out = [`# ${skill.id} — ${normalizedRel}`, '', slice];
  if (truncated) {
    out.push('');
    out.push(`[Truncated: showing chars ${offset}-${nextOffset} of ${totalChars}. Call skills_read_file(name="${skill.id}", path="${normalizedRel}", offset=${nextOffset}) to continue.]`);
  }
  return { content: [{ type: 'text', text: out.join('\n') }] };
}

const TOOLS = [
  {
    name: 'search',
    description:
      'Search installed SKILL.md workflows (REA, local skills, and ~/.gemini/config/plugins including superpowers) by keyword or source. Returns compact matches only; call skills_read to load full instructions on demand.',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Keyword(s) to search, or "*" to browse featured skills first.' },
        source: { type: 'string', description: 'Optional source filter (e.g. "rea", "local", "plugin:superpowers").' },
        limit: { type: 'integer', minimum: 1, maximum: 50, description: 'Max results (default 20).' }
      },
      required: ['query'],
      additionalProperties: false
    }
  },
  {
    name: 'list',
    description:
      'Browse skill sources/categories or list skills within one source (e.g. "rea", "plugin:superpowers"). Omit source for a compact summary without bloating context.',
    inputSchema: {
      type: 'object',
      properties: {
        source: { type: 'string', description: 'Optional source tag to expand.' },
        offset: { type: 'integer', minimum: 0, description: 'Pagination offset (default 0).' },
        limit: { type: 'integer', minimum: 1, maximum: 50, description: 'Page size (default 25).' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'read',
    description:
      'Load a skill\'s full SKILL.md instructions on demand (e.g. "reverse-engineer-anything", "systematic-debugging", or an id from skills_search). Always read the relevant skill before specialized workflows.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Skill name or id.' },
        offset: { type: 'integer', minimum: 0, description: 'Optional character offset (default 0).' },
        max_chars: { type: 'integer', minimum: 500, maximum: 200000, description: 'Max chars to return (default 40000).' }
      },
      required: ['name'],
      additionalProperties: false
    }
  },
  {
    name: 'read_file',
    description:
      'Read a companion reference file inside a skill directory (e.g. "references/connection-and-recovery.md"). Strictly confined to that skill\'s folder.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Skill name or id.' },
        path: { type: 'string', description: 'Relative path inside the skill folder.' },
        offset: { type: 'integer', minimum: 0, description: 'Optional character offset (default 0).' },
        max_chars: { type: 'integer', minimum: 500, maximum: 200000, description: 'Max chars to return (default 24000).' }
      },
      required: ['name', 'path'],
      additionalProperties: false
    }
  }
];

const server = new Server({ name: 'mcp-skills', version: '1.0.0' }, { capabilities: { tools: {} } });

server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: TOOLS }));

server.setRequestHandler(CallToolRequestSchema, async (req) => {
  const { name, arguments: args = {} } = req.params;
  try {
    if (name === 'search') {
      return {
        content: [{ type: 'text', text: JSON.stringify(searchSkills(args.query, args.source, args.limit)) }]
      };
    }
    if (name === 'list') {
      return {
        content: [{ type: 'text', text: JSON.stringify(listSkills(args.source, args.offset, args.limit)) }]
      };
    }
    if (name === 'read') {
      return handleReadSkill(args);
    }
    if (name === 'read_file') {
      return handleReadSkillFile(args);
    }
    return { isError: true, content: [{ type: 'text', text: `Unknown tool: ${name}` }] };
  } catch (err) {
    return { isError: true, content: [{ type: 'text', text: err && err.message ? err.message : String(err) }] };
  }
});

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

main().catch((err) => {
  process.stderr.write(`[mcp-skills] Fatal error: ${err && err.stack ? err.stack : err}\n`);
  process.exit(1);
});
