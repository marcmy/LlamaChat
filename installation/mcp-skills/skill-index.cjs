'use strict';
const fs = require('node:fs');
const path = require('node:path');

const ROOTS_PATH = path.join(__dirname, 'roots.json');
const CACHE_TTL_MS = 10_000;
const FRONTMATTER_READ_BYTES = 4096;
const MAX_COMPANION_FILES = 100;
const MAX_DESCRIPTION_SUMMARY_CHARS = 180;
const SKIP_DIRS = new Set(['node_modules', '.git', '.venv', '__pycache__', 'dist', 'build']);
const FEATURED_SOURCES = new Set(['local', 'rea', 'agents', 'gemini', 'claude', 'codex', 'plugin:superpowers']);

const cache = new Map();

function loadRoots(rootsPath) {
  try {
    const raw = fs.readFileSync(rootsPath, 'utf8');
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed.roots) ? parsed.roots : [];
  } catch (err) {
    process.stderr.write(`[mcp-skills] Failed to load roots.json: ${err.message}\n`);
    return [];
  }
}

function unquoteYaml(value) {
  const trimmed = value.trim();
  if (trimmed.length >= 2) {
    if ((trimmed.startsWith('"') && trimmed.endsWith('"')) || (trimmed.startsWith("'") && trimmed.endsWith("'"))) {
      return trimmed.slice(1, -1).replace(/\\"/g, '"').replace(/\\'/g, "'");
    }
  }
  return trimmed;
}

function readFrontmatterPrefix(filePath) {
  let fd;
  try {
    fd = fs.openSync(filePath, 'r');
    const buf = Buffer.allocUnsafe(FRONTMATTER_READ_BYTES);
    const bytesRead = fs.readSync(fd, buf, 0, FRONTMATTER_READ_BYTES, 0);
    return buf.subarray(0, bytesRead).toString('utf8');
  } finally {
    if (fd !== undefined) {
      try {
        fs.closeSync(fd);
      } catch {
        // ignore close failure
      }
    }
  }
}

function parseFrontmatter(text, fallbackName) {
  let content = text;
  if (content.charCodeAt(0) === 0xfeff) {
    content = content.slice(1);
  }
  const normalized = content.replace(/\r\n/g, '\n');
  if (!normalized.startsWith('---\n')) {
    return { name: fallbackName, description: '' };
  }
  const endIdx = normalized.indexOf('\n---', 4);
  if (endIdx === -1) {
    return { name: fallbackName, description: '' };
  }
  const block = normalized.slice(4, endIdx);
  const lines = block.split('\n');
  let name = '';
  let description = '';

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const match = /^([A-Za-z0-9_-]+):\s*(.*)$/.exec(line);
    if (!match) continue;
    const key = match[1];
    const rawVal = match[2];

    if (key !== 'name' && key !== 'description') continue;

    if (/^[>|][+-]?$/.test(rawVal.trim())) {
      const style = rawVal.trim()[0];
      const collected = [];
      for (let j = i + 1; j < lines.length; j++) {
        const nextLine = lines[j];
        if (nextLine.trim() === '') {
          collected.push('');
          continue;
        }
        if (/^[ \t]+/.test(nextLine)) {
          collected.push(nextLine.replace(/^[ \t]+/, ''));
          continue;
        }
        i = j - 1;
        break;
      }
      const joined = style === '>'
        ? collected.join(' ').replace(/\s+/g, ' ').trim()
        : collected.join('\n').trim();
      if (key === 'name') name = joined;
      else description = joined;
    } else {
      const val = unquoteYaml(rawVal);
      if (key === 'name') name = val;
      else description = val;
    }
  }

  return {
    name: (name || fallbackName || '').trim(),
    description: description.replace(/\s+/g, ' ').trim()
  };
}

function summarizeDescription(desc) {
  if (!desc) return '';
  if (desc.length <= MAX_DESCRIPTION_SUMMARY_CHARS) return desc;
  return desc.slice(0, MAX_DESCRIPTION_SUMMARY_CHARS - 1).trimEnd() + '…';
}

function walkSkillFiles(dirPath, out) {
  let entries;
  try {
    entries = fs.readdirSync(dirPath, { withFileTypes: true });
  } catch {
    return;
  }
  for (const entry of entries) {
    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name)) continue;
      walkSkillFiles(path.join(dirPath, entry.name), out);
    } else if (entry.isFile() && entry.name.toLowerCase() === 'skill.md') {
      out.push(path.join(dirPath, entry.name));
    }
  }
}

function deriveSource(rootCfg, skillFilePath) {
  if (rootCfg.mode !== 'plugins') {
    return { source: rootCfg.label, pluginShort: null };
  }
  const rel = path.relative(rootCfg.path, skillFilePath);
  const firstSegment = rel.split(path.sep)[0] || rootCfg.label;
  return { source: `plugin:${firstSegment}`, pluginShort: firstSegment };
}

function fallbackSkillName(skillFilePath, pluginShort) {
  const parent = path.basename(path.dirname(skillFilePath));
  if (parent.toLowerCase() === 'skills' && pluginShort) {
    return pluginShort;
  }
  return parent;
}


function directories(dir) {
  try {
    return fs.readdirSync(dir, { withFileTypes: true })
      .filter(e => e.isDirectory() && !e.name.startsWith('.') &&
        !/^(plugin-backup-|plugin-install-|backup-|tmp-)/i.test(e.name))
      .map(e => e.name).sort((a,b) => a.localeCompare(b));
  } catch { return []; }
}

// Installed caches are marketplace/plugin/version/skills, while synced
// Claude plugins are account/plugin/skills. Never scan marketplace
// repositories or temporary install/backup trees.
function collectSkillFiles(rootCfg) {
  if (!['versioned-plugins', 'synced-plugins'].includes(rootCfg.mode)) {
    const files = [];
    walkSkillFiles(rootCfg.path, files);
    return files.map(filePath => ({ filePath, ...deriveSource(rootCfg, filePath), isPlugin: rootCfg.mode === 'plugins' }));
  }
  const out = [];
  for (const collection of directories(rootCfg.path)) {
    const base = path.join(rootCfg.path, collection);
    for (const plugin of directories(base)) {
      const pluginDir = path.join(base, plugin);
      let installed = pluginDir;
      if (rootCfg.mode === 'versioned-plugins') {
        // Prefer a real in-cache latest pointer when present. Otherwise pick
        // the newest version by numeric-aware name. Ignore staging directories.
        let latest;
        try {
          const real = fs.realpathSync(path.join(pluginDir, 'latest'));
          const parent = fs.realpathSync(pluginDir);
          const rel = path.relative(parent, real);
          if (rel && !rel.startsWith('..') && !path.isAbsolute(rel) &&
              fs.existsSync(path.join(real, 'skills'))) latest = real;
        } catch {}
        const versions = directories(pluginDir)
          .filter(v => /^v?\d/i.test(v) && fs.existsSync(path.join(pluginDir, v, 'skills')))
          .sort((a,b) => b.localeCompare(a, undefined, { numeric: true }));
        if (latest) installed = latest;
        else if (versions.length) installed = path.join(pluginDir, versions[0]);
      }
      const skillRoot = path.join(installed, 'skills');
      if (!fs.existsSync(skillRoot)) continue;
      let pluginName = plugin;
      if (rootCfg.mode === 'synced-plugins') {
        try {
          const manifest = JSON.parse(fs.readFileSync(path.join(installed, '.claude-plugin', 'plugin.json'), 'utf8'));
          if (typeof manifest.name === 'string' && /^[a-z0-9_.-]+$/i.test(manifest.name)) pluginName = manifest.name;
        } catch {}
      }
      const pluginShort = rootCfg.mode === 'synced-plugins'
        ? rootCfg.label + '/' + pluginName
        : rootCfg.label + '/' + collection + '/' + pluginName;
      const files = [];
      walkSkillFiles(skillRoot, files);
      for (const filePath of files) out.push({filePath, source: 'plugin:' + pluginShort, pluginShort, isPlugin: true});
    }
  }
  return out;
}

function buildIndex(rootsPath = ROOTS_PATH) {
  rootsPath = path.resolve(rootsPath);
  const now = Date.now();
  const cached = cache.get(rootsPath);
  if (cached && now - cached.at < CACHE_TTL_MS) return cached.skills;

  const roots = loadRoots(rootsPath);
  const rawSkills = [];

  for (const rootCfg of roots) {
    if (!rootCfg || !rootCfg.path || !fs.existsSync(rootCfg.path)) continue;
    for (const { filePath, source, pluginShort, isPlugin } of collectSkillFiles(rootCfg)) {
      let prefix = '';
      try {
        prefix = readFrontmatterPrefix(filePath);
      } catch {
        continue;
      }
      const fallback = fallbackSkillName(filePath, pluginShort);
      const parsed = parseFrontmatter(prefix, fallback);
      if (!parsed.name) continue;

      let priority = typeof rootCfg.priority === 'number' ? rootCfg.priority : 50;
      const lowerPath = filePath.replace(/\\/g, '/').toLowerCase();
      if (lowerPath.includes('/packaging/')) {
        priority -= 20;
      }

      rawSkills.push({
        name: parsed.name,
        description: parsed.description,
        summary: summarizeDescription(parsed.description),
        source,
        pluginShort,
        featured: Boolean(rootCfg.featured) || FEATURED_SOURCES.has(source),
        priority,
        dir: path.dirname(filePath),
        filePath,
        isPlugin
      });
    }
  }

  // Sort highest priority first, then featured, then source/name for deterministic deduping
  rawSkills.sort((a, b) => {
    if (b.priority !== a.priority) return b.priority - a.priority;
    if (a.featured !== b.featured) return a.featured ? -1 : 1;
    if (a.source !== b.source) return a.source.localeCompare(b.source);
    return a.name.localeCompare(b.name);
  });

  // Deduplicate:
  // - Non-plugin roots dedupe globally by lowercased name (keeping highest-priority copy).
  // - Plugin roots dedupe within (source, name) so packaging duplicates lose to skills/ copies.
  // - Cross-root plugin skills that duplicate an already-selected non-plugin name are skipped if identical pluginShort isn't needed;
  //   distinct plugins sharing a name both remain reachable via "<pluginShort>/<name>".
  const deduped = [];
  const seenNonPluginName = new Set();
  const seenPluginSourceName = new Set();

  for (const s of rawSkills) {
    const nameKey = s.name.toLowerCase();
    if (!s.isPlugin) {
      if (seenNonPluginName.has(nameKey)) continue;
      seenNonPluginName.add(nameKey);
      deduped.push(s);
    } else {
      const pairKey = `${s.source.toLowerCase()}::${nameKey}`;
      if (seenPluginSourceName.has(pairKey)) continue;
      seenPluginSourceName.add(pairKey);
      deduped.push(s);
    }
  }

  // Assign unique IDs: primary copy gets id = name, secondary collisions get "<sourceShort>/<name>"
  const usedIds = new Set();
  const skills = [];
  for (const s of deduped) {
    const nameLower = s.name.toLowerCase();
    let id = s.name;
    if (usedIds.has(nameLower)) {
      const prefix = s.pluginShort || s.source;
      id = `${prefix}/${s.name}`;
      let suffix = 2;
      while (usedIds.has(id.toLowerCase())) {
        id = `${prefix}/${s.name}-${suffix}`;
        suffix++;
      }
    }
    usedIds.add(id.toLowerCase());
    skills.push({
      id,
      name: s.name,
      source: s.source,
      pluginShort: s.pluginShort,
      featured: s.featured,
      priority: s.priority,
      description: s.description,
      summary: s.summary,
      dir: s.dir,
      filePath: s.filePath
    });
  }

  cache.set(rootsPath, { at: now, skills });
  return skills;
}


module.exports = { buildIndex, FEATURED_SOURCES, MAX_COMPANION_FILES };
