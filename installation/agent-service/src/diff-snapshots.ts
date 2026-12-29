import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type { AgentDatabase } from './db.ts';
import type {
  DiffHunk,
  FileSnapshotRecord,
  RevertFileResult,
  RevertJournalEntry,
  RevertJournalRecord,
  RevertTurnResult,
} from './types.ts';

const MAX_LCS_CELLS = 2_000_000;

export function detectTextEncoding(buf: Buffer): { encoding: 'utf8' | 'utf8-bom'; text: string } {
  if (buf.length >= 3 && buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf) {
    return { encoding: 'utf8-bom', text: buf.subarray(3).toString('utf8') };
  }
  return { encoding: 'utf8', text: buf.toString('utf8') };
}

export function encodeText(text: string, encoding: 'utf8' | 'utf8-bom' = 'utf8'): Buffer {
  const body = Buffer.from(text, 'utf8');
  if (encoding === 'utf8-bom') {
    return Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), body]);
  }
  return body;
}

function splitLinesNormalized(text: string): string[] {
  if (text === '') return [];
  return text.replace(/\r\n/g, '\n').split('\n');
}

function sha256Buffer(buf: Buffer | null): string | null {
  if (!buf) return null;
  return crypto.createHash('sha256').update(buf).digest('hex');
}

type DiffOp =
  | { kind: 'equal'; aIdx: number; bIdx: number; line: string }
  | { kind: 'delete'; aIdx: number; line: string }
  | { kind: 'insert'; bIdx: number; line: string };

function computeDiffOps(aLines: string[], bLines: string[]): DiffOp[] {
  let prefix = 0;
  while (prefix < aLines.length && prefix < bLines.length && aLines[prefix] === bLines[prefix]) {
    prefix++;
  }
  let suffix = 0;
  while (
    suffix < aLines.length - prefix &&
    suffix < bLines.length - prefix &&
    aLines[aLines.length - 1 - suffix] === bLines[bLines.length - 1 - suffix]
  ) {
    suffix++;
  }

  const ops: DiffOp[] = [];
  for (let i = 0; i < prefix; i++) {
    ops.push({ kind: 'equal', aIdx: i, bIdx: i, line: aLines[i] });
  }

  const aMid = aLines.slice(prefix, aLines.length - suffix);
  const bMid = bLines.slice(prefix, bLines.length - suffix);
  const m = aMid.length;
  const n = bMid.length;

  if (m === 0 && n === 0) {
    // nothing changed
  } else if (m === 0) {
    for (let j = 0; j < n; j++) {
      ops.push({ kind: 'insert', bIdx: prefix + j, line: bMid[j] });
    }
  } else if (n === 0) {
    for (let i = 0; i < m; i++) {
      ops.push({ kind: 'delete', aIdx: prefix + i, line: aMid[i] });
    }
  } else if (m * n > MAX_LCS_CELLS) {
    // Large file fallback: emit single delete+insert middle block so memory stays bounded
    for (let i = 0; i < m; i++) {
      ops.push({ kind: 'delete', aIdx: prefix + i, line: aMid[i] });
    }
    for (let j = 0; j < n; j++) {
      ops.push({ kind: 'insert', bIdx: prefix + j, line: bMid[j] });
    }
  } else {
    const stride = n + 1;
    const dp = new Int32Array((m + 1) * stride);
    for (let i = m - 1; i >= 0; i--) {
      const row = i * stride;
      const nextRow = (i + 1) * stride;
      for (let j = n - 1; j >= 0; j--) {
        if (aMid[i] === bMid[j]) {
          dp[row + j] = dp[nextRow + j + 1] + 1;
        } else {
          const down = dp[nextRow + j];
          const right = dp[row + j + 1];
          dp[row + j] = down >= right ? down : right;
        }
      }
    }

    let i = 0;
    let j = 0;
    while (i < m && j < n) {
      if (aMid[i] === bMid[j]) {
        ops.push({ kind: 'equal', aIdx: prefix + i, bIdx: prefix + j, line: aMid[i] });
        i++;
        j++;
      } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
        ops.push({ kind: 'delete', aIdx: prefix + i, line: aMid[i] });
        i++;
      } else {
        ops.push({ kind: 'insert', bIdx: prefix + j, line: bMid[j] });
        j++;
      }
    }
    while (i < m) {
      ops.push({ kind: 'delete', aIdx: prefix + i, line: aMid[i] });
      i++;
    }
    while (j < n) {
      ops.push({ kind: 'insert', bIdx: prefix + j, line: bMid[j] });
      j++;
    }
  }

  const aTailStart = aLines.length - suffix;
  const bTailStart = bLines.length - suffix;
  for (let k = 0; k < suffix; k++) {
    ops.push({
      kind: 'equal',
      aIdx: aTailStart + k,
      bIdx: bTailStart + k,
      line: aLines[aTailStart + k],
    });
  }

  return ops;
}

interface HunkSpan {
  startOp: number;
  endOp: number; // inclusive
  firstChangeOp: number;
  lastChangeOp: number;
}

function groupHunkSpans(ops: DiffOp[], contextLines: number): HunkSpan[] {
  const changeIndices: number[] = [];
  for (let i = 0; i < ops.length; i++) {
    if (ops[i].kind !== 'equal') changeIndices.push(i);
  }
  if (changeIndices.length === 0) return [];

  const spans: HunkSpan[] = [];
  let idx = 0;
  while (idx < changeIndices.length) {
    const firstChange = changeIndices[idx];
    let lastChange = firstChange;
    while (
      idx + 1 < changeIndices.length &&
      changeIndices[idx + 1] - lastChange - 1 <= contextLines * 2
    ) {
      idx++;
      lastChange = changeIndices[idx];
    }
    spans.push({
      startOp: Math.max(0, firstChange - contextLines),
      endOp: Math.min(ops.length - 1, lastChange + contextLines),
      firstChangeOp: firstChange,
      lastChangeOp: lastChange,
    });
    idx++;
  }
  return spans;
}

function buildHunkFromSpan(ops: DiffOp[], span: HunkSpan, index: number): DiffHunk {
  let oldStart = 0;
  let newStart = 0;
  let oldLines = 0;
  let newLines = 0;
  const lines: string[] = [];

  for (let k = span.startOp; k <= span.endOp; k++) {
    const op = ops[k];
    if (op.kind === 'equal') {
      if (oldStart === 0) oldStart = op.aIdx + 1;
      if (newStart === 0) newStart = op.bIdx + 1;
      oldLines++;
      newLines++;
      lines.push(` ${op.line}`);
    } else if (op.kind === 'delete') {
      if (oldStart === 0) oldStart = op.aIdx + 1;
      oldLines++;
      lines.push(`-${op.line}`);
    } else {
      if (newStart === 0) newStart = op.bIdx + 1;
      newLines++;
      lines.push(`+${op.line}`);
    }
  }

  // Handle pure insertion at start/end of empty file
  if (oldStart === 0) {
    const prev = span.startOp > 0 ? ops[span.startOp - 1] : null;
    oldStart = prev && 'aIdx' in prev ? prev.aIdx + 1 : 1;
  }
  if (newStart === 0) {
    const prev = span.startOp > 0 ? ops[span.startOp - 1] : null;
    newStart = prev && 'bIdx' in prev ? prev.bIdx + 1 : 1;
  }

  const header = `@@ -${oldStart},${oldLines} +${newStart},${newLines} @@`;
  return { index, oldStart, oldLines, newStart, newLines, header, lines };
}

export function computeDiffHunks(beforeText: string, afterText: string, contextLines = 3): DiffHunk[] {
  const aLines = splitLinesNormalized(beforeText);
  const bLines = splitLinesNormalized(afterText);
  const ops = computeDiffOps(aLines, bLines);
  const spans = groupHunkSpans(ops, Math.max(0, contextLines));
  return spans.map((span, idx) => buildHunkFromSpan(ops, span, idx));
}

export function formatUnifiedDiff(relPath: string, hunks: DiffHunk[], maxChars = 8000): string {
  if (hunks.length === 0) {
    return `--- a/${relPath}\n+++ b/${relPath}\n(no changes)`;
  }
  const out: string[] = [`--- a/${relPath}`, `+++ b/${relPath}`];
  for (const h of hunks) {
    out.push(h.header);
    out.push(...h.lines);
  }
  const full = out.join('\n');
  return full.length > maxChars ? `${full.slice(0, maxChars)}\n... [diff truncated]` : full;
}

export function applySelectedHunks(
  beforeText: string,
  afterText: string,
  acceptedIndices: number[]
): { text: string; appliedHunks: number[]; rejectedHunks: number[] } {
  const useCrlf = beforeText.includes('\r\n');
  const eol = useCrlf ? '\r\n' : '\n';
  const aLines = splitLinesNormalized(beforeText);
  const bLines = splitLinesNormalized(afterText);
  const ops = computeDiffOps(aLines, bLines);
  const spans = groupHunkSpans(ops, 3);
  const acceptedSet = new Set(acceptedIndices);

  const opToHunk = new Map<number, number>();
  spans.forEach((span, hIdx) => {
    for (let k = span.firstChangeOp; k <= span.lastChangeOp; k++) {
      if (ops[k].kind !== 'equal') opToHunk.set(k, hIdx);
    }
  });

  const outLines: string[] = [];
  for (let k = 0; k < ops.length; k++) {
    const op = ops[k];
    if (op.kind === 'equal') {
      outLines.push(op.line);
      continue;
    }
    const hIdx = opToHunk.get(k) ?? -1;
    const isAccepted = acceptedSet.has(hIdx);
    if (op.kind === 'delete') {
      if (!isAccepted) outLines.push(op.line);
    } else if (isAccepted) {
      outLines.push(op.line);
    }
  }

  const appliedHunks: number[] = [];
  const rejectedHunks: number[] = [];
  for (let i = 0; i < spans.length; i++) {
    if (acceptedSet.has(i)) appliedHunks.push(i);
    else rejectedHunks.push(i);
  }

  return { text: outLines.join(eol), appliedHunks, rejectedHunks };
}

/**
 * Line-based 3-way merge comparing `base` (post-agent file state) against
 * `ours` (pre-agent revert target) and `theirs` (current disk state edited by user).
 */
export function threeWayMergeText(
  base: string,
  ours: string,
  theirs: string
): { merged: string; hasConflicts: boolean } {
  if (ours === theirs) return { merged: ours, hasConflicts: false };
  if (base === ours) return { merged: theirs, hasConflicts: false };
  if (base === theirs) return { merged: ours, hasConflicts: false };

  const baseLines = splitLinesNormalized(base);
  const oursLines = splitLinesNormalized(ours);
  const theirsLines = splitLinesNormalized(theirs);

  const editsFrom = (targetLines: string[]): Array<{ start: number; end: number; replacement: string[] }> => {
    const ops = computeDiffOps(baseLines, targetLines);
    const edits: Array<{ start: number; end: number; replacement: string[] }> = [];
    let k = 0;
    while (k < ops.length) {
      if (ops[k].kind === 'equal') {
        k++;
        continue;
      }
      let start = baseLines.length;
      let end = 0;
      const replacement: string[] = [];
      // Determine anchor base index
      const prevEqual = k > 0 ? ops[k - 1] : null;
      const anchor = prevEqual && prevEqual.kind === 'equal' ? prevEqual.aIdx + 1 : 0;
      start = anchor;
      end = anchor;
      while (k < ops.length && ops[k].kind !== 'equal') {
        const cur = ops[k];
        if (cur.kind === 'delete') {
          start = Math.min(start, cur.aIdx);
          end = Math.max(end, cur.aIdx + 1);
        } else {
          replacement.push(cur.line);
        }
        k++;
      }
      edits.push({ start, end, replacement });
    }
    return edits;
  };

  const oursEdits = editsFrom(oursLines);
  const theirsEdits = editsFrom(theirsLines);

  const out: string[] = [];
  let hasConflicts = false;
  let basePos = 0;
  let oi = 0;
  let ti = 0;

  while (oi < oursEdits.length || ti < theirsEdits.length) {
    const oe = oursEdits[oi];
    const te = theirsEdits[ti];

    if (oe && (!te || oe.end < te.start || (oe.end === te.start && oe.end !== oe.start && te.end !== te.start))) {
      out.push(...baseLines.slice(basePos, oe.start), ...oe.replacement);
      basePos = oe.end;
      oi++;
      continue;
    }
    if (te && (!oe || te.end < oe.start || (te.end === oe.start && te.end !== te.start && oe.end !== oe.start))) {
      out.push(...baseLines.slice(basePos, te.start), ...te.replacement);
      basePos = te.end;
      ti++;
      continue;
    }

    // Overlap or co-located insertion
    const start = Math.min(oe!.start, te!.start);
    const end = Math.max(oe!.end, te!.end);
    out.push(...baseLines.slice(basePos, start));

    const oursBlock = [
      ...baseLines.slice(start, oe!.start),
      ...oe!.replacement,
      ...baseLines.slice(oe!.end, end),
    ];
    const theirsBlock = [
      ...baseLines.slice(start, te!.start),
      ...te!.replacement,
      ...baseLines.slice(te!.end, end),
    ];

    if (oursBlock.join('\n') === theirsBlock.join('\n')) {
      out.push(...oursBlock);
    } else {
      hasConflicts = true;
      out.push('<<<<<<< Current on disk');
      out.push(...theirsBlock);
      out.push('=======');
      out.push(...oursBlock);
      out.push('>>>>>>> Revert target');
    }

    basePos = end;
    oi++;
    ti++;
  }

  out.push(...baseLines.slice(basePos));
  return { merged: out.join('\n'), hasConflicts };
}

function isInsideRoot(realRoot: string, candidate: string): boolean {
  const r = process.platform === 'win32' ? realRoot.toLowerCase() : realRoot;
  const c = process.platform === 'win32' ? candidate.toLowerCase() : candidate;
  if (c === r) return true;
  const prefix = r.endsWith(path.sep) ? r : r + path.sep;
  return c.startsWith(prefix);
}

function lstatIfPresent(p: string): fs.Stats | null {
  try {
    return fs.lstatSync(p);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') return null;
    throw err;
  }
}

function resolveSafeSnapshotTarget(workspaceRoot: string, relPath: string): string {
  const realRoot = fs.realpathSync(workspaceRoot);
  const candidate = path.resolve(realRoot, relPath);
  if (!isInsideRoot(realRoot, candidate)) {
    throw new Error(`Snapshot path escapes workspace boundary: ${relPath}`);
  }
  const candStat = lstatIfPresent(candidate);
  if (candStat) {
    if (candStat.isSymbolicLink()) {
      throw new Error(`Snapshot target must not be a symlink or junction: ${relPath}`);
    }
    const realTarget = fs.realpathSync(candidate);
    if (!isInsideRoot(realRoot, realTarget)) {
      throw new Error(`Snapshot target resolves outside workspace boundary: ${relPath}`);
    }
    return realTarget;
  }
  let ancestor = path.dirname(candidate);
  while (ancestor && !lstatIfPresent(ancestor)) {
    const parent = path.dirname(ancestor);
    if (parent === ancestor) break;
    ancestor = parent;
  }
  const ancStat = ancestor ? lstatIfPresent(ancestor) : null;
  if (ancestor && ancStat) {
    if (ancStat.isSymbolicLink()) {
      throw new Error(`Snapshot parent must not be a symlink or junction: ${relPath}`);
    }
    const realAncestor = fs.realpathSync(ancestor);
    if (!isInsideRoot(realRoot, realAncestor)) {
      throw new Error(`Snapshot parent escapes workspace boundary: ${relPath}`);
    }
  }
  return candidate;
}

interface CollapsedFileSnapshot {
  relPath: string;
  earliest: FileSnapshotRecord;
  latest: FileSnapshotRecord;
  snapshotIds: string[];
}

function atomicWriteFile(absPath: string, data: Buffer): void {
  fs.mkdirSync(path.dirname(absPath), { recursive: true });
  const tmpPath = `${absPath}.llama-revert.${process.pid}.${crypto.randomBytes(6).toString('hex')}.tmp`;
  const fd = fs.openSync(tmpPath, 'wx', 0o600);
  try {
    fs.writeSync(fd, data);
    fs.fsyncSync(fd);
  } catch (err) {
    fs.closeSync(fd);
    try { fs.unlinkSync(tmpPath); } catch { /* ignore */ }
    throw err;
  }
  fs.closeSync(fd);
  fs.renameSync(tmpPath, absPath);
}

function executeRevertJournal(
  db: AgentDatabase,
  journal: RevertJournalRecord
): { completedPaths: string[]; allSnapshotIds: string[] } {
  db.updateRevertJournal(journal.id, { status: 'applying', errorText: null });
  const completedPaths = [...journal.completedPaths];
  const allSnapshotIds: string[] = [];
  const run = db.getRun(journal.runId);
  const wsRoot = run?.workspacePath ?? null;

  try {
    for (const entry of journal.plan) {
      allSnapshotIds.push(...entry.snapshotIds);
      // SEC-013: re-validate symlink-safe containment inside workspace before every unlink/write
      const safeTarget = wsRoot
        ? resolveSafeSnapshotTarget(wsRoot, entry.relPath)
        : entry.absPath;
      const entryStat = lstatIfPresent(safeTarget);
      if (entryStat?.isSymbolicLink()) {
        throw new Error(`Refusing revert through symlink/junction: ${entry.relPath}`);
      }
      const existsNow = entryStat !== null;
      const curSha = existsNow ? sha256Buffer(fs.readFileSync(safeTarget)) : null;

      if (completedPaths.includes(entry.relPath)) {
        const alreadyDone = entry.existedBefore
          ? curSha === entry.expectedTargetSha256
          : !existsNow;
        if (alreadyDone) continue;
      }

      if (!entry.existedBefore) {
        if (existsNow) fs.unlinkSync(safeTarget);
        if (lstatIfPresent(safeTarget)) {
          throw new Error(`Revalidation failed: ${entry.relPath} still exists after unlink.`);
        }
      } else {
        if (!entry.beforeArtifactId) {
          throw new Error(`Missing pre-turn artifact ID for ${entry.relPath}.`);
        }
        const beforeBuf = db.readArtifactRawBuffer(entry.beforeArtifactId);
        if (!beforeBuf) {
          throw new Error(`Missing pre-turn artifact bytes for ${entry.relPath}.`);
        }
        atomicWriteFile(safeTarget, beforeBuf);
        const postSha = sha256Buffer(fs.readFileSync(safeTarget));
        if (entry.expectedTargetSha256 && postSha !== entry.expectedTargetSha256) {
          throw new Error(
            `Revalidation failed for ${entry.relPath}: expected ${entry.expectedTargetSha256.slice(0, 12)}, got ${String(postSha).slice(0, 12)}.`
          );
        }
      }

      if (!completedPaths.includes(entry.relPath)) {
        completedPaths.push(entry.relPath);
      }
      db.updateRevertJournal(journal.id, { completedPaths });

      if (
        process.env.AGENT_FAULT_INJECT === 'crash_mid_revert' &&
        completedPaths.length === 1 &&
        journal.plan.length > 1
      ) {
        process.exit(98);
      }
    }

    // Final revalidation pass across ALL planned files
    for (const entry of journal.plan) {
      if (!entry.existedBefore) {
        if (fs.existsSync(entry.absPath)) {
          throw new Error(`Final revalidation failed: ${entry.relPath} still present.`);
        }
      } else {
        if (!fs.existsSync(entry.absPath)) {
          throw new Error(`Final revalidation failed: ${entry.relPath} missing.`);
        }
        const postSha = sha256Buffer(fs.readFileSync(entry.absPath));
        if (entry.expectedTargetSha256 && postSha !== entry.expectedTargetSha256) {
          throw new Error(`Final revalidation hash mismatch on ${entry.relPath}.`);
        }
      }
    }

    db.markSnapshotsReverted(allSnapshotIds);
    db.updateRevertJournal(journal.id, { status: 'completed', completedPaths, errorText: null });
    db.saveCheckpoint(journal.runId, 0, `revert_turn_${journal.turnIndex}`, {
      journalId: journal.id,
      mode: journal.mode,
      files: journal.plan.map((e) => e.relPath),
    });

    return { completedPaths, allSnapshotIds };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    db.updateRevertJournal(journal.id, { status: 'failed', completedPaths, errorText: msg });
    throw err;
  }
}

export function recoverIncompleteRevertJournals(
  db: AgentDatabase
): Array<{ journalId: string; runId: string; turnIndex: number; files: string[] }> {
  const pending = db.listIncompleteRevertJournals();
  const recovered: Array<{ journalId: string; runId: string; turnIndex: number; files: string[] }> = [];
  for (const journal of pending) {
    try {
      executeRevertJournal(db, journal);
      recovered.push({
        journalId: journal.id,
        runId: journal.runId,
        turnIndex: journal.turnIndex,
        files: journal.plan.map((e) => e.relPath),
      });
    } catch {
      // Marked failed in DB for inspection
    }
  }
  return recovered;
}

export function revertTurnSnapshots(
  db: AgentDatabase,
  runId: string,
  workspaceRoot: string,
  opts: { turnIndex?: number; snapshotId?: string; mode: 'check' | 'apply' | 'force' }
): RevertTurnResult {
  const all = db.listFileSnapshots(runId).filter((s) => !s.revertedAt);
  let selected: FileSnapshotRecord[] = [];
  let resolvedTurnIndex = opts.turnIndex ?? -1;

  if (opts.snapshotId) {
    const single = all.find((s) => s.id === opts.snapshotId);
    if (single) {
      selected = [single];
      resolvedTurnIndex = single.turnIndex;
    }
  } else if (opts.turnIndex !== undefined) {
    selected = all.filter((s) => s.turnIndex === opts.turnIndex);
  } else if (all.length > 0) {
    resolvedTurnIndex = Math.max(...all.map((s) => s.turnIndex));
    selected = all.filter((s) => s.turnIndex === resolvedTurnIndex);
  }

  if (selected.length === 0) {
    return {
      runId,
      turnIndex: resolvedTurnIndex,
      mode: opts.mode,
      applied: false,
      hasConflicts: false,
      files: [],
    };
  }

  // Collapse multiple edits to the same file into (earliest before, latest after)
  const grouped = new Map<string, CollapsedFileSnapshot>();
  for (const snap of selected) {
    const existing = grouped.get(snap.relPath);
    if (!existing) {
      grouped.set(snap.relPath, {
        relPath: snap.relPath,
        earliest: snap,
        latest: snap,
        snapshotIds: [snap.id],
      });
    } else {
      existing.latest = snap;
      existing.snapshotIds.push(snap.id);
    }
  }

  const fileResults: RevertFileResult[] = [];
  const plannedActions: Array<{
    relPath: string;
    absPath: string;
    existedBefore: boolean;
    beforeBuf: Buffer | null;
    snapshotIds: string[];
    conflict: boolean;
  }> = [];

  for (const group of grouped.values()) {
    const absPath = resolveSafeSnapshotTarget(workspaceRoot, group.relPath);
    const existsNow = fs.existsSync(absPath);
    const currentBuf = existsNow ? fs.readFileSync(absPath) : null;
    const currentSha = sha256Buffer(currentBuf);
    const beforeBuf = group.earliest.beforeArtifactId
      ? db.readArtifactRawBuffer(group.earliest.beforeArtifactId)
      : null;
    const afterBuf = group.latest.afterArtifactId
      ? db.readArtifactRawBuffer(group.latest.afterArtifactId)
      : null;

    if (group.earliest.existedBefore && !beforeBuf) {
      fileResults.push({
        relPath: group.relPath,
        status: 'missing',
        existedBefore: true,
        currentSha256: currentSha,
        expectedAfterSha256: group.latest.sha256After,
        message: `Pre-turn snapshot artifact missing for ${group.relPath}.`,
      });
      plannedActions.push({
        relPath: group.relPath,
        absPath,
        existedBefore: true,
        beforeBuf: null,
        snapshotIds: group.snapshotIds,
        conflict: true,
      });
      continue;
    }

    const matchesAfter = currentSha === group.latest.sha256After;
    if (matchesAfter) {
      fileResults.push({
        relPath: group.relPath,
        status: opts.mode === 'check' ? 'clean_check' : 'reverted',
        existedBefore: group.earliest.existedBefore,
        currentSha256: currentSha,
        expectedAfterSha256: group.latest.sha256After,
        message: group.earliest.existedBefore
          ? `Ready to restore ${group.relPath} to pre-turn state.`
          : `Ready to remove newly created file ${group.relPath}.`,
      });
      plannedActions.push({
        relPath: group.relPath,
        absPath,
        existedBefore: group.earliest.existedBefore,
        beforeBuf,
        snapshotIds: group.snapshotIds,
        conflict: false,
      });
    } else {
      const baseText = afterBuf ? detectTextEncoding(afterBuf).text : '';
      const oursText = beforeBuf ? detectTextEncoding(beforeBuf).text : '';
      const theirsText = currentBuf ? detectTextEncoding(currentBuf).text : '';
      const merge = threeWayMergeText(baseText, oursText, theirsText);
      const diffUserVsAgent = formatUnifiedDiff(
        group.relPath,
        computeDiffHunks(baseText, theirsText),
        4000
      );
      const diffRevertTarget = formatUnifiedDiff(
        group.relPath,
        computeDiffHunks(theirsText, oursText),
        4000
      );
      fileResults.push({
        relPath: group.relPath,
        status: opts.mode === 'force' ? 'reverted' : 'conflict',
        existedBefore: group.earliest.existedBefore,
        currentSha256: currentSha,
        expectedAfterSha256: group.latest.sha256After,
        diffUserVsAgent,
        diffRevertTarget,
        mergedPreview: merge.merged.length > 8000 ? `${merge.merged.slice(0, 8000)}\n... [truncated]` : merge.merged,
        hasConflictMarkers: merge.hasConflicts,
        message:
          opts.mode === 'force'
            ? `Force-restored ${group.relPath} to pre-turn snapshot.`
            : `${group.relPath} changed on disk after the agent turn; refusing to overwrite without force.`,
      });
      plannedActions.push({
        relPath: group.relPath,
        absPath,
        existedBefore: group.earliest.existedBefore,
        beforeBuf,
        snapshotIds: group.snapshotIds,
        conflict: true,
      });
    }
  }

  const hasConflicts = plannedActions.some((p) => p.conflict);
  const canApply =
    opts.mode === 'force' || (opts.mode === 'apply' && !hasConflicts);

  if (!canApply) {
    return {
      runId,
      turnIndex: resolvedTurnIndex,
      mode: opts.mode,
      applied: false,
      hasConflicts,
      files: fileResults,
    };
  }

  const journalEntries: RevertJournalEntry[] = plannedActions
    .filter((act) => !act.existedBefore || act.beforeBuf !== null)
    .map((act) => ({
      relPath: act.relPath,
      absPath: act.absPath,
      existedBefore: act.existedBefore,
      beforeArtifactId:
        grouped.get(act.relPath)?.earliest.beforeArtifactId ?? null,
      expectedTargetSha256: act.beforeBuf ? sha256Buffer(act.beforeBuf) : null,
      snapshotIds: act.snapshotIds,
    }));

  const journal = db.createRevertJournal({
    runId,
    turnIndex: resolvedTurnIndex,
    mode: opts.mode === 'force' ? 'force' : 'apply',
    plan: journalEntries,
  });
  executeRevertJournal(db, journal);

  return {
    runId,
    turnIndex: resolvedTurnIndex,
    mode: opts.mode,
    applied: true,
    hasConflicts,
    files: fileResults,
  };
}
