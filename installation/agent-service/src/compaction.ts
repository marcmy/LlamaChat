import type {
  ContentPart,
  InferenceClient,
  Message,
  ToolDefinition,
} from '../../../ui/lib/harness/dist/index.js';
import { redactSensitiveText } from './artifacts.ts';
import type { ContextBreakdown, ContextBreakdownItem, ContextControls, RunRecord, ToolSchemaUsage } from './types.ts';

const CHARS_PER_TOKEN = 3;
const IMAGE_ESTIMATE_TOKENS = 1024;
/** Loading a large model from a cold disk takes a minute or two. */
const COUNT_WITH_LOAD_TIMEOUT_MS = 180_000;
const MAX_OBJECTIVE_CHARS = 2000;
const MAX_CORRECTIONS_CHARS = 6000;
const MAX_SINGLE_CORRECTION_CHARS = 800;
const MIN_RELIABLE_SUMMARY_CHARS = 20;

const SUMMARY_MARKER = '[Compacted Conversation Summary]';

const CHUNK_COMPACTION_PROMPT = [
  'Summarize this conversation segment accurately and concisely so work can continue in a fresh context.',
  'Preserve explicitly: decisions made, constraints/corrections, file paths read or edited, commands run, test outcomes, unresolved errors, and any artifact (art_...) or memory (mem_...) IDs.',
  'Return ONLY the concise factual summary (no preamble, no thinking transcript).',
].join('\n');

const MERGE_COMPACTION_PROMPT = [
  'Merge the following ordered segment summaries into a single concise, factual summary.',
  'Do NOT drop important decisions, constraints, unresolved errors, file paths, commands, test results, or artifact/memory IDs.',
  'Return ONLY the unified summary.',
].join('\n');

export interface PinnedAnchors {
  originalObjective: string;
  corrections: string[];
  refs: string[];
}

export interface CompactionResult {
  compacted: boolean;
  messages: Message[];
  summary: string;
  beforeTokens: number;
  afterTokens: number;
  chunksSummarized: number;
  mergePasses: number;
  reason?: string;
}

function textOfContent(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        const rec = part as { type?: string; text?: string };
        return rec.type === 'text' && typeof rec.text === 'string' ? rec.text : '';
      })
      .filter(Boolean)
      .join('\n');
  }
  return '';
}

function parsePriorSummarySections(text: string): {
  objective: string | null;
  corrections: string[];
  refs: string[];
} {
  const objectiveMatch = /## Original Objective\n([\s\S]*?)(?=\n## |$)/.exec(text);
  const corrMatch = /## User Corrections & Directives\n([\s\S]*?)(?=\n## |$)/.exec(text);
  const refsMatch = /## Referenced Files & Artifacts\n([\s\S]*?)(?=\n## |$)/.exec(text);

  const objective = objectiveMatch?.[1]?.trim() || null;
  const corrections = corrMatch?.[1]
    ? corrMatch[1]
        .split('\n')
        .map((l) => l.replace(/^- /, '').trim())
        .filter(Boolean)
    : [];
  const refs = refsMatch?.[1]
    ? refsMatch[1]
        .split('\n')
        .map((l) => l.replace(/^- /, '').trim())
        .filter(Boolean)
    : [];
  return { objective, corrections, refs };
}

function truncateClean(text: string, maxChars: number): string {
  const trimmed = text.trim();
  if (trimmed.length <= maxChars) return trimmed;
  return `${trimmed.slice(0, maxChars).trimEnd()}...`;
}

export function extractPinnedAnchors(
  messages: Message[],
  explicitOriginalGoal?: string
): PinnedAnchors {
  let originalObjective = explicitOriginalGoal?.trim()
    ? truncateClean(explicitOriginalGoal.trim(), MAX_OBJECTIVE_CHARS)
    : '';
  const corrections: string[] = [];
  const seenCorr = new Set<string>();
  const refSet = new Set<string>();

  const addCorrection = (raw: string) => {
    const cleaned = truncateClean(raw.replace(/\s+/g, ' ').trim(), MAX_SINGLE_CORRECTION_CHARS);
    if (!cleaned) return;
    if (originalObjective && cleaned === originalObjective.replace(/\s+/g, ' ').trim()) return;
    if (seenCorr.has(cleaned)) return;
    seenCorr.add(cleaned);
    corrections.push(cleaned);
  };

  for (const msg of messages) {
    const txt = textOfContent(msg.content);

    // Collect deterministic artifact / memory IDs
    for (const m of txt.matchAll(/\b((?:art|mem|attm)_[a-f0-9]{6,})\b/g)) {
      refSet.add(m[1]);
    }

    if (msg.role === 'assistant' && msg.tool_calls) {
      for (const tc of msg.tool_calls) {
        const fn = tc.function?.name;
        if (fn === 'read_file' || fn === 'edit_file' || fn === 'write_file') {
          try {
            const parsed = JSON.parse(tc.function.arguments || '{}') as { path?: string };
            if (typeof parsed.path === 'string' && parsed.path.trim()) {
              refSet.add(parsed.path.trim());
            }
          } catch {
            // ignore unparseable args
          }
        }
      }
    }

    if (msg.role === 'user') {
      if (txt.startsWith(SUMMARY_MARKER)) {
        const prior = parsePriorSummarySections(txt);
        if (!originalObjective && prior.objective) {
          originalObjective = truncateClean(prior.objective, MAX_OBJECTIVE_CHARS);
        }
        for (const c of prior.corrections) addCorrection(c);
        for (const r of prior.refs) refSet.add(r);
        continue;
      }

      if (!originalObjective && txt.trim()) {
        originalObjective = truncateClean(txt.trim(), MAX_OBJECTIVE_CHARS);
      } else if (txt.trim()) {
        addCorrection(txt.trim());
      }
    }

    // Preserve ask_user_question answers when stored as tool messages
    if (msg.role === 'tool' && txt.includes('"answers"')) {
      try {
        const parsed = JSON.parse(txt) as { answers?: unknown };
        if (Array.isArray(parsed.answers)) {
          addCorrection(`Clarification answer: ${JSON.stringify(parsed.answers)}`);
        }
      } catch {
        // ignore non-JSON tool output
      }
    }
  }

  // Keep earliest critical constraints and latest corrections when bounding total size
  let boundedCorrections: string[] = [];
  let totalChars = 0;
  for (const c of corrections) {
    if (totalChars + c.length + 4 <= MAX_CORRECTIONS_CHARS) {
      boundedCorrections.push(c);
      totalChars += c.length + 4;
    } else {
      // Preserve earliest constraints and replace middle with latest entries
      const keepHead = Math.min(3, corrections.length);
      const head = corrections.slice(0, keepHead);
      const headChars = head.reduce((s, x) => s + x.length + 4, 0);
      const tail: string[] = [];
      let rem = Math.max(0, MAX_CORRECTIONS_CHARS - headChars);
      for (let i = corrections.length - 1; i >= keepHead; i--) {
        const entry = corrections[i];
        if (entry.length + 4 > rem) continue;
        tail.unshift(entry);
        rem -= entry.length + 4;
      }
      boundedCorrections = [...head, ...tail];
      break;
    }
  }

  return {
    originalObjective,
    corrections: boundedCorrections,
    refs: [...refSet].slice(0, 60),
  };
}

export function estimateMessageTokens(messages: Message[]): number {
  let total = 0;
  for (const msg of messages) {
    total += 6; // role/framing overhead
    if (typeof msg.content === 'string') {
      total += Math.ceil(msg.content.length / CHARS_PER_TOKEN);
    } else if (Array.isArray(msg.content)) {
      for (const part of msg.content) {
        const rec = part as unknown as { type?: string; text?: string };
        if (rec.type === 'text' && typeof rec.text === 'string') {
          total += Math.ceil(rec.text.length / CHARS_PER_TOKEN);
        } else if (rec.type === 'image_url' || rec.type === 'agent_attachment') {
          total += IMAGE_ESTIMATE_TOKENS;
        }
      }
    }
    if (msg.role === 'assistant') {
      if (msg.reasoning_content) {
        total += Math.ceil(msg.reasoning_content.length / CHARS_PER_TOKEN);
      }
      if (msg.tool_calls && msg.tool_calls.length > 0) {
        total += Math.ceil(JSON.stringify(msg.tool_calls).length / CHARS_PER_TOKEN);
      }
    }
  }
  return total;
}

/** The server's count of its last request. */
export interface ReportedTokens {
  prompt_n?: number;
  cache_n?: number;
  predicted_n?: number;
}

/**
 * How full the context is: the server's own count, and an estimate only of what was added after the answer it
 * counted. The estimate is cautious (code and English take about 4 characters a token, it reckons with 3), so
 * for the whole history it reached a limit of 80% when the context was 60% full. `scale` turns further
 * estimates for these messages, such as what an edit saves, into the server's tokens.
 *
 * `isCounted` is false when the number may be far too high: nothing was counted since the run was taken up, or
 * the user said something since. The chat template then leaves out the thoughts before that, which can be most
 * of the context, and neither the last count nor the estimate knows it.
 */
export function measureContext(
  messages: Message[],
  reported: ReportedTokens | null
): { isCounted: boolean; scale: number; tokens: number } {
  const counted = (reported?.prompt_n ?? 0) + (reported?.cache_n ?? 0) + (reported?.predicted_n ?? 0);
  const estimated = estimateMessageTokens(messages);
  const answer = messages.findLastIndex((msg) => msg.role === 'assistant');

  if (counted <= 0 || answer < 0) return { isCounted: false, scale: 1, tokens: estimated };

  const since = messages.slice(answer + 1);
  const added = estimateMessageTokens(since);

  return {
    isCounted: !since.some((msg) => msg.role === 'user'),
    scale: Math.min(1, counted / Math.max(1, estimated - added)),
    tokens: counted + added,
  };
}

export function stripObsoleteMedia(
  messages: Message[],
  keepLatestImages = 2,
  /** Pictures the user attached stay unless the context has overflowed: nothing can take them again. */
  opts: { includeUserImages?: boolean } = {}
): Message[] {
  const imageMsgIndices: number[] = [];
  for (let i = 0; i < messages.length; i++) {
    const content = messages[i].content;
    if (!Array.isArray(content)) continue;
    if (messages[i].role === 'user' && !opts.includeUserImages) continue;
    const hasImg = content.some((p) => {
      const t = (p as unknown as { type?: string }).type;
      return t === 'image_url' || t === 'agent_attachment';
    });
    if (hasImg) imageMsgIndices.push(i);
  }
  const keepSet = new Set(imageMsgIndices.slice(Math.max(0, imageMsgIndices.length - keepLatestImages)));

  return messages.map((msg, idx) => {
    if (!Array.isArray(msg.content) || keepSet.has(idx)) return msg;
    if (msg.role === 'user' && !opts.includeUserImages) return msg;
    const replaced: ContentPart[] = msg.content.map((part) => {
      const t = (part as unknown as { type?: string }).type;
      if (t === 'image_url' || t === 'agent_attachment') {
        return { type: 'text', text: '[Previous image omitted after compaction]' };
      }
      return part;
    });
    return { ...msg, content: replaced } as Message;
  });
}

/**
 * Group messages into atomic steps so an assistant tool_calls message is NEVER
 * separated from its following tool response messages.
 */
export function selectCompactionSplit(
  messages: Message[],
  preserveSteps = 2
): { prefix: Message[]; toSummarize: Message[]; preserved: Message[] } | null {
  let firstNonSystem = 0;
  while (firstNonSystem < messages.length && messages[firstNonSystem].role === 'system') {
    firstNonSystem++;
  }
  const prefix = messages.slice(0, firstNonSystem);
  const body = messages.slice(firstNonSystem);

  const stepStarts: number[] = [];
  for (let i = 0; i < body.length; i++) {
    if (body[i].role === 'tool') continue;
    stepStarts.push(i);
  }

  const safePreserve = Math.max(1, preserveSteps);
  if (stepStarts.length <= safePreserve) {
    return null;
  }
  const cutIndex = stepStarts[stepStarts.length - safePreserve];
  if (cutIndex <= 0) return null;

  return {
    prefix,
    toSummarize: body.slice(0, cutIndex),
    preserved: body.slice(cutIndex),
  };
}

function splitMessageIfHuge(msg: Message, maxTokens: number): Message[] {
  const est = estimateMessageTokens([msg]);
  if (est <= maxTokens || typeof msg.content !== 'string') {
    return [msg];
  }
  const maxChars = Math.max(200, Math.floor((maxTokens - 24) * CHARS_PER_TOKEN));
  const parts: Message[] = [];
  const totalParts = Math.ceil(msg.content.length / maxChars);
  for (let i = 0; i < totalParts; i++) {
    const slice = msg.content.slice(i * maxChars, (i + 1) * maxChars);
    const label = `[Part ${i + 1}/${totalParts}] `;
    if (msg.role === 'tool') {
      parts.push({ role: 'tool', tool_call_id: msg.tool_call_id, content: label + slice });
    } else if (msg.role === 'assistant') {
      parts.push({ role: 'assistant', content: label + slice });
    } else {
      parts.push({ role: 'user', content: label + slice });
    }
  }
  return parts;
}

export function partitionIntoChunks(messages: Message[], chunkBudgetTokens: number): Message[][] {
  const safeBudget = Math.max(250, chunkBudgetTokens);

  // Build atomic step units first so tool_calls stay with their tool outputs
  const steps: Message[][] = [];
  for (const msg of messages) {
    if (msg.role === 'tool' && steps.length > 0) {
      steps[steps.length - 1].push(msg);
    } else {
      steps.push([msg]);
    }
  }

  const chunks: Message[][] = [];
  let current: Message[] = [];
  let currentTokens = 0;

  const flush = () => {
    if (current.length > 0) {
      chunks.push(current);
      current = [];
      currentTokens = 0;
    }
  };

  for (const step of steps) {
    const stepTokens = estimateMessageTokens(step);
    if (stepTokens <= safeBudget) {
      if (currentTokens > 0 && currentTokens + stepTokens > safeBudget) {
        flush();
      }
      current.push(...step);
      currentTokens += stepTokens;
      continue;
    }

    // Step exceeds chunk budget: flush current, then split individual oversized messages without dropping tokens
    flush();
    for (const msg of step) {
      const pieces = splitMessageIfHuge(msg, safeBudget);
      for (const piece of pieces) {
        const pieceTokens = estimateMessageTokens([piece]);
        if (currentTokens > 0 && currentTokens + pieceTokens > safeBudget) {
          flush();
        }
        current.push(piece);
        currentTokens += pieceTokens;
      }
    }
    flush();
  }

  flush();
  return chunks;
}

function buildReplacementSummaryText(anchors: PinnedAnchors, bodySummary: string): string {
  const sections: string[] = [SUMMARY_MARKER];
  if (anchors.originalObjective) {
    sections.push(`## Original Objective\n${anchors.originalObjective}`);
  }
  if (anchors.corrections.length > 0) {
    sections.push(
      `## User Corrections & Directives\n${anchors.corrections.map((c) => `- ${c}`).join('\n')}`
    );
  }
  sections.push(`## Progress & Summary\n${bodySummary.trim()}`);
  if (anchors.refs.length > 0) {
    sections.push(`## Referenced Files & Artifacts\n${anchors.refs.map((r) => `- ${r}`).join('\n')}`);
  }
  return sections.join('\n\n');
}

function hasOrphanToolMessages(messages: Message[]): boolean {
  const seenToolCallIds = new Set<string>();
  for (const msg of messages) {
    if (msg.role === 'assistant' && msg.tool_calls) {
      for (const tc of msg.tool_calls) {
        if (tc.id) seenToolCallIds.add(tc.id);
      }
    } else if (msg.role === 'tool') {
      if (!msg.tool_call_id || !seenToolCallIds.has(msg.tool_call_id)) {
        return true;
      }
    }
  }
  return false;
}

export function validateCompactionReplacement(params: {
  beforeTokens: number;
  afterTokens: number;
  replacementText: string;
  anchors: PinnedAnchors;
  preserved: Message[];
}): { valid: boolean; reason?: string } {
  if (params.afterTokens >= params.beforeTokens) {
    return { valid: false, reason: 'replacement_not_smaller' };
  }
  if (
    params.anchors.originalObjective &&
    !params.replacementText.includes(params.anchors.originalObjective)
  ) {
    return { valid: false, reason: 'missing_original_objective' };
  }
  for (const corr of params.anchors.corrections) {
    if (!params.replacementText.includes(corr)) {
      return { valid: false, reason: 'missing_user_correction' };
    }
  }
  if (hasOrphanToolMessages(params.preserved)) {
    return { valid: false, reason: 'orphan_tool_message_in_preserved' };
  }
  return { valid: true };
}

async function callSummarizer(
  client: InferenceClient,
  messages: Message[],
  signal?: AbortSignal
): Promise<string | null> {
  // Only collect explicit assistant text output — NEVER treat reasoning tokens as a summary.
  let text = '';
  for await (const ev of client.stream({ messages, signal })) {
    if (ev.type === 'text') text += ev.delta;
  }
  const trimmed = text.trim();
  if (trimmed.length < MIN_RELIABLE_SUMMARY_CHARS) {
    return null;
  }
  return trimmed;
}

/**
 * Last-resort emergency trim used ONLY on actual ContextOverflowError when
 * summarization cannot run or fit. Always preserves system prefix, pinned
 * Original Objective, pinned Corrections, and the most recent tail step(s).
 */
export function hardTrimForOverflow(
  messages: Message[],
  targetTokens: number,
  originalGoal?: string
): Message[] {
  const cleaned = stripObsoleteMedia(messages, 1, { includeUserImages: true });
  if (estimateMessageTokens(cleaned) <= targetTokens) return cleaned;

  let firstNonSystem = 0;
  while (firstNonSystem < cleaned.length && cleaned[firstNonSystem].role === 'system') {
    firstNonSystem++;
  }
  const prefix = cleaned.slice(0, firstNonSystem);
  const body = cleaned.slice(firstNonSystem);
  const anchors = extractPinnedAnchors(body, originalGoal);
  const anchorMsg: Message = {
    role: 'user',
    content: buildReplacementSummaryText(
      anchors,
      'Earlier verbose tool history was emergency-trimmed after context overflow while preserving the original objective and user corrections above.'
    ),
  };

  const stepStarts: number[] = [];
  for (let i = 0; i < body.length; i++) {
    if (body[i].role !== 'tool') stepStarts.push(i);
  }
  for (let s = 1; s < stepStarts.length; s++) {
    const candidate = [...prefix, anchorMsg, ...body.slice(stepStarts[s])];
    if (estimateMessageTokens(candidate) <= targetTokens) {
      return candidate;
    }
  }
  const lastStepStart = stepStarts[stepStarts.length - 1] ?? 0;
  const tail = body.slice(lastStepStart).map((m) => {
    if (typeof m.content === 'string' && m.content.length > 4000) {
      return { ...m, content: `${m.content.slice(0, 4000)}\n... [truncated for context overflow]` } as Message;
    }
    return m;
  });
  return [...prefix, anchorMsg, ...tail];
}

export async function countPromptTokensWithFallback(params: {
  llamaUrl: string;
  model?: string | null;
  messages: Message[];
  /** Tool definitions sent along: the chat template writes them into the prompt. */
  tools?: ToolDefinition[];
  /** Loads the model if need be and waits for it, as the request that follows would. */
  load?: boolean;
  signal?: AbortSignal;
}): Promise<{ tokens: number; source: 'tokenizer' | 'estimate'; imageTokens: number }> {
  let imageCount = 0;
  const sanitised = params.messages.map((msg) => {
    if (!Array.isArray(msg.content)) return msg;
    const parts: ContentPart[] = [];
    for (const p of msg.content) {
      const rec = p as unknown as { type?: string; text?: string };
      if (rec.type === 'image_url' || rec.type === 'agent_attachment') {
        imageCount++;
        parts.push({ type: 'text', text: '' });
      } else {
        parts.push(p);
      }
    }
    return { ...msg, content: parts } as Message;
  });
  const imageTokens = imageCount * IMAGE_ESTIMATE_TOKENS;

  const query = params.load ? '' : '?autoload=false';

  try {
    const signals: AbortSignal[] = [AbortSignal.timeout(params.load ? COUNT_WITH_LOAD_TIMEOUT_MS : 2500)];
    if (params.signal) signals.push(params.signal);
    const combinedSignal =
      typeof AbortSignal.any === 'function' ? AbortSignal.any(signals) : signals[0];

    const tplResp = await fetch(`${params.llamaUrl}/apply-template${query}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...(params.model ? { model: params.model } : {}),
        messages: sanitised,
        ...(params.tools?.length ? { tools: params.tools } : {}),
      }),
      signal: combinedSignal,
    });
    if (!tplResp.ok) throw new Error(`apply-template HTTP ${tplResp.status}`);
    const tplJson = (await tplResp.json()) as { prompt?: string };
    const prompt = typeof tplJson.prompt === 'string' ? tplJson.prompt : '';
    if (!prompt) throw new Error('empty rendered prompt');

    const tokResp = await fetch(`${params.llamaUrl}/tokenize${query}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...(params.model ? { model: params.model } : {}),
        content: prompt,
        add_special: false,
      }),
      signal: combinedSignal,
    });
    if (!tokResp.ok) throw new Error(`tokenize HTTP ${tokResp.status}`);
    const tokJson = (await tokResp.json()) as { tokens?: unknown[] };
    if (!Array.isArray(tokJson.tokens)) throw new Error('tokenize returned no array');
    return {
      tokens: tokJson.tokens.length + imageTokens,
      source: 'tokenizer',
      imageTokens,
    };
  } catch {
    return {
      tokens: estimateMessageTokens(params.messages),
      source: 'estimate',
      imageTokens,
    };
  }
}

const PRUNE_PROTECTED_TOOLS = new Set(['update_plan', 'ask_user_question']);
const UNRESOLVED_ERROR_RX =
  /^(?:Error:|Traceback\b|Exit code:\s*(?:[1-9]\d*|-\d+)|.*(?:AssertionError|TypeError|SyntaxError|ReferenceError|FAILED\b))/im;
const EXISTING_ARTIFACT_REF_RX = /\b(art_[a-f0-9]{6,})\b/;
const ALREADY_PRUNED_STUB_RX = /^\[Pruned stale tool output\b/;

function buildToolCallNameMap(messages: Message[]): Map<string, string> {
  const map = new Map<string, string>();
  for (const msg of messages) {
    if (msg.role === 'assistant' && msg.tool_calls) {
      for (const tc of msg.tool_calls) {
        if (tc.id && tc.function?.name) map.set(tc.id, tc.function.name);
      }
    }
  }
  return map;
}

function messageHasImage(msg: Message): boolean {
  if (!Array.isArray(msg.content)) return false;
  return msg.content.some((p) => {
    const t = (p as unknown as { type?: string }).type;
    return t === 'image_url' || t === 'agent_attachment';
  });
}

function findNewestImageIndex(messages: Message[]): number {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messageHasImage(messages[i])) return i;
  }
  return -1;
}

function findPrunableCutoff(messages: Message[], preserveSteps: number): number {
  let firstNonSystem = 0;
  while (firstNonSystem < messages.length && messages[firstNonSystem].role === 'system') {
    firstNonSystem++;
  }
  const stepStarts: number[] = [];
  for (let i = firstNonSystem; i < messages.length; i++) {
    if (messages[i].role === 'tool') continue;
    stepStarts.push(i);
  }
  const safePreserve = Math.max(1, preserveSteps);
  if (stepStarts.length <= safePreserve) return firstNonSystem;
  return stepStarts[stepStarts.length - safePreserve];
}

function isToolMessagePrunable(params: {
  msg: Message;
  idx: number;
  cutoff: number;
  newestImageIdx: number;
  recentToolIndices: Set<number>;
  toolNameById: Map<string, string>;
  pinnedMsgSet: Set<number>;
  pinnedArtSet: Set<string>;
  minCharsToPrune: number;
  isArtifactPinned?: (artifactId: string) => boolean;
}): { prunable: boolean; existingArtifactId: string | null; text: string } {
  const {
    msg,
    idx,
    cutoff,
    newestImageIdx,
    recentToolIndices,
    toolNameById,
    pinnedMsgSet,
    pinnedArtSet,
    minCharsToPrune,
    isArtifactPinned,
  } = params;
  if (msg.role !== 'tool') return { prunable: false, existingArtifactId: null, text: '' };
  if (idx >= cutoff || recentToolIndices.has(idx)) {
    return { prunable: false, existingArtifactId: null, text: '' };
  }
  if (pinnedMsgSet.has(idx) || idx === newestImageIdx) {
    return { prunable: false, existingArtifactId: null, text: '' };
  }
  const toolName = toolNameById.get(msg.tool_call_id) ?? '';
  if (PRUNE_PROTECTED_TOOLS.has(toolName)) {
    return { prunable: false, existingArtifactId: null, text: '' };
  }
  const text = textOfContent(msg.content);
  if (!text || text.length < minCharsToPrune || ALREADY_PRUNED_STUB_RX.test(text.trim())) {
    return { prunable: false, existingArtifactId: null, text };
  }
  const existingMatch = EXISTING_ARTIFACT_REF_RX.exec(text);
  const existingArtifactId = existingMatch?.[1] ?? null;
  if (existingArtifactId && (pinnedArtSet.has(existingArtifactId) || isArtifactPinned?.(existingArtifactId))) {
    return { prunable: false, existingArtifactId, text };
  }
  // Never prune unresolved error outputs automatically
  if (UNRESOLVED_ERROR_RX.test(text.slice(0, 600))) {
    return { prunable: false, existingArtifactId, text };
  }
  return { prunable: true, existingArtifactId, text };
}

export function pruneStaleToolOutputs(params: {
  messages: Message[];
  controls?: ContextControls;
  preserveRecentToolCount?: number;
  preserveSteps?: number;
  minCharsToPrune?: number;
  storeArtifact: (name: string, redactedContent: string) => { id: string; byteSize: number };
  isArtifactPinned?: (artifactId: string) => boolean;
}): {
  messages: Message[];
  prunedCount: number;
  beforeTokens: number;
  afterTokens: number;
  savedTokens: number;
  artifactIds: string[];
  /** Where the history first differs: the model reads everything from here on again. -1 when nothing changed. */
  firstPrunedIndex: number;
} {
  const beforeTokens = estimateMessageTokens(params.messages);
  const preserveRecent = Math.max(0, params.preserveRecentToolCount ?? 2);
  const preserveSteps = Math.max(1, params.preserveSteps ?? 2);
  const minChars = Math.max(200, params.minCharsToPrune ?? 2400);
  const pinnedMsgSet = new Set(params.controls?.pinnedMessageIndices ?? []);
  const pinnedArtSet = new Set(params.controls?.pinnedArtifactIds ?? []);
  const toolNameById = buildToolCallNameMap(params.messages);
  const newestImageIdx = findNewestImageIndex(params.messages);
  const cutoff = findPrunableCutoff(params.messages, preserveSteps);

  const toolIndices: number[] = [];
  for (let i = 0; i < params.messages.length; i++) {
    if (params.messages[i].role === 'tool') toolIndices.push(i);
  }
  const recentToolIndices = new Set(toolIndices.slice(Math.max(0, toolIndices.length - preserveRecent)));

  const nextMessages = [...params.messages];
  const artifactIds: string[] = [];
  let prunedCount = 0;
  let firstPrunedIndex = -1;

  for (let i = 0; i < nextMessages.length; i++) {
    const msg = nextMessages[i];
    const check = isToolMessagePrunable({
      msg,
      idx: i,
      cutoff,
      newestImageIdx,
      recentToolIndices,
      toolNameById,
      pinnedMsgSet,
      pinnedArtSet,
      minCharsToPrune: minChars,
      isArtifactPinned: params.isArtifactPinned,
    });
    if (!check.prunable || msg.role !== 'tool') continue;

    const toolName = toolNameById.get(msg.tool_call_id) ?? 'tool';
    const { text: redacted, redactedCount } = redactSensitiveText(check.text);
    const lines = redacted.replace(/\r\n/g, '\n').split('\n').length;
    const isAlreadyFullSpill =
      Boolean(check.existingArtifactId) &&
      /\[Output truncated:|\[Complete upstream MCP output/i.test(check.text);

    let artId: string;
    let byteSize = Buffer.byteLength(redacted, 'utf8');
    if (isAlreadyFullSpill && check.existingArtifactId) {
      artId = check.existingArtifactId;
    } else {
      const stored = params.storeArtifact(`pruned_${toolName}.txt`, redacted);
      artId = stored.id;
      byteSize = stored.byteSize;
    }
    artifactIds.push(artId);

    const headSample = redacted
      .slice(0, 140)
      .replace(/\s+/g, ' ')
      .trim();
    const redactNote = redactedCount > 0 ? ` (${redactedCount} secret(s) redacted)` : '';
    const stub = `[Pruned stale tool output from ${toolName}: ${byteSize} bytes / ${lines} lines stored in artifact ${artId}${redactNote}. Preview: "${headSample}". Call artifact_inspect(artifact_id="${artId}", mode="range"|"search"|"regex"|"json_path"|"symbol", ...) to retrieve exact facts.]`;

    // Keep tool_call_id intact; omit image parts only if this stale message is not newestImageIdx
    nextMessages[i] = {
      role: 'tool',
      tool_call_id: msg.tool_call_id,
      content: stub,
    };
    if (firstPrunedIndex < 0) firstPrunedIndex = i;
    prunedCount++;
  }

  const afterTokens = estimateMessageTokens(nextMessages);
  return {
    messages: prunedCount > 0 ? nextMessages : params.messages,
    prunedCount,
    beforeTokens,
    afterTokens,
    savedTokens: Math.max(0, beforeTokens - afterTokens),
    artifactIds,
    firstPrunedIndex,
  };
}

/** A token of a picture takes about this many times as long to read again as one of text: it is encoded on the CPU. */
const IMAGE_REREAD_WEIGHT = 12;
/** An early edit has to free at least this share of what the model must then read again. */
const MIN_SAVING_SHARE = 0.25;

/**
 * Whether shortening old messages before the context is full pays off. The model keeps what it has
 * read only up to the first changed message. Once, 5,000 tokens saved near the start of a run cost
 * eleven silent minutes, because 36 screenshots behind them had to be read again.
 */
export function isEarlyPruneWorthwhile(
  messages: Message[],
  pruned: { firstPrunedIndex: number; savedTokens: number }
): boolean {
  if (pruned.firstPrunedIndex < 0) return false;
  let cost = 0;
  for (const msg of messages.slice(pruned.firstPrunedIndex)) {
    const images = imagePartCount(msg);
    const imageTokens = images * IMAGE_ESTIMATE_TOKENS;
    cost += Math.max(0, estimateMessageTokens([msg]) - imageTokens) + imageTokens * IMAGE_REREAD_WEIGHT;
  }
  return pruned.savedTokens >= (cost - pruned.savedTokens) * MIN_SAVING_SHARE;
}

export function imagePartCount(msg: Message): number {
  if (!Array.isArray(msg.content)) return 0;
  return msg.content.filter((part) => {
    const { type } = part as unknown as { type?: string };
    return type === 'image_url' || type === 'agent_attachment';
  }).length;
}

export function applyContextControlsForInference(
  messages: Message[],
  controls?: ContextControls | null
): Message[] {
  const excludedList = controls?.excludedMessageIndices ?? [];
  if (excludedList.length === 0) return messages;
  const excluded = new Set(excludedList.filter((i) => Number.isInteger(i) && i > 0)); // never exclude system[0]
  if (excluded.size === 0) return messages;

  const omittedToolCallIds = new Set<string>();
  for (const idx of excluded) {
    const msg = messages[idx];
    if (msg && msg.role === 'assistant' && msg.tool_calls) {
      for (const tc of msg.tool_calls) {
        if (tc.id) omittedToolCallIds.add(tc.id);
      }
    }
  }

  const out: Message[] = [];
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (excluded.has(i)) {
      if (msg.role === 'tool') {
        if (omittedToolCallIds.has(msg.tool_call_id)) continue;
        // Preserve tool_call_id pairing when only the tool result is excluded
        out.push({
          role: 'tool',
          tool_call_id: msg.tool_call_id,
          content: '[Excluded by user from model context]',
        });
      }
      // Excluded non-tool messages (user, assistant — whose linked tool results are omitted above) are dropped
      continue;
    }
    if (msg.role === 'tool' && omittedToolCallIds.has(msg.tool_call_id)) {
      continue;
    }
    out.push(msg);
  }
  return out;
}

// Tool definitions are JSON, which takes more tokens than prose: measured 3.5 characters each on Qwen.
const SCHEMA_CHARS_PER_TOKEN = 3.5;

/** Tool definition tokens by provider. A counted total is shared out by size; without one it is estimated. */
export function measureToolSchemas(
  tools: Array<{ def: ToolDefinition; provider: string }>,
  countedTokens: number | null
): ToolSchemaUsage {
  const sizes = new Map<string, { toolCount: number; chars: number }>();
  for (const { def, provider } of tools) {
    const entry = sizes.get(provider) ?? { toolCount: 0, chars: 0 };
    entry.toolCount++;
    entry.chars += JSON.stringify(def).length;
    sizes.set(provider, entry);
  }
  const chars = [...sizes.values()].reduce((sum, s) => sum + s.chars, 0);
  const perChar = countedTokens !== null && countedTokens > 0 && chars > 0 ? countedTokens / chars : 1 / SCHEMA_CHARS_PER_TOKEN;
  const providers = [...sizes].map(([provider, s]) => ({
    provider,
    toolCount: s.toolCount,
    tokens: Math.round(s.chars * perChar),
  }));
  return {
    toolCount: tools.length,
    tokens: providers.reduce((sum, p) => sum + p.tokens, 0),
    providers: providers.sort((a, b) => b.tokens - a.tokens),
  };
}

export async function buildContextBreakdown(params: {
  run: RunRecord;
  llamaUrl: string;
  pinnedArtifactIds?: string[];
  /** The definitions of the run's last step, by provider. */
  tools?: Array<{ def: ToolDefinition; provider: string }> | null;
  signal?: AbortSignal;
}): Promise<ContextBreakdown> {
  const { run, llamaUrl, signal } = params;
  const messages = (run.messages ?? []) as Message[];
  const controls: ContextControls = {
    pinnedMessageIndices: [...(run.contextControls?.pinnedMessageIndices ?? [])],
    excludedMessageIndices: [...(run.contextControls?.excludedMessageIndices ?? [])],
    pinnedArtifactIds: [
      ...new Set([
        ...(run.contextControls?.pinnedArtifactIds ?? []),
        ...(params.pinnedArtifactIds ?? []),
      ]),
    ],
  };
  const pinnedMsgSet = new Set(controls.pinnedMessageIndices);
  const excludedMsgSet = new Set(controls.excludedMessageIndices);
  const pinnedArtSet = new Set(controls.pinnedArtifactIds);
  const toolNameById = buildToolCallNameMap(messages);
  const newestImageIdx = findNewestImageIndex(messages);
  const preserveSteps = run.contextBudget?.preserveSteps ?? 2;
  const cutoff = findPrunableCutoff(messages, preserveSteps);

  const toolIndices: number[] = [];
  for (let i = 0; i < messages.length; i++) {
    if (messages[i].role === 'tool') toolIndices.push(i);
  }
  const recentToolIndices = new Set(toolIndices.slice(Math.max(0, toolIndices.length - 2)));

  const groups = { system: 0, user: 0, assistant: 0, tools: 0, images: 0, artifacts: 0 };
  let pinnedTokens = 0;
  let excludedTokens = 0;
  let estimatedPruningSavingsTokens = 0;
  let prunableCount = 0;

  const items: ContextBreakdownItem[] = [];
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    const imageCount = Array.isArray(msg.content)
      ? msg.content.filter((p) => {
          const t = (p as unknown as { type?: string }).type;
          return t === 'image_url' || t === 'agent_attachment';
        }).length
      : 0;
    const estTokens = estimateMessageTokens([msg]);
    const txt = textOfContent(msg.content);
    const artMatch = EXISTING_ARTIFACT_REF_RX.exec(txt);
    const artifactId = artMatch?.[1] ?? null;

    if (msg.role === 'system') groups.system += estTokens;
    else if (msg.role === 'user') groups.user += estTokens;
    else if (msg.role === 'assistant') groups.assistant += estTokens;
    else if (msg.role === 'tool') groups.tools += estTokens;

    if (imageCount > 0) groups.images += imageCount * IMAGE_ESTIMATE_TOKENS;
    if (artifactId && ALREADY_PRUNED_STUB_RX.test(txt.trim())) groups.artifacts += estTokens;

    const pinned = pinnedMsgSet.has(i) || (artifactId !== null && pinnedArtSet.has(artifactId));
    const excluded = excludedMsgSet.has(i);
    if (pinned) pinnedTokens += estTokens;
    if (excluded) excludedTokens += estTokens;

    const check = isToolMessagePrunable({
      msg,
      idx: i,
      cutoff,
      newestImageIdx,
      recentToolIndices,
      toolNameById,
      pinnedMsgSet,
      pinnedArtSet,
      minCharsToPrune: 2400,
    });
    if (check.prunable) {
      prunableCount++;
      estimatedPruningSavingsTokens += Math.max(0, estTokens - 95);
    }

    // Redacted compact preview: NEVER include private reasoning_content or raw secrets.
    const rawPreview =
      txt.trim() ||
      (msg.role === 'assistant' && msg.tool_calls?.length
        ? `[tool calls: ${msg.tool_calls.map((tc) => tc.function?.name).join(', ')}]`
        : imageCount > 0
          ? `[${imageCount} image attachment(s)]`
          : '(empty)');
    const safePreview = redactSensitiveText(rawPreview.replace(/\s+/g, ' ').trim()).text.slice(0, 120);

    items.push({
      index: i,
      role: msg.role,
      ...(msg.role === 'tool' && toolNameById.get(msg.tool_call_id)
        ? { toolName: toolNameById.get(msg.tool_call_id) }
        : {}),
      ...(msg.role === 'tool' ? { toolCallId: msg.tool_call_id } : {}),
      estTokens,
      imageCount,
      preview: safePreview,
      pinned,
      excluded,
      prunable: check.prunable,
      artifactId,
    });
  }

  const effectiveForInference = applyContextControlsForInference(messages, controls);
  const count = (tools?: ToolDefinition[]) =>
    countPromptTokensWithFallback({ llamaUrl, model: run.model, messages: effectiveForInference, tools, signal });
  const [counted, withTools] = await Promise.all([
    count(),
    params.tools?.length ? count(params.tools.map((t) => t.def)) : null,
  ]);
  const toolSchemas = params.tools
    ? measureToolSchemas(
        params.tools,
        withTools?.source === 'tokenizer' && counted.source === 'tokenizer' ? withTools.tokens - counted.tokens : null
      )
    : null;

  return {
    runId: run.id,
    tokenSource: counted.source,
    totalTokens: counted.tokens + (toolSchemas?.tokens ?? 0),
    maxContextTokens: run.contextBudget?.maxContextTokens ?? 131072,
    autoCompactPercent: run.contextBudget?.autoCompactPercent ?? 80,
    reserveOutputTokens: Math.max(0, run.contextBudget?.reserveOutputTokens ?? 0),
    selectivePruningEnabled: run.contextBudget?.selectivePruning !== false,
    groups,
    pinnedTokens,
    excludedTokens,
    estimatedPruningSavingsTokens,
    prunableCount,
    toolSchemas,
    controls,
    items,
  };
}

export async function runServiceCompaction(params: {
  messages: Message[];
  client: InferenceClient;
  signal?: AbortSignal;
  preserveSteps?: number;
  maxContextTokens?: number;
  reserveOutputTokens?: number;
  originalGoal?: string;
  targetTokens?: number;
}): Promise<CompactionResult> {
  const beforeTokens = estimateMessageTokens(params.messages);
  const stripped = stripObsoleteMedia(params.messages, 2);
  const split = selectCompactionSplit(stripped, params.preserveSteps ?? 2);

  if (!split) {
    const afterOnlyMedia = estimateMessageTokens(stripped);
    if (afterOnlyMedia < beforeTokens) {
      return {
        compacted: true,
        messages: stripped,
        summary: 'Removed obsolete images to free context.',
        beforeTokens,
        afterTokens: afterOnlyMedia,
        chunksSummarized: 0,
        mergePasses: 0,
      };
    }
    return {
      compacted: false,
      messages: params.messages,
      summary: '',
      beforeTokens,
      afterTokens: beforeTokens,
      chunksSummarized: 0,
      mergePasses: 0,
      reason: 'nothing_to_compact',
    };
  }

  const anchors = extractPinnedAnchors(
    [...split.toSummarize, ...split.preserved],
    params.originalGoal
  );

  const maxCtx = Math.max(512, params.maxContextTokens ?? 131072);
  const reserveOut = Math.max(256, params.reserveOutputTokens ?? 1024);
  const computedChunkBudget = Math.max(300, Math.floor((maxCtx - reserveOut) * 0.55));
  const chunkBudget =
    params.targetTokens && params.targetTokens > 0
      ? Math.min(computedChunkBudget, Math.max(300, Math.floor(params.targetTokens * 0.75)))
      : computedChunkBudget;

  // Hierarchical chunked summarization: EVERY message in toSummarize reaches the summarizer.
  const chunks = partitionIntoChunks(split.toSummarize, chunkBudget);
  const chunkSummaries: string[] = [];

  const objectiveContext = anchors.originalObjective
    ? `Pinned original objective (for context):\n${anchors.originalObjective}\n\n`
    : '';

  for (let i = 0; i < chunks.length; i++) {
    const chunkPrompt: Message[] = [
      ...split.prefix,
      ...chunks[i],
      {
        role: 'user',
        content: `${objectiveContext}${CHUNK_COMPACTION_PROMPT}\n(Segment ${i + 1} of ${chunks.length})`,
      },
    ];
    const partSummary = await callSummarizer(params.client, chunkPrompt, params.signal);
    if (!partSummary) {
      return {
        compacted: false,
        messages: params.messages,
        summary: '',
        beforeTokens,
        afterTokens: beforeTokens,
        chunksSummarized: i,
        mergePasses: 0,
        reason: 'unreliable_or_empty_summary',
      };
    }
    chunkSummaries.push(partSummary);
  }

  let currentSummaries = chunkSummaries;
  let mergePasses = 0;
  while (currentSummaries.length > 1) {
    mergePasses++;
    if (mergePasses > 4) {
      return {
        compacted: false,
        messages: params.messages,
        summary: '',
        beforeTokens,
        afterTokens: beforeTokens,
        chunksSummarized: chunks.length,
        mergePasses,
        reason: 'merge_did_not_converge',
      };
    }
    const groups: string[][] = [];
    let g: string[] = [];
    let gTokens = 0;
    for (const s of currentSummaries) {
      const st = Math.ceil(s.length / CHARS_PER_TOKEN) + 12;
      if (g.length > 0 && gTokens + st > chunkBudget) {
        groups.push(g);
        g = [];
        gTokens = 0;
      }
      g.push(s);
      gTokens += st;
    }
    if (g.length > 0) groups.push(g);

    const nextSummaries: string[] = [];
    for (const grp of groups) {
      if (grp.length === 1) {
        nextSummaries.push(grp[0]);
        continue;
      }
      const mergeMsg: Message[] = [
        {
          role: 'user',
          content: `${objectiveContext}${MERGE_COMPACTION_PROMPT}\n\n${grp
            .map((s, idx) => `### Summary ${idx + 1}\n${s}`)
            .join('\n\n')}`,
        },
      ];
      const merged = await callSummarizer(params.client, mergeMsg, params.signal);
      if (!merged) {
        return {
          compacted: false,
          messages: params.messages,
          summary: '',
          beforeTokens,
          afterTokens: beforeTokens,
          chunksSummarized: chunks.length,
          mergePasses,
          reason: 'unreliable_or_empty_summary',
        };
      }
      nextSummaries.push(merged);
    }
    currentSummaries = nextSummaries;
  }

  const finalBody = currentSummaries[0] ?? '';
  const replacementText = buildReplacementSummaryText(anchors, finalBody);
  const compactedMsgs: Message[] = [
    ...split.prefix,
    { role: 'user', content: replacementText },
    ...split.preserved,
  ];
  const afterTokens = estimateMessageTokens(compactedMsgs);
  const validation = validateCompactionReplacement({
    beforeTokens,
    afterTokens,
    replacementText,
    anchors,
    preserved: split.preserved,
  });

  if (!validation.valid) {
    return {
      compacted: false,
      messages: params.messages,
      summary: '',
      beforeTokens,
      afterTokens,
      chunksSummarized: chunks.length,
      mergePasses,
      reason: `validation_failed:${validation.reason}`,
    };
  }

  return {
    compacted: true,
    messages: compactedMsgs,
    summary: replacementText,
    beforeTokens,
    afterTokens,
    chunksSummarized: chunks.length,
    mergePasses,
  };
}
