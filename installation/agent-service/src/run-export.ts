import { redactUnknownPayload } from './artifacts.ts';
import type { AgentDatabase } from './db.ts';
import { extractAttachmentIds } from './db.ts';
import { desktopProfileOf } from './desktop-profile.ts';
import { SERVICE_VERSION, type RunEventRecord, type ToolAttemptRecord } from './types.ts';

/** What the user ticked. Nothing here is on unless they did. */
export interface RunExportSelection {
  /** Tool arguments and results, commands, file paths, plans and the text of decisions. */
  payloads: boolean;
  reasoning: boolean;
  /** The text of the files the tools stored. */
  artifacts: boolean;
}

const EVENTS_PER_READ = 5000;
const MAX_ARTIFACT_BYTES = 64 * 1024 * 1024;

/** Short codes and ids say what happened without saying what was in it. */
const CODE_RX = /^[A-Za-z0-9_.:-]{1,64}$/;
const FREE_TEXT_KEYS = new Set(['summary', 'detail', 'text', 'content', 'delta', 'path', 'message', 'title', 'goal', 'name']);

function codesOnly(payload: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(payload)) {
    if (typeof value === 'number' || typeof value === 'boolean') out[key] = value;
    else if (typeof value === 'string' && !FREE_TEXT_KEYS.has(key) && CODE_RX.test(value)) out[key] = value;
  }
  return out;
}

const between = (from: string | null, to: string | null) =>
  from && to ? Math.max(0, Date.parse(to) - Date.parse(from)) : null;

const parsed = (json: string): unknown => {
  try {
    return JSON.parse(json);
  } catch {
    return json;
  }
};

const SECRET_KEY_RX = /api[_-]?key|secret|passw(?:or)?d|(?:access|auth|refresh)[_-]?token|private[_-]?key|cookie/i;

/** The text rules know a password by the name in front of it. In parsed data the name is a key. */
function withoutNamedSecrets(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(withoutNamedSecrets);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(
    Object.entries(value).map(([k, v]) => [
      k,
      SECRET_KEY_RX.test(k) && v !== '' && (typeof v === 'string' || typeof v === 'number') ? '[REDACTED]' : withoutNamedSecrets(v),
    ])
  );
}

function argumentNames(json: string): string[] {
  const args = parsed(json);
  return args && typeof args === 'object' && !Array.isArray(args) ? Object.keys(args) : [];
}

/** The result as the model got it. Shortening the context replaces old ones, so it can be gone. */
function resultTexts(messages: unknown[]): Map<string, string> {
  const texts = new Map<string, string>();
  for (const raw of messages) {
    const msg = raw as { role?: string; tool_call_id?: string; content?: unknown };
    if (msg?.role !== 'tool' || !msg.tool_call_id) continue;
    const text = Array.isArray(msg.content)
      ? (msg.content as Array<{ type?: string; text?: string }>).filter((p) => p.type === 'text').map((p) => p.text ?? '').join('\n')
      : String(msg.content ?? '');
    texts.set(msg.tool_call_id, text);
  }
  return texts;
}

/**
 * One run, complete and in order, also when it was interrupted. Pictures are listed, never contained: the caller
 * fetches those the user selected. Known secrets are always removed.
 */
export function buildRunExport(db: AgentDatabase, runId: string, include: RunExportSelection): Record<string, unknown> | null {
  const run = db.getRun(runId);
  if (!run) return null;
  const attempts = new Map(db.getToolAttempts(runId).map((a) => [a.id, a]));
  const results = resultTexts(run.messages);
  const executed = new Set([...attempts.values()].map((a) => a.toolCallId));
  const decisions = new Map(db.getDecisions(runId).map((d) => [d.id, d]));
  const startedAt = Date.parse(run.createdAt);
  const steps: Array<Record<string, unknown>> = [];
  const imagesOf = new Map<string, string>();
  /** Text that streamed in without the message being finished. */
  let partial = { messageId: '', text: '', reasoning: '' };

  const add = (ev: RunEventRecord, step: Record<string, unknown>) => {
    steps.push({ seq: ev.seq, at: ev.createdAt, sinceStartMs: Math.max(0, Date.parse(ev.createdAt) - startedAt), ...step });
  };
  const flushPartial = (ev: RunEventRecord) => {
    if (partial.text || partial.reasoning) {
      add(ev, {
        type: 'assistant.message',
        messageId: partial.messageId,
        content: partial.text,
        ...(include.reasoning && partial.reasoning ? { reasoning: partial.reasoning } : {}),
        interrupted: true,
      });
    }
    partial = { messageId: '', text: '', reasoning: '' };
  };
  const toolStep = (attempt: ToolAttemptRecord, payload: Record<string, unknown>) => {
    const text = results.get(attempt.toolCallId);
    return {
      attemptId: attempt.id,
      toolCallId: attempt.toolCallId,
      tool: attempt.toolName,
      ...(attempt.unwrappedTarget && include.payloads ? { target: attempt.unwrappedTarget } : {}),
      status: attempt.status,
      isError: attempt.isError,
      errorCode: payload.errorCode ?? null,
      startedAt: attempt.startedAt,
      finishedAt: attempt.finishedAt,
      durationMs: between(attempt.startedAt, attempt.finishedAt),
      ...(payload.timing ? { timing: payload.timing } : {}),
      ...(payload.images ? { images: payload.images } : {}),
      artifactId: attempt.artifactId,
      ...(include.payloads
        ? { arguments: parsed(attempt.argsJson), result: text ?? null, summary: attempt.resultSummary }
        : { argumentNames: argumentNames(attempt.argsJson) }),
    };
  };

  let last: RunEventRecord | null = null;
  for (let after = 0; ; ) {
    const events = db.getEventsAfter(runId, after, EVENTS_PER_READ);
    for (const ev of events) {
      last = ev;
      const p = ev.payload ?? {};
      if (ev.type === 'assistant.text_delta' || ev.type === 'assistant.reasoning_delta') {
        const id = String(p.messageId ?? '');
        if (partial.messageId !== id) flushPartial(ev);
        partial.messageId = id;
        partial[ev.type === 'assistant.text_delta' ? 'text' : 'reasoning'] += String(p.delta ?? '');
        continue;
      }
      if (ev.type === 'assistant.message') {
        partial = { messageId: '', text: '', reasoning: '' };
        const calls = (Array.isArray(p.toolCalls) ? p.toolCalls : []) as Array<{ id?: string; function?: { name?: string; arguments?: string } }>;
        add(ev, {
          type: ev.type,
          messageId: p.messageId,
          content: p.content ?? '',
          ...(include.reasoning && p.reasoning ? { reasoning: p.reasoning } : {}),
          toolCalls: calls.map((c) => ({
            id: c.id,
            tool: c.function?.name,
            // refused before it started, so no step of its own tells about it
            ...(executed.has(String(c.id)) ? {} : { executed: false }),
            ...(!executed.has(String(c.id)) && include.payloads
              ? { arguments: parsed(c.function?.arguments ?? ''), result: results.get(String(c.id)) ?? null }
              : {}),
          })),
          ...(p.usage ? { usage: p.usage } : {}),
          final: Boolean(p.final),
        });
        continue;
      }
      if (ev.type === 'turn.started' || ev.type === 'inference.retry') flushPartial(ev);
      if (ev.type === 'run.messages_updated') continue; // a copy of what the other steps already say
      const attempt = attempts.get(String(p.attemptId ?? ''));
      if (ev.type === 'tool.result' && attempt) {
        for (const id of Array.isArray(p.images) ? p.images : []) imagesOf.set(String(id), attempt.id);
        add(ev, { type: ev.type, ...toolStep(attempt, p) });
        continue;
      }
      if (ev.type.startsWith('decision.')) {
        const decision = decisions.get(String(p.decisionId ?? (p.decision as { id?: string } | undefined)?.id ?? ''));
        const answer = p.resolution as { decision?: string; scope?: string } | undefined;
        add(ev, {
          type: ev.type,
          decisionId: decision?.id,
          attemptId: decision?.attemptId,
          kind: decision?.kind,
          ...(answer ? { answer: answer.decision ?? null, waitedMs: between(decision?.createdAt ?? null, decision?.resolvedAt ?? null) } : {}),
          ...(include.payloads ? { title: decision?.title, detail: decision?.detail, ...(answer ? { resolution: answer } : {}) } : {}),
        });
        continue;
      }
      // what the user typed while the run was going is part of the conversation
      const said = ev.type.startsWith('steering.') ? { text: (p.item as { content?: string } | undefined)?.content } : {};
      add(ev, { type: ev.type, ...(include.payloads ? p : codesOnly(p)), ...said });
    }
    if (events.length < EVENTS_PER_READ) break;
    after = events[events.length - 1].seq;
  }
  if (last) flushPartial(last);

  for (const id of [...db.listRunAttachmentIds(runId), ...extractAttachmentIds(run.messages)]) if (!imagesOf.has(id)) imagesOf.set(id, '');
  const attachments = [...imagesOf].map(([id, attemptId]) => {
    const a = db.getAttachment(id);
    const owned = a && a.workspaceId === run.workspaceId;
    return owned
      ? {
          id,
          attemptId: attemptId || null,
          mimeType: a.mimeType,
          byteSize: a.byteSize,
          sha256: a.sha256,
          createdAt: a.createdAt,
          stored: true,
        }
      : { id, attemptId: attemptId || null, stored: false };
  });

  let room = MAX_ARTIFACT_BYTES;
  const artifacts = db.listArtifacts(runId).map((a) => {
    const about = { id: a.id, kind: a.kind, mimeType: a.mimeType, byteSize: a.byteSize, sha256: a.sha256, createdAt: a.createdAt };
    if (!include.artifacts) return about;
    if (a.byteSize > room) return { ...about, name: a.name, omitted: 'too_large' };
    room -= a.byteSize;
    return { ...about, name: a.name, content: db.readArtifactFullText(run.workspaceId, a.id)?.content ?? null };
  });

  const ended = run.status === 'completed' || run.status === 'failed' || run.status === 'cancelled';
  const timings = (run.timings ?? {}) as Record<string, unknown>;
  const gone = [...attempts.values()].filter((a) => a.finishedAt && !results.has(a.toolCallId)).length;
  return redactUnknownPayload(withoutNamedSecrets({
    format: 'llamachat-agent-run',
    version: 1,
    exportedAt: new Date().toISOString(),
    serviceVersion: SERVICE_VERSION,
    included: { ...include },
    complete: ended,
    run: {
      id: run.id,
      parentRunId: run.parentRunId,
      conversationId: run.conversationId,
      branchMessageId: run.branchMessageId,
      goal: run.goal,
      status: run.status,
      mode: run.mode,
      model: run.model,
      toolProfile: run.toolProfile,
      desktopProfile: desktopProfileOf(run.contextBudget),
      permissionMode: run.permissionMode,
      createdAt: run.createdAt,
      updatedAt: run.updatedAt,
      completedAt: run.completedAt,
      durationMs: between(run.createdAt, run.completedAt ?? run.updatedAt),
      errorText: run.errorText,
      budget: run.budget,
      contextBudget: run.contextBudget,
      ...(include.payloads ? { workspacePath: run.workspacePath, inferenceParams: run.inferenceParams, plan: run.plan } : {}),
    },
    usage: { totals: timings.totals ?? null, performance: timings.performance ?? null, stalls: run.stallMetrics },
    steps,
    attachments,
    artifacts,
    notes: [
      ...(ended ? [] : ['The run had not ended when this was exported.']),
      ...(include.payloads && gone > 0
        ? [`${gone} tool results are missing: the context was shortened. What remains of them is in the summaries and stored files.`]
        : []),
    ],
  }));
}
