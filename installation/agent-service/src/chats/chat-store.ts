import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync, type StatementSync } from 'node:sqlite';

/**
 * The chats the user's devices share: one copy on this PC that every LlamaChat page syncs with.
 *
 * The pages keep their own copy and do the merging. This keeps the newest version of each chat, message and group
 * and refuses a write that does not know that version, so that no device overwrites what it has not seen. What is
 * deleted leaves a mark without its content, for devices that were away. Nothing of a chat is written to the log.
 *
 * A phone, or another paired device, keeps no chats. It reads them here (`changes`, `messages`, `texts`) and says what
 * changed in them field by field (`write`), so there is nothing to merge.
 */

export type RowKind = 'c' | 'g' | 'm';

/** What a page sends: `base` is the version it last saw, 0 for something new. */
export interface PushRow {
  k: RowKind;
  id: string;
  /** The chat a message belongs to. */
  conv?: string;
  base: number;
  /** 1 for deleted, 2 for a chat the user took back: the other devices may not bring that one up again. */
  del?: 1 | 2;
  body?: Record<string, unknown>;
}

/** What a device without a copy of its own sends: a new row, some fields of one, or that it is gone. */
export interface WriteOp {
  k: RowKind;
  id: string;
  conv?: string;
  put?: Record<string, unknown>;
  set?: Record<string, unknown>;
  unset?: string[];
  del?: 1;
}

/** `from`: the version before this write. `chats`: per chat, the versions of its newest message before and after. */
export interface WriteResult {
  store: string;
  from: number;
  seq: number;
  chats: Record<string, { was: number; rev: number }>;
}

export interface TextQuery {
  /** Chats to look in, in this order; all of them when left out. */
  convs?: string[];
  /** Only chats with a message written in this time, `to` not included. */
  from?: number;
  to?: number;
  /** Only messages that contain this, in any case, and of each chat only the first. */
  find?: string;
  /** With `find`: how many chats to find. */
  limit?: number;
}

export interface StoredRow {
  k: RowKind;
  id: string;
  conv?: string;
  rev: number;
  del?: 1 | 2;
  body?: unknown;
  /** For a chat: the version of its newest message, and the size of all of them. */
  msgRev?: number;
  bytes?: number;
}

/** `was`: the version of the chat's newest message before this one, so a page need not fetch what it just sent. */
export type PushResult = { rev: number; was?: number } | { conflict: StoredRow } | { gone: true };

export interface ChatStoreState {
  enabled: boolean;
  /** Changes when the shared copy is deleted, so a page knows to start over. */
  store: string | null;
  seq: number;
  chats: number;
  bytes: number;
}

export class ChatStoreError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const ID = /^[\w.:-]{1,128}$/;
const PAGE_ROWS = 500;
const PAGE_BYTES = 8 * 1024 * 1024;
export const MAX_PUSH_ROWS = 1000;
/** Writes that are remembered, so that one whose answer was lost is not done twice. */
const KEPT_WRITES = 1000;

export class ChatStore {
  private db: DatabaseSync | null = null;
  private readonly statements = new Map<string, StatementSync>();
  private readonly dir: string;
  private readonly listeners = new Set<(state: { enabled: boolean; store: string | null; seq: number }) => void>();

  constructor(dataDir: string) {
    this.dir = path.join(dataDir, 'chats');
    if (fs.existsSync(this.file)) this.open();
  }

  state(): ChatStoreState {
    if (!this.db) return { bytes: 0, chats: 0, enabled: false, seq: 0, store: null };
    const sums = this.sql('SELECT COUNT(*) AS chats, COALESCE(SUM(bytes), 0) AS bytes FROM conversations WHERE deleted = 0').get() as {
      bytes: number;
      chats: number;
    };
    return { ...this.head(), bytes: sums.bytes, chats: sums.chats };
  }

  setEnabled(enabled: boolean): ChatStoreState {
    if (enabled && !this.db) this.open();
    if (this.db) {
      this.setMeta('enabled', enabled ? '1' : '0');
      this.tell();
    }
    return this.state();
  }

  /** Deletes the shared copy. The browsers on this PC keep their chats. */
  deleteAll(): ChatStoreState {
    if (this.db && this.head().enabled) throw new ChatStoreError(409, 'Turn off shared chats first.');
    this.close();
    for (const end of ['', '-wal', '-shm', '-journal']) fs.rmSync(this.file + end, { force: true });
    this.tell();
    return this.state();
  }

  /** Called after every change, and at once with how things stand. */
  subscribe(listener: (state: { enabled: boolean; store: string | null; seq: number }) => void): () => void {
    this.listeners.add(listener);
    listener(this.head());
    return () => this.listeners.delete(listener);
  }

  /** Chats and groups that changed after `after`, oldest change first. Messages are asked for by chat. */
  changes(after: number): { store: string; seq: number; more: boolean; rows: StoredRow[] } {
    const { seq, store } = this.shared();
    const chats = this.sql('SELECT * FROM conversations WHERE touched > ? ORDER BY touched LIMIT ?').all(after, PAGE_ROWS + 1) as unknown as ChatRow[];
    const groups = this.sql('SELECT * FROM chat_groups WHERE rev > ? ORDER BY rev LIMIT ?').all(after, PAGE_ROWS + 1) as unknown as GroupRow[];
    const all = [
      ...chats.map((row) => ({ at: row.touched, row: chatRow(row) })),
      ...groups.map((row) => ({ at: row.rev, row: groupRow(row) })),
    ].sort((a, b) => a.at - b.at);
    const page = all.slice(0, PAGE_ROWS);
    const more = all.length > PAGE_ROWS;
    return { more, rows: page.map(({ row }) => row), seq: more ? page[page.length - 1].at : seq, store };
  }

  /** The messages of a chat that changed after `after`; `rev` is how far this answer goes. */
  messages(conv: string, after: number): { store: string; gone: boolean; rev: number; more: boolean; rows: StoredRow[] } {
    const { store } = this.shared();
    const chat = this.sql('SELECT * FROM conversations WHERE id = ?').get(conv) as unknown as ChatRow | undefined;
    if (!chat || chat.deleted) return { gone: true, more: false, rev: 0, rows: [], store };
    const rows: StoredRow[] = [];
    let bytes = 0;
    for (const row of this.sql('SELECT * FROM messages WHERE conv = ? AND rev > ? ORDER BY rev').iterate(conv, after)) {
      const message = row as unknown as MessageRow;
      if (rows.length > 0 && (bytes + message.body.length > PAGE_BYTES || rows.length >= PAGE_ROWS)) {
        return { gone: false, more: true, rev: rows[rows.length - 1].rev, rows, store };
      }
      bytes += message.body.length;
      rows.push(messageRow(message));
    }
    return { gone: false, more: false, rev: chat.msg_rev, rows, store };
  }

  /** Writes what it can, in order, and answers for each row; the page settles a conflict and sends that one again. */
  push(store: string, rows: PushRow[]): { store: string; seq: number; results: PushResult[] } {
    const head = this.shared();
    if (store !== head.store) throw new ChatStoreError(409, 'The shared copy was started anew.');
    if (rows.length > MAX_PUSH_ROWS) throw new ChatStoreError(413, 'Too many changes at once.');
    rows.forEach(check);
    const db = this.db!;
    let seq = head.seq;
    const next = () => ++seq;
    db.exec('BEGIN IMMEDIATE');
    try {
      const results = rows.map((row) => (row.k === 'm' ? this.pushMessage(row, next) : row.k === 'c' ? this.pushChat(row, next) : this.pushGroup(row, next)));
      this.setMeta('seq', String(seq));
      db.exec('COMMIT');
      if (seq !== head.seq) this.tell();
      return { results, seq, store };
    } catch (error) {
      db.exec('ROLLBACK');
      throw error;
    }
  }

  /** Does all of it or nothing. `id` names the write: one that was done already is not done again. */
  write(store: string, id: string, ops: WriteOp[]): WriteResult {
    const head = this.shared();
    if (store !== head.store) throw new ChatStoreError(409, 'The shared copy was started anew.');
    if (!ID.test(id)) throw new ChatStoreError(400, 'A change is not readable.');
    if (ops.length > MAX_PUSH_ROWS) throw new ChatStoreError(413, 'Too many changes at once.');
    ops.forEach(checkOp);
    const chats: WriteResult['chats'] = {};
    // what it changed the page reads again, as others may have written since
    if (this.sql('SELECT 1 FROM writes WHERE id = ?').get(id)) return { chats, from: head.seq, seq: head.seq, store };
    const db = this.db!;
    let seq = head.seq;
    const next = () => ++seq;
    db.exec('BEGIN IMMEDIATE');
    try {
      for (const op of ops) {
        const row = this.rowFor(op);
        if (!row) continue;
        const result = op.k === 'm' ? this.pushMessage(row, next) : op.k === 'c' ? this.pushChat(row, next) : this.pushGroup(row, next);
        if (op.k === 'm' && 'rev' in result && result.rev) chats[op.conv!] = { rev: result.rev, was: chats[op.conv!]?.was ?? result.was ?? 0 };
      }
      this.setMeta('seq', String(seq));
      this.sql('INSERT INTO writes (id) VALUES (?)').run(id);
      this.sql('DELETE FROM writes WHERE n <= (SELECT MAX(n) FROM writes) - ?').run(KEPT_WRITES);
      db.exec('COMMIT');
    } catch (error) {
      db.exec('ROLLBACK');
      throw error;
    }
    if (seq !== head.seq) this.tell();
    return { chats, from: head.seq, seq, store };
  }

  /** The messages as text, for searching: without pictures, sound and files, whose names stay. */
  texts(query: TextQuery): { store: string; rows: Array<Record<string, unknown>> } {
    const { store } = this.shared();
    const from = query.from ?? -Infinity, to = query.to ?? Infinity;
    const needle = query.find?.toLowerCase();
    const all = query.convs ?? (this.sql('SELECT id FROM conversations WHERE deleted = 0').all() as Array<{ id: string }>).map((row) => row.id);
    const rows: Array<Record<string, unknown>> = [];
    let found = 0;
    for (const conv of all) {
      if (needle && found >= (query.limit ?? Infinity)) break;
      const mine: Array<Record<string, unknown>> = [];
      let isInRange = query.from === undefined && query.to === undefined;
      for (const { body } of this.sql('SELECT body FROM messages WHERE conv = ? AND deleted = 0 ORDER BY rev').iterate(conv) as Iterable<{ body: string }>) {
        const message = JSON.parse(body) as Record<string, unknown>;
        const at = Number(message.timestamp);
        isInRange ||= at >= from && at < to;
        if (needle && !textsOf(message).some((text) => text.toLowerCase().includes(needle))) continue;
        mine.push(withoutFiles(message));
        if (needle && isInRange) break;
      }
      if (!isInRange || mine.length === 0) continue;
      rows.push(...(needle ? mine.slice(0, 1) : mine));
      found++;
    }
    return { rows, store };
  }

  close(): void {
    this.statements.clear();
    this.db?.close();
    this.db = null;
  }

  /** A write as a push that knows the newest version. Null where the row, or its chat, is gone. */
  private rowFor(op: WriteOp): PushRow | null {
    const old = (
      op.k === 'm'
        ? this.sql('SELECT * FROM messages WHERE conv = ? AND id = ?').get(op.conv!, op.id)
        : op.k === 'c'
          ? this.sql('SELECT * FROM conversations WHERE id = ?').get(op.id)
          : this.sql('SELECT * FROM chat_groups WHERE id = ?').get(op.id)
    ) as { body: string; deleted: number; rev: number } | undefined;
    const row = { base: old?.rev ?? 0, conv: op.conv, id: op.id, k: op.k };
    if (op.put) return { ...row, body: op.put };
    if (!old || old.deleted) return null;
    if (op.del) return { ...row, del: 1 };
    const body = { ...(JSON.parse(old.body) as Record<string, unknown>), ...op.set };
    for (const name of op.unset ?? []) delete body[name];
    return { ...row, body: { ...body, id: op.id } };
  }

  private pushChat(row: PushRow, next: () => number): PushResult {
    const old = this.sql('SELECT * FROM conversations WHERE id = ?').get(row.id) as unknown as ChatRow | undefined;
    if ((old?.rev ?? 0) !== row.base) return { conflict: old ? chatRow(old) : { id: row.id, k: 'c', rev: 0 } };
    if (row.del) {
      if (!old) return { rev: 0 };
      const rev = next();
      this.sql('DELETE FROM messages WHERE conv = ?').run(row.id);
      this.sql("UPDATE conversations SET rev = ?, msg_rev = 0, touched = ?, bytes = 0, deleted = ?, body = '' WHERE id = ?").run(rev, rev, row.del, row.id);
      return { rev };
    }
    const rev = next();
    this.sql(
      `INSERT INTO conversations (id, rev, msg_rev, touched, bytes, deleted, body) VALUES (?, ?, 0, ?, 0, 0, ?)
       ON CONFLICT (id) DO UPDATE SET rev = excluded.rev, touched = excluded.touched, deleted = 0, body = excluded.body`
    ).run(row.id, rev, rev, JSON.stringify(row.body));
    return { rev };
  }

  private pushMessage(row: PushRow, next: () => number): PushResult {
    const conv = row.conv!;
    const chat = this.sql('SELECT * FROM conversations WHERE id = ?').get(conv) as unknown as ChatRow | undefined;
    if (!chat || chat.deleted) return { gone: true };
    const old = this.sql('SELECT * FROM messages WHERE conv = ? AND id = ?').get(conv, row.id) as unknown as MessageRow | undefined;
    if ((old?.rev ?? 0) !== row.base) return { conflict: old ? messageRow(old) : { conv, id: row.id, k: 'm', rev: 0 } };
    if (row.del && !old) return { rev: 0 };
    const rev = next();
    const body = row.del ? '' : JSON.stringify(row.body);
    this.sql(
      `INSERT INTO messages (conv, id, rev, deleted, body) VALUES (?, ?, ?, ?, ?)
       ON CONFLICT (conv, id) DO UPDATE SET rev = excluded.rev, deleted = excluded.deleted, body = excluded.body`
    ).run(conv, row.id, rev, row.del ? 1 : 0, body);
    this.sql('UPDATE conversations SET msg_rev = ?, touched = ?, bytes = bytes + ? WHERE id = ?').run(rev, rev, body.length - (old?.body.length ?? 0), conv);
    return { rev, was: chat.msg_rev };
  }

  private pushGroup(row: PushRow, next: () => number): PushResult {
    const old = this.sql('SELECT * FROM chat_groups WHERE id = ?').get(row.id) as unknown as GroupRow | undefined;
    if ((old?.rev ?? 0) !== row.base) return { conflict: old ? groupRow(old) : { id: row.id, k: 'g', rev: 0 } };
    if (row.del && !old) return { rev: 0 };
    const rev = next();
    this.sql(
      `INSERT INTO chat_groups (id, rev, deleted, body) VALUES (?, ?, ?, ?)
       ON CONFLICT (id) DO UPDATE SET rev = excluded.rev, deleted = excluded.deleted, body = excluded.body`
    ).run(row.id, rev, row.del ? 1 : 0, row.del ? '' : JSON.stringify(row.body));
    return { rev };
  }

  private get file(): string {
    return path.join(this.dir, 'chats.db');
  }

  private open(): void {
    fs.mkdirSync(this.dir, { recursive: true });
    const db = new DatabaseSync(this.file);
    // secure_delete: what the user deletes is overwritten, not just forgotten
    db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = NORMAL;
      PRAGMA secure_delete = ON;
      PRAGMA busy_timeout = 4000;
      PRAGMA wal_autocheckpoint = 200;
      CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
      CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY, rev INTEGER NOT NULL, msg_rev INTEGER NOT NULL, touched INTEGER NOT NULL,
        bytes INTEGER NOT NULL, deleted INTEGER NOT NULL, body TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS conversations_touched ON conversations (touched);
      CREATE TABLE IF NOT EXISTS messages (
        conv TEXT NOT NULL, id TEXT NOT NULL, rev INTEGER NOT NULL, deleted INTEGER NOT NULL, body TEXT NOT NULL,
        PRIMARY KEY (conv, id)
      );
      CREATE INDEX IF NOT EXISTS messages_rev ON messages (conv, rev);
      CREATE TABLE IF NOT EXISTS chat_groups (id TEXT PRIMARY KEY, rev INTEGER NOT NULL, deleted INTEGER NOT NULL, body TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS chat_groups_rev ON chat_groups (rev);
      CREATE TABLE IF NOT EXISTS writes (n INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE);
    `);
    this.db = db;
    if (!this.meta('store')) {
      this.setMeta('store', crypto.randomUUID());
      this.setMeta('seq', '0');
      this.setMeta('enabled', '0');
    }
  }

  private head(): { enabled: boolean; store: string | null; seq: number } {
    if (!this.db) return { enabled: false, seq: 0, store: null };
    return { enabled: this.meta('enabled') === '1', seq: Number(this.meta('seq')), store: this.meta('store') };
  }

  private shared(): { store: string; seq: number } {
    const { enabled, seq, store } = this.head();
    if (!enabled || !store) throw new ChatStoreError(409, 'Shared chats are off.');
    return { seq, store };
  }

  private tell(): void {
    const head = this.head();
    for (const listener of this.listeners) listener(head);
  }

  private meta(key: string): string | null {
    return (this.sql('SELECT value FROM meta WHERE key = ?').get(key) as { value: string } | undefined)?.value ?? null;
  }

  private setMeta(key: string, value: string): void {
    this.sql('INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value').run(key, value);
  }

  private sql(text: string): StatementSync {
    let statement = this.statements.get(text);
    if (!statement) this.statements.set(text, (statement = this.db!.prepare(text)));
    return statement;
  }
}

interface ChatRow {
  id: string;
  rev: number;
  msg_rev: number;
  touched: number;
  bytes: number;
  deleted: 0 | 1 | 2;
  body: string;
}
interface MessageRow {
  conv: string;
  id: string;
  rev: number;
  deleted: 0 | 1;
  body: string;
}
type GroupRow = Omit<MessageRow, 'conv'>;

const content = (row: { body: string; deleted: 0 | 1 | 2 }) => (row.deleted ? { del: row.deleted } : { body: JSON.parse(row.body) as unknown });
const chatRow = (row: ChatRow): StoredRow => ({ bytes: row.bytes, id: row.id, k: 'c', msgRev: row.msg_rev, rev: row.rev, ...content(row) });
const messageRow = (row: MessageRow): StoredRow => ({ conv: row.conv, id: row.id, k: 'm', rev: row.rev, ...content(row) });
const groupRow = (row: GroupRow): StoredRow => ({ id: row.id, k: 'g', rev: row.rev, ...content(row) });

function check(row: PushRow): void {
  const isObject = typeof row?.body === 'object' && row.body !== null && !Array.isArray(row.body);
  const ok =
    row && ['c', 'g', 'm'].includes(row.k) && typeof row.id === 'string' && ID.test(row.id) &&
    Number.isSafeInteger(row.base) && row.base >= 0 &&
    (row.k !== 'm' || (typeof row.conv === 'string' && ID.test(row.conv))) &&
    (row.del === undefined ? isObject && row.body!.id === row.id : row.del === 1 || (row.del === 2 && row.k === 'c'));
  if (!ok) throw new ChatStoreError(400, 'A change is not readable.');
}

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value);

function checkOp(op: WriteOp): void {
  const ok =
    isObject(op) && ['c', 'g', 'm'].includes(op.k) && typeof op.id === 'string' && ID.test(op.id) &&
    (op.k !== 'm' || (typeof op.conv === 'string' && ID.test(op.conv))) &&
    (op.put !== undefined
      ? isObject(op.put) && op.put.id === op.id
      : op.del === 1 ||
        ((op.set === undefined || isObject(op.set)) && (op.unset === undefined || (Array.isArray(op.unset) && op.unset.every((name) => typeof name === 'string')))));
  if (!ok) throw new ChatStoreError(400, 'A change is not readable.');
}

const FILE_FIELDS = new Set(['base64Data', 'base64Url', 'images', 'peaks']);

function withoutFiles(message: Record<string, unknown>): Record<string, unknown> {
  if (!Array.isArray(message.extra)) return message;
  return { ...message, extra: message.extra.filter(isObject).map((extra) => Object.fromEntries(Object.entries(extra).filter(([name]) => !FILE_FIELDS.has(name)))) };
}

/** What the page's own search looks at (`searchableTexts` there); it checks each find again. */
function textsOf(message: Record<string, unknown>): string[] {
  if (message.isSynthetic) return [];
  const steps = Array.isArray(message.agentSteps) ? message.agentSteps.filter(isObject).flatMap(({ reasoning, text }) => [reasoning, text]) : [];
  const texts: unknown[] = [...steps, message.reasoningContent || message.thinking, message.content];
  try {
    const calls: unknown = JSON.parse(String(message.toolCalls || '[]'));
    if (Array.isArray(calls)) for (const call of calls) texts.push(call?.function?.name, call?.function?.arguments);
  } catch {
    // not tool calls
  }
  if (Array.isArray(message.extra)) for (const extra of message.extra.filter(isObject)) texts.push(extra.name, extra.content);
  return texts.filter((text): text is string => typeof text === 'string');
}
