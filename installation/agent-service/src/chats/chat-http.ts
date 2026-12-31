import type http from 'node:http';
import { ChatStoreError, type ChatStore, type PushRow, type TextQuery, type WriteOp } from './chat-store.ts';

/** Tells a page that a device without a copy of its own can write here; an older service does not say so. */
const CAN = { direct: true };

/** A message with several pictures is one row, and a page sends at least one row at a time. */
export const MAX_CHAT_BODY_BYTES = 64 * 1024 * 1024;

/**
 * /api/v1/chats: `setup` turns the shared copy on and off or deletes it, which a phone may not do (`phoneMayUse`);
 * everything else is what a page needs to sync. Returns false for a path that is not one of these.
 */
export async function handleChats(params: {
  method: string;
  readBody: (maxBytes: number) => Promise<Record<string, unknown>>;
  req: http.IncomingMessage;
  res: http.ServerResponse;
  send: (status: number, payload: unknown) => void;
  store: ChatStore;
  streams: Set<http.ServerResponse>;
  url: URL;
}): Promise<boolean> {
  const { method, req, res, send, store, streams, url } = params;
  const path = url.pathname;
  if (path !== '/api/v1/chats' && !path.startsWith('/api/v1/chats/')) return false;
  const after = () => {
    const value = Number(url.searchParams.get('after') ?? '0');
    if (!Number.isSafeInteger(value) || value < 0) throw new ChatStoreError(400, '"after" is not a version.');
    return value;
  };
  const conv = /^\/api\/v1\/chats\/([\w.:-]{1,128})\/messages$/.exec(path)?.[1];

  try {
    if (path === '/api/v1/chats' && method === 'GET') {
      send(200, { ...store.state(), ...CAN });
    } else if (path === '/api/v1/chats/setup' && method === 'POST') {
      const { enabled } = await params.readBody(1024);
      if (typeof enabled !== 'boolean') throw new ChatStoreError(400, '"enabled" must be true or false.');
      send(200, store.setEnabled(enabled));
    } else if (path === '/api/v1/chats/setup' && method === 'DELETE') {
      send(200, store.deleteAll());
    } else if (path === '/api/v1/chats/changes' && method === 'GET') {
      send(200, store.changes(after()));
    } else if (conv && method === 'GET') {
      send(200, store.messages(conv, after()));
    } else if (path === '/api/v1/chats/push' && method === 'POST') {
      const body = await params.readBody(MAX_CHAT_BODY_BYTES);
      if (typeof body.store !== 'string' || !Array.isArray(body.rows)) throw new ChatStoreError(400, 'A change is not readable.');
      send(200, store.push(body.store, body.rows as PushRow[]));
    } else if (path === '/api/v1/chats/write' && method === 'POST') {
      const body = await params.readBody(MAX_CHAT_BODY_BYTES);
      if (typeof body.store !== 'string' || typeof body.id !== 'string' || !Array.isArray(body.ops)) throw new ChatStoreError(400, 'A change is not readable.');
      send(200, store.write(body.store, body.id, body.ops as WriteOp[]));
    } else if (path === '/api/v1/chats/texts' && method === 'POST') {
      // POST, so that what is searched for is in no address
      const { convs, find, from, limit, to } = await params.readBody(4 * 1024 * 1024);
      const isNumber = (value: unknown) => value === undefined || (typeof value === 'number' && Number.isFinite(value));
      const ok =
        (convs === undefined || (Array.isArray(convs) && convs.every((id) => typeof id === 'string'))) &&
        (find === undefined || (typeof find === 'string' && find !== '')) && [from, limit, to].every(isNumber);
      if (!ok) throw new ChatStoreError(400, 'The search is not readable.');
      send(200, store.texts({ convs, find, from, limit, to } as TextQuery));
    } else if (path === '/api/v1/chats/events' && method === 'GET') {
      res.writeHead(200, {
        'Cache-Control': 'no-cache, no-transform',
        Connection: 'keep-alive',
        'Content-Type': 'text/event-stream; charset=utf-8',
      });
      res.flushHeaders?.();
      streams.add(res);
      const unsubscribe = store.subscribe((state) => res.write(`data: ${JSON.stringify({ ...state, ...CAN })}\n\n`));
      const heartbeat = setInterval(() => res.write(': heartbeat\n\n'), 15_000);
      heartbeat.unref();
      req.on('close', () => {
        clearInterval(heartbeat);
        streams.delete(res);
        unsubscribe();
      });
    } else {
      send(404, { error: 'Not found' });
    }
  } catch (error) {
    if (error instanceof ChatStoreError) send(error.status, { error: error.message });
    // never the reason itself: it could quote a chat
    else send(/too large/.test(String(error)) ? 413 : 400, { error: 'The chats could not be read or written.' });
  }
  return true;
}
