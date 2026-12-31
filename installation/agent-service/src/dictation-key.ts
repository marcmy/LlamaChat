import { spawn, type ChildProcess } from 'node:child_process';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

/** ready, press, release, hold and failed come from the listener; replaced means another page took over. */
export interface DictationKeyEvent {
  event: 'ready' | 'press' | 'release' | 'hold' | 'failed' | 'replaced';
  key?: string;
  reason?: string;
}

const FROM_LISTENER = new Set(['ready', 'press', 'release', 'hold', 'failed']);
const DESKTOP_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'mcp-computer-use');

export const DICTATION_KEY_PATTERN = /^(f([1-9]|1[013-9]|2[0-4])|insert|pause|scrolllock)$/;

function startListener(key: string): ChildProcess {
  return spawn(path.join(DESKTOP_DIR, '.venv', 'Scripts', 'python.exe'), ['-B', path.join(DESKTOP_DIR, 'hotkey_listener.py'), key], {
    stdio: ['pipe', 'pipe', 'ignore'],
    windowsHide: true,
  });
}

/**
 * Passes the user's dictation key on to one page, the one that asked last. The key is only taken
 * from the other programs while a page wants it.
 */
export class DictationKey {
  private current: { key: string; send: (ev: DictationKeyEvent) => void; child: ChildProcess } | null = null;
  private readonly start: (key: string) => ChildProcess;

  constructor(start: (key: string) => ChildProcess = startListener) {
    this.start = start;
  }

  subscribe(key: string, send: (ev: DictationKeyEvent) => void): () => void {
    const before = this.current;
    this.stop();
    before?.send({ event: 'replaced' });

    const child = this.start(key);
    const mine = { key, send, child };
    this.current = mine;
    const tell = (ev: DictationKeyEvent) => {
      if (this.current === mine) send(ev);
    };
    const ended = () => {
      if (this.current !== mine) return;
      this.current = null;
      send({ event: 'failed', reason: 'stopped' });
    };
    let failed = false;

    if (child.stdout) {
      createInterface({ input: child.stdout }).on('line', (line) => {
        try {
          const ev = JSON.parse(line) as DictationKeyEvent;
          if (!FROM_LISTENER.has(ev.event)) return;
          failed ||= ev.event === 'failed';
          tell({ event: ev.event, ...(ev.key ? { key: ev.key } : {}), ...(ev.reason ? { reason: ev.reason } : {}) });
        } catch {
          // not one of its messages
        }
      });
    }
    child.stdin?.on('error', () => {});
    child.once('error', ended);
    // `close` comes after the last line was read, so a reason it gave is not lost
    child.once('close', () => {
      if (failed && this.current === mine) this.current = null;
      else ended();
    });

    return () => {
      if (this.current === mine) this.stop();
    };
  }

  /** Gives the key back: the listener ends when its input closes. */
  stop(): void {
    const child = this.current?.child;
    this.current = null;
    child?.stdin?.end();
  }
}
