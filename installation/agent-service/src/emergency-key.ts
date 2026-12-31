import { spawn, type ChildProcess } from 'node:child_process';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { buildMinimalSubprocessEnv } from './config.ts';

const DESKTOP_DIR = path.resolve(import.meta.dirname, '..', '..', 'mcp-computer-use');
const RESTART_DELAYS_MS = [1_000, 5_000, 30_000];

export type EmergencyKeyState = 'off' | 'starting' | 'ready' | 'taken' | 'failed';

function startListener(latchPath: string): ChildProcess {
  return spawn(path.join(DESKTOP_DIR, '.venv', 'Scripts', 'python.exe'), ['-B', path.join(DESKTOP_DIR, 'estop_listener.py')], {
    env: buildMinimalSubprocessEnv({ AGENT_EMERGENCY_STOP_FILE: latchPath }),
    stdio: ['pipe', 'pipe', 'ignore'],
    windowsHide: true,
  });
}

/**
 * Ctrl+Alt+Shift+Esc from anywhere. The listener itself stops desktop input, so that works even while this service
 * is busy; `onPress` then cancels the runs. It is started again when it ends, because a stop key must not go missing.
 */
export class EmergencyKey {
  state: EmergencyKeyState = 'off';
  private child: ChildProcess | null = null;
  private restarts = 0;
  private timer: NodeJS.Timeout | undefined;
  private readonly params: {
    latchPath: string;
    onPress: () => void;
    onState?: (state: EmergencyKeyState) => void;
    restartDelaysMs?: number[];
    start?: (latchPath: string) => ChildProcess;
  };

  constructor(params: EmergencyKey['params']) {
    this.params = params;
  }

  start(): void {
    if (this.child) return;
    this.tell('starting');
    const child = (this.params.start ?? startListener)(this.params.latchPath);
    this.child = child;
    let taken = false;
    if (child.stdout) {
      createInterface({ input: child.stdout }).on('line', (line) => {
        if (this.child !== child) return;
        let event: { event?: string; reason?: string };
        try {
          event = JSON.parse(line);
        } catch {
          return;
        }
        if (event.event === 'ready') {
          this.restarts = 0;
          this.tell('ready');
        } else if (event.event === 'press') {
          this.params.onPress();
        } else if (event.event === 'failed') {
          taken = event.reason === 'taken';
        }
      });
    }
    const ended = () => {
      if (this.child !== child) return;
      this.child = null;
      this.tell(taken ? 'taken' : 'failed');
      const delays = this.params.restartDelaysMs ?? RESTART_DELAYS_MS;
      this.timer = setTimeout(() => this.start(), delays[Math.min(this.restarts++, delays.length - 1)]);
      this.timer.unref();
    };
    child.stdin?.on('error', () => {});
    child.once('error', ended);
    child.once('close', ended);
  }

  stop(): void {
    clearTimeout(this.timer);
    const child = this.child;
    this.child = null;
    this.state = 'off';
    child?.stdin?.end();
  }

  private tell(state: EmergencyKeyState): void {
    if (this.state === state) return;
    this.state = state;
    this.params.onState?.(state);
  }
}
