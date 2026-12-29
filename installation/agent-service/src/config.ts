import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { redactSensitiveText, setDynamicSecretProvider } from './artifacts.ts';
import type { ServiceConfig } from './types.ts';

const MAX_LOG_BYTES = 2 * 1024 * 1024;
const MAX_LOG_ARCHIVES = 3;

export function parseServiceConfig(
  argv: string[] = process.argv.slice(2),
  env: NodeJS.ProcessEnv = process.env
): ServiceConfig {
  let port = Number.parseInt(env.AGENT_PORT ?? '8081', 10);
  let llamaUrl = (env.LLAMA_SERVER_URL ?? 'http://127.0.0.1:8080').replace(/\/+$/, '');
  let dataDir =
    env.AGENT_DATA_DIR ||
    path.join(env.LOCALAPPDATA || os.homedir(), 'llama-cpp-agent');
  let storageQuotaBytes = Number.parseInt(
    env.AGENT_STORAGE_QUOTA_BYTES ?? String(512 * 1024 * 1024),
    10
  );

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--port' && argv[i + 1]) {
      port = Number.parseInt(argv[++i], 10);
    } else if (arg === '--data-dir' && argv[i + 1]) {
      dataDir = argv[++i];
    } else if (arg === '--llama-url' && argv[i + 1]) {
      llamaUrl = argv[++i].replace(/\/+$/, '');
    } else if (arg === '--storage-quota-bytes' && argv[i + 1]) {
      storageQuotaBytes = Number.parseInt(argv[++i], 10);
    }
  }

  if (!Number.isFinite(port) || port < 0 || port > 65535) {
    throw new Error(`Invalid port: ${port}`);
  }
  if (!Number.isFinite(storageQuotaBytes) || storageQuotaBytes < 16) {
    throw new Error(`Invalid storage quota bytes: ${storageQuotaBytes}`);
  }

  const resolvedDataDir = path.resolve(dataDir);
  const llamaOrigin = new URL(llamaUrl);
  const llamaPort = llamaOrigin.port || (llamaOrigin.protocol === 'https:' ? '443' : '80');
  if (
    port > 0 &&
    (llamaOrigin.hostname === '127.0.0.1' || llamaOrigin.hostname === 'localhost') &&
    Number(llamaPort) === port
  ) {
    throw new Error(
      `Refusing self-loop configuration: LlamaUrl (${llamaUrl}) points to Agent Service's own port (${port}).`
    );
  }

  const origins = new Set<string>([
    `http://127.0.0.1:${llamaPort}`,
    `http://localhost:${llamaPort}`,
    'http://127.0.0.1:8080',
    'http://localhost:8080',
  ]);
  if (port > 0) {
    origins.add(`http://127.0.0.1:${port}`);
    origins.add(`http://localhost:${port}`);
  }
  if (env.AGENT_ALLOWED_ORIGINS) {
    for (const raw of env.AGENT_ALLOWED_ORIGINS.split(',')) {
      const trimmed = raw.trim();
      if (/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/i.test(trimmed)) {
        origins.add(trimmed.toLowerCase());
      }
    }
  }

  return {
    host: '127.0.0.1',
    port,
    llamaUrl,
    dataDir: resolvedDataDir,
    artifactsDir: path.join(resolvedDataDir, 'artifacts'),
    proxyArtifactsDir: env.MCP_PROXY_ARTIFACT_DIR || path.join(resolvedDataDir, 'proxy-artifacts'),
    attachmentsDir: path.join(resolvedDataDir, 'attachments'),
    logsDir: path.join(resolvedDataDir, 'logs'),
    dbPath: path.join(resolvedDataDir, 'agent.db'),
    tokenPath: path.join(resolvedDataDir, 'session.token'),
    lockPath: path.join(resolvedDataDir, 'service.lock'),
    storageQuotaBytes,
    allowedOrigins: [...origins],
    instanceId: `svc_${process.pid}_${crypto.randomBytes(4).toString('hex')}`,
  };
}

export function ensureUserDataDirs(cfg: ServiceConfig): void {
  fs.mkdirSync(cfg.dataDir, { recursive: true });
  fs.mkdirSync(cfg.artifactsDir, { recursive: true });
  fs.mkdirSync(cfg.proxyArtifactsDir, { recursive: true });
  fs.mkdirSync(cfg.attachmentsDir, { recursive: true });
  fs.mkdirSync(cfg.logsDir, { recursive: true });

  // Restrict per-user data dir ACLs on Windows unconditionally (SEC-009)
  if (process.platform === 'win32' && !cfg.dataDir.toLowerCase().includes('\\temp\\')) {
    try {
      const domain = envStr('USERDOMAIN');
      const user = os.userInfo().username;
      const principal = domain ? `${domain}\\${user}` : user;
      if (user) {
        execFileSync(
          'icacls.exe',
          [
            cfg.dataDir,
            '/inheritance:r',
            '/grant:r',
            `${principal}:(OI)(CI)F`,
            '*S-1-5-18:(OI)(CI)F',
            '*S-1-5-32-544:(OI)(CI)F',
          ],
          { stdio: 'ignore', timeout: 5000 }
        );
      }
    } catch (err) {
      process.stderr.write(
        `[llama-agent-service] Warning: failed to apply NTFS ACLs to ${cfg.dataDir}: ${err instanceof Error ? err.message : String(err)}\n`
      );
    }
  }
}

function envStr(key: string): string {
  return (process.env[key] ?? '').trim();
}

const MINIMAL_SUBPROCESS_ENV_KEYS = new Set([
  'PATH',
  'PATHEXT',
  'SYSTEMROOT',
  'SYSTEMDRIVE',
  'WINDIR',
  'COMSPEC',
  'TEMP',
  'TMP',
  'USERPROFILE',
  'HOME',
  'HOMEDRIVE',
  'HOMEPATH',
  'LOCALAPPDATA',
  'APPDATA',
  'PROGRAMDATA',
  'PROGRAMFILES',
  'PROGRAMFILES(X86)',
  'COMMONPROGRAMFILES',
  'COMMONPROGRAMFILES(X86)',
  'NUMBER_OF_PROCESSORS',
  'PROCESSOR_ARCHITECTURE',
  'PROCESSOR_IDENTIFIER',
  'OS',
  'LANG',
  'LC_ALL',
  'TERM',
  'PYTHONIOENCODING',
  'PYTHONUTF8',
  'PYTHONNOUSERSITE',
]);

/** Build a minimal allowlisted subprocess env so API keys/tokens never leak (SEC-008). */
export function buildMinimalSubprocessEnv(extra: Record<string, string> = {}): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v === undefined) continue;
    if (MINIMAL_SUBPROCESS_ENV_KEYS.has(k.toUpperCase())) {
      out[k] = v;
    }
  }
  for (const [k, v] of Object.entries(extra)) {
    out[k] = v;
  }
  return out;
}

export { setDynamicSecretProvider };

export function loadOrCreateSessionToken(tokenPath: string): string {
  if (fs.existsSync(tokenPath)) {
    const existing = fs.readFileSync(tokenPath, 'utf8').trim();
    if (/^[a-f0-9]{64}$/i.test(existing)) {
      return existing;
    }
  }
  const token = crypto.randomBytes(32).toString('hex');
  fs.writeFileSync(tokenPath, token, { encoding: 'utf8', mode: 0o600 });
  return token;
}

function isPidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    const code = (err as NodeJS.ErrnoException)?.code;
    return code === 'EPERM';
  }
}

export function acquireServiceLock(lockPath: string, port: number): void {
  if (fs.existsSync(lockPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(lockPath, 'utf8')) as { pid?: number; port?: number };
      if (parsed.pid && parsed.pid !== process.pid && isPidAlive(parsed.pid)) {
        throw new Error(
          `Another llama-agent-service instance is already running (PID ${parsed.pid}, port ${parsed.port ?? '?'}).`
        );
      }
    } catch (err) {
      if (err instanceof Error && err.message.includes('already running')) {
        throw err;
      }
    }
  }
  const payload = JSON.stringify({
    pid: process.pid,
    port,
    startedAt: new Date().toISOString(),
  });
  fs.writeFileSync(lockPath, payload, 'utf8');
}

export function updateServiceLockPort(lockPath: string, port: number): void {
  try {
    const payload = JSON.stringify({
      pid: process.pid,
      port,
      startedAt: new Date().toISOString(),
    });
    fs.writeFileSync(lockPath, payload, 'utf8');
  } catch {
    // ignore
  }
}

export function releaseServiceLock(lockPath: string): void {
  try {
    if (!fs.existsSync(lockPath)) return;
    const parsed = JSON.parse(fs.readFileSync(lockPath, 'utf8')) as { pid?: number };
    if (parsed.pid === process.pid) {
      fs.unlinkSync(lockPath);
    }
  } catch {
    // ignore
  }
}

export interface RedactedLogger {
  info(msg: string, extra?: Record<string, unknown>): void;
  warn(msg: string, extra?: Record<string, unknown>): void;
  error(msg: string, extra?: Record<string, unknown>): void;
}

export function createLogger(
  logsDir: string,
  secretsToRedact: string[] | (() => string[])
): RedactedLogger {
  const logFile = path.join(logsDir, 'agent-service.log');

  function redact(text: string): string {
    let out = redactSensitiveText(text).text;
    const rawSecrets = typeof secretsToRedact === 'function' ? secretsToRedact() : secretsToRedact;
    for (const secret of rawSecrets) {
      if (secret && secret.length >= 8 && out.includes(secret)) {
        out = out.split(secret).join('[REDACTED]');
      }
    }
    return out;
  }

  function rotateIfNeeded(): void {
    try {
      if (!fs.existsSync(logFile)) return;
      const stat = fs.statSync(logFile);
      if (stat.size < MAX_LOG_BYTES) return;
      for (let i = MAX_LOG_ARCHIVES; i >= 1; i--) {
        const src = i === 1 ? logFile : `${logFile}.${i - 1}`;
        const dst = `${logFile}.${i}`;
        if (fs.existsSync(src)) {
          fs.renameSync(src, dst);
        }
      }
    } catch {
      // ignore log rotation error
    }
  }

  function write(level: string, msg: string, extra?: Record<string, unknown>): void {
    rotateIfNeeded();
    const payload = extra ? ` ${JSON.stringify(extra)}` : '';
    const line = `${new Date().toISOString()} [${level}] ${redact(msg + payload)}\n`;
    try {
      fs.appendFileSync(logFile, line, 'utf8');
    } catch {
      // ignore
    }
  }

  return {
    info: (msg, extra) => write('INFO', msg, extra),
    warn: (msg, extra) => write('WARN', msg, extra),
    error: (msg, extra) => write('ERROR', msg, extra),
  };
}
