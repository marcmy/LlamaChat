import { execFileSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { HfBrokerError, type HfCredential, type HfVault } from './hf-broker.ts';

const MAX_FILE = 256 * 1024;
function validCredential(value: unknown): value is HfCredential {
  if (!value || typeof value !== 'object') return false;
  const x = value as HfCredential;
  return typeof x.id === 'string' && x.id.length > 0 && x.id.length <= 128 &&
    (x.kind === 'pat' || x.kind === 'oauth') && typeof x.accessToken === 'string' &&
    x.accessToken.length > 0 && x.accessToken.length <= 16_384 &&
    (x.refreshToken === undefined || typeof x.refreshToken === 'string' && x.refreshToken.length <= 16_384) &&
    (x.expiresAt === undefined || Number.isFinite(x.expiresAt)) &&
    (x.scope === undefined || typeof x.scope === 'string' && x.scope.length <= 4096) &&
    (x.kind !== 'oauth' || typeof x.clientId === 'string' && x.clientId.length > 0 && x.clientId.length <= 1024) &&
    Boolean(x.user && typeof x.user.name === 'string' && x.user.name.length > 0 && x.user.name.length <= 256);
}
/** Windows CurrentUser DPAPI, isolated from the generic provider secret/env fallback.
 * Plaintext travels only over the child pipe, not its command line or environment.
 */
function dpapi(input: Buffer, operation: 'Protect' | 'Unprotect'): Buffer {
  const script = [
    '$ErrorActionPreference = "Stop";',
    'Add-Type -AssemblyName System.Security;',
    '$raw = [Convert]::FromBase64String([Console]::In.ReadToEnd().Trim());',
    `$result = [System.Security.Cryptography.ProtectedData]::${operation}($raw, $null, [System.Security.Cryptography.DataProtectionScope]::CurrentUser);`,
    '[Console]::Out.Write([Convert]::ToBase64String($result));'
  ].join(' ');
  try {
    const output = execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], {
      input: input.toString('base64'), encoding: 'utf8', windowsHide: true, timeout: 8000, maxBuffer: MAX_FILE,
      stdio: ['pipe', 'pipe', 'pipe']
    }).trim();
    if (!output) throw new Error('empty DPAPI result');
    return Buffer.from(output, 'base64');
  } catch {
    throw new HfBrokerError('vault_failed');
  }
}
export function createHfVault(dataDir: string): HfVault {
  const file = path.join(dataDir, 'hf-credentials.dpapi');
  const available = process.platform === 'win32';
  return {
    available,
    read() {
      if (!available) return null;
      try {
        let info: fs.Stats;
        try { info = fs.statSync(file); } catch (error) {
          if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') return null;
          throw error;
        }
        if (!info.isFile() || info.size > MAX_FILE) throw new Error('invalid vault');
        const raw = fs.readFileSync(file, 'utf8');
        const decoded: unknown = JSON.parse(dpapi(Buffer.from(raw, 'base64'), 'Unprotect').toString('utf8'));
        if (!validCredential(decoded)) throw new Error('invalid vault record');
        return decoded;
      } catch { throw new HfBrokerError('vault_failed'); }
    },
    write(record) {
      if (!available) throw new HfBrokerError('vault_unavailable');
      if (!validCredential(record)) throw new HfBrokerError('vault_failed');
      const encrypted = dpapi(Buffer.from(JSON.stringify(record), 'utf8'), 'Protect').toString('base64');
      const tmp = file + '.' + randomBytes(12).toString('hex') + '.tmp';
      let fd: number | undefined;
      try {
        fs.mkdirSync(dataDir, { recursive: true, mode: 0o700 });
        fd = fs.openSync(tmp, 'wx', 0o600);
        fs.writeFileSync(fd, encrypted, 'utf8');
        fs.fsyncSync(fd);
        fs.closeSync(fd);
        fd = undefined;
        fs.renameSync(tmp, file);
      } catch {
        if (fd !== undefined) try { fs.closeSync(fd); } catch {}
        try { fs.unlinkSync(tmp); } catch {}
        throw new HfBrokerError('vault_failed');
      }
    },
    clear() {
      if (!available) return;
      try { fs.unlinkSync(file); }
      catch (error) {
        if ((error as NodeJS.ErrnoException)?.code !== 'ENOENT') throw new HfBrokerError('vault_failed');
      }
    }
  };
}
