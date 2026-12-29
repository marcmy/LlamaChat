import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

/**
 * Windows DPAPI (CurrentUser) encrypted secret store.
 *
 * Security invariants:
 * - Only DPAPI-protected base64 ciphertext is written to <dataDir>/secrets.dpapi.json.
 * - Secret values are NEVER returned by HTTP APIs, written to logs, embedded in prompts,
 *   stored in SQLite, or included in exports.
 * - Existing User/Process environment variables are recognized read-only as fallback.
 */
export class SecretStore {
  readonly filePath: string;
  private blobs: Record<string, string> = {};
  private readonly plainCache = new Map<string, string>();
  private readonly knownValues = new Set<string>();

  constructor(dataDir: string) {
    this.filePath = path.join(dataDir, 'secrets.dpapi.json');
    this.load();
  }

  private load(): void {
    try {
      if (!fs.existsSync(this.filePath)) return;
      const parsed = JSON.parse(fs.readFileSync(this.filePath, 'utf8')) as Record<string, unknown>;
      const next: Record<string, string> = {};
      for (const [k, v] of Object.entries(parsed)) {
        if (/^[A-Z0-9_]{2,80}$/.test(k) && typeof v === 'string' && v.trim()) {
          next[k] = v.trim();
        }
      }
      this.blobs = next;
    } catch {
      this.blobs = {};
    }
  }

  private save(): void {
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
    const tmp = `${this.filePath}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(this.blobs, null, 2), 'utf8');
    fs.renameSync(tmp, this.filePath);
  }

  private dpapiProtect(plaintext: string): string {
    if (process.platform !== 'win32') {
      throw new Error('DPAPI secret encryption is only supported on Windows.');
    }
    const b64In = Buffer.from(plaintext, 'utf8').toString('base64');
    const ps = [
      'Add-Type -AssemblyName System.Security;',
      `$raw = [Convert]::FromBase64String($env:LLAMA_SECRET_IN);`,
      '$enc = [System.Security.Cryptography.ProtectedData]::Protect($raw, $null, [System.Security.Cryptography.DataProtectionScope]::CurrentUser);',
      '[Convert]::ToBase64String($enc);',
    ].join(' ');
    const out = execFileSync(
      'powershell.exe',
      ['-NoProfile', '-NonInteractive', '-Command', ps],
      {
        env: { ...process.env, LLAMA_SECRET_IN: b64In },
        encoding: 'utf8',
        windowsHide: true,
        timeout: 8000,
      }
    ).trim();
    if (!out) throw new Error('DPAPI Protect returned empty output.');
    return out;
  }

  private dpapiUnprotect(blobBase64: string): string | null {
    if (process.platform !== 'win32') return null;
    try {
      const ps = [
        'Add-Type -AssemblyName System.Security;',
        `$enc = [Convert]::FromBase64String($env:LLAMA_SECRET_BLOB);`,
        '$dec = [System.Security.Cryptography.ProtectedData]::Unprotect($enc, $null, [System.Security.Cryptography.DataProtectionScope]::CurrentUser);',
        '[Convert]::ToBase64String($dec);',
      ].join(' ');
      const out = execFileSync(
        'powershell.exe',
        ['-NoProfile', '-NonInteractive', '-Command', ps],
        {
          env: { ...process.env, LLAMA_SECRET_BLOB: blobBase64 },
          encoding: 'utf8',
          windowsHide: true,
          timeout: 8000,
        }
      ).trim();
      if (!out) return null;
      return Buffer.from(out, 'base64').toString('utf8');
    } catch {
      return null;
    }
  }

  private validateKey(key: string): string {
    const norm = key.trim().toUpperCase();
    if (!/^[A-Z0-9_]{2,80}$/.test(norm)) {
      throw new Error(`Invalid secret key name: ${key}`);
    }
    return norm;
  }

  hasSecret(key: string): boolean {
    const norm = this.validateKey(key);
    if (Object.prototype.hasOwnProperty.call(this.blobs, norm)) return true;
    const envVal = process.env[norm];
    if (typeof envVal === 'string' && envVal.trim().length > 0) return true;
    return false;
  }

  sourceOf(key: string): 'dpapi' | 'env' | 'missing' {
    const norm = this.validateKey(key);
    if (Object.prototype.hasOwnProperty.call(this.blobs, norm)) return 'dpapi';
    const envVal = process.env[norm];
    if (typeof envVal === 'string' && envVal.trim().length > 0) return 'env';
    return 'missing';
  }

  getSecret(key: string): string | null {
    const norm = this.validateKey(key);
    if (this.plainCache.has(norm)) return this.plainCache.get(norm)!;
    if (Object.prototype.hasOwnProperty.call(this.blobs, norm)) {
      const dec = this.dpapiUnprotect(this.blobs[norm]);
      if (dec) {
        this.plainCache.set(norm, dec);
        if (dec.length >= 8) this.knownValues.add(dec);
        return dec;
      }
      return null;
    }
    const envVal = process.env[norm];
    if (typeof envVal === 'string' && envVal.trim().length > 0) {
      if (envVal.trim().length >= 8) this.knownValues.add(envVal.trim());
      return envVal.trim();
    }
    return null;
  }

  setSecret(key: string, value: string): void {
    const norm = this.validateKey(key);
    const trimmed = value.trim();
    if (!trimmed) throw new Error('Secret value cannot be empty.');
    const protectedBlob = this.dpapiProtect(trimmed);
    this.blobs[norm] = protectedBlob;
    this.plainCache.set(norm, trimmed);
    if (trimmed.length >= 8) this.knownValues.add(trimmed);
    this.save();
  }

  deleteSecret(key: string): boolean {
    const norm = this.validateKey(key);
    this.plainCache.delete(norm);
    if (!Object.prototype.hasOwnProperty.call(this.blobs, norm)) return false;
    delete this.blobs[norm];
    this.save();
    return true;
  }

  /** Known plaintext values held in memory so loggers can scrub them defensively. */
  activeSecretValuesForRedaction(): string[] {
    return [...this.knownValues];
  }
}
