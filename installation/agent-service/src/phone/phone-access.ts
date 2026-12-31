import { fork, type ChildProcess } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { buildMinimalSubprocessEnv, type RedactedLogger } from '../config.ts';
import { createGateCertificate, type GateCertificate } from './certificate.ts';
import type { FromGate, ToGate } from './gate-process.ts';
import { IDLE_LIMIT_MS, MAX_DEVICES, sha256, type PhoneDevice } from './gate.ts';

/** Turns the phone gate on and off, and keeps what has to last: the switch, the phones, the certificate. */

export interface HomeNetwork {
  address: string;
  name: string;
  netmask: string;
}

export interface PhoneStatus {
  enabled: boolean;
  state: 'off' | 'starting' | 'on' | 'no-network' | 'failed';
  error: string | null;
  url: string | null;
  networks: Array<{ address: string; name: string }>;
  devices: Array<{ id: string; name: string; addedAt: number; lastSeenAt: number }>;
  pairing: { code: string; expiresAt: number } | null;
  /** Why the last code is gone, until the next one. */
  pairingEnded: 'paired' | 'tries' | null;
}

interface Saved {
  enabled: boolean;
  /** The network address the user picked; without one the first home network is used. */
  address: string | null;
  devices: PhoneDevice[];
}

const PORT = 8443;
const PAIRING_MS = 5 * 60 * 1000;
const WATCH_MS = 30_000;
const RENEW_BEFORE_MS = 30 * 24 * 60 * 60 * 1000;
const RESTART_DELAYS_MS = [1_000, 5_000, 30_000];
const PRIVATE = /^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/;
const NOT_HOME = /vpn|virtual|vethernet|wsl|vmware|hyper-v|\btap\b|\btun\b|tailscale|zerotier|wireguard|docker/i;

/** Private networks on a real adapter: a VPN's or a virtual machine's network is not the home. */
export function homeNetworks(interfaces = os.networkInterfaces()): HomeNetwork[] {
  return Object.entries(interfaces).flatMap(([name, entries]) =>
    (entries ?? [])
      .filter((entry) => entry.family === 'IPv4' && !entry.internal && PRIVATE.test(entry.address))
      .filter((entry) => entry.netmask !== '255.255.255.255' && entry.mac !== '00:00:00:00:00:00' && !NOT_HOME.test(name))
      .map(({ address, netmask }) => ({ address, name, netmask }))
  );
}

/** A reason the settings page may show; any other error could name a file or a folder. */
export class PhoneAccessError extends Error {}

export class PhoneAccess {
  private child: ChildProcess | null = null;
  private error: string | null = null;
  private pairing: { code: string; expiresAt: number } | null = null;
  private pairingEnded: 'paired' | 'tries' | null = null;
  private restarts = 0;
  private restartTimer: NodeJS.Timeout | undefined;
  private running: { address: string; port: number } | null = null;
  private saved: Saved;
  private starting: HomeNetwork | null = null;
  private watchTimer: NodeJS.Timeout | undefined;
  private readonly dir: string;
  private readonly params: {
    agentUrl: string;
    dataDir: string;
    logger: RedactedLogger;
    networks?: () => HomeNetwork[];
    port?: number;
    routerUrl: string;
  };

  constructor(params: PhoneAccess['params']) {
    this.params = params;
    this.dir = path.join(params.dataDir, 'phone');
    this.saved = this.load();
  }

  /** Opens the gate again when it was on the last time. */
  resume(): void {
    if (this.saved.enabled) this.open();
  }

  stop(): void {
    this.close();
  }

  status(): PhoneStatus {
    if (this.pairing && this.pairing.expiresAt < Date.now()) this.pairing = null;
    const { enabled } = this.saved;
    return {
      devices: this.liveDevices().map(({ addedAt, id, lastSeenAt, name }) => ({ addedAt, id, lastSeenAt, name })),
      enabled,
      error: this.error,
      networks: this.networks().map(({ address, name }) => ({ address, name })),
      pairing: this.pairing,
      pairingEnded: this.pairingEnded,
      state: !enabled ? 'off' : this.running ? 'on' : this.starting ? 'starting' : this.error ? 'failed' : 'no-network',
      url: this.running ? `https://${this.running.address}:${this.running.port}` : null,
    };
  }

  setEnabled(enabled: boolean, address?: string): PhoneStatus {
    if (address !== undefined && !this.networks().some((network) => network.address === address)) {
      throw new PhoneAccessError('This PC does not have that network address.');
    }
    this.saved = { ...this.saved, address: address ?? this.saved.address, enabled };
    this.save();
    this.close();
    this.params.logger.info(`Phone access turned ${enabled ? 'on' : 'off'}`);
    if (enabled) this.open();
    return this.status();
  }

  startPairing(): PhoneStatus {
    if (!this.running) throw new PhoneAccessError('Phone access is not on.');
    if (this.liveDevices().length >= MAX_DEVICES) throw new PhoneAccessError(`There are ${MAX_DEVICES} phones already. Remove one first.`);
    const code = String(crypto.randomInt(0, 100_000_000)).padStart(8, '0');
    this.pairing = { code, expiresAt: Date.now() + PAIRING_MS };
    this.pairingEnded = null;
    this.tell({ pairing: { codeHash: sha256(code), expiresAt: this.pairing.expiresAt }, type: 'pairing' });
    return this.status();
  }

  cancelPairing(): PhoneStatus {
    this.pairing = null;
    this.tell({ pairing: null, type: 'pairing' });
    return this.status();
  }

  removeDevice(id: string): PhoneStatus {
    this.saved = { ...this.saved, devices: this.saved.devices.filter((device) => device.id !== id) };
    this.save();
    this.tell({ id, type: 'remove' });
    this.params.logger.info('A phone was removed');
    return this.status();
  }

  private networks(): HomeNetwork[] {
    return (this.params.networks ?? homeNetworks)();
  }

  private liveDevices(): PhoneDevice[] {
    return this.saved.devices.filter((device) => Date.now() - device.lastSeenAt <= IDLE_LIMIT_MS);
  }

  private chosenNetwork(): HomeNetwork | null {
    const all = this.networks();
    return all.find((network) => network.address === this.saved.address) ?? all[0] ?? null;
  }

  private open(): void {
    // the router gives this PC another address, a cable is pulled, the PC wakes up elsewhere
    clearInterval(this.watchTimer);
    this.watchTimer = setInterval(() => this.follow(), WATCH_MS);
    this.watchTimer.unref();
    this.follow();
  }

  private follow(): void {
    const network = this.chosenNetwork();
    const current = this.running?.address ?? this.starting?.address;
    if (network?.address === current) return;
    if (this.restartTimer && network) return;
    this.closeGate();
    this.error = null;
    if (network) this.start(network);
  }

  private start(network: HomeNetwork): void {
    let certificate: GateCertificate;
    try {
      certificate = this.certificateFor(network.address);
    } catch (error) {
      this.error = 'The certificate could not be made.';
      this.params.logger.error('Phone gate certificate', { error: String(error) });
      return;
    }
    const here = import.meta.dirname;
    const child = fork(path.join(here, 'gate-process.ts'), [], {
      env: buildMinimalSubprocessEnv(),
      // reads its own source, talks to the network, and nothing else on this PC
      execArgv: ['--permission', `--allow-fs-read=${here}${path.sep}*`, '--allow-net', '--disable-warning=ExperimentalWarning'],
      stdio: ['ignore', 'ignore', 'ignore', 'ipc'],
      windowsHide: true,
    });
    this.child = child;
    this.starting = network;
    child.on('message', (message: FromGate) => {
      if (this.child === child) this.hear(message, network);
    });
    child.on('error', () => {});
    child.on('exit', (code) => {
      if (this.child !== child) return;
      this.child = this.running = this.starting = this.pairing = null;
      this.params.logger.warn('Phone gate ended', { code });
      this.error ??= 'The phone gate stopped.';
      const delay = RESTART_DELAYS_MS[Math.min(this.restarts++, RESTART_DELAYS_MS.length - 1)];
      this.restartTimer = setTimeout(() => {
        this.restartTimer = undefined;
        this.follow();
      }, delay);
      this.restartTimer.unref();
    });
    const { ca, cert, key, names } = certificate;
    this.tell({
      address: network.address,
      agentUrl: this.params.agentUrl,
      ca,
      cert,
      devices: this.liveDevices(),
      key,
      names: names.filter((name) => !/^[\d.]+$/.test(name)),
      netmask: network.netmask,
      port: this.params.port ?? PORT,
      routerUrl: this.params.routerUrl,
      type: 'start',
    });
  }

  private hear(message: FromGate, network: HomeNetwork): void {
    if (message.type === 'ready') {
      this.running = { address: network.address, port: message.port };
      this.starting = null;
      this.error = null;
      this.restarts = 0;
      this.params.logger.info('Phone gate is open', { port: message.port });
    } else if (message.type === 'failed') {
      this.error =
        message.code === 'EADDRINUSE'
          ? `Another program uses port ${this.params.port ?? PORT}.`
          : `The phone gate could not start (${message.code}).`;
    } else if (message.type === 'paired') {
      this.saved = { ...this.saved, devices: [...this.liveDevices(), message.device] };
      this.save();
      this.params.logger.info('A phone was paired');
    } else if (message.type === 'pairing-ended') {
      this.pairing = null;
      this.pairingEnded = message.reason;
    } else if (message.type === 'seen') {
      const device = this.saved.devices.find((entry) => entry.id === message.id);
      if (device) device.lastSeenAt = message.at;
      this.save();
    } else {
      this.params.logger.warn('Phone gate', { problem: message.message });
    }
  }

  private tell(message: ToGate): void {
    if (this.child?.connected) this.child.send(message, () => {});
  }

  private close(): void {
    clearInterval(this.watchTimer);
    this.closeGate();
    this.error = null;
    this.restarts = 0;
  }

  private closeGate(): void {
    clearTimeout(this.restartTimer);
    this.restartTimer = undefined;
    const child = this.child;
    this.child = this.running = this.starting = this.pairing = null;
    child?.kill();
  }

  private certificateFor(address: string): GateCertificate {
    const file = path.join(this.dir, 'certificate.json');
    try {
      const kept = JSON.parse(fs.readFileSync(file, 'utf8')) as GateCertificate;
      if (kept.names.includes(address) && kept.expiresAt - Date.now() > RENEW_BEFORE_MS && kept.ca && kept.cert && kept.key) return kept;
    } catch {
      // none yet
    }
    // every address the router may give this PC later, so that the phone need not trust a new one
    const block = address.slice(0, address.lastIndexOf('.') + 1);
    const names = Array.from({ length: 254 }, (_, i) => `${block}${i + 1}`);
    const host = os.hostname().toLowerCase();
    if (/^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$/.test(host)) names.push(host, `${host}.local`);
    const made = createGateCertificate(names);
    this.write(file, made);
    return made;
  }

  private load(): Saved {
    const off: Saved = { address: null, devices: [], enabled: false };
    try {
      const read = JSON.parse(fs.readFileSync(path.join(this.dir, 'access.json'), 'utf8')) as Partial<Saved>;
      const devices = (Array.isArray(read.devices) ? read.devices : []).filter(
        (device) =>
          typeof device?.id === 'string' && typeof device.name === 'string' && /^[a-f0-9]{64}$/.test(device.secretHash) &&
          Number.isFinite(device.addedAt) && Number.isFinite(device.lastSeenAt)
      );
      return { address: typeof read.address === 'string' ? read.address : null, devices, enabled: read.enabled === true };
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
        this.params.logger.warn('The phone settings could not be read; phone access is off');
      }
      return off;
    }
  }

  private save(): void {
    this.write(path.join(this.dir, 'access.json'), this.saved);
  }

  private write(file: string, content: unknown): void {
    fs.mkdirSync(this.dir, { recursive: true });
    fs.writeFileSync(`${file}.new`, JSON.stringify(content), { encoding: 'utf8', mode: 0o600 });
    fs.renameSync(`${file}.new`, file);
  }
}
