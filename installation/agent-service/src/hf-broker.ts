import { createHash, randomBytes } from 'node:crypto';

export interface HfTokens {
  accessToken: string;
  refreshToken?: string;
  expiresAt?: number;
  scope?: string;
}
export interface HfUser { name: string; fullname?: string; tokenRole?: string }
export interface HfDataset { id: string; isPrivate: boolean }
export interface HfTraceUpload {
  repoId: string; path: string; content: string; commitMessage: string; isPrivate: boolean;
}
export interface HfCredential extends HfTokens {
  id: string; kind: 'pat' | 'oauth'; clientId?: string; user: HfUser;
}
export interface HfMcpRequest {
  endpoint: string; method: 'GET' | 'POST' | 'DELETE'; headers: Record<string, string>; body?: string; signal?: AbortSignal;
}
export interface HfProvider {
  register(redirectUrl: string): Promise<string>;
  exchange(clientId: string, code: string, verifier: string, redirectUrl: string): Promise<HfTokens>;
  refresh(clientId: string, token: string): Promise<HfTokens>;
  whoAmI(token: string): Promise<HfUser | null>;
  listDatasets(token: string, author: string, signal?: AbortSignal): Promise<HfDataset[]>;
  uploadTrace(token: string, upload: HfTraceUpload, signal?: AbortSignal): Promise<string>;
  mcp?(token: string, request: HfMcpRequest): Promise<Response>;
}
export interface HfVault {
  available: boolean;
  read(): HfCredential | null;
  write(credential: HfCredential): void;
  clear(): void;
}
export type HfBrokerErrorCode = 'invalid_request' | 'unauthorized' | 'expired' | 'conflict' |
  'vault_unavailable' | 'vault_failed' | 'provider_unavailable' | 'provider_rejected' | 'forbidden';
const ERROR_TEXT: Record<HfBrokerErrorCode, string> = {
  invalid_request: 'Invalid Hugging Face request.',
  unauthorized: 'Sign in to Hugging Face first.',
  expired: 'This Hugging Face session or login attempt has expired.',
  conflict: 'A newer Hugging Face action replaced this attempt.',
  vault_unavailable: 'Secure credential storage is unavailable on this platform.',
  vault_failed: 'Secure credential storage failed. No successful persistence is claimed.',
  provider_unavailable: 'Hugging Face could not be reached.',
  provider_rejected: 'Hugging Face refused the request or credential.',
  forbidden: 'The Hugging Face account cannot perform this operation.'
};
export class HfBrokerError extends Error {
  readonly code: HfBrokerErrorCode;
  constructor(code: HfBrokerErrorCode) {
    super(ERROR_TEXT[code]);
    this.name = 'HfBrokerError';
    this.code = code;
  }
}
export interface HfAccountStatus {
  user: HfUser | null;
  kind: 'pat' | 'oauth' | null;
  scopes: string[];
  scopesKnown: boolean;
  remembered: boolean;
  rememberAvailable: boolean;
  generation: number;
}
interface OwnerSession {
  generation: number;
  createdAt: number;
  lastUsedAt: number;
  credential: HfCredential | null;
  remembered: boolean;
  refresh?: Promise<HfCredential>;
  streams: Set<AbortController>;
}
interface Flow {
  id: string;
  state: string;
  verifier: string;
  clientId: string;
  owner: string;
  session: OwnerSession;
  generation: number;
  vaultGeneration: number;
  remember: boolean;
  expiresAt: number;
  phase: 'pending' | 'exchanging' | 'complete' | 'failed';
  credential?: HfCredential;
}
const FLOW_TTL = 10 * 60_000;
const SESSION_IDLE = 2 * 60 * 60_000;
const SESSION_ABSOLUTE = 12 * 60 * 60_000;
const MAX_SESSIONS = 64;
const MAX_FLOWS = 64;
const REFRESH_SKEW = 30_000;
export const HF_ACCOUNT_SCOPES = ['openid', 'profile', 'contribute-repos', 'read-mcp'] as const;
const opaque = () => randomBytes(32).toString('base64url');
const fail = (code: HfBrokerErrorCode): never => { throw new HfBrokerError(code); };
function sanitizeError(error: unknown): HfBrokerError {
  return error instanceof HfBrokerError ? error : new HfBrokerError('provider_unavailable');
}
function safeProfile(user: HfUser, secrets: readonly (string | undefined)[] = []): HfUser {
  if (typeof user.name !== 'string' || !user.name || user.name.length > 256) fail('provider_rejected');
  const contains = (value: string) => secrets.some(secret => Boolean(secret && value.includes(secret)));
  if (contains(user.name)) fail('provider_rejected');
  return {
    name: user.name,
    ...(typeof user.fullname === 'string' && !contains(user.fullname) ? { fullname: user.fullname.slice(0, 512) } : {}),
    ...(typeof user.tokenRole === 'string' && !contains(user.tokenRole) ? { tokenRole: user.tokenRole.slice(0, 64) } : {})
  };
}
function validTokens(tokens: HfTokens): HfTokens {
  if (!tokens || typeof tokens.accessToken !== 'string' || !tokens.accessToken || tokens.accessToken.length > 16_384 ||
      (tokens.refreshToken !== undefined && (typeof tokens.refreshToken !== 'string' || tokens.refreshToken.length > 16_384)) ||
      (tokens.expiresAt !== undefined && !Number.isFinite(tokens.expiresAt)) ||
      (tokens.scope !== undefined && (typeof tokens.scope !== 'string' || tokens.scope.length > 4096))) fail('provider_rejected');
  return { accessToken: tokens.accessToken, refreshToken: tokens.refreshToken, expiresAt: tokens.expiresAt, scope: tokens.scope };
}

/** Service-only boundary. Never expose this class, a credential, or its internal operation callback to HTTP callers. */
export class HfBroker {
  private readonly provider: HfProvider;
  private readonly vault: HfVault;
  private readonly now: () => number;
  private readonly callbackUrl: string;
  private readonly sessions = new Map<string, OwnerSession>();
  private readonly flows = new Map<string, Flow>();
  private readonly states = new Map<string, string>();
  private vaultGeneration = 0;
  private generationCounter = 0;
  private vaultBlocked = false;
  private rememberedId: string | null = null;
  private readonly rememberedRefreshes = new Map<string, Promise<HfCredential>>();

  constructor(options: { provider: HfProvider; vault: HfVault; callbackUrl: string; now?: () => number }) {
    this.provider = options.provider;
    this.vault = options.vault;
    this.callbackUrl = options.callbackUrl;
    this.now = options.now ?? Date.now;
  }

  private removeFlow(id: string): void {
    const flow = this.flows.get(id);
    if (flow) this.states.delete(flow.state);
    this.flows.delete(id);
  }
  private removeOwner(owner: string): void {
    const session = this.sessions.get(owner);
    if (session) {
      session.generation = ++this.generationCounter;
      for (const controller of session.streams) controller.abort();
      session.streams.clear();
      session.credential = null;
      session.refresh = undefined;
    }
    for (const [id, flow] of this.flows) if (flow.owner === owner) this.removeFlow(id);
    this.sessions.delete(owner);
  }
  private prune(): void {
    const now = this.now();
    for (const [id, flow] of this.flows) if (now >= flow.expiresAt) this.removeFlow(id);
    for (const [owner, session] of this.sessions) {
      if (now - session.createdAt >= SESSION_ABSOLUTE || now - session.lastUsedAt >= SESSION_IDLE) this.removeOwner(owner);
    }
  }
  private session(owner: string): OwnerSession {
    this.prune();
    if (typeof owner !== 'string' || !owner || owner.length > 512) fail('invalid_request');
    let value = this.sessions.get(owner);
    if (!value) {
      if (this.sessions.size >= MAX_SESSIONS) fail('conflict');
      value = { generation: ++this.generationCounter, createdAt: this.now(), lastUsedAt: this.now(), credential: null, remembered: false, streams: new Set() };
      this.sessions.set(owner, value);
    }
    value.lastUsedAt = this.now();
    return value;
  }
  private active(owner: string, session: OwnerSession, generation: number): boolean {
    this.prune();
    return this.sessions.get(owner) === session && session.generation === generation;
  }
  private assertActive(owner: string, session: OwnerSession, generation: number): void {
    if (!this.active(owner, session, generation)) fail('conflict');
  }
  private begin(owner: string): { session: OwnerSession; generation: number; vaultGeneration: number } {
    const session = this.session(owner);
    session.generation = ++this.generationCounter;
    for (const controller of session.streams) controller.abort();
    session.streams.clear();
    session.refresh = undefined;
    for (const [id, flow] of this.flows) if (flow.owner === owner) this.removeFlow(id);
    return { session, generation: session.generation, vaultGeneration: this.vaultGeneration };
  }
  private statusOf(session: OwnerSession): HfAccountStatus {
    const credential = session.credential;
    return {
      user: credential ? { ...credential.user } : null,
      kind: credential?.kind ?? null,
      scopes: credential?.scope?.split(/\s+/).filter(scope => ([...HF_ACCOUNT_SCOPES, 'write-repos', 'read-repos'] as string[]).includes(scope)) ?? [],
      scopesKnown: credential?.scope !== undefined,
      remembered: Boolean(credential && session.remembered),
      rememberAvailable: this.vault.available && !this.vaultBlocked,
      generation: session.generation
    };
  }
  status(owner: string): HfAccountStatus { return this.statusOf(this.session(owner)); }

  private ensureVault(): void {
    if (!this.vault.available || this.vaultBlocked) fail('vault_unavailable');
  }
  private invalidateRemembered(except: OwnerSession | null): void {
    for (const [owner, session] of this.sessions) {
      if (session !== except && session.remembered) this.removeOwner(owner);
    }
  }
  private install(owner: string, session: OwnerSession, generation: number, vaultGeneration: number, credential: HfCredential, remember: boolean): HfAccountStatus {
    this.assertActive(owner, session, generation);
    if (remember) {
      this.ensureVault();
      if (vaultGeneration !== this.vaultGeneration) fail('conflict');
      try { this.vault.write(credential); } catch { fail('vault_failed'); }
      this.vaultGeneration++;
      this.rememberedId = credential.id;
      this.invalidateRemembered(session);
    } else if (session.remembered && session.credential?.id === this.rememberedId) {
      // Replacing the currently held remembered identity with a session-only login retires only that identity.
      this.forget(owner);
    }
    session.credential = credential;
    session.remembered = remember;
    return this.statusOf(session);
  }

  async signInPat(owner: string, token: string, remember = false): Promise<HfAccountStatus> {
    if (typeof token !== 'string' || !token.trim() || token.length > 16_384) fail('invalid_request');
    if (remember) this.ensureVault();
    const captured = this.begin(owner);
    try {
      const user = await this.provider.whoAmI(token.trim());
      this.assertActive(owner, captured.session, captured.generation);
      if (!user) fail('provider_rejected');
      return this.install(owner, captured.session, captured.generation, captured.vaultGeneration,
        { id: opaque(), kind: 'pat', accessToken: token.trim(), user: safeProfile(user!, [token.trim()]) }, remember);
    } catch (error) { throw sanitizeError(error); }
  }

  async startOAuth(owner: string, remember = false): Promise<{ id: string; authorizationUrl: string }> {
    if (remember) this.ensureVault();
    const captured = this.begin(owner);
    try {
      const clientId = await this.provider.register(this.callbackUrl);
      this.assertActive(owner, captured.session, captured.generation);
      if (typeof clientId !== 'string' || !clientId || clientId.length > 1024) fail('provider_rejected');
      if (this.flows.size >= MAX_FLOWS) fail('conflict');
      const flow: Flow = {
        id: opaque(), state: opaque(), verifier: opaque(), clientId,
        owner, session: captured.session, generation: captured.generation, vaultGeneration: captured.vaultGeneration,
        remember, expiresAt: this.now() + FLOW_TTL, phase: 'pending'
      };
      this.flows.set(flow.id, flow);
      this.states.set(flow.state, flow.id);
      const url = new URL('https://huggingface.co/oauth/authorize');
      url.search = new URLSearchParams({
        client_id: clientId, redirect_uri: this.callbackUrl, response_type: 'code',
        code_challenge: createHash('sha256').update(flow.verifier).digest('base64url'),
        code_challenge_method: 'S256', state: flow.state, scope: HF_ACCOUNT_SCOPES.join(' ')
      }).toString();
      return { id: flow.id, authorizationUrl: url.href };
    } catch (error) { throw sanitizeError(error); }
  }
  private checkFlow(flow: Flow): void {
    if (this.flows.get(flow.id) !== flow || this.now() >= flow.expiresAt) fail('expired');
    this.assertActive(flow.owner, flow.session, flow.generation);
    if (this.flows.get(flow.id) !== flow) fail('expired');
  }
  async callback(state: string, code: string | null): Promise<void> {
    this.prune();
    const id = this.states.get(state);
    const flow = id ? this.flows.get(id) : undefined;
    if (!flow || flow.phase !== 'pending') return fail('expired');
    this.checkFlow(flow);
    this.states.delete(state); // consume before any await
    if (!code || code.length > 16_384) {
      flow.phase = 'failed';
      return;
    }
    flow.phase = 'exchanging';
    try {
      const tokens = validTokens(await this.provider.exchange(flow.clientId, code, flow.verifier, this.callbackUrl));
      this.checkFlow(flow);
      const user = await this.provider.whoAmI(tokens.accessToken);
      this.checkFlow(flow);
      if (!user) fail('provider_rejected');
      flow.credential = { ...tokens, id: opaque(), kind: 'oauth', clientId: flow.clientId, user: safeProfile(user!, [tokens.accessToken, tokens.refreshToken]) };
      flow.phase = 'complete';
    } catch (error) {
      if (this.flows.get(flow.id) === flow) flow.phase = 'failed';
      throw sanitizeError(error);
    }
  }
  /** Recover only the current authenticated owner's pending flow after a browser navigation.
   * The broker is authoritative; the frontend need not persist any login-flow identifier.
   */
  pendingOAuth(owner: string): { id: string } | null {
    const session = this.session(owner);
    for (const flow of this.flows.values()) {
      if (flow.owner === owner && flow.session === session && flow.generation === session.generation) return { id: flow.id };
    }
    return null;
  }
  async claimOAuth(owner: string, id: string): Promise<{ state: 'pending' | 'complete' | 'failed'; status?: HfAccountStatus }> {
    this.prune();
    const flow = this.flows.get(id);
    if (!flow || flow.owner !== owner) return fail('expired');
    this.checkFlow(flow);
    if (flow.phase === 'pending' || flow.phase === 'exchanging') return { state: 'pending' };
    this.removeFlow(id);
    if (flow.phase === 'failed' || !flow.credential) return { state: 'failed' };
    const status = this.install(owner, flow.session, flow.generation, flow.vaultGeneration, flow.credential, flow.remember);
    return { state: 'complete', status };
  }
  cancelOAuth(owner: string, id: string): void {
    this.prune();
    const flow = this.flows.get(id);
    if (!flow || flow.owner !== owner) fail('expired');
    this.removeFlow(id);
  }
  async restore(owner: string): Promise<HfAccountStatus> {
    const current = this.session(owner);
    if (current.credential || !this.vault.available || this.vaultBlocked) return this.statusOf(current);
    const captured = this.begin(owner);
    let record: HfCredential | null;
    try { record = this.vault.read(); } catch { return fail('vault_failed'); }
    if (!record) return this.statusOf(current);
    try {
      let next = { ...record, ...validTokens(record) };
      if (captured.vaultGeneration !== this.vaultGeneration || (this.rememberedId && this.rememberedId !== next.id)) fail('conflict');
      this.rememberedId = next.id;
      if (next.kind === 'oauth' && next.expiresAt !== undefined && next.expiresAt <= this.now() + REFRESH_SKEW) {
        if (!next.clientId || !next.refreshToken) fail('provider_rejected');
        next = await this.refreshRemembered(next);
      }
      const user = await this.provider.whoAmI(next.accessToken);
      this.assertActive(owner, captured.session, captured.generation);
      if (captured.vaultGeneration !== this.vaultGeneration) fail('conflict');
      if (!user) fail('provider_rejected');
      next.user = safeProfile(user!, [next.accessToken, next.refreshToken]);
      current.credential = next;
      current.remembered = true;
      this.rememberedId = next.id;
      return this.statusOf(current);
    } catch (error) {
      const failure = sanitizeError(error);
      if (failure.code === 'provider_rejected' && this.active(owner, captured.session, captured.generation) &&
          captured.vaultGeneration === this.vaultGeneration && this.rememberedId === record.id) {
        this.vaultGeneration++;
        this.rememberedId = null;
        this.invalidateRemembered(null);
        try { this.vault.clear(); } catch { this.vaultBlocked = true; throw new HfBrokerError('vault_failed'); }
      }
      throw failure;
    }
  }
  forget(owner: string): HfAccountStatus {
    const session = this.session(owner);
    if (!session.remembered || !session.credential || session.credential.id !== this.rememberedId) fail('conflict');
    this.vaultGeneration++;
    if (this.vault.available) {
      try { this.vault.clear(); } catch { this.vaultBlocked = true; fail('vault_failed'); }
    }
    this.rememberedId = null;
    this.vaultBlocked = false;
    this.invalidateRemembered(session);
    session.remembered = false;
    return this.statusOf(session);
  }
  signOut(owner: string): HfAccountStatus {
    this.session(owner);
    this.vaultGeneration++;
    for (const key of [...this.sessions.keys()]) this.removeOwner(key);
    this.rememberedId = null;
    if (this.vault.available) {
      try { this.vault.clear(); } catch { this.vaultBlocked = true; fail('vault_failed'); }
    }
    this.vaultBlocked = false;
    return this.status(owner);
  }
  private refreshRemembered(record: HfCredential): Promise<HfCredential> {
    const existing = this.rememberedRefreshes.get(record.id);
    if (existing) return existing;
    const vaultGeneration = this.vaultGeneration;
    const work = (async () => {
      try {
        if (!record.clientId || !record.refreshToken || this.rememberedId !== record.id) return fail('conflict');
        const tokens = validTokens(await this.provider.refresh(record.clientId, record.refreshToken));
        if (this.vaultGeneration !== vaultGeneration || this.rememberedId !== record.id || this.vaultBlocked) return fail('conflict');
        const next = { ...record, ...tokens, refreshToken: tokens.refreshToken ?? record.refreshToken, scope: tokens.scope ?? record.scope };
        try { this.vault.write(next); } catch { return fail('vault_failed'); }
        for (const session of this.sessions.values()) {
          if (session.remembered && session.credential?.id === record.id) session.credential = next;
        }
        return next;
      } catch (error) {
        const failure = sanitizeError(error);
        if (failure.code === 'provider_rejected' && this.vaultGeneration === vaultGeneration && this.rememberedId === record.id) {
          this.vaultGeneration++;
          this.rememberedId = null;
          this.invalidateRemembered(null);
          try { this.vault.clear(); } catch { this.vaultBlocked = true; throw new HfBrokerError('vault_failed'); }
        }
        throw failure;
      }
    })();
    this.rememberedRefreshes.set(record.id, work);
    void work.finally(() => {
      if (this.rememberedRefreshes.get(record.id) === work) this.rememberedRefreshes.delete(record.id);
    }).catch(() => {});
    return work;
  }
  private async fresh(owner: string, session: OwnerSession, generation: number): Promise<HfCredential> {
    this.assertActive(owner, session, generation);
    const record = session.credential;
    if (!record) return fail('unauthorized');
    if (record.kind === 'pat' || record.expiresAt === undefined || record.expiresAt > this.now() + REFRESH_SKEW) return record;
    if (session.remembered) {
      const next = await this.refreshRemembered(record);
      this.assertActive(owner, session, generation);
      if (session.credential !== next) fail('conflict');
      return next;
    }
    if (session.refresh) return session.refresh;
    if (!record.refreshToken || !record.clientId) return fail('provider_rejected');
    const work = (async (): Promise<HfCredential> => {
      try {
        const tokens = validTokens(await this.provider.refresh(record.clientId!, record.refreshToken!));
        this.assertActive(owner, session, generation);
        if (session.credential !== record) fail('conflict');
        const next = { ...record, ...tokens, refreshToken: tokens.refreshToken ?? record.refreshToken, scope: tokens.scope ?? record.scope };
        session.credential = next;
        return next;
      } catch (error) {
        const failure = sanitizeError(error);
        if (failure.code === 'provider_rejected' && this.active(owner, session, generation) && session.credential === record) this.removeOwner(owner);
        throw failure;
      }
    })();
    session.refresh = work;
    try { return await work; } finally {
      if (session.refresh === work) session.refresh = undefined;
    }
  }
  private async authorized<T>(owner: string, use: (credential: HfCredential, signal: AbortSignal) => Promise<T>): Promise<T> {
    const session = this.session(owner);
    const generation = session.generation;
    if (session.streams.size >= 8) return fail('forbidden');
    const controller = new AbortController();
    session.streams.add(controller);
    try {
      const record = await this.fresh(owner, session, generation);
      this.assertActive(owner, session, generation);
      const result = await use(record, controller.signal);
      this.assertActive(owner, session, generation);
      return result;
    } catch (error) { throw sanitizeError(error); }
    finally { session.streams.delete(controller); controller.abort(); }
  }
  listDatasets(owner: string): Promise<HfDataset[]> {
    return this.authorized(owner, (credential, signal) => this.provider.listDatasets(credential.accessToken, credential.user.name, signal));
  }
  uploadTrace(owner: string, upload: HfTraceUpload): Promise<string> {
    return this.authorized(owner, (credential, signal) => {
      if (credential.user.tokenRole === 'read' ||
        (credential.kind === 'oauth' && credential.scope !== undefined && !credential.scope.split(/\s+/).some(scope => scope === 'contribute-repos' || scope === 'write-repos'))) fail('forbidden');
      return this.provider.uploadTrace(credential.accessToken, upload, signal);
    });
  }
  /** Internal only: opaque credential identity for binding upstream MCP sessions. */
  mcpIdentity(owner: string): string | null {
    return this.session(owner).credential?.id ?? null;
  }
  async mcp(owner: string, request: HfMcpRequest): Promise<{ response: Response; dispose: () => void }> {
    const session = this.session(owner);
    const generation = session.generation;
    if (!this.provider.mcp || session.streams.size >= 8) return fail('forbidden');
    const controller = new AbortController();
    session.streams.add(controller);
    const dispose = () => { session.streams.delete(controller); controller.abort(); };
    try {
      const credential = await this.fresh(owner, session, generation);
      this.assertActive(owner, session, generation);
      if (credential.kind === 'oauth' && credential.scope !== undefined && !credential.scope.split(/\s+/).includes('read-mcp')) fail('forbidden');
      const signal = request.signal ? AbortSignal.any([request.signal, controller.signal]) : controller.signal;
      const response = await this.provider.mcp(credential.accessToken, { ...request, signal });
      this.assertActive(owner, session, generation);
      return { response, dispose };
    } catch (error) { dispose(); throw sanitizeError(error); }
  }

  /** Discard credentials when the outer authenticated browser session expires or is evicted. */
  expireOwner(owner: string): void { this.removeOwner(owner); }
  sweep(): void { this.prune(); }
  close(): void {
    for (const owner of [...this.sessions.keys()]) this.removeOwner(owner);
    this.states.clear();
    this.flows.clear();
  }
}
