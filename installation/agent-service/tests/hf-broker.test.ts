import assert from 'node:assert/strict';
import { test } from 'node:test';
import { HfBroker, type HfCredential, type HfProvider, type HfVault } from '../src/hf-broker.ts';

const pat = 'hf_synthetic_pat_123456';
const accessToken = 'hf_synthetic_oauth_123456';
const refreshToken = 'hf_synthetic_refresh_123456';
const profile = { name: 'tester', fullname: 'Test User', tokenRole: 'write' };
function deferred<T>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>((r) => { resolve = r; });
  return { promise, resolve };
}
function fixture() {
  let now = 1000;
  let persisted: HfCredential | null = null;
  const calls = { exchanges: 0, refreshes: 0, writes: 0, clear: 0, lists: [] as string[] };
  const provider: HfProvider = {
    async register() { return 'public-client'; },
    async exchange() { calls.exchanges++; return { accessToken, refreshToken, expiresAt: now + 120_000, scope: 'read-repos write-repos' }; },
    async refresh() { calls.refreshes++; return { accessToken: accessToken + '_renewed', refreshToken, expiresAt: now + 120_000, scope: 'read-repos write-repos' }; },
    async whoAmI(token) { return token.startsWith('hf_synthetic_') ? profile : null; },
    async listDatasets(token) { calls.lists.push(token); return [{ id: 'tester/example', isPrivate: true }]; },
    async uploadTrace() { return 'https://huggingface.co/datasets/tester/example/blob/main/trace.jsonl'; }
  };
  const vault: HfVault = {
    available: true,
    read() { return persisted ? structuredClone(persisted) : null; },
    write(credential) { calls.writes++; persisted = structuredClone(credential); },
    clear() { calls.clear++; persisted = null; }
  };
  const broker = new HfBroker({ provider, vault, now: () => now, callbackUrl: 'http://127.0.0.1:8081/api/v1/hf/oauth/callback' });
  return { broker, provider, vault, calls, advance: (ms: number) => { now += ms; }, stored: () => persisted };
}
function assertNoSecrets(value: unknown) {
  const serialized = JSON.stringify(value);
  for (const secret of [pat, accessToken, refreshToken, 'codeVerifier']) assert.equal(serialized.includes(secret), false);
}

test('PAT default is memory-only; status contains only account metadata and signout clears it', async () => {
  const f = fixture();
  const status = await f.broker.signInPat('a', pat, false);
  assert.equal(status.user?.name, 'tester');
  assert.equal(status.remembered, false);
  assert.equal(f.calls.writes, 0);
  assertNoSecrets(status);
  assert.equal(f.broker.status('b').user, null);
  f.broker.signOut('a');
  assert.equal(f.broker.status('a').user, null);
});

test('OAuth callback cannot install credentials until the initiating owner claims once', async () => {
  const f = fixture();
  const flow = await f.broker.startOAuth('a', false);
  const url = new URL(flow.authorizationUrl);
  assert.equal(url.origin, 'https://huggingface.co');
  assert.equal(url.searchParams.get('code_challenge_method'), 'S256');
  assert.equal(url.searchParams.get('scope'), 'openid profile contribute-repos read-mcp');
  assert.ok(url.searchParams.get('code_challenge'));
  assertNoSecrets(flow);
  const state = url.searchParams.get('state')!;
  await f.broker.callback(state, 'fixture-code');
  assert.equal(f.broker.status('a').user, null);
  assert.equal(f.broker.status('b').user, null);
  await assert.rejects(f.broker.claimOAuth('b', flow.id));
  const result = await f.broker.claimOAuth('a', flow.id);
  assert.equal(result.state, 'complete');
  assert.equal(result.status?.user?.name, 'tester');
  assertNoSecrets(result);
  await assert.rejects(f.broker.claimOAuth('a', flow.id));
  await assert.rejects(f.broker.callback(state, 'fixture-code'));
  assert.equal(f.calls.exchanges, 1);
});

test('cancel and expiry reject pending callbacks; late exchange cannot restore a signed-out account', async () => {
  const f = fixture();
  const first = await f.broker.startOAuth('a', false);
  f.broker.cancelOAuth('a', first.id);
  await assert.rejects(f.broker.callback(new URL(first.authorizationUrl).searchParams.get('state')!, 'fixture-code'));
  const expiring = await f.broker.startOAuth('a', false);
  f.advance(10 * 60_000 + 1);
  await assert.rejects(f.broker.callback(new URL(expiring.authorizationUrl).searchParams.get('state')!, 'fixture-code'));
  const late = await f.broker.startOAuth('a', true);
  const pending = deferred<Awaited<ReturnType<HfProvider['exchange']>>>();
  f.provider.exchange = () => pending.promise;
  const exchange = f.broker.callback(new URL(late.authorizationUrl).searchParams.get('state')!, 'fixture-code');
  f.broker.signOut('a');
  pending.resolve({ accessToken, refreshToken });
  await assert.rejects(exchange);
  assert.equal(f.broker.status('a').user, null);
  assert.equal(f.stored(), null);
});

test('explicit remember uses vault and can be forgotten without losing current session', async () => {
  const f = fixture();
  const status = await f.broker.signInPat('a', pat, true);
  assert.equal(status.remembered, true);
  assert.equal(f.calls.writes, 1);
  assert.equal(f.stored()?.accessToken, pat);
  const other = await f.broker.restore('b');
  assert.equal(other.remembered, true);
  f.broker.forget('a');
  assert.equal(f.stored(), null);
  assert.equal(f.broker.status('a').user?.name, 'tester');
  assert.equal(f.broker.status('a').remembered, false);
  assert.equal(f.broker.status('b').user, null);
  assertNoSecrets(other);
});

test('vault failure or unsupported remember is explicit and does not falsely install a persistent login', async () => {
  const f = fixture();
  f.vault.available = false;
  await assert.rejects(f.broker.signInPat('a', pat, true));
  assert.equal(f.broker.status('a').user, null);
  f.vault.available = true;
  f.vault.write = () => { throw new Error('vault offline'); };
  await assert.rejects(f.broker.signInPat('a', pat, true));
  assert.equal(f.broker.status('a').user, null);
  assert.equal(f.stored(), null);
});

test('late PAT validation cannot resurrect signout or replace a newer identity', async () => {
  const f = fixture();
  const pending = deferred<typeof profile | null>();
  f.provider.whoAmI = (token) => token === pat ? pending.promise : Promise.resolve({ ...profile, name: 'newer' });
  const previous = f.broker.signInPat('a', pat, true);
  const next = await f.broker.signInPat('a', pat + '_new', false);
  assert.equal(next.user?.name, 'newer');
  pending.resolve(profile);
  await assert.rejects(previous);
  assert.equal(f.broker.status('a').user?.name, 'newer');
  assert.equal(f.stored(), null);
});

test('late cross-tab remember must not replace a newer remembered identity', async () => {
  const f = fixture();
  const pending = deferred<typeof profile | null>();
  f.provider.whoAmI = (token) => token === pat ? pending.promise : Promise.resolve({ ...profile, name: 'newer' });
  const previous = f.broker.signInPat('a', pat, true);
  await f.broker.signInPat('b', pat + '_new', true);
  pending.resolve(profile);
  await assert.rejects(previous);
  assert.equal(f.stored()?.accessToken, pat + '_new');
  assert.equal(f.broker.status('a').user, null);
});

test('concurrent refresh is single flight; stale result never makes an operation after signout', async () => {
  const f = fixture();
  const flow = await f.broker.startOAuth('a', false);
  await f.broker.callback(new URL(flow.authorizationUrl).searchParams.get('state')!, 'fixture-code');
  await f.broker.claimOAuth('a', flow.id);
  f.advance(120_001);
  const pending = deferred<Awaited<ReturnType<HfProvider['refresh']>>>();
  f.provider.refresh = () => { f.calls.refreshes++; return pending.promise; };
  const a = f.broker.listDatasets('a');
  const b = f.broker.listDatasets('a');
  assert.equal(f.calls.refreshes, 1);
  f.broker.signOut('a');
  pending.resolve({ accessToken: accessToken + '_renewed', refreshToken });
  const results = await Promise.allSettled([a, b]);
  assert.ok(results.every((r) => r.status === 'rejected'));
  assert.equal(f.calls.lists.length, 0);
  assert.equal(f.broker.status('a').user, null);
});

test('expired owner session does not silently retain memory credentials', async () => {
  const f = fixture();
  await f.broker.signInPat('a', pat, false);
  f.advance(2 * 60 * 60_000 + 1);
  assert.equal(f.broker.status('a').user, null);
  await assert.rejects(f.broker.listDatasets('a'));
});

test('remembered OAuth refresh is single-flight across restored browser sessions', async () => {
  const f = fixture();
  const flow = await f.broker.startOAuth('a', true);
  await f.broker.callback(new URL(flow.authorizationUrl).searchParams.get('state')!, 'code');
  await f.broker.claimOAuth('a', flow.id);
  await f.broker.restore('b');
  f.advance(120_001);
  const pending = deferred<Awaited<ReturnType<HfProvider['refresh']>>>();
  f.provider.refresh = () => { f.calls.refreshes++; return pending.promise; };
  const a = f.broker.listDatasets('a');
  const b = f.broker.listDatasets('b');
  assert.equal(f.calls.refreshes, 1);
  pending.resolve({ accessToken: accessToken + '_new', refreshToken: refreshToken + '_new', expiresAt: 999999 });
  await Promise.all([a, b]);
  assert.deepEqual(f.calls.lists, [accessToken + '_new', accessToken + '_new']);
  assert.equal(f.stored()?.refreshToken, refreshToken + '_new');
});

test('only the granted OAuth share scope or a non-read PAT permits uploads', async () => {
  const f = fixture();
  f.provider.exchange = async () => ({ accessToken, refreshToken, scope: 'openid profile read-mcp' });
  const flow = await f.broker.startOAuth('a', false);
  await f.broker.callback(new URL(flow.authorizationUrl).searchParams.get('state')!, 'code');
  await f.broker.claimOAuth('a', flow.id);
  const upload = { repoId: 'tester/trace', path: 'trace.jsonl', content: '{}', commitMessage: 'Trace', isPrivate: true };
  await assert.rejects(f.broker.uploadTrace('a', upload));
  f.provider.whoAmI = async () => ({ ...profile, tokenRole: 'read' });
  await f.broker.signInPat('a', pat, false);
  await assert.rejects(f.broker.uploadTrace('a', upload));
});

test('provider profile cannot put raw access or refresh credentials into UI status', async () => {
  const f = fixture();
  f.provider.whoAmI = async () => ({ ...profile, fullname: pat });
  assertNoSecrets(await f.broker.signInPat('a', pat, false));
});

test('permanently rejected renewal clears account, transient failure retains it for retry', async () => {
  const f = fixture();
  const flow = await f.broker.startOAuth('a', true);
  await f.broker.callback(new URL(flow.authorizationUrl).searchParams.get('state')!, 'code');
  await f.broker.claimOAuth('a', flow.id);
  f.advance(120_001);
  const { HfBrokerError } = await import('../src/hf-broker.ts');
  f.provider.refresh = async () => { throw new HfBrokerError('provider_unavailable'); };
  await assert.rejects(f.broker.listDatasets('a'));
  assert.equal(f.broker.status('a').user?.name, 'tester');
  assert.ok(f.stored());
  f.provider.refresh = async () => { throw new HfBrokerError('provider_rejected'); };
  await assert.rejects(f.broker.listDatasets('a'));
  assert.equal(f.broker.status('a').user, null);
  assert.equal(f.stored(), null);
});

test('restore permanently rejected remembered PAT clears vault; transient failure retains it', async () => {
  const f = fixture();
  await f.broker.signInPat('a', pat, true);
  f.broker.expireOwner('a');
  const { HfBrokerError } = await import('../src/hf-broker.ts');
  f.provider.whoAmI = async () => { throw new HfBrokerError('provider_unavailable'); };
  await assert.rejects(f.broker.restore('b'));
  assert.ok(f.stored());
  f.provider.whoAmI = async () => null;
  await assert.rejects(f.broker.restore('b'));
  assert.equal(f.stored(), null);
});

test('a new sign-in changes account generation even after signout and rebuilding the owner session', async () => {
  const f = fixture();
  const first = await f.broker.signInPat('a', pat, false);
  f.broker.signOut('a');
  const second = await f.broker.signInPat('a', pat, false);
  assert.notEqual(first.generation, second.generation);
});

test('a stale tab cannot forget a newly remembered identity owned by another tab', async () => {
  const f = fixture();
  await f.broker.signInPat('a', pat, true);
  await f.broker.signInPat('b', pat + '_new', true);
  assert.throws(() => f.broker.forget('a'));
  assert.equal(f.stored()?.accessToken, pat + '_new');
  assert.equal(f.broker.status('b').remembered, true);
});

test('signout aborts a still-running authenticated upload', async () => {
  const f = fixture();
  await f.broker.signInPat('a', pat, false);
  const started = deferred<AbortSignal | undefined>();
  const finish = deferred<string>();
  f.provider.uploadTrace = async (_token, _upload, signal) => { started.resolve(signal); return finish.promise; };
  const work = f.broker.uploadTrace('a', { repoId: 'tester/trace', path: 'trace.jsonl', content: '{}', commitMessage: 'Trace', isPrivate: true });
  const signal = await started.promise;
  f.broker.signOut('a');
  assert.equal(signal?.aborted, true);
  finish.resolve('https://huggingface.co/datasets/tester/trace');
  await assert.rejects(work);
});

test('the authenticated owner can recover its pending flow after a page reload, other owners cannot', async () => {
  const f = fixture();
  const flow = await f.broker.startOAuth('a', false);
  assert.deepEqual(f.broker.pendingOAuth('a'), { id: flow.id });
  assert.equal(f.broker.pendingOAuth('b'), null);
  await f.broker.callback(new URL(flow.authorizationUrl).searchParams.get('state')!, 'code');
  assert.deepEqual(f.broker.pendingOAuth('a'), { id: flow.id });
  await f.broker.claimOAuth('a', flow.id);
  assert.equal(f.broker.pendingOAuth('a'), null);
});
