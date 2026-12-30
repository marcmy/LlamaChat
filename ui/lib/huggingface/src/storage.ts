/**
 * What the package keeps in localStorage. Every access is allowed to fail, for there may be no
 * storage (outside a browser, or blocked), and the value then lives for this session only.
 */

export function readStorage(key: string): string | null {
	try {
		return localStorage.getItem(key);
	} catch {
		// no storage, e.g. outside a browser
		return null;
	}
}

export function writeStorage(key: string, value: string | null): boolean {
	try {
		if (value === null) localStorage.removeItem(key);
		else localStorage.setItem(key, value);
		return true;
	} catch {
		return false;
	}
}

/** The JSON a key holds, or `null` when there is none or it is not JSON. */
export function readJsonStorage(key: string): unknown {
	try {
		return JSON.parse(readStorage(key) ?? 'null');
	} catch {
		// not what the package wrote
		return null;
	}
}

export function writeJsonStorage(key: string, value: unknown): void {
	writeStorage(key, JSON.stringify(value));
}

/** Only an explicit remember choice writes credentials under this key. */
export const rememberedKey = (key: string): string => `${key}.remembered`;

export function readSession(key: string): string | null {
	try {
		return sessionStorage.getItem(key);
	} catch {
		return null;
	}
}

/** A redirect flow needs to know whether the browser actually saved its pending state. */
export function writeSession(key: string, value: string | null): boolean {
	try {
		if (value === null) sessionStorage.removeItem(key);
		else sessionStorage.setItem(key, value);
		return true;
	} catch {
		return false;
	}
}

export function parseJson(value: string | null): unknown {
	try {
		return JSON.parse(value ?? 'null');
	} catch {
		return null;
	}
}

/** A nonsecret remembered account identity suitable for a pending flow snapshot. */
export interface RememberedIdentity {
	id: string;
	version: string | null;
}

export function sameIdentity(a: RememberedIdentity | null, b: RememberedIdentity | null): boolean {
	return a?.id === b?.id && a?.version === b?.version;
}

function identityOf(raw: string | null): RememberedIdentity | null {
	const record = parseJson(raw) as RememberedIdentity | null;
	return typeof record?.id === 'string' ? { id: record.id, version: record.version } : null;
}

export function rememberedIdentity(key?: string): RememberedIdentity | null {
	return key ? identityOf(readStorage(rememberedKey(key))) : null;
}

/** Best-effort compare before removal; never intentionally remove a newer identity. */
export function removeRemembered(
	key: string | undefined,
	expected: RememberedIdentity | null
): void {
	if (!key || !expected) return;
	const storageKey = rememberedKey(key);
	const raw = readStorage(storageKey);
	if (sameIdentity(identityOf(raw), expected) && readStorage(storageKey) === raw) {
		writeStorage(storageKey, null);
	}
}
