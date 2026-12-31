import crypto from 'node:crypto';
import net from 'node:net';

/**
 * The certificate of the phone gate. Node can sign but not write certificates, so the few DER
 * structures are put together here.
 *
 * An authority is made for one server certificate and its key is dropped right after: a phone that
 * trusts the authority trusts this one server and nothing else, also when this PC is broken into.
 */

export interface GateCertificate {
  /** What a phone installs to stop its browser's warning. */
  ca: string;
  cert: string;
  key: string;
  /** Addresses and names the certificate is valid for. */
  names: string[];
  expiresAt: number;
}

// Apple refuses server certificates that are valid for more than 825 days
const VALID_DAYS = 800;
const DAY_MS = 24 * 60 * 60 * 1000;

function tlv(tag: number, ...parts: Buffer[]): Buffer {
  const body = Buffer.concat(parts);
  if (body.length < 0x80) return Buffer.concat([Buffer.from([tag, body.length]), body]);
  let hex = body.length.toString(16);
  if (hex.length % 2) hex = `0${hex}`;
  const length = Buffer.from(hex, 'hex');
  return Buffer.concat([Buffer.from([tag, 0x80 | length.length]), length, body]);
}
const sequence = (...parts: Buffer[]) => tlv(0x30, ...parts);
const octets = (body: Buffer) => tlv(0x04, body);
const bits = (body: Buffer, unused = 0) => tlv(0x03, Buffer.from([unused]), body);
const TRUE = Buffer.from([0x01, 0x01, 0xff]);

function oid(dotted: string): Buffer {
  const [a, b, ...rest] = dotted.split('.').map(Number);
  const out = [a * 40 + b];
  for (const part of rest) {
    const digits = [part & 0x7f];
    for (let left = part >>> 7; left > 0; left >>>= 7) digits.unshift(0x80 | (left & 0x7f));
    out.push(...digits);
  }
  return tlv(0x06, Buffer.from(out));
}

/** UTCTime, which X.509 wants for the years up to 2049. */
function time(at: number): Buffer {
  return tlv(0x17, Buffer.from(`${new Date(at).toISOString().slice(2, 19).replace(/[-:T]/g, '')}Z`));
}

const ECDSA_SHA256 = sequence(oid('1.2.840.10045.4.3.2'));
const commonName = (name: string) =>
  sequence(tlv(0x31, sequence(oid('2.5.4.3'), tlv(0x0c, Buffer.from(name, 'utf8')))));
const extension = (id: string, value: Buffer, critical = false) =>
  sequence(oid(id), ...(critical ? [TRUE] : []), octets(value));
const keyId = (publicKey: crypto.KeyObject) =>
  crypto.createHash('sha256').update(publicKey.export({ format: 'der', type: 'spki' })).digest().subarray(0, 20);

function sign(params: {
  extensions: Buffer[];
  issuer: string;
  issuerKey: crypto.KeyObject;
  notAfter: number;
  notBefore: number;
  publicKey: crypto.KeyObject;
  subject: string;
}): string {
  const serial = crypto.randomBytes(16);
  serial[0] = (serial[0] & 0x7f) | 0x40;
  const body = sequence(
    tlv(0xa0, Buffer.from([0x02, 0x01, 0x02])),
    tlv(0x02, serial),
    ECDSA_SHA256,
    commonName(params.issuer),
    sequence(time(params.notBefore), time(params.notAfter)),
    commonName(params.subject),
    params.publicKey.export({ format: 'der', type: 'spki' }),
    tlv(0xa3, sequence(...params.extensions))
  );
  const der = sequence(body, ECDSA_SHA256, bits(crypto.sign('sha256', body, params.issuerKey)));
  const lines = der.toString('base64').match(/.{1,64}/g) ?? [];
  return `-----BEGIN CERTIFICATE-----\n${lines.join('\n')}\n-----END CERTIFICATE-----\n`;
}

export function createGateCertificate(names: string[], now = Date.now()): GateCertificate {
  const authority = crypto.generateKeyPairSync('ec', { namedCurve: 'P-256' });
  const server = crypto.generateKeyPairSync('ec', { namedCurve: 'P-256' });
  // the random part tells two authorities apart in a phone's list
  const issuer = `LlamaChat on my PC ${crypto.randomBytes(3).toString('hex')}`;
  const validity = { notAfter: now + VALID_DAYS * DAY_MS, notBefore: now - DAY_MS };
  const alternatives = names.map((name) =>
    net.isIPv4(name)
      ? tlv(0x87, Buffer.from(name.split('.').map(Number)))
      : tlv(0x82, Buffer.from(name, 'ascii'))
  );

  const ca = sign({
    ...validity,
    extensions: [
      // may sign server certificates only, not further authorities
      extension('2.5.29.19', sequence(TRUE, Buffer.from([0x02, 0x01, 0x00])), true),
      extension('2.5.29.15', bits(Buffer.from([0x04]), 2), true),
      extension('2.5.29.14', octets(keyId(authority.publicKey))),
    ],
    issuer,
    issuerKey: authority.privateKey,
    publicKey: authority.publicKey,
    subject: issuer,
  });
  const cert = sign({
    ...validity,
    extensions: [
      extension('2.5.29.19', sequence(), true),
      extension('2.5.29.15', bits(Buffer.from([0x80]), 7), true),
      extension('2.5.29.37', sequence(oid('1.3.6.1.5.5.7.3.1'))),
      extension('2.5.29.17', sequence(...alternatives)),
      extension('2.5.29.14', octets(keyId(server.publicKey))),
      extension('2.5.29.35', sequence(tlv(0x80, keyId(authority.publicKey)))),
    ],
    issuer,
    issuerKey: authority.privateKey,
    publicKey: server.publicKey,
    subject: 'LlamaChat',
  });

  return {
    ca,
    cert,
    expiresAt: validity.notAfter,
    key: server.privateKey.export({ format: 'pem', type: 'pkcs8' }).toString(),
    names,
  };
}
