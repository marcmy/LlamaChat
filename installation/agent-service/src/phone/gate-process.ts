import { startPhoneGate, type PhoneDevice, type PhoneGate } from './gate.ts';

/**
 * The gate runs in a process of its own, started by the Agent Service without access to files or
 * other programs. All it knows comes in these messages, and it ends together with the service.
 */

export interface GateStart {
  type: 'start';
  address: string;
  netmask: string;
  port: number;
  names: string[];
  ca: string;
  cert: string;
  key: string;
  routerUrl: string;
  agentUrl: string;
  devices: PhoneDevice[];
}
export type ToGate =
  | GateStart
  | { type: 'pairing'; pairing: { codeHash: string; expiresAt: number } | null }
  | { type: 'remove'; id: string };
export type FromGate =
  | { type: 'ready'; port: number }
  | { type: 'failed'; code: string }
  | { type: 'paired'; device: PhoneDevice }
  | { type: 'pairing-ended'; reason: 'paired' | 'tries' }
  | { type: 'seen'; id: string; at: number }
  | { type: 'problem'; message: string };

const tell = (message: FromGate) => {
  if (process.connected) process.send?.(message);
};
let gate: PhoneGate | null = null;

process.on('message', (message: ToGate) => {
  if (message.type === 'pairing') gate?.setPairing(message.pairing);
  else if (message.type === 'remove') gate?.removeDevice(message.id);
  else {
    startPhoneGate({
      ...message,
      onError: (text) => tell({ message: text, type: 'problem' }),
      onPaired: (device) => tell({ device, type: 'paired' }),
      onPairingEnded: (reason) => tell({ reason, type: 'pairing-ended' }),
      onSeen: (id, at) => tell({ at, id, type: 'seen' }),
    }).then(
      (started) => {
        gate = started;
        tell({ port: started.port, type: 'ready' });
      },
      (error: NodeJS.ErrnoException) => {
        tell({ code: error.code ?? 'unknown', type: 'failed' });
        setTimeout(() => process.exit(1), 100);
      }
    );
  }
});
process.on('disconnect', () => process.exit(0));
