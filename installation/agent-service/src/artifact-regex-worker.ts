import { parentPort, workerData } from 'node:worker_threads';

export interface ArtifactRegexWorkerInput {
  pattern: string;
  caseSensitive: boolean;
  lines: string[];
  maxMatches: number;
}

export type ArtifactRegexWorkerResult = { matchIndices: number[] } | { error: string };

// This worker is for regex execution only. The service owns its deadline,
// concurrency and lifecycle, so a slow expression cannot stall the service.
const { pattern, caseSensitive, lines, maxMatches } = workerData as ArtifactRegexWorkerInput;
let result: ArtifactRegexWorkerResult;
try {
  const rx = new RegExp(pattern, caseSensitive ? '' : 'i');
  const matchIndices: number[] = [];
  for (let i = 0; i < lines.length && matchIndices.length < maxMatches; i++) {
    if (rx.test(lines[i])) matchIndices.push(i);
  }
  result = { matchIndices };
} catch (err) {
  result = { error: `Invalid regex: ${err instanceof Error ? err.message : String(err)}` };
}
parentPort!.postMessage(result);
