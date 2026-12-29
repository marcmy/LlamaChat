import type {
	AgentRunSummary,
	AgentVerificationSummary
} from '#lib/services/agent-service.client.ts';

/**
 * Whether "unverified" would only say that nobody asked for a check: Verify is off, no check ran
 * and no file changed. Files changed without a passing check after them stay unverified.
 */
export function hadNothingToVerify(
	run: Pick<AgentRunSummary, 'verifyEnabled'>,
	verification: Pick<AgentVerificationSummary, 'filesModified' | 'status' | 'unverifiedChanges'>
): boolean {
	return (
		!run.verifyEnabled &&
		(verification.status ?? 'unverified') === 'unverified' &&
		!verification.unverifiedChanges &&
		verification.filesModified.length === 0
	);
}
