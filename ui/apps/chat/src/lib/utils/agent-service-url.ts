/**
 * Where the page finds the Agent Service. On the PC that runs it, it has its own port on 127.0.0.1.
 * On a phone, that address is the phone itself: there the phone gate the page came from passes the
 * requests on, under a path of its own.
 */
export const LOCAL_AGENT_SERVICE_URL = 'http://127.0.0.1:8081';
const GATE_AGENT_PATH = '/agent-service';
const LOOPBACK_HOSTS = ['127.0.0.1', 'localhost', '[::1]'];

type PageLocation = Pick<Location, 'hostname' | 'origin' | 'protocol'>;

/** Whether the host name in a URL is the computer the browser runs on. */
export function isLoopbackHost(hostname: string): boolean {
	return LOOPBACK_HOSTS.includes(hostname.toLowerCase());
}

/** False for a page opened from another device, as on the user's phone. */
export function isPageOnThisPc(page: PageLocation | undefined = globalThis.location): boolean {
	return !page || !/^https?:$/.test(page.protocol) || isLoopbackHost(page.hostname);
}

/** The address the page starts with. */
export function defaultAgentServiceUrl(
	page: PageLocation | undefined = globalThis.location
): string {
	return !page || isPageOnThisPc(page) ? LOCAL_AGENT_SERVICE_URL : page.origin + GATE_AGENT_PATH;
}
