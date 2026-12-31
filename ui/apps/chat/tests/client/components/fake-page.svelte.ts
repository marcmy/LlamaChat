/** Stands in for `page` of $app/state, reactive like the real one, so a test can change the route. */
export const page = $state({
	params: {} as { id?: string },
	route: { id: '/(chat)' },
	url: { hash: '', pathname: '/', searchParams: { get: () => null } }
});
export const navigating = {};
export const updated = {};
