# Llama Hugging Face

`@ggml-org/llama-huggingface` gives an app that runs in the browser, with no server of its own, a Hugging Face account: signing in, and sharing a conversation to a dataset as an [agent trace](https://huggingface.co/docs/hub/agent-traces).

It knows no app. The app says who it is, hands over what to share, and decides where the components show.

| Entry                                | What it holds                                                                                                                                                                                  |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `@ggml-org/llama-huggingface`        | Plain TypeScript, no dependencies: "Sign in with Hugging Face" (OAuth with PKCE and dynamic client registration, `HfOAuthSignIn`) and the Hub calls (`whoAmI`, `listDatasets`, `uploadTrace`). |
| `@ggml-org/llama-huggingface/svelte` | The account as Svelte state (`HfAccount`) and the components that show it, built on `@ggml-org/llama-ui`: `HfAccountPanel`, `HfShareDialog`, `HfLogo`.                                         |

## Use

```ts
import { HfAccount } from '@ggml-org/llama-huggingface/svelte';

export const account = new HfAccount({
	callbackUrl: () => new URL('/', window.location.origin).href,
	clientName: 'My app',
	defaultDatasetName: 'my-app-traces',
	logoUrl: 'https://example.com/my-app.png', // optional: shown for the app on Hugging Face
	shareScope: 'contribute-repos',
	scopes: ['openid', 'profile', 'contribute-repos'],
	storagePrefix: 'my-app'
});

// on every page load: finishes a sign-in when Hugging Face sent the browser back
const outcome = await account.completeSignInFromLocation();

if (outcome?.closeWindow) window.close();
```

```svelte
<script lang="ts">
	import { HfAccountPanel, HfShareDialog } from '@ggml-org/llama-huggingface/svelte';
</script>

<!-- who is signed in, or the two ways to sign in: a button, or a pasted access token -->
<HfAccountPanel {account} />

<HfShareDialog
	bind:open
	{account}
	buildTrace={async (scope, includeAttachments) => ({
		commitMessage: 'Add trace: my chat',
		content: jsonl, // Session Traces Format, one JSON object per line
		path: 'my-chat.jsonl',
		preview: [{ role: 'user', text: 'What is Rust?' }] // optional: shown faded once it is shared
	})}
	onCopyLink={(url) => navigator.clipboard.writeText(url)}
	scopes={[{ id: 'all', label: 'Whole conversation', detail: '12 messages' }]}
	subject={'"My chat"'}
/>
```

- The share dialog offers the datasets a share can go to as tiles, and a tile to create one. An access token that was pasted reaches every dataset of the account; a sign-in with Hugging Face reaches only the ones the app created, which the Hub does not list. So the dialog offers all of the account's datasets (`HfAccount.writableDatasets`), the ones this browser shared to first, and stops offering one the Hub turns down. It starts on a dataset known to take traces (`HfAccount.defaultDataset`), else on a new one.
- A sign-in opens the Hugging Face authorization page in a popup, or in the tab when the popup is blocked. The app registers itself for its own origin on first use, so it works from any host and port.
- The sign-in and the pasted token are kept in `localStorage`, under the app's `storagePrefix`.
- With `contribute-repos` alone, a sign-in can write only to the datasets the app created. Add `write-repos` to reach all of the account's own datasets, as a pasted access token with write access does.

## Development

The package has no build step and is not published yet: apps in this repo compile its sources, and its components are type-checked by the app that uses them.

```bash
npm install
npm run check
npm test
```

### Credential retention

Hugging Face OAuth access/refresh tokens and pasted access tokens are session-only by default
(per-tab session storage; reloads in that tab keep the session). Browser session restore may
restore session storage. Choose **Remember sign-in on this browser** explicitly to retain
credentials in local storage between sessions; uncheck it while signed in to remove the
remembered credentials and keep only the current session. Other tabs may also need to sign in again.
Sign out removes stored credentials when browser storage is accessible.
An independent session-only sign-in does not erase a different tab's remembered account. A
deliberate remember choice may replace the known saved browser account; if another tab saved
a newer identity while authorization was pending, the local sign-in falls back to session-only
instead of deleting or overwriting the newer remembered credentials.
Existing credentials from earlier builds are downgraded into the current tab on first use and
removed from persistent storage; public client registration and non-credential dataset preferences
can still be retained. A later new tab may require signing in again.

PKCE state is only kept for the pending session flow; OAuth popups send their result to the
initiating tab using a one-time, state-scoped channel. Session-only storage reduces persistence;
it does not protect secrets from JavaScript running on the same origin. Remembered credentials
remain accessible to such scripts, so use the option only on a trusted browser. If browser storage
is unavailable, the remember option cannot be retained;
a pasted token can still work in memory. Cross-tab invalidation is best-effort when the browser
denies storage changes or communication. To remove previously saved data when storage has
been blocked, clear this site's browser data once it is accessible.
