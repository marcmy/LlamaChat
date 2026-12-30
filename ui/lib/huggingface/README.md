# Llama Hugging Face

`@ggml-org/llama-huggingface` gives Llama Chat a Hugging Face account through its authenticated local agent service: signing in, and sharing a conversation to a dataset as an [agent trace](https://huggingface.co/docs/hub/agent-traces).

It knows no app. The app says who it is, hands over what to share, and decides where the components show.

| Entry                                | What it holds                                                                                                                                                                                  |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `@ggml-org/llama-huggingface` | Plain TypeScript broker transport (`HfBrokerClient`), account metadata and trace types. No account-token retrieval API. |
| `@ggml-org/llama-huggingface/svelte` | The account as Svelte state (`HfAccount`) and the components that show it, built on `@ggml-org/llama-ui`: `HfAccountPanel`, `HfShareDialog`, `HfLogo`.                                         |

## Use

```ts
import { HfBrokerClient } from '@ggml-org/llama-huggingface';
import { HfAccount } from '@ggml-org/llama-huggingface/svelte';

// The app's existing authenticated agent client establishes the broker session.
const broker = new HfBrokerClient({
	baseUrl: () => agentServiceUrl,
	bootstrap: (tabId, baseUrl) => agentClient.bootstrapHuggingFace(tabId, baseUrl),
	storage: sessionStorage
});

export const account = new HfAccount({
	broker,
	defaultDatasetName: 'my-app-traces',
	shareScope: 'contribute-repos',
	storagePrefix: 'my-app'
});

await account.restoreSession();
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
- A sign-in opens the Hugging Face authorization page in a popup, or in the tab when the popup is blocked. The local service registers the loopback OAuth callback and performs PKCE exchange. An authenticated initiating browser tab claims only account status.
- Session-only is the default: credentials stay in service memory. Explicit remember uses the Windows CurrentUser DPAPI-protected vault; platforms without a supported vault can use session-only. Browser storage holds dataset history and non-authorizing selectors, never HF tokens or PKCE verifiers. Old browser credentials are cleared; sign in again. Authenticated features require the local agent service; public model browsing does not. Malicious scripts in the trusted UI may still invoke allowed broker operations, and local OS compromise is outside this boundary.
- With `contribute-repos` alone, a sign-in can write only to the datasets the app created. Add `write-repos` to reach all of the account's own datasets, as a pasted access token with write access does.

## Development

The package has no build step and is not published yet: apps in this repo compile its sources, and its components are type-checked by the app that uses them.

```bash
npm install
npm run check
npm test
```
