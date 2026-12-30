<script lang="ts">
	import type { HfAccount } from './account.svelte.js';
	import HfLogo from './HfLogo.svelte';
	import { HF_NEW_TOKEN_URL } from '../constants.js';
	import { errorMessage } from '../util.js';
	import { ModelOrgAvatar } from '@ggml-org/llama-ui/models';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import { Loader2 } from '@lucide/svelte';

	interface Props {
		account: HfAccount;
		/** Locks the account while something uses it, e.g. a share on its way. */
		disabled?: boolean;
		/** The app's own way to sign out, when more than the account is signed out. */
		onSignOut?: () => void;
	}

	let { account, disabled = false, onSignOut = () => account.signOut() }: Props = $props();

	let token = $state('');
	let remember = $state(false);
	let tokenError = $state<string | null>(null);

	let user = $derived(account.user);
	let isSigningInWithHf = $derived(account.isSigningInWithHf);
	let isBusy = $derived(disabled || account.isCheckingToken || isSigningInWithHf);

	function handleSignInWithHf() {
		tokenError = null;

		const retain = remember && account.rememberAvailable;
		remember = false;
		account.signInWithHuggingFacePopup(retain);
	}

	async function handleSignInWithToken(event: SubmitEvent) {
		event.preventDefault();

		if (!token.trim()) return;

		tokenError = null;

		const entered = token;
		const retain = remember && account.rememberAvailable;
		remember = false;
		token = '';
		try {
			await account.signIn(entered, retain);
		} catch (error) {
			tokenError = errorMessage(error);
		}
	}
</script>

{#if user}
	<div class="flex flex-col gap-2">
		<div class="flex items-center gap-2 text-body-sm">
			<ModelOrgAvatar org={user.name} size="size-6" />

			<span class="min-w-0 flex-1 truncate">
				Signed in as <span class="font-medium">{user.name}</span>
			</span>

			<Button {disabled} onclick={onSignOut} size="sm" variant="ghost">Sign out</Button>
		</div>

		{#if account.remembered}
			<Button {disabled} onclick={() => void account.forgetRemembered().catch(error => { tokenError = errorMessage(error); })} size="sm" variant="ghost">Forget saved login</Button>
		{/if}
		{#if tokenError}<p class="text-caption text-destructive">{tokenError}</p>{/if}
		{#if account.isReadOnly}
			<p class="text-caption text-destructive">
				{#if account.usesAccessToken}
					This token can only read.
				{:else}
					Hugging Face did not grant this sign-in write access. Use an access token instead.
				{/if}
				<a class="underline" href={HF_NEW_TOKEN_URL} rel="noopener noreferrer" target="_blank"
					>Create a token with write access</a
				>.
			</p>
		{/if}
	</div>
{:else}
	<form class="flex flex-col gap-4" onsubmit={handleSignInWithToken}>
		{#if account.brokerAvailable === false}
			<p class="text-caption text-muted-foreground">Start the local agent service to sign in to Hugging Face.</p>
		{:else if account.rememberAvailable}
			<label class="flex items-center gap-2 text-caption"><input type="checkbox" bind:checked={remember} disabled={isBusy} /> Remember login securely on this computer</label>
		{/if}
		<div class="flex flex-col gap-2">
			<Button disabled={isBusy} onclick={handleSignInWithHf} type="button" variant="outline">
				{#if isSigningInWithHf}
					<Loader2 class="h-4 w-4 animate-spin" />
				{:else}
					<HfLogo />
				{/if}
				Sign in with Hugging Face
			</Button>

			{#if isSigningInWithHf}
				<p class="text-caption text-muted-foreground">
					Finish signing in on the Hugging Face page.
					<button class="underline" onclick={() => account.cancelSignInWithHf()} type="button">
						Cancel
					</button>
				</p>
			{:else if account.oauthError}
				<p class="text-caption text-destructive">{account.oauthError}</p>
			{/if}
		</div>

		<div class="flex items-center gap-3 text-caption text-muted-foreground">
			<span class="h-px flex-1 bg-border"></span>
			or use an access token
			<span class="h-px flex-1 bg-border"></span>
		</div>

		<div class="flex flex-col gap-2">
			<Label for="hf-token">Hugging Face access token</Label>

			<div class="flex gap-2">
				<Input
					bind:value={token}
					autocomplete="off"
					class="flex-1"
					disabled={isBusy}
					id="hf-token"
					placeholder="hf_..."
					type="password"
				/>

				<Button disabled={!token.trim() || isBusy} type="submit">
					{#if account.isCheckingToken}
						<Loader2 class="h-4 w-4 animate-spin" />
					{/if}
					Sign in
				</Button>
			</div>

			<p class="text-caption text-muted-foreground">
				<a class="underline" href={HF_NEW_TOKEN_URL} rel="noopener noreferrer" target="_blank">
					Create a token with write access
				</a>. It is sent only to the local credential broker and never stored in this browser.
			</p>

			{#if tokenError}
				<p class="text-caption text-destructive">{tokenError}</p>
			{/if}
		</div>
	</form>
{/if}
