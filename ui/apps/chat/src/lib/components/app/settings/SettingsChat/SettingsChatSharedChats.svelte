<!--
	Shared chats: the switch for the copy of the chats this PC keeps for the user's phones, a backup
	before it is first turned on, and deleting the copy. Shown on the PC only.
-->
<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { DialogConfirmation } from '#lib/components/app/index.ts';
	import SettingsGroup from '#lib/components/app/settings/SettingsGroup.svelte';
	import type { AgentSharedChats } from '#lib/services/agent-service.client.ts';
	import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
	import { chatSyncStore } from '#lib/stores/chat-sync.svelte.ts';
	import { conversationsStore } from '#lib/stores/index.ts';

	const REFRESH_MS = 3000;
	const SWITCH_ID = 'shared-chats';
	const TEXT = {
		BACKUP: 'Save a backup and turn on',
		CANCEL: 'Cancel',
		DELETE: 'Delete the shared copy',
		DELETE_NOTE:
			'The copy on this PC is deleted for good. This browser keeps its chats; your phones have none of their own.',
		FAILED: 'The last sync did not work. It is tried again by itself.',
		INTRO:
			'See and continue the same chats here and on your paired devices. The chats stay on this PC, in a folder of your Windows account. Your phones use them from there over your home network, encrypted, and keep none themselves.',
		KEEP: 'To keep a chat off your phones, choose “Keep on this PC only” in its menu.',
		OFFLINE: 'The Agent Service is not running, or it is an older version. Restart LlamaChat.',
		QUESTION:
			'Deleting a chat on one device then deletes it on all of them. Save a backup of your chats first?',
		SHARE: 'Share chats with my phones',
		SYNCING: 'Syncing…',
		WITHOUT: 'Turn on without'
	} as const;

	const client = managedAgentStore.serviceClient;

	let shared = $state<AgentSharedChats | null>(null);
	let isOffline = $state(false);
	let isBusy = $state(false);
	let isAsking = $state(false);
	let isDeleting = $state(false);
	let problem = $state<string | null>(null);

	// an answer that was asked for before a change must not undo it on screen
	let latest = 0;

	async function load(ask: () => Promise<AgentSharedChats>) {
		const turn = ++latest;

		try {
			const answer = await ask();

			if (turn !== latest) return;

			shared = answer;
			isOffline = false;
		} catch (error) {
			if (turn !== latest) return;

			const { status } = error as { status?: number };

			if (status && status !== 404) problem = (error as Error).message;
			else isOffline = true;
		}
	}

	async function change(ask: () => Promise<AgentSharedChats>) {
		isAsking = false;
		isBusy = true;
		problem = null;
		await load(ask);
		isBusy = false;
	}

	async function turnOnWithBackup() {
		isBusy = true;

		const isSaved = await conversationsStore.bulkExportConversations(
			conversationsStore.conversations.map(({ id }) => id)
		);

		isBusy = false;

		if (isSaved) await change(() => client.setSharedChats(true));
	}

	function toggle(isOn: boolean) {
		if (!isOn) void change(() => client.setSharedChats(false));
		else if (conversationsStore.conversations.length === 0)
			void change(() => client.setSharedChats(true));
		else isAsking = true;
	}

	$effect(() => {
		const refresh = () => {
			if (!isBusy) void load(() => client.getSharedChats());
		};

		refresh();

		const timer = setInterval(refresh, REFRESH_MS);

		return () => clearInterval(timer);
	});

	const size = $derived(((shared?.bytes ?? 0) / 1_000_000).toFixed(1));
</script>

<SettingsGroup title="Shared chats">
	<div class="flex items-center justify-between gap-12">
		<Label class="text-label" for={SWITCH_ID}>{TEXT.SHARE}</Label>

		<Switch
			bind:checked={() => (shared?.enabled ?? false) || isAsking, toggle}
			disabled={isBusy || isAsking || isOffline || !shared}
			id={SWITCH_ID}
			size="md"
		/>
	</div>

	<p class="text-body-sm text-muted-foreground">{TEXT.INTRO}</p>

	<p class="text-body-sm text-muted-foreground">{TEXT.KEEP}</p>

	{#if isAsking}
		<div class="space-y-3 rounded-lg border border-border p-4" role="status">
			<p>{TEXT.QUESTION}</p>

			<div class="flex flex-wrap gap-2">
				<Button disabled={isBusy} onclick={() => void turnOnWithBackup()} size="sm">
					{TEXT.BACKUP}
				</Button>

				<Button
					disabled={isBusy}
					onclick={() => void change(() => client.setSharedChats(true))}
					size="sm"
					variant="outline"
				>
					{TEXT.WITHOUT}
				</Button>

				<Button disabled={isBusy} onclick={() => (isAsking = false)} size="sm" variant="ghost">
					{TEXT.CANCEL}
				</Button>
			</div>
		</div>
	{/if}

	{#if isOffline}
		<p class="text-body-sm text-destructive" role="status">{TEXT.OFFLINE}</p>
	{:else if problem}
		<p class="text-body-sm text-destructive" role="alert">{problem}</p>
	{:else if shared?.enabled}
		<p class="text-body-sm text-muted-foreground" role="status">
			{shared.chats}
			{shared.chats === 1 ? 'chat' : 'chats'} shared, {size} MB.
			{#if chatSyncStore.isSyncing}{TEXT.SYNCING}{/if}
		</p>

		{#if chatSyncStore.hasFailed}
			<p class="text-body-sm text-destructive" role="alert">{TEXT.FAILED}</p>
		{/if}

		{#if chatSyncStore.chatsWithTooLarge > 0}
			<p class="text-body-sm text-muted-foreground">
				{chatSyncStore.chatsWithTooLarge}
				{chatSyncStore.chatsWithTooLarge === 1 ? 'chat has' : 'chats have'} a message that is too large
				to share. It stays in this browser.
			</p>
		{/if}
	{:else if shared?.store}
		<Button disabled={isBusy} onclick={() => (isDeleting = true)} size="sm" variant="outline">
			{TEXT.DELETE}
		</Button>
	{/if}
</SettingsGroup>

<DialogConfirmation
	bind:open={isDeleting}
	cancelText={TEXT.CANCEL}
	confirmText="Delete"
	description={TEXT.DELETE_NOTE}
	onCancel={() => (isDeleting = false)}
	onConfirm={() => {
		isDeleting = false;
		void change(() => client.deleteSharedChats());
	}}
	title={TEXT.DELETE}
	variant="destructive"
/>
