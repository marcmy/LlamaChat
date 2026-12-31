<!--
	Phone section of the settings: lets the user's phone reach this PC over the home network. The
	Agent Service keeps the gate and the list of phones; this shows them and asks again every few
	seconds, so a phone that has just been paired appears by itself.
-->
<script lang="ts">
	import SettingsChatSharedChats from './SettingsChatSharedChats.svelte';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import * as Select from '@ggml-org/llama-ui/ui/select';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { Copy, Plus, Smartphone } from '@lucide/svelte';
	import SettingsGroup from '#lib/components/app/settings/SettingsGroup.svelte';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import type { AgentPhoneAccess } from '#lib/services/agent-service.client.ts';
	import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
	import { copyToClipboard } from '#lib/utils/index.ts';

	const REFRESH_MS = 2000;
	const SWITCH_ID = 'phone-access';
	const NETWORK_ID = 'phone-network';
	const TEXT = {
		ADD: 'Add a phone',
		ADDRESS: 'Open this address in the phone’s browser',
		ALLOW: 'Allow phone access',
		CANCEL: 'Cancel',
		CODE: 'Type this code on the phone',
		COPY: 'Copy the address',
		FULL_ACCESS:
			'A paired phone can do what this page can, including using tools on this PC. It has its own list of chats unless you share them below.',
		INTRO:
			'Use LlamaChat on your phone while it is on the same home network. Only phones you pair here get in, and the connection is encrypted.',
		NETWORK: 'Network',
		NO_NETWORK: 'This PC is not connected to a home network.',
		NO_PHONES: 'No phones are paired yet.',
		OFFLINE: 'The Agent Service is not running, or it is an older version. Restart LlamaChat.',
		PAIRED: 'The phone is paired.',
		PHONES: 'Paired phones',
		REMOVE: 'Remove',
		STARTING: 'Starting…',
		TRIES: 'The code was mistyped five times, so it no longer works. Add the phone again.',
		TROUBLE:
			'If the phone cannot open the address, check that it uses your Wi-Fi and not mobile data. A VPN on the PC or phone may need its setting for local network connections turned on.',
		WARNING:
			'The browser warns about the connection the first time, because the certificate comes from this PC and not from a company. Choose to continue. The pairing page says how to stop the warning for good.'
	} as const;

	const client = managedAgentStore.serviceClient;

	let access = $state<AgentPhoneAccess | null>(null);
	let isOffline = $state(false);
	let isBusy = $state(false);
	let problem = $state<string | null>(null);
	let now = $state(Date.now());

	// an answer that was asked for before a change must not undo it on screen
	let latest = 0;

	async function load(ask: () => Promise<AgentPhoneAccess>) {
		const turn = ++latest;

		try {
			const answer = await ask();

			if (turn !== latest) return;

			access = answer;
			isOffline = false;
		} catch (error) {
			if (turn !== latest) return;

			// a refusal has a status, a service that is away has none
			const status = (error as { status?: number }).status;

			if (status && status !== 404) problem = (error as Error).message;
			else isOffline = true;
		}
	}

	async function change(ask: () => Promise<AgentPhoneAccess>) {
		isBusy = true;
		problem = null;
		await load(ask);
		isBusy = false;
	}

	$effect(() => {
		const refresh = () => {
			now = Date.now();

			if (!isBusy) void load(() => client.getPhoneAccess());
		};

		refresh();

		const timer = setInterval(refresh, REFRESH_MS);

		return () => clearInterval(timer);
	});

	const code = $derived(access?.pairing?.code.replace(/(\d{4})(?=\d)/g, '$1 '));
	const minutesLeft = $derived(
		access?.pairing ? Math.max(1, Math.ceil((access.pairing.expiresAt - now) / 60_000)) : 0
	);
	const network = $derived(
		access?.networks.find((entry) => access?.url?.includes(`//${entry.address}:`))
	);
	const seenFormat = new Intl.DateTimeFormat(undefined, {
		dateStyle: 'medium',
		timeStyle: 'short'
	});
</script>

<div class="space-y-8">
	<SettingsGroup title="Phone">
		<div class="flex items-center justify-between gap-12">
			<Label class="text-label" for={SWITCH_ID}>{TEXT.ALLOW}</Label>

			<Switch
				bind:checked={
					() => access?.enabled ?? false,
					(enabled) => void change(() => client.setPhoneAccess(enabled))
				}
				disabled={isBusy || isOffline || !access}
				id={SWITCH_ID}
				size="md"
			/>
		</div>

		<p class="text-body-sm text-muted-foreground">{TEXT.INTRO}</p>

		<p class="text-body-sm text-muted-foreground">{TEXT.FULL_ACCESS}</p>

		{#if isOffline}
			<p class="text-body-sm text-destructive" role="status">{TEXT.OFFLINE}</p>
		{:else if problem}
			<p class="text-body-sm text-destructive" role="alert">{problem}</p>
		{/if}
	</SettingsGroup>

	{#if access?.enabled && !isOffline}
		{#if access.state === 'on' && access.url}
			{@const url = access.url}

			<SettingsGroup title={TEXT.ADDRESS}>
				<div class="flex items-center gap-2">
					<code
						class="min-w-0 flex-1 rounded-lg border border-border px-3 py-2 break-all select-all"
					>
						{url}
					</code>

					<Button
						aria-label={TEXT.COPY}
						onclick={() => copyToClipboard(url)}
						size="icon"
						variant="outline"
					>
						<Copy class={ICON_CLASS_DEFAULT} />
					</Button>
				</div>

				{#if access.networks.length > 1}
					<div class="flex items-center justify-between gap-12">
						<Label class="text-label" for={NETWORK_ID}>{TEXT.NETWORK}</Label>

						<Select.Root
							onValueChange={(address) => void change(() => client.setPhoneAccess(true, address))}
							type="single"
							value={network?.address}
						>
							<Select.Trigger id={NETWORK_ID}>{network?.name ?? ''}</Select.Trigger>

							<Select.Content>
								{#each access.networks as entry (entry.address)}
									<Select.Item label={entry.name} value={entry.address}>
										{entry.name} ({entry.address})
									</Select.Item>
								{/each}
							</Select.Content>
						</Select.Root>
					</div>
				{/if}

				<p class="text-body-sm text-muted-foreground">{TEXT.WARNING}</p>

				<p class="text-body-sm text-muted-foreground">{TEXT.TROUBLE}</p>
			</SettingsGroup>
		{:else}
			<p class="text-body-sm text-muted-foreground" role="status">
				{access.error ?? (access.state === 'no-network' ? TEXT.NO_NETWORK : TEXT.STARTING)}
			</p>
		{/if}

		<SettingsGroup title={TEXT.PHONES}>
			{#if access.devices.length > 0}
				<ul class="divide-y divide-divider">
					{#each access.devices as device (device.id)}
						<li class="flex items-center gap-3 py-2">
							<Smartphone class={ICON_CLASS_DEFAULT} />

							<div class="min-w-0 flex-1">
								<p>{device.name}</p>

								<p class="text-caption text-muted-foreground">
									Paired {seenFormat.format(device.addedAt)}, last used {seenFormat.format(
										device.lastSeenAt
									)}
								</p>
							</div>

							<Button
								aria-label="{TEXT.REMOVE} {device.name}"
								disabled={isBusy}
								onclick={() => void change(() => client.removePhone(device.id))}
								size="sm"
								variant="outline"
							>
								{TEXT.REMOVE}
							</Button>
						</li>
					{/each}
				</ul>
			{:else if !access.pairing}
				<p class="text-body-sm text-muted-foreground">{TEXT.NO_PHONES}</p>
			{/if}

			{#if access.pairing}
				<div class="space-y-3 rounded-lg border border-border p-4" role="status">
					<p class="text-label">{TEXT.CODE}</p>

					<p class="font-mono text-display tracking-widest">{code}</p>

					<p class="text-caption text-muted-foreground">
						It works once, for {minutesLeft}
						{minutesLeft === 1 ? 'minute' : 'minutes'} more.
					</p>

					<Button
						disabled={isBusy}
						onclick={() => void change(() => client.cancelPhonePairing())}
						size="sm"
						variant="outline"
					>
						{TEXT.CANCEL}
					</Button>
				</div>
			{:else}
				{#if access.pairingEnded}
					<p
						class={['text-body-sm', access.pairingEnded === 'tries' && 'text-destructive']}
						role="status"
					>
						{access.pairingEnded === 'tries' ? TEXT.TRIES : TEXT.PAIRED}
					</p>
				{/if}

				<Button
					disabled={isBusy || access.state !== 'on'}
					onclick={() => void change(() => client.startPhonePairing())}
					variant="outline"
				>
					<Plus class={ICON_CLASS_DEFAULT} />

					{TEXT.ADD}
				</Button>
			{/if}
		</SettingsGroup>
	{/if}

	<SettingsChatSharedChats />
</div>
