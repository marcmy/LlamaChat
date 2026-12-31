/**
 * Pure, argument-aware auto-approval policy engine for tool calls.
 * No Svelte or DOM dependencies so it stays straightforward to unit test.
 */
import { isPowerShellAllowed, type PowerShellRules,powerShellScriptOf } from './powershell-policy.ts';

export type PermissionRuleSuggestion =
	| { kind: 'shell_prefix'; value: string; label: string }
	| { kind: 'mcp_subtool'; value: string; label: string };

export interface ToolAutoApprovalPolicy {
	enabled: boolean;
	autoAllowSafeReads: boolean;
	restrictReadsToCwd: boolean;
	autoAllowWritesInCwd: boolean;
	autoAllowReadOnlyShell: boolean;
	autoAllowStaticRea: boolean;
	autoAllowBraveSearch: boolean;
	autoAllowTorReadOnly: boolean;
	autoAllowTorBrowserInteractive: boolean;
	autoAllowBackgroundTaskRead: boolean;
	autoAllowSkills: boolean;
	autoAllowComputerReadOnly: boolean;
	autoAllowComputerInput: boolean;
	allowedShellPrefixes: string[];
	allowedMcpSubTools: string[];
	deniedShellPatterns: string[];
	sensitivePathPatterns: string[];
}

export interface ShellCheckOptions {
	/**
	 * Judge every command of a chain (`cd src && type a.ts & dir`) on its own instead of asking about
	 * any chain. For a caller that runs what is allowed without looking for programs in the folder
	 * the chain moves to.
	 */
	chains?: boolean;
	/** Beginnings of commands the user allowed for this run. */
	runPrefixes?: readonly string[];
}

export interface ToolPolicyEvaluation {
	/** Allowing commands that begin like this would be enough to run this one. */
	runPrefixes?: string[];
	/**
	 * Files an allowed command writes, by full path. Their names are in the working directory; whether a
	 * link leads out of it is for the caller to see.
	 */
	writes?: string[];
	action: 'allow' | 'ask';
	reason: string;
	flaggedReason?: string;
	ruleSuggestion?: PermissionRuleSuggestion;
	detail?: string;
}

export const DEFAULT_DENIED_SHELL_PATTERNS: readonly string[] = [
	'rm',
	'del',
	'erase',
	'rd',
	'rmdir',
	'remove-item',
	'move-item',
	'rename-item',
	'format',
	'diskpart',
	'reg',
	'regedit',
	'sc',
	'schtasks',
	'net',
	'netsh',
	'takeown',
	'icacls',
	'attrib',
	'chmod',
	'chown',
	'taskkill',
	'kill',
	'stop-process',
	'shutdown',
	'restart-computer',
	'curl',
	'wget',
	'iwr',
	'irm',
	'invoke-webrequest',
	'invoke-restmethod',
	'start-bitstransfer',
	'bitsadmin',
	'ssh',
	'scp',
	'sftp',
	'ftp',
	'powershell',
	'pwsh',
	'wscript',
	'cscript',
	'mshta',
	'rundll32',
	'regsvr32',
	'msiexec',
	'winget',
	'choco',
	'pip install',
	'npm install',
	'npm exec',
	'npx',
	'pnpm add',
	'node -e',
	'python -c',
	'start-process',
	'invoke-expression',
	'iex',
	'set-content',
	'add-content',
	'out-file',
	'new-item',
	'git push',
	'git reset',
	'git clean',
	'git checkout',
	'git commit',
	'git rebase',
	'git merge',
	'git rm',
	'certutil -urlcache',
	'certutil -decode',
	'certutil -encode'
];

export const DEFAULT_SENSITIVE_PATH_PATTERNS: readonly string[] = [
	'.ssh',
	'.gnupg',
	'.aws',
	'.kube',
	'.docker',
	'.env',
	'id_rsa',
	'id_ed25519',
	'credentials',
	'secrets',
	'ntuser.dat',
	'AppData/Roaming/Microsoft',
	'Windows/System32',
	'etc/shadow',
	'etc/passwd'
];

export const STATIC_SAFE_REA_SUBTOOLS: ReadonlySet<string> = new Set([
	// Read-only session inspection (lifecycle/reset/import/annotation mutations moved to SIDE_EFFECT_REA_SUBTOOLS)
	'binary_session',
	// Static binary / artifact / firmware / APK / WASM / JS / PCAP / SQLite / EVTX / NTFS / evidence inspection
	'address_name',
	'address_to_file_offset',
	'analyze_function',
	'analyze_javascript_application',
	'analyze_swift_types',
	'analyze_web_bundle',
	'audit_release_exposure',
	'batch_decompile',
	'binary_overview',
	'build_call_path',
	'build_reconstruction_obligation_ledger',
	'cluster_artifacts',
	'compare_application_versions',
	'compare_artifacts',
	'compare_bundles',
	'compare_functions',
	'compare_javascript_export_shapes',
	'compare_managed_members',
	'compare_process_captures',
	'compare_static_and_observed_endpoints',
	'compare_wasm_interfaces',
	'compare_web_captures',
	'compare_web_screenshots',
	'correlate_static_and_runtime',
	'current_address',
	'current_document',
	'current_procedure',
	'decode_android_resources',
	'decode_interface_builder',
	'decode_signal_recording',
	'decompile_all',
	'decompile_jeb_item',
	'demangle_swift',
	'discover_webmcp_tools',
	'evaluate_reconstruction_coverage',
	'find_changed_behavior',
	'find_xrefs_to_name',
	'frida_session_status',
	'gdb_session_status',
	'get_call_graph',
	'get_evidence_bundle',
	'get_navigation_context',
	'get_objc_classes',
	'get_objc_protocols',
	'goto_address',
	'guided_workflows',
	'identify_flutter_build',
	'identify_native_toolchain',
	'inspect_adb_client',
	'inspect_adb_device',
	'inspect_adb_display',
	'inspect_adb_package',
	'inspect_adb_window',
	'inspect_address_context',
	'inspect_analysis_settings',
	'inspect_analysis_view',
	'inspect_android_class',
	'inspect_android_jni_bindings',
	'inspect_android_method',
	'inspect_android_package',
	'inspect_api_contract',
	'inspect_apk_signature',
	'inspect_apktool_client',
	'inspect_apple_ips',
	'inspect_artifact',
	'inspect_asset_catalog',
	'inspect_baml',
	'inspect_binary_hardening',
	'inspect_binary_layout',
	'inspect_byte_entropy',
	'inspect_dart_aot',
	'inspect_deb_package',
	'inspect_desktop_application',
	'inspect_devicetree',
	'inspect_dwarf_units',
	'inspect_electron_fuses',
	'inspect_electron_page',
	'inspect_elf_debug_link',
	'inspect_elf_dependencies',
	'inspect_elf_notes',
	'inspect_elf_unwind_ranges',
	'inspect_erlang_beam',
	'inspect_esp_nvs',
	'inspect_evm_interface',
	'inspect_evtx_archive',
	'inspect_file_strings',
	'inspect_firmware_architecture_candidates',
	'inspect_firmware_mmio',
	'inspect_firmware_regions',
	'inspect_firmware_vector_table',
	'inspect_go_binary',
	'inspect_gpu_code_objects',
	'inspect_il2cpp_metadata',
	'inspect_jeb_client',
	'inspect_kernel_build_config',
	'inspect_kernel_module',
	'inspect_keyed_archive',
	'inspect_labview_artifact',
	'inspect_macho',
	'inspect_macho_function_starts',
	'inspect_managed_artifact',
	'inspect_managed_members',
	'inspect_managed_native_boundaries',
	'inspect_maven_gradle_metadata',
	'inspect_model_artifact',
	'inspect_native_api',
	'inspect_native_data_type',
	'inspect_native_dispatch_metadata',
	'inspect_native_exports',
	'inspect_native_initializers',
	'inspect_native_instruction',
	'inspect_native_load_image',
	'inspect_ntfs_journal',
	'inspect_nuget_nupkg',
	'inspect_oci_image_layout',
	'inspect_packet_capture',
	'inspect_packet_fields',
	'inspect_pcap_capture',
	'inspect_pcap_client',
	'inspect_pe_certificates',
	'inspect_pe_imports',
	'inspect_pe_load_config',
	'inspect_pe_overlay',
	'inspect_pe_resources',
	'inspect_pe_unwind_ranges',
	'inspect_playwright_trace',
	'inspect_plist',
	'inspect_procedure_hardware_instructions',
	'inspect_python_pyc',
	'inspect_python_wheel',
	'inspect_recorded_crash',
	'inspect_rust_binary',
	'inspect_signal_decoders',
	'inspect_signature',
	'inspect_sqlite_database',
	'inspect_uefi_firmware',
	'inspect_uefi_nvram',
	'inspect_uniffi_library',
	'inspect_v8_code_cache',
	'inspect_vsix_package',
	'inspect_wasm_artifact',
	'inspect_web_event_listeners',
	'inspect_web_network_capture',
	'inspect_web_page',
	'inspect_windows_shortcut',
	'inspect_with_objdump',
	'inspect_yara_matches',
	'inventory_managed_features',
	'list_adb_devices',
	'list_adb_directory',
	'list_adb_features',
	'list_adb_packages',
	'list_adb_processes',
	'list_adb_services',
	'list_architectures',
	'list_bookmarks',
	'list_browser_targets',
	'list_cutter_sessions',
	'list_documents',
	'list_electron_targets',
	'list_frida_devices',
	'list_frida_processes',
	'list_javascript_runtime_targets',
	'list_jeb_units',
	'list_names',
	'list_procedures',
	'list_segments',
	'list_strings',
	'list_unknowns',
	'match_native_functions',
	'next_address',
	'prev_address',
	'procedure_address',
	'procedure_assembly',
	'procedure_callees',
	'procedure_callers',
	'procedure_info',
	'procedure_pseudo_code',
	'procedure_references',
	'project_android_application_graph',
	'project_apple_application_graph',
	'project_harmony_application_graph',
	'project_managed_application_graph',
	'read_adb_logcat',
	'read_adb_setting',
	'read_bytes',
	'read_function_instructions',
	'read_guidance_section',
	'reconcile_javascript_runtime',
	'recover_javascript_sources',
	'recover_protobuf_descriptors',
	'resolve_adb_packages',
	'resolve_containing_procedure',
	'resolve_native_call_targets',
	'rizin_debug_session_status',
	'search_android_classes',
	'search_bytes',
	'search_guidance',
	'search_instructions',
	'search_procedures',
	'search_strings',
	'trace_android_references',
	'trace_application_feature',
	'trace_call_path',
	'trace_dylib_resolution',
	'trace_feature',
	'trace_javascript_semantics',
	'trace_native_values',
	'trace_web_module_imports',
	'trace_web_source_location',
	'verify_managed_native_boundaries',
	'verify_reconstruction',
	'verify_unknown_resolution',
	'xrefs'
]);

export const SIDE_EFFECT_REA_SUBTOOLS: ReadonlySet<string> = new Set([
	// Session lifecycle & evidence/investigation mutations (moved from STATIC_SAFE_REA_SUBTOOLS — SEC-016)
	'open_binary',
	'open_bundle_resources',
	'close_binary',
	'reset_investigation',
	'open_jeb_project',
	'import_evidence_bundle',
	'import_managed_reconstruction',
	'comment',
	'inline_comment',
	'record_unknown',
	'update_unknown',
	// Database mutations
	'annotate_native_function',
	'define_native_data_types',
	'set_address_name',
	'set_addresses_names',
	'set_bookmark',
	'set_comment',
	'set_inline_comment',
	'unset_bookmark',
	// Live execution, debuggers, instrumentation
	'execute_rizin_command',
	'cutter_command',
	'start_gdb_session',
	'gdb_console',
	'close_gdb_session',
	'start_rizin_debug_session',
	'rizin_debug_command',
	'close_rizin_debug_session',
	'start_frida_session',
	'load_frida_script',
	'resume_frida_session',
	'unload_frida_script',
	'close_frida_session',
	'instrument_with_frida',
	'observe_native_calls',
	'observe_native_ui',
	'observe_web_execution',
	'observe_web_session',
	'observe_javascript_runtime',
	'capture_native_ui_scenario',
	'capture_process_scenario',
	'capture_browser_scenario',
	'capture_electron_scenario',
	'capture_web_screenshot',
	'capture_adb_screen',
	'sample_windows_process',
	// ADB mutations & app control
	'push_adb_file',
	'pull_adb_file',
	'pull_adb_package',
	'install_adb_package',
	'uninstall_adb_package',
	'start_adb_app',
	'start_adb_activity',
	'stop_adb_app',
	'collect_adb_bugreport',
	// Build computer / environment mutation
	'start_build_computer',
	'act_on_build_computer',
	'start_build_capture',
	'mark_build_checkpoint',
	'stop_build_capture',
	'export_build_environment',
	'check_build_task',
	'record_build_consent',
	'close_build_computer',
	'measure_build_task',
	// Settings / runtime changes
	'update_analysis_settings'
]);

const READ_ONLY_SHELL_COMMANDS: ReadonlySet<string> = new Set([
	// Windows CMD
	'dir',
	'type',
	'find',
	'findstr',
	'where',
	'whoami',
	'hostname',
	'ver',
	'echo',
	'echo.',
	'fc',
	'comp',
	'tree',
	'more',
	'sort',
	'tasklist',
	'systeminfo',
	// PowerShell read-only cmdlets
	'get-childitem',
	'gci',
	'get-content',
	'gc',
	'select-string',
	'sls',
	'get-item',
	'gi',
	'get-itemproperty',
	'get-filehash',
	'get-process',
	'gps',
	'get-location',
	'gl',
	'test-path',
	'measure-object',
	'select-object',
	'where-object',
	'format-table',
	'format-list',
	'out-string',
	'sort-object',
	'group-object',
	'convertfrom-json',
	'convertto-json',
	// POSIX / dev / RE inspection
	'ls',
	'cat',
	'head',
	'tail',
	'grep',
	'rg',
	'fd',
	'wc',
	'pwd',
	'which',
	'file',
	'stat',
	'strings',
	'sha256sum',
	'md5sum',
	'xxd',
	'hexdump',
	'od',
	'nm',
	'readelf',
	'objdump',
	'dumpbin',
	'llvm-objdump',
	'llvm-readobj',
	'sigcheck',
	'diff',
	'uniq',
	'cut',
	'tr'
]);
const SAFE_GIT_SUBCOMMANDS: ReadonlySet<string> = new Set([
	'status',
	'diff',
	'log',
	'show',
	'branch',
	'tag',
	'rev-parse',
	'ls-files',
	'describe',
	'blame',
	'shortlog'
]);
const GENERIC_SHELL_WRAPPERS: ReadonlySet<string> = new Set([
	'cmd',
	'cmd.exe',
	'powershell',
	'powershell.exe',
	'pwsh',
	'pwsh.exe',
	'sh',
	'bash',
	'zsh',
	'python',
	'python3',
	'python.exe',
	'node',
	'node.exe'
]);
const MULTI_TOKEN_SUGGESTION_PREFIXES: ReadonlySet<string> = new Set([
	'git',
	'npm',
	'pnpm',
	'yarn',
	'bun',
	'cargo',
	'go',
	'dotnet',
	'pip',
	'pip3',
	'docker',
	'podman',
	'kubectl',
	'certutil'
]);
const DETAIL_MAX_CHARS = 600;

export const SKILLS_READ_ONLY_TOOLS: ReadonlySet<string> = new Set([
	'skills_search',
	'skills_list',
	'skills_read',
	'skills_read_file'
]);

export const AGENT_SAFE_READ_TOOLS: ReadonlySet<string> = new Set([
	'artifact_list',
	'artifact_inspect',
	'memory_recall'
]);

export const LOCAL_ADAPTER_READ_TOOLS: ReadonlySet<string> = new Set([
	'symbol_outline',
	'symbol_references',
	'duckdb_query',
	'doc_to_markdown',
	'docs_lexical_search'
]);

export const REMOTE_ADAPTER_READ_TOOLS: ReadonlySet<string> = new Set([
	'context7_resolve_library',
	'context7_query_docs',
	'exa_search',
	'github_repo_info',
	'github_list_issues',
	'github_get_pr',
	'github_ci_status',
	'pkg_metadata',
	'osv_check',
	'hf_metadata',
	'wolfram_query',
	'openalex_search',
	'arxiv_search',
	'firecrawl_extract'
]);

export const COMPUTER_READ_ONLY_TOOLS: ReadonlySet<string> = new Set([
	'computer_screenshot',
	'computer_list_windows',
	'computer_ui_tree',
	'computer_cursor_info',
	'computer_wait',
	'computer_find_apps',
	'computer_find_elements',
	'computer_inspect_element'
]);

export const COMPUTER_INPUT_TOOLS: ReadonlySet<string> = new Set([
	'computer_click',
	'computer_move',
	'computer_drag',
	'computer_scroll',
	'computer_type_text',
	'computer_press_keys',
	'computer_focus_window',
	'computer_element_action'
]);

/**
 * Starting a program is a different consent from controlling one that is already open, so the
 * mouse/keyboard toggle does not cover it. Allowed only by its own `computer:launch_app` rule.
 */
export const COMPUTER_LAUNCH_TOOLS: ReadonlySet<string> = new Set(['computer_launch_app']);

export const TOR_BROWSER_READ_ONLY_TOOLS: ReadonlySet<string> = new Set([
	'tor_browser_goto',
	'tor_browser_extract',
	'tor_browser_elements',
	'tor_browser_screenshot',
	'tor_browser_scroll',
	'tor_browser_navigate',
	'tor_browser_tabs'
]);

export const TOR_BROWSER_INTERACTIVE_TOOLS: ReadonlySet<string> = new Set([
	'tor_browser_click',
	'tor_browser_type',
	'tor_browser_press',
	'tor_browser_select',
	'tor_browser_new_identity',
	'tor_browser_close'
]);

export function createDefaultToolAutoApprovalPolicy(): ToolAutoApprovalPolicy {
	return {
		allowedMcpSubTools: [],
		allowedShellPrefixes: [],
		autoAllowBackgroundTaskRead: true,
		autoAllowBraveSearch: true,
		autoAllowComputerInput: false,
		autoAllowComputerReadOnly: true,
		autoAllowReadOnlyShell: true,
		autoAllowSafeReads: true,
		autoAllowSkills: true,
		autoAllowStaticRea: true,
		autoAllowTorBrowserInteractive: false,
		autoAllowTorReadOnly: false,
		autoAllowWritesInCwd: false,
		deniedShellPatterns: [...DEFAULT_DENIED_SHELL_PATTERNS],
		enabled: true,
		restrictReadsToCwd: false,
		sensitivePathPatterns: [...DEFAULT_SENSITIVE_PATH_PATTERNS]
	};
}

function readBoolean(value: unknown, fallback: boolean): boolean {
	return typeof value === 'boolean' ? value : fallback;
}

function readStringArray(value: unknown, fallback: readonly string[]): string[] {
	if (!Array.isArray(value)) return [...fallback];

	const seen = new Set<string>();
	const result: string[] = [];

	for (const item of value) {
		if (typeof item !== 'string') continue;

		const trimmed = item.trim();

		if (!trimmed || seen.has(trimmed)) continue;

		seen.add(trimmed);
		result.push(trimmed);
	}

	return result;
}

export function normalizeToolAutoApprovalPolicy(raw: unknown): ToolAutoApprovalPolicy {
	const defaults = createDefaultToolAutoApprovalPolicy();

	if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
		return defaults;
	}

	const obj = raw as Record<string, unknown>;

	return {
		allowedMcpSubTools: readStringArray(obj.allowedMcpSubTools, defaults.allowedMcpSubTools),
		allowedShellPrefixes: readStringArray(obj.allowedShellPrefixes, defaults.allowedShellPrefixes),
		autoAllowBackgroundTaskRead: readBoolean(
			obj.autoAllowBackgroundTaskRead,
			defaults.autoAllowBackgroundTaskRead
		),
		autoAllowBraveSearch: readBoolean(obj.autoAllowBraveSearch, defaults.autoAllowBraveSearch),
		autoAllowComputerInput: readBoolean(
			obj.autoAllowComputerInput,
			defaults.autoAllowComputerInput
		),
		autoAllowComputerReadOnly: readBoolean(
			obj.autoAllowComputerReadOnly,
			defaults.autoAllowComputerReadOnly
		),
		autoAllowReadOnlyShell: readBoolean(
			obj.autoAllowReadOnlyShell,
			defaults.autoAllowReadOnlyShell
		),
		autoAllowSafeReads: readBoolean(obj.autoAllowSafeReads, defaults.autoAllowSafeReads),
		autoAllowSkills: readBoolean(obj.autoAllowSkills, defaults.autoAllowSkills),
		autoAllowStaticRea: readBoolean(obj.autoAllowStaticRea, defaults.autoAllowStaticRea),
		autoAllowTorBrowserInteractive: readBoolean(
			obj.autoAllowTorBrowserInteractive,
			defaults.autoAllowTorBrowserInteractive
		),
		autoAllowTorReadOnly: readBoolean(obj.autoAllowTorReadOnly, defaults.autoAllowTorReadOnly),
		autoAllowWritesInCwd: readBoolean(obj.autoAllowWritesInCwd, defaults.autoAllowWritesInCwd),
		deniedShellPatterns: readStringArray(obj.deniedShellPatterns, defaults.deniedShellPatterns),
		enabled: readBoolean(obj.enabled, defaults.enabled),
		restrictReadsToCwd: readBoolean(obj.restrictReadsToCwd, defaults.restrictReadsToCwd),
		sensitivePathPatterns: readStringArray(
			obj.sensitivePathPatterns,
			defaults.sensitivePathPatterns
		)
	};
}

function isWindowsDrivePath(p: string): boolean {
	return /^[a-zA-Z]:(?:\/|$)/.test(p);
}

function isUncPath(p: string): boolean {
	return p.startsWith('//') && !p.startsWith('///');
}

function isAbsoluteFsPath(p: string): boolean {
	const slash = p.replace(/\\/g, '/');

	return isWindowsDrivePath(slash) || isUncPath(slash) || slash.startsWith('/');
}

/**
 * Normalize a filesystem path across Windows drive, UNC, POSIX, and relative
 * formats while resolving `.` and `..` segments cleanly.
 */
export function normalizeFsPath(p: string): string {
	const raw = p.trim().replace(/\\/g, '/');

	if (!raw) return '';

	let prefix = '';
	let rest = raw;
	let isAbsolute = false;

	if (isWindowsDrivePath(raw)) {
		prefix = raw.slice(0, 2).toLowerCase();
		rest = raw.slice(2);
		isAbsolute = true;
	} else if (isUncPath(raw)) {
		const parts = raw.slice(2).split('/').filter(Boolean);

		if (parts.length >= 2) {
			prefix = `//${parts[0].toLowerCase()}/${parts[1].toLowerCase()}`;
			rest = parts.slice(2).join('/');
			isAbsolute = true;
		} else {
			prefix = '//';
			rest = parts.join('/');
			isAbsolute = true;
		}
	} else if (raw.startsWith('/')) {
		prefix = '';
		rest = raw;
		isAbsolute = true;
	}

	const stack: string[] = [];

	for (const segment of rest.split('/')) {
		if (!segment || segment === '.') continue;

		if (segment === '..') {
			if (stack.length > 0 && stack[stack.length - 1] !== '..') {
				stack.pop();
			} else if (!isAbsolute) {
				stack.push('..');
			}
		} else {
			stack.push(segment);
		}
	}

	const joined = stack.join('/');

	if (prefix) {
		const normalized = joined ? `${prefix}/${joined}` : `${prefix}/`;

		return normalized;
	}

	if (isAbsolute) {
		return joined ? `/${joined}` : '/';
	}

	return joined || '.';
}

function resolveAgainstCwd(targetPath: string, cwd?: string): string {
	const trimmed = targetPath.trim();

	if (!trimmed) return '';

	if (trimmed.startsWith('~') || isAbsoluteFsPath(trimmed)) {
		return normalizeFsPath(trimmed);
	}

	if (!cwd?.trim()) {
		return normalizeFsPath(trimmed);
	}

	return normalizeFsPath(`${cwd}/${trimmed}`);
}

/**
 * Returns true strictly when both `cwd` and `targetPath` are non-empty and
 * `targetPath` (resolved relative to `cwd` if relative) stays within `cwd`.
 */
export function isPathInsideCwd(targetPath: string, cwd?: string): boolean {
	if (!cwd?.trim() || !targetPath?.trim()) return false;

	if (targetPath.trim().startsWith('~')) return false;

	const normCwd = normalizeFsPath(cwd);

	if (!normCwd) return false;

	const resolved = resolveAgainstCwd(targetPath, cwd);

	if (!resolved) return false;

	const caseInsensitive = isWindowsDrivePath(normCwd) || isUncPath(normCwd);
	const cmpCwd = caseInsensitive ? normCwd.toLowerCase() : normCwd;
	const cmpTarget = caseInsensitive ? resolved.toLowerCase() : resolved;

	if (cmpTarget === cmpCwd) return true;

	const boundary = cmpCwd.endsWith('/') ? cmpCwd : `${cmpCwd}/`;

	return cmpTarget.startsWith(boundary);
}

function stripWindowsAdsAndTrailing(segment: string): string {
	// Strip NTFS alternate data stream suffixes (e.g. .env::$DATA) and trailing dots/spaces
	const colonIdx = segment.indexOf(':');
	const noAds = colonIdx > 0 ? segment.slice(0, colonIdx) : segment;

	return noAds.replace(/[. ]+$/, '');
}

function matchesSingleSensitivePattern(normalizedLower: string, pattern: string): boolean {
	const normPattern = pattern.trim().replace(/\\/g, '/').toLowerCase();

	if (!normPattern) return false;

	const cleanedSegments = normalizedLower.split('/').map((seg, idx) => {
		// Preserve Windows drive prefix like "c:"
		if (idx === 0 && /^[a-z]:$/.test(seg)) return seg;

		return stripWindowsAdsAndTrailing(seg);
	});
	const cleanedPath = cleanedSegments.join('/');

	if (normPattern === '.env') {
		return cleanedSegments.some((seg) => seg === '.env' || seg.startsWith('.env.'));
	}

	return normalizedLower.includes(normPattern) || cleanedPath.includes(normPattern);
}

export function matchesSensitivePath(
	targetPath: string,
	cwd: string | undefined,
	patterns: readonly string[]
): string | null {
	if (!targetPath?.trim() || patterns.length === 0) return null;

	const rawLower = targetPath.trim().replace(/\\/g, '/').toLowerCase();
	const resolvedLower = resolveAgainstCwd(targetPath, cwd).toLowerCase();

	for (const pattern of patterns) {
		if (
			matchesSingleSensitivePattern(rawLower, pattern) ||
			(resolvedLower && matchesSingleSensitivePattern(resolvedLower, pattern))
		) {
			return pattern;
		}
	}

	return null;
}

function escapeRegExp(value: string): string {
	return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function normalizeForDeniedMatch(command: string): string {
	// Normalize cmd.exe caret escapes (^) and inline quote splitting (c"m"d / "") before matching
	return command.replace(/\^/g, '').replace(/"/g, '');
}

function matchDeniedShellPattern(command: string, patterns: readonly string[]): string | null {
	const candidates = [command, normalizeForDeniedMatch(command)];

	for (const rawPattern of patterns) {
		const pattern = rawPattern.trim();

		if (!pattern) continue;

		const escaped = pattern
			.split(/\s+/)
			.map((part) => escapeRegExp(part))
			.join('\\s+');
		const regex = new RegExp(
			`(?:^|[\\s;|&"'\`(])(?:[a-zA-Z]:[\\\\/][^\\s;|&"'\`]*[\\\\/])?${escaped}(?:\\.exe)?(?:$|[\\s;|&"'\`),])`,
			'i'
		);

		if (candidates.some((cand) => regex.test(cand))) {
			return pattern;
		}
	}

	return null;
}

function hasUnsafeOutsideQuotes(text: string): boolean {
	// cmd.exe only treats double quotes (") as delimiters — never single quotes or backslash-escaped quotes.
	let inDouble = false;

	for (let i = 0; i < text.length; i++) {
		const ch = text[i];

		if (ch === '\r' || ch === '\n' || ch === '^' || ch === '%' || ch === '!') return true;

		if (ch === '\\' && text[i + 1] === '"') return true;

		if (ch === '"') {
			inDouble = !inDouble;

			continue;
		}

		if (inDouble) {
			if (ch === '`' || (ch === '$' && (text[i + 1] === '(' || text[i + 1] === '{'))) {
				return true;
			}

			continue;
		}

		if (
			ch === ';' ||
			ch === '<' ||
			ch === '`' ||
			ch === '|' ||
			ch === '&' ||
			ch === '>' ||
			ch === '(' ||
			ch === ')' ||
			ch === '$'
		) {
			return true;
		}
	}

	return inDouble;
}

/**
 * Unwrap at most ONE outer `cmd /c "..."` wrapper when nothing outside the
 * quotes contains shell metacharacters. Never unwraps nested `cmd /c` or PowerShell.
 */
function unwrapSingleCmdWrapper(command: string): string {
	const trimmed = command.trim();
	const match = trimmed.match(
		/^(?:cmd(?:\.exe)?)(?:\s+\/[dsqDSQ])*\s+\/[cC]\s+"([\s\S]*)"$/
	);

	if (!match) return trimmed;

	const inner = match[1];

	// Ensure the closing quote at the end truly pairs with the opening quote after /c
	// rather than ending an earlier quoted segment followed by another command.
	let quoteOpen = true;

	for (let i = 0; i < inner.length; i++) {
		const ch = inner[i];

		if (ch === '\\' && inner[i + 1] === '"') {
			i++;

			continue;
		}

		if (ch === '"') {
			quoteOpen = !quoteOpen;
		}
	}

	if (!quoteOpen) return trimmed;

	const prefixMatch = trimmed.match(/^(?:cmd(?:\.exe)?)(?:\s+\/[dsqDSQ])*\s+\/[cC]\s+/);

	if (prefixMatch && hasUnsafeOutsideQuotes(prefixMatch[0])) return trimmed;

	return inner.trim();
}

interface ShellScanResult {
	unsafe: boolean;
	segments: string[];
	/** The segments by command of a chain; a single one without a chain. */
	pipelines?: string[][];
}

function scanAndSplitPipeline(command: string, chains = false): ShellScanResult {
	// cmd.exe parser-accurate scanning (SEC-001):
	// Single quotes (') and backslash-escaped quotes (\") are NOT delimiters in cmd.exe.
	// Caret (^), percent (%), bang (!), CR/LF, and parens are rejected outside/inside quotes
	// because cmd.exe expands %VAR%, !VAR!, and ^ escapes even inside unquoted or mixed contexts.
	let inDouble = false;
	let current = '';
	let pipeline: string[] = [];

	const pipelines: string[][] = [pipeline];
	const segments: string[] = [];
	const endSegment = () => {
		segments.push(current.trim());
		pipeline.push(current.trim());
		current = '';
	};

	for (let i = 0; i < command.length; i++) {
		const ch = command[i];

		if (ch === '\r' || ch === '\n' || ch === '^' || ch === '%' || ch === '!') {
			return { segments: [], unsafe: true };
		}

		// Reject backslash immediately before double quote (cmd.exe parser differential vs POSIX/JS)
		if (ch === '\\' && command[i + 1] === '"') {
			return { segments: [], unsafe: true };
		}

		if (ch === '"') {
			inDouble = !inDouble;
			current += ch;

			continue;
		}

		if (inDouble) {
			if (ch === '`' || (ch === '$' && (command[i + 1] === '(' || command[i + 1] === '{'))) {
				return { segments: [], unsafe: true };
			}

			current += ch;

			continue;
		}

		// Reject single-quoted segments containing cmd.exe metacharacters (cmd.exe does not protect them)
		if (ch === "'") {
			const nextQuote = command.indexOf("'", i + 1);

			if (nextQuote === -1) {
				// Leave unmatched apostrophes conservatively allowed only if no metachar follows; scanner checks rest.
				current += ch;

				continue;
			}

			const inside = command.slice(i + 1, nextQuote);

			if (/[&|;<>^%!`$\r\n()]/.test(inside)) {
				return { segments: [], unsafe: true };
			}

			current += command.slice(i, nextQuote + 1);
			i = nextQuote;

			continue;
		}

		if (ch === ';' || ch === '<' || ch === '`' || ch === '(' || ch === ')' || ch === '$') {
			return { segments: [], unsafe: true };
		}

		if (chains && (ch === '&' || (ch === '|' && command[i + 1] === '|'))) {
			// a & b, a && b, a || b: any of them may run, so each has to pass
			if (command[i + 1] === ch) i++;

			endSegment();
			pipeline = [];
			pipelines.push(pipeline);

			continue;
		}

		if (ch === '|') {
			if (command[i + 1] === '|') {
				return { segments: [], unsafe: true };
			}

			endSegment();

			continue;
		}

		if (ch === '&') {
			// && chaining or stray backgrounding & is unsafe (2>&1 is handled below)
			return { segments: [], unsafe: true };
		}

		if (ch === '2' && command.slice(i, i + 4) === '2>&1') {
			const prev = i === 0 ? ' ' : command[i - 1];
			const next = i + 4 >= command.length ? ' ' : command[i + 4];

			if (/\s/.test(prev) && /[\s|]/.test(next)) {
				i += 3;

				continue;
			}
		}

		if (ch === '2' && /^2>nul(?=[\s|]|$)/i.test(command.slice(i))) {
			const prev = i === 0 ? ' ' : command[i - 1];

			if (/\s/.test(prev)) {
				i += 4;

				continue;
			}
		}

		if (ch === '>') {
			return { segments: [], unsafe: true };
		}

		current += ch;
	}

	if (inDouble) {
		return { segments: [], unsafe: true };
	}

	endSegment();

	if (segments.some((seg) => !seg)) {
		return { segments: [], unsafe: true };
	}

	return { pipelines, segments, unsafe: false };
}

function tokenizeCommand(segment: string): string[] {
	const tokens: string[] = [];

	let current = '';
	let inDouble = false;
	let inToken = false;

	for (let i = 0; i < segment.length; i++) {
		const ch = segment[i];

		if (ch === '"') {
			inDouble = !inDouble;
			inToken = true;

			continue;
		}

		if (inDouble) {
			current += ch;

			continue;
		}

		if (/\s/.test(ch)) {
			if (inToken) {
				tokens.push(current);
				current = '';
				inToken = false;
			}

			continue;
		}

		current += ch;
		inToken = true;
	}

	if (inToken) tokens.push(current);

	return tokens;
}

function normalizeExecutableName(raw: string): string {
	const base = raw.replace(/\\/g, '/').split('/').pop() ?? raw;

	return base.toLowerCase().replace(/\.exe$/, '');
}

/** A program by its full path in a folder that only an administrator can write to. */
function isInstalledProgram(file: string): boolean {
	return /^[a-z]:\/(?:windows|program files(?: \(x86\))?)\//i.test(normalizeFsPath(file));
}

/** The folder a `cd` goes to, '' for a bare `cd`, null for anything else or a folder that cannot be told. */
function changeDirectoryTarget(segment: string): string | null {
	const match = segment.match(/^(?:cd|chdir)(?=$|[\s.\\/])(?:\s*\/d(?=\s))?\s*(.*)$/i);

	if (!match) return null;

	const target = match[1].replace(/"/g, '').trim();

	// wildcards and short names hide the folder; a network folder would be contacted
	return /[*?~]|^[\\/]{2}/.test(target) || target.startsWith('/') ? null : target;
}

/** Programs that run whatever they are given, or can delete or publish: never allowed by name for a run. */
const NEVER_FOR_A_RUN: ReadonlySet<string> = new Set(
	(
		'cmd powershell pwsh sh bash zsh wsl busybox start call for if else do set env xargs forfiles ' +
		'runas sudo gsudo conhost explorer wmic msbuild robocopy rclone docker podman kubectl gh aws az ' +
		'gcloud adb setx mklink subst doskey vssadmin wevtutil bcdedit cipher fsutil certutil pushd popd'
	).split(' ')
);
const NEVER_SUBCOMMANDS: ReadonlySet<string> = new Set(
	(
		'publish unpublish uninstall un remove rm delete prune clean install i ci add exec dlx x link ' +
		'login logout token owner deprecate config cache nuget push get'
	).split(' ')
);
const GIT_SUBCOMMANDS_FOR_A_RUN: ReadonlySet<string> = new Set(['add', 'fetch']);

/** What to allow for a run so that this command does not ask again; undefined when nothing narrow fits. */
function runPrefixOf(segment: string): string | undefined {
	const tokens = tokenizeCommand(segment);
	const name = normalizeExecutableName(tokens[0] ?? '').replace(/\.(?:bat|cmd|com)$/, '');

	if (!name || NEVER_FOR_A_RUN.has(name)) return undefined;

	// `cmd/c x` and `@cmd` are cmd too
	if (!/^[\w.\\:-]+$/.test(tokens[0])) return undefined;

	if (!MULTI_TOKEN_SUGGESTION_PREFIXES.has(name)) return tokens[0];

	// `git -C folder push` would pass for `git`: only `npm test` and the like can be allowed
	const subcommand = tokens[1]?.toLowerCase() ?? '';

	if (!/^[a-z][\w:.-]*$/.test(subcommand)) return undefined;

	if (
		name === 'git'
			? !GIT_SUBCOMMANDS_FOR_A_RUN.has(subcommand)
			: NEVER_SUBCOMMANDS.has(subcommand)
	) {
		return undefined;
	}

	// one script by its name, not every script
	if (subcommand === 'run' || subcommand === 'run-script') {
		return /^[\w:.-]+$/.test(tokens[2] ?? '') && !tokens[2].startsWith('-')
			? tokens.slice(0, 3).join(' ')
			: undefined;
	}

	return `${tokens[0]} ${tokens[1]}`;
}

/** Judges a chain by its commands, each in the folders the ones before it may have moved to. */
function evaluateShellChain(
	command: string,
	detail: string,
	policy: ToolAutoApprovalPolicy,
	cwd: string | undefined,
	runPrefixes: readonly string[]
): ToolPolicyEvaluation {
	const { pipelines = [], unsafe } = scanAndSplitPipeline(command, true);

	if (unsafe) {
		return {
			action: 'ask',
			detail,
			reason: 'Shell command uses redirection, variables or substitution'
		};
	}

	const allowed = [...policy.allowedShellPrefixes, ...runPrefixes];
	const missing = new Set<string>();

	let folders = [cwd ?? ''];
	let isOfferable = true;
	let needsApproval = false;

	for (const segments of pipelines) {
		const target = segments.length === 1 ? changeDirectoryTarget(segments[0]) : null;

		if (target !== null) {
			// a cd can fail and the chain go on, so the folder before it still counts
			if (target) {
				folders = [
					...new Set([...folders, ...folders.map((folder) => resolveAgainstCwd(target, folder))])
				];
			}

			const sensitive = folders
				.map((folder) => matchesSensitivePath(folder, undefined, policy.sensitivePathPatterns))
				.find(Boolean);

			if (sensitive || folders.length > 16) {
				return {
					action: 'ask',
					detail,
					...(sensitive ? { flaggedReason: `References sensitive path: "${sensitive}"` } : {}),
					reason: 'Sensitive path referenced'
				};
			}

			continue;
		}

		for (const folder of folders) {
			const sensitive = segments
				.map((segment) =>
					commandReferencesSensitivePath(segment, folder, policy.sensitivePathPatterns)
				)
				.find(Boolean);

			if (sensitive) {
				return {
					action: 'ask',
					detail,
					flaggedReason: `References sensitive path: "${sensitive}"`,
					reason: 'Sensitive path referenced'
				};
			}
		}

		const isReadOnly = (segment: string) =>
			policy.autoAllowReadOnlyShell &&
			isReadOnlySegment(segment) &&
			!(pipelines.length > 1 && /(?:^|[\s"])\\\\[^\\\s]+\\/.test(segment));

		if (segments.every(isReadOnly)) continue;

		const isRestReadOnly = segments.slice(1).every(isReadOnly);

		if (isRestReadOnly && matchesAllowedShellPrefix(segments[0], allowed)) continue;

		needsApproval = true;

		const prefix = isRestReadOnly ? runPrefixOf(segments[0]) : undefined;

		if (prefix && matchesAllowedShellPrefix(segments[0], [prefix])) missing.add(prefix);
		else isOfferable = false;
	}

	if (!needsApproval) return { action: 'allow', reason: 'Every command is read-only or allowed' };

	const suggestion = pipelines.length === 1 ? extractShellRulePrefix(command) : undefined;

	return {
		action: 'ask',
		detail,
		reason: 'Shell command requires confirmation',
		...(suggestion ? { ruleSuggestion: suggestion } : {}),
		...(isOfferable ? { runPrefixes: [...missing] } : {})
	};
}

/** What the PowerShell reader knows about on its own; any other denied pattern still counts. */
const READ_BY_POWERSHELL_RULES: ReadonlySet<string> = new Set([
	'powershell',
	'pwsh',
	'set-content',
	'add-content',
	'out-file',
	'new-item'
]);
const RESERVED_DEVICE = /^(?:con|prn|aux|nul|clock\$|conin\$|conout\$|com\d|lpt\d)(?:\.|$)/i;

/**
 * Splits a line with PowerShell in it as cmd.exe does, for which every `"` opens or closes, also the one
 * of `\"`. Null for what cmd.exe would replace or what goes to a file.
 */
function splitPowerShellLine(command: string): string[][] | null {
	if (command.length > 8000 || /[\r\n!]/.test(command)) return null;

	// `%name%` is replaced, in quotes too. `% { $_ } | % { $_ }` names nothing
	const between = command.split('%').slice(1, -1);

	if (between.some((name) => !name.split(':')[0].includes('{'))) return null;

	const pipelines: string[][] = [[]];

	let current = '';
	let inQuotes = false;

	for (let i = 0; i < command.length; i++) {
		const ch = command[i];

		if (ch === '"') inQuotes = !inQuotes;

		if (inQuotes || ch === '"') {
			current += ch;

			continue;
		}

		if (/^2>(?:&1|nul)(?=[\s|&]|$)/i.test(command.slice(i, i + 6)) && /\s$/.test(current)) {
			i += command[i + 2] === '&' ? 3 : 4;

			continue;
		}

		if (ch === '<' || ch === '>' || ch === '^') return null;

		if (ch !== '&' && ch !== '|') {
			current += ch;

			continue;
		}

		pipelines.at(-1)?.push(current.trim());
		current = '';

		if (ch === '&' || command[i + 1] === '|') pipelines.push([]);

		if (command[i + 1] === ch) i++;
	}

	pipelines.at(-1)?.push(current.trim());

	return inQuotes || pipelines.flat().some((segment) => !segment) ? null : pipelines;
}

/** Whether a path is one that can be judged by its name: no other drive, stream, device or short name. */
function isPlainPath(path: string): boolean {
	const inDrive = path.replace(/^[a-z]:(?=[\\/])/i, '');

	return (
		!/[:<>"|]/.test(inDrive) &&
		!inDrive.startsWith('~') &&
		!inDrive
			.split(/[\\/]/)
			.some(
				(part) =>
					(part !== '.' && part !== '..' && /[. ]$/.test(part)) ||
					part.startsWith(' ') ||
					/~\d/.test(part) ||
					RESERVED_DEVICE.test(part)
			)
	);
}

function globMatches(glob: string, name: string): boolean {
	// a set of letters is taken for any of them
	const pattern = escapeRegExp(glob.replace(/\[[^\]]*\]?/g, '?')).replace(/\\\*/g, '.*').replace(/\\\?/g, '.?');

	return new RegExp(`^${pattern}$`, 'i').test(name);
}

/** The name Windows may also know a file by, which its filters look at too: `ENV~1` for `.env`. */
function shortNameOf(name: string): string {
	const [base, ...rest] = name.replace(/^\.+/, '').split('.');
	const extension = rest.at(-1);

	return `${base.slice(0, 6)}~1${extension ? `.${extension.slice(0, 3)}` : ''}`;
}

/** What PowerShell may do in these folders. New folders and written files are added to the lists. */
function powerShellRules(
	policy: ToolAutoApprovalPolicy,
	cwd: string,
	folders: string[],
	writes: Set<string>
): PowerShellRules {
	const patterns = policy.sensitivePathPatterns;
	const isInside = (path: string) =>
		isPlainPath(path) && folders.every((folder) => isPathInsideCwd(resolveAgainstCwd(path, folder), cwd));
	const isReadable = (path: string) =>
		isInside(path) && !folders.some((folder) => matchesSensitivePath(path, folder, patterns));

	return {
		enter(path) {
			if (!isReadable(path)) return false;

			for (const folder of [...folders]) {
				const target = resolveAgainstCwd(path, folder);

				if (!folders.includes(target)) folders.push(target);
			}

			return folders.length <= 16;
		},
		isGitReadOnly: (command) => isReadOnlySegment(command) && !/\s-C(?:\s|$)/.test(command),
		isInside,
		isReadable,
		isSensitive: (text) =>
			matchesSensitivePath(text, undefined, patterns) !== null ||
			text
				.split(/[\s'"`,;|(){}=:@]+/)
				.some((part) => matchesSensitivePath(part, undefined, patterns) !== null),
		isWritable(path) {
			if (!policy.autoAllowWritesInCwd || !isReadable(path)) return false;

			for (const folder of folders) {
				const target = resolveAgainstCwd(path, folder);

				// git runs what its own files say
				if (isPathInsideCwd(cwd, target) || /\/\.git(?:\/|$)/i.test(target)) return false;

				writes.add(target);
			}

			return true;
		},
		matchesSensitiveName: (glob) =>
			// for Windows `.` and `*.` and nothing at all match more than they say
			!/[a-z0-9_]/i.test(glob) ||
			/~|[. ]$/.test(glob) ||
			patterns
				.map((pattern) => pattern.trim())
				.filter((name) => name && !/[\\/]/.test(name))
				.flatMap((name) => (name === '.env' ? [name, '.env.local'] : [name]))
				.some((name) => globMatches(glob, name) || globMatches(glob, shortNameOf(name)))
	};
}

/**
 * Allows a line with PowerShell in it when all of it only reads in the working directory, or also writes
 * there and the user allowed that. Null leaves it to the other rules, by which PowerShell always asks.
 */
function evaluatePowerShellLine(
	command: string,
	policy: ToolAutoApprovalPolicy,
	cwd: string | undefined
): ToolPolicyEvaluation | null {
	if (!policy.autoAllowReadOnlyShell || !cwd?.trim() || !/\b(?:powershell|pwsh)\b/i.test(command)) return null;

	const pipelines = splitPowerShellLine(command);

	if (!pipelines || !pipelines.flat().some((segment) => powerShellScriptOf(segment) !== null)) return null;

	const others = policy.deniedShellPatterns.filter(
		(pattern) => !READ_BY_POWERSHELL_RULES.has(pattern.trim().toLowerCase())
	);

	// also as PowerShell sees it, without the backslash of \"
	if (matchDeniedShellPattern(command, others) || matchDeniedShellPattern(command.replace(/\\"/g, '"'), others)) {
		return null;
	}

	const folders = [normalizeFsPath(cwd)];
	const writes = new Set<string>();

	for (const segments of pipelines) {
		const target = segments.length === 1 ? changeDirectoryTarget(segments[0]) : null;

		if (target !== null) {
			if (target && !powerShellRules(policy, cwd, folders, writes).enter(target)) return null;

			continue;
		}

		for (const segment of segments) {
			const script = powerShellScriptOf(segment);

			if (script !== null) {
				// it cannot move the ones after it to another folder
				if (!isPowerShellAllowed(script, powerShellRules(policy, cwd, [...folders], writes))) return null;

				continue;
			}

			const scan = scanAndSplitPipeline(segment);

			if (
				scan.unsafe ||
				scan.segments.length !== 1 ||
				!isReadOnlySegment(segment) ||
				/(?:^|[\s"])\\\\[^\\\s]+\\/.test(segment) ||
				folders.some((folder) => commandReferencesSensitivePath(segment, folder, policy.sensitivePathPatterns))
			) {
				return null;
			}
		}
	}

	return writes.size > 0
		? { action: 'allow', reason: 'PowerShell write inside working directory', writes: [...writes] }
		: { action: 'allow', reason: 'PowerShell that only reads in the working directory' };
}

const ANYTHING: PowerShellRules = {
	enter: () => true,
	isGitReadOnly: isReadOnlySegment,
	isInside: () => true,
	isReadable: () => true,
	isSensitive: () => false,
	isWritable: () => true,
	matchesSensitiveName: () => false
};
/** Git, and commands of cmd itself and of Windows that start no other program. */
const STARTS_NO_PROGRAM: ReadonlySet<string> = new Set(
	'git md mkdir copy xcopy move ren rename del erase rd rmdir title rem vol cls'.split(' ')
);

/**
 * Whether a command needs no program out of the folder it runs in. Such a command can be run without
 * looking there, so that a `git.bat` lying in a project is not taken for git.
 */
export function needsNoLocalProgram(command: string): boolean {
	const line = unwrapSingleCmdWrapper(command);
	const pipelines = /\b(?:powershell|pwsh)\b/i.test(line) ? splitPowerShellLine(line) : null;

	if (pipelines) {
		return pipelines.flat().every((segment) => {
			const script = powerShellScriptOf(segment);

			return script === null ? needsNoLocalProgram(segment) : isPowerShellAllowed(script, ANYTHING);
		});
	}

	const { segments, unsafe } = scanAndSplitPipeline(line, true);

	return (
		!unsafe &&
		segments.every(
			(segment) =>
				changeDirectoryTarget(segment) !== null ||
				isReadOnlySegment(segment) ||
				STARTS_NO_PROGRAM.has((tokenizeCommand(segment)[0] ?? '').toLowerCase())
		)
	);
}

function isReadOnlySegment(segment: string): boolean {
	// Reject scriptblocks inside PowerShell/shell segments conservatively
	if (segment.includes('{') || segment.includes('}')) {
		return false;
	}

	const tokens = tokenizeCommand(segment);

	if (tokens.length === 0) return false;

	// `tools\git.exe` only shares its name with git
	if (/[\\/]/.test(tokens[0]) && !isInstalledProgram(tokens[0])) return false;

	const exe = normalizeExecutableName(tokens[0]);
	const args = tokens.slice(1);

	if (exe === 'git') {
		if (args.length === 1 && args[0] === '--version') return true;

		let subcommand: string | null = null;
		let subIndex = -1;

		for (let i = 0; i < args.length; i++) {
			const arg = args[i];
			const lower = arg.toLowerCase();

			if (
				arg === '-c' ||
				(arg.startsWith('-c') && arg.length > 2) ||
				lower === '--exec-path' ||
				lower.startsWith('--exec-path=') ||
				lower === '--upload-pack' ||
				lower.startsWith('--upload-pack=') ||
				lower === '--config-env' ||
				lower.startsWith('--config-env=') ||
				lower === '--git-dir' ||
				lower.startsWith('--git-dir=') ||
				lower === '--work-tree' ||
				lower.startsWith('--work-tree=') ||
				// git takes shortened names too
				lower.startsWith('--out') ||
				lower === '--ext-diff' ||
				lower === '--textconv' ||
				lower === '--no-index' ||
				lower === '-d' ||
				lower === '--delete' ||
				lower === '-f' ||
				lower === '--force' ||
				arg === '-D'
			) {
				return false;
			}

			// Exact uppercase -C <dir> takes a path argument
			if (arg === '-C') {
				i++;

				continue;
			}

			if (subcommand === null && !arg.startsWith('-')) {
				subcommand = lower;
				subIndex = i;
			}
		}

		if (!subcommand) return false;

		if (subcommand === 'config') {
			const rest = args.slice(subIndex + 1).map((a) => a.toLowerCase());

			return rest.some((a) => a === '--get' || a === '--list' || a === '-l');
		}

		// Prevent ref creation/mutation via positional args on git branch / git tag (SEC-006 / CHAT-002)
		if (subcommand === 'branch' || subcommand === 'tag') {
			const rest = args.slice(subIndex + 1);
			const allowedListFlags = new Set([
				'-a', '--all', '-r', '--remotes', '-l', '--list', '-v', '-vv', '--verbose',
				'--show-current', '--no-color', '--color', '--column', '--no-column',
				'--abbrev', '--merged', '--no-merged', '--contains', '--no-contains',
				'--points-at', '--sort', '--format', '-i', '--ignore-case'
			]);

			for (const a of rest) {
				if (a.startsWith('-')) {
					const flag = a.split('=')[0];

					if (!allowedListFlags.has(flag)) return false;
				} else {
					// Positional branch/tag names can create a ref unless --list/-l is passed
					if (!rest.some((r) => r === '--list' || r === '-l' || r === '--contains' || r === '--merged' || r === '--no-merged' || r === '--points-at')) {
						return false;
					}
				}
			}
		}

		return SAFE_GIT_SUBCOMMANDS.has(subcommand);
	}

	if (exe === 'rg') {
		if (
			args.some((arg) =>
				/^(?:--pre|--pre=.*|--pre-glob|--pre-glob=.*|--hostname-bin|--hostname-bin=.*)$/i.test(arg)
			)
		) {
			return false;
		}
	}

	if (exe === 'fd') {
		if (
			args.some((arg) =>
				/^(?:-[a-zA-Z]*[xX].*|--exec.*)$/.test(arg)
			)
		) {
			return false;
		}
	}

	if (exe === 'sort') {
		if (
			args.some((arg) =>
				/^(?:-[a-z]*o.*|--o.*|\/o.*)$/i.test(arg)
			)
		) {
			return false;
		}
	}

	if (exe === 'xxd') {
		let positionals = 0;

		for (let i = 0; i < args.length; i++) {
			const arg = args[i];

			if (arg === '--') {
				positionals += args.length - i - 1;

				break;
			}

			if (arg.startsWith('-') && arg.length > 1) {
				if (/^-[cglso]$/.test(arg)) i++;

				continue;
			}

			positionals++;
		}

		if (positionals > 1) return false;
	}

	if (exe === 'uniq' && args.filter((arg) => !arg.startsWith('-')).length > 1) return false;

	if (exe === 'dumpbin' && args.some((arg) => /^[-/]out/i.test(arg))) return false;

	if (exe === 'certutil') {
		const first = args[0]?.toLowerCase();

		return first === '-hashfile' || first === '-dump';
	}

	if (exe === 'nvidia-smi') {
		const forbidden = new Set(['-pm', '-pl', '-r', '--gpu-reset', '-lgc', '-lmc']);

		return !args.some((arg) => {
			const key = arg.toLowerCase().split('=')[0];

			return forbidden.has(key);
		});
	}

	if (exe === 'node') {
		if (args.length === 0) return false;

		const first = args[0].toLowerCase();

		if ((first === '--version' || first === '-v') && args.length === 1) return true;

		if (first === '--check') {
			return args.length === 2 && !args[1].startsWith('-');
		}

		return false;
	}

	if (exe === 'python' || exe === 'python3') {
		return args.length === 1 && (args[0] === '--version' || args[0] === '-V');
	}

	if (exe === 'npm') {
		const first = args[0]?.toLowerCase();

		return first === '--version' || first === '-v' || first === 'ls' || first === 'list';
	}

	if (exe === 'find') {
		if (
			args.some((arg) =>
				/^(?:-exec|-execdir|-ok|-okdir|-delete|-fprint|-fprint0|-fprintf|-fls)$/i.test(arg)
			)
		) {
			return false;
		}
	}

	return READ_ONLY_SHELL_COMMANDS.has(exe);
}

function commandReferencesSensitivePath(
	command: string,
	cwd: string | undefined,
	patterns: readonly string[]
): string | null {
	if (patterns.length === 0) return null;

	const tokens = tokenizeCommand(command);

	for (const token of tokens) {
		const matched = matchesSensitivePath(token, cwd, patterns);

		if (matched) return matched;
	}

	return matchesSensitivePath(command, cwd, patterns);
}

function extractShellRulePrefix(unwrappedCommand: string): PermissionRuleSuggestion | undefined {
	const tokens = tokenizeCommand(unwrappedCommand);

	if (tokens.length === 0) return undefined;

	const firstRaw = tokens[0];
	const firstNorm = normalizeExecutableName(firstRaw);

	if (!firstNorm || GENERIC_SHELL_WRAPPERS.has(firstNorm) || GENERIC_SHELL_WRAPPERS.has(firstRaw.toLowerCase())) {
		return undefined;
	}

	let prefix = firstRaw;

	if (
		MULTI_TOKEN_SUGGESTION_PREFIXES.has(firstNorm) &&
		tokens[1] &&
		!tokens[1].startsWith('-')
	) {
		prefix = `${firstRaw} ${tokens[1]}`;
	}

	return {
		kind: 'shell_prefix',
		label: `"${prefix}" commands`,
		value: prefix
	};
}

function matchesAllowedShellPrefix(
	unwrappedCommand: string,
	allowedPrefixes: readonly string[]
): string | null {
	const normCmd = unwrappedCommand.trim().replace(/\s+/g, ' ').toLowerCase();

	for (const rawPrefix of allowedPrefixes) {
		const normPrefix = rawPrefix.trim().replace(/\s+/g, ' ').toLowerCase();

		if (!normPrefix) continue;

		if (normCmd === normPrefix || normCmd.startsWith(`${normPrefix} `)) {
			return rawPrefix.trim();
		}
	}

	return null;
}

export function evaluateShellCommand(
	command: string,
	policy: ToolAutoApprovalPolicy,
	cwd?: string,
	{ chains = false, runPrefixes = [] }: ShellCheckOptions = {}
): ToolPolicyEvaluation {
	const trimmed = command.trim();

	if (!trimmed) {
		return { action: 'ask', reason: 'Empty shell command' };
	}

	const unwrapped = unwrapSingleCmdWrapper(trimmed);
	const powerShell = chains ? evaluatePowerShellLine(trimmed, policy, cwd) : null;

	if (powerShell) return powerShell;

	const denied =
		matchDeniedShellPattern(trimmed, policy.deniedShellPatterns) ??
		matchDeniedShellPattern(unwrapped, policy.deniedShellPatterns);

	if (denied) {
		return {
			action: 'ask',
			detail: trimmed,
			flaggedReason: `Flagged by safety rule: "${denied}"`,
			reason: 'Matched denied shell pattern'
		};
	}

	const sensitive =
		commandReferencesSensitivePath(trimmed, cwd, policy.sensitivePathPatterns) ??
		commandReferencesSensitivePath(unwrapped, cwd, policy.sensitivePathPatterns);

	if (sensitive) {
		return {
			action: 'ask',
			detail: trimmed,
			flaggedReason: `References sensitive path: "${sensitive}"`,
			reason: 'Sensitive path referenced'
		};
	}

	if (chains) return evaluateShellChain(unwrapped, trimmed, policy, cwd, runPrefixes);

	const scan = scanAndSplitPipeline(unwrapped);

	if (scan.unsafe) {
		return {
			action: 'ask',
			detail: trimmed,
			reason: 'Shell command uses chaining, redirection, or substitution'
		};
	}

	const allowedPrefix = matchesAllowedShellPrefix(scan.segments[0], policy.allowedShellPrefixes);

	if (allowedPrefix) {
		// SEC-014: downstream piped segments must each independently pass isReadOnlySegment()
		const downstreamSafe = scan.segments.slice(1).every(isReadOnlySegment);

		if (downstreamSafe) {
			return {
				action: 'allow',
				reason: `Allowed shell prefix: ${allowedPrefix}`
			};
		}

		return {
			action: 'ask',
			detail: trimmed,
			flaggedReason: 'Pipeline includes non-read-only command after "|"',
			reason: 'Downstream pipeline segment requires confirmation'
		};
	}

	if (policy.autoAllowReadOnlyShell && scan.segments.every(isReadOnlySegment)) {
		return {
			action: 'allow',
			reason: 'Read-only shell command'
		};
	}

	const ruleSuggestion = extractShellRulePrefix(unwrapped);

	return {
		action: 'ask',
		detail: trimmed,
		reason: 'Shell command requires confirmation',
		...(ruleSuggestion ? { ruleSuggestion } : {})
	};
}

function parseJsonObject(rawArgs?: string): Record<string, unknown> | null {
	if (!rawArgs?.trim()) return null;

	try {
		const parsed = JSON.parse(rawArgs);

		if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
			return parsed as Record<string, unknown>;
		}
	} catch {
		return null;
	}

	return null;
}

function formatDetailPreview(subTool: string, input: unknown, fallback?: string): string {
	let body = '';

	if (input !== undefined) {
		try {
			body = JSON.stringify(input, null, 2);
		} catch {
			body = String(input);
		}
	} else if (fallback) {
		body = fallback;
	}

	if (body.length > DETAIL_MAX_CHARS) {
		body = `${body.slice(0, DETAIL_MAX_CHARS)}\n…`;
	}

	return body ? `${subTool}\n${body}` : subTool;
}

function matchesAllowedMcpSubTool(
	ruleKey: string,
	allowedRules: readonly string[]
): boolean {
	const target = ruleKey.toLowerCase();

	return allowedRules.some((entry) => entry.trim().toLowerCase() === target);
}

function evaluateMcpExecute(
	serverPrefix: string,
	rawArgs: string | undefined,
	policy: ToolAutoApprovalPolicy
): ToolPolicyEvaluation {
	const parsed = parseJsonObject(rawArgs);
	const subTool = typeof parsed?.name === 'string' ? parsed.name.trim() : '';

	if (!subTool) {
		return {
			action: 'ask',
			...(rawArgs?.trim() ? { detail: rawArgs.trim().slice(0, DETAIL_MAX_CHARS) } : {}),
			reason: `Unparseable ${serverPrefix}_execute arguments`
		};
	}

	const ruleValue = `${serverPrefix}:${subTool}`;
	const detail = formatDetailPreview(subTool, parsed?.input);
	const ruleSuggestion: PermissionRuleSuggestion = {
		kind: 'mcp_subtool',
		label: ruleValue,
		value: ruleValue
	};

	if (matchesAllowedMcpSubTool(ruleValue, policy.allowedMcpSubTools)) {
		return {
			action: 'allow',
			reason: `Allowed MCP sub-tool: ${ruleValue}`
		};
	}

	if (serverPrefix === 'rea') {
		if (SIDE_EFFECT_REA_SUBTOOLS.has(subTool)) {
			return {
				action: 'ask',
				detail,
				flaggedReason: 'Side-effect or live-execution REA action',
				reason: 'Side-effect REA sub-tool requires confirmation',
				ruleSuggestion
			};
		}

		if (policy.autoAllowStaticRea && STATIC_SAFE_REA_SUBTOOLS.has(subTool)) {
			return {
				action: 'allow',
				reason: `Static/read-only REA tool: ${subTool}`
			};
		}

		return {
			action: 'ask',
			detail,
			reason: 'REA sub-tool requires confirmation',
			ruleSuggestion
		};
	}

	if (serverPrefix === 'brave' && policy.autoAllowBraveSearch) {
		return {
			action: 'allow',
			reason: 'Brave Search MCP tool'
		};
	}

	if (serverPrefix === 'tor' && policy.autoAllowTorReadOnly) {
		return {
			action: 'allow',
			reason: 'Tor read-only MCP tool'
		};
	}

	return {
		action: 'ask',
		detail,
		reason: `${serverPrefix} sub-tool requires confirmation`,
		ruleSuggestion
	};
}

export function evaluateToolAutoApproval(params: {
	toolName: string;
	rawArgs?: string;
	cwd?: string;
	policy: ToolAutoApprovalPolicy;
	shell?: ShellCheckOptions;
}): ToolPolicyEvaluation {
	const { cwd, policy, rawArgs, shell, toolName } = params;

	if (!policy.enabled) {
		return { action: 'ask', reason: 'Smart auto-approval disabled' };
	}

	if (toolName === 'exec_shell_command') {
		const args = parseJsonObject(rawArgs);
		const command = typeof args?.command === 'string' ? args.command : '';

		return evaluateShellCommand(command, policy, cwd, shell);
	}

	if (toolName === 'read_file' || toolName === 'file_glob_search' || toolName === 'grep_search') {
		const args = parseJsonObject(rawArgs);
		const targetPath = typeof args?.path === 'string' ? args.path : '';
		const sensitive = matchesSensitivePath(targetPath, cwd, policy.sensitivePathPatterns);

		if (sensitive) {
			return {
				action: 'ask',
				detail: targetPath,
				flaggedReason: `References sensitive path: "${sensitive}"`,
				reason: 'Sensitive path referenced'
			};
		}

		if (policy.autoAllowSafeReads) {
			if (policy.restrictReadsToCwd) {
				if (targetPath && isPathInsideCwd(targetPath, cwd)) {
					return { action: 'allow', reason: 'Read inside working directory' };
				}

				return {
					action: 'ask',
					...(targetPath ? { detail: targetPath } : {}),
					reason: 'Read path is outside working directory'
				};
			}

			return { action: 'allow', reason: 'Safe read-only tool' };
		}

		return {
			action: 'ask',
			...(targetPath ? { detail: targetPath } : {}),
			reason: 'Read auto-approval disabled'
		};
	}

	if (toolName === 'get_info') {
		if (policy.autoAllowSafeReads) {
			return { action: 'allow', reason: 'Safe runtime info query' };
		}

		return { action: 'ask', reason: 'Read auto-approval disabled' };
	}

	if (toolName === 'write_file' || toolName === 'edit_file') {
		const args = parseJsonObject(rawArgs);
		const targetPath = typeof args?.path === 'string' ? args.path : '';
		const sensitive = matchesSensitivePath(targetPath, cwd, policy.sensitivePathPatterns);

		if (sensitive) {
			return {
				action: 'ask',
				detail: targetPath,
				flaggedReason: `References sensitive path: "${sensitive}"`,
				reason: 'Sensitive path referenced'
			};
		}

		if (policy.autoAllowWritesInCwd && targetPath && isPathInsideCwd(targetPath, cwd)) {
			return { action: 'allow', reason: 'Write inside working directory' };
		}

		return {
			action: 'ask',
			...(targetPath ? { detail: targetPath } : {}),
			reason: !cwd ? 'Working directory is not set' : 'File write requires confirmation'
		};
	}

	if (toolName === 'background_task') {
		const args = parseJsonObject(rawArgs);
		const action = typeof args?.action === 'string' ? args.action.trim().toLowerCase() : '';

		if (policy.autoAllowBackgroundTaskRead && (action === 'list' || action === 'output')) {
			return { action: 'allow', reason: `Read-only background_task action: ${action}` };
		}

		return {
			action: 'ask',
			...(action ? { detail: `action: ${action}` } : {}),
			reason: 'Background task action requires confirmation'
		};
	}

	if (toolName === 'rea_search' || toolName === 'rea_describe' || toolName === 'rea_page') {
		if (policy.autoAllowStaticRea) {
			return { action: 'allow', reason: 'REA catalog/pagination helper' };
		}

		return { action: 'ask', reason: 'REA auto-approval disabled' };
	}

	if (toolName === 'brave_search' || toolName === 'brave_describe' || toolName === 'brave_page') {
		if (policy.autoAllowBraveSearch) {
			return { action: 'allow', reason: 'Brave Search catalog/pagination helper' };
		}

		return { action: 'ask', reason: 'Brave Search auto-approval disabled' };
	}

	if (toolName === 'tor_search' || toolName === 'tor_describe' || toolName === 'tor_page') {
		if (policy.autoAllowTorReadOnly) {
			return { action: 'allow', reason: 'Tor catalog/pagination helper' };
		}

		return { action: 'ask', reason: 'Tor auto-approval disabled' };
	}

	if (SKILLS_READ_ONLY_TOOLS.has(toolName)) {
		if (policy.autoAllowSkills) {
			return { action: 'allow', reason: 'Read-only Skills MCP tool' };
		}

		return { action: 'ask', reason: 'Skills auto-approval disabled' };
	}

	if (AGENT_SAFE_READ_TOOLS.has(toolName)) {
		if (policy.autoAllowSafeReads) {
			return { action: 'allow', reason: 'Safe read-only agent store tool' };
		}

		return { action: 'ask', reason: 'Read auto-approval disabled' };
	}

	if (LOCAL_ADAPTER_READ_TOOLS.has(toolName)) {
		const args = parseJsonObject(rawArgs);
		const paths: string[] = [];

		if (typeof args?.path === 'string' && args.path.trim()) {
			paths.push(args.path.trim());
		}

		if (Array.isArray(args?.paths)) {
			for (const entry of args.paths) {
				if (typeof entry === 'string' && entry.trim()) paths.push(entry.trim());
			}
		}

		if (toolName === 'symbol_references' && paths.length === 0) {
			paths.push('.');
		}

		for (const targetPath of paths) {
			const sensitive = matchesSensitivePath(targetPath, cwd, policy.sensitivePathPatterns);

			if (sensitive) {
				return {
					action: 'ask',
					detail: targetPath,
					flaggedReason: `References sensitive path: "${sensitive}"`,
					reason: 'Sensitive path referenced'
				};
			}
		}

		if (policy.autoAllowSafeReads) {
			if (policy.restrictReadsToCwd) {
				if (paths.length === 0 || paths.every((p) => isPathInsideCwd(p, cwd))) {
					return { action: 'allow', reason: 'Safe local read-only adapter tool' };
				}

				return {
					action: 'ask',
					detail: paths.join(', '),
					reason: 'Read path is outside working directory'
				};
			}

			return { action: 'allow', reason: 'Safe local read-only adapter tool' };
		}

		return {
			action: 'ask',
			...(paths.length > 0 ? { detail: paths.join(', ') } : {}),
			reason: 'Read auto-approval disabled'
		};
	}

	if (REMOTE_ADAPTER_READ_TOOLS.has(toolName)) {
		if (policy.autoAllowBraveSearch) {
			return { action: 'allow', reason: 'Read-only remote lookup adapter' };
		}

		return { action: 'ask', reason: 'Remote lookup auto-approval disabled' };
	}

	if (COMPUTER_READ_ONLY_TOOLS.has(toolName)) {
		if (policy.autoAllowComputerReadOnly) {
			return { action: 'allow', reason: 'Read-only Computer Use inspection tool' };
		}

		const shortName = toolName.slice('computer_'.length);

		return {
			action: 'ask',
			detail: formatDetailPreview(shortName, parseJsonObject(rawArgs) ?? undefined, rawArgs),
			reason: 'Computer Use read-only auto-approval disabled'
		};
	}

	if (COMPUTER_INPUT_TOOLS.has(toolName) || COMPUTER_LAUNCH_TOOLS.has(toolName)) {
		const launches = COMPUTER_LAUNCH_TOOLS.has(toolName);
		const shortName = toolName.slice('computer_'.length);
		const ruleValue = `computer:${shortName}`;

		if (policy.autoAllowComputerInput && !launches) {
			return { action: 'allow', reason: 'Computer Use input auto-approval enabled' };
		}

		if (matchesAllowedMcpSubTool(ruleValue, policy.allowedMcpSubTools)) {
			return { action: 'allow', reason: `Allowed MCP sub-tool: ${ruleValue}` };
		}

		return {
			action: 'ask',
			detail: formatDetailPreview(shortName, parseJsonObject(rawArgs) ?? undefined, rawArgs),
			flaggedReason: launches
				? 'Starts an installed application'
				: 'Desktop input action (mouse/keyboard/window control)',
			reason: launches
				? 'Starting an application requires confirmation'
				: 'Computer Use input requires confirmation',
			ruleSuggestion: {
				kind: 'mcp_subtool',
				label: ruleValue,
				value: ruleValue
			}
		};
	}

	if (TOR_BROWSER_READ_ONLY_TOOLS.has(toolName)) {
		const shortName = toolName.slice('tor_browser_'.length);
		const ruleValue = `tor_browser:${shortName}`;

		if (policy.autoAllowTorReadOnly) {
			return { action: 'allow', reason: 'Read-only Tor browser tool' };
		}

		if (matchesAllowedMcpSubTool(ruleValue, policy.allowedMcpSubTools)) {
			return { action: 'allow', reason: `Allowed MCP sub-tool: ${ruleValue}` };
		}

		return {
			action: 'ask',
			detail: formatDetailPreview(shortName, parseJsonObject(rawArgs) ?? undefined, rawArgs),
			reason: 'Tor browser read-only auto-approval disabled',
			ruleSuggestion: {
				kind: 'mcp_subtool',
				label: ruleValue,
				value: ruleValue
			}
		};
	}

	if (TOR_BROWSER_INTERACTIVE_TOOLS.has(toolName)) {
		const shortName = toolName.slice('tor_browser_'.length);
		const ruleValue = `tor_browser:${shortName}`;

		if (policy.autoAllowTorBrowserInteractive) {
			return { action: 'allow', reason: 'Interactive Tor browser auto-approval enabled' };
		}

		if (matchesAllowedMcpSubTool(ruleValue, policy.allowedMcpSubTools)) {
			return { action: 'allow', reason: `Allowed MCP sub-tool: ${ruleValue}` };
		}

		return {
			action: 'ask',
			detail: formatDetailPreview(shortName, parseJsonObject(rawArgs) ?? undefined, rawArgs),
			flaggedReason: 'Interactive Tor browser action',
			reason: 'Interactive Tor browser action requires confirmation',
			ruleSuggestion: {
				kind: 'mcp_subtool',
				label: ruleValue,
				value: ruleValue
			}
		};
	}

	if (toolName.endsWith('_execute') && toolName.length > '_execute'.length) {
		const serverPrefix = toolName.slice(0, -'_execute'.length);

		return evaluateMcpExecute(serverPrefix, rawArgs, policy);
	}

	return { action: 'ask', reason: 'No matching auto-approval rule' };
}
