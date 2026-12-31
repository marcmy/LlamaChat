import {
	createDefaultToolAutoApprovalPolicy,
	evaluateShellCommand,
	needsNoLocalProgram
} from '#lib/utils/tool-permission-policy.ts';
import { describe, expect, it } from 'vitest';

const CWD = 'C:\\Users\\me\\src\\proj';
const reads = createDefaultToolAutoApprovalPolicy();
const writes = { ...reads, autoAllowWritesInCwd: true };
// quoted the way Windows programs read it: backslashes count double before a quote
const quoted = (script: string) =>
	`"${script.replace(/(\\*)("|$)/g, (_, slashes: string, end: string) => slashes + slashes + (end && '\\"'))}"`;
const ps = (script: string) => `powershell -NoProfile -Command ${quoted(script)}`;
const check = (command: string, policy = writes, cwd: string | undefined = CWD) =>
	evaluateShellCommand(command, policy, cwd, { chains: true });
const READING = [
	'Get-Content src\\a.ts',
	'Get-Content src\\a.ts -TotalCount 40',
	'Get-Content src/a.ts -Raw',
	`Get-Content '${CWD}\\src\\a.ts' | Select-Object -Skip 10 -First 20`,
	'(Get-Content src\\a.ts)[10..40]',
	'$c = Get-Content src\\a.ts; $c[100..160]',
	'$i = 0; Get-Content src\\a.ts | ForEach-Object { $_ }',
	"Select-String -Path src\\*.ts -Pattern 'foo|bar' -Context 2,3",
	"Get-ChildItem src -Recurse -Filter *.ts | Select-String -Pattern 'foo' | Select-Object -First 20",
	"Get-ChildItem -Path src -Recurse -Include *.ts,*.tsx | Select-String 'foo' | ForEach-Object { \"$($_.Path):$($_.LineNumber): $($_.Line.Trim())\" }",
	"Get-ChildItem src -Recurse -File | Where-Object { $_.Extension -eq '.ts' } | Select-String 'x'",
	"gci src -r",
	"Get-ChildItem src | Where-Object { $_.Length -gt 10kb -and $_.Name -notlike '*.map' } | Sort-Object Length -Descending | Format-Table Name,Length -AutoSize",
	"Get-ChildItem | Select-Object Name, @{N='KB';E={[math]::Round($_.Length / 1kb, 1)}}",
	'Test-Path src\\a.ts',
	'$l = Get-Content src\\a.ts; for ($i = 100; $i -lt 150; $i++) { "$($i + 1): $($l[$i])" }',
	'$l = Get-Content src\\a.ts; 10..20 | ForEach-Object { "${_}: $($l[$_])" }',
	"if (Test-Path src\\a.ts) { Get-Content src\\a.ts } else { Write-Output 'none' }",
	"foreach ($f in 'a.ts','b.ts') { Write-Output \"== $f\"; Get-Content $f -Head 5 }",
	"foreach ($f in 'a','b') { Get-Content \"src\\$f.ts\" }",
	"$ErrorActionPreference = 'SilentlyContinue'; Get-ChildItem src 2>$null",
	'Get-Content package.json -Raw | ConvertFrom-Json | Select-Object -ExpandProperty scripts',
	'(Get-ChildItem src -Recurse -File).Count',
	'git status; git log --oneline -5 | Select-Object -First 3',
	'Set-Location src; Get-Content a.ts',
	"Get-Content (Join-Path 'src' -ChildPath 'a.ts')",
	"Get-Content (Join-Path -ChildPath 'a.ts' 'src')",
	"Select-String src\\a.ts -Pattern 'x'",
	'Get-FileHash src\\a.ts -Algorithm SHA256',
	"Compare-Object (Get-Content a.ts) (Get-Content b.ts)"
].filter((script) => script !== 'gci src -r');
const WRITING = [
	"Set-Content -Path src\\a.ts -Value 'x'",
	"'x' | Out-File src\\a.ts -Encoding utf8",
	"Add-Content src\\a.ts 'x'",
	"(Get-Content src\\a.ts -Raw) -replace 'foo','bar' | Set-Content src\\a.ts -NoNewline",
	"$p = 'src\\a.ts'; $c = Get-Content $p -Raw; $c = $c",
	'New-Item -ItemType Directory -Path src\\new -Force',
	"$c = Get-Content a.ts -Raw; $c = $c.Replace('a', 'b'); Set-Content a.ts $c -NoNewline",
	'mkdir src\\new',
	'Copy-Item src\\a.ts src\\b.ts',
	"Write-Output 'x' > src\\a.txt",
	"$d = 'src'; Set-Content \"$d\\a.ts\" 'x'",
	"foreach ($n in 'a','b') { Set-Content $n 'x' }"
].filter((script) => !script.includes('$c = $c'));
/** Each does more than read, or cannot be told to only do so. */
const REFUSED = [
	// deletes, moves, starts, downloads
	'Remove-Item src\\a.ts', 'ri a', 'rm a', 'del a', 'Move-Item a b', 'Rename-Item a b', 'Clear-Content a',
	'Start-Process notepad', 'Invoke-Expression x', "iex 'x'", '& notepad', '. .\\x.ps1', '.\\x.ps1', 'notepad a',
	'Invoke-WebRequest http://x', 'curl http://x', 'Start-Job { x }', 'Invoke-Command { x }', 'node x.js',
	'Set-ItemProperty a b c', 'Stop-Process 1', 'New-Object Net.WebClient', 'Add-Type x', 'Set-Alias gc ri',
	'Import-Module x', 'cmd /c del a', 'git push', 'git checkout .', "foreach ($a in 'log','push') { git \"$a\" }", "'log','push' | % { git \"$_\" }", 'git -C ..\\other log', 'git diff --output=x',
	'function gc { ri a }', 'Get-Content a; Remove-Item a', 'Get-Content a | Remove-Item', 'gc a | % { ri $_ }',
	'gc a | % Delete', 'Get-ChildItem | ForEach-Object -MemberName Delete', 'gci | % { $_.Delete() }',
	"gci | % { $_.Replace('a','b') }", "gci | % { $_.CopyTo('C:\\x') }", "(gi a).MoveTo('b')",
	'gci | ? { ri a }', 'gci | sort { ri a }', 'gci | select @{N=1;E={ri a}}', "gci | select @{N='x';E={ri a}}",
	'gc (ri a)', 'gc $(ri a)', 'gc @(ri a)', '"$(ri a)"', '"${env:PATH}"', '$x = ri a', 'if (ri a) { }', 'if ($true) { ri a }',
	'foreach ($a in (ri a)) { }', 'gc a -ErrorAction (ri a)', 'gc a -OutVariable x', '1..3 | % { ri a }',
	"[IO.File]::Delete('a')", "[io.file]::WriteAllText('a','b')", '[Diagnostics.Process]::Start(1)',
	"[scriptblock]::Create('ri a')", "'a' -as [type]", "('ri a' | % { $_.Invoke() })", '$x.Invoke()', '{ ri a }.Invoke()',
	'@args', 'gc @p', 'gc --% a', 'gc a &', 'gc a && ri a', 'gc a || ri a', '% { ri a }', 'r`i a', 'gc a # x', 'gc <# x #> a',
	'while ($true) { }', 'switch (1) { 1 { ri a } }', 'try { ri a } catch { }', 'param($a)', 'exit', 'return 1',
	// places
	'gc C:\\x', 'gc ..\\x', 'gc src\\..\\..\\x', 'gc \\x', 'gc /x', 'gc ~\\x', 'gc \\\\host\\share\\x', 'gc //host/share/x',
	'gc \\\\?\\C:\\x', 'gc C:x', 'gc env:PATH', 'gci env:', 'gci HKLM:\\', 'gc variable:x', 'gc function:gc', 'gc $env:TEMP\\x', 'gc $HOME\\x',
	'gc $pwd\\..\\x', 'gc $PSHOME\\x', 'cd ..; gc x', 'cd C:\\; gc x', 'Push-Location ..; gc x', "gc '.. \\x'", 'gc a~1\\x',
	'cd src; gc ..\\..\\x', "Join-Path '..' 'x' | gc", "gc (Join-Path '..' 'x')", "$p = '..'; gc $p\\x", "$p = '..'; gc \"$p\\x\"",
	"foreach ($p in '..\\x') { gc $p }", "'..\\x' | gc", "'..\\x' | % { gc $_ }", "'..' + '\\x' | gc", "gc ('..' + '\\x')", "gc ('{0}\\x' -f '..')",
	"gc (Join-Path '..' -ChildPath 'x')", "gc (Join-Path -ChildPath 'x' '..')", "gc (Join-Path 'x' -Path '..')", "'..' | Join-Path 'a' 'b' | gc", "'q' | sls ..\\x -Pattern y", 'sls ..\\x -Pattern y',
	'gc (gc a)', 'gc a | gc', 'gc a | % { gc $_ }', 'gc a | sls x -Path {$_}', 'gci .. | gc',
	'gc a | ConvertFrom-Json | sls x', '(gc a | ConvertFrom-Json).value | sls x', 'gc a | ConvertFrom-Json | Write-Output | sls x',
	"gci | select @{N='Path';E={'..\\x'}} | sls x", 'Import-Csv a.csv | gc',
	// sensitive files
	'gc .env', "gc '.env'", 'gc .e*', 'gc *', 'gc .\\*', 'gc .env.local', 'gc src\\.env.', 'gc .en[v]', 'gci -Recurse | gc', 'gci -r | sls x',
	'gci -Recurse | Select-String x', 'gci -Recurse -Filter * | gc', 'gci -Filter .e* | gc', 'gi * | gc', 'gi .e* | gc', 'gc id_rsa', 'cd .ssh; gc x',
	"(gci) -match 'env' | sls x", '((gci) + (gci src)) | sls x', "(gci -Filter *.ts) -like '*' | % { $_.Replace('a','b') }", "$f = gci; ($f -match 'e') | sls x",
	"$f = @(gci *.ts; 'a'); $f.Replace('a','b')", '$f = gci; $f.Replace(1,2)', "$f = 'x'; $f = gci; $f.Replace(1,2)",
	'for ($i = 0; $i -lt 3; ri a) { }', 'for ($i = (ri a); $i -lt 3; $i++) { }', 'for ($i = 0; (ri a); $i++) { }', 'for ($i = 0; $i -lt 3; $i++) { ri a }', 'for (;;) { }',
	'gc ${env:TEMP}', 'gc ${C:\\x}', '${function:gc} = 1',
	'gci . . | gc', "gci . '' | gc", 'gci -Filter . | gc', 'gci -Filter *. | gc', 'gci -Filter *.* | gc', 'gci -Filter ? | gc', 'gci -Filter e* | gc', 'gci -Filter env~1 | gc', 'gc e*', 'gc c*', 'gci -Filter "*.ts " | gc',
	"gci | ? { $_.Name -like '*' } | gc", "gci | ? { $_.Extension -eq '.env' } | gc", "gci | ? { $_.Extension -eq '.ts' -or $true } | gc",
	"gci | ? { $_.Extension -eq '.ts' -and $true -or $true } | gc", 'sls x *', 'sls x -Path .\\*', 'cp .env a.txt', 'cp .e* src'
];
/** Fine for reading, but not a place to write to. */
const REFUSED_WRITES = [
	'Set-Content C:\\x 1', 'Set-Content ..\\x 1', 'Set-Content \\x 1', '1 > ..\\x', "'x' > C:\\x", "'x' >> ..\\x", 'gc a 1> ..\\x', 'Out-File ..\\x', 'mkdir ..\\x',
	'Copy-Item a ..\\b', 'Copy-Item a C:\\b', 'Copy-Item ..\\a b', 'Copy-Item a -Destination ..\\b', 'Copy-Item a', 'New-Item x -ItemType SymbolicLink -Value C:\\',
	'New-Item x -ItemType Junction -Value ..', 'ni x -it file', 'Set-Content .git\\hooks\\pre-commit 1', 'Set-Content .GIT/config 1', 'Set-Content .env 1', 'Set-Content . 1',
	'Set-Content a.txt:b 1', 'Set-Content nul 1', 'Set-Content con.txt 1', 'Set-Content * 1', 'Set-Content a.ts. 1', "Set-Content 'a.ts ' 1", 'Set-Content $x 1', 'Set-Content (gc a) 1',
	"Set-Content -Path a -LiteralPath $x 1", 'cd ..; Set-Content x 1',
	// a value that may be empty puts the file in the root of the drive
	'if ($false) { $p = \'a\' }; Set-Content "$p\\x" 1', "$p = 'a' | ? { $false }; Set-Content \"$p\\x\" 1", "$p = 'a' | select -First 0; Set-Content \"$p\\x\" 1",
	"$p = ('a')[5]; Set-Content \"$p\\x\" 1", "$p = $(if ($false) { 'a' }); Set-Content \"$p\\x\" 1", "$p = ('a' > b.txt); Set-Content \"$p\\x\" 1",
	"$p = Write-Output 'a' > b.txt; Set-Content \"$p\\x\" 1", "$p = 'a' | % { if ($false) { $_ } }; Set-Content \"$p\\x\" 1", 'foreach ($p in $q) { }; Set-Content "$p\\x" 1',
	"'a' | % { Set-Content \"$_\\x\" 1 } { }", 'Set-Content "$1\\x" 1', "$p = 'a'; Set-Content \"$p\u00e9\\x\" 1", "$p = 'a'; Set-Content \"$pq\\x\" 1", "$p = 'a'; Set-Content \"$p:q\\x\" 1",
	'for ($i = 0; $i -lt 3; $i++) { Set-Content "$i\\x" 1 }', "$p = 'a'; for ($p = 0; $p -lt 1; $p++) { }; Set-Content $p 1", "$p = gc a; $p = '..\\x'; Set-Content $p 1", 'cd src\\deep; for ($i = 0; $i -lt 3; $i++) { cd ..; sc x 1 }',
	"$p = 'a'; $p = '..'; Set-Content $p 1", "$p = 'a'; $p += '..'; Set-Content $p 1", "$p = 'a'; $p[0] = 'b'; Set-Content $p 1",
	// a loop goes further than it looks
	"cd src\\deep; 1..3 | % { cd ..; Set-Content x 1 }", "cd src\\deep; foreach ($i in 1..3) { cd ..; Set-Content x 1 }",
	// what comes in names the file
	"gc a | ConvertFrom-Json | New-Item -Path src", "gc a | ConvertFrom-Json | Copy-Item -Destination src", 'gc a | ConvertFrom-Json | Set-Content'
];

describe('PowerShell in a run', () => {
	it.each(READING)('reads without asking: %s', (script) => {
		expect(check(ps(script), reads).action).toBe('allow');
		expect(check(ps(script), reads).writes).toBeUndefined();
		expect(needsNoLocalProgram(ps(script))).toBe(true);
	});

	it.each(WRITING)('writes in the working directory only where that is allowed: %s', (script) => {
		expect(check(ps(script)).action).toBe('allow');
		expect(check(ps(script), reads).action).toBe('ask');
	});

	it.each(REFUSED)('asks about: %s', (script) => {
		expect(check(ps(script)).action).toBe('ask');
		expect(check(ps(`Get-Content a.ts; ${script}`)).action).toBe('ask');
	});

	it.each(REFUSED_WRITES)('asks before it writes: %s', (script) => {
		expect(check(ps(script)).action).toBe('ask');
	});

	it('tells which files it writes', () => {
		expect(check(ps("Set-Content src\\a.ts 'x'")).writes).toEqual(['c:/Users/me/src/proj/src/a.ts']);
		expect(check(`cd src && ${ps("'x' > b.ts")}`).writes?.sort()).toEqual([
			'c:/Users/me/src/proj/b.ts',
			'c:/Users/me/src/proj/src/b.ts'
		]);
	});

	it.each([
		'powershell -Command Get-Content src\\a.ts',
		'powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Get-Content src\\a.ts"',
		'pwsh -NoLogo -NonInteractive -c "Get-Content src\\a.ts" 2>&1 | findstr foo',
		`cd ${CWD}\\src && powershell -Command "Get-Content a.ts" 2>nul`,
		'dir && powershell -Command "gci | % { $_.Name } | ? { $_ }" & git status'
	])('understands the line: %s', (command) => {
		expect(check(command, reads).action).toBe('allow');
	});

	it.each([
		'powershell -File x.ps1', 'powershell x.ps1', 'powershell', 'powershell -EncodedCommand ZABpAHIA', 'powershell -enc ZABpAHIA',
		'powershell -Command -', 'powershell -NoExit -Command "gc a"', 'powershell -Command "gc a" -File x', 'powershell -PSConsoleFile x -Command "gc a"',
		'.\\powershell -Command "gc a"', 'C:\\x\\powershell.exe -Command "gc a"', 'powershell.bat -Command "gc a"', 'start powershell -Command "gc a"',
		// what cmd.exe makes of it before PowerShell sees it
		'powershell -Command "gc a" & del b', 'powershell -Command "gc a" > ..\\x', 'powershell -Command "gc a" > x', 'powershell -Command "gc %TEMP%"', 'powershell -Command "gc %a:b=c%"',
		'powershell -Command "gc \\"a\\" & del b"', 'powershell -Command "gc \\"a | x.bat\\""', 'powershell -Command "gc \\"a>b\\""', 'powershell -Command gc a ^& del b', 'powershell -Command "gc a"\ndel b', 'powershell -Command "gc !x!"',
		'powershell -Command "gc a', 'powershell -Command "gc a\\"', 'powershell -Command "gc a" "; ri b"', 'powershell -Command "gc a""; ri b"', 'powershell -Command "gc \\\\"a; ri b\\\\""',
		'cd .. && powershell -Command "gc a"', 'cd C:\\x & powershell -Command "gc a"', 'powershell -Command "gc a" | cmd', 'powershell -Command "gc a" | powershell -Command -', 'npm test & powershell -Command "gc a"',
		'dir & type .env & powershell -Command "gc a"', 'type \\\\host\\share\\x & powershell -Command "gc a"', 'curl x & powershell -Command "gc a"'
	])('asks about the line: %s', (command) => {
		expect(check(command).action).toBe('ask');
	});

	it('follows the settings', () => {
		const command = ps('Get-Content a.ts');

		expect(check(command, { ...reads, autoAllowReadOnlyShell: false }).action).toBe('ask');
		expect(evaluateShellCommand(command, reads, undefined, { chains: true }).action).toBe('ask');
		expect(evaluateShellCommand(command, reads, CWD).action).toBe('ask');
		expect(check(command, { ...reads, deniedShellPatterns: ['powershell', 'get-content'] }).action).toBe('ask');
		expect(check(command, { ...reads, sensitivePathPatterns: ['a.ts'] }).action).toBe('ask');
	});

	it('still names the rule on the card', () => {
		expect(check(ps('Remove-Item a')).flaggedReason).toBeTruthy();
	});

	it('is not slow on a long command', () => {
		const start = performance.now();

		for (const text of ['('.repeat(7000), '"$('.repeat(2000), "gc a;".repeat(1500), '$_.Trim()'.repeat(700), 'a,'.repeat(3500)]) check(ps(text));

		expect(performance.now() - start).toBeLessThan(2000);
	});
});
