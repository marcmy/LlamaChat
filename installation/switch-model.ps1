param(
    [string]$Model,
    [ValidateSet('thinking','non_thinking')]
    [string]$Preset,
    [switch]$PresetOnly,
    [switch]$Link,
    [switch]$Launch
)

$ErrorActionPreference = 'Stop'
$activeRoot  = "$PSScriptRoot\models"
$libraryRoot = if ($env:LLAMACHAT_MODEL_LIBRARY) { $env:LLAMACHAT_MODEL_LIBRARY } else { Join-Path $PSScriptRoot 'model-library' }
$startScript = "$PSScriptRoot\start-qwen4.ps1"

New-Item -ItemType Directory -Force -Path $activeRoot, $libraryRoot | Out-Null

# Per-model ideal overrides (merged on top of shared 128K / q8_0-q4_0 / MTP2 / -bs / CPU vision / MCP defaults)
$modelProfiles = @{
    'SC117-UD-Q4_K_M' = @{
        ctx = '131072'; batch = '2048'; ubatch = '1024'; threads = '8'; threads_batch = '12'
        ctk = 'q8_0'; ctv = 'q4_0'; moe_cache_cpu_share = '0.95'
        load_mode = 'auto'; fit_target = '768'; cache_ram = '2048'
        spec_type = 'draft-mtp'; spec_draft_n_max = '2'; spec_draft_p_min = '0.00'; spec_draft_n_ubatch = '128'
        ctkd = 'q8_0'; ctvd = 'q4_0'
        temp = '1.0'; top_p = '0.95'; top_k = '20'; min_p = '0.0'; presence_penalty = '0.0'; repeat_penalty = '1.0'
    }
    'Unbound-v2.0-Q4_K_M-Paired' = @{
        ctx = '131072'; batch = '2048'; ubatch = '1024'; threads = '8'; threads_batch = '12'
        ctk = 'q8_0'; ctv = 'q4_0'; moe_cache_cpu_share = '0.95'
        load_mode = 'auto'; fit_target = '768'; cache_ram = '2048'
        spec_type = 'draft-mtp'; spec_draft_n_max = '2'; spec_draft_p_min = '0.00'; spec_draft_n_ubatch = '128'
        ctkd = 'q8_0'; ctvd = 'q4_0'
        temp = '1.0'; top_p = '0.95'; top_k = '20'; min_p = '0.0'; presence_penalty = '0.0'; repeat_penalty = '1.0'
    }
}

function Test-ReparsePoint($path) {
    if (-not (Test-Path -LiteralPath $path)) { return $false }
    $item = Get-Item -LiteralPath $path -Force
    return (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
}

function Remove-JunctionSafe($path) {
    if (-not (Test-Path -LiteralPath $path)) { return }
    if (Test-ReparsePoint $path) {
        Write-Host "Removing link $path ..." -ForegroundColor Yellow
        & "$env:SystemRoot\System32\cmd.exe" /c rmdir "$path"
        if ($LASTEXITCODE -ne 0) { throw "Failed to remove junction at $path (exit $LASTEXITCODE)." }
    } else {
        throw "Refusing to remove non-link directory with Remove-JunctionSafe: $path"
    }
}

function Get-ModelDirs($root) {
    Get-ChildItem -Path $root -Directory -ErrorAction SilentlyContinue | ForEach-Object {
        $isLink = Test-ReparsePoint $_.FullName
        $ggufs = Get-ChildItem -Path $_.FullName -Filter '*.gguf' -File -ErrorAction SilentlyContinue |
                 Where-Object { $_.Name -notlike 'mmproj*' }
        if ($ggufs.Count -gt 0) {
            $entry = ($ggufs | Where-Object { $_.Name -match '-00001-of-\d+\.gguf$' } | Select-Object -First 1)
            if (-not $entry) { $entry = $ggufs | Sort-Object Name | Select-Object -First 1 }
            $mm = Get-ChildItem -Path $_.FullName -Filter 'mmproj*.gguf' -File -ErrorAction SilentlyContinue |
                  Sort-Object { if ($_.Name -match 'BF16') { 0 } else { 1 } } | Select-Object -First 1
            $bytes = (Get-ChildItem -Path $_.FullName -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
            [PSCustomObject]@{
                Name   = $_.Name; Path = $_.FullName; Entry = $entry.Name
                Mmproj = if ($mm) { $mm.Name } else { $null }; Files = $ggufs.Count
                SizeGB = [math]::Round($bytes / 1GB, 2); Bytes = $bytes; IsLink = $isLink
            }
        }
    } | Sort-Object Name
}

function Move-ModelDir($src, $dst) {
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Write-Host "Moving $(Split-Path $src -Leaf) -> $dst ..." -ForegroundColor Cyan
    & robocopy.exe $src $dst /E /MOVE /J /R:2 /W:2 /NJH /NJS /NDL
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed with exit code $LASTEXITCODE while moving $src -> $dst" }
    if (Test-Path $src) { Remove-Item -Path $src -Recurse -Force -ErrorAction SilentlyContinue }
}

function New-ModelJunction($linkPath, $targetPath) {
    if (Test-Path -LiteralPath $linkPath) {
        if (Test-ReparsePoint $linkPath) { Remove-JunctionSafe $linkPath }
        else { throw "Destination already exists and is not a link: $linkPath" }
    }
    Write-Host "Linking $linkPath -> $targetPath (NTFS Junction) ..." -ForegroundColor Cyan
    & "$env:SystemRoot\System32\cmd.exe" /c mklink /J "$linkPath" "$targetPath" | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-ReparsePoint $linkPath)) {
        throw "Failed to create NTFS junction at $linkPath -> $targetPath."
    }
}

function Apply-ModelConfig($modelDir, $chosen, $startScriptPath, $presetName) {
    $modelPath  = Join-Path $modelDir $chosen.Entry
    $mmprojPath = if ($chosen.Mmproj) { Join-Path $modelDir $chosen.Mmproj } else { $null }
    if (-not $mmprojPath) {
        $fallback = Get-ChildItem -Path $activeRoot -Filter 'mmproj*.gguf' -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($fallback) { $mmprojPath = $fallback.FullName }
    }

    $cfgPath = Join-Path $modelDir 'model.json'
    $profile = $modelProfiles[$chosen.Name]
    if (-not $profile) {
        $profile = @{
            ctx = '131072'; batch = '2048'; ubatch = '1024'; threads = '8'; threads_batch = '12'
            ctk = 'q8_0'; ctv = 'q4_0'; moe_cache_cpu_share = '0.95'
            load_mode = 'auto'; fit_target = '768'; cache_ram = '2048'
            spec_type = 'draft-mtp'; spec_draft_n_max = '2'; spec_draft_p_min = '0.00'; spec_draft_n_ubatch = '128'
            ctkd = 'q8_0'; ctvd = 'q4_0'
            temp = '1.0'; top_p = '0.95'; top_k = '20'; min_p = '0.0'; presence_penalty = '0.0'; repeat_penalty = '1.0'
        }
    }

    $loaded = $null
    if (Test-Path $cfgPath) {
        $loaded = Get-Content -Path $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
        foreach ($k in @('ctx','batch','ubatch','threads','threads_batch','ctk','ctv','moe_cache_cpu_share','load_mode','fit_target','cache_ram','spec_type','spec_draft_n_max','spec_draft_p_min','spec_draft_n_ubatch','ctkd','ctvd','temp','top_p','top_k','min_p','presence_penalty','repeat_penalty')) {
            if ($null -ne $loaded.$k -and "$($loaded.$k)" -ne '') { $profile[$k] = "$($loaded.$k)" }
        }
    }

    $activePreset = if ($presetName) { $presetName } elseif ($loaded -and $loaded.default_preset) { "$($loaded.default_preset)" } else { 'thinking' }
    if ($loaded -and $loaded.presets -and $loaded.presets.$activePreset) {
        $pObj = $loaded.presets.$activePreset
        foreach ($k in @('temp','top_p','top_k','min_p','presence_penalty','repeat_penalty')) {
            if ($null -ne $pObj.$k -and "$($pObj.$k)" -ne '') { $profile[$k] = "$($pObj.$k)" }
        }
    } elseif ($activePreset -eq 'non_thinking') {
        $profile['temp'] = '0.7'; $profile['top_p'] = '0.80'; $profile['top_k'] = '20'
        $profile['min_p'] = '0.0'; $profile['presence_penalty'] = '1.5'; $profile['repeat_penalty'] = '1.0'
    }

    if (-not $loaded) {
        $obj = [ordered]@{ alias = $chosen.Name; entry = $chosen.Entry; mmproj = $chosen.Mmproj; default_preset = $activePreset }
        foreach ($k in $profile.Keys) { $obj[$k] = $profile[$k] }
        $obj | ConvertTo-Json -Depth 4 | Set-Content -Path $cfgPath -Encoding UTF8
    }

    $content = Get-Content -Path $startScriptPath -Raw -Encoding UTF8
    $content = [regex]::Replace($content, '(?m)^\$model\s*=\s*"[^"]*"',  "`$model  = `"$modelPath`"")
    $content = [regex]::Replace($content, '(?m)^\$alias\s*=\s*"[^"]*"',  "`$alias  = `"$($chosen.Name)`"")
    if ($mmprojPath) { $content = [regex]::Replace($content, '(?m)^\$mmproj\s*=\s*"[^"]*"', "`$mmproj = `"$mmprojPath`"") }
    $replacements = @{
        '"-c",\s*"[^"]*"'                    = "`"-c`", `"$($profile.ctx)`""
        '"-b",\s*"[^"]*"'                    = "`"-b`", `"$($profile.batch)`""
        '"-ub",\s*"[^"]*"'                   = "`"-ub`", `"$($profile.ubatch)`""
        '"-t",\s*"[^"]*"'                    = "`"-t`", `"$($profile.threads)`""
        '"-tb",\s*"[^"]*"'                   = "`"-tb`", `"$($profile.threads_batch)`""
        '"-ctk",\s*"[^"]*"'                  = "`"-ctk`", `"$($profile.ctk)`""
        '"-ctv",\s*"[^"]*"'                  = "`"-ctv`", `"$($profile.ctv)`""
        '"--moe-cache-cpu-share",\s*"[^"]*"' = "`"--moe-cache-cpu-share`", `"$($profile.moe_cache_cpu_share)`""
        '"-lm",\s*"[^"]*"'                   = "`"-lm`", `"$($profile.load_mode)`""
        '"-fitt",\s*"[^"]*"'                 = "`"-fitt`", `"$($profile.fit_target)`""
        '"--cache-ram",\s*"[^"]*"'           = "`"--cache-ram`", `"$($profile.cache_ram)`""
        '"--spec-type",\s*"[^"]*"'           = "`"--spec-type`", `"$($profile.spec_type)`""
        '"--spec-draft-n-max",\s*"[^"]*"'    = "`"--spec-draft-n-max`", `"$($profile.spec_draft_n_max)`""
        '"--spec-draft-p-min",\s*"[^"]*"'    = "`"--spec-draft-p-min`", `"$($profile.spec_draft_p_min)`""
        '"--spec-draft-n-ubatch",\s*"[^"]*"' = "`"--spec-draft-n-ubatch`", `"$($profile.spec_draft_n_ubatch)`""
        '"-ctkd",\s*"[^"]*"'                 = "`"-ctkd`", `"$($profile.ctkd)`""
        '"-ctvd",\s*"[^"]*"'                 = "`"-ctvd`", `"$($profile.ctvd)`""
        '"--temp",\s*"[^"]*"'                = "`"--temp`", `"$($profile.temp)`""
        '"--top-p",\s*"[^"]*"'               = "`"--top-p`", `"$($profile.top_p)`""
        '"--top-k",\s*"[^"]*"'               = "`"--top-k`", `"$($profile.top_k)`""
        '"--min-p",\s*"[^"]*"'               = "`"--min-p`", `"$($profile.min_p)`""
        '"--presence-penalty",\s*"[^"]*"'    = "`"--presence-penalty`", `"$($profile.presence_penalty)`""
        '"--repeat-penalty",\s*"[^"]*"'      = "`"--repeat-penalty`", `"$($profile.repeat_penalty)`""
    }
    foreach ($pat in $replacements.Keys) { $content = [regex]::Replace($content, $pat, $replacements[$pat]) }
    Set-Content -Path $startScriptPath -Value $content -Encoding UTF8 -NoNewline
    return $activePreset
}

$activeList  = @(Get-ModelDirs $activeRoot)
$libraryList = @(Get-ModelDirs $libraryRoot)

$configuredAlias = $null
if (Test-Path $startScript) {
    $scRaw = Get-Content -Path $startScript -Raw -Encoding UTF8
    if ($scRaw -match '(?m)^\$alias\s*=\s*"([^"]*)"') { $configuredAlias = $Matches[1] }
}

if ($PresetOnly) {
    if ($activeList.Count -eq 0) { throw "No active model found in $activeRoot for -PresetOnly." }
    $current = if ($configuredAlias) {
        $activeList | Where-Object { $_.Name -ieq $configuredAlias } | Select-Object -First 1
    } else { $null }
    if (-not $current) { $current = $activeList[0] }
    $targetPreset = if ($Preset) { $Preset } else { 'thinking' }
    $cfgPath = Join-Path $current.Path 'model.json'
    if (-not (Test-Path $cfgPath)) { throw "model.json not found for active model at $cfgPath." }
    $loaded = Get-Content -Path $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if (-not $loaded.presets -or -not $loaded.presets.$targetPreset) {
        throw "Preset '$targetPreset' not found in $cfgPath."
    }
    $appliedPreset = Apply-ModelConfig -modelDir $current.Path -chosen $current -startScriptPath $startScript -presetName $targetPreset
    Write-Host ""
    Write-Host "Updated preset for active model ($($current.Name)) -> $appliedPreset (no folder swap)" -ForegroundColor Green
    if ($Launch) {
        $running = Get-Process llama-server -ErrorAction SilentlyContinue
        if ($running) { $running | Stop-Process -Force; Start-Sleep -Seconds 1 }
        Start-Process powershell.exe -ArgumentList '-NoExit','-NoProfile','-ExecutionPolicy','Bypass','-File',$startScript
    }
    exit 0
}

$localCandidates = @($activeList | Where-Object { -not $_.IsLink } | ForEach-Object {
    $_ | Add-Member -NotePropertyName Source -NotePropertyValue 'local' -PassThru -Force
})
$libraryCandidates = @($libraryList | ForEach-Object {
    $_ | Add-Member -NotePropertyName Source -NotePropertyValue 'library' -PassThru -Force
})
$allCandidates = @($localCandidates + $libraryCandidates)

Write-Host ""
Write-Host "=== On NVMe $PSScriptRoot\models ===" -ForegroundColor Green
if ($activeList.Count -eq 0) { Write-Host "  (none installed)" -ForegroundColor Yellow }
else {
    foreach ($a in $activeList) {
        $modeTag = if ($a.IsLink) { 'junction' } else { 'local' }
        $activeMark = if ($configuredAlias -and $a.Name -ieq $configuredAlias) { ' [ACTIVE]' } else { '' }
        Write-Host ("  * {0}  ({1} GB, {2} shard(s), mmproj={3}, {4}){5}" -f $a.Name, $a.SizeGB, $a.Files, ($(if ($a.Mmproj) { $a.Mmproj } else { 'none' })), $modeTag, $activeMark)
    }
}

Write-Host ""
Write-Host "=== Selectable Models (Local C: + model library $libraryRoot) ===" -ForegroundColor Cyan
if ($allCandidates.Count -eq 0) { Write-Host "  (no models found in $activeRoot or $libraryRoot)" -ForegroundColor Yellow; exit 0 }
for ($i = 0; $i -lt $allCandidates.Count; $i++) {
    $m = $allCandidates[$i]
    $locTag = if ($m.Source -eq 'local') { 'local install' } else { $libraryRoot }
    $activeMark = if ($configuredAlias -and $m.Name -ieq $configuredAlias) { ' [ACTIVE]' } else { '' }
    Write-Host ("  [{0}] {1}  ({2} GB, {3} shard(s), mmproj={4}, {5}){6}" -f ($i + 1), $m.Name, $m.SizeGB, $m.Files, ($(if ($m.Mmproj) { $m.Mmproj } else { 'none' })), $locTag, $activeMark)
}

$chosen = $null
if ($Model) {
    $chosen = $allCandidates | Where-Object { $_.Name -ieq $Model } | Select-Object -First 1
    if (-not $chosen) { throw "Model '$Model' not found in $activeRoot or $libraryRoot." }
} else {
    Write-Host ""
    $pick = Read-Host "Enter number to activate (or Q to cancel)"
    if ($pick -match '^[qQ]$' -or [string]::IsNullOrWhiteSpace($pick)) { Write-Host "Cancelled."; exit 0 }
    $idx = 0
    if (-not [int]::TryParse($pick, [ref]$idx) -or $idx -lt 1 -or $idx -gt $allCandidates.Count) { throw "Invalid selection: $pick" }
    $chosen = $allCandidates[$idx - 1]
}

$running = Get-Process llama-server -ErrorAction SilentlyContinue
if ($running) {
    Write-Host "Stopping running llama-server (PID $($running.Id -join ', '))..." -ForegroundColor Yellow
    $running | Stop-Process -Force; Start-Sleep -Seconds 1
}

if ($chosen.Source -eq 'local') {
    foreach ($a in $activeList) {
        if ($a.IsLink) { Remove-JunctionSafe $a.Path }
    }
    $newActiveDir = $chosen.Path
    $appliedPreset = Apply-ModelConfig -modelDir $newActiveDir -chosen $chosen -startScriptPath $startScript -presetName $Preset
    $modeLabel = 'local in-place on C:'
} else {
    foreach ($a in $activeList) {
        if ($a.IsLink) {
            Remove-JunctionSafe $a.Path
        } elseif ($Link) {
            Write-Host "Leaving local model $($a.Name) in place on C: (junction mode)." -ForegroundColor Yellow
        } else {
            $dstLib = Join-Path $libraryRoot $a.Name
            if (Test-Path $dstLib) { throw "Destination already exists in library: $dstLib" }
            $activeBytes = ($activeList | Where-Object { -not $_.IsLink } | Measure-Object -Property Bytes -Sum).Sum
            $dFree = (Get-PSDrive D).Free
            if ($activeBytes -gt 0 -and $dFree -lt ($activeBytes + 1GB)) { throw ("Not enough free space on D: ({0:N1} GB free, need {1:N1} GB)." -f ($dFree/1GB), (($activeBytes + 1GB)/1GB)) }
            Move-ModelDir $a.Path $dstLib
        }
    }

    $newActiveDir = Join-Path $activeRoot $chosen.Name
    if ($Link) {
        New-ModelJunction -linkPath $newActiveDir -targetPath $chosen.Path
        $modeLabel = "junction -> $libraryRoot"
    } else {
        $cFree = (Get-PSDrive C).Free
        if ($cFree -lt ($chosen.Bytes + 1GB)) { throw ("Not enough free space on C: ({0:N1} GB free, need {1:N1} GB)." -f ($cFree/1GB), (($chosen.Bytes + 1GB)/1GB)) }
        Move-ModelDir $chosen.Path $newActiveDir
        $modeLabel = 'moved -> $PSScriptRoot\models'
    }
    $appliedPreset = Apply-ModelConfig -modelDir $newActiveDir -chosen $chosen -startScriptPath $startScript -presetName $Preset
}

Write-Host ""
Write-Host ("Activated model: {0} [{1}, preset: {2}]" -f $chosen.Name, $modeLabel, $appliedPreset) -ForegroundColor Green
Write-Host "Updated $startScript" -ForegroundColor Green

if ($Launch) { Start-Process powershell.exe -ArgumentList '-NoExit','-NoProfile','-ExecutionPolicy','Bypass','-File',$startScript }
elseif (-not $Model) {
    $go = Read-Host "Launch llama-server now? [Y/n]"
    if ([string]::IsNullOrWhiteSpace($go) -or $go -match '^[yY]') { Start-Process powershell.exe -ArgumentList '-NoExit','-NoProfile','-ExecutionPolicy','Bypass','-File',$startScript }
}
