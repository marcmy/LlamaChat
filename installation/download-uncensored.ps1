$ErrorActionPreference = 'Stop'
$hfHost = 'huggingface' + '.co'
$curl   = "$env:SystemRoot\System32\curl.exe"

$installDrive = (Get-Item -LiteralPath $PSScriptRoot).PSDrive.Name
$cFreeGB = [math]::Round((Get-PSDrive $installDrive).Free / 1GB, 1)
$modelLibrary = if ($env:LLAMACHAT_MODEL_LIBRARY) { $env:LLAMACHAT_MODEL_LIBRARY } else { Join-Path $PSScriptRoot 'model-library' }
if ($cFreeGB -ge 36) {
    $sc117Dest = "$PSScriptRoot\models\SC117-UD-Q4_K_M"
} else {
    $sc117Dest = (Join-Path $modelLibrary 'SC117-UD-Q4_K_M')
    Write-Warning "Installation drive currently has $cFreeGB GB free (SC117 UD-Q4_K_M needs 32.8 GB + headroom). Staging SC117 into the configured model library so both downloads can run now; once you free ~10-15 GB on the installation drive, run $PSScriptRoot\switch-model.ps1 to move it to the installation directory."
}

$jobs = @(
    @{
        Name  = 'SC117-UD-Q4_K_M'
        Dest  = $sc117Dest
        Repo  = 'SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q4_K_M'
        Files = @(
            'Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf',
            'Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf'
        )
    },
    @{
        Name  = 'Unbound-v2.0-Q4_K_M-Paired'
        Dest  = (Join-Path $modelLibrary 'Unbound-v2.0-Q4_K_M-Paired')
        Repo  = 'nokeepai/Qwen4-35B-A3B-Unbound-GGUF/resolve/main/Q4_K_M-Paired'
        Files = @(
            'Qwen4-35B-A3B-Unbound-Q4_K_M-Paired-00001-of-00002.gguf',
            'Qwen4-35B-A3B-Unbound-Q4_K_M-Paired-00002-of-00002.gguf'
        )
    }
)

foreach ($job in $jobs) {
    New-Item -ItemType Directory -Force -Path $job.Dest | Out-Null
    Write-Host ""
    Write-Host "=== Downloading $($job.Name) -> $($job.Dest) ===" -ForegroundColor Cyan
    foreach ($f in $job.Files) {
        $url = "https://$hfHost/$($job.Repo)/$f"
        $out = Join-Path $job.Dest $f
        Write-Host "Fetching $f ..." -ForegroundColor Yellow
        & $curl -fL -C - --retry 5 --retry-delay 5 --progress-bar "$url" -o "$out"
        if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE) on $f" }
    }
}

Write-Host ""
Write-Host "All downloads finished!" -ForegroundColor Green
Write-Host "Run $PSScriptRoot\switch-model.ps1 to swap either model into the installation directory and launch llama-server." -ForegroundColor Green
