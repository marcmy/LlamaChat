$ErrorActionPreference = 'Stop'
$dest = "$PSScriptRoot\models"
$hostName = 'huggingface.co'
$repoPath = 'ggml-org/Qwen4-35B-A3B-GGUF/resolve/main'
$shards = @(
    'Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf',
    'Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf',
    'Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf'
)

New-Item -ItemType Directory -Force -Path $dest | Out-Null
$curl = "$env:SystemRoot\System32\curl.exe"

foreach ($shard in $shards) {
    $url = "https://$hostName/$repoPath/$shard"
    $out = Join-Path $dest $shard
    Write-Host "Downloading $shard..."
    & $curl -fL -C - --retry 5 --retry-delay 5 --progress-bar "$url" -o "$out"
}

Write-Host "Done. Shards saved to $dest"
