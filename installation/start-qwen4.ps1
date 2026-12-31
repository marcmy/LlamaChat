param(
  [switch]$NoTor
)

$exe    = "$PSScriptRoot\llama-server.exe"
$model  = "$PSScriptRoot\models\Unbound-v2.0-Q4_K_M-Paired\Qwen4-35B-A3B-Unbound-Q4_K_M-Paired-00001-of-00002.gguf"
$alias  = "Unbound-v2.0-Q4_K_M-Paired"
$mmproj = "$PSScriptRoot\models\Unbound-v2.0-Q4_K_M-Paired\mmproj-BF16.gguf"
$mcpCfg = "$PSScriptRoot\mcp.json"
$customUi = "$PSScriptRoot\custom-ui"

$braveKey = @(
  $env:BRAVE_API_KEY,
  $env:BRAVE_SEARCH_API_KEY,
  [Environment]::GetEnvironmentVariable("BRAVE_API_KEY", "User"),
  [Environment]::GetEnvironmentVariable("BRAVE_SEARCH_API_KEY", "User"),
  [Environment]::GetEnvironmentVariable("BRAVE_API_KEY", "Machine"),
  [Environment]::GetEnvironmentVariable("BRAVE_SEARCH_API_KEY", "Machine")
) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -First 1

$serverArgs = @(
  "-m", $model,
  "-mm", $mmproj,
  "--no-mmproj-offload",
  "--image-min-tokens", "1024",
  "--image-max-tokens", "4096",
  "--alias", $alias,
  "--host", "127.0.0.1", "--port", "8080",
  "-np", "1",
  "-c", "131072",
  "-b", "2048", "-ub", "1024",
  "-t", "8", "-tb", "12",
  "--prio", "2", "--prio-batch", "2", "--poll", "100",
  "-fa", "on",
  "-ctk", "q8_0", "-ctv", "q4_0",
  "--moe-cache-fit",
  "--moe-cache-cpu-share", "0.95",
  "-lm", "auto",
  "-fitt", "768",
  "--cache-ram", "2048",
  "--no-reasoning-preserve",
  "-bs",
  "--spec-type", "draft-mtp",
  "--spec-draft-n-max", "2",
  "--spec-draft-p-min", "0.00",
  "--spec-draft-n-ubatch", "128",
  "-ctkd", "q8_0", "-ctvd", "q4_0",
  "--ui-mcp-proxy",
  "--tools", "all",
  "--jinja",
  "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
  "--presence-penalty", "0.0", "--repeat-penalty", "1.0"
)

if (Test-Path $mcpCfg) {
  if ($braveKey) {
    $env:BRAVE_API_KEY = $braveKey
  } else {
    Write-Warning "Brave Search API key not found; Brave searches may fail (other MCP servers will still load)."
  }
  $serverArgs += @("--mcp-servers-config", $mcpCfg)
}

if (Test-Path (Join-Path $customUi "index.html")) {
  $serverArgs += @("--path", $customUi)
}

$torState = $null
if (-not $NoTor -and (Test-Path "$PSScriptRoot\ensure-tor.ps1")) {
  . "$PSScriptRoot\ensure-tor.ps1" -Action Lib
  . "$PSScriptRoot\process-guard.ps1"
  $torState = Start-LocalTor
  Set-LauncherOwned $torState 'tor.exe' '*\tor-runtime\torrc*'
}

try {
  & $exe @serverArgs
} finally {
  if ($torState) {
    Stop-LocalTor -TorState $torState
  }
}
