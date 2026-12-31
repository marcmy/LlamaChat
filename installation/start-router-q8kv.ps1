param(
  [int]$Port = 8080,
  [int]$ContextSize = 65536,
  [int]$SleepIdleSeconds = -1,
  [switch]$NoTor,
  [switch]$NoAgentService,
  [switch]$WithAgentService,
  [int]$AgentPort = 8081,
  [string]$AgentDataDir = ''
)

$exe       = "$PSScriptRoot\llama-server.exe"
$presetIni = "$PSScriptRoot\models-router.ini"
$mcpCfg    = "$PSScriptRoot\mcp.json"
$customUi  = "$PSScriptRoot\custom-ui"

$braveKey = @(
  $env:BRAVE_API_KEY,
  $env:BRAVE_SEARCH_API_KEY,
  [Environment]::GetEnvironmentVariable("BRAVE_API_KEY", "User"),
  [Environment]::GetEnvironmentVariable("BRAVE_SEARCH_API_KEY", "User"),
  [Environment]::GetEnvironmentVariable("BRAVE_API_KEY", "Machine"),
  [Environment]::GetEnvironmentVariable("BRAVE_SEARCH_API_KEY", "Machine")
) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | Select-Object -First 1

$serverArgs = @(
  "--host", "127.0.0.1", "--port", "$Port",
  "--models-preset", $presetIni,
  "--models-max", "1",
  "--no-mmproj-offload",
  "--image-min-tokens", "1024",
  "--image-max-tokens", "4096",
  "-np", "1",
  "-c", "$ContextSize",
  "-b", "2048", "-ub", "1024",
  "-t", "8", "-tb", "12",
  "--prio", "2", "--prio-batch", "2", "--poll", "100",
  "-fa", "on",
  "-ctk", "q8_0", "-ctv", "q8_0",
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
  "-ctkd", "q8_0", "-ctvd", "q8_0",
  "--ui-mcp-proxy",
  "--tools", "all",
  "--jinja"
)

if ($SleepIdleSeconds -gt 0) {
  $serverArgs += @("--sleep-idle-seconds", "$SleepIdleSeconds")
}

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

$routerPort = $Port
$routerUrl  = "http://127.0.0.1:$routerPort"
$agentState = $null
if (-not $NoAgentService -and (Test-Path "$PSScriptRoot\agent-service.ps1")) {
  . "$PSScriptRoot\agent-service.ps1" -Action Lib
  . "$PSScriptRoot\process-guard.ps1"
  $agentState = Start-LocalAgentService -Port $AgentPort -LlamaUrl $routerUrl -DataDir $AgentDataDir
  Set-LauncherOwned $agentState 'node.exe' "*\agent-service\src\index.ts*--port $AgentPort *"
}

try {
  & $exe @serverArgs
} finally {
  if ($agentState) {
    Stop-LocalAgentService -AgentState $agentState
  }
  if ($torState) {
    Stop-LocalTor -TorState $torState
  }
}
