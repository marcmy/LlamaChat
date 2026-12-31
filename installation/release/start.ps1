# Starts LlamaChat from the downloaded package. Everything it stores stays in the package's own folder.
param(
  [int]$Port = 8080,
  [int]$AgentPort = 8081,
  [switch]$NoBrowser,
  [switch]$NoAgentService
)
$ErrorActionPreference = 'Stop'
$chatPort = $Port   # agent-service.ps1, loaded below, has a $Port of its own
$root   = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$exe    = Join-Path $PSScriptRoot 'llama-server.exe'
$models = Join-Path $root 'models'
$data   = Join-Path $root 'data'
$cache  = Join-Path $data 'downloaded-models'
New-Item -ItemType Directory -Force -Path $models, $data, $cache | Out-Null

foreach ($p in @($Port, $AgentPort)) {
  $probe = New-Object System.Net.Sockets.TcpClient
  try {
    $probe.Connect('127.0.0.1', $p)
    Write-Host "Port $p is already in use. LlamaChat may be running already: look at http://127.0.0.1:$Port" -ForegroundColor Yellow
    Write-Host 'If it is not, close the program that uses the port and start LlamaChat again.'
    exit 1
  } catch [System.Net.Sockets.SocketException] {
  } finally { $probe.Close() }
}

# settings of other llama.cpp installations must not reach into this one
Get-ChildItem Env: | Where-Object { $_.Name -like 'LLAMA_ARG_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
$env:LLAMA_CACHE = $cache
$env:LLAMA_HOME  = Join-Path $data 'llama'
$env:LLAMA_CONFIG_HOME = $data

# What is left unset (layers on the graphics card, context size) is fitted to the PC when a model is loaded.
$serverArgs = @(
  '--host', '127.0.0.1', '--port', "$chatPort",
  '--models-dir', $models,
  '--models-max', '1',
  '--cors-origins', 'localhost',  # only this page may use the server, not other websites
  '--tools', 'all',               # file and command tools, each with its approval in the page
  '-np', '1',
  '--fit-ctx', '16384',
  '--ui-config-file', (Join-Path $PSScriptRoot 'page-defaults.json'),  # model search and download on
  '--path', (Join-Path $PSScriptRoot 'custom-ui')
)
# Your own settings per model, see README.txt
$preset = Join-Path $root 'models.ini'
if (Test-Path $preset) { $serverArgs += @('--models-preset', $preset) }

. (Join-Path $PSScriptRoot 'process-guard.ps1')
$agent = $null
$opener = $null
try {
  if (-not $NoAgentService) {
    . (Join-Path $PSScriptRoot 'agent-service.ps1') -Action Lib
    $env:AGENT_STOP_KEY = '0'  # nothing in this package controls the desktop
    $agent = Start-LocalAgentService -Port $AgentPort -LlamaUrl "http://127.0.0.1:$chatPort" -DataDir (Join-Path $data 'agent')
    Set-LauncherOwned $agent 'node.exe' "*\agent-service\src\index.ts*--port $AgentPort *"
  }
  if (-not $NoBrowser) {
    $opener = Start-Job -ArgumentList $chatPort -ScriptBlock {
      param($Port)
      for ($i = 0; $i -lt 120; $i++) {
        try {
          Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$Port/health" | Out-Null
          Start-Process "http://127.0.0.1:$Port/"
          return
        } catch { Start-Sleep -Milliseconds 500 }
      }
    }
  }
  Write-Host ''
  Write-Host "LlamaChat is at http://127.0.0.1:$chatPort - keep this window open while you use it, close it to stop." -ForegroundColor Green
  Write-Host ''
  $quoted = $serverArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
  $server = Start-Process -FilePath $exe -ArgumentList $quoted -NoNewWindow -PassThru
  $null = $server.Handle  # without it the exit code is lost
  if (-not (Add-ToLauncherJob $server)) { Write-Warning 'llama-server may keep running if this window is killed.' }
  while (-not $server.WaitForExit(500)) { }
  $code = $server.ExitCode
} finally {
  if ($server -and -not $server.HasExited) { Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue }
  if ($opener) { Remove-Job $opener -Force }
  if ($agent) { Stop-LocalAgentService -AgentState $agent }
}
exit $code
