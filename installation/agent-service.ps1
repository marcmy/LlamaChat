param(
  [ValidateSet('Start', 'Stop', 'Status', 'Health', 'Lib')]
  [string]$Action = 'Status',
  [int]$Port = 8081,
  [string]$LlamaUrl = 'http://127.0.0.1:8080',
  [string]$DataDir = '',
  [switch]$Foreground
)

$script:AgentEntry = "$PSScriptRoot\agent-service\src\index.ts"
# the downloaded package brings its own Node.js
$script:NodeExe    = if (Test-Path "$PSScriptRoot\node\node.exe") { "$PSScriptRoot\node\node.exe" } else { 'C:\Program Files\nodejs\node.exe' }
$script:DefaultDataDir = if ($DataDir) { $DataDir } else { Join-Path $env:LOCALAPPDATA 'llama-cpp-agent' }

function Get-AgentHealth {
  param([int]$Port = 8081)
  try {
    $raw = & curl.exe --noproxy '*' -sS --max-time 2 "http://127.0.0.1:$Port/api/v1/health" 2>$null
    if (-not $raw) { return $null }
    return ($raw | ConvertFrom-Json)
  } catch {
    return $null
  }
}

# The version a newly started service would report, or '' when it cannot be read.
function Get-AgentDiskVersion {
  $types = Join-Path (Split-Path $script:AgentEntry) 'types.ts'
  if (-not (Test-Path $types)) { return '' }
  $line = Select-String -Path $types -Pattern "SERVICE_VERSION = '([^']+)'" -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($line) { return $line.Matches[0].Groups[1].Value }
  return ''
}

function Start-LocalAgentService {
  param(
    [int]$Port = 8081,
    [string]$LlamaUrl = 'http://127.0.0.1:8080',
    [string]$DataDir = '',
    [switch]$Foreground
  )

  if ($LlamaUrl -match "^https?://(127\.0\.0\.1|localhost):$Port(/|$)") {
    throw "Refusing to start Agent Service with LlamaUrl ($LlamaUrl) pointing to its own port ($Port)."
  }

  $existing = Get-AgentHealth -Port $Port
  if ($existing -and $existing.ok) {
    # The service outlives a LlamaChat window that was closed, so after an update the old code would stay in use.
    $diskVersion = Get-AgentDiskVersion
    $outdated = $existing.service -eq 'llama-agent-service' -and $diskVersion -and $existing.version -ne $diskVersion
    $busy = [int]$existing.activeRuns + [int]$existing.queuedInference + [int]$existing.waitingDecisions
    if ($outdated -and $busy -eq 0) {
      Write-Host "Agent Service $($existing.version) is running, but $diskVersion is installed. Replacing it."
      Stop-LocalAgentService -Port $Port
      $existing = Get-AgentHealth -Port $Port
      if ($existing -and $existing.ok) {
        Write-Warning "The old Agent Service (PID $($existing.pid)) did not stop. It stays in use."
      }
    } elseif ($outdated) {
      Write-Warning "Agent Service $($existing.version) is running and busy, but $diskVersion is installed. The old version stays in use. When its run is done, run: agent-service.ps1 -Action Stop, then -Action Start"
    }
  }
  if ($existing -and $existing.ok) {
    Write-Host "Agent Service already running on http://127.0.0.1:$Port (PID $($existing.pid))."
    return @{ StartedByUs = $false; Process = $null; Port = $Port }
  }

  if (-not (Test-Path $script:AgentEntry)) {
    Write-Warning "Agent Service entry not found: $script:AgentEntry"
    return @{ StartedByUs = $false; Process = $null; Port = $Port }
  }

  $targetDataDir = if ($DataDir) { $DataDir } else { $script:DefaultDataDir }
  $logsDir = Join-Path $targetDataDir 'logs'
  New-Item -ItemType Directory -Force -Path $logsDir | Out-Null
  # SEC-009: harden NTFS ACLs unconditionally on production dataDir
  if ($targetDataDir -notmatch '\\Temp\\' -and $targetDataDir -notmatch '\\tmp\\') {
    try {
      $principal = if ($env:USERDOMAIN -and $env:USERNAME) { "$env:USERDOMAIN\$env:USERNAME" } else { $env:USERNAME }
      if ($principal) {
        & icacls.exe $targetDataDir /inheritance:r /grant:r "${principal}:(OI)(CI)F" '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' | Out-Null
      }
    } catch {
      Write-Warning "Failed to restrict ACLs on $targetDataDir : $_"
    }
  }
  # Ctrl+Alt+Shift+Esc stops computer use from anywhere; '0' gives the key back
  if (-not $env:AGENT_STOP_KEY) { $env:AGENT_STOP_KEY = '1' }
  $args = @($script:AgentEntry, '--port', "$Port", '--llama-url', $LlamaUrl, '--data-dir', $targetDataDir)
  $quotedArgs = ($args | ForEach-Object {
    if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
  }) -join ' '

  if ($Foreground) {
    Write-Host "Starting Agent Service in foreground on http://127.0.0.1:$Port ..."
    & $script:NodeExe @args
    return @{ StartedByUs = $false; Process = $null; Port = $Port }
  }

  Write-Host "Starting local Agent Service on http://127.0.0.1:$Port ..."
  $proc = Start-Process -FilePath $script:NodeExe -ArgumentList $quotedArgs -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logsDir 'stdout.log') `
    -RedirectStandardError (Join-Path $logsDir 'stderr.log')
  $deadline = (Get-Date).AddSeconds(15)
  while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 300
    if ($proc.HasExited) {
      Write-Warning "Agent Service exited early with code $($proc.ExitCode)."
      return @{ StartedByUs = $false; Process = $null; Port = $Port }
    }
    $h = Get-AgentHealth -Port $Port
    if ($h -and $h.ok) {
      Write-Host "Agent Service ready on http://127.0.0.1:$Port (PID $($h.pid), llama-server: $($h.llamaServer.status))."
      return @{ StartedByUs = $true; Process = $proc; Port = $Port }
    }
  }

  Write-Warning "Agent Service did not report healthy within 15s."
  return @{ StartedByUs = $true; Process = $proc; Port = $Port }
}

function Stop-VerifiedAgentPid {
  param([int]$TargetPid)
  try {
    $procInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$TargetPid" -ErrorAction SilentlyContinue
    if ($procInfo -and $procInfo.Name -eq 'node.exe' -and $procInfo.CommandLine -like '*agent-service*') {
      Stop-Process -Id $TargetPid -Force -ErrorAction SilentlyContinue
    }
  } catch {}
}

function Stop-LocalAgentService {
  param($AgentState, [int]$Port = 8081, [string]$DataDir = '')
  if ($AgentState) {
    if (-not $AgentState.StartedByUs) { return }
    $proc = $AgentState.Process
    if ($proc -and -not $proc.HasExited) {
      Write-Host "Stopping local Agent Service (PID $($proc.Id))..."
      Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
      $proc.WaitForExit(5000) | Out-Null
    }
    return
  }

  $h = Get-AgentHealth -Port $Port
  if ($h -and $h.pid) {
    Write-Host "Stopping local Agent Service (PID $($h.pid))..."
    Stop-VerifiedAgentPid -TargetPid ([int]$h.pid)
    Start-Sleep -Milliseconds 300
  } else {
    $targetDir = if ($DataDir) { $DataDir } else { $script:DefaultDataDir }
    $lockPath = Join-Path $targetDir 'service.lock'
    if (Test-Path $lockPath) {
      try {
        $info = Get-Content $lockPath -Raw | ConvertFrom-Json
        if ($info.pid) {
          Stop-VerifiedAgentPid -TargetPid ([int]$info.pid)
        }
      } catch {}
    }
  }
}

if ($Action -eq 'Start') {
  Start-LocalAgentService -Port $Port -LlamaUrl $LlamaUrl -DataDir $DataDir -Foreground:$Foreground | Out-Null
} elseif ($Action -eq 'Stop') {
  Stop-LocalAgentService -Port $Port -DataDir $DataDir
} elseif ($Action -eq 'Health') {
  $h = Get-AgentHealth -Port $Port
  if ($h) { $h | ConvertTo-Json -Depth 5 } else { Write-Host 'OFFLINE'; exit 1 }
} elseif ($Action -eq 'Status') {
  $h = Get-AgentHealth -Port $Port
  if ($h -and $h.ok) {
    Write-Host "Agent Service: RUNNING (http://127.0.0.1:$Port, PID $($h.pid), activeRuns=$($h.activeRuns), waitingDecisions=$($h.waitingDecisions), llamaServer=$($h.llamaServer.status))"
  } else {
    Write-Host "Agent Service: STOPPED (port $Port)"
  }
}
