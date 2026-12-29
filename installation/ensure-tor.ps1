param(
  [ValidateSet('Start', 'Stop', 'Status', 'Lib')]
  [string]$Action = 'Lib',
  [int]$SocksPort = 9050,
  [int]$ControlPort = 9051,
  [int]$TimeoutSeconds = 25
)

$script:TorRuntimeDir = "$PSScriptRoot\tor-runtime"
$script:TorDataDir    = Join-Path $script:TorRuntimeDir 'data'
$script:TorRcPath     = Join-Path $script:TorRuntimeDir 'torrc'
$script:TorLogPath    = Join-Path $script:TorRuntimeDir 'tor.log'
$script:TorCookiePath = Join-Path $script:TorDataDir 'control_auth_cookie'

function Test-TorPortOpen {
  param(
    [string]$HostName = '127.0.0.1',
    [int]$Port = 9050,
    [int]$TimeoutMs = 300
  )
  $client = New-Object System.Net.Sockets.TcpClient
  try {
    $iar = $client.BeginConnect($HostName, $Port, $null, $null)
    if (-not $iar.AsyncWaitHandle.WaitOne($TimeoutMs, $false)) {
      return $false
    }
    $client.EndConnect($iar) | Out-Null
    return $true
  } catch {
    return $false
  } finally {
    $client.Close()
  }
}

function Find-TorExecutable {
  $candidates = @(
    "$env:USERPROFILE\scoop\apps\tor\current\tor\tor.exe",
    "$PSScriptRoot\onion-search-mcp\components\TorBrowser\Browser\TorBrowser\Tor\tor.exe",
    "$env:USERPROFILE\scoop\shims\tor.exe"
  )
  foreach ($c in $candidates) {
    if (Test-Path $c) { return $c }
  }
  $cmd = Get-Command 'tor' -ErrorAction SilentlyContinue
  if ($cmd -and $cmd.Source) { return $cmd.Source }
  return $null
}

function Start-LocalTor {
  param(
    [int]$SocksPort = 9050,
    [int]$ControlPort = 9051,
    [int]$TimeoutSeconds = 25
  )

  if (Test-TorPortOpen -Port $SocksPort) {
    Write-Host "Tor SOCKS5 already listening on 127.0.0.1:$SocksPort (using existing instance)."
    return @{ StartedByUs = $false; Process = $null; SocksPort = $SocksPort; ControlPort = $ControlPort }
  }

  $torExe = Find-TorExecutable
  if (-not $torExe) {
    Write-Warning 'Tor executable not found. Skipping local Tor startup (install tor via scoop or Tor Browser bundle).'
    return @{ StartedByUs = $false; Process = $null; SocksPort = $SocksPort; ControlPort = $ControlPort }
  }

  New-Item -ItemType Directory -Force -Path $script:TorDataDir | Out-Null
  # RT-001: restrict Tor data directory & control_auth_cookie to current user + SYSTEM/Admins
  try {
    $principal = if ($env:USERDOMAIN -and $env:USERNAME) { "$env:USERDOMAIN\$env:USERNAME" } else { $env:USERNAME }
    if ($principal) {
      & icacls.exe $script:TorDataDir /inheritance:r /grant:r "${principal}:(OI)(CI)F" '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' | Out-Null
    }
  } catch {
    Write-Warning "Failed to restrict ACLs on $($script:TorDataDir): $_"
  }

  $dataFwd   = $script:TorDataDir.Replace('\', '/')
  $cookieFwd = $script:TorCookiePath.Replace('\', '/')
  $logFwd    = $script:TorLogPath.Replace('\', '/')

  $lines = @(
    "SocksPort 127.0.0.1:$SocksPort",
    "ControlPort 127.0.0.1:$ControlPort",
    'CookieAuthentication 1',
    'CookieAuthFileGroupReadable 0',
    "CookieAuthFile $cookieFwd",
    "DataDirectory $dataFwd",
    "Log notice file $logFwd"
  )

  $geoDir = "$PSScriptRoot\onion-search-mcp\components\TorBrowser\Browser\TorBrowser\Data\Tor"
  $geoip = Join-Path $geoDir 'geoip'
  $geoip6 = Join-Path $geoDir 'geoip6'
  if (Test-Path $geoip)  { $lines += "GeoIPFile $($geoip.Replace('\', '/'))" }
  if (Test-Path $geoip6) { $lines += "GeoIPv6File $($geoip6.Replace('\', '/'))" }

  $torrcContent = ($lines -join "`n") + "`n"
  [System.IO.File]::WriteAllText($script:TorRcPath, $torrcContent, [System.Text.UTF8Encoding]::new($false))

  if (Test-Path $script:TorLogPath) {
    Remove-Item $script:TorLogPath -Force -ErrorAction SilentlyContinue
  }

  Write-Host "Starting local Tor daemon ($torExe) on 127.0.0.1:$SocksPort (ControlPort $ControlPort)..."
  $proc = Start-Process -FilePath $torExe -ArgumentList @('-f', $script:TorRcPath) -WindowStyle Hidden -PassThru

  $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
  $lastPct = ''
  $bootstrapped = $false
  while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 500
    if ($proc.HasExited) {
      Write-Warning "Local Tor exited early with code $($proc.ExitCode). Check $script:TorLogPath."
      return @{ StartedByUs = $false; Process = $null; SocksPort = $SocksPort; ControlPort = $ControlPort }
    }
    if (Test-Path $script:TorLogPath) {
      $logText = Get-Content $script:TorLogPath -Raw -ErrorAction SilentlyContinue
      if ($logText) {
        $matches = [regex]::Matches($logText, 'Bootstrapped (\d+%)')
        if ($matches.Count -gt 0) {
          $pct = $matches[$matches.Count - 1].Groups[1].Value
          if ($pct -ne $lastPct) {
            Write-Host "  Tor: Bootstrapped $pct"
            $lastPct = $pct
          }
          if ($pct -eq '100%') {
            $bootstrapped = $true
            break
          }
        }
      }
    }
  }

  if ($bootstrapped -and (Test-TorPortOpen -Port $SocksPort)) {
    Write-Host "Local Tor ready on 127.0.0.1:$SocksPort (PID $($proc.Id))."
  } elseif (Test-TorPortOpen -Port $SocksPort) {
    Write-Warning "Tor SOCKS5 is listening on 127.0.0.1:$SocksPort, still bootstrapping (last: $lastPct). Continuing startup."
  } else {
    Write-Warning "Tor is still starting after ${TimeoutSeconds}s (last: $lastPct). Check $script:TorLogPath."
  }

  return @{ StartedByUs = $true; Process = $proc; SocksPort = $SocksPort; ControlPort = $ControlPort }
}

function Stop-LocalTor {
  param($TorState)
  if (-not $TorState -or -not $TorState.StartedByUs) { return }
  $proc = $TorState.Process
  if ($proc -and -not $proc.HasExited) {
    Write-Host "Stopping local Tor daemon (PID $($proc.Id))..."
    & taskkill.exe /PID $proc.Id /T /F 2>&1 | Out-Null
    $proc.WaitForExit(5000) | Out-Null
  }
  # Also clean up any detached child tor.exe started against our torrc (e.g. if launched via a shim)
  try {
    Get-CimInstance Win32_Process -Filter "Name='tor.exe'" -ErrorAction SilentlyContinue |
      Where-Object { $_.CommandLine -and $_.CommandLine -like "*$($script:TorRcPath)*" } |
      ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  } catch {}
}

if ($Action -eq 'Start') {
  Start-LocalTor -SocksPort $SocksPort -ControlPort $ControlPort -TimeoutSeconds $TimeoutSeconds | Out-Null
} elseif ($Action -eq 'Stop') {
  # RT-002: only kill tor.exe launched against our managed torrc, never unrelated Tor Browser processes
  try {
    Get-CimInstance Win32_Process -Filter "Name='tor.exe'" -ErrorAction SilentlyContinue |
      Where-Object { $_.CommandLine -and $_.CommandLine -like "*$($script:TorRcPath)*" } |
      ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  } catch {}
} elseif ($Action -eq 'Status') {
  $open = Test-TorPortOpen -Port $SocksPort
  Write-Host "Tor SOCKS5 127.0.0.1:${SocksPort}: $(if ($open) { 'LISTENING' } else { 'STOPPED' })"
}
