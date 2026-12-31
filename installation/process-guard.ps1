# Ties helper processes to the launcher: Windows ends them when the launcher is gone, also when its window
# is closed with X or it is killed, where no "finally" block runs. Dot-source it; the launchers call Set-LauncherOwned.

$script:LauncherJob = [IntPtr]::Zero

function Add-ToLauncherJob {
  param([System.Diagnostics.Process]$Process)
  if (-not ('LlamaChat.Job' -as [type])) {
    Add-Type -Namespace LlamaChat -Name Job -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)] static extern IntPtr CreateJobObjectW(IntPtr attributes, IntPtr name);
[DllImport("kernel32.dll", SetLastError = true)] static extern bool SetInformationJobObject(IntPtr job, int kind, byte[] info, int size);
[DllImport("kernel32.dll", SetLastError = true)] public static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
public static IntPtr Create() {
  IntPtr job = CreateJobObjectW(IntPtr.Zero, IntPtr.Zero);
  // JOBOBJECT_EXTENDED_LIMIT_INFORMATION (x64); LimitFlags at 16:
  // KILL_ON_JOB_CLOSE, and SILENT_BREAKAWAY_OK so that programs opened by the agent for the user stay open
  byte[] info = new byte[144];
  BitConverter.GetBytes(0x2000 | 0x1000).CopyTo(info, 16);
  return job != IntPtr.Zero && SetInformationJobObject(job, 9, info, info.Length) ? job : IntPtr.Zero;
}
'@
  }
  if ($script:LauncherJob -eq [IntPtr]::Zero) { $script:LauncherJob = [LlamaChat.Job]::Create() }
  return $script:LauncherJob -ne [IntPtr]::Zero -and [LlamaChat.Job]::AssignProcessToJobObject($script:LauncherJob, $Process.Handle)
}

function Set-LauncherOwned {
  # $State as returned by Start-LocalTor / Start-LocalAgentService. A helper left over from an earlier launcher
  # (running, but no llama-server of ours is) is taken over, so it ends with this one.
  param($State, [string]$Name, [string]$CommandLike)
  if (-not $State) { return }
  try {
    if (-not $State.StartedByUs) {
      $exe = Join-Path $PSScriptRoot 'llama-server.exe'
      if (Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }) { return }
      $left = @(Get-CimInstance Win32_Process -Filter "Name='$Name'" | Where-Object { $_.CommandLine -like $CommandLike })
      if ($left.Count -ne 1) { return }
      $State.Process = Get-Process -Id $left[0].ProcessId
      $State.StartedByUs = $true
      Write-Host "Taking over $Name (PID $($left[0].ProcessId)) left from an earlier start."
    }
    if ($State.Process -and -not (Add-ToLauncherJob $State.Process)) { Write-Warning "$Name will not be closed automatically if this window is closed with X." }
  } catch {
    Write-Warning "$Name will not be closed automatically if this window is closed with X: $_"
  }
}
