import { spawn } from 'node:child_process';

/**
 * Opt-in privacy-safe native Windows notification fallback when zero browser
 * tabs are subscribed to a run. Never includes task goal, paths, or prompts.
 */
export function sendNativeNotification(params: {
  title: string;
  body: string;
  enabled: boolean;
}): void {
  if (!params.enabled) return;
  if (process.env.AGENT_DISABLE_NATIVE_NOTIFY === '1') return;
  if (process.platform !== 'win32') return;

  const safeTitle = params.title.slice(0, 60).replace(/['"`$]/g, '');
  const safeBody = params.body.slice(0, 120).replace(/['"`$]/g, '');
  const psScript = [
    'Add-Type -AssemblyName System.Windows.Forms',
    'Add-Type -AssemblyName System.Drawing',
    '$n = New-Object System.Windows.Forms.NotifyIcon',
    '$n.Icon = [System.Drawing.SystemIcons]::Information',
    '$n.Visible = $true',
    `$n.ShowBalloonTip(4000, '${safeTitle}', '${safeBody}', [System.Windows.Forms.ToolTipIcon]::Info)`,
    'Start-Sleep -Seconds 4',
    '$n.Dispose()',
  ].join('; ');

  try {
    const child = spawn(
      'powershell.exe',
      ['-NoProfile', '-NonInteractive', '-WindowStyle', 'Hidden', '-Command', psScript],
      { detached: true, stdio: 'ignore', windowsHide: true }
    );
    child.unref();
  } catch {
    // best-effort fallback
  }
}
