import fs from 'node:fs';
import path from 'node:path';
import type { EmergencyStopState, ServiceConfig } from './types.ts';

export function resolveEmergencyStopPath(cfg: ServiceConfig): string {
  const override = process.env.AGENT_EMERGENCY_STOP_FILE?.trim();
  if (override) return path.resolve(override);
  return path.join(cfg.dataDir, 'emergency.stop');
}

export function getEmergencyStopState(cfg: ServiceConfig): EmergencyStopState {
  const latchPath = resolveEmergencyStopPath(cfg);
  if (!fs.existsSync(latchPath)) {
    return { active: false, reason: null, triggeredAt: null, latchPath };
  }
  try {
    const raw = fs.readFileSync(latchPath, 'utf8');
    const parsed = JSON.parse(raw) as { reason?: string; triggeredAt?: string };
    return {
      active: true,
      reason: typeof parsed.reason === 'string' ? parsed.reason : 'Emergency stop triggered',
      triggeredAt: typeof parsed.triggeredAt === 'string' ? parsed.triggeredAt : null,
      latchPath,
    };
  } catch {
    return {
      active: true,
      reason: 'Emergency stop latch file present',
      triggeredAt: null,
      latchPath,
    };
  }
}

export function triggerEmergencyStopLatch(
  cfg: ServiceConfig,
  reason = 'Triggered from Agent Service UI'
): EmergencyStopState {
  const latchPath = resolveEmergencyStopPath(cfg);
  const triggeredAt = new Date().toISOString();
  fs.mkdirSync(path.dirname(latchPath), { recursive: true });
  const tmpPath = `${latchPath}.${process.pid}.tmp`;
  fs.writeFileSync(tmpPath, JSON.stringify({ reason, triggeredAt, pid: process.pid }), 'utf8');
  fs.renameSync(tmpPath, latchPath);
  return { active: true, reason, triggeredAt, latchPath };
}

export function clearEmergencyStopLatch(cfg: ServiceConfig): EmergencyStopState {
  const latchPath = resolveEmergencyStopPath(cfg);
  try {
    if (fs.existsSync(latchPath)) fs.unlinkSync(latchPath);
  } catch {
    // ignore if already removed
  }
  return { active: false, reason: null, triggeredAt: null, latchPath };
}
