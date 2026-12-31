import { setDynamicSecretProvider } from './artifacts.ts';
import { ChatStore } from './chats/chat-store.ts';
import {
  acquireServiceLock,
  createLogger,
  ensureUserDataDirs,
  loadOrCreateSessionToken,
  parseServiceConfig,
  releaseServiceLock,
  updateServiceLockPort,
} from './config.ts';
import { AgentDatabase } from './db.ts';
import { EmergencyKey } from './emergency-key.ts';
import { resolveEmergencyStopPath } from './emergency-stop.ts';
import { startHttpServer } from './http-server.ts';
import { PhoneAccess } from './phone/phone-access.ts';
import { ProviderManager } from './providers.ts';
import { RunManager } from './runner.ts';
import { SecretStore } from './secrets.ts';

async function main(): Promise<void> {
  const startedAt = Date.now();
  const cfg = parseServiceConfig();
  ensureUserDataDirs(cfg);
  acquireServiceLock(cfg.lockPath, cfg.port);

  const apiToken = loadOrCreateSessionToken(cfg.tokenPath);
  const secrets = new SecretStore(cfg.dataDir);
  setDynamicSecretProvider(() => [apiToken, ...secrets.activeSecretValuesForRedaction()]);
  const providers = new ProviderManager(cfg.dataDir, secrets);
  const logger = createLogger(cfg.logsDir, () => [
    apiToken,
    ...secrets.activeSecretValuesForRedaction(),
  ]);
  const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  const chatStore = new ChatStore(cfg.dataDir);
  const runner = new RunManager(cfg, db, logger, providers);

  let httpSvc: Awaited<ReturnType<typeof startHttpServer>> | null = null;
  let shuttingDown = false;

  const shutdown = async (signal: string) => {
    if (shuttingDown) return;
    shuttingDown = true;
    logger.info(`Received ${signal}, shutting down cleanly`);
    try {
      await runner.shutdown();
    } catch {
      // ignore
    }
    try {
      await httpSvc?.close();
    } catch {
      // ignore
    }
    try {
      chatStore.close();
      db.close();
    } catch {
      // ignore
    }
    releaseServiceLock(cfg.lockPath);
    process.exit(0);
  };

  process.on('SIGINT', () => void shutdown('SIGINT'));
  process.on('SIGTERM', () => void shutdown('SIGTERM'));
  process.on('exit', () => releaseServiceLock(cfg.lockPath));

  runner.recoverOnStartup();

  httpSvc = await startHttpServer({
    cfg,
    db,
    runner,
    apiToken,
    logger,
    startedAt,
    chatStore,
    emergencyKey:
      process.env.AGENT_STOP_KEY === '1'
        ? new EmergencyKey({
            latchPath: resolveEmergencyStopPath(cfg),
            onPress: () => void runner.triggerEmergencyStop('You pressed Ctrl+Alt+Shift+Esc.'),
            onState: (state) => logger.info('Emergency stop key', { state }),
          })
        : undefined,
    phoneAccess: (agentUrl) =>
      new PhoneAccess({ agentUrl, dataDir: cfg.dataDir, logger, routerUrl: new URL(cfg.llamaUrl).origin }),
  });

  updateServiceLockPort(cfg.lockPath, httpSvc.port);
  logger.info('Agent service listening', {
    host: cfg.host,
    port: httpSvc.port,
    llamaUrl: cfg.llamaUrl,
    dataDir: cfg.dataDir,
  });

  // Machine-readable ready line on stdout (never contains session token)
  process.stdout.write(
    JSON.stringify({
      ready: true,
      host: cfg.host,
      port: httpSvc.port,
      pid: process.pid,
      dataDir: cfg.dataDir,
    }) + '\n'
  );
}

main().catch((err) => {
  process.stderr.write(
    `[llama-agent-service] Fatal startup error: ${err instanceof Error ? err.message : String(err)}\n`
  );
  process.exit(1);
});
