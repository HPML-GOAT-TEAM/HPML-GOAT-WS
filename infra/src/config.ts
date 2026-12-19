import type { GpuInfra } from "./controller";

export interface Env {
  GPU_INFRA: DurableObjectNamespace<GpuInfra>;

  AZURE_SUBSCRIPTION_ID: string;
  AZURE_RESOURCE_GROUP: string;
  AZURE_VM_NAME: string;
  VM_LABEL: string;
  HOURLY_RATE_USD: string;
  BUDGET_USD: string;
  BUDGET_START: string;
  DEFAULT_LEASE_HOURS: string;
  MAX_LEASE_HOURS: string;
  IDLE_MINUTES: string;
  GPU_ACTIVE_UTIL: string;
  LOGINS_COUNT_AS_ACTIVE: string;
  TICK_SECONDS: string;
  PUBLIC_URL: string;
  SSH_HOSTNAME: string;
  TERMINAL_URL: string;
  ACCESS_TEAM_DOMAIN: string;
  ACCESS_AUD: string;
  ALLOWED_EMAILS?: string;

  // secrets
  AZURE_TENANT_ID: string;
  AZURE_CLIENT_ID: string;
  AZURE_CLIENT_SECRET?: string; // only if using an app registration instead of OIDC_PRIVATE_JWK
  OIDC_PRIVATE_JWK?: string;
  HEARTBEAT_TOKEN: string;

  // local development only
  AZURE_MOCK?: string;
  MOCK_TRANSITION_SECONDS?: string;
  MOCK_FAIL_START?: string;
  DEV_USER?: string;
}

export interface Config {
  label: string;
  rate: number; // USD per hour
  budget: number; // USD
  budgetStart: string; // YYYY-MM-DD
  defaultLeaseH: number;
  maxLeaseH: number;
  idleMs: number;
  activeUtil: number; // % GPU utilisation that counts as "in use"
  loginsActive: boolean;
  tickMs: number;
  publicUrl: string;
  sshHost: string;
  terminalUrl: string;
}

const num = (v: string | undefined, d: number) => {
  const n = Number(v);
  return Number.isFinite(n) && v !== "" && v !== undefined ? n : d;
};

export function config(env: Env): Config {
  return {
    label: env.VM_LABEL || "GPU VM",
    rate: num(env.HOURLY_RATE_USD, 27.2),
    budget: num(env.BUDGET_USD, 1000),
    budgetStart: env.BUDGET_START || "2026-01-01",
    defaultLeaseH: num(env.DEFAULT_LEASE_HOURS, 4),
    maxLeaseH: num(env.MAX_LEASE_HOURS, 12),
    idleMs: num(env.IDLE_MINUTES, 30) * 60_000,
    activeUtil: num(env.GPU_ACTIVE_UTIL, 10),
    loginsActive: env.LOGINS_COUNT_AS_ACTIVE !== "0",
    tickMs: num(env.TICK_SECONDS, 60) * 1000,
    publicUrl: env.PUBLIC_URL || "",
    sshHost: env.SSH_HOSTNAME || "",
    terminalUrl: env.TERMINAL_URL || "",
  };
}
