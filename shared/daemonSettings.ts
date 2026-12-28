// Every setting the Serve page can change, as data. This table is the only
// route from the browser to llama-server's argv: the UI renders it, the server
// validates against it, and the worker builds flags from it. There is no
// raw-arguments path, which is what keeps --tools (exec_shell_command, write_file),
// --log-prompts-dir, --slot-save-path and friends out without a deny list.
//
// A setting left unset passes no flag, so the build's own default stands; the
// worker decides load_mode and lazy_mode then (app/worker/src/loadPlan.ts). All
// flags below were read from `llama-server --help`, build 11609. Older builds lack
// some; DaemonStatus.supported_settings says which, per binary.

export type { SettingValue, SettingValues } from "./daemonSettings/common.js";
export * from "./daemonSettings/loadSettings.js";
export * from "./daemonSettings/sampling.js";

import { checkNumber, type SettingValues } from "./daemonSettings/common.js";
import { LOAD_SETTINGS } from "./daemonSettings/loadSettings.js";

const LOAD_BY_KEY = new Map(LOAD_SETTINGS.map((d) => [d.key, d]));

export interface ValidationResult {
  values: SettingValues;
  errors: string[];
}

/** Unknown keys are errors, not silently dropped: the worker refuses them too. */
export function validateLoadSettings(raw: unknown): ValidationResult {
  const errors: string[] = [];
  const values: SettingValues = {};
  if (raw == null) return { values, errors };
  if (typeof raw !== "object" || Array.isArray(raw)) return { values, errors: ["settings must be an object"] };
  for (const [key, value] of Object.entries(raw as Record<string, unknown>)) {
    const def = LOAD_BY_KEY.get(key);
    if (!def) {
      errors.push(`unknown setting: ${key.slice(0, 64)}`);
      continue;
    }
    if (value === null || value === undefined || value === "") continue;
    switch (def.kind) {
      case "int":
      case "float": {
        const { value: n, error } = checkNumber(def.label, value, def);
        if (error) errors.push(error);
        else values[key] = n as number;
        break;
      }
      case "enum":
        if (typeof value === "string" && def.options.includes(value)) values[key] = value;
        else errors.push(`${def.label} must be one of ${def.options.join(", ")}`);
        break;
      case "toggle":
        if (typeof value === "boolean") values[key] = value;
        else errors.push(`${def.label} must be on or off`);
        break;
      case "text": {
        if (typeof value !== "string" || value.length > def.maxLength || !def.pattern.test(value)) {
          errors.push(`${def.label} has an invalid value`);
          break;
        }
        const problem = def.check?.(value);
        if (problem) errors.push(`${def.label} ${problem}`);
        else values[key] = value;
        break;
      }
    }
  }
  return { values, errors };
}

/** Settings in `values` the binary's --help does not list. */
export function unsupportedSettings(values: SettingValues, supported: ReadonlySet<string>): string[] {
  return Object.keys(values).filter((key) => {
    if (supported.has(key)) return false;
    // Off with no off-form passes nothing, so it runs on any build.
    const def = LOAD_BY_KEY.get(key);
    return !(def?.kind === "toggle" && !def.offFlag && values[key] === false);
  });
}

/** Flags for a validated value set. Order follows the table, so the same settings
 * always give the same argv. */
export function buildLoadArgs(values: SettingValues): string[] {
  const args: string[] = [];
  for (const def of LOAD_SETTINGS) {
    const value = values[def.key];
    if (value === undefined) continue;
    if (def.kind === "toggle") {
      if (value === true) args.push(def.flag);
      else if (def.offFlag) args.push(def.offFlag);
    } else {
      args.push(def.flag, String(value));
    }
  }
  return args;
}

// --- Identity and bounds of the load itself ---

export const ALIAS_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$/;

/** A default API identifier from a model file name. */
export function defaultAlias(filename: string): string {
  const base = filename.split(/[\\/]/).pop() ?? filename;
  const stem = base
    .replace(/\.gguf$/i, "")
    .replace(/[^A-Za-z0-9._:-]+/g, "-")
    .replace(/^[^A-Za-z0-9]+/, "");
  return (stem || "model").slice(0, 128);
}

export const DAEMON_DEFAULT_PORT = 8642;
export const LOOPBACK_HOST = "127.0.0.1";
export const ALL_INTERFACES_HOST = "0.0.0.0";

export function isLoopbackHost(host: string): boolean {
  return host === LOOPBACK_HOST || host === "::1" || host === "localhost";
}

const IPV4 = /^(25[0-5]|2[0-4]\d|1?\d?\d)(\.(25[0-5]|2[0-4]\d|1?\d?\d)){3}$/;

export interface GatewaySettings {
  host: string;
  port: number;
  cors_origins: string[];
  /** Load the last model when the worker starts. */
  autostart: boolean;
}

export const DEFAULT_GATEWAY: GatewaySettings = {
  host: LOOPBACK_HOST,
  port: DAEMON_DEFAULT_PORT,
  cors_origins: [],
  autostart: false,
};

export function validateGateway(raw: unknown, keyCount: number): { gateway: GatewaySettings; errors: string[] } {
  const errors: string[] = [];
  const gateway: GatewaySettings = { ...DEFAULT_GATEWAY, cors_origins: [] };
  if (typeof raw !== "object" || raw === null || Array.isArray(raw))
    return { gateway, errors: ["gateway must be an object"] };
  const r = raw as Record<string, unknown>;
  if (typeof r.host === "string" && IPV4.test(r.host)) gateway.host = r.host;
  else errors.push("host must be an IPv4 address");
  if (Number.isInteger(r.port) && (r.port as number) >= 1024 && (r.port as number) <= 65535)
    gateway.port = r.port as number;
  else errors.push("port must be between 1024 and 65535");
  if (r.autostart != null) {
    if (typeof r.autostart === "boolean") gateway.autostart = r.autostart;
    else errors.push("autostart must be true or false");
  }
  if (r.cors_origins != null) {
    const origins = r.cors_origins;
    const valid =
      Array.isArray(origins) &&
      origins.length <= 32 &&
      origins.every((o) => typeof o === "string" && /^https?:\/\/[A-Za-z0-9.-]+(:\d{1,5})?$/.test(o));
    if (valid) gateway.cors_origins = origins as string[];
    else errors.push("allowed origins must look like https://host:port, at most 32");
  }
  if (!isLoopbackHost(gateway.host) && keyCount === 0) {
    errors.push("create an API key before opening the endpoint beyond this machine");
  }
  return { gateway, errors };
}
