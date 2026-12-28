// Types and checks shared by the load and sampling settings (see daemonSettings.ts).

export type SettingValue = number | string | boolean;
export type SettingValues = Record<string, SettingValue>;

export interface BaseDef {
  key: string;
  label: string;
  help: string;
  /** Rendered behind "Show advanced". */
  advanced?: boolean;
}

export function checkNumber(
  label: string,
  raw: unknown,
  def: { kind: "int" | "float"; min: number; max: number }
): { value?: number; error?: string } {
  const n = typeof raw === "string" && raw.trim() !== "" ? Number(raw) : raw;
  if (typeof n !== "number" || !Number.isFinite(n)) return { error: `${label} must be a number` };
  if (def.kind === "int" && !Number.isInteger(n)) return { error: `${label} must be a whole number` };
  if (n < def.min || n > def.max) return { error: `${label} must be between ${def.min} and ${def.max}` };
  return { value: n };
}
