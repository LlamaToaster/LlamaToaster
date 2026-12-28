import { describe, expect, it } from "vitest";
import { allowlistOnlyDefault, authEnabled, checkAuthConfig } from "./auth-config.js";

describe("authEnabled", () => {
  it("accepts true/false in any case and rejects anything else", () => {
    for (const v of ["true", "True", " TRUE ", "1"]) expect(authEnabled({ AUTH_ENABLED: v })).toBe(true);
    for (const v of ["false", "0", "", undefined]) expect(authEnabled({ AUTH_ENABLED: v })).toBe(false);
    expect(() => authEnabled({ AUTH_ENABLED: "ture" })).toThrow(/AUTH_ENABLED/);
  });
});

describe("allowlistOnlyDefault", () => {
  it("is on unless explicitly switched off", () => {
    expect(allowlistOnlyDefault({})).toBe(true);
    expect(allowlistOnlyDefault({ ALLOWLIST_ONLY: "" })).toBe(true);
    expect(allowlistOnlyDefault({ ALLOWLIST_ONLY: "false" })).toBe(false);
    expect(() => allowlistOnlyDefault({ ALLOWLIST_ONLY: "no" })).toThrow(/ALLOWLIST_ONLY/);
  });
});

describe("checkAuthConfig", () => {
  it("refuses a public URL without a login", () => {
    expect(() => checkAuthConfig({ PUBLIC_URL: "https://example.com" })).toThrow(/open to everyone/);
    expect(() => checkAuthConfig({ PUBLIC_URL: "https://example.com", AUTH_ENABLED: "false" })).toThrow();
    expect(() => checkAuthConfig({ ADMIN_PUBLIC_URL: "https://supervise.example.com" })).toThrow();
    expect(checkAuthConfig({ PUBLIC_URL: "https://example.com", AUTH_ENABLED: "True" }).enabled).toBe(true);
  });

  it("refuses a non-loopback bind unless no-login was asked for", () => {
    expect(() => checkAuthConfig({ BIND_HOST: "0.0.0.0" })).toThrow(/BIND_HOST/);
    expect(checkAuthConfig({ BIND_HOST: "100.64.0.1", AUTH_ENABLED: "false" })).toEqual({
      enabled: false,
      offByOmission: false,
    });
  });

  it("still starts locally with nothing set", () => {
    expect(checkAuthConfig({})).toEqual({ enabled: false, offByOmission: true });
    expect(checkAuthConfig({ PUBLIC_URL: "http://localhost:3000", BIND_HOST: "127.0.0.1" }).offByOmission).toBe(true);
  });

  it("stops on a typo in ALLOWLIST_ONLY", () => {
    expect(() => checkAuthConfig({ AUTH_ENABLED: "true", ALLOWLIST_ONLY: "yes" })).toThrow(/ALLOWLIST_ONLY/);
  });
});
