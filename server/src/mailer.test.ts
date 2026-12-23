import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveMailFrom, sendMail } from "./mailer.js";

const DEFAULT = "Evgeni // LlamaToaster <toast@llamatoaster.com>";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe("resolveMailFrom", () => {
  it("drops quotes around the whole value only", () => {
    expect(resolveMailFrom('"Toast <a@example.com>"')).toBe("Toast <a@example.com>");
    expect(resolveMailFrom("'a@example.com'")).toBe("a@example.com");
    expect(resolveMailFrom('"Toast" <a@example.com>')).toBe('"Toast" <a@example.com>');
  });

  it("falls back to the default when empty", () => {
    expect(resolveMailFrom("")).toBe(DEFAULT);
    expect(resolveMailFrom('""')).toBe(DEFAULT);
  });

  it("gives Brevo a valid sender for a quoted MAIL_FROM", async () => {
    const fetchMock = vi.fn(async (_url: string, _init: RequestInit) => new Response("{}", { status: 201 }));
    vi.stubGlobal("fetch", fetchMock);
    vi.stubEnv("BREVO_API_KEY", "test");
    vi.stubEnv("MAIL_FROM", `"${DEFAULT}"`);

    await sendMail({ to: "a@example.com", subject: "s", text: "t" });

    const body = JSON.parse(String(fetchMock.mock.calls[0]![1].body));
    expect(body.sender).toEqual({ name: "Evgeni // LlamaToaster", email: "toast@llamatoaster.com" });
  });
});
