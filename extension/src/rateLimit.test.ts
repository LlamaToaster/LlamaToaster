import { describe, expect, it } from "vitest";
import { isRateLimitMessage, rateLimitError, rateLimitMessage, rateLimitWaitSeconds, waitSpan } from "./rateLimit";

const h = (o: Record<string, string>) => new Headers(o);
const NOW = Date.UTC(2026, 11, 14, 12, 0, 0);

describe("rateLimitWaitSeconds", () => {
  it("reads Hugging Face's RateLimit header", () => {
    expect(rateLimitWaitSeconds(h({ ratelimit: '"api";r=0;t=298' }), NOW)).toBe(298);
  });
  it("prefers Retry-After in seconds", () => {
    expect(rateLimitWaitSeconds(h({ "retry-after": "42", ratelimit: '"api";r=0;t=298' }), NOW)).toBe(42);
  });
  it("reads Retry-After as a date", () => {
    expect(rateLimitWaitSeconds(h({ "retry-after": new Date(NOW + 90_000).toUTCString() }), NOW)).toBe(90);
  });
  it("is null when the reply doesn't say", () => {
    expect(rateLimitWaitSeconds(h({}), NOW)).toBeNull();
    expect(rateLimitWaitSeconds(h({ ratelimit: '"api";r=0' }), NOW)).toBeNull();
  });
});

describe("waitSpan", () => {
  it("rounds seconds up to the next 10", () => {
    expect(waitSpan(0)).toBe("10 sec");
    expect(waitSpan(1)).toBe("10 sec");
    expect(waitSpan(10)).toBe("10 sec");
    expect(waitSpan(11)).toBe("20 sec");
    expect(waitSpan(35)).toBe("40 sec");
    expect(waitSpan(50)).toBe("50 sec");
  });
  it("rounds up to whole minutes from a minute on", () => {
    expect(waitSpan(51)).toBe("1 min");
    expect(waitSpan(60)).toBe("1 min");
    expect(waitSpan(61)).toBe("2 min");
    expect(waitSpan(298)).toBe("5 min");
    expect(waitSpan(300)).toBe("5 min");
  });
});

describe("rateLimitMessage", () => {
  it("says to try later without a wait time", () => {
    expect(rateLimitMessage(null)).toBe("Hugging Face rate limit hit. Try again later.");
  });
  it("gives minutes, rounded up", () => {
    expect(rateLimitMessage(298)).toBe("Hugging Face rate limit hit. Try again in about 5 min.");
  });
  it("gives seconds under a minute", () => {
    expect(rateLimitMessage(33)).toBe("Hugging Face rate limit hit. Try again in about 40 sec.");
  });
  it("is recognised as a rate-limit message", () => {
    expect(isRateLimitMessage(rateLimitError(h({ ratelimit: '"api";r=0;t=10' }), NOW))).toBe(true);
    expect(isRateLimitMessage("HTTP 500")).toBe(false);
  });
});
