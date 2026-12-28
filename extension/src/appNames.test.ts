import { describe, expect, it } from "vitest";
import { appLabel, mergeApps } from "./appNames";

describe("appLabel", () => {
  it("names the app a helper process belongs to", () => {
    expect(appLabel("Brave Browser Helper (Aperitif Renderer)")).toBe("Brave Browser");
    expect(appLabel("Claude Helper")).toBe("Claude");
    expect(appLabel("Claude Helper (Renderer)")).toBe("Claude");
    expect(appLabel("Google Chrome Helper (GPU)")).toBe("Google Chrome");
  });
  it("names processes that say nothing about their app", () => {
    expect(appLabel("com.apple.WebKit.WebContent")).toBe("Safari / WebKit");
    expect(appLabel("plugin-container")).toBe("Firefox");
    expect(appLabel("firefox")).toBe("Firefox");
  });
  it("drops the Apple bundle prefix and leaves other names alone", () => {
    expect(appLabel("com.apple.Virtualization.VirtualMachine")).toBe("Virtualization.VirtualMachine");
    expect(appLabel("claude")).toBe("claude");
    expect(appLabel("Slack")).toBe("Slack");
  });
});

describe("mergeApps", () => {
  it("adds up an app's processes within a list", () => {
    const r = mergeApps([
      { name: "firefox", mib: 500 },
      { name: "plugin-container", mib: 1900 },
      { name: "Claude", mib: 450 },
      { name: "Claude Helper", mib: 700 },
    ]);
    expect(r).toEqual([
      { name: "Firefox", mib: 2400 },
      { name: "Claude", mib: 1150 },
    ]);
  });
  it("takes the larger figure across lists, not the sum", () => {
    const r = mergeApps(
      [{ name: "Brave Browser Helper", mib: 1000 }],
      [
        { name: "Brave Browser", mib: 1500 },
        { name: "WindowServer", mib: 300 },
      ]
    );
    expect(r).toEqual([
      { name: "Brave Browser", mib: 1500 },
      { name: "WindowServer", mib: 300 },
    ]);
  });
  it("copes with a missing list", () => {
    expect(mergeApps(null, undefined)).toEqual([]);
  });
});
