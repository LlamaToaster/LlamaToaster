import { describe, expect, it } from "vitest";
import { fromExtensionPage, fromHfPage } from "./senders";

const ID = "abcdefghijklmnopabcdefghijklmnop";
const ORIGIN = `chrome-extension://${ID}/`;

describe("fromExtensionPage", () => {
  it("takes the popup, the side panel and Firefox's sidebar", () => {
    expect(fromExtensionPage({ id: ID, url: `${ORIGIN}popup.html` }, ID, ORIGIN)).toBe(true);
    expect(fromExtensionPage({ id: ID, url: `${ORIGIN}panel.html` }, ID, ORIGIN)).toBe(true);
    const moz = "moz-extension://6b1c3f0e-0000-4000-8000-000000000000/";
    expect(
      fromExtensionPage(
        { id: "extension@llamatoaster.com", url: `${moz}panel.html` },
        "extension@llamatoaster.com",
        moz
      )
    ).toBe(true);
  });

  it("refuses the content script, another extension and a sender without a URL", () => {
    expect(fromExtensionPage({ id: ID, url: "https://huggingface.co/org/model" }, ID, ORIGIN)).toBe(false);
    expect(fromExtensionPage({ id: "other", url: `${ORIGIN}popup.html` }, ID, ORIGIN)).toBe(false);
    expect(fromExtensionPage({ id: ID }, ID, ORIGIN)).toBe(false);
    expect(fromExtensionPage(undefined, ID, ORIGIN)).toBe(false);
  });
});

describe("fromHfPage", () => {
  it("takes the content script on huggingface.co", () => {
    expect(fromHfPage({ id: ID, url: "https://huggingface.co/unsloth/Qwen3-8B-GGUF" }, ID)).toBe(true);
  });

  it("refuses other origins, look-alike hosts and other extensions", () => {
    expect(fromHfPage({ id: ID, url: `${ORIGIN}popup.html` }, ID)).toBe(false);
    expect(fromHfPage({ id: ID, url: "https://huggingface.co.example.com/x" }, ID)).toBe(false);
    expect(fromHfPage({ id: ID, url: "http://huggingface.co/x" }, ID)).toBe(false);
    expect(fromHfPage({ id: "other", url: "https://huggingface.co/x" }, ID)).toBe(false);
    expect(fromHfPage({ id: ID, url: "not a url" }, ID)).toBe(false);
    expect(fromHfPage(undefined, ID)).toBe(false);
  });
});
