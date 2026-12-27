import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { MarkdownMessage } from "./MarkdownMessage";

describe("MarkdownMessage", () => {
  it("shows a reply's image as a link instead of loading it", () => {
    const { container } = render(<MarkdownMessage content={"See ![the chart](https://example.com/x.png?q=secret)"} />);
    expect(container.querySelector("img")).toBeNull();
    const link = screen.getByRole("link", { name: "the chart" });
    expect(link.getAttribute("href")).toBe("https://example.com/x.png?q=secret");
    expect(link.getAttribute("rel")).toBe("noopener noreferrer");
  });

  it("labels an image with no alt text", () => {
    render(<MarkdownMessage content={"![](https://example.com/x.png)"} />);
    expect(screen.getByRole("link", { name: "image" })).toBeTruthy();
  });

  it("drops a javascript: image URL", () => {
    const { container } = render(<MarkdownMessage content={"![x](javascript:alert(1))"} />);
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector('a[href^="javascript"]')).toBeNull();
  });

  it("still renders ordinary links", () => {
    render(<MarkdownMessage content={"[docs](https://example.com/docs)"} />);
    expect(screen.getByRole("link", { name: "docs" }).getAttribute("href")).toBe("https://example.com/docs");
  });
});
