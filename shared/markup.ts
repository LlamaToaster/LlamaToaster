// Markup as a tree of plain objects instead of strings.
//
// The extension builds its DOM from these trees with createElement/createElementNS
// and text nodes (extension/src/dom.ts), so no markup string is ever parsed into a page and text
// cannot turn into tags by mistake. Code that needs a string (the React client's
// dangerouslySetInnerHTML, tests) serializes the same tree (toMarkup), with every
// attribute and text escaped.

export type MarkupAttrs = Record<string, string | number | boolean | null | undefined>;

export interface MarkupElement {
  tag: string;
  attrs?: Record<string, string>;
  children?: MarkupNode[];
}

/** An element, or a text node (a plain string is text, never markup). */
export type MarkupNode = MarkupElement | string;

/** Builds an element. Attributes set to null, undefined or false are left out; true writes an empty value. */
export function h(
  tag: string,
  attrs?: MarkupAttrs | null,
  ...children: (MarkupNode | null | undefined | false)[]
): MarkupElement {
  const el: MarkupElement = { tag };
  if (attrs) {
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      out[k] = v === true ? "" : String(v);
    }
    if (Object.keys(out).length) el.attrs = out;
  }
  const kids = children.filter((c): c is MarkupNode => c != null && c !== false);
  if (kids.length) el.children = kids;
  return el;
}

const ESC: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const escape = (s: string) => s.replace(/[&<>"']/g, (c) => ESC[c]!);

/** Serializes a tree to markup, escaping all text and attribute values. */
export function toMarkup(node: MarkupNode | MarkupNode[]): string {
  if (Array.isArray(node)) return node.map(toMarkup).join("");
  if (typeof node === "string") return escape(node);
  const attrs = Object.entries(node.attrs ?? {})
    .map(([k, v]) => ` ${k}="${escape(v)}"`)
    .join("");
  const kids = node.children ? node.children.map(toMarkup).join("") : "";
  return kids || !VOID.has(node.tag) ? `<${node.tag}${attrs}>${kids}</${node.tag}>` : `<${node.tag}${attrs}>`;
}
const VOID = new Set(["br", "hr", "img", "input", "meta", "link", "wbr", "col", "area", "base", "source", "track"]);
