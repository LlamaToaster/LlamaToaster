// Builds DOM from markup trees (shared/markup.ts): createElement / createElementNS for
// elements, text nodes for text. No markup string is ever parsed, so the popup, the side
// panel and the content script have no innerHTML at all.
import type { MarkupNode } from "../../shared/markup";

const SVG_NS = "http://www.w3.org/2000/svg";
const XLINK_NS = "http://www.w3.org/1999/xlink";
const XMLNS_NS = "http://www.w3.org/2000/xmlns/";

/** Builds DOM nodes from a tree. Elements inside <svg> get the SVG namespace. */
export function toDom(node: MarkupNode, doc: Document = document, svg = false): Node {
  if (typeof node === "string") return doc.createTextNode(node);
  const inSvg = svg || node.tag === "svg";
  const el = inSvg ? doc.createElementNS(SVG_NS, node.tag) : doc.createElement(node.tag);
  for (const [k, v] of Object.entries(node.attrs ?? {})) {
    if (k === "xmlns") el.setAttributeNS(XMLNS_NS, k, v);
    else if (k.startsWith("xlink:")) el.setAttributeNS(XLINK_NS, k, v);
    else el.setAttribute(k, v);
  }
  for (const c of node.children ?? []) el.appendChild(toDom(c, doc, inSvg && node.tag !== "foreignObject"));
  return el;
}

/** Replaces el's children with the given trees. */
export function render(el: Element, ...nodes: MarkupNode[]): void {
  const doc = el.ownerDocument;
  const inSvg = el.namespaceURI === SVG_NS;
  el.replaceChildren(...nodes.map((n) => toDom(n, doc, inSvg)));
}
