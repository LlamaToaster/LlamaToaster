// Turns one of the extension's own SVG files into a markup tree (shared/markup.ts) at
// build time, so the page code builds it with createElementNS instead of parsing a
// string. It reads only plain elements and attributes, which is all icons/*.svg use:
// comments and whitespace between tags are dropped, anything else is an error.

const TAG = /<\/?([A-Za-z][\w:-]*)((?:\s+[\w:-]+\s*=\s*"[^"]*")*)\s*(\/?)>/y;
const ATTR = /([\w:-]+)\s*=\s*"([^"]*)"/g;
const ENTITY = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'" };
const decode = (s) => s.replace(/&(amp|lt|gt|quot|apos);/g, (_, e) => ENTITY[e]);

export function svgTree(source) {
  const src = source
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<\?xml[^>]*\?>/, "")
    .trim();
  const root = { children: [] };
  const stack = [root];
  let i = 0;
  while (i < src.length) {
    if (src[i] !== "<") {
      const end = src.indexOf("<", i);
      const text = src.slice(i, end < 0 ? src.length : end);
      if (text.trim()) (stack.at(-1).children ??= []).push(decode(text));
      i = end < 0 ? src.length : end;
      continue;
    }
    TAG.lastIndex = i;
    const m = TAG.exec(src);
    if (!m) throw new Error(`svgTree: can't read the markup at "${src.slice(i, i + 40)}"`);
    i = TAG.lastIndex;
    const [whole, tag, attrText, selfClose] = m;
    if (whole.startsWith("</")) {
      const open = stack.pop();
      if (open.tag !== tag) throw new Error(`svgTree: </${tag}> closes <${open.tag}>`);
      continue;
    }
    const el = { tag };
    for (const [, k, v] of attrText.matchAll(ATTR)) (el.attrs ??= {})[k] = decode(v);
    (stack.at(-1).children ??= []).push(el);
    if (!selfClose) stack.push(el);
  }
  if (stack.length !== 1) throw new Error(`svgTree: <${stack.at(-1).tag}> is never closed`);
  if (root.children.length !== 1 || root.children[0].tag !== "svg")
    throw new Error("svgTree: expected a single <svg> root");
  return root.children[0];
}
