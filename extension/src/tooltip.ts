// The hover text on a quant's mark. By default it is the one-line headline,
// which ends with the MTP note. With "More details" on (the popup's checkbox and
// the page's), the tooltip shows the verdict, the model and the context, and a
// table of where the memory goes (tipTable).
import { gbCell, type FitAnswer, type FitRow, type FitTable } from "./fit";

export function tipText(answer: Pick<FitAnswer, "headline" | "details">, moreDetails: boolean): string {
  return moreDetails && answer.details.length > 0 ? [answer.headline, ...answer.details].join("\n") : answer.headline;
}

function el<K extends keyof HTMLElementTagNameMap>(
  doc: Document,
  tag: K,
  className?: string,
  text?: string
): HTMLElementTagNameMap[K] {
  const e = doc.createElement(tag);
  if (className) e.className = className;
  if (text != null) e.textContent = text;
  return e;
}

/**
 * The detailed tooltip, built from text nodes only:
 *
 *   Partial GPU offload
 *   Model    49 layers + output · no MTP head
 *   Context  262,144 tokens
 *             VRAM   RAM  Total
 *   Layers      36    14     50
 *   GiB───────────────────────
 *   Weights    0.5  10.1   10.6
 *   ...
 *   Used       6.9  12.4   19.3
 *   Limit      8.0  31.9
 */
export function tipTable(doc: Document, verdict: string, t: FitTable): HTMLElement {
  const root = el(doc, "div", "lt-tip-detail");
  root.append(el(doc, "div", "lt-tip-verdict", verdict));
  const facts = el(doc, "div", "lt-tip-facts");
  for (const [k, v] of [["Model", t.model], ["Context", t.context], ...(t.notes ?? [])])
    facts.append(el(doc, "span", "lt-tip-k", k), el(doc, "span", undefined, v));
  root.append(facts);

  const table = el(doc, "table", "lt-tip-table");
  const head = el(doc, "tr", "lt-tip-head");
  head.append(el(doc, "th"));
  for (const c of t.cols) head.append(el(doc, "th", undefined, c));
  table.append(head);

  const addRow = (r: FitRow, cls: string | undefined, fmt: (v: number | null) => string) => {
    const tr = el(doc, "tr", cls);
    tr.append(el(doc, "th", undefined, r.label));
    r.cells.forEach((v, i) =>
      tr.append(el(doc, "td", undefined, i < t.cols.length && (v != null || r !== t.limit) ? fmt(v) : ""))
    );
    table.append(tr);
  };
  for (const r of t.counts) addRow(r, undefined, (v) => (v == null ? "—" : String(v)));
  const gbRule = el(doc, "tr", "lt-tip-rule");
  const gbCellEl = el(doc, "td", "lt-tip-unit", "GiB");
  gbCellEl.colSpan = t.cols.length + 1;
  gbRule.append(gbCellEl);
  table.append(gbRule);
  for (const r of t.memory) addRow(r, undefined, gbCell);
  addRow(t.used, "lt-tip-used", gbCell);
  addRow(t.limit, "lt-tip-limit", gbCell);
  root.append(table);
  return root;
}
