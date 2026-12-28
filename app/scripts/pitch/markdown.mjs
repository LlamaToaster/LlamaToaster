// Reading the deck's Markdown source: escaping, inline marks and slides.

export const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

export function inline(s) {
  return esc(s)
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/`([^`]+)`/g, '<i class="t">$1</i>');
}

// One slide's raw lines -> the fields every renderer reads. `##` is the
// kicker (the small violet eyebrow), `###` the headline; everything else is
// a paragraph, a bullet, or a table row, in source order.
export function extract(raw) {
  const o = { kicker: "", headline: "", paras: [], bullets: [], table: [], sections: [] };
  let section = null;
  for (const rawLine of raw) {
    const l = rawLine.trim();
    if (!l || l.startsWith("<!--")) continue;
    if (l.startsWith("### ")) {
      const t = l.slice(4).trim();
      if (!o.headline) o.headline = t;
      else {
        section = { title: t, lines: [] };
        o.sections.push(section);
      }
      continue;
    }
    if (l.startsWith("## ")) {
      o.kicker = l.slice(3).trim();
      continue;
    }
    if (l.startsWith("|") && l.endsWith("|")) {
      o.table.push(
        l
          .split("|")
          .slice(1, -1)
          .map((c) => c.trim())
      );
      continue;
    }
    if (l.startsWith("- ")) {
      o.bullets.push(l.slice(2).trim());
      continue;
    }
    if (section) section.lines.push(l);
    else o.paras.push(l);
  }
  return o;
}

export function parseSlides(md) {
  const slides = [];
  let cur = [];
  const flush = () => {
    if (cur.length) slides.push(cur);
    cur = [];
  };
  for (const line of md.split(/\r?\n/)) {
    if (line.trim() === "---") {
      flush();
      continue;
    }
    cur.push(line);
  }
  flush();
  return slides.filter((s) => s.some((l) => l.trim() !== ""));
}
