// The deck's stylesheet, with the palette from theme.mjs filled in.

import { ACCENT, BG, BORDER, FAINT, INK, MUTED, OK, PANEL_A, PANEL_B } from "./theme.mjs";

export const CSS = `
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: ${BG}; }
body {
  font-family: 'Segoe UI', 'Segoe UI Variable Text', 'Helvetica Neue', Arial, sans-serif;
  color: ${INK}; -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
}
.slide {
  position: relative; width: 1280px; height: 720px; overflow: hidden;
  padding: 58px 84px 88px;
  display: flex; flex-direction: column;
  page-break-after: always; break-after: page;
  background: ${BG};
}
.slide:last-child { page-break-after: auto; break-after: auto; }
body.preview .slide { display: none; }
body.preview .slide:target { display: flex; }
b { color: ${INK}; font-weight: 700; }
i.t { font-style: normal; font-family: Consolas, 'Cascadia Mono', monospace; color: ${ACCENT}; }

.bg-layer { position: absolute; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
.bg-glow { position: absolute; width: 840px; height: 840px; border-radius: 50%;
  background: radial-gradient(circle, rgba(124,92,255,0.16), transparent 62%); filter: blur(46px); }
.bg-glow.g-left { left: -220px; top: 40px; }
.bg-glow.g-right { right: -260px; top: 10px; }
.bg-glow.g-tr { right: -180px; top: -220px; }
.bg-glow.g-br { right: -240px; bottom: -260px; }
.bg-glow.g-center { left: 50%; top: 24%; transform: translateX(-50%); }

.shead { position: relative; z-index: 2; display: flex; flex-direction: column; gap: 13px; }
.kicker { display: flex; align-items: center; gap: 14px;
  font-family: 'Bahnschrift', 'Segoe UI', sans-serif; font-size: 14.5px; font-weight: 600;
  letter-spacing: 0.3em; text-transform: uppercase; color: ${ACCENT}; }
.kicker::before { content: ""; width: 30px; height: 2px; border-radius: 2px; background: ${ACCENT}; }
.headline { font-family: 'Bahnschrift', 'Segoe UI', sans-serif; font-weight: 600;
  font-size: 43px; line-height: 1.07; letter-spacing: -0.6px; max-width: 1140px; }

.sbody { position: relative; z-index: 2; flex: 1; display: flex; gap: 44px; margin-top: 24px; min-height: 0; }
.col { display: flex; flex-direction: column; justify-content: center; gap: 18px; min-width: 0; }

.card { background: linear-gradient(180deg, ${PANEL_A} 0%, ${PANEL_B} 100%);
  border: 1px solid ${BORDER}; border-radius: 18px; }
.chip { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap;
  padding: 6px 13px; border-radius: 999px; border: 1px solid #242C42; background: #13172A;
  font-size: 12.5px; font-weight: 600; color: #B9C2D8; }
.chip.vip { border-color: rgba(124,92,255,0.65); background: rgba(124,92,255,0.14); color: ${INK}; }
.chip .v { color: ${ACCENT}; font-weight: 700; }
.chip .ok { color: ${OK}; font-weight: 700; }

.pains { display: flex; flex-direction: column; gap: 26px; }
.pain { display: flex; gap: 15px; align-items: flex-start; }
.pn { flex: none; width: 42px; height: 42px; border-radius: 12px; margin-top: 1px;
  display: flex; align-items: center; justify-content: center;
  font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 17px;
  color: ${BG}; background: ${ACCENT}; }
.pain-body b { display: block; font-family: 'Bahnschrift', sans-serif; font-size: 19px;
  font-weight: 600; line-height: 1.16; color: ${INK}; }
.pain-body span { display: block; margin-top: 5px; font-size: 14px; color: ${MUTED}; line-height: 1.36; }

ul.list { list-style: none; display: flex; flex-direction: column; gap: 11px; }
ul.list li { position: relative; padding-left: 26px; font-size: 15.5px; line-height: 1.42; color: #C4CCDE; }
ul.list li::before { content: ""; position: absolute; left: 2px; top: 9px; width: 9px; height: 9px;
  border-radius: 3px; background: ${ACCENT}; }

.pfoot { position: absolute; left: 84px; right: 84px; bottom: 28px; z-index: 3;
  display: flex; justify-content: space-between; align-items: center;
  font-family: 'Bahnschrift', 'Segoe UI', sans-serif; font-size: 12px;
  letter-spacing: 0.14em; color: ${FAINT}; text-transform: uppercase; }
.pfoot .f-brand { font-weight: 700; letter-spacing: 0.22em; color: #39415A; }

/* 1 cover */
.slide.cover { align-items: center; justify-content: center; text-align: center; }
.cv-inner { position: relative; z-index: 2; display: flex; flex-direction: column; align-items: center; gap: 24px; }
.cv-tag { display: inline-flex; align-items: center; gap: 12px; padding: 9px 22px;
  border-radius: 999px; border: 1px solid #2A2F4A; background: rgba(124,92,255,0.08);
  font-family: 'Bahnschrift', sans-serif; font-size: 13.5px; font-weight: 600;
  letter-spacing: 0.26em; text-transform: uppercase; color: #B9C2D8; }
.cv-hero { display: flex; align-items: flex-start; justify-content: center; gap: 30px; }
.cvh { display: flex; flex-direction: column; align-items: center; gap: 6px; }
.cvh .n { font-family: 'Bahnschrift', sans-serif; font-weight: 300; font-size: 88px; line-height: 1;
  color: ${ACCENT}; font-feature-settings: 'tnum'; letter-spacing: -2px; white-space: nowrap; }
.cvh .l { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 14px;
  letter-spacing: 0.2em; text-transform: uppercase; color: ${MUTED}; }
.cv-sep { font-family: 'Bahnschrift', sans-serif; font-weight: 300; font-size: 52px; color: #2C3350;
  line-height: 1.5; }
.cv-brand .t1 { font-family: 'Bahnschrift', sans-serif; font-weight: 700; font-size: 30px;
  letter-spacing: 0.3em; text-transform: uppercase; color: ${INK}; }
.cv-brand .t1 b { color: ${ACCENT}; }
.cv-brand .t2 { margin-top: 10px; font-size: 19px; color: ${MUTED}; }
.cv-foot { font-size: 14.5px; color: ${FAINT}; max-width: 780px; line-height: 1.5; }

/* 2 catalog */
.sbody.catalog { gap: 40px; margin-top: 30px; }
.catalog .col-left { width: 52%; justify-content: center; gap: 16px; }
.catalog .col-right { width: 48%; justify-content: center; align-items: center; gap: 20px; }
.bignums { display: flex; flex-direction: column; gap: 13px; }
.bignum { display: flex; align-items: baseline; gap: 16px; }
.bignum .bn { flex: none; min-width: 205px; text-align: right; font-family: 'Bahnschrift', sans-serif;
  font-weight: 300; font-size: 42px; line-height: 1.05; color: ${ACCENT}; font-feature-settings: 'tnum'; }
.bignum .bl { font-size: 15.5px; line-height: 1.3; color: #C4CCDE; }
.bignum .bl b { color: ${INK}; }
.cat-wrap { position: relative; width: 100%; max-width: 430px; }
.cat-label { position: absolute; top: -28px; right: 0; z-index: 3; }
.catnote { font-size: 14px; line-height: 1.45; color: ${FAINT}; max-width: 430px; }
.catnote b { color: ${MUTED}; }
/* Family pill: hug its content instead of stretching with the flex column,
   and centre the wrapped names so the block reads as one label. */
.chip.archnames { align-self: center; max-width: 430px; white-space: normal;
  flex-wrap: wrap; justify-content: center; text-align: center;
  border-radius: 14px; line-height: 1.5; }

/* 3 configuration */
.sbody.config { gap: 40px; margin-top: 22px; }
.config .col-left { width: 47%; justify-content: center; gap: 20px; }
.config .col-right { width: 53%; justify-content: center; gap: 14px; }
.axisfield { display: flex; flex-wrap: wrap; gap: 8px; }
.axisfield .chip { font-size: 12px; padding: 5px 12px; }
.axeshead { display: flex; align-items: center; gap: 16px; }
.axeshead .ah-n { font-family: 'Bahnschrift', sans-serif; font-weight: 300; font-size: 60px;
  line-height: 1; color: ${ACCENT}; }
.axeshead .ah-t { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 19px;
  color: ${INK}; line-height: 1.2; }
.axeshead .ah-t span { display: block; font-family: 'Segoe UI', sans-serif; font-weight: 400;
  font-size: 13.5px; color: ${MUTED}; margin-top: 5px; }
.kicknote { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 19px;
  line-height: 1.35; color: ${INK}; }
.kicknote em { font-style: normal; color: ${ACCENT}; }
.kicknote b { color: ${INK}; }

/* 4 missing half */
.sbody.missing { margin-top: 24px; }
.missing .col-left { width: 50%; }
.missing .col-right { width: 50%; gap: 18px; }
.barpanel { padding: 20px 26px 18px; }
.barpanel .hp { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 14px; }
.barpanel .hp-t { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 14px;
  letter-spacing: 0.12em; text-transform: uppercase; color: ${MUTED}; }
.barpanel .hp-n { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 24px; color: ${INK}; }
.bars { display: flex; align-items: flex-end; gap: 13px; height: 72px; }
.bars .bar { flex: 1; border-radius: 5px 5px 2px 2px; background: currentColor; }
.zero-panel { padding: 22px 30px 24px; display: flex; align-items: center; gap: 28px; }
.zero-hero { font-family: 'Bahnschrift', sans-serif; font-weight: 300; font-size: 172px;
  line-height: 0.85; color: ${ACCENT}; font-feature-settings: 'tnum'; }
.zero-side { display: flex; flex-direction: column; gap: 10px; }
.zero-side .zs-t { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 17px;
  letter-spacing: 0.06em; color: ${INK}; line-height: 1.25; }
.zero-metrics { display: flex; flex-wrap: wrap; gap: 8px; }

/* 5 why now */
.sbody.why { gap: 48px; margin-top: 26px; }
.why .col-left { width: 47%; justify-content: center; }
.why .col-right { width: 53%; justify-content: center; gap: 18px; }
.xrow { display: flex; gap: 14px; align-items: flex-start; }
.xmark { flex: none; width: 32px; height: 32px; margin-top: 2px; border-radius: 10px;
  display: flex; align-items: center; justify-content: center; font-size: 15px;
  color: ${MUTED}; border: 1px solid ${BORDER}; background: ${PANEL_B}; }
.xbody { font-size: 16px; line-height: 1.4; color: #C4CCDE; }
.xbody b { color: ${INK}; }
.linepanel { padding: 24px 28px; }
.linepanel .lp-t { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 14px;
  letter-spacing: 0.14em; text-transform: uppercase; color: ${MUTED}; margin-bottom: 14px; }
.linepanel .lp-h { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 26px;
  color: ${INK}; line-height: 1.22; }
.linepanel .lp-h b { color: ${ACCENT}; }
.linepanel .lp-s { margin-top: 12px; font-size: 14.5px; color: ${MUTED}; line-height: 1.45; }
.linepanel .lp-bridge { margin-top: 14px; padding-left: 14px; border-left: 2px solid ${ACCENT};
  font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 17px;
  color: ${INK}; line-height: 1.35; }
.whychips { display: flex; flex-wrap: wrap; gap: 9px; }

/* 6 fix */
.sbody.fix { gap: 48px; margin-top: 26px; }
.fix .col-left { width: 41%; justify-content: center; gap: 20px; }
.fix .col-right { width: 59%; justify-content: center; gap: 18px; }
.pipe { display: flex; align-items: center; gap: 14px; }
.pipe-box { flex: 1; padding: 16px 18px; text-align: center; }
.pipe-box .pt { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 18px;
  letter-spacing: 0.1em; color: ${INK}; }
.pipe-box .pv { margin-top: 6px; font-size: 12.5px; color: ${MUTED}; line-height: 1.35; }
.pipe-arrow { flex: none; color: ${ACCENT}; font-size: 24px; line-height: 1; }
.profiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.prof { padding: 15px 13px 13px; text-align: center; position: relative; overflow: hidden; }
.prof::before { content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: ${ACCENT}; opacity: 0.85; }
.prof .pr-i { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 11px;
  letter-spacing: 0.18em; color: ${ACCENT}; line-height: 1; }
.profcap { font-size: 13.5px; line-height: 1.45; color: ${MUTED}; text-align: center; }
.prof .pr-t { margin-top: 7px; font-family: 'Bahnschrift', sans-serif; font-weight: 600;
  font-size: 15px; color: ${INK}; line-height: 1.15; }
.prof .pr-s { margin-top: 7px; font-size: 11.5px; color: ${FAINT}; line-height: 1.3; }
.cmdline { padding: 13px 18px; border-radius: 12px; background: ${PANEL_B};
  border: 1px solid ${BORDER}; font-family: Consolas, 'Cascadia Mono', monospace;
  font-size: 12.5px; color: #9FB0D8; white-space: nowrap; overflow: hidden; }
.cmdline b { color: ${OK}; font-weight: 600; }

/* 7 already built */
.sbody.built { display: flex; flex-direction: column; justify-content: center; gap: 22px; margin-top: 22px; }
.builtgrid { position: relative; z-index: 2; display: grid; grid-template-columns: repeat(3, 1fr);
  gap: 14px; }
.bcell { padding: 19px 20px 18px; display: flex; gap: 13px; align-items: flex-start; }
.bcell .bi { flex: none; width: 30px; height: 30px; border-radius: 9px; display: flex;
  align-items: center; justify-content: center; font-size: 13px;
  background: rgba(74,222,128,0.12); color: ${OK}; border: 1px solid rgba(74,222,128,0.3); }
.bcell .bt { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 16px;
  color: ${INK}; line-height: 1.15; }
.bcell .bs { margin-top: 5px; font-size: 12.5px; color: ${MUTED}; line-height: 1.35; }
.builtfoot { position: relative; z-index: 2; display: flex; align-items: center;
  justify-content: space-between; gap: 20px; }
.builtfoot .bf-t { font-size: 14.5px; color: ${FAINT}; line-height: 1.45; }
.builtfoot .bf-t b { color: ${MUTED}; }
.runstamp { flex: none; display: inline-flex; align-items: center; gap: 10px; padding: 9px 20px;
  border-radius: 999px; border: 1px solid rgba(74,222,128,0.55); background: rgba(74,222,128,0.08);
  font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 13px;
  letter-spacing: 0.18em; text-transform: uppercase; color: ${OK}; }

/* 8 trust */
.sbody.trust { gap: 46px; margin-top: 24px; }
.trust .col-left { width: 55%; justify-content: center; gap: 15px; }
.trust .col-right { width: 45%; justify-content: center; }
.checkrow { display: flex; gap: 14px; align-items: flex-start; }
.checkmark { flex: none; width: 25px; height: 25px; margin-top: 2px; border-radius: 8px;
  display: flex; align-items: center; justify-content: center; font-size: 13px; font-weight: 700;
  color: #0C2A16; background: ${OK}; }
.checkbody { font-size: 15px; line-height: 1.42; color: #C4CCDE; }
.checkbody b { color: ${INK}; }
.mock { position: relative; width: 100%; max-width: 450px; padding: 20px 24px 16px; }
.mock .mh { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 13px; }
.mock .mh .mt { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 17px; color: ${INK}; }
.mock .mh .ms { font-size: 12px; color: ${FAINT}; letter-spacing: 0.06em; }
.mrow { display: flex; justify-content: space-between; align-items: center;
  padding: 10px 14px; border-radius: 10px; margin-bottom: 7px;
  background: ${PANEL_B}; border: 1px solid ${BORDER}; }
.mrow .ml { font-size: 13.5px; color: ${MUTED}; }
.mrow .mv { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 18px; color: ${INK}; }
.mrow.good { border-color: rgba(74,222,128,0.4); }
.mrow.good .mv { color: ${OK}; }
.mrow.bad { border-color: rgba(124,92,255,0.45); }
.mrow.bad .ml { color: ${FAINT}; text-decoration: line-through; }
.mrow.bad .mv { color: ${FAINT}; }
.tag-rej { font-family: 'Bahnschrift', sans-serif; font-size: 11px; font-weight: 600;
  letter-spacing: 0.14em; color: ${ACCENT}; border: 1px solid rgba(124,92,255,0.6);
  padding: 3px 10px; border-radius: 999px; display: inline-block; }
.mfoot { display: flex; align-items: center; justify-content: space-between; margin-top: 12px; gap: 12px; }
.mhash { font-family: Consolas, 'Cascadia Mono', monospace; font-size: 11px;
  letter-spacing: 0.04em; color: ${FAINT}; }
.mhash b { color: ${OK}; font-weight: 600; }
.stamp { flex: none; width: 78px; height: 78px; border-radius: 50%; border: 3px solid ${OK}; opacity: 0.9;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 1px;
  transform: rotate(8deg); }
.stamp .st-v { font-family: 'Bahnschrift', sans-serif; font-weight: 700; font-size: 12px;
  letter-spacing: 0.12em; color: ${OK}; }
.stamp .st-s { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 9.5px;
  letter-spacing: 0.14em; color: ${OK}; opacity: 0.85; }

/* 9 where it sits */
.sbody.sits { display: flex; flex-direction: column; justify-content: center; margin-top: 20px; }
.ctable { position: relative; z-index: 2; width: 100%; border-collapse: separate;
  border-spacing: 0 8px; }
.ctable th { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 12px;
  letter-spacing: 0.16em; text-transform: uppercase; color: ${FAINT}; text-align: left;
  padding: 0 20px 6px; }
.ctable td { padding: 15px 20px; background: ${PANEL_B}; border-top: 1px solid ${BORDER};
  border-bottom: 1px solid ${BORDER}; font-size: 14.5px; color: #C4CCDE; vertical-align: middle; }
.ctable td:first-child { border-left: 1px solid ${BORDER}; border-radius: 12px 0 0 12px;
  font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 16px; color: ${INK}; width: 27%; }
.ctable td:last-child { border-right: 1px solid ${BORDER}; border-radius: 0 12px 12px 0; color: ${MUTED}; }
.ctable tr.us td { background: rgba(124,92,255,0.11); border-color: rgba(124,92,255,0.5); }
.ctable tr.us td:first-child { color: ${ACCENT}; }
.ctable tr.us td { color: ${INK}; }
.sitsfoot { position: relative; z-index: 2; margin-top: 16px;
  font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 21px; color: ${INK}; }
.sitsfoot b { color: ${ACCENT}; }

/* 8+9 combined (--variant combined) */
.sbody.trustsits { gap: 36px; margin-top: 20px; }
.trustsits .col-left { width: 46%; justify-content: center; gap: 16px; }
.trustsits .col-right { width: 54%; justify-content: center; gap: 12px; }
.trustpanel { padding: 20px 22px; display: flex; flex-direction: column; gap: 15px; }
.ts-t { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 12.5px;
  letter-spacing: 0.14em; text-transform: uppercase; color: ${MUTED}; }
.cs-check { display: flex; gap: 12px; align-items: flex-start; }
.cs-ck { flex: none; width: 24px; height: 24px; border-radius: 8px; margin-top: 1px;
  display: flex; align-items: center; justify-content: center; font-size: 12px;
  color: ${BG}; background: ${OK}; }
.cs-body { font-size: 12.5px; line-height: 1.42; color: #C4CCDE; }
.cs-t { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 12.5px;
  letter-spacing: 0.14em; text-transform: uppercase; color: ${MUTED}; }
.trustsits .ctable { margin-top: 0; }
.trustsits .ctable td { font-size: 12.5px; padding: 10px 14px; }
.trustsits .ctable td:first-child { font-size: 14px; width: 27%; }
.trustsits .ctable th { font-size: 10.5px; padding: 0 14px 5px; }
.trustsits .sitsfoot { font-size: 17px; margin-top: 10px; }

/* 10 ask */
/* The header stays left-aligned like every other slide; only the ask block
   below it centres, so slide 10 reads as the same deck rather than a poster. */
.awrap { position: relative; z-index: 2; flex: 1; display: flex; flex-direction: column;
  align-items: center; justify-content: center; gap: 28px; margin-top: 10px; }
.a-numrow { display: flex; align-items: baseline; gap: 24px; }
.a-one { font-family: 'Bahnschrift', sans-serif; font-weight: 300; font-size: 158px;
  line-height: 0.88; color: ${ACCENT}; font-feature-settings: 'tnum'; }
.a-lab { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 36px; color: ${INK}; }
.a-lab span { display: block; font-family: 'Segoe UI', sans-serif; font-weight: 400;
  font-size: 15.5px; color: ${MUTED}; margin-top: 8px; }
.a-urls { display: flex; gap: 14px; }
.a-url { display: inline-flex; align-items: center; gap: 10px; padding: 12px 26px;
  border-radius: 14px; border: 1px solid rgba(124,92,255,0.6); background: rgba(124,92,255,0.1);
  font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 22px; color: ${INK};
  text-decoration: none; }
.a-url .u { color: ${ACCENT}; }
.adirs { display: flex; gap: 16px; width: 100%; max-width: 1060px; }
.adir { flex: 1; padding: 16px 20px; }
.adir .ad-n { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 14px;
  color: ${ACCENT}; letter-spacing: 0.06em; }
.adir .ad-t { font-family: 'Bahnschrift', sans-serif; font-weight: 600; font-size: 16.5px;
  color: ${INK}; margin-top: 6px; line-height: 1.2; }
.adir .ad-s { font-size: 12.5px; color: ${MUTED}; margin-top: 6px; line-height: 1.4; }
`;
