import type { MailMessage } from "./mailer.js";
import { escapeHtml } from "./escapeHtml.js";

const SITE = "https://llamatoaster.com";
const GITHUB = "https://github.com/LlamaToaster";
const PRIVACY = "https://github.com/LlamaToaster/LlamaToaster/blob/main/extension/store/PRIVACY_POLICY.md";
const STORE = "https://chromewebstore.google.com/detail/llamatoaster/lmgiomdgkifkclhigbnagcafibbegjmg";

// The landing page's Toast colors (assets/site.css there). Mail clients drop
// CSS variables, so the values are inlined. Few load web fonts (Apple Mail does,
// Gmail doesn't), so the rest get the closest system font.
const C = {
  page: "#13100c",
  surface: "#1b1611",
  line: "#3d3329",
  text: "#f4efe6",
  text2: "#d2c8b9",
  muted: "#ab9f8d",
  faint: "#8a7f70",
  amber: "#f5a623",
  onAmber: "#1a1305",
};
const BODY = "font-family:Barlow,'Segoe UI',Helvetica,Arial,sans-serif";
const DISPLAY = "font-family:'Barlow Condensed','Arial Narrow',Arial,sans-serif";
const TABLE = 'role="presentation" cellpadding="0" cellspacing="0" border="0"';

const FONTS = [
  ["Barlow", 400, "barlow-400"],
  ["Barlow", 600, "barlow-600"],
  ["Barlow Condensed", 600, "barlow-condensed-600"],
]
  .map(
    ([family, weight, file]) =>
      `@font-face{font-family:"${family}";font-weight:${weight};src:url("${SITE}/assets/fonts/${file}.woff2") format("woff2")}`
  )
  .join("\n");

// The signup confirmation. It says who is writing and why, and shows the address
// the button leads to: a bare "confirm your email" link looks like phishing.
// The brand name is text, so it is there even while images are blocked.
export function confirmEmail(to: string, confirmUrl: string, unsubUrl: string): MailMessage {
  const slogan = ["You can run AI on your hardware.", "Even if it's a toaster."];
  const why =
    "You signed up on llamatoaster.com. Confirm your email, and we'll write when the full app is ready or a new version is out. No spam.";
  const ignore = "The link works for 24 hours. Didn't sign up? Just ignore this email.";
  const meanwhile = "Meanwhile, the free browser extension shows which model and quant fit your machine.";
  const url = escapeHtml(confirmUrl);
  const link = (href: string, label: string) =>
    `<a href="${href}" style="color:${C.faint};text-decoration:none">${label}</a>`;
  // Mail clients turn a bare domain into a link of their own, in blue.
  const whyHtml = why.replace(
    "llamatoaster.com",
    `<a href="${SITE}" style="color:${C.amber};text-decoration:none">llamatoaster.com</a>`
  );
  const cell = (content: string) =>
    `<td align="center" style="${BODY};font-size:14px;line-height:1.4;white-space:nowrap">${content}</td>`;

  return {
    to,
    subject: "Confirm your LlamaToaster updates",
    text:
      `${slogan.join("\n")}\n\n${why}\n\nConfirm: ${confirmUrl}\n\n${ignore}\n\n` +
      `${meanwhile}\n${STORE}\n\n--\nLlamaToaster: ${SITE}\nGitHub: ${GITHUB}\nPrivacy: ${PRIVACY}\nUnsubscribe: ${unsubUrl}\n`,
    html: `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<meta name="supported-color-schemes" content="dark">
<title>Confirm your LlamaToaster updates</title>
<!--[if !mso]><!--><style>
${FONTS}
</style><!--<![endif]-->
</head>
<body style="margin:0;padding:0;background:${C.page}">
<div style="display:none;max-height:0;overflow:hidden">One click to get LlamaToaster updates. No spam.</div>
<table ${TABLE} width="100%" bgcolor="${C.page}" style="background:${C.page}">
<tr><td align="center" style="padding:32px 16px">
<table ${TABLE} width="560" style="width:100%;max-width:560px;text-align:left">

<tr><td style="padding:0 0 20px">
<table ${TABLE}><tr>
<td style="padding-right:12px"><img src="${SITE}/assets/img/llama-88.png" width="44" height="44" alt="" style="display:block;border:0"></td>
<td style="${BODY};font-size:22px;line-height:1.2;font-weight:600;color:${C.text}">Llama<span style="color:${C.amber}">Toaster</span></td>
</tr></table>
</td></tr>

<tr><td bgcolor="${C.surface}" style="background:${C.surface};border:1px solid ${C.line};border-radius:14px;padding:32px 28px;${BODY};font-size:17px;line-height:1.5;color:${C.text2}">
<h1 style="margin:0 0 16px;${DISPLAY};font-size:36px;line-height:1.05;font-weight:600;color:${C.text}">${slogan.join("<br>")}</h1>
<p style="margin:0 0 24px">${whyHtml}</p>
<table ${TABLE}><tr><td bgcolor="${C.amber}" style="background:${C.amber};border-radius:3px;mso-padding-alt:15px 26px">
<a href="${url}" style="display:inline-block;padding:15px 26px;${DISPLAY};font-size:17px;line-height:1.2;font-weight:600;letter-spacing:1.3px;text-transform:uppercase;text-decoration:none;color:${C.onAmber}">Confirm my email</a>
</td></tr></table>
<p style="margin:14px 0 0;font-size:15px;color:${C.muted}">${ignore}</p>

<table ${TABLE} width="100%" style="margin-top:28px"><tr><td style="border-top:1px solid ${C.line};padding-top:24px;${BODY};font-size:16px;line-height:1.5;color:${C.text2}">
<p style="margin:0 0 16px;font-size:17px;color:${C.text}">${meanwhile}</p>
<table ${TABLE}><tr><td style="border:2px solid ${C.amber};border-radius:3px;mso-padding-alt:13px 24px">
<a href="${STORE}" style="display:inline-block;padding:13px 24px;${DISPLAY};font-size:17px;line-height:1.2;font-weight:600;letter-spacing:1.3px;text-transform:uppercase;text-decoration:none;color:${C.amber}">Add to browser</a>
</td></tr></table>
</td></tr></table>
</td></tr>

<tr><td align="center" style="padding:24px 0 0;text-align:center;${BODY};font-size:14px;line-height:1.55;color:${C.faint}">
<p style="margin:0 0 4px">Button not working? Open this link:</p>
<p style="margin:0 0 24px;word-break:break-all">${link(url, url)}</p>
<table ${TABLE} width="460" align="center" style="width:100%;max-width:460px;margin:0 auto"><tr>
${cell(link(SITE, "LlamaToaster.com"))}
${cell(link(GITHUB, `<img src="${SITE}/assets/img/github-32.png" width="16" height="16" alt="" style="border:0;vertical-align:-3px;margin-right:6px">GitHub`))}
${cell(link(PRIVACY, "Privacy"))}
${cell(link(escapeHtml(unsubUrl), "Unsubscribe"))}
</tr></table>
</td></tr>

</table>
</td></tr>
</table>
</body>
</html>`,
    headers: {
      "List-Unsubscribe": `<${unsubUrl}>`,
      "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
    },
  };
}
