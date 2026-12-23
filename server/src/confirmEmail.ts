import type { MailMessage } from "./mailer.js";
import { escapeHtml } from "./escapeHtml.js";

const SITE = "https://llamatoaster.com";
const SOURCE = "https://github.com/LlamaToaster/extension";
const PRIVACY = "https://github.com/LlamaToaster/extension/blob/main/store/PRIVACY_POLICY.md";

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
  .map(([family, weight, file]) => `@font-face{font-family:"${family}";font-weight:${weight};src:url("${SITE}/assets/fonts/${file}.woff2") format("woff2")}`)
  .join("\n");

// The signup confirmation. It says who is writing and why, and shows the address
// the button leads to: a bare "confirm your email" link looks like phishing.
// The brand name is text, so it is there even while images are blocked.
export function confirmEmail(to: string, confirmUrl: string, unsubUrl: string): MailMessage {
  const slogan = "Pick the right slice. Set the right heat.";
  const why = "This address was entered on llamatoaster.com to get LlamaToaster updates. Confirm that it's yours and I'll add it to the list.";
  const noSpam = "I just want to tell you when the full app is ready to use, and when there's a new version worth having.";
  const meanwhile = "Stop guessing which model and quant to pick for your local AI. The free browser extension marks what fits your machine, right on Hugging Face.";
  const ignore = "Ignore this email. Without your confirmation, the address isn't added to the list.";
  const url = escapeHtml(confirmUrl);
  const link = (href: string, label: string) => `<a href="${href}" style="color:${C.text2};text-decoration:underline">${label}</a>`;

  return {
    to,
    subject: "Confirm your LlamaToaster updates",
    text:
      `LlamaToaster\n${slogan}\n\nCONFIRM YOUR EMAIL\n\n${why}\n\n${confirmUrl}\n\nThe link works for 24 hours.\n\n` +
      `No spam\n${noSpam}\nEvgeni, LlamaToaster\n\n` +
      `Meanwhile\n${meanwhile}\n${STORE}\n\n` +
      `Didn't sign up?\n${ignore}\n\n--\n${SITE}\nPrivacy: ${PRIVACY}\nUnsubscribe: ${unsubUrl}\n`,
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
<div style="display:none;max-height:0;overflow:hidden">One click to get LlamaToaster updates. The link works for 24 hours.</div>
<table ${TABLE} width="100%" bgcolor="${C.page}" style="background:${C.page}">
<tr><td align="center" style="padding:32px 16px">
<table ${TABLE} width="560" style="width:100%;max-width:560px;text-align:left">

<tr><td style="padding:0 0 20px">
<table ${TABLE}><tr>
<td style="padding-right:12px"><img src="${SITE}/assets/img/llama-88.png" width="44" height="44" alt="" style="display:block;border:0"></td>
<td style="${BODY};font-size:22px;line-height:1.2;font-weight:600;color:${C.text}">Llama<span style="color:${C.amber}">Toaster</span><br><span style="${DISPLAY};font-size:17px;color:${C.amber}">${slogan}</span></td>
</tr></table>
</td></tr>

<tr><td bgcolor="${C.surface}" style="background:${C.surface};border:1px solid ${C.line};border-radius:14px;padding:32px 28px;${BODY};font-size:17px;line-height:1.5;color:${C.text2}">
<h1 style="margin:0 0 14px;${DISPLAY};font-size:38px;line-height:1.05;font-weight:600;color:${C.text}">Confirm your email</h1>
<p style="margin:0 0 24px">${why}</p>
<table ${TABLE}><tr><td bgcolor="${C.amber}" style="background:${C.amber};border-radius:3px;mso-padding-alt:15px 26px">
<a href="${url}" style="display:inline-block;padding:15px 26px;${DISPLAY};font-size:17px;line-height:1.2;font-weight:600;letter-spacing:1.3px;text-transform:uppercase;text-decoration:none;color:${C.onAmber}">Confirm my email</a>
</td></tr></table>
<p style="margin:14px 0 0;font-size:15px;color:${C.muted}">The link works for 24 hours.</p>

<table ${TABLE} width="100%" style="margin-top:28px"><tr><td style="border-top:1px solid ${C.line};padding-top:24px;${BODY};font-size:16px;line-height:1.5;color:${C.text2}">
<p style="margin:0 0 4px;font-weight:600;color:${C.text}">No spam</p>
<p style="margin:0 0 4px">${noSpam}</p>
<p style="margin:0;color:${C.muted}">Evgeni, LlamaToaster</p>
<p style="margin:24px 0 4px;font-weight:600;color:${C.text}">Meanwhile</p>
<p style="margin:0 0 14px">${meanwhile}</p>
<table ${TABLE}><tr><td style="border:1px solid ${C.line};border-radius:3px;mso-padding-alt:11px 20px">
<a href="${STORE}" style="display:inline-block;padding:11px 20px;${DISPLAY};font-size:15px;line-height:1.2;font-weight:600;letter-spacing:1.2px;text-transform:uppercase;text-decoration:none;color:${C.text}">Add to browser</a>
</td></tr></table>
<p style="margin:24px 0 4px;font-weight:600;color:${C.text}">Didn't sign up?</p>
<p style="margin:0">${ignore}</p>
</td></tr></table>
</td></tr>

<tr><td style="padding:24px 4px 0;${BODY};font-size:14px;line-height:1.55;color:${C.muted}">
<p style="margin:0 0 4px">Button not working? Open this link:</p>
<p style="margin:0 0 20px;word-break:break-all">${link(url, url)}</p>
<p style="margin:0">${link(SITE, "llamatoaster.com")} &nbsp;&middot;&nbsp; ${link(SOURCE, "GitHub")} &nbsp;&middot;&nbsp; ${link(PRIVACY, "Privacy")} &nbsp;&middot;&nbsp; ${link(escapeHtml(unsubUrl), "Unsubscribe")}</p>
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
