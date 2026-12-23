import type { MailMessage } from "./mailer.js";
import { escapeHtml } from "./escapeHtml.js";

const SITE = "https://llamatoaster.com";
const SOURCE = "https://github.com/LlamaToaster/extension";
const PRIVACY = "https://github.com/LlamaToaster/extension/blob/main/store/PRIVACY_POLICY.md";

// The landing page's Toast colors (assets/site.css there). Mail clients drop
// CSS variables and web fonts, so the values are inlined and the fonts fall back.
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

const UPDATES = [
  "New versions of the extension",
  "A note when Optimize and Run are ready",
  "Closed-beta invites",
];

// The signup confirmation. It says who is writing and why, and shows the address
// the button leads to: a bare "confirm your email" link looks like phishing.
// The brand name is text, so it is there even while images are blocked.
export function confirmEmail(to: string, confirmUrl: string, unsubUrl: string): MailMessage {
  const why = "This address was entered on llamatoaster.com to get LlamaToaster updates. Confirm that it's yours and we'll add it to the list.";
  const ignore = "Ignore this email. Without your confirmation, the address isn't added to the list.";
  const what = "LlamaToaster shows whether an AI model will run on your computer before you download it. Free and open source.";
  const url = escapeHtml(confirmUrl);
  const link = (href: string, label: string) => `<a href="${href}" style="color:${C.text2};text-decoration:underline">${label}</a>`;

  return {
    to,
    subject: "Confirm your LlamaToaster updates",
    text:
      `LlamaToaster\n\nCONFIRM YOUR EMAIL\n\n${why}\n\n${confirmUrl}\n\nThe link works for 24 hours.\n\n` +
      `What you'll get:\n${UPDATES.map((u) => `- ${u}`).join("\n")}\n\n` +
      `Didn't sign up?\n${ignore}\n\n--\n${what}\n${SITE}\nPrivacy: ${PRIVACY}\nUnsubscribe: ${unsubUrl}\n`,
    html: `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<meta name="supported-color-schemes" content="dark">
<title>Confirm your LlamaToaster updates</title>
</head>
<body style="margin:0;padding:0;background:${C.page}">
<div style="display:none;max-height:0;overflow:hidden">One click to get LlamaToaster updates. The link works for 24 hours.</div>
<table ${TABLE} width="100%" bgcolor="${C.page}" style="background:${C.page}">
<tr><td align="center" style="padding:32px 16px">
<table ${TABLE} width="560" style="width:100%;max-width:560px;text-align:left">

<tr><td style="padding:0 0 20px">
<table ${TABLE}><tr>
<td style="padding-right:12px"><img src="${SITE}/assets/img/llama-88.png" width="44" height="44" alt="" style="display:block;border:0"></td>
<td style="${BODY};font-size:22px;font-weight:bold;color:${C.text}">Llama<span style="color:${C.amber}">Toaster</span></td>
</tr></table>
</td></tr>

<tr><td bgcolor="${C.surface}" style="background:${C.surface};border:1px solid ${C.line};border-radius:14px;padding:32px 28px;${BODY};font-size:17px;line-height:1.5;color:${C.text2}">
<h1 style="margin:0 0 14px;${DISPLAY};font-size:38px;line-height:1.05;font-weight:bold;color:${C.text}">Confirm your email</h1>
<p style="margin:0 0 24px">${why}</p>
<table ${TABLE}><tr><td bgcolor="${C.amber}" style="background:${C.amber};border-radius:3px;mso-padding-alt:15px 26px">
<a href="${url}" style="display:inline-block;padding:15px 26px;${DISPLAY};font-size:17px;line-height:1.2;font-weight:bold;letter-spacing:1.3px;text-transform:uppercase;text-decoration:none;color:${C.onAmber}">Confirm my email</a>
</td></tr></table>
<p style="margin:14px 0 0;font-size:15px;color:${C.muted}">The link works for 24 hours.</p>

<table ${TABLE} width="100%" style="margin-top:28px"><tr><td style="border-top:1px solid ${C.line};padding-top:24px;${BODY};font-size:16px;line-height:1.5;color:${C.text2}">
<p style="margin:0 0 10px;font-weight:bold;color:${C.text}">What you'll get</p>
<table ${TABLE}>
${UPDATES.map((u) => `<tr><td valign="top" style="padding:4px 12px 4px 0;font-size:16px;line-height:1.5;color:${C.amber}">&#9632;</td><td style="padding:4px 0;${BODY};font-size:16px;line-height:1.5;color:${C.text2}">${u}</td></tr>`).join("\n")}
</table>
<p style="margin:24px 0 4px;font-weight:bold;color:${C.text}">Didn't sign up?</p>
<p style="margin:0">${ignore}</p>
</td></tr></table>
</td></tr>

<tr><td style="padding:24px 4px 0;${BODY};font-size:14px;line-height:1.55;color:${C.muted}">
<p style="margin:0 0 4px">Button not working? Open this link:</p>
<p style="margin:0 0 20px;word-break:break-all">${link(url, url)}</p>
<p style="margin:0 0 8px">${what}</p>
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
