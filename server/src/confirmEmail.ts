import type { MailMessage } from "./mailer.js";
import { escapeHtml } from "./escapeHtml.js";

// The signup confirmation. It says who is writing and why, and shows the address
// the button leads to: a bare "confirm your email" link looks like phishing.
export function confirmEmail(to: string, confirmUrl: string, unsubUrl: string): MailMessage {
  const why = "This address was entered on llamatoaster.com to get LlamaToaster updates: new versions and closed-beta invites.";
  const what = "LlamaToaster shows whether an AI model will run on your computer before you download it.";
  const ignore = "The link works for 24 hours. If this wasn't you, ignore this email and we won't add you to the list.";
  const url = escapeHtml(confirmUrl);

  return {
    to,
    subject: "Confirm your LlamaToaster updates",
    text:
      `Hi,\n\n${why}\n\nTo confirm it's yours, open this link:\n${confirmUrl}\n\n${ignore}\n\n` +
      `${what}\nhttps://llamatoaster.com\n\nUnsubscribe: ${unsubUrl}\n`,
    // Mail clients drop stylesheets and modern layout: inline styles and a table only.
    html: `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Confirm your LlamaToaster updates</title>
</head>
<body style="margin:0;padding:0;background:#f6f3ee">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f6f3ee">
<tr><td align="center" style="padding:24px 12px">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:520px;background:#ffffff;border:1px solid #e4dccf;border-radius:12px">
<tr><td style="padding:28px;font-family:Arial,Helvetica,sans-serif;font-size:16px;line-height:1.5;color:#2a231a">
<p style="margin:0 0 20px;font-size:18px;font-weight:bold">LlamaToaster</p>
<h1 style="margin:0 0 12px;font-size:22px;line-height:1.3">Confirm your email</h1>
<p style="margin:0 0 20px">${why}</p>
<table role="presentation" cellpadding="0" cellspacing="0"><tr><td style="background:#e89b3c;border-radius:8px">
<a href="${url}" style="display:inline-block;padding:12px 20px;color:#13100c;font-weight:bold;text-decoration:none">Confirm my email</a>
</td></tr></table>
<p style="margin:20px 0 6px;font-size:14px;color:#5f5548">Or open this link:</p>
<p style="margin:0 0 20px;font-size:14px;word-break:break-all"><a href="${url}" style="color:#8a4f08">${url}</a></p>
<p style="margin:0;font-size:14px;color:#5f5548">${ignore}</p>
</td></tr>
<tr><td style="padding:16px 28px;border-top:1px solid #e4dccf;font-family:Arial,Helvetica,sans-serif;font-size:13px;line-height:1.5;color:#5f5548">
${what}<br>
<a href="https://llamatoaster.com" style="color:#8a4f08">llamatoaster.com</a> &middot; <a href="${escapeHtml(unsubUrl)}" style="color:#8a4f08">Unsubscribe</a>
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
