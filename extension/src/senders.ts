// Who the background answers. chrome.runtime delivers messages only from this
// extension's own contexts, but those include the content script, which runs
// inside huggingface.co pages. The popup's messages ("dock" changes a setting,
// "helperRead" starts the local helper) are taken only from the extension's own
// pages; the "lt" port serves the content script, so it is taken only from
// huggingface.co.

type Sender = Pick<chrome.runtime.MessageSender, "id" | "url">;

/** The popup, the side panel or Firefox's sidebar: a page at the extension's own origin. */
export function fromExtensionPage(sender: Sender | undefined, extensionId: string, extensionOrigin: string): boolean {
  return sender?.id === extensionId && typeof sender.url === "string" && sender.url.startsWith(extensionOrigin);
}

/** The content script on a huggingface.co page. */
export function fromHfPage(sender: Sender | undefined, extensionId: string): boolean {
  if (sender?.id !== extensionId || typeof sender.url !== "string") return false;
  try {
    return new URL(sender.url).origin === "https://huggingface.co";
  } catch {
    return false;
  }
}
