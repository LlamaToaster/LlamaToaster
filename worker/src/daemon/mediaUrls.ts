// llama-server downloads a remote image_url itself, even with --offline: measured on
// b11609, a local listener received the request. An agent passing along a URL from a
// page it read could make this machine call its own router. So media must arrive
// inline, which is what Ollama requires too.
//
// Where llama-server takes media from (llama.cpp master, 2026-11, server-common.cpp's
// oaicompat_content_load_media): image_url.url; input_audio.data, else .url;
// input_video and its alias video_url, .data, else .url. Its handle_media then
// fetches a value starting with "http", reads a "file://" path when a media path is
// set, and decodes "data:" URLs and raw base64. server-chat.cpp turns a Responses
// API function_call_output whose output is an array into a tool message that keeps
// its input_image parts as image_url ones (audit 2026-11-15 F1).
//
// This walks only where media can be, not every key named "url": a tool call's
// arguments are full of those (a web_fetch tool's `input.url`), and refusing them
// would break ordinary agents.

// A URL field: only a data: URL is inline. Includes names llama.cpp doesn't read
// today (audio_url, file_url), which cost nothing to refuse.
const URL_MEDIA_KEYS = ["image_url", "video_url", "input_video", "input_audio", "audio_url", "file_url"];
// Fields whose value is the media itself. OpenAI's own input_audio sends raw base64
// in data, so only what llama-server would fetch or read is refused there.
const DATA_MEDIA_KEYS = ["input_audio", "input_video", "video_url"];
// Arrays of further parts: a message's content, and a function_call_output's output.
const NESTED_PART_KEYS = ["content", "output"];
const MAX_DEPTH = 8;

function isRemote(url: unknown): url is string {
  return typeof url === "string" && !/^\s*data:/i.test(url);
}

// What handle_media would not decode locally. Case and leading space are looser
// than llama.cpp's own prefix check, so a later version that trims can't slip by.
function isFetchable(value: unknown): value is string {
  return typeof value === "string" && /^\s*(http|file:)/i.test(value);
}

function record(v: unknown): Record<string, unknown> | null {
  return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

function remoteInPart(part: unknown, depth: number): string | null {
  const p = record(part);
  if (!p || depth > MAX_DEPTH) return null;
  for (const key of URL_MEDIA_KEYS) {
    const value = p[key];
    // A bare string is only how the Responses API's input_image carries its URL,
    // but refusing it for every key is the same rule.
    if (isRemote(value)) return value;
    const url = record(value)?.url;
    if (isRemote(url)) return url;
  }
  for (const key of DATA_MEDIA_KEYS) {
    const data = record(p[key])?.data;
    if (isFetchable(data)) return data;
  }
  // Anthropic: {type: "image", source: {type: "url", url}}.
  const sourceUrl = record(p.source)?.url;
  if (isRemote(sourceUrl)) return sourceUrl;
  // Message-shaped items, Anthropic tool results and Responses function call
  // outputs nest more parts.
  for (const key of NESTED_PART_KEYS) {
    const nested = p[key];
    if (!Array.isArray(nested)) continue;
    for (const inner of nested) {
      const found = remoteInPart(inner, depth + 1);
      if (found) return found;
    }
  }
  return null;
}

/** The first media URL llama-server would fetch by itself, or null. */
export function findRemoteMedia(body: Record<string, unknown>): string | null {
  for (const list of [body.messages, body.input]) {
    if (!Array.isArray(list)) continue;
    for (const item of list) {
      const found = remoteInPart(item, 0);
      if (found) return found;
    }
  }
  return null;
}
