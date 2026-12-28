import { oauthHandleRedirectIfPresent, oauthLoginUrl } from "@huggingface/hub";
import type { HfHardwareItem } from "../src/hfProfile";
import { rateLimitError } from "../src/rateLimit";
import { hfFetch } from "./hfFetch";
import { $, el, prefs, render, savePrefs } from "./page";

/* ---------- hardware from the Hugging Face profile ---------- */

let hfItems: HfHardwareItem[] = [];

const hwKey = (i: HfHardwareItem) => `${i.sku.join("|")}|${i.mem ?? ""}|${i.num ?? 1}`;
const hwLabel = (i: HfHardwareItem) => {
  const [kind, vendor, model] = i.sku;
  const name = [vendor && vendor !== "-" ? vendor : "", model].filter(Boolean).join(" ");
  const n = (i.num ?? 1) > 1 ? `${i.num}× ` : "";
  const mem = i.mem ? `, ${i.mem} GB${kind === "CPU" ? " RAM" : kind === "Apple Silicon" ? " unified" : ""}` : "";
  return `${n}${name}${mem}${kind === "CPU" ? " (CPU)" : ""}`;
};

/** Puts the ticked profile items into the machine fields: GPUs add up to the VRAM, CPUs to the RAM, Apple silicon to unified memory. */
function applyHfSelection() {
  const on = hfItems.filter((i) => !prefs.hfOff.includes(hwKey(i)));
  if (on.length === 0) return;
  let vram = 0,
    ram = 0,
    apple = 0;
  for (const i of on) {
    const mem = (i.mem ?? 0) * (i.num ?? 1);
    const [kind] = i.sku;
    if (kind === "GPU") {
      vram += mem;
    } else if (kind === "Apple Silicon") {
      apple += mem;
    } else if (kind === "CPU") ram += i.mem ?? 0;
  }
  if (vram > 0) {
    prefs.memType = "vram";
    prefs.vramGb = vram;
    if (ram > 0) prefs.ramGb = ram;
    else if (apple > 0) prefs.ramGb = apple;
  } else if (apple > 0) {
    prefs.memType = "unified";
    prefs.vramGb = apple;
    prefs.ramGb = apple;
  } else if (ram > 0) {
    prefs.memType = "cpu";
    prefs.ramGb = ram;
  }
  savePrefs();
  syncMachineInputs();
}

function syncMachineInputs() {
  $<HTMLSelectElement>("memType").value = prefs.memType;
  $<HTMLInputElement>("vram").value = prefs.vramGb == null ? "" : String(prefs.vramGb);
  $<HTMLInputElement>("ram").value = String(prefs.ramGb);
}

function renderHfList() {
  const list = $("hfList");
  list.replaceChildren();
  if (hfItems.length < 2) return;
  for (const i of hfItems) {
    const key = hwKey(i);
    const lab = el("label");
    const box = el("input");
    box.type = "checkbox";
    box.checked = !prefs.hfOff.includes(key);
    box.addEventListener("change", () => {
      prefs.hfOff = box.checked ? prefs.hfOff.filter((k) => k !== key) : [...prefs.hfOff, key];
      if (!hfItems.some((x) => !prefs.hfOff.includes(hwKey(x)))) {
        // At least one stays ticked.
        prefs.hfOff = prefs.hfOff.filter((k) => k !== key);
        box.checked = true;
        return;
      }
      applyHfSelection();
      render();
    });
    lab.append(box, el("span", undefined, hwLabel(i)));
    list.append(lab);
  }
}

async function loadHf(user: string, apply: boolean) {
  const note = $("hfNote");
  const name = user
    .trim()
    .replace(/^@/, "")
    .replace(/^https?:\/\/(www\.)?huggingface\.co\//i, "")
    .split("/")[0];
  if (!name) return;
  note.textContent = "Loading…";
  try {
    const res = await hfFetch(`https://huggingface.co/api/users/${encodeURIComponent(name)}/overview`, {
      credentials: "omit",
    });
    if (res.status === 404) throw new Error("No such Hugging Face user.");
    if (res.status === 429) throw new Error(rateLimitError(res.headers));
    if (!res.ok) throw new Error(`Hugging Face API: HTTP ${res.status}`);
    const body = (await res.json()) as { hardwareItems?: unknown };
    hfItems = (Array.isArray(body.hardwareItems) ? (body.hardwareItems as HfHardwareItem[]) : []).filter((i) =>
      Array.isArray(i?.sku)
    );
    if (prefs.hfUser !== name) prefs.hfOff = [];
    prefs.hfUser = name;
    savePrefs();
    if (hfItems.length === 0) {
      note.textContent = `${name} has no hardware in their profile. Add it at huggingface.co/settings/local-apps, or type it below.`;
    } else {
      note.textContent =
        hfItems.length > 1
          ? `From ${name}'s profile. Untick what this machine doesn't have:`
          : `From ${name}'s profile: ${hwLabel(hfItems[0])}`;
      if (apply) applyHfSelection();
    }
  } catch (err) {
    hfItems = [];
    note.textContent = err instanceof Error ? err.message : String(err);
  }
  renderHfList();
  render();
}

/* ---------- Sign in with Hugging Face ---------- */

// The Space's README has hf_oauth: true, so Hugging Face gives the page an
// OAuth client id (window.huggingface.variables). Sign-in only reads who the
// user is (scopes openid profile); the hardware list comes from their public
// profile. The token is not kept: only the username is remembered.

function renderHfLogin() {
  const btn = $<HTMLButtonElement>("hfLogin");
  const who = $("hfWho");
  if (prefs.hfUser) {
    who.textContent = prefs.hfUser;
    btn.textContent = "Sign out";
  } else {
    who.textContent = "";
    btn.textContent = "Sign in";
  }
}

export async function wireHfLogin() {
  const btn = $<HTMLButtonElement>("hfLogin");
  const hasOAuth = Boolean(
    (window as { huggingface?: { variables?: { OAUTH_CLIENT_ID?: string } } }).huggingface?.variables?.OAUTH_CLIENT_ID
  );
  btn.addEventListener("click", async () => {
    if (prefs.hfUser) {
      prefs.hfUser = "";
      prefs.hfOff = [];
      hfItems = [];
      savePrefs();
      $("hfNote").textContent = "Signed out. Your machine's fields stay as they are.";
      renderHfList();
      renderHfLogin();
      return;
    }
    if (!hasOAuth) {
      $("hfNote").textContent = "Sign-in works on the Hugging Face Space only.";
      return;
    }
    location.href = await oauthLoginUrl({ scopes: "openid profile" });
  });
  renderHfLogin();
  try {
    const result = hasOAuth ? await oauthHandleRedirectIfPresent() : false;
    if (result) {
      // Fresh sign-in: drop the ?code= from the address and fill the fields from the profile.
      history.replaceState(null, "", location.pathname + (prefs.repo ? `?repo=${encodeURIComponent(prefs.repo)}` : ""));
      await loadHf(result.userInfo.preferred_username, true);
      renderHfLogin();
      return;
    }
  } catch (err) {
    $("hfNote").textContent = `Sign-in failed: ${err instanceof Error ? err.message : String(err)}`;
  }
  // Signed in before: show the list again, but keep the remembered (maybe hand-edited) fields.
  if (prefs.hfUser) await loadHf(prefs.hfUser, false);
}
