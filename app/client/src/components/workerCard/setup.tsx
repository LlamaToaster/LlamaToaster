// Setting up a worker: the OS families, the bootstrap commands for each, and
// the panels that show them.

import { useState } from "react";
import { IconCheck, IconChevronDown } from "../icons";
import { Tooltip } from "../Tooltip";
import { copyToClipboard } from "../../utils";

// Two setup families, not three: macOS and Linux run the byte-identical
// bootstrap.sh / setup-worker.sh and the same commands, so a separate tab for
// each only duplicated the block. "unix" covers both.
export type SetupOS = "windows" | "unix";

export const SETUP_OS_LABELS: Array<{ key: SetupOS; label: string; badgeClass: string }> = [
  { key: "windows", label: "WIN", badgeClass: "text-[#8fc6e8] bg-[#8fc6e8]/15" },
  { key: "unix", label: "LINUX / MACOS", badgeClass: "text-[#f0b86e] bg-[#f0b86e]/15" },
];

// A machine's OWN OS label (Dashboard machine cards) -- unlike the setup tabs
// above this does tell macOS and Linux apart, since it describes hardware, not
// which command to run. Falls back to the raw platform string.
export function platformLabel(platform: string | null | undefined): string {
  if (platform === "win32") return "WIN";
  if (platform === "darwin") return "MACOS";
  if (platform === "linux") return "LINUX";
  return platform ?? "unknown OS";
}

// The Windows INSTALL command is PowerShell syntax (irm ... | iex) -- pasting
// it into cmd.exe just errors. (The "toaster" commands after it are a .cmd
// shim and run in either shell, but the notice sits above the whole block.)
// Deliberately quiet -- not the warning-colored treatment used elsewhere on
// this page -- since it's a heads-up, not something wrong.
export function PowerShellNotice() {
  return (
    <Tooltip text="Written for PowerShell -- paste into a PowerShell window, not Command Prompt (cmd.exe).">
      <span className="text-[10px] font-normal normal-case tracking-normal text-muted/70">PowerShell</span>
    </Tooltip>
  );
}

// Best-effort guess at the OS of the machine viewing the page -- used to
// pre-select app/client/src/pages/Device.tsx's OS tab so the right setup command
// is already showing on first paint instead of defaulting to one OS
// regardless of who's looking. navigator.userAgentData (Chromium) is
// preferred where present since it's a plain platform string rather than a
// UA string to pattern-match; every other browser falls back to
// navigator.userAgent. Anything that isn't Windows (macOS, Linux, or
// unrecognized) gets the Unix commands -- the same default this always had.
export function detectOS(): SetupOS {
  const uaData = (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData;
  const platform = (uaData?.platform || navigator.userAgent || "").toLowerCase();
  return platform.includes("win") ? "windows" : "unix";
}

// worker.platform is Node's raw os.platform() value (see app/worker/src/
// hardware.ts), not the SetupOS union above -- maps one to the other so the
// Workers-list setup panel can show just THAT machine's own command instead
// of every OS's. Returns null for a worker that's never heartbeated hardware
// info yet (or an unrecognized platform string), so the caller can fall back
// to the browser-viewer-guessing detectOS() + a manual OS switcher instead.
export function platformToSetupOS(platform: string | null | undefined): SetupOS | null {
  if (platform === "win32") return "windows";
  if (platform === "darwin" || platform === "linux") return "unix";
  return null;
}

export interface SetupScenario {
  title: string;
  desc: string;
  cmd: Record<SetupOS, string>;
  // Only the fresh-install scenario sets this: the GitHub URL of the exact
  // script the command runs. Piping a URL into a shell is a trust decision,
  // and the whole point of serving /install.ps1 as a redirect (see
  // app/server/src/routes/install.ts) is that the bytes stay readable in the
  // public repo -- a link that says so is worth more than the near-zero
  // number of people who will click it.
  sourceUrl?: Record<SetupOS, string>;
}

const RAW_BOOTSTRAP = "https://github.com/LlamaToaster/LlamaToaster/blob/main/app/worker";

// url is this server's own public origin (pass window.location.origin -- the
// page showing this command IS served from PUBLIC_URL, see app/deploy/
// orchestrator.env.example), so the short install URL points back at
// whichever deployment the reader is actually looking at, self-hosted
// included. That origin is ALSO what the worker will be told to poll: the
// bootstrap scripts default -Url/--url to https://llamatoaster.com, so a
// self-hosted install needs it passed explicitly -- which the plain pipe
// form can't do, hence the script-block/`bash -s --` form for that case.
//
// Everything after the first install is the "toaster" command that setup
// registers on the machine (setup-worker.ps1's Install-ToasterShim /
// setup-worker.sh's install_toaster_shim) -- no folder to find, no script
// name to remember.
//
// Exported for app/client/src/components/AddMachinePanel.tsx's own
// install-command display -- single source of truth
// so an existing worker's restart/reinstall reference panel and the "Add
// machine" onboarding screen never drift apart. Kept in sync with
// app/worker/bootstrap.ps1, app/worker/bootstrap.sh, app/worker/setup-worker.ps1,
// app/worker/setup-worker.sh, app/server/src/routes/install.ts, and app/README.md's
// "Running a worker (GPU or CPU box)" section.
export function buildSetupScenarios(url: string): SetupScenario[] {
  return [
    {
      title: "Fresh install",
      desc: "Brand-new machine, nothing downloaded yet (no repo, no config, no llama.cpp) -- one command fetches the repo, installs dependencies, registers a 'toaster' command for your user, and starts the worker. It'll ask which drive/volume to use (showing free space -- models are often tens of GB each) and a folder name, then create it.",
      cmd: {
        windows: `irm ${url}/install.ps1 | iex`,
        unix: `curl -fsSL ${url}/install.sh | bash`,
      },
      sourceUrl: {
        windows: `${RAW_BOOTSTRAP}/bootstrap.ps1`,
        unix: `${RAW_BOOTSTRAP}/bootstrap.sh`,
      },
    },
    {
      title: "Start or restart",
      desc: "Once it's installed, this is the only command you need -- run it from any folder. Stop a running worker with Ctrl+C (or by closing its window) and run it again to start over. 'toaster help' lists the rest.",
      cmd: { windows: "toaster", unix: "toaster" },
    },
    {
      title: "Update",
      desc: "Pull the latest code and dependencies into the existing install, then start -- config.json, models, llama.cpp builds and every other local file are left exactly as they are.",
      cmd: { windows: "toaster update", unix: "toaster update" },
    },
    {
      title: "Reconnect",
      desc: "Only if this machine's session was revoked from Settings (or its token expired) -- clears the saved session and asks for a fresh code, keeping the same machine identity and all its history. Normal restarts never need this.",
      cmd: { windows: "toaster reconnect", unix: "toaster reconnect" },
    },
  ];
}

export function CopyCommandButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);

  return (
    <button
      type="button"
      onClick={async () => {
        if (await copyToClipboard(text)) {
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        }
      }}
      className="flex flex-none items-center gap-1 self-start rounded-md border border-border-strong px-2 py-1 text-[11px] font-medium text-muted hover:border-accent/40 hover:text-accent"
    >
      {copied ? (
        <>
          <IconCheck width={12} height={12} /> Copied
        </>
      ) : (
        "Copy"
      )}
    </button>
  );
}

// The "Setup / restart commands" panel on a machine card: the shell commands
// for this machine's own OS, or a switcher when it hasn't reported one yet.
export function SetupCommands({ platform }: { platform: string | null | undefined }) {
  // Manual OS override, only ever consulted when this worker's own reported
  // platform is unknown (e.g. it's never heartbeated hardware info yet) --
  // seeded from the viewing browser's own OS as a starting guess, same as
  // Device.tsx's add-machine screen.
  const [manualOS, setManualOS] = useState<SetupOS>(() => detectOS());
  return (
    <details className="group mt-3 bg-surface">
      <summary className="flex cursor-pointer items-center justify-between px-2.5 py-1.5 text-xs font-semibold text-muted">
        Setup / restart commands
        <IconChevronDown width={14} height={14} className="transition-transform group-open:rotate-180" />
      </summary>
      <div className="flex flex-col gap-3 border-t border-border p-3">
        {(() => {
          // Prefer this machine's own reported platform over guessing --
          // only fall back to a manual switcher (seeded from the viewing
          // browser's OS) when it's never heartbeated hardware info yet.
          const knownOS = platformToSetupOS(platform);
          const effectiveOS = knownOS ?? manualOS;
          const effectiveLabel = SETUP_OS_LABELS.find((o) => o.key === effectiveOS)!;
          return (
            <>
              <div className="flex items-center gap-1.5">
                {knownOS ? (
                  <span
                    className={`rounded-md px-2.5 py-1 text-[11px] font-semibold tracking-wide ${effectiveLabel.badgeClass}`}
                  >
                    {effectiveLabel.label}
                  </span>
                ) : (
                  SETUP_OS_LABELS.map(({ key, label, badgeClass }) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setManualOS(key)}
                      className={`rounded-md px-2.5 py-1 text-[11px] font-semibold tracking-wide transition-colors ${
                        effectiveOS === key ? badgeClass : "text-muted hover:bg-white/5"
                      }`}
                    >
                      {label}
                    </button>
                  ))
                )}
                {effectiveOS === "windows" && <PowerShellNotice />}
              </div>
              {buildSetupScenarios(window.location.origin).map((scenario, i) => (
                <div key={scenario.title} className="overflow-hidden">
                  <div className="bg-surface-raised px-3 py-2.5">
                    <div className="flex items-center gap-2">
                      <span className="flex h-5 w-5 flex-none items-center justify-center rounded-md bg-accent/15 font-mono text-[11px] font-bold text-accent">
                        {i + 1}
                      </span>
                      <span className="text-sm font-semibold text-fg">{scenario.title}</span>
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-muted">{scenario.desc}</p>
                  </div>
                  <div className="flex items-start gap-3 border-t border-border bg-bg px-3 py-2.5">
                    <code className="flex-1 whitespace-pre-wrap break-all font-mono text-xs text-fg">
                      {scenario.cmd[effectiveOS]}
                    </code>
                    {/* Only on the install command, which pipes a URL
                        straight into a shell -- see SetupScenario.sourceUrl. */}
                    {scenario.sourceUrl && (
                      <a
                        href={scenario.sourceUrl[effectiveOS]}
                        target="_blank"
                        rel="noreferrer noopener"
                        className="flex-none self-start rounded-md border border-border-strong px-2 py-1 text-[11px] font-medium text-muted hover:border-accent/40 hover:text-accent"
                      >
                        View source
                      </a>
                    )}
                    <CopyCommandButton text={scenario.cmd[effectiveOS]} />
                  </div>
                </div>
              ))}
            </>
          );
        })()}
      </div>
    </details>
  );
}
