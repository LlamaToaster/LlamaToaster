// GPU memory on Windows: the "GPU Adapter Memory" and "GPU Process Memory"
// performance counters, read through PowerShell.

import si from "systeminformation";
import { runPowerShell } from "../psSession.js";
import { BYTES_PER_MIB, EXEC_TIMEOUT_MS, execFileAsync, type VramSample } from "./common.js";

// No "Dedicated Limit" counter instance exists on this system to read total
// capacity the same way (confirmed live -- only Shared Usage/Dedicated
// Usage/Total Committed are published here, and that counter set is known to
// vary across Windows builds/drivers), so total still comes from
// systeminformation's static `vram`/`memoryTotal` fields, which -- unlike
// the live usage fields -- were confirmed working for this card. Cached
// after the first successful read since total capacity can't change during
// a worker process's lifetime.
let cachedWindowsTotalMib: number | null | undefined;

export async function readWindowsVram(pid: number | undefined): Promise<{
  sample: VramSample;
  usedSharedMib: number | null;
  processMib: number | null;
  processSharedMib: number | null;
}> {
  const [totalMib, usedAndProcess] = await Promise.all([readWindowsTotalMib(), readWindowsUsedMib(pid)]);
  return {
    sample: { totalMib, usedMib: usedAndProcess.usedMib },
    usedSharedMib: usedAndProcess.usedSharedMib,
    processMib: usedAndProcess.processMib,
    processSharedMib: usedAndProcess.processSharedMib,
  };
}

async function readWindowsTotalMib(): Promise<number | null> {
  if (cachedWindowsTotalMib !== undefined) return cachedWindowsTotalMib;
  try {
    const graphics = await si.graphics();
    let totalMib = 0;
    for (const c of graphics.controllers) {
      const t = c.memoryTotal ?? c.vram;
      if (typeof t === "number" && t > 0) totalMib += t;
    }
    cachedWindowsTotalMib = totalMib > 0 ? Math.round(totalMib) : null;
  } catch {
    cachedWindowsTotalMib = null;
  }
  return cachedWindowsTotalMib;
}

function parseMiB(raw: string | undefined): number | null {
  // A present 0 is a reading; only an absent instance (an empty value) is null.
  const trimmed = raw?.trim();
  if (!trimmed) return null;
  const bytes = Number(trimmed);
  return Number.isFinite(bytes) && bytes >= 0 ? Math.round(bytes / BYTES_PER_MIB) : null;
}

// Each value is written as `<label>=<bytes>` and read back by label, never by
// line position: a counter with no instance yet makes its variable $null, and
// `Write-Output $null` emits NOTHING -- so a positional read silently shifts
// every later value into the wrong slot (a process's Shared Usage read back as
// its Dedicated Usage whenever the dedicated instance hadn't appeared yet).
// String concatenation turns $null into an empty value instead, and uses the
// invariant culture, so the number never picks up a locale decimal comma.
export function parseLabeledCounterOutput(stdout: string): Record<string, string> {
  const values: Record<string, string> = {};
  for (const line of stdout.split(/\r?\n/)) {
    const eq = line.indexOf("=");
    if (eq > 0) values[line.slice(0, eq).trim()] = line.slice(eq + 1);
  }
  return values;
}

// One powershell.exe spawn for ALL FOUR readings:
//   0. the whole-adapter "GPU Adapter Memory" Shared Usage sum (usedShared) --
//      every process's system-RAM-backed GPU memory, summed across adapters
//      exactly like the Dedicated Usage reading below,
//   1. the whole-adapter "GPU Adapter Memory" Dedicated Usage sum (used),
//   2. the per-process "GPU Process Memory" Dedicated Usage for the spawned
//      child's pid -- the same VidMm data Task Manager's per-process "GPU
//      memory" column reads,
//   3. that SAME process's "GPU Process Memory" Shared Usage -- a separate
//      PDH counter (confirmed live on this machine's Radeon RX 6600 XT: only
//      Shared Usage/Dedicated Usage/Total Committed are published under
//      "GPU Process Memory", see readWindowsTotalMib's own comment) tracking
//      system RAM WDDM is backing as GPU-accessible memory for this process
//      -- exactly the bytes an oversubscribed allocation silently spills
//      into instead of erroring (this file's own top comment; NVIDIA's
//      Control Panel names the mechanism "CUDA - Sysmem Fallback Policy",
//      but the WDDM counter itself is vendor-agnostic, so it applies
//      identically to an AMD/Vulkan or an NVIDIA/CUDA process's pid).
// The counter instances are named `pid_<pid>_luid_0x..._phys_<n>` (one per
// memory segment), so the wildcard matches and Measure-Object sums them.
// The wildcard is anchored on the trailing underscore (`pid_<pid>_*`, not
// `pid_<pid>*`) because a bare prefix also matches any LONGER pid sharing
// those leading digits -- `pid_4*` sums pid 4452's segments into pid 4's
// total. Confirmed live on this machine, where pid 4 (System) and pid 4452
// both held GPU allocations at the same time.
// Caveats: an instance only exists while the process actually holds that
// kind of GPU allocation (a freshly-spawned llama-bench may not have one yet
// -- fine, the sampler just doesn't grow that stream this tick), and
// "Dedicated Usage" is VidMm's *committed* accounting (what the driver
// charged the process), not hardware residency -- same semantics as
// nvidia-smi's per-process used_memory.
//
// All of them in ONE Get-Counter call, so they describe the same sample. Each
// call takes ~1s, so separate calls read adapter usage up to ~3s before process
// usage: measured live during a load as adapter shared 165MiB against that
// process's own shared 7032MiB.
export function windowsUsedMemoryCommand(pid: number | undefined): string {
  const paths = [
    `'\\GPU Adapter Memory(*)\\Dedicated Usage'`,
    `'\\GPU Adapter Memory(*)\\Shared Usage'`,
    ...(pid != null
      ? [`'\\GPU Process Memory(pid_${pid}_*)\\Dedicated Usage'`, `'\\GPU Process Memory(pid_${pid}_*)\\Shared Usage'`]
      : []),
  ];
  const sum = (category: string, counter: string) =>
    `($c | Where-Object { $_.Path -like '*\\${category}(*\\${counter}' } | Measure-Object -Property CookedValue -Sum).Sum`;
  return [
    `$c = (Get-Counter ${paths.join(",")} -ErrorAction SilentlyContinue).CounterSamples`,
    `Write-Output ("u=" + ${sum("gpu adapter memory", "dedicated usage")})`,
    `Write-Output ("t=" + ${sum("gpu adapter memory", "shared usage")})`,
    ...(pid != null
      ? [
          `Write-Output ("p=" + ${sum("gpu process memory", "dedicated usage")})`,
          `Write-Output ("s=" + ${sum("gpu process memory", "shared usage")})`,
        ]
      : []),
  ].join("; ");
}

async function readWindowsUsedMib(pid: number | undefined): Promise<{
  usedMib: number | null;
  usedSharedMib: number | null;
  processMib: number | null;
  processSharedMib: number | null;
}> {
  try {
    // The shared session (psSession.ts) instead of a powershell.exe per probe.
    const script = windowsUsedMemoryCommand(pid);
    const stdout = await runPowerShell(script, EXEC_TIMEOUT_MS, () =>
      execFileAsync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", script], {
        timeout: EXEC_TIMEOUT_MS,
        windowsHide: true,
      })
    );
    // A value is empty when its counter instance doesn't exist yet.
    const values = parseLabeledCounterOutput(stdout);
    return {
      usedMib: parseMiB(values.u),
      usedSharedMib: parseMiB(values.t),
      processMib: pid != null ? parseMiB(values.p) : null,
      processSharedMib: pid != null ? parseMiB(values.s) : null,
    };
  } catch {
    // No counter provider, no GPU, or the call timed out -- best-effort.
    return { usedMib: null, usedSharedMib: null, processMib: null, processSharedMib: null };
  }
}

export interface WindowsCudaGpuMemory {
  dedicatedMib: number | null;
  sharedMib: number | null;
  adapterSharedMib: number | null;
}

// Windows-only, for readCudaGpuMemory: this process's WDDM "GPU Process
// Memory" Dedicated Usage AND Shared Usage, plus the whole adapter's "GPU
// Adapter Memory" Shared Usage, in one powershell.exe spawn. Adapter
// Dedicated Usage is not re-queried -- nvidia-smi already supplies total/used.
//
// Adapter Shared Usage is every process's system-RAM-backed memory on the CUDA
// card -- nvidia-smi has no such figure. Restricted to adapters that expose a
// CUDA engine in ANY process's "GPU Engine" instances (System, pid 4, holds
// one even with no CUDA app running), because summing every adapter would add
// an Optimus laptop's iGPU: measured 148MiB of desktop Shared Usage on the
// Intel UHD 620 against 0.25MiB on the idle MX150. No CUDA engine anywhere ->
// null, never a guess.
//
// Dedicated Usage is the per-process VRAM figure nvidia-smi cannot give under
// WDDM (its compute-apps used_memory is "[N/A]" there on every driver tested).
// It is placement, not the allocation claim: confirmed live on a GeForce MX150
// (driver 582.66), where it matched NVML's whole-adapter memory.used within
// 1 MiB at every step of a 256 MiB-chunk allocation ramp, stopped at the
// card's ~1955 MiB while Shared Usage absorbed the rest 1:1, and the same held
// for llama-server b10952 loads (ngl 36 -> 42 at -c 65536: dedicated +2.5 MiB,
// shared +280 MiB for the same 283 MiB llama.cpp claimed on CUDA0).
//
// Every process's counters are split per adapter (`pid_<pid>_luid_<luid>_phys_<n>`),
// so an Optimus laptop's iGPU allocations would otherwise be summed in. The
// adapter is identified by this process's own "GPU Engine" instance whose
// engtype is cuda -- no LUID is cached, since a driver update renumbers them.
// When no CUDA engine instance exists yet (a fresh spawn) the sums fall back to
// every adapter, which is what the Shared Usage reading here always did.
// Same `pid_<pid>_*` trailing-underscore anchoring as readWindowsUsedMib.
export function windowsCudaMemoryCommand(pid: number): string {
  return [
    `$c = (Get-Counter '\\GPU Engine(*engtype_cuda)\\Utilization Percentage','\\GPU Adapter Memory(*)\\Shared Usage','\\GPU Process Memory(pid_${pid}_*)\\Dedicated Usage','\\GPU Process Memory(pid_${pid}_*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples`,
    `$e = @($c | Where-Object { $_.Path -like '*\\gpu engine(*' })`,
    `$all = @($e | ForEach-Object { ($_.InstanceName -split '_phys_')[0] -replace '^pid_\\d+_', '' } | Select-Object -Unique)`,
    `$own = @($e | Where-Object { $_.InstanceName -like 'pid_${pid}_*' } | ForEach-Object { ($_.InstanceName -split '_phys_')[0] -replace '^pid_\\d+_', '' } | Select-Object -Unique)`,
    `$m = @($c | Where-Object { $_.Path -like '*\\gpu process memory(*' })`,
    `if ($own.Count -gt 0) { $m = @($m | Where-Object { $n = $_.InstanceName; @($own | Where-Object { $n -like ('*_' + $_ + '_phys_*') }).Count -gt 0 }) }`,
    `$a = @($c | Where-Object { $_.Path -like '*\\gpu adapter memory(*' } | Where-Object { $n = $_.InstanceName; @($all | Where-Object { $n -like ($_ + '_phys_*') }).Count -gt 0 })`,
    `Write-Output ('dedicated=' + ($m | Where-Object { $_.Path -like '*\\dedicated usage' } | Measure-Object -Property CookedValue -Sum).Sum)`,
    `Write-Output ('shared=' + ($m | Where-Object { $_.Path -like '*\\shared usage' } | Measure-Object -Property CookedValue -Sum).Sum)`,
    `Write-Output ('adapter_shared=' + ($a | Measure-Object -Property CookedValue -Sum).Sum)`,
  ].join("; ");
}

// Labeled lines rather than positional ones, so a counter with no instance
// (an empty sum prints as "dedicated=") can never shift another value into
// its slot. Unlike parseMiB, a present 0 stays 0: the instance existed and
// measured nothing, which is a reading -- only an absent instance is null.
export function parseWindowsCudaMemoryOutput(stdout: string): WindowsCudaGpuMemory {
  const values = new Map<string, string>();
  for (const line of stdout.split(/\r?\n/)) {
    const eq = line.indexOf("=");
    if (eq > 0) values.set(line.slice(0, eq).trim(), line.slice(eq + 1).trim());
  }
  const toMib = (raw: string | undefined): number | null => {
    if (!raw) return null;
    const bytes = Number(raw);
    return Number.isFinite(bytes) && bytes >= 0 ? Math.round(bytes / BYTES_PER_MIB) : null;
  };
  return {
    dedicatedMib: toMib(values.get("dedicated")),
    sharedMib: toMib(values.get("shared")),
    adapterSharedMib: toMib(values.get("adapter_shared")),
  };
}

export async function readWindowsCudaMemory(pid: number): Promise<WindowsCudaGpuMemory> {
  try {
    const script = windowsCudaMemoryCommand(pid);
    const stdout = await runPowerShell(script, EXEC_TIMEOUT_MS, () =>
      execFileAsync("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", script], {
        timeout: EXEC_TIMEOUT_MS,
        windowsHide: true,
      })
    );
    return parseWindowsCudaMemoryOutput(stdout);
  } catch {
    return { dedicatedMib: null, sharedMib: null, adapterSharedMib: null };
  }
}
