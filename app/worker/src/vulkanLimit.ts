import { execFile } from "node:child_process";
import { promisify } from "node:util";

// The largest buffer each Vulkan device allows (VkPhysicalDeviceMaintenance4
// maxBufferSize, else maxMemoryAllocationSize), read from `vulkaninfo`, which
// ships with the Vulkan runtime / driver. llama.cpp's Vulkan backend cannot run
// ops on a tensor larger than this, so such weights stay in RAM (2 GiB on AMD's
// Windows driver). The fit estimate uses it (FitSimInput.maxTensorMib).
const execFileAsync = promisify(execFile);

export interface VulkanBufferLimit {
  name: string;
  max_buffer_mib: number;
}

const num = (s: string) => (s.startsWith("0x") ? parseInt(s, 16) : Number(s));

/** One entry per "GPUn:" section of vulkaninfo's full output. */
export function parseVulkanBufferLimits(stdout: string): VulkanBufferLimit[] {
  const out: VulkanBufferLimit[] = [];
  for (const section of stdout.split(/^GPU\d+:\s*$/m).slice(1)) {
    const name = /deviceName\s*=\s*(.+)/.exec(section)?.[1]?.trim();
    const buf = /maxBufferSize\s*=\s*(\S+)/.exec(section)?.[1];
    const alloc = /maxMemoryAllocationSize\s*=\s*(\S+)/.exec(section)?.[1];
    const bytes = buf ? num(buf) : alloc ? num(alloc) : NaN;
    if (name && Number.isFinite(bytes) && bytes > 0)
      out.push({ name, max_buffer_mib: Math.floor(bytes / (1024 * 1024)) });
  }
  return out;
}

/** Limits for every Vulkan device; empty when vulkaninfo is missing or fails. */
export async function readVulkanBufferLimits(): Promise<VulkanBufferLimit[]> {
  try {
    const { stdout } = await execFileAsync("vulkaninfo", [], {
      timeout: 20_000,
      encoding: "utf8",
      maxBuffer: 64 * 1024 * 1024,
    });
    return parseVulkanBufferLimits(stdout);
  } catch {
    return [];
  }
}

/** Puts each device's limit on the GPU entry whose model names it. */
export function withVulkanLimits<G extends { model: string }>(
  gpu: G[],
  limits: VulkanBufferLimit[]
): (G & { vulkan_max_buffer_mib?: number })[] {
  if (!limits.length) return gpu;
  const norm = (s: string) =>
    s
      .toLowerCase()
      .replace(/\(.*?\)|[^a-z0-9]+/g, " ")
      .trim();
  return gpu.map((g) => {
    const m = limits.find((l) => norm(l.name).includes(norm(g.model)) || norm(g.model).includes(norm(l.name)));
    return m ? { ...g, vulkan_max_buffer_mib: m.max_buffer_mib } : g;
  });
}
