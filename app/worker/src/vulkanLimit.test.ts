import { describe, expect, it } from "vitest";
import { parseVulkanBufferLimits, withVulkanLimits } from "./vulkanLimit.js";

const out = `Devices:
GPU0:
	deviceName        = AMD Radeon RX 6600 XT
	maxMemoryAllocationSize           = 0x80000000
	maxBufferSize                                                                 = 0x80000000
GPU1:
	deviceName        = NVIDIA GeForce RTX 4090
	maxMemoryAllocationSize           = 0x5ff800000
`;

describe("vulkaninfo buffer limits", () => {
  it("reads maxBufferSize, else maxMemoryAllocationSize, per device", () => {
    expect(parseVulkanBufferLimits(out)).toEqual([
      { name: "AMD Radeon RX 6600 XT", max_buffer_mib: 2048 },
      { name: "NVIDIA GeForce RTX 4090", max_buffer_mib: 24568 },
    ]);
  });

  it("puts the limit on the GPU it names", () => {
    const g = withVulkanLimits(
      [{ model: "Radeon RX 6600 XT" }, { model: "Intel UHD 770" }],
      parseVulkanBufferLimits(out)
    );
    expect(g).toEqual([{ model: "Radeon RX 6600 XT", vulkan_max_buffer_mib: 2048 }, { model: "Intel UHD 770" }]);
  });

  it("nothing parsed from garbage", () => {
    expect(parseVulkanBufferLimits("vulkaninfo: command not found")).toEqual([]);
  });
});
