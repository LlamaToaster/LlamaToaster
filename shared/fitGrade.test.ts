import { describe, expect, it } from "vitest";
import {
  fitGrade,
  fitGrades,
  fitGradeLabel,
  fitGradeLegendLabel,
  fitScale,
  isFastUnified,
  type FitGradeInput,
} from "./fitGrade";
import { isBreadMarkStyle, DEFAULT_BREAD_MARK_STYLE, sliceOffsets, stackShades, gradeSvg } from "./breadMarks";

const point = (gpu: number, total: number, overflow = 0) => ({
  layers_gpu: gpu,
  layers_total: total,
  overflow_layers: overflow,
});
const grade = (
  level: FitGradeInput["level"],
  scale: FitGradeInput["scale"],
  p: FitGradeInput["point"] = point(10, 10)
) => fitGrade({ level, scale, point: p });

describe("fitGrade, gpu scale", () => {
  it("4 when every layer fits on the GPU", () => {
    expect(grade("fits", "gpu", point(37, 37))).toBe(4);
  });
  it("3 for all layers with MoE experts in RAM", () => {
    expect(grade("partial", "gpu", point(31, 31, 17))).toBe(3);
  });
  it("2 at half the layers or more, 1 under half, including none", () => {
    expect(grade("partial", "gpu", point(16, 32))).toBe(2);
    expect(grade("partial", "gpu", point(15, 32))).toBe(1);
    expect(grade("partial", "gpu", point(0, 32))).toBe(1);
  });
  it("partial layers with experts also offloaded grade by layer share, not 3", () => {
    expect(grade("partial", "gpu", point(20, 31, 20))).toBe(2);
  });
  it("0 for not enough memory, null for a failed check", () => {
    expect(grade("no_fit", "gpu", point(0, 32))).toBe(0);
    expect(grade(null, "gpu", null)).toBeNull();
  });
});

describe("fitGrade, the other scales", () => {
  it("unified: all on the GPU, or partial however the split falls", () => {
    expect(grade("fits", "unified")).toBe(4);
    expect(grade("partial", "unified", point(4, 10))).toBe(2);
    expect(grade("partial", "unified", point(10, 10, 3))).toBe(2);
    expect(grade("no_fit", "unified")).toBe(0);
  });
  it("ddr and cpu: fits or not", () => {
    for (const scale of ["ddr", "cpu"] as const) {
      expect(grade("fits", scale, null)).toBe(2);
      expect(grade("partial", scale, point(10, 32))).toBe(2);
      expect(grade("no_fit", scale, null)).toBe(0);
    }
  });
  it("lists the grades each scale shows, best first", () => {
    expect(fitGrades("gpu")).toEqual([4, 3, 2, 1, 0]);
    expect(fitGrades("unified")).toEqual([4, 2, 0]);
    expect(fitGrades("ddr")).toEqual([2, 0]);
    expect(fitGrades("cpu")).toEqual([2, 0]);
  });
  it("a table that does not fit whole is a grade of its own, where the GPU shares RAM", () => {
    const g = (scale: "gpu" | "unified" | "ddr" | "cpu", level: "fits" | "no_fit" = "fits") =>
      fitGrade({ level, scale, point: point(10, 10), tableOnDisk: true });
    expect([g("unified"), g("ddr"), g("cpu"), g("gpu")]).toEqual([1, 1, 2, 4]);
    expect(g("ddr", "no_fit")).toBe(0);
    expect(fitGrades("unified", true)).toEqual([4, 2, 1, 0]);
    expect(fitGrades("ddr", true)).toEqual([2, 1, 0]);
    expect(fitGrades("cpu", true)).toEqual([2, 0]);
    expect(fitGradeLegendLabel("ddr", 1)).toBe("Fits, but not the whole n-gram table (models with n-gram tables only)");
    expect(fitGradeLegendLabel("gpu", 1)).toBe("Partial offload: under half the layers on the GPU");
  });
  it("words each grade for its scale", () => {
    expect(fitGradeLabel("gpu", 4)).toBe("All layers on the GPU");
    expect(fitGradeLabel("cpu", 2)).toBe("Fits in RAM");
    expect(fitGradeLabel("ddr", 2)).toBe("Fits in memory");
    expect(fitGradeLabel("unified", 0)).toBe("Not enough memory");
  });
});

describe("fitScale", () => {
  const dev = (name: string, description: string) => ({ name, description, total_mib: 8192, free_mib: 8000 });
  it("cpu with no GPU", () => expect(fitScale({ devices: [], unified: false })).toBe("cpu"));
  it("gpu for dedicated VRAM", () =>
    expect(fitScale({ devices: [dev("Vulkan0", "AMD Radeon RX 6600 XT")], unified: false })).toBe("gpu"));
  it("unified for fast unified memory", () => {
    expect(fitScale({ devices: [dev("MTL0", "Apple M2 Max")], unified: true })).toBe("unified");
    expect(fitScale({ devices: [dev("Vulkan0", "AMD Radeon(TM) 8060S Graphics")], unified: true })).toBe("unified");
  });
  it("ddr for an integrated GPU on ordinary DDR", () => {
    expect(fitScale({ devices: [dev("Vulkan0", "Intel(R) UHD Graphics 770")], unified: true })).toBe("ddr");
    expect(fitScale({ devices: [dev("Vulkan0", "AMD Radeon(TM) Graphics")], unified: true })).toBe("ddr");
  });
  it("does not mistake model numbers for Apple chips", () => {
    expect(isFastUnified(["NVIDIA Quadro M2000", "GeForce GTX 960M"])).toBe(false);
  });
});

describe("breadMarks", () => {
  it("validates styles", () => {
    expect(isBreadMarkStyle(DEFAULT_BREAD_MARK_STYLE)).toBe(true);
    expect(isBreadMarkStyle({ ...DEFAULT_BREAD_MARK_STYLE, step: 99 })).toBe(false);
    expect(isBreadMarkStyle({ ...DEFAULT_BREAD_MARK_STYLE, golden: "jam" })).toBe(false);
  });
  it("growing gaps keep the even total width", () => {
    const off = sliceOffsets(5, 3.5, 0.8);
    expect(off[4]).toBeCloseTo(14);
    expect(off[4] - off[3]).toBeGreaterThan(off[1] - off[0]);
  });
  it("gives each machine class its own marks", () => {
    expect(stackShades("gpu", 4)).toEqual([1, 2, 3, 4]);
    expect(stackShades("gpu", 3)).toEqual([1, 2, 3]);
    expect(stackShades("unified", 4)).toEqual([2, 4]);
    expect(stackShades("unified", 2)).toEqual([2]);
    expect(stackShades("ddr", 2)).toEqual([4]);
    expect(stackShades("cpu", 2)).toEqual([3]);
    expect(gradeSvg("gpu", 3, { px: 16 })).toMatch(/^<svg[^>]+height="16"/);
  });
  it("draws not enough memory the same on every scale", () => {
    for (const scale of ["gpu", "unified", "ddr", "cpu"] as const) expect(stackShades(scale, 0)).toEqual([0]);
  });
});
