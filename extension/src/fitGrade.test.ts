import { describe, expect, it } from "vitest";
import { fitGrade, fitGrades, fitScale, type FitGradeInput } from "../../shared/fitGrade";
import { stackShades } from "../../shared/breadMarks";

const point = (gpu: number, total: number, overflow = 0) => ({
  layers_gpu: gpu,
  layers_total: total,
  overflow_layers: overflow,
});
const grade = (level: FitGradeInput["level"], scale: FitGradeInput["scale"], p = point(10, 10)) =>
  fitGrade({ level, scale, point: p });

describe("fitScale", () => {
  const dev = (name: string) => [{ name, description: "", total_mib: 1, free_mib: 1 }];
  it("grades fast unified memory, ordinary DDR and no GPU each on its own scale", () => {
    expect(fitScale({ devices: dev("Apple M4 Max"), unified: true })).toBe("unified");
    expect(fitScale({ devices: dev("NVIDIA GB10"), unified: true })).toBe("unified");
    expect(fitScale({ devices: dev("Intel(R) Arc(TM) 140V GPU"), unified: true })).toBe("ddr");
    expect(fitScale({ devices: dev("NVIDIA GeForce RTX 4090"), unified: false })).toBe("gpu");
    expect(fitScale({ devices: [], unified: false })).toBe("cpu");
  });
});

describe("fitGrade", () => {
  it("gpu: 4 all on the GPU, 3 experts in RAM, 2 half or more, 1 under half, 0 none", () => {
    expect(grade("fits", "gpu")).toBe(4);
    expect(grade("partial", "gpu", point(10, 10, 3))).toBe(3);
    expect(grade("partial", "gpu", point(5, 10))).toBe(2);
    expect(grade("partial", "gpu", point(4, 10))).toBe(1);
    expect(grade("no_fit", "gpu")).toBe(0);
  });
  it("unified: all on the GPU, or partial, however the split falls", () => {
    expect(grade("fits", "unified")).toBe(4);
    expect(grade("partial", "unified", point(4, 10))).toBe(2);
    expect(grade("partial", "unified", point(10, 10, 3))).toBe(2);
    expect(grade("no_fit", "unified")).toBe(0);
  });
  it("ddr and cpu: fits or not", () => {
    for (const scale of ["ddr", "cpu"] as const) {
      expect(grade("fits", scale, point(0, 0))).toBe(2);
      expect(grade("no_fit", scale, point(0, 0))).toBe(0);
    }
  });
  it("no level, no grade", () => {
    expect(grade(null, "gpu")).toBeNull();
  });
  it("lists the grades each scale shows, best first", () => {
    expect(fitGrades("gpu")).toEqual([4, 3, 2, 1, 0]);
    expect(fitGrades("unified")).toEqual([4, 2, 0]);
    expect(fitGrades("ddr")).toEqual([2, 0]);
    expect(fitGrades("cpu")).toEqual([2, 0]);
  });
});

describe("stackShades", () => {
  it("gives each machine class its own marks", () => {
    expect(stackShades("gpu", 4)).toEqual([1, 2, 3, 4]);
    expect(stackShades("gpu", 3)).toEqual([1, 2, 3]);
    expect(stackShades("unified", 4)).toEqual([2, 4]);
    expect(stackShades("unified", 2)).toEqual([2]);
    expect(stackShades("ddr", 2)).toEqual([4]);
    expect(stackShades("cpu", 2)).toEqual([3]);
  });
  it("draws not enough memory the same on every scale", () => {
    for (const scale of ["gpu", "unified", "ddr", "cpu"] as const) expect(stackShades(scale, 0)).toEqual([0]);
  });
});
