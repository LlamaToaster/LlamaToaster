// Which item statuses are running, finished or failed, and the filter above the table.

import type { TestItem } from "../../types";

export const TERMINAL_ITEM_STATUSES = new Set([
  "done",
  "failed",
  "failed_oom",
  "failed_unsupported",
  "failed_timeout",
  "cancelled",
  "skipped",
]);
export const RUNNING_ITEM_STATUSES = new Set(["loading", "processing", "generating", "benchmarking"]);

export type StatusFilter = "all" | "queued" | "running" | "done" | "failed" | "cancelled";

export const STATUS_FILTERS: { value: StatusFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "queued", label: "Queued" },
  { value: "running", label: "Running" },
  { value: "done", label: "Done" },
  { value: "failed", label: "Failed" },
  { value: "cancelled", label: "Cancelled" },
];

export function matchesStatusFilter(status: TestItem["status"], filter: StatusFilter): boolean {
  switch (filter) {
    case "queued":
      return status === "queued";
    case "running":
      return RUNNING_ITEM_STATUSES.has(status);
    case "done":
      return status === "done";
    case "failed":
      return (
        status === "failed" || status === "failed_oom" || status === "failed_unsupported" || status === "failed_timeout"
      );
    case "cancelled":
      return status === "cancelled";
    default:
      return true;
  }
}

export function countStatuses(items: TestItem[]): Record<StatusFilter, number> {
  const c: Record<StatusFilter, number> = {
    all: items.length,
    queued: 0,
    running: 0,
    done: 0,
    failed: 0,
    cancelled: 0,
  };
  for (const it of items) {
    if (it.status === "queued") c.queued++;
    else if (RUNNING_ITEM_STATUSES.has(it.status)) c.running++;
    else if (it.status === "done") c.done++;
    else if (it.status === "cancelled") c.cancelled++;
    else c.failed++;
  }
  return c;
}
