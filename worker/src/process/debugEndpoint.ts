// Optional, off by default (config.debug_port unset) -- a purely local
// diagnostic endpoint, never used for dispatch (MULTIUSER_PLAN.md §1.11).

import { createServer } from "node:http";
import { log } from "../log.js";
import type { MachineSetup } from "./activeBuild.js";
import type { Activity } from "./activity.js";
import type { WorkerConfig } from "./config.js";

export function startDebugEndpoint(config: WorkerConfig, activity: Activity, machine: MachineSetup): void {
  if (!config.debug_port) return;
  const debugServer = createServer((req, res) => {
    if (req.url === "/health") {
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          ok: true,
          // No machine_id: it is the key a machine enrols with, and anything
          // that can reach this port could read it (security finding C1).
          busy: activity.busy,
          backend: machine.backend,
          active_build: machine.activeBuild?.tag ?? null,
          active_job: activity.currentJobReport,
        })
      );
      return;
    }
    res.statusCode = 404;
    res.end(JSON.stringify({ error: "not found" }));
  });
  debugServer.listen(config.debug_port, "127.0.0.1", () => {
    log.info(
      `[worker ${config.worker_name}] debug endpoint listening on 127.0.0.1:${config.debug_port} (local troubleshooting only)`
    );
  });
}
