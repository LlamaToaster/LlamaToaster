#!/usr/bin/env tsx
/**
 * CLI for managing the closed-beta GitHub allowlist in SQLite.
 *
 * Usage:
 *   npm run allowlist -- status
 *   npm run allowlist -- enable | disable
 *   npm run allowlist -- list
 *   npm run allowlist -- add <github-login-or-numeric-id> [note...]
 *   npm run allowlist -- remove <id-or-login-or-numeric-id>
 */
import "../server/src/load-env.js";
import { closeDb } from "../server/src/db/migrate.js";
import { repo } from "../server/src/db/repo.js";
import { accessRequestRepo, allowlistRepo } from "../server/src/db/betaRepo.js";

const [, , cmd = "list", ...args] = process.argv;

try {
  switch (cmd) {
    case "status": {
      const enabled = repo.appSettingsRepo.get().registrationAllowlistOnly;
      const entries = allowlistRepo.list();
      console.log(`Closed-beta allowlist: ${enabled ? "ENABLED" : "DISABLED"} (${entries.length} entries)`);
      break;
    }
    case "enable": {
      repo.appSettingsRepo.setRegistrationAllowlistOnly(true);
      console.log("Closed-beta allowlist ENABLED.");
      break;
    }
    case "disable": {
      repo.appSettingsRepo.setRegistrationAllowlistOnly(false);
      console.log("Closed-beta allowlist DISABLED (open sign-in).");
      break;
    }
    case "list": {
      const entries = allowlistRepo.list();
      const enabled = repo.appSettingsRepo.get().registrationAllowlistOnly;
      console.log(`Mode: ${enabled ? "allowlist-only" : "open"} | Entries: ${entries.length}`);
      for (const e of entries) {
        const who = [e.providerLogin ? `@${e.providerLogin}` : null, e.providerUserId ? `id:${e.providerUserId}` : null]
          .filter(Boolean)
          .join(" ");
        const status = e.claimedAt ? `active (${new Date(e.claimedAt).toISOString().slice(0, 10)})` : "approved";
        const note = e.note ? ` — ${e.note}` : "";
        console.log(`  ${e.id.slice(0, 8)}  ${e.provider}  ${who}  [${status}]${note}`);
      }
      break;
    }
    case "add": {
      const target = args[0];
      if (!target) {
        console.error("Usage: npm run allowlist -- add <github-login-or-numeric-id> [note...]");
        process.exit(1);
      }
      const note = args.slice(1).join(" ").trim() || null;
      const cleaned = target.trim().replace(/^@+/, "");
      const isNumeric = /^\d+$/.test(cleaned);
      const entry = allowlistRepo.add({
        provider: "github",
        providerUserId: isNumeric ? cleaned : null,
        providerLogin: isNumeric ? null : cleaned,
        note,
      });
      console.log(
        `Added: ${entry.id} (${entry.providerLogin ? `@${entry.providerLogin}` : `id:${entry.providerUserId}`})`
      );
      break;
    }
    case "requests": {
      const requests = accessRequestRepo.list();
      console.log(`Pending access requests: ${requests.length}`);
      for (const r of requests) {
        const who = `${r.providerLogin ? `@${r.providerLogin}` : "(no login)"} #${r.providerUserId}`;
        const last = new Date(r.lastSeenAt).toISOString().slice(0, 16).replace("T", " ");
        console.log(`  ${r.id.slice(0, 8)}  ${r.provider}  ${who}  (${r.attempts}x, last ${last})`);
      }
      break;
    }
    case "approve": {
      const target = args[0];
      if (!target) {
        console.error("Usage: npm run allowlist -- approve <request-id-or-login-or-numeric-id> [note...]");
        process.exit(1);
      }
      const note = args.slice(1).join(" ").trim() || null;
      const entry = accessRequestRepo.approve(target, note);
      if (!entry) {
        console.error(`No pending request matching: ${target}`);
        process.exit(1);
      }
      console.log(`Approved: ${entry.providerLogin ? `@${entry.providerLogin}` : ""} #${entry.providerUserId}`);
      break;
    }
    case "remove":
    case "rm": {
      const target = args[0];
      if (!target) {
        console.error("Usage: npm run allowlist -- remove <id-or-login-or-numeric-id>");
        process.exit(1);
      }
      const removed = allowlistRepo.removeByIdentifier("github", target);
      if (removed) {
        console.log(`Removed: ${target}`);
      } else {
        console.error(`Not found: ${target}`);
        process.exit(1);
      }
      break;
    }
    default: {
      console.error(`Unknown command: ${cmd}`);
      console.error(
        "Commands: status | enable | disable | list | add <login|id> [note] | requests | approve <id|login> [note] | remove <id|login>"
      );
      process.exit(1);
    }
  }
} finally {
  closeDb();
}
