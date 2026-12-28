// All database access. Everything is used through `repo`; the queries live by topic in ./repo/.
import { modelRepo } from "./repo/models.js";
import { catalogRepo } from "./repo/catalog.js";
import { testRepo } from "./repo/tests.js";
import { testProgressRepo } from "./repo/testProgress.js";
import { resultRepo } from "./repo/results.js";
import { importRepo } from "./repo/imports.js";
import { workerRepo } from "./repo/workers.js";
import { queueRepo } from "./repo/queue.js";
import { userRepo, legacyHistoryRepo } from "./repo/users.js";
import { sessionRepo } from "./repo/sessions.js";
import { aiUsageRepo } from "./repo/aiUsage.js";
import { adminRepo } from "./repo/admin.js";
import { communityRepo } from "./repo/community.js";
import { appSettingsRepo } from "./repo/appSettings.js";
import { limitsRepo } from "./repo/limits.js";
import { probeAttemptsRepo } from "./repo/probeAttempts.js";
import { qualityRepo } from "./repo/quality.js";

export { deriveModelId } from "./repo/models.js";
export { HF_HEADER_MAX_ATTEMPTS, HF_HEADER_READER } from "./repo/catalog.js";
export type { ImportedResultRow } from "./repo/imports.js";
export { type WorkerEnrolment, type WorkerReenrolment, MAX_PENDING_REENROLMENTS } from "./repo/workerEnrolment.js";
export type { UserRecord, Identity } from "./repo/users.js";
export type { SessionRecord } from "./repo/sessions.js";
export { DEFAULT_COMMUNITY_MIN_CONTRIBUTORS, communityMinContributors } from "./repo/community.js";
export type { VerifiedLimitInput, VerifiedLimit } from "./repo/limits.js";
export type { ProbeAttemptsInput, ProbeAttemptRow } from "./repo/probeAttempts.js";
export type { QualityRowInput, QualityRow } from "./repo/quality.js";

export const repo = {
  ...modelRepo,
  ...catalogRepo,
  ...testRepo,
  ...testProgressRepo,
  ...resultRepo,
  ...importRepo,
  ...legacyHistoryRepo,
  workerRepo,
  queueRepo,
  userRepo,
  sessionRepo,
  aiUsageRepo,
  adminRepo,
  communityRepo,
  appSettingsRepo,
  limitsRepo,
  probeAttemptsRepo,
  qualityRepo,
};
