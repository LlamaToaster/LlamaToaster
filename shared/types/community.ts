// Community aggregates across users.

// Multi-user Stage 5 (MULTIUSER_PLAN.md §5.4) -- the AI assistant's one
// cross-tenant read (§5.3). No minimum contributor count is enforced (the
// original k>=5 anonymity floor was deliberately dropped -- collecting five
// identical hardware/model/backend combos was unrealistic in practice), so a
// row may describe as few as a single opted-in contributor. There is no
// field here and no code path that can carry a UUID or per-user identifier,
// but contributorCount itself should always be shown/considered by callers.
export interface CommunityAggregateRow {
  modelId: string;
  modelFilename: string | null;
  backend: string;
  testType: string;
  platform: string | null;
  gpuModel: string | null;
  contributorCount: number;
  runCount: number;
  avgTps: number;
  avgRamPeakMib: number | null;
  avgVramPeakMib: number | null;
}

export interface CommunityAggregateFilters {
  modelId?: string;
  backend?: string;
  platform?: string;
  gpuModel?: string;
}

// One (dimension, value) pair that currently has at least one opted-in
// contributor -- lets a caller discover valid CommunityAggregateFilters
// values instead of guessing one blind. No minimum contributor count is
// enforced (see CommunityAggregateRow's own doc comment).
export interface CommunityFacetValue {
  value: string;
  contributorCount: number;
}

export interface CommunityFacets {
  models: (CommunityFacetValue & { modelId: string })[];
  backends: CommunityFacetValue[];
  platforms: CommunityFacetValue[];
  gpuModels: CommunityFacetValue[];
  // When this facets snapshot was computed (ISO string). Absent for rows
  // predating the field -- the client treats that as "stale, refresh".
  lastUpdated?: string;
}
