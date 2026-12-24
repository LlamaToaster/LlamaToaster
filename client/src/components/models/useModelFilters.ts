// Filters and sorting of the "My models" list, and that list per machine.

import { useEffect, useMemo, useState } from "react";
import { buildModelGroups } from "../../modelGrouping";
import type { Model, Worker } from "../../types";
import { modelAuthor, modelFamily, modelParamsB } from "../../utils";
import { paramsInRange } from "../ParamsRangeSlider";
import type { DisplayPrefs } from "./displayPrefs";
import { orphanDrafts, sortModelGroups } from "./modelRows";
import type { SortDir, SortField } from "./sortOptions";

export type ModelFilters = ReturnType<typeof useModelFilters>;

export function useModelFilters(
  models: Model[],
  workers: Worker[],
  locations: Record<string, string[]>,
  initialPrefs: DisplayPrefs
) {
  const [authorFilter, setAuthorFilter] = useState(initialPrefs.authorFilter);
  const [familyFilter, setFamilyFilter] = useState(initialPrefs.familyFilter);
  const [paramsLoIndex, setParamsLoIndex] = useState(initialPrefs.paramsLoIndex);
  const [paramsHiIndex, setParamsHiIndex] = useState(initialPrefs.paramsHiIndex);
  const [sortField, setSortField] = useState<SortField>(initialPrefs.sortField);
  const [sortDir, setSortDir] = useState<SortDir>(initialPrefs.sortDir);

  const enrichedModels = useMemo(
    () =>
      models.map((m) => ({
        model: m,
        author: modelAuthor(m),
        family: modelFamily(m),
        paramsB: modelParamsB(m),
      })),
    [models]
  );
  // Only offer authors/families that actually have a file on some configured
  // worker right now -- a registered-but-unlocated model (e.g. its file was
  // deleted from every worker) shouldn't populate these filters with a value
  // that would then show zero results everywhere.
  const presentModels = useMemo(
    () => enrichedModels.filter((e) => (locations[e.model.id]?.length ?? 0) > 0),
    [enrichedModels, locations]
  );
  const authorOptions = useMemo(
    () => Array.from(new Set(presentModels.map((e) => e.author))).sort(),
    [presentModels]
  );
  const familyOptions = useMemo(
    () => Array.from(new Set(presentModels.map((e) => e.family))).sort(),
    [presentModels]
  );
  const filteredModels = useMemo(() => {
    let list = enrichedModels;
    if (authorFilter) list = list.filter((e) => e.author === authorFilter);
    if (familyFilter) list = list.filter((e) => e.family === familyFilter);
    list = list.filter((e) => paramsInRange(e.paramsB, paramsLoIndex, paramsHiIndex));
    return list.map((e) => e.model);
  }, [enrichedModels, authorFilter, familyFilter, paramsLoIndex, paramsHiIndex]);

  // Buckets the filtered models by where their file actually lives -- one
  // entry per configured worker plus a trailing "not found anywhere" bucket,
  // each independently grouped via buildModelGroups (quant siblings +
  // nested MTP drafts, shared with NewRun's ModelPicker).
  const modelsByWorker = useMemo(
    () =>
      workers.map((w) => {
        const subset = filteredModels.filter((m) => locations[m.id]?.includes(w.id));
        const groups = sortModelGroups(buildModelGroups(subset), sortField, sortDir);
        return { worker: w, subset, groups, orphans: orphanDrafts(subset, groups) };
      }),
    [workers, filteredModels, locations, sortField, sortDir]
  );

  // A remembered author/family filter can outlive the last model it matched
  // (that file was deleted since) -- the <select> would then show "All"
  // while still filtering everything out. Only judged once there's data.
  useEffect(() => {
    if (presentModels.length === 0) return;
    if (authorFilter && !authorOptions.includes(authorFilter)) setAuthorFilter("");
    if (familyFilter && !familyOptions.includes(familyFilter)) setFamilyFilter("");
  }, [presentModels, authorOptions, familyOptions, authorFilter, familyFilter]);

  return {
    authorFilter,
    setAuthorFilter,
    familyFilter,
    setFamilyFilter,
    paramsLoIndex,
    setParamsLoIndex,
    paramsHiIndex,
    setParamsHiIndex,
    sortField,
    setSortField,
    sortDir,
    setSortDir,
    authorOptions,
    familyOptions,
    modelsByWorker,
  };
}
