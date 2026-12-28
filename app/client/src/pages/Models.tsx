import { useEffect, useMemo, useState } from "react";
import { api } from "../api/client";
import { FitCheckDialog, type FitDialogRequest, type FitItem } from "../components/modelFit/FitCheckDialog";
import { type FitMarkState, useModelFit } from "../components/modelFit/useModelFit";
import { ActiveDownloads } from "../components/models/ActiveDownloads";
import { AddModelForm } from "../components/models/AddModelForm";
import {
  loadDisplayPrefs,
  loadStringList,
  OPEN_MODEL_GROUPS_KEY,
  OPEN_WORKER_SECTIONS_KEY,
  persistDisplayPrefs,
  persistStringList,
} from "../components/models/displayPrefs";
import type { FitPrompt } from "../components/models/fitItems";
import { HfSearchSection } from "../components/models/HfSearchSection";
import { ModelFilterBar } from "../components/models/ModelFilterBar";
import { useDownloads } from "../components/models/useDownloads";
import { useHfSearch } from "../components/models/useHfSearch";
import { useModelCatalog } from "../components/models/useModelCatalog";
import { useModelFilters } from "../components/models/useModelFilters";
import { WorkerModels } from "../components/models/WorkerModels";
import { ModelFitTable } from "../components/optimize/ModelFitTable";
import type { Worker } from "../types";

export function Models() {
  const [workers, setWorkers] = useState<Worker[]>([]);
  // The machine that downloads go to and that "Refresh Models" re-reads.
  const [downloadWorker, setDownloadWorker] = useState("");
  const [openWorkerIds, setOpenWorkerIds] = useState<string[]>(() => loadStringList(OPEN_WORKER_SECTIONS_KEY));
  const [openGroupKeys, setOpenGroupKeys] = useState<string[]>(() => loadStringList(OPEN_MODEL_GROUPS_KEY));
  // Read once per mount -- the filters' and the search's own state seeds from it.
  const [initialPrefs] = useState(loadDisplayPrefs);

  const workerIds = useMemo(() => workers.map((w) => w.id), [workers]);
  const modelFit = useModelFit(workerIds);
  const [fitDialog, setFitDialog] = useState<FitDialogRequest | null>(null);

  const catalog = useModelCatalog(downloadWorker);
  const { models, locations, modelsMsg, refreshModelsMsg, loadModels, loadLocations } = catalog;

  useEffect(() => {
    void loadModels();
    void loadLocations();
    (async () => {
      const list = await api.listWorkers();
      setWorkers(list);
      if (list.length === 1) setDownloadWorker(list[0].id);
    })();
    // Once on mount. The catalog's loaders are new functions every render
    // but read nothing from it, so listing them would only refetch each render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const search = useHfSearch(initialPrefs);
  const { hfParamsLoIndex, hfParamsHiIndex, hfSortField, hfSortDir, setHfMsg } = search;
  const downloads = useDownloads({ downloadWorker, setHfMsg, loadModels, loadLocations });
  const filters = useModelFilters(models, workers, locations, initialPrefs);
  const { authorFilter, familyFilter, paramsLoIndex, paramsHiIndex, sortField, sortDir, modelsByWorker } = filters;

  useEffect(() => {
    persistStringList(OPEN_WORKER_SECTIONS_KEY, openWorkerIds);
  }, [openWorkerIds]);

  useEffect(() => {
    persistStringList(OPEN_MODEL_GROUPS_KEY, openGroupKeys);
  }, [openGroupKeys]);

  useEffect(() => {
    persistDisplayPrefs({
      authorFilter,
      familyFilter,
      paramsLoIndex,
      paramsHiIndex,
      sortField,
      sortDir,
      hfParamsLoIndex,
      hfParamsHiIndex,
      hfSortField,
      hfSortDir,
    });
  }, [
    authorFilter,
    familyFilter,
    paramsLoIndex,
    paramsHiIndex,
    sortField,
    sortDir,
    hfParamsLoIndex,
    hfParamsHiIndex,
    hfSortField,
    hfSortDir,
  ]);

  function toggleWorkerOpen(workerId: string, isOpen: boolean) {
    setOpenWorkerIds((ids) => {
      if (isOpen) return ids.includes(workerId) ? ids : [...ids, workerId];
      return ids.includes(workerId) ? ids.filter((id) => id !== workerId) : ids;
    });
  }

  function toggleGroupOpen(key: string) {
    setOpenGroupKeys((keys) => (keys.includes(key) ? keys.filter((k) => k !== key) : [...keys, key]));
  }

  // A mark with an answer opens that answer; anything else opens the prompt.
  function openFitForOne(item: FitItem, workerId: string | undefined, state: FitMarkState) {
    setFitDialog({
      title: item.label,
      scope: "one",
      items: [item],
      workerId,
      showResult: state.kind === "answered",
    });
  }

  const fit: FitPrompt = {
    stateOf: modelFit.stateOf,
    openForOne: openFitForOne,
    openForAll: (title, items, workerId) => setFitDialog({ title, scope: "all", items, workerId }),
  };

  return (
    <div>
      {fitDialog && (
        <FitCheckDialog
          request={fitDialog}
          workers={workers}
          fit={modelFit}
          onClose={() => setFitDialog(null)}
          onMachineChosen={(id) => {
            if (!fitDialog.workerId) setDownloadWorker(id);
          }}
        />
      )}
      <h1 className="m-0 font-display text-[32px] font-semibold leading-tight text-fg">Models</h1>
      <p className="mt-1 text-sm text-muted">
        The model catalog (filenames and metadata) is shared across every user, so downloads can be deduplicated — a
        filename you register or download may be visible to others. Benchmark results reach other users only as
        averages, never with your name, account or hostname. An average may come from a single machine.
      </p>

      <div className="mt-6">
        <ModelFitTable />
      </div>

      <section className="mt-6">
        <h2 className="text-sm font-semibold text-muted">My models</h2>
        {models.length === 0 ? (
          <p className="mt-2 text-sm text-muted">No models registered yet.</p>
        ) : (
          <>
            <ModelFilterBar
              filters={filters}
              workers={workers}
              downloadWorker={downloadWorker}
              setDownloadWorker={setDownloadWorker}
              catalog={catalog}
            />

            <div className="mt-3 flex flex-col gap-3">
              {modelsByWorker.map(({ worker, subset, groups, orphans }) => (
                <WorkerModels
                  key={worker.id}
                  worker={worker}
                  subset={subset}
                  groups={groups}
                  orphans={orphans}
                  open={openWorkerIds.includes(worker.id)}
                  onToggle={(isOpen) => toggleWorkerOpen(worker.id, isOpen)}
                  openGroupKeys={openGroupKeys}
                  toggleGroupOpen={toggleGroupOpen}
                  fit={fit}
                  catalog={catalog}
                />
              ))}
            </div>
            {modelsMsg && <p className="mt-3 text-sm text-muted">{modelsMsg}</p>}
            {refreshModelsMsg && <p className="mt-3 text-sm text-muted">{refreshModelsMsg}</p>}
          </>
        )}
      </section>

      {Object.keys(downloads.downloading).length > 0 && <ActiveDownloads downloads={downloads} workers={workers} />}

      <AddModelForm loadModels={loadModels} />

      <HfSearchSection
        search={search}
        workers={workers}
        setDownloadWorker={setDownloadWorker}
        downloadWorker={downloadWorker}
        downloads={downloads}
        catalog={catalog}
        fit={fit}
      />
    </div>
  );
}
