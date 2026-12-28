type KeyedArea = Pick<chrome.storage.StorageArea, "get"> & { getKeys?: () => Promise<string[]> };

/** Every key in a storage area without reading the values (local storage holds up to
 * 400 files' cached facts). Chrome 130+ has getKeys; elsewhere it reads them all. */
export async function storedKeys(area: KeyedArea): Promise<string[]> {
  return typeof area.getKeys === "function" ? area.getKeys() : Object.keys(await area.get(null));
}
