// How the two lists on the Models page can be sorted.

export type SortField = "created" | "author" | "family" | "params" | "size";
export type SortDir = "asc" | "desc";

export const SORT_OPTIONS: { value: SortField; label: string }[] = [
  { value: "created", label: "Date added" },
  { value: "author", label: "Author" },
  { value: "family", label: "Family" },
  { value: "params", label: "Parameters" },
  { value: "size", label: "Size" },
];

// "Name (A-Z)" and "Parameters" (the old client-side-only sort options) are
// gone -- HF's search API has no equivalent for either, and now that results
// are real paginated pages (app/server/src/hf.ts), a client-only re-sort would
// only ever see the current page's 15 items, not the true global order,
// which would be actively misleading rather than just a lesser feature.
export type HfSortField = "relevance" | "downloads" | "likes" | "newest" | "updated";

export const HF_SORT_OPTIONS: { value: HfSortField; label: string }[] = [
  { value: "relevance", label: "Relevance" },
  { value: "downloads", label: "Downloads" },
  { value: "likes", label: "Likes" },
  { value: "newest", label: "Newest" },
  { value: "updated", label: "Recently updated" },
];

// Maps the client's sort dropdown to HF's own API sort field names --
// "relevance" sends no sort param at all (HF's default search-relevance
// ordering).
export const HF_SORT_SERVER_FIELD: Partial<Record<HfSortField, "downloads" | "likes" | "createdAt" | "lastModified">> =
  {
    downloads: "downloads",
    likes: "likes",
    newest: "createdAt",
    updated: "lastModified",
  };
