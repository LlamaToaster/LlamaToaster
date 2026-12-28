// Built by build.mjs (virtualPlugin): icons/toaster.svg as a markup tree (svgTree.mjs).
declare module "virtual:toaster-svg" {
  const svg: import("../../shared/markup").MarkupElement;
  export default svg;
}

// Tests only: vitest (Vite) reads a file in as text with ?raw.
declare module "*.html?raw" {
  const text: string;
  export default text;
}
