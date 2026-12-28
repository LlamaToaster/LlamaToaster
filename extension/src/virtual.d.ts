// Built by build.mjs (virtualPlugin).
declare module "virtual:toaster-svg" {
  const svg: string;
  export default svg;
}

// Tests only: vitest (Vite) reads a file in as text with ?raw.
declare module "*.html?raw" {
  const text: string;
  export default text;
}
