// Quant names the file-name patterns in app/server/src/hf.ts and
// app/client/src/modelGrouping.ts don't know: ternary (TQ1_0, TQ2_0, also glued to a
// "P" as in "-PTQ1_0" / "-PQ2_0") and NVFP4. Asked only when those patterns find
// nothing, so a name they already read never changes.
const EXTRA_QUANT_PATTERN = /(?:^|[-_.])(UD[-_])?(?:P(?=T?Q[12]_0))?(TQ[12]_0|Q2_0|NVFP4)(?=[-_.]|$)/i;

export function extraQuant(filename: string): string | null {
  const m = filename.match(EXTRA_QUANT_PATTERN);
  if (!m) return null;
  return (m[1] ? "UD-" : "") + m[2].toUpperCase();
}
