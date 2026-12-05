import { useQuery } from '@tanstack/react-query';
import {
  listModelFiles,
  getListModelFilesQueryKey,
} from '@workspace/api-client-react';

export interface GgufFile {
  path: string;
  /** File size in bytes, when known (0 if the size lookup was unavailable). */
  size: number;
}

export function isMmprojFile(filename: string | undefined): boolean {
  if (!filename) return false;
  const base = filename.split('/').pop()?.toLowerCase() ?? filename.toLowerCase();
  if (!base.endsWith('.gguf')) return false;
  return base.includes('mmproj') || base.includes('clip') || base.startsWith('projector');
}

export function isMainModelFile(filename: string | undefined): boolean {
  if (!filename) return false;
  const base = filename.split('/').pop()?.toLowerCase() ?? filename.toLowerCase();
  if (!base.endsWith('.gguf')) return false;
  return !isMmprojFile(filename);
}

interface HfTreeEntry {
  type: 'file' | 'directory';
  path: string;
  size?: number;
}

/**
 * File sizes are a nice-to-have (they drive the "recommended quant" hints and
 * the size label). The authoritative file *list* comes from the orchestrator so
 * gated/private repos are accessible with the server-side HF token. Sizes are
 * enriched best-effort from the public HF tree API; if that call fails (gated
 * repo, rate limit) we degrade gracefully to paths without sizes.
 *
 * `recursive=true` is required so files nested in per-quantization subfolders
 * (e.g. `UD-Q4_K_M/name.gguf`) are included; the top-level listing would return
 * only directories for such repos and leave every size at 0.
 */
async function fetchSizes(repo: string): Promise<Record<string, number>> {
  const encodedRepo = repo.split('/').map(encodeURIComponent).join('/');
  const res = await fetch(
    `https://huggingface.co/api/models/${encodedRepo}/tree/main?recursive=true`,
  );
  if (!res.ok) return {};
  const entries: HfTreeEntry[] = await res.json();
  const sizes: Record<string, number> = {};
  for (const entry of entries) {
    if (entry?.type === 'file' && typeof entry.path === 'string') {
      sizes[entry.path] = typeof entry.size === 'number' ? entry.size : 0;
    }
  }
  return sizes;
}

export function useHuggingFaceGgufFiles(repo: string) {
  const enabled = repo.length >= 3;

  const filesQuery = useQuery({
    queryKey: getListModelFilesQueryKey({ repo }),
    queryFn: ({ signal }) => listModelFiles({ repo }, { signal }),
    enabled,
    staleTime: 5 * 60 * 1000,
    retry: 1,
  });

  const paths = filesQuery.data?.files ?? [];

  const sizesQuery = useQuery({
    queryKey: ['hf-gguf-sizes-v3', repo],
    queryFn: () => fetchSizes(repo),
    enabled: enabled && paths.length > 0,
    staleTime: 5 * 60 * 1000,
    retry: 0,
  });

  const sizes = sizesQuery.data ?? {};
  const data: GgufFile[] = paths.map((path) => ({ path, size: sizes[path] ?? 0 }));

  // Sort smallest-first when sizes are known; otherwise keep server order
  // (which is already deterministic) but always push mmproj files last.
  const hasSizes = Object.keys(sizes).length > 0;
  data.sort((a, b) => {
    const aMm = isMmprojFile(a.path) ? 1 : 0;
    const bMm = isMmprojFile(b.path) ? 1 : 0;
    if (aMm !== bMm) return aMm - bMm;
    if (hasSizes && a.size !== b.size) return a.size - b.size;
    return a.path.localeCompare(b.path);
  });

  return {
    data,
    // Only the authoritative file-list fetch blocks the picker. Size
    // enrichment is best-effort and must never lock the user out of selecting
    // an already-loaded file.
    isFetching: filesQuery.isFetching,
    isEnriching: sizesQuery.isFetching,
    error: filesQuery.error as Error | null,
    refetch: filesQuery.refetch,
  };
}