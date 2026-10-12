import { useCallback, useMemo, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  getBulkDeployJob,
  getGetBulkDeployJobQueryKey,
} from '@workspace/api-client-react';
import type {
  BulkDeployFailure,
  BulkDeployJob,
  BulkDeployJobStatus,
  BulkDeployJobWorkloadType,
} from '@workspace/api-client-react';

/**
 * The bulk deploy job contract is owned by the generated OpenAPI client
 * (`POST /api/bulk-deployments` returns HTTP 202 with this shape; poll
 * `GET /api/bulk-deployments/{jobId}` until a terminal status).
 *
 * The authoritative job state lives on the server; the browser only retains
 * the job id so polling can resume after a page refresh.
 *
 * These aliases preserve the historical names exported from this module while
 * sourcing the actual protocol shape from the generated types — never
 * re-declare the contract locally.
 */
export type BulkJobStatus = BulkDeployJobStatus;
export type BulkWorkloadType = BulkDeployJobWorkloadType;
export type { BulkDeployFailure, BulkDeployJob };

/** localStorage key holding ONLY the active/recent bulk deploy job id. */
export const BULK_DEPLOY_JOB_STORAGE_KEY = 'orchestrator.bulkDeployJobId';

/** Poll cadence while a job is queued/running (or before the first status). */
const POLL_INTERVAL_MS = 1500;

/** Statuses that mean the job is still doing work. */
const ACTIVE_STATUSES: ReadonlySet<BulkJobStatus> = new Set<BulkJobStatus>([
  'queued',
  'running',
]);

function isActiveStatus(status: BulkJobStatus | undefined): boolean {
  return status === undefined || ACTIVE_STATUSES.has(status);
}

/** Defensive read — safe for SSR/tests where `window`/storage is unavailable. */
function readStoredJobId(): string | null {
  if (typeof window === 'undefined') return null;
  try {
    const value = window.localStorage.getItem(BULK_DEPLOY_JOB_STORAGE_KEY);
    return value && value.trim() ? value : null;
  } catch {
    return null;
  }
}

/** Defensive write — storage may be blocked (private mode, quota, tests). */
function writeStoredJobId(jobId: string | null): void {
  if (typeof window === 'undefined') return;
  try {
    if (jobId) {
      window.localStorage.setItem(BULK_DEPLOY_JOB_STORAGE_KEY, jobId);
    } else {
      window.localStorage.removeItem(BULK_DEPLOY_JOB_STORAGE_KEY);
    }
  } catch {
    /* ignore storage failures — polling still works in-memory */
  }
}

export interface UseBulkDeployJobResult {
  /** Active/recent job id (restored from storage on mount). */
  jobId: string | null;
  /** Latest server-side job state, or undefined before the first response. */
  job: BulkDeployJob | undefined;
  /** True only while the very first fetch for the current id is in flight. */
  isLoading: boolean;
  /** True whenever a fetch (including a background poll) is in flight. */
  isFetching: boolean;
  /** Fetch error, e.g. a 404 for a job id evicted from server memory. */
  error: Error | null;
  /** Whether the job is queued/running or its status is not yet known. */
  isActive: boolean;
  /** Persist a newly accepted job id and begin polling it. */
  startJob: (jobId: string) => void;
  /** Forget the current job id (state + storage + cached query). */
  clearJob: () => void;
}

/**
 * Polls a server-owned bulk deploy job and survives a page refresh by keeping
 * only the job id in `localStorage` (`orchestrator.bulkDeployJobId`).
 *
 * Polling runs every {@link POLL_INTERVAL_MS} while the status is `queued` or
 * `running` (or until the first status is known) and stops on any terminal
 * status. A missing (404) job is exposed via `error` and does not retry-loop.
 */
export function useBulkDeployJob(): UseBulkDeployJobResult {
  const queryClient = useQueryClient();
  const [jobId, setJobId] = useState<string | null>(() => readStoredJobId());

  const query = useQuery<BulkDeployJob, Error>({
    queryKey: getGetBulkDeployJobQueryKey(jobId ?? ''),
    queryFn: ({ signal }) => getBulkDeployJob(jobId as string, { signal }),
    enabled: Boolean(jobId),
    refetchInterval: (q) => {
      if (!jobId) return false;
      const status = (q.state.data as BulkDeployJob | undefined)?.status;
      const errorStatus = (q.state.error as { status?: number } | null)?.status;
      // A job evicted from server memory will never resolve — stop polling.
      if (errorStatus === 404) return false;
      return isActiveStatus(status) ? POLL_INTERVAL_MS : false;
    },
    retry: (failureCount, error) => {
      // Never hammer a missing/terminal 404.
      if ((error as { status?: number })?.status === 404) return false;
      return failureCount < 2;
    },
    staleTime: 0,
  });

  const startJob = useCallback((nextJobId: string) => {
    const trimmed = nextJobId?.trim();
    if (!trimmed) return;
    writeStoredJobId(trimmed);
    setJobId(trimmed);
  }, []);

  const clearJob = useCallback(() => {
    const current = jobId;
    writeStoredJobId(null);
    setJobId(null);
    if (current) {
      queryClient.removeQueries({ queryKey: getGetBulkDeployJobQueryKey(current) });
    }
  }, [jobId, queryClient]);

  const job = query.data;
  const error = (query.error as Error | null) ?? null;
  const isActive = Boolean(jobId) && isActiveStatus(job?.status);

  return useMemo(
    () => ({
      jobId,
      job,
      isLoading: Boolean(jobId) && query.isLoading,
      isFetching: query.isFetching,
      error,
      isActive,
      startJob,
      clearJob,
    }),
    [jobId, job, query.isLoading, query.isFetching, error, isActive, startJob, clearJob],
  );
}