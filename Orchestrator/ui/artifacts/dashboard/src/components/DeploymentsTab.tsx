import { useState, useMemo, useEffect, useRef } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useListDeployments, useStopDeployment, useRestartDeployment, useDeleteDeployment, useBulkDelete, getDeployment, customFetch } from '@workspace/api-client-react';
import type { Deployment } from '@workspace/api-client-react';
import { useQueryInvalidation } from '@/hooks/useQueryInvalidation';
import { useBulkDeployJob } from '@/hooks/useBulkDeployJob';
import { downloadDeploymentNotebook } from '@/lib/notebookDownload';
import { StatusBadge, ALL_STATUSES } from './StatusBadge';
import { DeployModal } from './DeployModal';
import { ConfirmDialog } from './ConfirmDialog';
import { QueryErrorState } from './QueryErrorState';
import { DeploymentDetailDialog } from './DeploymentDetailDialog';
import { Checkbox } from '@/components/ui/checkbox';
import { Button } from '@/components/ui/button';
import { useToast } from '@/hooks/use-toast';
import { formatDistanceToNow } from 'date-fns';
import { Loader2, Square, ExternalLink, RefreshCw, Box, Eye, EyeOff, RotateCcw, Lock, Unlock, Trash2, Copy, ChevronLeft, ChevronRight, Download, Info, X, AlertCircle } from 'lucide-react';
import {
  Card,
  CardContent,
  CardFooter,
  CardHeader,
  CardTitle,
  CardDescription,
} from '@/components/ui/card';
import { cn } from '@/lib/utils';
import { getListDeploymentsQueryKey, getGetBulkDeployJobQueryKey } from '@workspace/api-client-react';

const FILTER_COLORS: Record<string, string> = {
  all:       'border-border text-foreground bg-muted/40 hover:bg-muted',
  running:   'border-green-500/30 text-green-400 bg-green-500/10 hover:bg-green-500/20',
  queued:    'border-blue-500/30 text-blue-400 bg-blue-500/10 hover:bg-blue-500/20',
  created:   'border-amber-500/30 text-amber-400 bg-amber-500/10 hover:bg-amber-500/20',
  completed: 'border-sky-500/30 text-sky-400 bg-sky-500/10 hover:bg-sky-500/20',
  stopped:   'border-slate-500/30 text-slate-400 bg-slate-500/10 hover:bg-slate-500/20',
  error:     'border-red-500/30 text-red-400 bg-red-500/10 hover:bg-red-500/20',
};

const ACTIVE_FILTER_COLORS: Record<string, string> = {
  all:       'border-border bg-muted text-foreground',
  running:   'border-green-500/50 bg-green-500/20 text-green-300',
  queued:    'border-blue-500/50 bg-blue-500/20 text-blue-300',
  created:   'border-amber-500/50 bg-amber-500/20 text-amber-300',
  completed: 'border-sky-500/50 bg-sky-500/20 text-sky-300',
  stopped:   'border-slate-500/50 bg-slate-500/20 text-slate-300',
  error:     'border-red-500/50 bg-red-500/20 text-red-300',
};

type FilterKey = 'all' | (typeof ALL_STATUSES)[number];

const THREE_MINUTES_MS = 3 * 60 * 1000;

const TERMINAL_BULK_STATUSES = new Set(['completed', 'partially_completed', 'failed']);

/** Human label + classes for each server-side bulk deploy job status. */
const BULK_JOB_STATUS_META: Record<string, { label: string; className: string }> = {
  queued: { label: 'Queued', className: 'bg-blue-500/10 text-blue-400 border-blue-500/30' },
  running: { label: 'Running', className: 'bg-amber-500/10 text-amber-400 border-amber-500/30' },
  completed: { label: 'Completed', className: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30' },
  partially_completed: { label: 'Partially completed', className: 'bg-amber-500/10 text-amber-400 border-amber-500/30' },
  failed: { label: 'Failed', className: 'bg-destructive/10 text-destructive-text border-destructive/30' },
};

/** A deployment is visible by default if it's running OR was created within the last 3 minutes. */
function isDefaultVisible(dep: { notebook_status?: string | null; status?: string | null; created_at: number }): boolean {
  const isRunning = (dep.notebook_status ?? dep.status) === 'running';
  const isRecent = dep.created_at * 1000 > Date.now() - THREE_MINUTES_MS;
  return isRunning || isRecent;
}

/**
 * Turn a restart failure into an actionable message.
 *
 * The generated `ApiError` message already embeds the HTTP status plus the
 * server's `detail` (e.g. the 400 "llama-server binary SHA256 is not set..." or
 * the 502 "Could not stop the running Kaggle session..."), so it is preferred
 * as-is. The two statuses worth spelling out for the user are handled
 * explicitly instead of surfacing a bare "HTTP 409 Conflict".
 */
function restartErrorMessage(error: unknown): string {
  const status = (error as { status?: number } | null)?.status;
  if (status === 409) {
    return 'A restart is already in progress for this deployment. Please wait and try again.';
  }
  if (status === 404) {
    return 'This deployment no longer exists. Refresh the list to see the current deployments.';
  }
  const message = (error as Error | null)?.message;
  return message && message.trim() ? message : 'Unknown error occurred';
}

export function DeploymentsTab() {
  const [activeFilter, setActiveFilter] = useState<FilterKey>('all');
  const [page, setPage] = useState(1);
  const PAGE_SIZE = 25;
  // Server-side filtering/pagination: only lightweight, matching records are
  // fetched. `status` is omitted for the "all" chip.
  const listParams = useMemo(
    () => ({
      page,
      page_size: PAGE_SIZE,
      ...(activeFilter !== 'all' ? { status: activeFilter } : {}),
    }),
    [page, activeFilter],
  );
  const { data, isLoading, isFetching, isError, error, refetch } = useListDeployments(listParams, {
    query: { refetchInterval: 5000, queryKey: getListDeploymentsQueryKey(listParams) },
  });
  const stopDeployment = useStopDeployment();
  const restartDeployment = useRestartDeployment();
  const deleteDeployment = useDeleteDeployment();
  const bulkDelete = useBulkDelete();
  const { invalidateAll, invalidateDeployments, invalidateAccounts } = useQueryInvalidation();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [showAll, setShowAll] = useState(false);
  const [redeployTarget, setRedeployTarget] = useState<Deployment | null>(null);
  const [redeployLoadingId, setRedeployLoadingId] = useState<string | null>(null);
  const [lockingId, setLockingId] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<Deployment | null>(null);
  const [stopTarget, setStopTarget] = useState<Deployment | null>(null);
  // Confirmation target for the "Restart now" action on a CURRENTLY ACTIVE
  // deployment (a live session must be stopped before it can be re-pushed).
  const [restartNowTarget, setRestartNowTarget] = useState<Deployment | null>(null);

  // Per-card download / detail affordances.
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [detailId, setDetailId] = useState<string | null>(null);

  // Bulk deploy job polling (restored across refreshes by `useBulkDeployJob`,
  // which persists only the job id in localStorage).
  const {
    jobId: bulkJobId,
    job: bulkJob,
    isLoading: bulkJobLoading,
    isFetching: bulkJobFetching,
    error: bulkJobError,
    isActive: bulkJobIsActive,
    startJob: startBulkJob,
    clearJob: clearBulkJob,
  } = useBulkDeployJob();

  // Bulk selection is keyed by deployment id -> display name so the human name
  // survives page/filter changes, and ids are inherently deduped by the Map.
  const [selected, setSelected] = useState<Map<string, string>>(() => new Map());
  const [bulkDeleteOpen, setBulkDeleteOpen] = useState(false);

  // Guard so the terminal result is toasted/invalidated exactly once per job.
  const notifiedJobRef = useRef<string | null>(null);

  // Reset to the first page whenever the status filter changes so we never
  // request a page that no longer exists.
  useEffect(() => {
    setPage(1);
  }, [activeFilter]);

  const handleToggleLock = async (depId: string) => {
    try {
      setLockingId(depId);
      await customFetch(`/api/deployments/${depId}/toggle-lock`, { method: 'POST' });
      handleRefresh();
    } catch (err: any) {
      toast({
        title: 'Lock update failed',
        description: err?.message || 'Could not toggle worker kill lock',
        variant: 'destructive',
      });
    } finally {
      setLockingId(null);
    }
  };

  const handleRefresh = () => {
    invalidateDeployments();
  };

  const handleStop = (id: string) => {
    stopDeployment.mutate({ deploymentId: id }, {
      onSuccess: () => {
        toast({ title: 'Deployment stopped' });
        setStopTarget(null);
        invalidateAll();
      },
      onError: (error) => {
        toast({
          variant: 'destructive',
          title: 'Failed to stop deployment',
          description: String(error) || 'Unknown error occurred',
        });
      },
    });
  };

  // Restart re-pushes the same Kaggle kernel, so the deployment id is preserved.
  // It also clears a latched user Stop on a persistent deployment.
  const handleRestart = (dep: Deployment) => {
    restartDeployment.mutate({ deploymentId: dep.deployment_id }, {
      onSuccess: () => {
        toast({
          title: 'Deployment restarting',
          description: `Re-pushing the same kernel for ${dep.model_name || dep.deployment_id}.`,
        });
        invalidateAll();
      },
      onError: (error) => {
        toast({
          variant: 'destructive',
          title: 'Failed to restart deployment',
          description: restartErrorMessage(error),
        });
      },
    });
  };

  // "Restart now" acts on a deployment that is still ACTIVE. The orchestrator
  // stops the live Kaggle session first and then re-pushes the same kernel slug,
  // so the new run is a brand-new session and the 12-hour session limit window
  // starts over (deployment id / worker id / account are preserved).
  const handleRestartNow = (dep: Deployment) => {
    restartDeployment.mutate({ deploymentId: dep.deployment_id }, {
      onSuccess: () => {
        toast({
          title: 'Restarting deployment',
          description:
            `The running session for ${dep.model_name || dep.deployment_id} was stopped and the same ` +
            `kernel was re-pushed, so the session limit window restarted.`,
        });
        setRestartNowTarget(null);
        invalidateAll();
      },
      onError: (error) => {
        // Keep the dialog open so the actionable message can be retried.
        toast({
          variant: 'destructive',
          title: 'Failed to restart deployment',
          description: restartErrorMessage(error),
        });
      },
    });
  };

  const handleCopyError = async (message: string) => {
    try {
      await navigator.clipboard.writeText(message);
      toast({ title: 'Error copied to clipboard' });
    } catch {
      toast({ variant: 'destructive', title: 'Could not copy error' });
    }
  };

  // The list endpoint is lightweight (no workload_spec). A redeploy needs the
  // full record, so fetch the detail endpoint lazily only when requested.
  const handleRedeploy = async (dep: Deployment) => {
    setRedeployLoadingId(dep.deployment_id);
    try {
      const full = await getDeployment(dep.deployment_id);
      setRedeployTarget(full);
    } catch (err: any) {
      toast({
        variant: 'destructive',
        title: 'Could not load deployment detail',
        description: err?.message || 'Failed to fetch full deployment before redeploy',
      });
    } finally {
      setRedeployLoadingId(null);
    }
  };

  const handleDelete = (dep: Deployment) => {
    deleteDeployment.mutate({ deploymentId: dep.deployment_id }, {
      onSuccess: () => {
        toast({ title: 'Deployment deleted' });
        setDeleteTarget(null);
        invalidateAll();
      },
      onError: (error) => {
        toast({
          variant: 'destructive',
          title: 'Kaggle notebook delete failed',
          description:
            'The deployment was removed from memory. If the notebook still exists it will be rediscovered by reconciliation. ' +
            (String(error) || ''),
        });
        setDeleteTarget(null);
        invalidateAll();
      },
    });
  };

  const isDeleting = deleteDeployment.isPending;

  // ------------------------------------------------------------------ #
  // Per-row notebook download
  // ------------------------------------------------------------------ #
  const handleDownload = async (dep: Deployment) => {
    setDownloadingId(dep.deployment_id);
    try {
      await downloadDeploymentNotebook(dep);
      toast({ title: 'Notebook downloaded', description: 'The generated .ipynb was saved.' });
    } catch (err) {
      // 401/403/404/empty-file all surface as a toast; the page keeps working.
      const status = (err as { status?: number })?.status;
      toast({
        variant: 'destructive',
        title: status === 404 ? 'Notebook not available' : 'Download failed',
        description:
          status === 401 || status === 403
            ? 'Your session is no longer authorized. Please log in again.'
            : status === 404
            ? 'This deployment has no generated notebook (it may have been deleted).'
            : (err as Error)?.message || 'Could not download the notebook.',
      });
    } finally {
      setDownloadingId((current) => (current === dep.deployment_id ? null : current));
    }
  };

  // ------------------------------------------------------------------ #
  // Bulk deploy job
  // ------------------------------------------------------------------ #
  // Invalidate + toast exactly once when the job first reaches a terminal
  // state. The ref prevents repeated toasts on every 5s re-render.
  useEffect(() => {
    if (!bulkJobId || !bulkJob) return;
    const status = bulkJob.status;
    if (!TERMINAL_BULK_STATUSES.has(status)) return;
    const signature = `${bulkJobId}:${status}`;
    if (notifiedJobRef.current === signature) return;
    notifiedJobRef.current = signature;

    invalidateDeployments();
    invalidateAccounts();

    const created = bulkJob.created ?? 0;
    const requested = bulkJob.requested ?? 0;
    const shortfall = bulkJob.shortfall ?? 0;
    if (status === 'completed') {
      toast({
        title: 'Bulk deploy completed',
        description: `${created}/${requested} deployment(s) created.`,
      });
    } else if (status === 'partially_completed') {
      toast({
        variant: 'destructive',
        title: 'Bulk deploy partially completed',
        description:
          `${created}/${requested} created` +
          (shortfall > 0 ? `, ${shortfall} short` : '') +
          (bulkJob.shortfall_reason ? ` — ${bulkJob.shortfall_reason}` : ''),
      });
    } else {
      toast({
        variant: 'destructive',
        title: 'Bulk deploy failed',
        description: bulkJob.error || 'The bulk deployment job did not create any deployments.',
      });
    }
  }, [bulkJobId, bulkJob?.status]);

  const handleBulkJobRetry = () => {
    if (!bulkJobId) return;
    queryClient.invalidateQueries({ queryKey: getGetBulkDeployJobQueryKey(bulkJobId) });
  };

  const handleBulkJobDismiss = () => {
    notifiedJobRef.current = null;
    clearBulkJob();
  };

  // ------------------------------------------------------------------ #
  // Bulk selection + delete
  // ------------------------------------------------------------------ #
  const toggleSelected = (id: string, name: string) => {
    setSelected((prev) => {
      const next = new Map(prev);
      if (next.has(id)) next.delete(id);
      else next.set(id, name);
      return next;
    });
  };

  const handleBulkDeleteConfirm = () => {
    const ids = Array.from(selected.keys());
    if (ids.length === 0) return;
    bulkDelete.mutate(
      { data: { deployment_ids: ids } },
      {
        onSuccess: (result) => {
          const deleted = result.deleted ?? 0;
          const failedResults = (result.results ?? []).filter((r) => r.status !== 'deleted');
          // Requirement: clear the selection once at least one delete succeeded.
          if (deleted > 0) {
            setSelected(new Map());
            setBulkDeleteOpen(false);
            invalidateDeployments();
            invalidateAccounts();
          }

          if (deleted > 0 && failedResults.length === 0) {
            toast({
              title: `Deleted ${deleted} deployment${deleted !== 1 ? 's' : ''}`,
            });
          } else if (deleted > 0) {
            const summary = failedResults
              .slice(0, 8)
              .map((r) => `${r.deployment_id}: ${r.status}`)
              .join(', ');
            toast({
              variant: 'destructive',
              title: `Deleted ${deleted} of ${result.requested}`,
              description:
                `${failedResults.length} could not be deleted — ${summary}` +
                (failedResults.length > 8 ? '…' : ''),
            });
          } else {
            // Zero deleted: keep the selection so the user can retry.
            toast({
              variant: 'destructive',
              title: 'No deployments were deleted',
              description:
                (result.not_found ?? 0) > 0
                  ? `${result.not_found} deployment(s) were not found. Selection preserved so you can retry.`
                  : 'The request did not delete any deployments. Selection preserved so you can retry.',
            });
          }
        },
        onError: (error) => {
          // Preserve the selection so the user can retry after a transport error.
          toast({
            variant: 'destructive',
            title: 'Bulk delete failed',
            description: (error as Error)?.message || 'The bulk delete request failed. Selection was preserved.',
          });
        },
      },
    );
  };

  // Server returns only this page's lightweight, already-filtered records,
  // newest-first. Keep a defensive client sort so ties/clock skew stay stable.
  const pageDeployments = useMemo(
    () => data?.deployments
      ? [...data.deployments].sort((a, b) => b.created_at - a.created_at)
      : [],
    [data],
  );

  const total = data?.total ?? 0;
  const totalPages = data?.total_pages ?? 0;
  const currentPage = data?.page ?? page;
  const pageSize = data?.page_size ?? PAGE_SIZE;

  // Server-computed counts across ALL deployments (not just this page) so the
  // filter chips stay accurate without fetching every record.
  const statusCounts = data?.status_counts ?? {};
  const counts = statusCounts as Record<string, number>;
  // `total` is the currently-filtered count; the overall count (for the "all"
  // chip and the empty-state distinction) is the sum across all statuses.
  const overallTotal = useMemo(
    () => Object.values(statusCounts).reduce((sum, n) => sum + (n || 0), 0),
    [statusCounts],
  );

  // Which filter keys actually have deployments (plus 'all' always shown).
  const visibleFilters: FilterKey[] = useMemo(() => {
    const present = new Set(Object.keys(statusCounts).filter((s) => (statusCounts[s] ?? 0) > 0));
    return ['all', ...ALL_STATUSES.filter(s => present.has(s))] as FilterKey[];
  }, [statusCounts]);

  // Apply the show-all toggle: when off, hide non-running deployments older
  // than 3 min. Server-side filtering already restricts by status.
  const visibleDeployments = useMemo(
    () => showAll ? pageDeployments : pageDeployments.filter(isDefaultVisible),
    [pageDeployments, showAll],
  );

  const hiddenCount = pageDeployments.length - visibleDeployments.length;

  // NOTE: "all" intentionally means all *currently visible* cards on the
  // current server-side page after the active status filter and showAll hiding,
  // NOT all pages/global rows. It uses `visibleDeployments` exactly.
  const allVisibleSelected =
    visibleDeployments.length > 0 &&
    visibleDeployments.every((dep) => selected.has(dep.deployment_id));
  const someVisibleSelected =
    !allVisibleSelected && visibleDeployments.some((dep) => selected.has(dep.deployment_id));

  const toggleSelectAllVisible = (checked: boolean) => {
    setSelected((prev) => {
      const next = new Map(prev);
      if (checked) {
        for (const dep of visibleDeployments) {
          next.set(dep.deployment_id, dep.model_name || dep.deployment_id);
        }
      } else {
        // Remove only ids visible right now; prior-page selections are kept.
        for (const dep of visibleDeployments) next.delete(dep.deployment_id);
      }
      return next;
    });
  };

  const goToPage = (next: number) => {
    const clamped = Math.min(Math.max(1, next), Math.max(1, totalPages));
    setPage(clamped);
  };

  return (
    <div className="space-y-4 animate-in fade-in duration-500">
      {/* Header */}
      <div className="flex flex-wrap justify-between items-start gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-foreground">Active Deployments</h2>
          <p className="text-sm text-muted-foreground">Monitor and manage your running model instances.</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label
            htmlFor="select-all-deployments"
            className="flex items-center gap-1.5 text-xs text-muted-foreground cursor-pointer select-none h-8 px-2 rounded-md hover:text-foreground"
          >
            <Checkbox
              id="select-all-deployments"
              checked={allVisibleSelected ? true : someVisibleSelected ? 'indeterminate' : false}
              onCheckedChange={(checked) => toggleSelectAllVisible(checked === true)}
              disabled={visibleDeployments.length === 0}
              aria-label="Select all deployments visible on this page"
              data-testid="checkbox-select-all-deployments"
            />
            Select all
          </label>
          <span
            className="text-xs font-mono text-muted-foreground px-1"
            data-testid="text-selected-count"
            aria-live="polite"
          >
            {selected.size} selected
          </span>
          <Button
            variant="outline"
            size="sm"
            onClick={() => setBulkDeleteOpen(true)}
            disabled={selected.size === 0}
            className="gap-1.5 border-destructive/40 text-destructive-text hover:bg-destructive/10 hover:text-destructive-text"
            data-testid="button-bulk-delete"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Delete selected
          </Button>
          <Button
            variant={showAll ? 'secondary' : 'ghost'}
            size="sm"
            onClick={() => setShowAll(v => !v)}
            className={cn(
              'gap-1.5 h-8 px-2.5 text-xs font-mono border',
              showAll
                ? 'border-border/80 text-foreground'
                : 'border-border/40 text-muted-foreground hover:text-foreground',
            )}
            data-testid="button-show-all"
          >
            {showAll ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            {showAll ? 'Showing all' : 'Show all'}
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={handleRefresh}
            disabled={isFetching}
            data-testid="button-refresh-deployments"
          >
            <RefreshCw className={cn('w-4 h-4 mr-2', isFetching && 'animate-spin')} />
            Refresh Now
          </Button>
        </div>
      </div>

      {/* Bulk deploy job progress / result panel. Kept visible until dismissed
          so the outcome survives the 5s list refetches. */}
      {bulkJobId && (
        <div
          className="rounded-lg border border-border/60 bg-card/60 p-3 space-y-2"
          data-testid="panel-bulk-deploy-job"
        >
          {bulkJobError ? (
            <div className="flex flex-wrap items-center justify-between gap-2" role="alert">
              <span className="text-xs text-destructive-text flex items-center gap-1.5">
                <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                Could not load bulk deploy job {bulkJobId.slice(0, 8)}: {(bulkJobError as Error)?.message || 'unknown error'}
              </span>
              <div className="flex items-center gap-2">
                <Button variant="outline" size="sm" className="h-7 text-xs" onClick={handleBulkJobRetry} disabled={bulkJobFetching}>
                  <RefreshCw className={cn('w-3.5 h-3.5 mr-1.5', bulkJobFetching && 'animate-spin')} />
                  Retry
                </Button>
                <Button variant="ghost" size="sm" className="h-7 text-xs" onClick={handleBulkJobDismiss} data-testid="button-dismiss-bulk-job">
                  Dismiss
                </Button>
              </div>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  {bulkJobIsActive && <Loader2 className="w-4 h-4 animate-spin text-primary shrink-0" />}
                  <span className="text-xs font-medium text-foreground truncate">
                    Bulk deploy
                  </span>
                  {bulkJob && (
                    <span
                      className={cn(
                        'inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold border',
                        (BULK_JOB_STATUS_META[bulkJob.status] ?? BULK_JOB_STATUS_META.running).className,
                      )}
                      data-testid="text-bulk-job-status"
                    >
                      {(BULK_JOB_STATUS_META[bulkJob.status] ?? BULK_JOB_STATUS_META.running).label}
                    </span>
                  )}
                  <span className="text-[10px] font-mono text-muted-foreground truncate">
                    job {bulkJobId.slice(0, 8)}
                  </span>
                </div>
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-7 text-xs gap-1"
                  onClick={handleBulkJobDismiss}
                  aria-label="Dismiss bulk deploy job panel"
                  data-testid="button-dismiss-bulk-job"
                >
                  <X className="w-3.5 h-3.5" />
                  {bulkJobIsActive ? 'Dismiss' : 'Close'}
                </Button>
              </div>

              {bulkJobLoading && !bulkJob ? (
                <p className="text-xs text-muted-foreground">Loading job status…</p>
              ) : bulkJob ? (
                <div className="space-y-1.5">
                  <p className="text-xs text-muted-foreground" aria-live="polite">
                    {bulkJob.created}/{bulkJob.requested} created
                    {bulkJob.failed > 0 ? ` · ${bulkJob.failed} account attempt(s) failed` : ''}
                    {bulkJob.shortfall > 0 ? ` · ${bulkJob.shortfall} short` : ''}
                  </p>
                  <div
                    className="h-1.5 w-full rounded-full bg-muted overflow-hidden"
                    role="progressbar"
                    aria-valuemin={0}
                    aria-valuemax={bulkJob.requested > 0 ? bulkJob.requested : 100}
                    aria-valuenow={bulkJob.created}
                    aria-label={`Bulk deploy progress: ${bulkJob.created} of ${bulkJob.requested} deployment(s) created`}
                  >
                    <div
                      className={cn(
                        'h-full rounded-full transition-all duration-300',
                        bulkJob.status === 'failed'
                          ? 'bg-destructive'
                          : bulkJob.status === 'partially_completed'
                          ? 'bg-amber-500'
                          : 'bg-primary',
                      )}
                      style={{
                        width: `${
                          bulkJob.requested > 0
                            ? Math.min(100, Math.round((bulkJob.created / bulkJob.requested) * 100))
                            : 0
                        }%`,
                      }}
                    />
                  </div>
                  {bulkJob.shortfall > 0 && bulkJob.shortfall_reason && (
                    <p className="text-[11px] text-amber-400">{bulkJob.shortfall_reason}</p>
                  )}
                  {bulkJob.error && (
                    <p className="text-[11px] text-destructive-text">{bulkJob.error}</p>
                  )}
                  {bulkJob.failures && bulkJob.failures.length > 0 && (
                    <p className="text-[11px] text-destructive-text font-mono truncate">
                      {bulkJob.failures.slice(0, 3).map((f) => `${f.account_id}: ${f.error}`).join(' · ')}
                      {bulkJob.failures.length > 3 ? ` · +${bulkJob.failures.length - 3} more` : ''}
                    </p>
                  )}
                </div>
              ) : null}
            </>
          )}
        </div>
      )}

      {/* Filter chips — only render once data has loaded */}
      {!isLoading && overallTotal > 0 && (
        <div className="flex flex-wrap gap-2">
          {visibleFilters.map((key) => {
            const count = key === 'all' ? overallTotal : (counts[key] ?? 0);
            const isActive = activeFilter === key;
            return (
              <button
                key={key}
                onClick={() => setActiveFilter(key)}
                aria-pressed={isActive}
                className={cn(
                  'inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border transition-all duration-150 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
                  isActive ? ACTIVE_FILTER_COLORS[key] : FILTER_COLORS[key],
                )}
                data-testid={`filter-${key}`}
              >
                <span className="capitalize">{key}</span>
                <span className={cn(
                  'inline-flex items-center justify-center rounded-full w-4 h-4 text-[10px] font-semibold',
                  isActive ? 'bg-white/20' : 'bg-black/10',
                )}>
                  {count}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {/* Hidden count hint */}
      {!isLoading && !showAll && hiddenCount > 0 && (
        <div className="flex items-center gap-2 text-xs text-muted-foreground font-mono px-1">
          <EyeOff className="w-3 h-3 shrink-0" />
          <span>
            {hiddenCount} older, non-running deployment{hiddenCount !== 1 ? 's' : ''} on this page hidden —{' '}
            <button onClick={() => setShowAll(true)} className="text-primary hover:underline">
              show all
            </button>
          </span>
        </div>
      )}

      {/* Content */}
      {isError ? (
        <QueryErrorState
          title="Failed to load deployments"
          error={error}
          onRetry={() => refetch()}
          isRetrying={isFetching}
        />
      ) : isLoading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {Array.from({ length: 3 }).map((_, i) => (
            <Card key={i} className="animate-pulse bg-card border-border/50">
              <CardHeader className="pb-2"><div className="h-5 bg-muted rounded w-2/3" /></CardHeader>
              <CardContent><div className="h-10 bg-muted rounded w-full" /></CardContent>
              <CardFooter><div className="h-8 bg-muted rounded w-1/3 ml-auto" /></CardFooter>
            </Card>
          ))}
        </div>
      ) : visibleDeployments.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-20 text-center border rounded-lg bg-card/50 border-dashed border-border/60">
          <Box className="w-10 h-10 text-muted-foreground/30 mb-4" />
          {overallTotal === 0 ? (
            <>
              <h3 className="text-lg font-medium text-foreground">No active deployments</h3>
              <p className="text-sm text-muted-foreground mt-1 max-w-sm">
                Deploy a model from the accounts tab to see it here.
              </p>
            </>
          ) : hiddenCount > 0 ? (
            <>
              <h3 className="text-lg font-medium text-foreground">All older deployments are hidden</h3>
              <p className="text-sm text-muted-foreground mt-1 max-w-sm">
                {hiddenCount} deployment{hiddenCount !== 1 ? 's' : ''} older than 3 minutes
                {activeFilter !== 'all' ? ` with status "${activeFilter}"` : ''}{' '}
                {hiddenCount !== 1 ? 'are' : 'is'} hidden.
              </p>
              <button
                onClick={() => setShowAll(true)}
                className="mt-3 text-xs text-primary hover:underline font-mono"
              >
                Show all
              </button>
            </>
          ) : (
            <>
              <h3 className="text-lg font-medium text-foreground">No matching deployments</h3>
              <p className="text-sm text-muted-foreground mt-1">
                No deployments with status <span className="font-mono">"{activeFilter}"</span>.
              </p>
            </>
          )}
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {visibleDeployments.map((dep) => {
            const notebookStatus: string = dep.notebook_status ?? dep.status ?? 'unknown';
            const isRunning = notebookStatus === 'running';
            const isPending = stopDeployment.isPending && stopDeployment.variables?.deploymentId === dep.deployment_id;
            const isRestarting = restartDeployment.isPending && restartDeployment.variables?.deploymentId === dep.deployment_id;
            const canRestart = ['stopped', 'error', 'completed'].includes(notebookStatus);
            // A CURRENTLY ACTIVE deployment gets "Restart now" instead of the
            // terminal-state "Restart": the orchestrator stops the live session
            // and re-pushes the same kernel so the session limit window resets.
            // Mutually exclusive with `canRestart` (disjoint status sets).
            const canRestartNow = ['running', 'idle', 'queued', 'created'].includes(notebookStatus);
            const isSelected = selected.has(dep.deployment_id);
            const isDownloading = downloadingId === dep.deployment_id;
            // A record reconstructed from Kaggle alone has no workload spec and
            // cannot be restarted/redeployed in place.
            const isRecovered = !!dep.recovered_from_kaggle;

            return (
              <Card
                key={dep.deployment_id}
                className={cn(
                  'flex flex-col overflow-hidden border-border/50 bg-card/50 transition-all duration-300',
                  isRunning
                    ? 'hover:border-green-500/30 hover:bg-card shadow-green-500/5 shadow-md'
                    : 'hover:bg-card hover:border-border',
                )}
                data-testid={`card-deployment-${dep.deployment_id}`}
              >
                <CardHeader className="pb-3">
                  <div className="flex justify-between items-start mb-1">
                    <div className="flex items-center gap-2">
                      <span
                        className="flex items-center"
                        onClick={(e) => e.stopPropagation()}
                        onPointerDown={(e) => e.stopPropagation()}
                      >
                        <Checkbox
                          checked={isSelected}
                          onCheckedChange={() =>
                            toggleSelected(dep.deployment_id, dep.model_name || dep.deployment_id)
                          }
                          aria-label={`Select deployment ${dep.model_name || dep.deployment_id}`}
                          data-testid={`checkbox-deployment-${dep.deployment_id}`}
                        />
                      </span>
                      <StatusBadge status={notebookStatus} />
                      <Button
                        variant="ghost"
                        size="icon"
                        className={cn(
                          'h-6 w-6 rounded-md transition-colors',
                          dep.kill_locked
                            ? 'text-amber-400 hover:text-amber-300 hover:bg-amber-400/10 border border-amber-500/30 bg-amber-500/10'
                            : 'text-muted-foreground hover:text-foreground hover:bg-muted/50 border border-transparent',
                        )}
                        title={
                          dep.kill_locked
                            ? 'Worker Kill Lock active (will NOT be automatically killed at set time)'
                            : 'Click to lock worker (prevent scheduled auto-kill)'
                        }
                        disabled={lockingId === dep.deployment_id}
                        onClick={() => handleToggleLock(dep.deployment_id)}
                        data-testid={`button-lock-${dep.deployment_id}`}
                        aria-label={dep.kill_locked ? 'Unlock worker (allow scheduled auto-kill)' : 'Lock worker (prevent scheduled auto-kill)'}
                        aria-pressed={!!dep.kill_locked}
                      >
                        {lockingId === dep.deployment_id ? (
                          <Loader2 className="w-3 h-3 animate-spin" />
                        ) : dep.kill_locked ? (
                          <Lock className="w-3.5 h-3.5 text-amber-400" />
                        ) : (
                          <Unlock className="w-3.5 h-3.5" />
                        )}
                      </Button>
                    </div>
                    <span
                      className="text-xs text-muted-foreground font-mono"
                      title={new Date(dep.created_at * 1000).toISOString()}
                    >
                      {formatDistanceToNow(new Date(dep.created_at * 1000), { addSuffix: true })}
                    </span>
                  </div>
                  <CardTitle className="text-base truncate text-foreground flex items-center justify-between" title={dep.model_name || ''}>
                    <span className="truncate">{dep.model_name || 'Workload'}</span>
                    <div className="flex items-center gap-1 shrink-0 ml-2">
                      <span
                        className={cn(
                          'inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold border',
                          dep.enable_gpu === false
                            ? 'bg-green-500/10 text-green-400 border-green-500/20'
                            : 'bg-yellow-500/10 text-yellow-400 border-yellow-500/20',
                        )}
                        title={
                          dep.enable_gpu === false
                            ? 'CPU session (Kaggle accelerator: none)'
                            : 'GPU session (Kaggle accelerator: GPU)'
                        }
                        data-testid={`chip-compute-${dep.deployment_id}`}
                      >
                        {dep.enable_gpu === false ? 'CPU' : 'GPU'}
                      </span>
                      {isRecovered && (
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20" title="Recovered from Kaggle (no workload spec)">
                          recovered
                        </span>
                      )}
                      {dep.workload_type && dep.workload_type !== 'model' && (
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold bg-primary/10 text-primary border border-primary/20">
                          {dep.workload_type}
                        </span>
                      )}
                      {dep.is_persistent && (
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold bg-blue-500/10 text-blue-400 border border-blue-500/20" title={`Rotation status: ${dep.rotation_status || 'active'}`}>
                          persistent
                        </span>
                      )}
                      {dep.is_public === false ? (
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20" title="Private Kaggle notebook">
                          private
                        </span>
                      ) : (
                        <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20" title="Public Kaggle notebook">
                          public
                        </span>
                      )}
                    </div>
                  </CardTitle>
                  <CardDescription className="text-xs font-mono truncate text-muted-foreground" title={dep.model_repo || ''}>
                    {isRecovered
                      ? 'Recovered from Kaggle (no workload spec)'
                      : (dep.model_repo || dep.workload_type || 'workload')}
                  </CardDescription>
                </CardHeader>

                <CardContent className="pb-4 flex-1">
                  <div className="bg-background/50 rounded-md p-3 space-y-2 border border-border/50">
                    <div className="flex justify-between items-center text-xs">
                      <span className="text-muted-foreground">Account</span>
                      <span className="font-mono text-foreground font-medium">{dep.account_id}</span>
                    </div>
                    {dep.model_file && (
                      <div className="flex justify-between items-center text-xs">
                        <span className="text-muted-foreground">File</span>
                        <span
                          className="font-mono text-foreground font-medium truncate max-w-[160px]"
                          title={dep.model_file}
                        >
                          {dep.model_file}
                        </span>
                      </div>
                    )}
                    {dep.is_persistent && (
                      <div className="flex justify-between items-center text-xs">
                        <span className="text-muted-foreground">Rotation</span>
                        <span className="font-mono text-blue-400 font-medium">
                          {dep.rotation_status === 'draining' ? 'Draining…' : dep.rotation_status === 'provisioning' ? 'Rotating…' : 'Active (45m lead)'}
                        </span>
                      </div>
                    )}
                    {dep.is_persistent && (
                      <div className="flex justify-between items-center text-xs">
                        <span className="text-muted-foreground">Auto-restart</span>
                        <span
                          className={cn(
                            'font-mono font-medium',
                            dep.user_stopped
                              ? 'text-amber-400'
                              : dep.auto_restart_failures
                                ? 'text-red-400'
                                : 'text-emerald-400',
                          )}
                          title={dep.auto_restart_last_error || 'Kept alive automatically until stopped by you or deleted'}
                        >
                          {dep.user_stopped
                            ? 'Disabled (stopped by you)'
                            : dep.auto_restart_failures
                              ? `Retrying (${dep.auto_restart_failures} failed attempt${dep.auto_restart_failures === 1 ? '' : 's'})`
                              : dep.auto_restart_count
                                ? `Armed · ${dep.auto_restart_count} restart${dep.auto_restart_count === 1 ? '' : 's'}`
                                : 'Armed'}
                        </span>
                      </div>
                    )}
                    {dep.mmproj_file && (
                      <div className="flex justify-between items-center text-xs">
                        <span className="text-muted-foreground flex items-center gap-1">
                          <Eye className="w-3.5 h-3.5 text-primary" />
                          Projector
                        </span>
                        <span
                          className="font-mono text-primary font-medium truncate max-w-[160px]"
                          title={dep.mmproj_file}
                        >
                          {dep.mmproj_file}
                        </span>
                      </div>
                    )}
                    {(dep.config as any)?.gpu && (
                      <div className="flex justify-between items-center text-xs">
                        <span className="text-muted-foreground">Split</span>
                        <span className="font-mono text-foreground font-medium">
                          {(dep.config as any).gpu.split_mode ?? 'layer'}
                        </span>
                      </div>
                    )}
                    {(dep.config as any)?.gpu && (
                      <div className="flex justify-between items-center text-xs">
                        <span className="text-muted-foreground">n_ctx / batch</span>
                        <span className="font-mono text-foreground font-medium">
                          {String((dep.config as any).gpu.n_ctx ?? 'max')} / {String((dep.config as any).gpu.n_batch ?? 1024)}
                        </span>
                      </div>
                    )}
                    {dep.error_message && (
                      <div className="mt-2 bg-destructive/10 rounded-sm border border-destructive/30">
                        <div className="flex items-center justify-between gap-2 px-2 pt-2">
                          <span className="text-[10px] font-semibold uppercase tracking-wide text-destructive-text">
                            Error
                          </span>
                          <button
                            type="button"
                            onClick={() => handleCopyError(dep.error_message!)}
                            className="inline-flex items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground transition-colors"
                            aria-label="Copy error message"
                          >
                            <Copy className="w-3 h-3" /> Copy
                          </button>
                        </div>
                        <pre className="max-h-32 overflow-y-auto px-2 pb-2 text-destructive-text text-xs font-mono whitespace-pre-wrap break-all">
                          {dep.error_message}
                        </pre>
                      </div>
                    )}
                  </div>
                </CardContent>

                <CardFooter className="pt-0 flex flex-wrap justify-end gap-2 border-t border-border/50 p-4 bg-muted/10">
                  {dep.notebook_url ? (
                    <Button
                      variant="secondary"
                      size="sm"
                      asChild
                      className="flex-1 min-w-[7rem] border border-border/50 bg-background hover:bg-muted"
                      data-testid={`link-notebook-${dep.deployment_id}`}
                    >
                      <a href={dep.notebook_url} target="_blank" rel="noreferrer">
                        <ExternalLink className="w-3 h-3 mr-1.5" /> Notebook
                      </a>
                    </Button>
                  ) : (
                    <div className="flex-1" />
                  )}

                  <Button
                    variant="outline"
                    size="sm"
                    className="flex-shrink-0 border-border/50"
                    onClick={() => setDetailId(dep.deployment_id)}
                    aria-label={`View details for ${dep.model_name || dep.deployment_id}`}
                    data-testid={`button-details-${dep.deployment_id}`}
                  >
                    <Info className="w-3 h-3 mr-1.5" />
                    Details
                  </Button>

                  <Button
                    variant="outline"
                    size="sm"
                    className="flex-shrink-0 border-border/50"
                    onClick={() => handleDownload(dep)}
                    disabled={isDownloading}
                    aria-label={`Download notebook for ${dep.model_name || dep.deployment_id}`}
                    data-testid={`button-download-${dep.deployment_id}`}
                  >
                    {isDownloading
                      ? <Loader2 className="w-3 h-3 mr-1.5 animate-spin" />
                      : <Download className="w-3 h-3 mr-1.5" />}
                    Download
                  </Button>

                  <Button
                    variant="outline"
                    size="sm"
                    className="flex-shrink-0 border-border/50"
                    onClick={() => handleRedeploy(dep)}
                    disabled={redeployLoadingId === dep.deployment_id}
                    data-testid={`button-redeploy-${dep.deployment_id}`}
                  >
                    {redeployLoadingId === dep.deployment_id
                      ? <Loader2 className="w-3 h-3 mr-1.5 animate-spin" />
                      : <RotateCcw className="w-3 h-3 mr-1.5" />}
                    Redeploy
                  </Button>

                  {isRunning && (
                    <Button
                      variant="outline"
                      size="sm"
                      className="flex-shrink-0 border-destructive/40 text-destructive-text hover:bg-destructive/10 hover:text-destructive-text"
                      onClick={() => setStopTarget(dep)}
                      disabled={isPending || isRestarting}
                      data-testid={`button-stop-${dep.deployment_id}`}
                    >
                      {isPending
                        ? <Loader2 className="w-3 h-3 mr-1.5 animate-spin" />
                        : <Square className="w-3 h-3 mr-1.5 fill-current" />
                      }
                      Stop
                    </Button>
                  )}

                  {canRestartNow && (
                    <Button
                      variant="outline"
                      size="sm"
                      className="flex-shrink-0 border-border/50"
                      onClick={() => setRestartNowTarget(dep)}
                      disabled={isRestarting || isPending || isRecovered}
                      title={
                        isRecovered
                          ? 'Recovered from Kaggle (no workload spec) — nothing to rebuild; redeploy with a full spec instead'
                          : 'Stop the running session and re-push the same kernel so the session limit window starts over'
                      }
                      aria-label={`Restart now deployment ${dep.model_name || dep.deployment_id}`}
                      data-testid={`button-restart-now-${dep.deployment_id}`}
                    >
                      {isRestarting
                        ? <Loader2 className="w-3 h-3 mr-1.5 animate-spin" />
                        : <RotateCcw className="w-3 h-3 mr-1.5" />}
                      Restart now
                    </Button>
                  )}

                  {canRestart && (
                    <Button
                      variant="outline"
                      size="sm"
                      className="flex-shrink-0 border-border/50"
                      onClick={() => handleRestart(dep)}
                      disabled={isRestarting || isRecovered}
                      title={
                        isRecovered
                          ? 'Recovered from Kaggle (no workload spec) — nothing to rebuild; redeploy with a full spec instead'
                          : 'Re-push the same Kaggle kernel (keeps this deployment id)'
                      }
                      aria-label={`Restart deployment ${dep.model_name || dep.deployment_id}`}
                      data-testid={`button-restart-${dep.deployment_id}`}
                    >
                      {isRestarting
                        ? <Loader2 className="w-3 h-3 mr-1.5 animate-spin" />
                        : <RotateCcw className="w-3 h-3 mr-1.5" />}
                      Restart
                    </Button>
                  )}

                  <Button
                    variant="outline"
                    size="sm"
                    className="flex-shrink-0 border-destructive/40 text-destructive-text hover:bg-destructive/10 hover:text-destructive-text"
                    onClick={() => setDeleteTarget(dep)}
                    disabled={deleteDeployment.isPending && deleteDeployment.variables?.deploymentId === dep.deployment_id}
                    title="Delete deployment and the underlying Kaggle notebook"
                    aria-label={`Delete deployment ${dep.model_name || dep.deployment_id}`}
                    data-testid={`button-delete-${dep.deployment_id}`}
                  >
                    <Trash2 className="w-3 h-3" />
                  </Button>
                </CardFooter>
              </Card>
            );
          })}
        </div>
      )}

      {/* Pagination controls — server-side paging keeps each poll lightweight */}
      {!isLoading && !isError && total > 0 && totalPages > 1 && (
        <div className="flex flex-wrap items-center justify-between gap-2 pt-2" data-testid="deployments-pagination">
          <span className="text-xs text-muted-foreground font-mono">
            Page {currentPage} of {totalPages} · {total} deployment{total !== 1 ? 's' : ''}
            {activeFilter !== 'all' ? ` (${activeFilter})` : ''} · showing {pageSize}/page
          </span>
          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => goToPage(currentPage - 1)}
              disabled={currentPage <= 1 || isFetching}
              data-testid="button-prev-page"
            >
              <ChevronLeft className="w-4 h-4 mr-1.5" />
              Prev
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => goToPage(currentPage + 1)}
              disabled={currentPage >= totalPages || isFetching}
              data-testid="button-next-page"
            >
              Next
              <ChevronRight className="w-4 h-4 ml-1.5" />
            </Button>
          </div>
        </div>
      )}

      <DeployModal
        isOpen={!!redeployTarget}
        onClose={() => setRedeployTarget(null)}
        initialDeployment={redeployTarget}
        onBulkJobStarted={startBulkJob}
      />

      <DeploymentDetailDialog
        deploymentId={detailId}
        open={!!detailId}
        onOpenChange={(open) => { if (!open) setDetailId(null); }}
      />

      <ConfirmDialog
        open={!!stopTarget}
        onOpenChange={(open) => { if (!open) setStopTarget(null); }}
        title="Stop this deployment?"
        description={
          <>
            <span className="font-mono text-foreground">{stopTarget?.model_name || stopTarget?.deployment_id}</span>{' '}
            will be terminated and any active client requests will be dropped. The GPU session
            (and its bootstrap time) cannot be resumed — you would need to redeploy.
            {stopTarget?.is_persistent && (
              <>
                {' '}
                <span className="text-amber-400 font-medium">
                  This is a persistent deployment: stopping it here also disables its automatic
                  restart. It will stay down until you restart or redeploy it.
                </span>
              </>
            )}
          </>
        }
        confirmLabel="Stop deployment"
        destructive
        loading={stopDeployment.isPending}
        onConfirm={() => { if (stopTarget) handleStop(stopTarget.deployment_id); }}
      />

      <ConfirmDialog
        open={!!restartNowTarget}
        onOpenChange={(open) => { if (!open) setRestartNowTarget(null); }}
        title="Restart this deployment now?"
        description={
          <>
            <span className="font-mono text-foreground">
              {restartNowTarget?.model_name || restartNowTarget?.deployment_id}
            </span>{' '}
            {restartNowTarget?.notebook_status === 'running'
              ? 'is currently running'
              : 'is currently active'}
            . Restarting now stops its live Kaggle session and re-pushes the
            same kernel, so the 12-hour session limit window starts over. The deployment id, worker
            id and account
            {restartNowTarget?.account_id ? ` (${restartNowTarget.account_id})` : ''} are
            preserved. Any in-flight client requests to this deployment are interrupted.
          </>
        }
        confirmLabel="Restart now"
        confirmTestId="button-confirm-restart-now"
        destructive={false}
        loading={restartDeployment.isPending}
        onConfirm={() => { if (restartNowTarget) handleRestartNow(restartNowTarget); }}
      />

      <ConfirmDialog
        open={!!deleteTarget}
        onOpenChange={(open) => { if (!open) setDeleteTarget(null); }}
        title="Delete deployment?"
        description={
          <>
            This removes <span className="font-mono text-foreground">{deleteTarget?.deployment_id}</span> from the
            deployment list and deletes its Kaggle notebook
            {deleteTarget?.notebook_url ? ` (${deleteTarget.account_id})` : ''}. This action cannot
            be undone. If the Kaggle notebook still exists after the delete, reconciliation will
            rediscover and re-add the deployment.
          </>
        }
        confirmLabel="Delete"
        confirmTestId="button-confirm-delete"
        loading={isDeleting}
        onConfirm={() => { if (deleteTarget) handleDelete(deleteTarget); }}
      />
    <ConfirmDialog
        open={bulkDeleteOpen}
        onOpenChange={(open) => setBulkDeleteOpen(open)}
        title={`Delete ${selected.size} deployment${selected.size !== 1 ? 's' : ''}?`}
        description={
          <>
            <span className="block">
              This removes {selected.size} deployment{selected.size !== 1 ? 's' : ''} from the
              deployment list and deletes their Kaggle notebooks. This action cannot be undone.
              If a Kaggle notebook still exists after the delete, reconciliation will rediscover
              and re-add it.
            </span>
            <span className="mt-2 block max-h-48 overflow-y-auto rounded-sm border border-border/50 bg-background/50 divide-y divide-border/40">
              {Array.from(selected.entries())
                .sort((a, b) => a[1].localeCompare(b[1]))
                .map(([id, name]) => (
                  <span key={id} className="flex items-center justify-between gap-3 px-2 py-1">
                    <span className="text-xs text-foreground truncate">{name}</span>
                    <span className="text-[10px] font-mono text-muted-foreground shrink-0">{id}</span>
                  </span>
                ))}
            </span>
          </>
        }
        confirmLabel={`Delete ${selected.size}`}
        confirmTestId="button-confirm-bulk-delete"
        loading={bulkDelete.isPending}
        onConfirm={handleBulkDeleteConfirm}
      />
    </div>
  );
}
