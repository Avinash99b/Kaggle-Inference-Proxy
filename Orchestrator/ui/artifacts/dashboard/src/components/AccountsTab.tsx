import { useState } from 'react';
import { useListAccounts, useListDeployments, useRefreshAllAccounts, useRefreshAccount } from '@workspace/api-client-react';
import type { Deployment } from '@workspace/api-client-react';
import { QuotaBar, formatSeconds } from './QuotaBar';
import { QueryErrorState } from './QueryErrorState';
import { Button } from '@/components/ui/button';
import { Skeleton } from '@/components/ui/skeleton';
import { Rocket, RefreshCw, Circle, Users } from 'lucide-react';
import { DeployModal } from './DeployModal';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import { Badge } from '@/components/ui/badge';
import { useQueryInvalidation } from '@/hooks/useQueryInvalidation';
import { getListAccountsQueryKey, getListDeploymentsQueryKey } from '@workspace/api-client-react';
import { cn } from '@/lib/utils';
import { useLiveClock } from '@/hooks/useLiveClock';
import { useSettings } from '@/context/SettingsContext';
import {
  getSessionInfo,
  formatDuration,
  URGENCY_COLORS,
} from '@/lib/sessionLimit';

// ---------------------------------------------------------------------------
// Session progress cell
// ---------------------------------------------------------------------------

interface SessionCellProps {
  deployment: Deployment;
}

function SessionCell({ deployment }: SessionCellProps) {
  const now = useLiveClock(10_000); // re-render every 10 s — enough for a progress bar
  const { sessionLimitSeconds } = useSettings();
  const sinceUnix = deployment.started_at ?? deployment.created_at;
  const { remainingSeconds, progressFraction, urgency } = getSessionInfo(sinceUnix, now, sessionLimitSeconds);
  const colors = URGENCY_COLORS[urgency];
  const pct = Math.round(progressFraction * 100);

  return (
    <div className="flex flex-col gap-1.5 w-full max-w-[180px]">
      <div className="flex justify-between items-center text-xs">
        <span className={cn('font-mono font-medium', colors.text)}>
          {formatDuration(remainingSeconds)} left
        </span>
        <span className="text-muted-foreground/50 font-mono text-[10px]">
          / {formatDuration(sessionLimitSeconds)}
        </span>
      </div>

      {/* Track */}
      <div
        className="h-1.5 w-full bg-secondary overflow-hidden rounded-full"
        role="progressbar"
        aria-label="Session time consumed"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.min(100, Math.max(0, pct))}
        aria-valuetext={`${formatDuration(remainingSeconds)} remaining of ${formatDuration(sessionLimitSeconds)}`}
      >
        <div
          className={cn(
            'h-full rounded-full transition-all duration-700',
            colors.bar,
            urgency === 'critical' && 'animate-pulse',
          )}
          style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
        />
      </div>

      {/* Urgency badge — only shown when not safe */}
      {urgency !== 'safe' && (
        <span
          className={cn(
            'self-start inline-flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border font-mono',
            colors.badge,
          )}
        >
          {urgency === 'critical' ? (
            <span className="inline-block w-1.5 h-1.5 rounded-full bg-current animate-pulse" />
          ) : (
            <span className="inline-block w-1.5 h-1.5 rounded-full bg-current opacity-70" />
          )}
          {urgency === 'critical' ? 'Expiring soon' : 'Running long'}
        </span>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Session Auth Badge
// ---------------------------------------------------------------------------

function renderSessionAuthBadge(sessionStatus?: string) {
  if (sessionStatus === 'ok') {
    return (
      <Badge
        variant="outline"
        className="bg-green-500/10 text-green-500 border-green-500/30 text-[11px] font-medium shadow-sm"
      >
        <Circle className="w-1.5 h-1.5 mr-1.5 fill-current text-green-500" />
        Logged In
      </Badge>
    );
  }
  if (sessionStatus === 'SESSION_EXPIRED') {
    return (
      <Badge
        variant="destructive"
        className="text-[11px] font-medium shadow-sm"
      >
        <Circle className="w-1.5 h-1.5 mr-1.5 fill-current" />
        Logged Out
      </Badge>
    );
  }
  return (
    <Badge
      variant="secondary"
      className="text-[11px] font-medium bg-muted/60 text-muted-foreground border border-border/40 shadow-sm"
    >
      <Circle className="w-1.5 h-1.5 mr-1.5 fill-current text-muted-foreground" />
      No Session
    </Badge>
  );
}

// ---------------------------------------------------------------------------
// AccountsTab
// ---------------------------------------------------------------------------

export function AccountsTab() {
  const { data, isLoading, isFetching, isError, error, refetch } = useListAccounts({ query: { refetchInterval: 5000, queryKey: getListAccountsQueryKey() } });
  // Only running deployments are used (to show session progress per account).
  // Ask the server to filter so this poll stays lightweight.
  const runningParams = { status: 'running', page: 1, page_size: 100 } as const;
  const { data: deploymentsData } = useListDeployments(runningParams, {
    query: {
      refetchInterval: 5000,
      queryKey: getListDeploymentsQueryKey(runningParams),
    },
  });
  const [selectedAccountId, setSelectedAccountId] = useState<string | null>(null);
  const { invalidateAccounts } = useQueryInvalidation();
  const { sessionLimitHours } = useSettings();

  const refreshAllAccounts = useRefreshAllAccounts();
  const refreshAccount = useRefreshAccount();
  const [refreshingAll, setRefreshingAll] = useState(false);
  const [refreshingAccount, setRefreshingAccount] = useState<string | null>(null);

  const handleRefresh = async () => {
    setRefreshingAll(true);
    try {
      await refreshAllAccounts.mutateAsync();
      invalidateAccounts();
    } finally {
      setRefreshingAll(false);
    }
  };

  const handleRefreshAccount = async (accountId: string) => {
    setRefreshingAccount(accountId);
    try {
      await refreshAccount.mutateAsync({ accountId });
      invalidateAccounts();
    } finally {
      setRefreshingAccount(null);
    }
  };

  const sortedAccounts = data?.accounts
    ? [...data.accounts].sort((a, b) => b.gpu_quota_remaining_seconds - a.gpu_quota_remaining_seconds)
    : [];

  // Map account_id → running deployments so we can show session progress for
  // every deployment on the account (an account can host several at once).
  const runningByAccount = new Map<string, Deployment[]>();
  for (const dep of deploymentsData?.deployments ?? []) {
    const status = (dep as { notebook_status?: string }).notebook_status ?? dep.status;
    if (status === 'running') {
      const existing = runningByAccount.get(dep.account_id);
      if (existing) {
        existing.push(dep);
      } else {
        runningByAccount.set(dep.account_id, [dep]);
      }
    }
  }

  const hasAnySessions = runningByAccount.size > 0;

  return (
    <div className="space-y-4 animate-in fade-in duration-500">
      <div className="flex justify-between items-center">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-foreground">Kaggle Accounts</h2>
          <p className="text-sm text-muted-foreground">Manage your quota and deploy models across available accounts.</p>
        </div>
        <Button
          variant="outline"
          size="sm"
          onClick={handleRefresh}
          disabled={isFetching || refreshingAll}
          data-testid="button-refresh-accounts"
        >
          <RefreshCw className={cn('w-4 h-4 mr-2', (isFetching || refreshingAll) && 'animate-spin')} />
          Refresh Now
        </Button>
      </div>

      <div className="rounded-md border border-border/60 bg-card overflow-hidden shadow-sm shadow-black/5">
        {isError ? (
          <QueryErrorState
            title="Failed to load Kaggle accounts"
            error={error}
            onRetry={() => refetch()}
            isRetrying={isFetching}
          />
        ) : (
        <div className="w-full overflow-x-auto">
        <Table className="min-w-[900px]">
          <TableHeader className="bg-muted/30">
            <TableRow className="hover:bg-transparent border-border/60">
              <TableHead className="font-medium text-foreground">Account Name</TableHead>
              <TableHead className="font-medium text-foreground">Status</TableHead>
              <TableHead className="font-medium text-foreground">Session Auth</TableHead>
              {hasAnySessions && (
                <TableHead className="font-medium text-foreground">Active Run ({sessionLimitHours}h cap)</TableHead>
              )}
              <TableHead className="font-medium text-foreground">GPU Total</TableHead>
              <TableHead className="w-[200px] font-medium text-foreground">Quota Remaining</TableHead>
              <TableHead className="text-right font-medium text-foreground">Actions</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {isLoading ? (
              Array.from({ length: 5 }).map((_, i) => (
                <TableRow key={i} className="border-border/60">
                  <TableCell><Skeleton className="h-5 w-24" /></TableCell>
                  <TableCell><Skeleton className="h-5 w-16" /></TableCell>
                  <TableCell><Skeleton className="h-5 w-20" /></TableCell>
                  {hasAnySessions && <TableCell><Skeleton className="h-5 w-28" /></TableCell>}
                  <TableCell><Skeleton className="h-5 w-12" /></TableCell>
                  <TableCell><Skeleton className="h-5 w-32" /></TableCell>
                  <TableCell className="text-right"><div className="flex justify-end gap-2"><Skeleton className="h-8 w-8" /><Skeleton className="h-8 w-32" /></div></TableCell>
                </TableRow>
              ))
            ) : sortedAccounts.length === 0 ? (
              <TableRow>
                <TableCell colSpan={hasAnySessions ? 7 : 6} className="h-40 text-center text-muted-foreground">
                  <div className="flex flex-col items-center justify-center gap-2.5">
                    <div className="bg-muted/60 p-3 rounded-full">
                      <Users className="w-6 h-6 text-muted-foreground/60" />
                    </div>
                    <div className="space-y-1">
                      <p className="text-sm font-medium text-foreground">No Kaggle accounts connected</p>
                      <p className="text-xs text-muted-foreground max-w-sm">
                        Add a Kaggle account in Settings to pool GPU quota and deploy models.
                      </p>
                    </div>
                  </div>
                </TableCell>
              </TableRow>
            ) : (
              sortedAccounts.map((account) => {
                const isOnline = (Date.now() / 1000) - account.last_quota_update < 720;
                const runningDeps = runningByAccount.get(account.username) ?? [];

                return (
                  <TableRow
                    key={account.username}
                    className="group hover:bg-muted/20 border-border/60 transition-colors"
                  >
                    <TableCell className="font-medium font-mono text-sm text-foreground">
                      <span className="font-medium text-foreground">
                        {account.username}
                      </span>
                    </TableCell>

                    <TableCell>
                      <Badge
                        variant="outline"
                        className={cn(
                          'bg-background shadow-sm',
                          isOnline
                            ? 'text-green-500 border-green-500/20'
                            : 'text-muted-foreground border-muted-foreground/20',
                        )}
                      >
                        <Circle className={cn('w-2 h-2 mr-1.5 fill-current', isOnline ? 'text-green-500' : 'text-muted-foreground')} />
                        {isOnline ? 'Online' : 'Offline'}
                      </Badge>
                    </TableCell>

                    <TableCell>
                      {renderSessionAuthBadge(account.session_status)}
                    </TableCell>

                    {hasAnySessions && (
                      <TableCell>
                        {runningDeps.length === 0 ? (
                          <span className="text-xs text-muted-foreground/40 font-mono">—</span>
                        ) : runningDeps.length === 1 ? (
                          <SessionCell deployment={runningDeps[0]} />
                        ) : (
                          <div className="flex flex-col gap-2.5">
                            {runningDeps.map((dep) => (
                              <div key={dep.deployment_id} className="flex flex-col gap-0.5">
                                <span
                                  className="text-[11px] font-medium text-muted-foreground truncate max-w-[180px]"
                                  title={dep.model_name || dep.deployment_id}
                                >
                                  {dep.model_name || dep.deployment_id}
                                </span>
                                <SessionCell deployment={dep} />
                              </div>
                            ))}
                          </div>
                        )}
                      </TableCell>
                    )}

                    <TableCell className="text-muted-foreground font-mono text-sm">
                      {formatSeconds(account.gpu_quota_total_seconds)}
                    </TableCell>

                    <TableCell>
                      <QuotaBar
                        total={account.gpu_quota_total_seconds}
                        remaining={account.gpu_quota_remaining_seconds}
                      />
                    </TableCell>

                    <TableCell className="text-right">
                      <div className="flex justify-end items-center gap-2">
                      <Button
                        size="icon"
                        variant="ghost"
                        className="h-8 w-8 text-muted-foreground hover:text-foreground"
                        onClick={() => handleRefreshAccount(account.username)}
                        disabled={refreshingAccount === account.username || refreshingAll}
                        title="Refresh account quota"
                        aria-label={`Refresh quota for ${account.username}`}
                      >
                        <RefreshCw className={cn('w-4 h-4', (refreshingAccount === account.username) && 'animate-spin')} />
                      </Button>
                      <Button
                        size="sm"
                        variant="secondary"
                        className="border-primary/20 hover:border-primary/40 hover:bg-primary hover:text-primary-foreground"
                        onClick={() => setSelectedAccountId(account.username)}
                        data-testid={`button-deploy-${account.username}`}
                      >
                        <Rocket className="w-4 h-4 mr-1.5" /> Deploy
                      </Button>
                      </div>
                    </TableCell>
                  </TableRow>
                );
              })
            )}
          </TableBody>
        </Table>
        </div>
        )}
      </div>

      <DeployModal
        isOpen={!!selectedAccountId}
        onClose={() => setSelectedAccountId(null)}
        accountId={selectedAccountId || ''}
      />
    </div>
  );
}
