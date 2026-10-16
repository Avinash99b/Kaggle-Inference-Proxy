import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { useAuth } from '@/context/AuthContext';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Skeleton } from '@/components/ui/skeleton';
import { ConfirmDialog } from './ConfirmDialog';
import { QueryErrorState } from './QueryErrorState';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table';
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
  CardDescription,
} from '@/components/ui/card';
import {
  Activity,
  Cpu,
  RefreshCw,
  Zap,
  Server,
  Skull,
  Radio,
  Loader2,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import { useToast } from '@/hooks/use-toast';

interface WorkerGpuStats {
  name?: string | null;
  gpu_name?: string | null;
  total_mb?: number | null;
  used_mb?: number | null;
  free_mb?: number | null;
  utilization_percent?: number | null;
  gpu_util?: number | null;
  gpu_mem_used?: number | null;
  gpu_mem_total?: number | null;
}

interface WorkerSnapshot {
  worker_id: string;
  online: boolean;
  transport: string;
  status: string;
  current_model: string | null;
  n_ctx: number | null;
  known_models: string[];
  in_flight_jobs: number;
  queue_depth: number;
  gpu_name?: string | null;
  gpu_util?: number | null;
  gpu_mem_used?: number | null;
  gpu_mem_total?: number | null;
  gpu_stats?: WorkerGpuStats | null;
  last_heartbeat_age_seconds: number | null;
}

interface ProxyHealthResponse {
  status: string;
  timestamp: string;
  workers: WorkerSnapshot[];
  queue_depth: number;
  in_flight_jobs: number;
}

export function ProxyDashboardTab() {
  const { secret, orchestratorUrl } = useAuth();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [ctxInputs, setCtxInputs] = useState<Record<string, string>>({});
  const [killWorkerTarget, setKillWorkerTarget] = useState<string | null>(null);
  const [killAllOpen, setKillAllOpen] = useState(false);

  // Helper for authenticated fetch
  const authFetch = async (path: string, options: RequestInit = {}) => {
    const headers = new Headers(options.headers || {});
    if (secret) {
      headers.set('Authorization', `Bearer ${secret}`);
    }
    let targetUrl = orchestratorUrl && path.startsWith('/')
      ? `${orchestratorUrl.replace(/\/+$/, '')}${path}`
      : path;

    if (secret && !targetUrl.includes('secret=') && !targetUrl.includes('token=')) {
      const sep = targetUrl.includes('?') ? '&' : '?';
      targetUrl = `${targetUrl}${sep}secret=${encodeURIComponent(secret)}`;
    }

    const res = await fetch(targetUrl, { ...options, headers });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || `Request failed with status ${res.status}`);
    }
    return res.json();
  };

  // Poll Proxy Health every 3 seconds
  const {
    data: healthData,
    isLoading: isHealthLoading,
    isFetching: isHealthFetching,
    isError: isHealthError,
    error: healthError,
    refetch: refetchHealth,
  } = useQuery<ProxyHealthResponse>({
    queryKey: ['proxy-health'],
    queryFn: () => authFetch('/health'),
    refetchInterval: 3000,
  });

  // Set Context Mutation
  const setContextMutation = useMutation({
    mutationFn: async ({ workerId, nCtx }: { workerId: string; nCtx: number }) => {
      return authFetch(`/worker/${encodeURIComponent(workerId)}/set-context`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ n_ctx: nCtx }),
      });
    },
    onSuccess: (_, { workerId, nCtx }) => {
      toast({
        title: 'Context Size Updated',
        description: `Worker ${workerId} context size set to ${nCtx} tokens.`,
      });
      setCtxInputs((prev) => ({ ...prev, [workerId]: '' }));
      queryClient.invalidateQueries({ queryKey: ['proxy-health'] });
    },
    onError: (err: Error) => {
      toast({
        title: 'Failed to Update Context',
        description: err.message,
        variant: 'destructive',
      });
    },
  });

  // Kill Worker Mutation
  const killWorkerMutation = useMutation({
    mutationFn: async (workerId: string) => {
      return authFetch(`/worker/${encodeURIComponent(workerId)}/kill`, {
        method: 'POST',
      });
    },
    onSuccess: (data, workerId) => {
      toast({
        title: 'Worker Reset',
        description: `Worker ${workerId} hard-killed successfully (${data.jobs_cancelled ?? 0} jobs cancelled).`,
      });
      queryClient.invalidateQueries({ queryKey: ['proxy-health'] });
    },
    onError: (err: Error) => {
      toast({
        title: 'Kill Failed',
        description: err.message,
        variant: 'destructive',
      });
    },
  });

  // Kill All Mutation
  const killAllMutation = useMutation({
    mutationFn: async () => {
      return authFetch('/kill-all');
    },
    onSuccess: (data) => {
      toast({
        title: 'Fleet Reset Completed',
        description: `All workers killed (${data.jobs_cancelled ?? 0} jobs cancelled).`,
      });
      queryClient.invalidateQueries({ queryKey: ['proxy-health'] });
    },
    onError: (err: Error) => {
      toast({
        title: 'Kill All Failed',
        description: err.message,
        variant: 'destructive',
      });
    },
  });

  const workers = healthData?.workers ?? [];
  const onlineWorkers = workers.filter((w) => w.online);

  const handleSetContext = (workerId: string) => {
    const val = parseInt(ctxInputs[workerId] || '', 10);
    if (!val || val <= 0) {
      toast({
        title: 'Invalid Context Size',
        description: 'Please enter a positive integer for context size.',
        variant: 'destructive',
      });
      return;
    }
    setContextMutation.mutate({ workerId, nCtx: val });
  };

  const handleKillWorker = (workerId: string) => {
    setKillWorkerTarget(workerId);
  };

  const handleKillAll = () => {
    setKillAllOpen(true);
  };

  return (
    <div className="space-y-6 animate-in fade-in duration-500">
      {/* Header */}
      <div className="flex justify-between items-center">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-foreground flex items-center gap-2">
            <Server className="w-5 h-5 text-primary" /> Proxy & Fleet Dashboard
          </h2>
          <p className="text-sm text-muted-foreground">
            Real-time multi-worker router state and GPU metrics.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => refetchHealth()}
            disabled={isHealthFetching}
          >
            <RefreshCw className={cn('w-4 h-4 mr-2', isHealthFetching && 'animate-spin')} />
            Refresh
          </Button>
          <Button
            variant="destructive"
            size="sm"
            onClick={handleKillAll}
            disabled={killAllMutation.isPending}
          >
            <Skull className="w-4 h-4 mr-1.5" />
            Kill All Workers
          </Button>
        </div>
      </div>

      {/* Summary Cards */}
      {isHealthError ? (
        <QueryErrorState
          title="Cannot reach the proxy fleet"
          error={healthError}
          onRetry={() => refetchHealth()}
          isRetrying={isHealthFetching}
        />
      ) : (
      <>
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <Card className="bg-card/50 border-border/60">
          <CardHeader className="flex flex-row items-center justify-between pb-2 space-y-0">
            <CardTitle className="text-xs font-mono uppercase text-muted-foreground">Active Workers</CardTitle>
            <Radio className="w-4 h-4 text-green-500" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono">
              {onlineWorkers.length} <span className="text-xs text-muted-foreground font-normal">/ {workers.length}</span>
            </div>
            <p className="text-xs text-muted-foreground mt-1">Connected & online</p>
          </CardContent>
        </Card>

        <Card className="bg-card/50 border-border/60">
          <CardHeader className="flex flex-row items-center justify-between pb-2 space-y-0">
            <CardTitle className="text-xs font-mono uppercase text-muted-foreground">Queue Depth</CardTitle>
            <Zap className="w-4 h-4 text-amber-500" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono">{healthData?.queue_depth ?? 0}</div>
            <p className="text-xs text-muted-foreground mt-1">Requests waiting in queue</p>
          </CardContent>
        </Card>

        <Card className="bg-card/50 border-border/60">
          <CardHeader className="flex flex-row items-center justify-between pb-2 space-y-0">
            <CardTitle className="text-xs font-mono uppercase text-muted-foreground">In-Flight Jobs</CardTitle>
            <Activity className="w-4 h-4 text-blue-500" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono">{healthData?.in_flight_jobs ?? 0}</div>
            <p className="text-xs text-muted-foreground mt-1">Currently generating tokens</p>
          </CardContent>
        </Card>

        <Card className="bg-card/50 border-border/60">
          <CardHeader className="flex flex-row items-center justify-between pb-2 space-y-0">
            <CardTitle className="text-xs font-mono uppercase text-muted-foreground">System Status</CardTitle>
            <Cpu className="w-4 h-4 text-purple-500" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono capitalize">{healthData?.status ?? 'Offline'}</div>
            <p className="text-xs text-muted-foreground mt-1">Router operational</p>
          </CardContent>
        </Card>
      </div>

      {/* Workers Table */}
      <Card className="border-border/60 shadow-sm overflow-hidden">
        <CardHeader className="pb-3">
          <CardTitle className="text-base font-semibold">Worker Fleet</CardTitle>
          <CardDescription>All active Kaggle worker nodes serving models.</CardDescription>
        </CardHeader>
        <CardContent className="p-0">
          <div className="w-full overflow-x-auto scrollbar-thin">
            <Table className="w-full min-w-[1000px] whitespace-nowrap">
              <TableHeader className="bg-muted/30">
                <TableRow className="hover:bg-transparent border-border/60">
                  <TableHead className="font-medium whitespace-nowrap px-4 py-3">Worker ID</TableHead>
                  <TableHead className="font-medium whitespace-nowrap px-4 py-3">Status</TableHead>
                  <TableHead className="font-medium whitespace-nowrap px-4 py-3">Transport</TableHead>
                  <TableHead className="font-medium whitespace-nowrap px-4 py-3">Model</TableHead>
                  <TableHead className="font-medium whitespace-nowrap px-4 py-3">Context (n_ctx)</TableHead>
                  <TableHead className="font-medium whitespace-nowrap px-4 py-3">GPU & VRAM</TableHead>
                  <TableHead className="font-medium whitespace-nowrap px-4 py-3">In-Flight / Queue</TableHead>
                  <TableHead className="font-medium whitespace-nowrap px-4 py-3">Heartbeat</TableHead>
                  <TableHead className="text-right font-medium whitespace-nowrap px-4 py-3">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {isHealthLoading ? (
                  Array.from({ length: 3 }).map((_, i) => (
                    <TableRow key={i} className="border-border/60">
                      <TableCell className="px-4 py-3"><Skeleton className="h-5 w-24" /></TableCell>
                      <TableCell className="px-4 py-3"><Skeleton className="h-5 w-16" /></TableCell>
                      <TableCell className="px-4 py-3"><Skeleton className="h-5 w-20" /></TableCell>
                      <TableCell className="px-4 py-3"><Skeleton className="h-5 w-28" /></TableCell>
                      <TableCell className="px-4 py-3"><Skeleton className="h-5 w-24" /></TableCell>
                      <TableCell className="px-4 py-3"><Skeleton className="h-5 w-32" /></TableCell>
                      <TableCell className="px-4 py-3"><Skeleton className="h-5 w-16" /></TableCell>
                      <TableCell className="px-4 py-3"><Skeleton className="h-5 w-16" /></TableCell>
                      <TableCell className="text-right px-4 py-3"><Skeleton className="h-8 w-16 ml-auto" /></TableCell>
                    </TableRow>
                  ))
                ) : workers.length === 0 ? (
                  <TableRow>
                    <TableCell colSpan={9} className="h-24 text-center text-muted-foreground font-mono">
                      No active worker instances connected to the proxy.
                    </TableCell>
                  </TableRow>
                ) : (
                  workers.map((w) => {
                    const gpuStats = w.gpu_stats;
                    const gpuUtil = gpuStats?.utilization_percent ?? gpuStats?.gpu_util ?? w.gpu_util;
                    const gpuMemUsed = gpuStats?.used_mb ?? w.gpu_mem_used;
                    const gpuMemTotal = gpuStats?.total_mb ?? w.gpu_mem_total;
                    const gpuName = gpuStats?.name || gpuStats?.gpu_name || w.gpu_name;
                    const hasGpuData =
                      (gpuMemTotal !== undefined && gpuMemTotal !== null && gpuMemTotal > 0) ||
                      (gpuUtil !== undefined && gpuUtil !== null) ||
                      !!gpuName;

                    return (
                      <TableRow key={w.worker_id} className="border-border/60 hover:bg-muted/20">
                        <TableCell className="font-mono font-medium text-sm whitespace-nowrap px-4 py-3">{w.worker_id}</TableCell>
                        <TableCell className="whitespace-nowrap px-4 py-3">
                          <Badge
                            variant="outline"
                            className={cn(
                              'font-mono text-xs whitespace-nowrap',
                              w.online
                                ? 'text-green-500 border-green-500/30 bg-green-500/10'
                                : 'text-red-500 border-red-500/30 bg-red-500/10',
                            )}
                          >
                            {w.online ? (w.status || 'online') : 'offline'}
                          </Badge>
                        </TableCell>
                        <TableCell className="font-mono text-xs text-muted-foreground uppercase whitespace-nowrap px-4 py-3">{w.transport}</TableCell>
                        <TableCell className="font-mono text-xs text-foreground whitespace-nowrap px-4 py-3">{w.current_model || '—'}</TableCell>
                        <TableCell className="whitespace-nowrap px-4 py-3">
                          <div className="flex items-center gap-1.5">
                            <Input
                              type="number"
                              placeholder={w.n_ctx ? String(w.n_ctx) : '—'}
                              className="h-7 w-20 text-xs font-mono"
                              value={ctxInputs[w.worker_id] ?? ''}
                              onChange={(e) => setCtxInputs({ ...ctxInputs, [w.worker_id]: e.target.value })}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') {
                                  e.preventDefault();
                                  handleSetContext(w.worker_id);
                                }
                              }}
                              aria-label={`Context size (n_ctx) for worker ${w.worker_id}`}
                            />
                            <Button
                              size="sm"
                              variant="outline"
                              className="h-7 px-2 text-xs"
                              onClick={() => handleSetContext(w.worker_id)}
                              disabled={setContextMutation.isPending && setContextMutation.variables?.workerId === w.worker_id}
                              aria-label={`Set context size for worker ${w.worker_id}`}
                            >
                              {setContextMutation.isPending && setContextMutation.variables?.workerId === w.worker_id ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                'Set'
                              )}
                            </Button>
                          </div>
                        </TableCell>
                        <TableCell className="font-mono text-xs whitespace-nowrap px-4 py-3">
                          {hasGpuData ? (
                            <div className="flex flex-col">
                              <span className="font-semibold text-foreground whitespace-nowrap">{gpuName || 'GPU'}</span>
                              <span className="text-muted-foreground text-[11px] whitespace-nowrap">
                                {gpuUtil !== undefined && gpuUtil !== null ? `${gpuUtil}% util` : '—'}
                                {gpuMemTotal ? ` | ${gpuMemUsed ?? 0}MB/${gpuMemTotal}MB` : ''}
                              </span>
                            </div>
                          ) : (
                            '—'
                          )}
                        </TableCell>
                        <TableCell className="font-mono text-xs whitespace-nowrap px-4 py-3">
                          {w.in_flight_jobs} run / {w.queue_depth} q
                        </TableCell>
                        <TableCell className="font-mono text-xs text-muted-foreground whitespace-nowrap px-4 py-3">
                          {w.last_heartbeat_age_seconds !== null ? `${w.last_heartbeat_age_seconds.toFixed(1)}s ago` : 'never'}
                        </TableCell>
                        <TableCell className="text-right whitespace-nowrap px-4 py-3">
                          <Button
                            size="sm"
                            variant="destructive"
                            className="h-7 px-2.5 text-xs"
                            onClick={() => handleKillWorker(w.worker_id)}
                            disabled={killWorkerMutation.isPending && killWorkerMutation.variables === w.worker_id}
                            aria-label={`Kill worker ${w.worker_id}`}
                          >
                            <Skull className="w-3.5 h-3.5 mr-1" /> Kill
                          </Button>
                        </TableCell>
                      </TableRow>
                    );
                  })
                )}
              </TableBody>
            </Table>
          </div>
        </CardContent>
      </Card>
      </>
      )}

      <ConfirmDialog
        open={killAllOpen}
        onOpenChange={setKillAllOpen}
        title="Kill ALL workers in the fleet?"
        description="This resets every runner subprocess and cancels all in-flight jobs across the fleet. Clients connected to any worker will be interrupted."
        confirmLabel="Kill all workers"
        loading={killAllMutation.isPending}
        onConfirm={() => {
          killAllMutation.mutate(undefined, { onSettled: () => setKillAllOpen(false) });
        }}
      />

      <ConfirmDialog
        open={!!killWorkerTarget}
        onOpenChange={(open) => { if (!open) setKillWorkerTarget(null); }}
        title={`Kill worker ${killWorkerTarget ?? ''}?`}
        description="This cancels all in-flight jobs on this worker and resets its runner subprocess. The worker will need to reload its model before serving again."
        confirmLabel="Kill worker"
        loading={killWorkerMutation.isPending}
        onConfirm={() => {
          if (killWorkerTarget) {
            killWorkerMutation.mutate(killWorkerTarget, {
              onSettled: () => setKillWorkerTarget(null),
            });
          }
        }}
      />
    </div>
  );
}
