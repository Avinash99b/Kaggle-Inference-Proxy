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
  Clock,
  ChevronDown,
  ChevronUp,
  Hash,
  ExternalLink,
  Copy,
  Check,
  Loader2,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import { useToast } from '@/hooks/use-toast';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { ScrollArea } from '@/components/ui/scroll-area';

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

interface RequestLogEntry {
  timestamp: string;
  endpoint: string;
  method: string;
  worker_id: string | null;
  status_code: number;
  request: Record<string, any>;
  response: Record<string, any>;
}

function JsonViewer({ data }: { data: unknown }) {
  if (data === undefined || data === null) {
    return (
      <div className="p-4 bg-slate-950/80 rounded-md border border-border/60 text-slate-500 text-xs font-mono">
        null
      </div>
    );
  }

  const jsonString = typeof data === 'string' ? data : JSON.stringify(data, null, 2);
  const tokenRegex = /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?|[{}[\]:,])/g;
  const lines = jsonString.split('\n');

  return (
    <div className="max-h-[420px] h-auto w-full min-w-0 bg-slate-950/90 border border-border/60 rounded-md p-3 overflow-auto font-mono text-[11px] leading-relaxed select-all shadow-inner">
      <div className="table w-full border-collapse font-mono">
        {lines.map((line, lineIdx) => {
          let lastIndex = 0;
          const lineTokens: React.ReactNode[] = [];
          tokenRegex.lastIndex = 0;
          let match: RegExpExecArray | null;

          while ((match = tokenRegex.exec(line)) !== null) {
            const matchStr = match[0];
            const matchStart = match.index;

            if (matchStart > lastIndex) {
              lineTokens.push(line.slice(lastIndex, matchStart));
            }

            if (/^"/.test(matchStr)) {
              if (/:$/.test(matchStr)) {
                const keyStr = matchStr.slice(0, -1);
                lineTokens.push(
                  <span key={lineTokens.length} className="text-sky-400 font-semibold">{keyStr}</span>
                );
                lineTokens.push(<span key={lineTokens.length + '_c'} className="text-slate-400">:</span>);
              } else {
                lineTokens.push(
                  <span key={lineTokens.length} className="text-emerald-300">{matchStr}</span>
                );
              }
            } else if (/true|false/.test(matchStr)) {
              lineTokens.push(
                <span key={lineTokens.length} className="text-pink-400 font-semibold">{matchStr}</span>
              );
            } else if (/null/.test(matchStr)) {
              lineTokens.push(
                <span key={lineTokens.length} className="text-slate-500 italic">{matchStr}</span>
              );
            } else if (/-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?/.test(matchStr) && !/[{}[\]:,]/.test(matchStr)) {
              lineTokens.push(
                <span key={lineTokens.length} className="text-amber-300 font-medium">{matchStr}</span>
              );
            } else {
              lineTokens.push(
                <span key={lineTokens.length} className="text-slate-400">{matchStr}</span>
              );
            }

            lastIndex = tokenRegex.lastIndex;
          }

          if (lastIndex < line.length) {
            lineTokens.push(line.slice(lastIndex));
          }

          return (
            <div key={lineIdx} className="table-row">
              <span className="table-cell select-none text-right pr-2.5 text-slate-600 text-[10px] leading-relaxed w-7 font-mono border-r border-slate-800/80">
                {lineIdx + 1}
              </span>
              <span className="table-cell pl-3 leading-relaxed whitespace-pre font-mono">
                {lineTokens}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function ProxyDashboardTab() {
  const { secret, orchestratorUrl } = useAuth();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [ctxInputs, setCtxInputs] = useState<Record<string, string>>({});
  const [selectedLog, setSelectedLog] = useState<RequestLogEntry | null>(null);
  const [copiedReq, setCopiedReq] = useState(false);
  const [copiedRes, setCopiedRes] = useState(false);
  const [killWorkerTarget, setKillWorkerTarget] = useState<string | null>(null);
  const [killAllOpen, setKillAllOpen] = useState(false);

  const handleCopyJson = (data: unknown, type: 'req' | 'res') => {
    const jsonStr = typeof data === 'string' ? data : JSON.stringify(data, null, 2);
    navigator.clipboard.writeText(jsonStr);
    if (type === 'req') {
      setCopiedReq(true);
      setTimeout(() => setCopiedReq(false), 2000);
    } else {
      setCopiedRes(true);
      setTimeout(() => setCopiedRes(false), 2000);
    }
    toast({
      title: 'Copied to Clipboard',
      description: `${type === 'req' ? 'Request' : 'Response'} JSON copied to clipboard.`,
    });
  };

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

  // Poll Proxy Logs every 3 seconds
  const {
    data: logsData,
    isLoading: isLogsLoading,
    isError: isLogsError,
    error: logsError,
    refetch: refetchLogs,
  } = useQuery<{ logs: RequestLogEntry[] }>({
    queryKey: ['proxy-logs'],
    queryFn: () => authFetch('/api/proxy-logs'),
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
            Real-time multi-worker router state, GPU metrics, and inference request logging.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              refetchHealth();
              refetchLogs();
            }}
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

      {/* Inference Request Logs (Token Counts & Request History) */}
      <Card className="border-border/60 shadow-sm overflow-hidden">
        <CardHeader className="pb-3">
          <div className="flex justify-between items-center">
            <div>
              <CardTitle className="text-base font-semibold flex items-center gap-2">
                <Hash className="w-4 h-4 text-primary" /> Last 3 Request Logs & Token Counts
              </CardTitle>
              <CardDescription>Detailed token metrics and status for recent inference requests.</CardDescription>
            </div>
            <Button variant="ghost" size="sm" onClick={() => refetchLogs()} disabled={isLogsLoading}>
              <RefreshCw className={cn('w-3.5 h-3.5 mr-1', isLogsLoading && 'animate-spin')} /> Refresh Logs
            </Button>
          </div>
        </CardHeader>
        <CardContent className="space-y-3 overflow-x-auto w-full pb-4">
          {isLogsError ? (
            <QueryErrorState
              title="Failed to load request logs"
              error={logsError}
              onRetry={() => refetchLogs()}
              compact
            />
          ) : !logsData?.logs || logsData.logs.length === 0 ? (
            <div className="p-8 text-center text-muted-foreground font-mono text-xs border border-dashed rounded-md">
              No recent inference requests logged yet.
            </div>
          ) : (
            <div className="space-y-3 min-w-[750px] px-1">
              {logsData.logs.map((log, idx) => {
                const promptTokens = log.response?.usage?.prompt_tokens ?? log.response?.prompt_tokens ?? 0;
                const completionTokens = log.response?.usage?.completion_tokens ?? log.response?.completion_tokens ?? 0;
                const totalTokens = log.response?.usage?.total_tokens ?? log.response?.total_tokens ?? (promptTokens + completionTokens);
                const modelName = log.request?.model || 'unknown';

                return (
                  <div
                    key={idx}
                    role="button"
                    tabIndex={0}
                    onClick={() => setSelectedLog(log)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setSelectedLog(log);
                      }
                    }}
                    aria-label={`View ${log.method} ${log.endpoint} request details`}
                    className="border border-border/60 rounded-md bg-card p-3.5 space-y-2 font-mono text-xs cursor-pointer hover:border-primary/50 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring transition-colors shadow-sm overflow-x-auto scrollbar-thin"
                  >
                    <div className="flex justify-between items-center min-w-max gap-4 pr-2">
                      <div className="flex items-center gap-2 whitespace-nowrap">
                        <Badge variant="outline" className="text-xs bg-primary/10 border-primary/20 text-primary font-semibold whitespace-nowrap">
                          {log.method}
                        </Badge>
                        <span className="font-semibold text-foreground whitespace-nowrap">{log.endpoint}</span>
                        <Badge
                          variant="outline"
                          className={cn('whitespace-nowrap', log.status_code === 200 ? 'text-green-500 border-green-500/20' : 'text-red-500 border-red-500/20')}
                        >
                          {log.status_code}
                        </Badge>
                        <span className="text-muted-foreground text-[11px] font-sans whitespace-nowrap">Model: <strong className="text-foreground font-mono">{modelName}</strong></span>
                        {log.worker_id && <span className="text-muted-foreground text-[11px] font-sans whitespace-nowrap">Worker: <strong className="text-foreground font-mono">{log.worker_id}</strong></span>}
                      </div>
                      <div className="flex items-center gap-2 text-muted-foreground text-[11px] whitespace-nowrap shrink-0">
                        <Clock className="w-3.5 h-3.5" />
                        <span>{new Date(log.timestamp).toLocaleTimeString()}</span>
                        <ExternalLink className="w-3.5 h-3.5 ml-1 text-primary" />
                      </div>
                    </div>

                    {/* Token Count Stats */}
                    <div className="grid grid-cols-3 gap-2 bg-muted/40 p-2 rounded border border-border/40 text-center min-w-max md:min-w-0">
                      <div>
                        <span className="text-[10px] uppercase text-muted-foreground block font-sans whitespace-nowrap">Input (Prompt Tokens)</span>
                        <span className="font-bold text-sm text-foreground">{promptTokens}</span>
                      </div>
                      <div>
                        <span className="text-[10px] uppercase text-muted-foreground block font-sans whitespace-nowrap">Output (Completion Tokens)</span>
                        <span className="font-bold text-sm text-foreground">{completionTokens}</span>
                      </div>
                      <div>
                        <span className="text-[10px] uppercase text-muted-foreground block font-sans whitespace-nowrap">Total Tokens</span>
                        <span className="font-bold text-sm text-primary">{totalTokens}</span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Log Details Modal Dialog */}
      <Dialog open={!!selectedLog} onOpenChange={() => setSelectedLog(null)}>
        <DialogContent className="w-full max-w-3xl max-h-[85vh] flex flex-col font-mono p-0 overflow-hidden">
          <DialogHeader className="shrink-0 p-6 pb-3 border-b border-border/40">
            <DialogTitle className="flex items-center gap-2 text-base font-bold">
              <Hash className="w-4 h-4 text-primary" />
              Inference Request & Response Details
            </DialogTitle>
            <DialogDescription className="text-xs font-mono text-muted-foreground break-all">
              {selectedLog?.method} {selectedLog?.endpoint} &middot; Status {selectedLog?.status_code} &middot; {selectedLog?.timestamp ? new Date(selectedLog.timestamp).toLocaleString() : ''}
            </DialogDescription>
          </DialogHeader>

          {selectedLog && (() => {
            const promptTokens = selectedLog.response?.usage?.prompt_tokens ?? selectedLog.response?.prompt_tokens ?? 0;
            const completionTokens = selectedLog.response?.usage?.completion_tokens ?? selectedLog.response?.completion_tokens ?? 0;
            const totalTokens = selectedLog.response?.usage?.total_tokens ?? selectedLog.response?.total_tokens ?? (promptTokens + completionTokens);

            return (
              <div className="flex-1 overflow-y-auto p-6 pt-4 space-y-5">
                {/* Token Summary */}
                <div className="grid grid-cols-3 gap-2 w-full bg-muted/40 p-3 rounded-md border border-border/60 text-center shadow-sm">
                  <div className="min-w-0">
                    <span className="text-[10px] uppercase text-muted-foreground block font-sans truncate">Input Tokens</span>
                    <span className="font-bold text-sm md:text-base text-foreground block truncate">
                      {promptTokens}
                    </span>
                  </div>
                  <div className="min-w-0">
                    <span className="text-[10px] uppercase text-muted-foreground block font-sans truncate">Output Tokens</span>
                    <span className="font-bold text-sm md:text-base text-foreground block truncate">
                      {completionTokens}
                    </span>
                  </div>
                  <div className="min-w-0">
                    <span className="text-[10px] uppercase text-muted-foreground block font-sans truncate">Total Tokens</span>
                    <span className="font-bold text-sm md:text-base text-primary block truncate">
                      {totalTokens}
                    </span>
                  </div>
                </div>

                {/* Metadata */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs p-3 bg-card border border-border/60 rounded-md w-full min-w-0 shadow-sm">
                  <div className="min-w-0"><span className="text-muted-foreground font-sans">Model:</span> <span className="font-semibold text-foreground break-all">{selectedLog.request?.model || 'N/A'}</span></div>
                  <div className="min-w-0"><span className="text-muted-foreground font-sans">Worker ID:</span> <span className="font-semibold text-foreground font-mono break-all">{selectedLog.worker_id || 'N/A'}</span></div>
                  <div className="min-w-0"><span className="text-muted-foreground font-sans">Method:</span> <span className="font-semibold text-foreground">{selectedLog.method}</span></div>
                  <div className="min-w-0"><span className="text-muted-foreground font-sans">Endpoint:</span> <span className="font-semibold text-foreground break-all">{selectedLog.endpoint}</span></div>
                </div>

                {/* Full Request Body */}
                <div className="space-y-1.5 w-full min-w-0">
                  <h4 className="text-xs font-semibold text-foreground uppercase font-sans flex items-center justify-between">
                    <span>Request Body</span>
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-6 px-2 text-xs font-sans text-muted-foreground hover:text-foreground flex items-center gap-1.5"
                      onClick={() => handleCopyJson(selectedLog.request, 'req')}
                    >
                      {copiedReq ? <Check className="w-3.5 h-3.5 text-green-500" /> : <Copy className="w-3.5 h-3.5" />}
                      <span>{copiedReq ? 'Copied!' : 'Copy JSON'}</span>
                    </Button>
                  </h4>
                  <JsonViewer data={selectedLog.request} />
                </div>

                {/* Full Response Body */}
                <div className="space-y-1.5 w-full min-w-0">
                  <h4 className="text-xs font-semibold text-foreground uppercase font-sans flex items-center justify-between">
                    <span>Response Body</span>
                    <Button
                      variant="ghost"
                      size="sm"
                      className="h-6 px-2 text-xs font-sans text-muted-foreground hover:text-foreground flex items-center gap-1.5"
                      onClick={() => handleCopyJson(selectedLog.response, 'res')}
                    >
                      {copiedRes ? <Check className="w-3.5 h-3.5 text-green-500" /> : <Copy className="w-3.5 h-3.5" />}
                      <span>{copiedRes ? 'Copied!' : 'Copy JSON'}</span>
                    </Button>
                  </h4>
                  <JsonViewer data={selectedLog.response} />
                </div>
              </div>
            );
          })()}
        </DialogContent>
      </Dialog>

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
