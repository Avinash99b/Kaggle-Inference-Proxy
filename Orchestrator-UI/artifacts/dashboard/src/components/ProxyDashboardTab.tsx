import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { useAuth } from '@/context/AuthContext';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Skeleton } from '@/components/ui/skeleton';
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
} from 'lucide-react';
import { cn } from '@/lib/utils';
import { useToast } from '@/hooks/use-toast';

interface WorkerSnapshot {
  worker_id: str;
  online: boolean;
  transport: string;
  status: string;
  current_model: string | null;
  n_ctx: number | null;
  known_models: string[];
  in_flight_jobs: number;
  queue_depth: number;
  gpu_name: string | null;
  gpu_util: number | null;
  gpu_mem_used: number | null;
  gpu_mem_total: number | null;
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
  request: {
    model: string | null;
    messages?: any[];
    max_tokens?: number | null;
    stream?: boolean | null;
  };
  response: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
    finish_reason: string | null;
  };
}

export function ProxyDashboardTab() {
  const { secret } = useAuth();
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [ctxInputs, setCtxInputs] = useState<Record<string, string>>({});
  const [expandedLogs, setExpandedLogs] = useState<Record<number, boolean>>({});

  // Helper for authenticated fetch
  const authFetch = async (path: string, options: RequestInit = {}) => {
    const headers = new Headers(options.headers || {});
    if (secret) {
      headers.set('Authorization', `Bearer ${secret}`);
      headers.set('Cookie', `orch_secret=${encodeURIComponent(secret)}`);
    }
    const res = await fetch(path, { ...options, headers });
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
    if (confirm(`Kill worker "${workerId}"? This will cancel all in-flight jobs and reset the runner.`)) {
      killWorkerMutation.mutate(workerId);
    }
  };

  const handleKillAll = () => {
    if (confirm('Kill ALL workers in the fleet? This resets all runner subprocesses and cancels active jobs.')) {
      killAllMutation.mutate();
    }
  };

  const toggleLogExpand = (index: number) => {
    setExpandedLogs((prev) => ({ ...prev, [index]: !prev[index] }));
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
      <Card className="border-border/60 shadow-sm">
        <CardHeader className="pb-3">
          <CardTitle className="text-base font-semibold">Worker Fleet</CardTitle>
          <CardDescription>All active Kaggle worker nodes serving models.</CardDescription>
        </CardHeader>
        <CardContent className="p-0">
          <Table>
            <TableHeader className="bg-muted/30">
              <TableRow className="hover:bg-transparent border-border/60">
                <TableHead className="font-medium">Worker ID</TableHead>
                <TableHead className="font-medium">Status</TableHead>
                <TableHead className="font-medium">Transport</TableHead>
                <TableHead className="font-medium">Model</TableHead>
                <TableHead className="font-medium">Context (n_ctx)</TableHead>
                <TableHead className="font-medium">GPU & VRAM</TableHead>
                <TableHead className="font-medium">Queue / In-Flight</TableHead>
                <TableHead className="font-medium">Heartbeat</TableHead>
                <TableHead className="text-right font-medium">Actions</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {isHealthLoading ? (
                Array.from({ length: 3 }).map((_, i) => (
                  <TableRow key={i} className="border-border/60">
                    <TableCell><Skeleton className="h-5 w-24" /></TableCell>
                    <TableCell><Skeleton className="h-5 w-16" /></TableCell>
                    <TableCell><Skeleton className="h-5 w-20" /></TableCell>
                    <TableCell><Skeleton className="h-5 w-28" /></TableCell>
                    <TableCell><Skeleton className="h-5 w-24" /></TableCell>
                    <TableCell><Skeleton className="h-5 w-32" /></TableCell>
                    <TableCell><Skeleton className="h-5 w-16" /></TableCell>
                    <TableCell><Skeleton className="h-5 w-16" /></TableCell>
                    <TableCell className="text-right"><Skeleton className="h-8 w-16 ml-auto" /></TableCell>
                  </TableRow>
                ))
              ) : workers.length === 0 ? (
                <TableRow>
                  <TableCell colSpan={9} className="h-24 text-center text-muted-foreground font-mono">
                    No active worker instances connected to the proxy.
                  </TableCell>
                </TableRow>
              ) : (
                workers.map((w) => (
                  <TableRow key={w.worker_id} className="border-border/60 hover:bg-muted/20">
                    <TableCell className="font-mono font-medium text-sm">{w.worker_id}</TableCell>
                    <TableCell>
                      <Badge
                        variant="outline"
                        className={cn(
                          'font-mono text-xs',
                          w.online
                            ? 'text-green-500 border-green-500/30 bg-green-500/10'
                            : 'text-red-500 border-red-500/30 bg-red-500/10',
                        )}
                      >
                        {w.online ? (w.status || 'online') : 'offline'}
                      </Badge>
                    </TableCell>
                    <TableCell className="font-mono text-xs text-muted-foreground uppercase">{w.transport}</TableCell>
                    <TableCell className="font-mono text-xs text-foreground">{w.current_model || '—'}</TableCell>
                    <TableCell>
                      <div className="flex items-center gap-1.5">
                        <Input
                          type="number"
                          placeholder={w.n_ctx ? String(w.n_ctx) : '—'}
                          className="h-7 w-20 text-xs font-mono"
                          value={ctxInputs[w.worker_id] ?? ''}
                          onChange={(e) => setCtxInputs({ ...ctxInputs, [w.worker_id]: e.target.value })}
                        />
                        <Button
                          size="sm"
                          variant="outline"
                          className="h-7 px-2 text-xs"
                          onClick={() => handleSetContext(w.worker_id)}
                          disabled={setContextMutation.isPending}
                        >
                          Set
                        </Button>
                      </div>
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {w.gpu_name ? (
                        <div>
                          <span>{w.gpu_name}</span>
                          <span className="text-muted-foreground block text-[11px]">
                            {w.gpu_util}% util | {w.gpu_mem_used}MB/{w.gpu_mem_total}MB
                          </span>
                        </div>
                      ) : (
                        '—'
                      )}
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {w.in_flight_jobs} run / {w.queue_depth} q
                    </TableCell>
                    <TableCell className="font-mono text-xs text-muted-foreground">
                      {w.last_heartbeat_age_seconds !== null ? `${w.last_heartbeat_age_seconds.toFixed(1)}s ago` : 'never'}
                    </TableCell>
                    <TableCell className="text-right">
                      <Button
                        size="sm"
                        variant="destructive"
                        className="h-7 px-2.5 text-xs"
                        onClick={() => handleKillWorker(w.worker_id)}
                        disabled={killWorkerMutation.isPending}
                      >
                        <Skull className="w-3.5 h-3.5 mr-1" /> Kill
                      </Button>
                    </TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </CardContent>
      </Card>

      {/* Inference Request Logs (Token Counts & Request History) */}
      <Card className="border-border/60 shadow-sm">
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
        <CardContent className="space-y-3">
          {!logsData?.logs || logsData.logs.length === 0 ? (
            <div className="p-8 text-center text-muted-foreground font-mono text-xs border border-dashed rounded-md">
              No recent inference requests logged yet.
            </div>
          ) : (
            logsData.logs.map((log, idx) => (
              <div key={idx} className="border border-border/60 rounded-md bg-card p-3 space-y-2 font-mono text-xs">
                <div className="flex justify-between items-center cursor-pointer" onClick={() => toggleLogExpand(idx)}>
                  <div className="flex items-center gap-2">
                    <Badge variant="outline" className="text-xs bg-primary/10 border-primary/20 text-primary">
                      {log.method}
                    </Badge>
                    <span className="font-semibold text-foreground">{log.endpoint}</span>
                    <Badge
                      variant="outline"
                      className={cn(log.status_code === 200 ? 'text-green-500 border-green-500/20' : 'text-red-500 border-red-500/20')}
                    >
                      {log.status_code}
                    </Badge>
                    {log.worker_id && <span className="text-muted-foreground text-[11px]">Worker: {log.worker_id}</span>}
                  </div>
                  <div className="flex items-center gap-3">
                    <div className="flex items-center gap-2 text-muted-foreground">
                      <Clock className="w-3.5 h-3.5" />
                      <span>{new Date(log.timestamp).toLocaleTimeString()}</span>
                    </div>
                    {expandedLogs[idx] ? <ChevronUp className="w-4 h-4 text-muted-foreground" /> : <ChevronDown className="w-4 h-4 text-muted-foreground" />}
                  </div>
                </div>

                {/* Token Count Stats */}
                <div className="grid grid-cols-3 gap-2 bg-muted/40 p-2.5 rounded border border-border/40 text-center">
                  <div>
                    <span className="text-[10px] uppercase text-muted-foreground block font-sans">Prompt Tokens</span>
                    <span className="font-bold text-sm text-foreground">{log.response.prompt_tokens}</span>
                  </div>
                  <div>
                    <span className="text-[10px] uppercase text-muted-foreground block font-sans">Completion Tokens</span>
                    <span className="font-bold text-sm text-foreground">{log.response.completion_tokens}</span>
                  </div>
                  <div>
                    <span className="text-[10px] uppercase text-muted-foreground block font-sans">Total Tokens</span>
                    <span className="font-bold text-sm text-primary">{log.response.total_tokens}</span>
                  </div>
                </div>

                {/* Expanded Details */}
                {expandedLogs[idx] && (
                  <div className="space-y-2 pt-2 border-t border-border/40 text-[11px]">
                    <div>
                      <span className="text-muted-foreground">Model: </span>
                      <span className="text-foreground font-semibold">{log.request.model || 'N/A'}</span>
                    </div>
                    {log.response.finish_reason && (
                      <div>
                        <span className="text-muted-foreground">Finish Reason: </span>
                        <span>{log.response.finish_reason}</span>
                      </div>
                    )}
                    {log.request.messages && (
                      <div className="space-y-1">
                        <span className="text-muted-foreground block">Request Prompt / Messages:</span>
                        <pre className="p-2 bg-background rounded border border-border/40 overflow-x-auto text-[11px] max-h-32">
                          {JSON.stringify(log.request.messages, null, 2)}
                        </pre>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))
          )}
        </CardContent>
      </Card>
    </div>
  );
}
