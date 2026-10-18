import { useEffect, useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { useAuth } from '@/context/AuthContext';
import { useToast } from '@/hooks/use-toast';
import { cn } from '@/lib/utils';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Skeleton } from '@/components/ui/skeleton';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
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
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { ConfirmDialog } from './ConfirmDialog';
import { QueryErrorState } from './QueryErrorState';
import { JsonViewer } from './JsonViewer';
import { ChatView } from './ChatView';
import {
  ScrollText,
  RefreshCw,
  Download,
  Trash2,
  Copy,
  Check,
  Loader2,
  ChevronLeft,
  ChevronRight,
  Hash,
  Info,
  EyeOff,
} from 'lucide-react';

interface InferenceLogUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

interface InferenceLogEntry {
  id: string;
  timestamp: string;
  timestamp_ms: number;
  endpoint: string;
  method: string;
  model: string;
  worker_id: string | null;
  status_code: number;
  stream: boolean;
  duration_ms: number | null;
  /** Time-to-first-token measured by the proxy (ms); null for batch requests. */
  ttft_ms: number | null;
  /** Time-to-first-token measured by the inference worker and reported to the
   * proxy (ms); null for batch requests. */
  client_ttft_ms: number | null;
  /** True when `usage` was estimated from text length instead of being reported
   * by the backend (e.g. a stream that never asked for include_usage). */
  usage_estimated?: boolean;
  usage: InferenceLogUsage;
  request: Record<string, any>;
  response: Record<string, any>;
}

interface InferenceLogsResponse {
  logs: InferenceLogEntry[];
  total: number;
  offset: number;
  limit: number;
}

/** Page-size options exposed by the client-side paging selector. */
const PAGE_SIZE_OPTIONS = [10, 25, 50, 100] as const;

/**
 * Render a time-to-first-token measurement for display.
 *
 * TTFT only exists for streamed requests — a batch response arrives in one
 * piece, so there is no separate first token to time. Both the table and the
 * detail dialog use this so the wording never drifts between views.
 */
function ttftDisplay(
  ms: number | null | undefined,
  stream: boolean,
  who: 'proxy' | 'client',
): { text: string; missing: boolean; title?: string } {
  if (ms != null) return { text: String(Math.round(ms)), missing: false };
  if (!stream) {
    return {
      text: 'n/a (batch)',
      missing: true,
      title: 'Not applicable: a non-streaming response arrives in one piece.',
    };
  }
  return {
    text: '—',
    missing: true,
    title: who === 'proxy'
      ? 'No token was streamed, so no first-token time was captured.'
      : 'The worker did not report a first-token time for this stream.',
  };
}

export function LogsTab() {
  const { secret, orchestratorUrl } = useAuth();
  const { toast } = useToast();
  const queryClient = useQueryClient();

  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(25);
  const [selectedLog, setSelectedLog] = useState<InferenceLogEntry | null>(null);
  const [payloadTab, setPayloadTab] = useState<'chat' | 'response' | 'request'>('chat');
  const [copiedRequest, setCopiedRequest] = useState(false);
  const [copiedResponse, setCopiedResponse] = useState(false);
  const [clearOpen, setClearOpen] = useState(false);
  // When enabled, every log whose endpoint contains "/models" is excluded
  // (e.g. /v1/models and /v1/models/{id} listing calls).
  const [ignoreModels, setIgnoreModels] = useState(true);

  // Opening a log lands on the Chat view (the whole conversation rendered as
// bubbles); the raw Request/Response JSON is one tab away.
  const openLog = (log: InferenceLogEntry) => {
    setPayloadTab('chat');
    setSelectedLog(log);
  };

  // Helper for authenticated fetch (mirrors ProxyDashboardTab so both tabs
  // route through the orchestrator with the same secret handling).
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

  const offset = (page - 1) * pageSize;
  const excludeModelsParam = ignoreModels
    ? `&exclude_endpoint=${encodeURIComponent('/models')}`
    : '';

  const {
    data,
    isLoading,
    isFetching,
    isError,
    error,
    refetch,
  } = useQuery<InferenceLogsResponse>({
    queryKey: ['inference-logs', page, pageSize, ignoreModels],
    queryFn: () =>
      authFetch(
        `/api/inference-logs?offset=${offset}&limit=${pageSize}${excludeModelsParam}`,
      ),
    refetchInterval: 5000,
  });

  const logs = data?.logs ?? [];
  const total = data?.total ?? 0;
  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  // Keep the page in range when the filtered result set shrinks (e.g. after
  // enabling "Ignore /models" or clearing logs).
  useEffect(() => {
    if (page > totalPages) setPage(totalPages);
  }, [page, totalPages]);

  const handleCopyJson = (payload: unknown, which: 'request' | 'response') => {
    const jsonStr = typeof payload === 'string' ? payload : JSON.stringify(payload, null, 2);
    navigator.clipboard.writeText(jsonStr);
    if (which === 'request') {
      setCopiedRequest(true);
      setTimeout(() => setCopiedRequest(false), 2000);
    } else {
      setCopiedResponse(true);
      setTimeout(() => setCopiedResponse(false), 2000);
    }
    toast({
      title: 'Copied to Clipboard',
      description: `${which === 'request' ? 'Request' : 'Response'} JSON copied to clipboard.`,
    });
  };

  const handlePageSizeChange = (value: string) => {
    setPageSize(Number(value));
    setPage(1);
  };

  // Clear Logs mutation — resets the paged view back to page 1 after success.
  const clearLogsMutation = useMutation({
    mutationFn: async () => {
      return authFetch('/api/inference-logs/clear', { method: 'POST' });
    },
    onSuccess: (result: { cleared?: number }) => {
      const cleared = result?.cleared ?? 0;
      toast({
        title: 'Logs Cleared',
        description: `${cleared} inference log${cleared === 1 ? '' : 's'} removed.`,
      });
      setPage(1);
      setSelectedLog(null);
      queryClient.invalidateQueries({ queryKey: ['inference-logs'] });
    },
    onError: (err: Error) => {
      toast({
        title: 'Failed to Clear Logs',
        description: err.message,
        variant: 'destructive',
      });
    },
  });

  // Export ALL logs as a downloaded .json file. The filename is derived locally
  // (the response body is JSON, not a file) using the blob+anchor pattern from
  // lib/notebookDownload.ts.
  const exportMutation = useMutation({
    mutationFn: async () => {
      const payload = await authFetch('/api/inference-logs/export');
      const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: 'application/json',
      });
      const fileName = `inference-logs-${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
      const objectUrl = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      try {
        anchor.href = objectUrl;
        anchor.download = fileName;
        anchor.rel = 'noopener';
        anchor.style.display = 'none';
        document.body.appendChild(anchor);
        anchor.click();
      } finally {
        anchor.remove();
        URL.revokeObjectURL(objectUrl);
      }
      return { payload, fileName };
    },
    onSuccess: ({ payload, fileName }) => {
      toast({
        title: 'Export Complete',
        description: `Downloaded ${payload?.total ?? 0} log entries as ${fileName}.`,
      });
    },
    onError: (err: Error) => {
      toast({
        title: 'Export Failed',
        description: err.message,
        variant: 'destructive',
      });
    },
  });

  return (
    <div className="space-y-6 animate-in fade-in duration-500">
      {/* Header */}
      <div className="flex flex-wrap justify-between items-start gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-foreground flex items-center gap-2">
            <ScrollText className="w-5 h-5 text-primary" /> Inference Logs
          </h2>
          <p className="text-sm text-muted-foreground">
            Full request &amp; response history for every OpenAI-compatible inference call handled by the proxy.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant={ignoreModels ? 'default' : 'outline'}
            size="sm"
            onClick={() => {
              setIgnoreModels((v) => !v);
              setPage(1);
            }}
            aria-pressed={ignoreModels}
            title="Hide every log entry whose endpoint contains /models (e.g. /v1/models and /v1/models/{id})"
            data-testid="button-toggle-ignore-models"
          >
            <EyeOff className="w-4 h-4 mr-2" />
            Ignore /models
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => refetch()}
            disabled={isFetching}
            data-testid="button-refresh-logs"
          >
            <RefreshCw className={cn('w-4 h-4 mr-2', isFetching && 'animate-spin')} />
            Refresh
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => exportMutation.mutate()}
            disabled={exportMutation.isPending}
            title="Download ALL logs as JSON (not affected by filters)"
            data-testid="button-export-logs"
          >
            {exportMutation.isPending ? (
              <Loader2 className="w-4 h-4 mr-2 animate-spin" />
            ) : (
              <Download className="w-4 h-4 mr-2" />
            )}
            Export JSON
          </Button>
          <Button
            variant="destructive"
            size="sm"
            onClick={() => setClearOpen(true)}
            disabled={clearLogsMutation.isPending}
            data-testid="button-clear-logs"
          >
            <Trash2 className="w-4 h-4 mr-2" />
            Clear Logs
          </Button>
        </div>
      </div>

      {/* Retention note */}
      <div className="flex items-start gap-2 rounded-lg border border-border/60 bg-muted/30 px-3.5 py-2.5 text-xs text-muted-foreground">
        <Info className="w-3.5 h-3.5 mt-0.5 shrink-0 text-primary" aria-hidden="true" />
        <p>
          Logs are stored on the proxy and auto-removed after the configured retention window. Use
          Export JSON to archive them before they expire.
        </p>
      </div>

      {isError ? (
        <QueryErrorState
          title="Failed to load inference logs"
          error={error}
          onRetry={() => refetch()}
          isRetrying={isFetching}
        />
      ) : (
        <Card className="border-border/60 shadow-sm overflow-hidden">
          <CardHeader className="pb-3">
            <CardTitle className="text-base font-semibold flex items-center gap-2">
              <Hash className="w-4 h-4 text-primary" /> Request History
            </CardTitle>
            <CardDescription>
              Click any row to inspect the full request and response bodies. Images are redacted as
              <span className="font-mono text-foreground"> &lt;Image&gt;</span>.
            </CardDescription>
          </CardHeader>
          <CardContent className="p-0">
            <div className="w-full overflow-x-auto scrollbar-thin">
              <Table className="w-full min-w-[1300px] whitespace-nowrap">
                <TableHeader className="bg-muted/30">
                  <TableRow className="hover:bg-transparent border-border/60">
                    <TableHead className="font-medium whitespace-nowrap px-4 py-3">Time</TableHead>
                    <TableHead className="font-medium whitespace-nowrap px-4 py-3">Method</TableHead>
                    <TableHead className="font-medium whitespace-nowrap px-4 py-3">Endpoint</TableHead>
                    <TableHead className="font-medium whitespace-nowrap px-4 py-3">Model</TableHead>
                    <TableHead className="font-medium whitespace-nowrap px-4 py-3">Status</TableHead>
                    <TableHead className="font-medium whitespace-nowrap px-4 py-3">Stream</TableHead>
                    <TableHead className="font-medium whitespace-nowrap px-4 py-3">Worker</TableHead>
                    <TableHead
                      className="font-medium whitespace-nowrap px-4 py-3"
                      title="Prompt / completion / total tokens. Estimated from the request and response when the backend does not return a usage object (e.g. streaming without stream_options.include_usage)."
                    >
                      Tokens (P/C/T)
                    </TableHead>
                    <TableHead
                      className="font-medium whitespace-nowrap px-4 py-3"
                      title="Time to first token measured by the proxy (client request → first streamed token)"
                    >
                      TTFT Proxy (ms)
                    </TableHead>
                    <TableHead
                      className="font-medium whitespace-nowrap px-4 py-3"
                      title="Time to first token measured by the inference worker and reported to the proxy"
                    >
                      TTFT Client (ms)
                    </TableHead>
                    <TableHead className="font-medium whitespace-nowrap px-4 py-3">Duration (ms)</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {isLoading ? (
                    Array.from({ length: Math.min(pageSize, 10) }).map((_, i) => (
                      <TableRow key={i} className="border-border/60">
                        {Array.from({ length: 11 }).map((__, j) => (
                          <TableCell key={j} className="px-4 py-3">
                            <Skeleton className="h-5 w-20" />
                          </TableCell>
                        ))}
                      </TableRow>
                    ))
                  ) : logs.length === 0 ? (
                    <TableRow>
                      <TableCell colSpan={11} className="h-32 text-center text-muted-foreground font-mono">
                        <div className="flex flex-col items-center gap-1">
                          <ScrollText className="w-6 h-6 text-muted-foreground/60" />
                          <span>No inference requests logged yet.</span>
                        </div>
                      </TableCell>
                    </TableRow>
                  ) : (
                    logs.map((log) => {
                      const p = log.usage?.prompt_tokens ?? 0;
                      const c = log.usage?.completion_tokens ?? 0;
                      const t = log.usage?.total_tokens ?? p + c;
                      const ok = log.status_code >= 200 && log.status_code < 300;
                      const proxyTtft = ttftDisplay(log.ttft_ms, log.stream, 'proxy');
                      const clientTtft = ttftDisplay(log.client_ttft_ms, log.stream, 'client');
                      return (
                        <TableRow
                          key={log.id}
                          role="button"
                          tabIndex={0}
                          onClick={() => openLog(log)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              openLog(log);
                            }
                          }}
                          aria-label={`View ${log.method} ${log.endpoint} request details`}
                          data-testid={`log-row-${log.id}`}
                          className="border-border/60 cursor-pointer hover:bg-muted/20 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                        >
                          <TableCell className="font-mono text-xs text-muted-foreground whitespace-nowrap px-4 py-3">
                            {new Date(log.timestamp).toLocaleString()}
                          </TableCell>
                          <TableCell className="whitespace-nowrap px-4 py-3">
                            <Badge variant="outline" className="text-xs bg-primary/10 border-primary/20 text-primary font-semibold">
                              {log.method}
                            </Badge>
                          </TableCell>
                          <TableCell className="font-mono text-xs text-foreground whitespace-nowrap px-4 py-3">
                            {log.endpoint}
                          </TableCell>
                          <TableCell className="font-mono text-xs text-foreground whitespace-nowrap px-4 py-3">
                            {log.model || '—'}
                          </TableCell>
                          <TableCell className="whitespace-nowrap px-4 py-3">
                            <Badge
                              variant="outline"
                              className={cn(
                                'font-mono text-xs whitespace-nowrap',
                                ok
                                  ? 'text-green-500 border-green-500/30 bg-green-500/10'
                                  : 'text-red-500 border-red-500/30 bg-red-500/10',
                              )}
                            >
                              {log.status_code}
                            </Badge>
                          </TableCell>
                          <TableCell className="whitespace-nowrap px-4 py-3">
                            <Badge variant="outline" className="font-mono text-xs whitespace-nowrap">
                              {log.stream ? 'stream' : 'batch'}
                            </Badge>
                          </TableCell>
                          <TableCell className="font-mono text-xs text-muted-foreground whitespace-nowrap px-4 py-3">
                            {log.worker_id || '—'}
                          </TableCell>
                          <TableCell
                            className="font-mono text-xs text-foreground whitespace-nowrap px-4 py-3"
                            title={log.usage_estimated
                              ? 'Estimated from the request/response text: no usage object was returned for this request.'
                              : undefined}
                          >
                            {log.usage_estimated && (
                              <span className="text-muted-foreground" aria-label="estimated">≈ </span>
                            )}
                            {p} / {c} / <span className="text-primary font-semibold">{t}</span>
                          </TableCell>
                          <TableCell
                            className="font-mono text-xs whitespace-nowrap px-4 py-3"
                            data-testid={`log-ttft-proxy-${log.id}`}
                          >
                            <span
                              className={proxyTtft.missing ? 'text-muted-foreground' : 'text-foreground'}
                              title={proxyTtft.title}
                            >
                              {proxyTtft.text}
                            </span>
                          </TableCell>
                          <TableCell
                            className="font-mono text-xs whitespace-nowrap px-4 py-3"
                            data-testid={`log-ttft-client-${log.id}`}
                          >
                            <span
                              className={clientTtft.missing ? 'text-muted-foreground' : 'text-foreground'}
                              title={clientTtft.title}
                            >
                              {clientTtft.text}
                            </span>
                          </TableCell>
                          <TableCell className="font-mono text-xs text-muted-foreground whitespace-nowrap px-4 py-3">
                            {log.duration_ms != null ? `${Math.round(log.duration_ms)}` : '—'}
                          </TableCell>
                        </TableRow>
                      );
                    })
                  )}
                </TableBody>
              </Table>
            </div>

            {/* Pagination */}
            {!isLoading && (
              <div
                className="flex flex-wrap items-center justify-between gap-3 border-t border-border/60 px-4 py-3"
                data-testid="logs-pagination"
              >
                <span className="text-xs text-muted-foreground font-mono">
                  Page {page} of {totalPages} · {total} total
                </span>
                <div className="flex items-center gap-3">
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-muted-foreground font-mono">Per page</span>
                    <Select value={String(pageSize)} onValueChange={handlePageSizeChange}>
                      <SelectTrigger
                        className="h-8 w-[80px] bg-background text-xs font-mono"
                        aria-label="Logs per page"
                        data-testid="select-logs-page-size"
                      >
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        {PAGE_SIZE_OPTIONS.map((size) => (
                          <SelectItem key={size} value={String(size)} className="font-mono text-xs">
                            {size}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="flex items-center gap-2">
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => setPage((p) => Math.max(1, p - 1))}
                      disabled={page <= 1 || isFetching}
                      data-testid="button-logs-prev-page"
                    >
                      <ChevronLeft className="w-4 h-4 mr-1.5" />
                      Previous
                    </Button>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                      disabled={page >= totalPages || isFetching}
                      data-testid="button-logs-next-page"
                    >
                      Next
                      <ChevronRight className="w-4 h-4 ml-1.5" />
                    </Button>
                  </div>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Log detail dialog */}
      <Dialog open={!!selectedLog} onOpenChange={() => setSelectedLog(null)}>
        <DialogContent className="w-full max-w-3xl max-h-[88dvh] sm:max-h-[85vh] flex! flex-col! grid-rows-[auto_minmax(0,1fr)] font-mono p-0 overflow-hidden!">
          <DialogHeader className="shrink-0 p-6 pb-3 border-b border-border/40">
            <DialogTitle className="flex items-center gap-2 text-base font-bold">
              <ScrollText className="w-4 h-4 text-primary" />
              Inference Request &amp; Response Details
            </DialogTitle>
            <DialogDescription className="text-xs font-mono text-muted-foreground break-all">
              {selectedLog?.method} {selectedLog?.endpoint} &middot; Status {selectedLog?.status_code} &middot;{' '}
              {selectedLog?.timestamp ? new Date(selectedLog.timestamp).toLocaleString() : ''}
            </DialogDescription>
          </DialogHeader>

          {selectedLog && (() => {
            const p = selectedLog.usage?.prompt_tokens ?? 0;
            const c = selectedLog.usage?.completion_tokens ?? 0;
            const t = selectedLog.usage?.total_tokens ?? p + c;
            const detailTtft = (ms: number | null | undefined, who: 'proxy' | 'client') => {
              const display = ttftDisplay(ms, selectedLog.stream, who);
              return display.missing ? display.text : `${display.text} ms`;
            };

            return (
              <div className="flex-1 min-h-0 flex flex-col gap-3 sm:gap-4 p-4 pt-3 sm:p-6 sm:pt-4">
                  {/* Token Summary */}
                  <div className="grid grid-cols-3 gap-2 w-full shrink-0 bg-muted/40 p-3 rounded-md border border-border/60 text-center shadow-sm">
                    <div className="min-w-0">
                      <span className="text-[10px] uppercase text-muted-foreground block font-sans truncate">Input Tokens</span>
                      <span className="font-bold text-sm md:text-base text-foreground block truncate">{selectedLog.usage_estimated ? '≈ ' : ''}{p}</span>
                    </div>
                    <div className="min-w-0">
                      <span className="text-[10px] uppercase text-muted-foreground block font-sans truncate">Output Tokens</span>
                      <span className="font-bold text-sm md:text-base text-foreground block truncate">{selectedLog.usage_estimated ? '≈ ' : ''}{c}</span>
                    </div>
                    <div className="min-w-0">
                      <span className="text-[10px] uppercase text-muted-foreground block font-sans truncate">Total Tokens</span>
                      <span className="font-bold text-sm md:text-base text-primary block truncate">{selectedLog.usage_estimated ? '≈ ' : ''}{t}</span>
                    </div>
                  </div>
                  {selectedLog.usage_estimated && (
                    <p className="-mt-1 shrink-0 text-[10px] font-sans text-muted-foreground">
                      ≈ Estimated from the request and response text — no usage object was returned for this
                      request
                      {selectedLog.stream
                        ? ' (a stream only carries usage when stream_options.include_usage is requested)'
                        : ''}
                      .
                    </p>
                  )}

                  {/* Metadata — Method/Endpoint/Status live in the header
                      subtitle, so this stays compact on narrow screens. */}
                  <div className="grid grid-cols-2 gap-1.5 md:gap-2 text-[11px] md:text-xs p-2.5 md:p-3 shrink-0 bg-card border border-border/60 rounded-md w-full min-w-0 shadow-sm">
                    <div className="min-w-0"><span className="text-muted-foreground font-sans">Model:</span> <span className="font-semibold text-foreground break-all">{selectedLog.model || 'N/A'}</span></div>
                    <div className="min-w-0"><span className="text-muted-foreground font-sans">Worker:</span> <span className="font-semibold text-foreground font-mono break-all">{selectedLog.worker_id || 'N/A'}</span></div>
                    <div className="min-w-0"><span className="text-muted-foreground font-sans">Streaming:</span> <span className="font-semibold text-foreground font-mono">{String(selectedLog.stream)}</span></div>
                    <div className="min-w-0"><span className="text-muted-foreground font-sans">Duration:</span> <span className="font-semibold text-foreground font-mono">{selectedLog.duration_ms != null ? `${Math.round(selectedLog.duration_ms)} ms` : 'N/A'}</span></div>
                    <div className="min-w-0"><span className="text-muted-foreground font-sans">TTFT (Proxy):</span> <span className="font-semibold text-foreground font-mono" data-testid="detail-ttft-proxy">{detailTtft(selectedLog.ttft_ms, 'proxy')}</span></div>
                    <div className="min-w-0"><span className="text-muted-foreground font-sans">TTFT (Client):</span> <span className="font-semibold text-foreground font-mono" data-testid="detail-ttft-client">{detailTtft(selectedLog.client_ttft_ms, 'client')}</span></div>
                    <div className="min-w-0 col-span-2"><span className="text-muted-foreground font-sans">Log ID:</span> <span className="font-semibold text-foreground font-mono break-all">{selectedLog.id}</span></div>
                  </div>

                  {/* Payload tabs: Chat (whole conversation as markdown bubbles) first,
                      then the raw Request/Response JSON. The active view fills
                      the remaining dialog height and is the single scroll
                      region, so there is no nested scroll trap. */}
                  <Tabs
                    value={payloadTab}
                    onValueChange={(v) => setPayloadTab(v as 'chat' | 'response' | 'request')}
                    className="flex-1 min-h-0 flex flex-col"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 sm:gap-3 shrink-0">
                      <TabsList>
                        <TabsTrigger value="chat" data-testid="tab-log-chat">
                          Chat
                        </TabsTrigger>
                        <TabsTrigger value="response" data-testid="tab-log-response">
                          Response
                        </TabsTrigger>
                        <TabsTrigger value="request" data-testid="tab-log-request">
                          Request
                        </TabsTrigger>
                      </TabsList>
                      {payloadTab !== 'chat' && (
                      <Button
                        variant="ghost"
                        size="sm"
                        className="h-7 px-2 text-xs font-sans text-muted-foreground hover:text-foreground flex items-center gap-1.5"
                        onClick={() =>
                          handleCopyJson(
                            payloadTab === 'response' ? selectedLog.response : selectedLog.request,
                            payloadTab,
                          )
                        }
                        data-testid="button-copy-log-payload"
                      >
                        {(payloadTab === 'response' ? copiedResponse : copiedRequest) ? (
                          <Check className="w-3.5 h-3.5 text-green-500" />
                        ) : (
                          <Copy className="w-3.5 h-3.5" />
                        )}
                        <span>
                          {(payloadTab === 'response' ? copiedResponse : copiedRequest)
                            ? 'Copied!'
                            : 'Copy JSON'}
                        </span>
                      </Button>
                      )}
                    </div>
                    <TabsContent value="chat" className="flex-1 min-h-0 flex flex-col">
                      <ChatView entry={selectedLog} />
                    </TabsContent>
                    <TabsContent value="response" className="flex-1 min-h-0 flex flex-col">
                      <JsonViewer data={selectedLog.response} fill />
                    </TabsContent>
                    <TabsContent value="request" className="flex-1 min-h-0 flex flex-col">
                      <JsonViewer data={selectedLog.request} fill />
                    </TabsContent>
                  </Tabs>
                </div>
            );
          })()}
        </DialogContent>
      </Dialog>

      <ConfirmDialog
        open={clearOpen}
        onOpenChange={setClearOpen}
        title="Clear all inference logs?"
        description="This permanently removes every stored request and response log from the proxy. Export the logs first if you need to keep a copy."
        confirmLabel="Clear logs"
        loading={clearLogsMutation.isPending}
        confirmTestId="button-confirm-clear-logs"
        onConfirm={() => {
          clearLogsMutation.mutate(undefined, { onSettled: () => setClearOpen(false) });
        }}
      />
    </div>
  );
}