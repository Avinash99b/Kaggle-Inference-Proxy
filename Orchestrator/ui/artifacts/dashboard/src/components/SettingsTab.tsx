import { useState, useEffect } from 'react';
import { formatDuration } from '@/lib/sessionLimit';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Badge } from '@/components/ui/badge';
import { Textarea } from '@/components/ui/textarea';
import { ConfirmDialog } from './ConfirmDialog';
import { QueryErrorState } from './QueryErrorState';
import { useToast } from '@/hooks/use-toast';
import {
  useGetOrchestratorSettings,
  useUpdateOrchestratorSettings,
  useListOrchestratorSettingsAccounts,
  useDeleteOrchestratorSettingsAccount,
  useGetProxySettings,
  useUpdateProxySettings,
} from '@workspace/api-client-react';
import { useQueryInvalidation } from '@/hooks/useQueryInvalidation';
import { AccountManageModal } from './AccountManageModal';
import {
  Clock,
  ShieldAlert,
  Loader2,
  Server,
  Settings as SettingsIcon,
  Layers,
  Key,
  Database,
  Cpu,
  RefreshCw,
  Plus,
  Trash2,
  Edit2,
  CheckCircle2,
  Network,
  Activity,
  Save,
  Circle,
  ScrollText,
} from 'lucide-react';
import { cn } from '@/lib/utils';

export function SettingsTab() {
  const { toast } = useToast();
  const { invalidateSettings, invalidateAccounts } = useQueryInvalidation();

  // -------------------------------------------------------------------------
  // Queries & Mutations
  // -------------------------------------------------------------------------
  const {
    data: orchData,
    isLoading: isLoadingOrch,
    isError: isOrchError,
    error: orchError,
    refetch: refetchOrch,
  } = useGetOrchestratorSettings();

  const {
    data: accountsData,
    isLoading: isLoadingAccounts,
    isError: isAccountsError,
    error: accountsError,
    refetch: refetchAccounts,
  } = useListOrchestratorSettingsAccounts();

  const {
    data: proxyData,
    isLoading: isLoadingProxy,
    isError: isProxyError,
    error: proxyError,
    refetch: refetchProxy,
  } = useGetProxySettings();

  const updateOrchMutation = useUpdateOrchestratorSettings();
  const updateProxyMutation = useUpdateProxySettings();
  const deleteAccountMutation = useDeleteOrchestratorSettingsAccount();

  // -------------------------------------------------------------------------
  // Orchestrator Form State
  // -------------------------------------------------------------------------
  const [orchDraft, setOrchDraft] = useState<Record<string, any>>({});
  const [hfTokenInput, setHfTokenInput] = useState('');
  const [isSavingOrch, setIsSavingOrch] = useState(false);
  const [orchSaved, setOrchSaved] = useState(false);

  // -------------------------------------------------------------------------
  // Proxy Form State
  // -------------------------------------------------------------------------
  const [proxyDraft, setProxyDraft] = useState<Record<string, any>>({});
  const [clientApiKeysInput, setClientApiKeysInput] = useState('');
  const [corsOriginsInput, setCorsOriginsInput] = useState('');
  const [isSavingProxy, setIsSavingProxy] = useState(false);
  const [proxySaved, setProxySaved] = useState(false);

  // -------------------------------------------------------------------------
  // Account Modal State
  // -------------------------------------------------------------------------
  const [accountModalOpen, setAccountModalOpen] = useState(false);
  const [selectedAccountToEdit, setSelectedAccountToEdit] = useState<any>(null);
  const [accountToDelete, setAccountToDelete] = useState<string | null>(null);

  // Sync Orchestrator draft on data arrival
  useEffect(() => {
    if (orchData) {
      const g = (orchData as any).general || {};
      const d = (orchData as any).deployment || {};
      const q = (orchData as any).quotas || {};
      const s = (orchData as any).scheduler || {};
      const l = (orchData as any).logging || {};
      const auth = (orchData as any).authentication || {};

      setOrchDraft({
        max_deployment_age_hours: g.max_deployment_age_hours ?? 12.0,
        completed_deployment_retention_days: g.completed_deployment_retention_days ?? 10.0,
        machine_shape: d.machine_shape ?? 'NvidiaTeslaT4',
        enable_tpu: d.enable_tpu ?? false,
        deployment_status_check_interval_seconds: d.deployment_status_check_interval_seconds ?? 30,
        deployment_reconcile_interval_seconds: d.deployment_reconcile_interval_seconds ?? 3600,
        max_deployments_per_account: d.max_deployments_per_account ?? 1,
        default_deployment_is_public: d.default_deployment_is_public ?? true,
        llama_server_binary_url: d.llama_server_binary_url ?? '',
        llama_server_binary_sha256: d.llama_server_binary_sha256 ?? '',
        quota_refresh_interval_minutes: q.quota_refresh_interval_minutes ?? 10.0,
        scheduled_auto_kill_enabled: s.scheduled_auto_kill_enabled ?? false,
        scheduled_auto_kill_time: s.scheduled_auto_kill_time ?? '03:00',
        logging_level: l.level ?? 'INFO',
      });
      setHfTokenInput('');
    }
  }, [orchData]);

  // Sync Proxy draft on data arrival
  useEffect(() => {
    if (proxyData) {
      const p = proxyData as any;
      setProxyDraft({
        request_timeout_seconds: p.request_timeout_seconds ?? 300,
        max_queue_size_per_worker: p.max_queue_size_per_worker ?? 100,
        long_poll_timeout_seconds: p.long_poll_timeout_seconds ?? 40,
        job_delivery_ack_timeout_seconds: p.job_delivery_ack_timeout_seconds ?? 15,
        worker_offline_after_seconds: p.worker_offline_after_seconds ?? 90,
        worker_reconnect_grace_seconds: p.worker_reconnect_grace_seconds ?? 30,
        auth_timestamp_skew_seconds: p.auth_timestamp_skew_seconds ?? 300,
        client_disconnect_check_interval_seconds: p.client_disconnect_check_interval_seconds ?? 1.0,
        stream_ping_interval_seconds: p.stream_ping_interval_seconds ?? 1.0,
        stalled_stream_grace_seconds: p.stalled_stream_grace_seconds ?? 15,
        ws_heartbeat_interval: p.websocket?.heartbeat_interval_seconds ?? 20,
        ws_heartbeat_timeout: p.websocket?.heartbeat_timeout_seconds ?? 60,
        max_job_retries: p.retry?.max_job_retries ?? 1,
        routing_least_busy: p.routing?.prefer_least_busy_gpu ?? true,
        routing_rr_fallback: p.routing?.fallback_to_round_robin ?? true,
        routing_affinity_header: p.routing?.affinity_header ?? 'X-Worker-Id',
        logging_level: p.logging?.level ?? 'INFO',
        logging_file: p.logging?.file ?? 'proxy_server.log',
        inference_log_retention_days: p.logging?.inference_log_retention_days ?? 3,
        dashboard_enabled: p.dashboard?.enabled ?? true,
        dashboard_refresh: p.dashboard?.refresh_seconds ?? 5,
        cors_enabled: p.cors?.enabled ?? true,
      });

      if (Array.isArray(p.client_api_keys)) {
        setClientApiKeysInput(p.client_api_keys.join('\n'));
      }
      if (Array.isArray(p.cors?.allow_origins)) {
        setCorsOriginsInput(p.cors.allow_origins.join('\n'));
      }
    }
  }, [proxyData]);

  // Handle saving Orchestrator settings
  const handleSaveOrch = async () => {
    setIsSavingOrch(true);
    try {
      const payload: Record<string, any> = {
        ...orchDraft,
      };
      if (hfTokenInput.trim()) {
        payload.hf_token = hfTokenInput.trim();
      }

      await updateOrchMutation.mutateAsync({
        data: payload,
      });

      setOrchSaved(true);
      invalidateSettings();
      toast({
        title: 'Settings Saved',
        description: 'Orchestrator runtime settings successfully persisted.',
      });
      setTimeout(() => setOrchSaved(false), 2000);
    } catch (err: any) {
      console.error('Save orchestrator settings error:', err);
      toast({
        title: 'Save Failed',
        description: err?.message || 'Could not update orchestrator settings.',
        variant: 'destructive',
      });
    } finally {
      setIsSavingOrch(false);
    }
  };

  // Handle saving Proxy settings
  const handleSaveProxy = async () => {
    setIsSavingProxy(true);
    try {
      const apiKeys = clientApiKeysInput
        .split('\n')
        .map((k) => k.trim())
        .filter(Boolean);
      const corsOrigins = corsOriginsInput
        .split('\n')
        .map((o) => o.trim())
        .filter(Boolean);

      const payload: Record<string, any> = {
        client_api_keys: apiKeys,
        request_timeout_seconds: Number(proxyDraft.request_timeout_seconds),
        max_queue_size_per_worker: Number(proxyDraft.max_queue_size_per_worker),
        long_poll_timeout_seconds: Number(proxyDraft.long_poll_timeout_seconds),
        job_delivery_ack_timeout_seconds: Number(proxyDraft.job_delivery_ack_timeout_seconds),
        worker_offline_after_seconds: Number(proxyDraft.worker_offline_after_seconds),
        worker_reconnect_grace_seconds: Number(proxyDraft.worker_reconnect_grace_seconds),
        auth_timestamp_skew_seconds: Number(proxyDraft.auth_timestamp_skew_seconds),
        client_disconnect_check_interval_seconds: Number(proxyDraft.client_disconnect_check_interval_seconds),
        stream_ping_interval_seconds: Number(proxyDraft.stream_ping_interval_seconds),
        stalled_stream_grace_seconds: Number(proxyDraft.stalled_stream_grace_seconds),
        websocket: {
          heartbeat_interval_seconds: Number(proxyDraft.ws_heartbeat_interval),
          heartbeat_timeout_seconds: Number(proxyDraft.ws_heartbeat_timeout),
        },
        retry: {
          max_job_retries: Number(proxyDraft.max_job_retries),
        },
        routing: {
          prefer_least_busy_gpu: Boolean(proxyDraft.routing_least_busy),
          fallback_to_round_robin: Boolean(proxyDraft.routing_rr_fallback),
          affinity_header: String(proxyDraft.routing_affinity_header || 'X-Worker-Id'),
        },
        logging: {
          level: String(proxyDraft.logging_level || 'INFO'),
          file: String(proxyDraft.logging_file || 'proxy_server.log'),
          inference_log_retention_days: Number(proxyDraft.inference_log_retention_days),
        },
        dashboard: {
          enabled: Boolean(proxyDraft.dashboard_enabled),
          refresh_seconds: Number(proxyDraft.dashboard_refresh),
        },
        cors: {
          enabled: Boolean(proxyDraft.cors_enabled),
          allow_origins: corsOrigins.length ? corsOrigins : ['*'],
        },
      };

      await updateProxyMutation.mutateAsync({
        data: payload,
      });

      setProxySaved(true);
      invalidateSettings();
      toast({
        title: 'Proxy Settings Saved',
        description: 'Proxy runtime settings hot-reloaded and persisted.',
      });
      setTimeout(() => setProxySaved(false), 2000);
    } catch (err: any) {
      console.error('Save proxy settings error:', err);
      toast({
        title: 'Save Failed',
        description: err?.message || 'Could not update proxy settings.',
        variant: 'destructive',
      });
    } finally {
      setIsSavingProxy(false);
    }
  };

  // Delete account handler
  const handleDeleteAccount = (accId: string) => {
    setAccountToDelete(accId);
  };

  const confirmDeleteAccount = async () => {
    const accId = accountToDelete;
    if (!accId) return;
    try {
      await deleteAccountMutation.mutateAsync({ accountId: accId });
      invalidateAccounts();
      toast({
        title: 'Account Removed',
        description: `Account '${accId}' was deleted from Redis.`,
      });
      setAccountToDelete(null);
    } catch (err: any) {
      toast({
        title: 'Delete Failed',
        description: err?.message || 'Could not delete account.',
        variant: 'destructive',
      });
    }
  };

  const accountsList = (accountsData as any)?.accounts || [];
  const orchBootstrap = (orchData as any)?._bootstrap || {};
  const proxyBootstrap = (proxyData as any)?._bootstrap || {};

  return (
    <div className="space-y-8 animate-in fade-in duration-500 max-w-5xl mx-auto pb-12">
      {/* Top Header */}
      <div>
        <h2 className="text-xl font-bold tracking-tight text-foreground flex items-center gap-2">
          <SettingsIcon className="w-5 h-5 text-primary" />
          System Settings & Control Plane
        </h2>
        <p className="text-sm text-muted-foreground">
          Manage runtime configuration, accounts, worker policies, and proxy parameters without modifying static configuration files.
        </p>
      </div>

      {/* Sub-Tabs: Orchestrator Settings vs Proxy Settings */}
      <Tabs defaultValue="orchestrator" className="w-full">
        <TabsList className="grid w-full max-w-md grid-cols-2 bg-card border border-border/60 shadow-sm p-1 mb-6">
          <TabsTrigger
            value="orchestrator"
            className="data-[state=active]:bg-background data-[state=active]:shadow-sm text-sm gap-2"
            data-testid="tab-sub-orchestrator"
          >
            <Server className="w-4 h-4 text-primary" />
            Orchestrator Settings
          </TabsTrigger>
          <TabsTrigger
            value="proxy"
            className="data-[state=active]:bg-background data-[state=active]:shadow-sm text-sm gap-2"
            data-testid="tab-sub-proxy"
          >
            <Network className="w-4 h-4 text-primary" />
            Proxy Settings
          </TabsTrigger>
        </TabsList>

        {/* ----------------------------------------------------------------- */}
        {/* ORCHESTRATOR SETTINGS TAB */}
        {/* ----------------------------------------------------------------- */}
        <TabsContent value="orchestrator" className="space-y-6 focus-visible:outline-none">
          {isOrchError && (
            <QueryErrorState
              title="Failed to load orchestrator settings"
              error={orchError}
              onRetry={() => refetchOrch()}
              isRetrying={isLoadingOrch}
              compact
            />
          )}
          {/* Section 1: Bootstrap & Connection Info */}
          <div className="rounded-xl border border-border/60 bg-card/60 p-4 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Database className={cn('w-5 h-5', orchBootstrap.redis_available ? 'text-green-400' : 'text-amber-400')} />
              <div>
                <p className="text-xs font-semibold text-foreground flex items-center gap-2">
                  Redis Persistence: {orchBootstrap.redis_available ? (
                    <span className="text-green-400 flex items-center gap-1">Connected ✓</span>
                  ) : (
                    <span className="text-amber-400 flex items-center gap-1">In-Memory (Local Cache)</span>
                  )}
                </p>
                <p className="text-[11px] text-muted-foreground font-mono">
                  Port: {orchBootstrap.orchestrator_port || 5000} | Proxy Target: {orchBootstrap.proxy_url || 'http://127.0.0.1:8000'}
                </p>
              </div>
            </div>
            <Badge variant="outline" className="font-mono text-[10px]">
              Minimal Bootstrap Active
            </Badge>
          </div>

          {/* Section 2: Kaggle Accounts Manager (Mandatory Requirement) */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 overflow-hidden">
            <div className="px-5 py-4 border-b border-border/50 flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <div className="bg-primary/10 p-1.5 rounded-md border border-primary/20">
                  <Key className="w-4 h-4 text-primary" />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-foreground">Orchestrator Kaggle Accounts</h3>
                  <p className="text-xs text-muted-foreground">
                    Stored in Redis with runtime caching. Automatically restored on startup without static file editing.
                  </p>
                </div>
              </div>
              <Button
                size="sm"
                className="gap-1.5"
                onClick={() => {
                  setSelectedAccountToEdit(null);
                  setAccountModalOpen(true);
                }}
                data-testid="button-add-account"
              >
                <Plus className="w-3.5 h-3.5" />
                Add Account
              </Button>
            </div>

            <div className="p-5">
              {isAccountsError ? (
                <QueryErrorState
                  title="Failed to load configured accounts"
                  error={accountsError}
                  onRetry={() => refetchAccounts()}
                  isRetrying={isLoadingAccounts}
                  compact
                />
              ) : isLoadingAccounts ? (
                <div className="flex items-center justify-center py-8 text-xs text-muted-foreground gap-2">
                  <Loader2 className="w-4 h-4 animate-spin text-primary" />
                  Loading accounts from Redis...
                </div>
              ) : accountsList.length === 0 ? (
                <div className="text-center py-8 border border-dashed border-border/60 rounded-lg">
                  <p className="text-sm font-medium text-foreground">No Accounts Configured</p>
                  <p className="text-xs text-muted-foreground mt-1 mb-4">
                    Add your first Kaggle account to enable model deployment and GPU quota pooling.
                  </p>
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => {
                      setSelectedAccountToEdit(null);
                      setAccountModalOpen(true);
                    }}
                  >
                    <Plus className="w-3.5 h-3.5 mr-1" />
                    Configure First Account
                  </Button>
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {accountsList.map((acc: any) => (
                    <div
                      key={acc.username}
                      className="rounded-lg border border-border/60 bg-background/50 p-4 flex flex-col justify-between space-y-3 hover:border-primary/40 transition-colors"
                    >
                      <div className="flex items-start justify-between">
                        <div>
                          <div className="flex items-center gap-2 flex-wrap">
                            <span className="font-semibold text-sm font-mono text-foreground">
                              {acc.username}
                            </span>
                            {acc.enabled === false ? (
                              <Badge variant="secondary" className="text-[10px] bg-muted/60 text-muted-foreground">
                                Disabled
                              </Badge>
                            ) : (
                              <Badge variant="outline" className="text-[10px] text-green-400 border-green-500/30">
                                Active
                              </Badge>
                            )}
                            {acc.session_status === 'ok' ? (
                              <Badge
                                variant="outline"
                                className="text-[10px] font-medium bg-green-500/10 text-green-500 border-green-500/30"
                              >
                                <Circle className="w-1.5 h-1.5 mr-1 fill-current text-green-500" />
                                Logged In
                              </Badge>
                            ) : acc.session_status === 'SESSION_EXPIRED' ? (
                              <Badge
                                variant="destructive"
                                className="text-[10px] font-medium"
                              >
                                <Circle className="w-1.5 h-1.5 mr-1 fill-current" />
                                Logged Out
                              </Badge>
                            ) : (
                              <Badge
                                variant="secondary"
                                className="text-[10px] font-medium text-muted-foreground bg-muted/60 border-border/40"
                              >
                                <Circle className="w-1.5 h-1.5 mr-1 fill-current text-muted-foreground" />
                                No Session
                              </Badge>
                            )}
                          </div>
                          <p className="text-xs text-muted-foreground font-mono mt-0.5">
                            Login: {acc.username || '—'}
                          </p>
                        </div>
                        <div className="flex items-center gap-1">
                          <Button
                            size="icon"
                            variant="ghost"
                            className="h-7 w-7 text-muted-foreground hover:text-foreground"
                            onClick={() => {
                              setSelectedAccountToEdit(acc);
                              setAccountModalOpen(true);
                            }}
                            title="Edit Account Token"
                            aria-label={`Edit account ${acc.username}`}
                            data-testid={`button-edit-account-${acc.username}`}
                          >
                            <Edit2 className="w-3.5 h-3.5" />
                          </Button>
                          <Button
                            size="icon"
                            variant="ghost"
                            className="h-7 w-7 text-muted-foreground hover:text-destructive-text"
                            onClick={() => handleDeleteAccount(acc.username)}
                            title="Delete Account"
                            aria-label={`Delete account ${acc.username}`}
                            data-testid={`button-delete-account-${acc.username}`}
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </Button>
                        </div>
                      </div>

                      {/* Credentials masked status */}
                      <div className="grid grid-cols-2 gap-2 text-[11px] font-mono bg-card/60 rounded p-2 border border-border/40">
                        <div>
                          <span className="text-muted-foreground block">Username:</span>
                          <span className="text-foreground">
                            {acc.username}
                          </span>
                        </div>
                        <div>
                          <span className="text-muted-foreground block">API Token:</span>
                          <span className={acc.kaggle_token_configured ? 'text-primary' : 'text-muted-foreground'}>
                            {acc.masked_kaggle_api_token || (acc.kaggle_token_configured ? '••••••••' : 'Not Set')}
                          </span>
                        </div>
                      </div>

                      <div className="flex items-center justify-between text-[10px] text-muted-foreground font-mono pt-1">
                        <span>
                          Session: {acc.session_status === 'ok' ? (
                            <span className="text-green-500 font-medium">Logged In</span>
                          ) : acc.session_status === 'SESSION_EXPIRED' ? (
                            <span className="text-destructive-text font-medium">Logged Out</span>
                          ) : (
                            <span className="text-muted-foreground">No Session</span>
                          )}
                        </span>
                        <span>Remaining: {formatDuration(acc.gpu_quota_remaining_seconds || 0)}</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Section 3: General & Session Limit */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-6">
            <div className="flex items-center gap-2.5 pb-2 border-b border-border/50">
              <Clock className="w-4 h-4 text-primary" />
              <div>
                <h3 className="text-sm font-semibold text-foreground">Session & Lifecycle Policies</h3>
                <p className="text-xs text-muted-foreground">
                  Control the deployment age limit (also used for the dashboard urgency countdown), auto-cleanup intervals, and finished deployment retention.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="space-y-1.5">
                <Label htmlFor="orch-max-age" className="text-xs font-medium text-foreground">Max Deployment Age (Hours)</Label>
                <Input
                  id="orch-max-age"
                  type="number"
                  step="1"
                  min="1"
                  max="72"
                  value={orchDraft.max_deployment_age_hours ?? 12.0}
                  onChange={(e) =>
                    setOrchDraft({ ...orchDraft, max_deployment_age_hours: parseFloat(e.target.value) || 12.0 })
                  }
                  className="bg-background text-sm font-mono"
                />
                <p className="text-[10px] text-muted-foreground">Auto-terminates deployments older than this threshold.</p>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="orch-retention" className="text-xs font-medium text-foreground">Completed Record Retention (Days)</Label>
                <Input
                  id="orch-retention"
                  type="number"
                  step="1"
                  min="1"
                  max="60"
                  value={orchDraft.completed_deployment_retention_days ?? 10.0}
                  onChange={(e) =>
                    setOrchDraft({ ...orchDraft, completed_deployment_retention_days: parseFloat(e.target.value) || 10.0 })
                  }
                  className="bg-background text-sm font-mono"
                />
                <p className="text-[10px] text-muted-foreground">Prunes stopped/failed deployment logs after N days.</p>
              </div>
            </div>
          </div>

          {/* Section 4: Deployment & Kaggle Machine Options */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-6">
            <div className="flex items-center gap-2.5 pb-2 border-b border-border/50">
              <Cpu className="w-4 h-4 text-primary" />
              <div>
                <h3 className="text-sm font-semibold text-foreground">Deployment Defaults & Kaggle Hardware</h3>
                <p className="text-xs text-muted-foreground">
                  Default accelerator and status checking loops used during notebook deployment.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="space-y-1.5">
                <Label htmlFor="orch-machine-shape" className="text-xs font-medium text-foreground">Default Accelerator Shape</Label>
                <Input
                  id="orch-machine-shape"
                  type="text"
                  value={orchDraft.machine_shape ?? 'NvidiaTeslaT4'}
                  onChange={(e) => setOrchDraft({ ...orchDraft, machine_shape: e.target.value })}
                  className="bg-background text-sm font-mono"
                />
                <p className="text-[10px] text-muted-foreground">
                  Kaggle machine shape (e.g. NvidiaTeslaT4, NvidiaTeslaP100, NvidiaTpuVmV38).
                </p>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="orch-status-poll" className="text-xs font-medium text-foreground">Status Poll Interval (Seconds)</Label>
                <Input
                  id="orch-status-poll"
                  type="number"
                  min="5"
                  max="300"
                  value={orchDraft.deployment_status_check_interval_seconds ?? 30}
                  onChange={(e) =>
                    setOrchDraft({
                      ...orchDraft,
                      deployment_status_check_interval_seconds: parseInt(e.target.value, 10) || 30,
                    })
                  }
                  className="bg-background text-sm font-mono"
                />
                <p className="text-[10px] text-muted-foreground">Frequency of Kaggle notebook status queries.</p>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="orch-max-deployments" className="text-xs font-medium text-foreground">Max Deployments Per Account</Label>
                <Input
                  id="orch-max-deployments"
                  type="number"
                  min="1"
                  step="1"
                  value={orchDraft.max_deployments_per_account ?? 1}
                  onChange={(e) => {
                    const parsed = parseInt(e.target.value, 10);
                    setOrchDraft({
                      ...orchDraft,
                      max_deployments_per_account: Number.isNaN(parsed) ? 1 : Math.max(1, parsed),
                    });
                  }}
                  className="bg-background text-sm font-mono"
                  data-testid="input-max-deployments-per-account"
                />
                <p className="text-[10px] text-muted-foreground">
                  Maximum concurrent active deployments permitted per Kaggle account (minimum 1).
                </p>
              </div>
            </div>

            {/* Pinned llama-server binary (native worker download) */}
            <div className="rounded-lg border border-border/60 bg-background/40 p-4 space-y-4">
              <div className="flex items-center gap-2.5">
                <Server className="w-4 h-4 text-primary" />
                <div>
                  <h4 className="text-sm font-semibold text-foreground">llama-server Binary (Pinned Version)</h4>
                  <p className="text-xs text-muted-foreground">
                    Download URL and SHA256 checksum of the native llama-server binary workers fetch at runtime. Pinned in Redis and restored on startup.
                  </p>
                </div>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="orch-llama-server-url" className="text-xs font-medium text-foreground">llama-server Binary URL</Label>
                <Input
                  id="orch-llama-server-url"
                  type="text"
                  value={orchDraft.llama_server_binary_url ?? ''}
                  onChange={(e) =>
                    setOrchDraft({ ...orchDraft, llama_server_binary_url: e.target.value })
                  }
                  placeholder="https://files.example/llama-server-sm75"
                  className="bg-background text-sm font-mono"
                  data-testid="input-llama-server-url"
                />
                <p className="text-[10px] text-muted-foreground">
                  Direct download URL for the pinned llama-server binary embedded into deployed notebooks.
                </p>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="orch-llama-server-sha256" className="text-xs font-medium text-foreground">llama-server SHA256</Label>
                <Input
                  id="orch-llama-server-sha256"
                  type="text"
                  value={orchDraft.llama_server_binary_sha256 ?? ''}
                  onChange={(e) =>
                    setOrchDraft({ ...orchDraft, llama_server_binary_sha256: e.target.value })
                  }
                  placeholder="64-char hex sha256"
                  className="bg-background text-sm font-mono"
                  data-testid="input-llama-server-sha256"
                />
                <p className="text-[10px] text-muted-foreground">
                  Required before deploying a model — deployments are refused until a SHA256 is pinned. Stored in Redis and restored on startup.
                </p>
              </div>

              {!String(orchDraft.llama_server_binary_sha256 ?? '').trim() && (
                <div className="flex items-start gap-2 rounded-md border border-amber-500/30 bg-amber-500/5 px-3 py-2">
                  <ShieldAlert className="w-3.5 h-3.5 text-amber-400 mt-0.5 shrink-0" />
                  <p className="text-[11px] text-amber-300">
                    No llama-server binary pinned — model deployments will be refused until you set a SHA256.
                  </p>
                </div>
              )}
            </div>

            <div className="flex items-center justify-between pt-2 border-t border-border/50">
              <div className="space-y-0.5">
                <Label htmlFor="orch-enable-tpu" className="text-xs font-medium text-foreground">Enable Cloud TPU VM Mode</Label>
                <p className="text-[11px] text-muted-foreground">Request TPU v3-8 accelerator when launching notebooks.</p>
              </div>
              <Switch
                id="orch-enable-tpu"
                checked={Boolean(orchDraft.enable_tpu)}
                onCheckedChange={(checked) => setOrchDraft({ ...orchDraft, enable_tpu: checked })}
              />
            </div>

            <div className="flex items-center justify-between pt-2 border-t border-border/50">
              <div className="space-y-0.5">
                <Label htmlFor="orch-default-public" className="text-xs font-medium text-foreground">Default Deployment Visibility (Public)</Label>
                <p className="text-[11px] text-muted-foreground">Make Kaggle notebooks publicly accessible by default on creation.</p>
              </div>
              <Switch
                id="orch-default-public"
                checked={orchDraft.default_deployment_is_public !== false}
                onCheckedChange={(checked) => setOrchDraft({ ...orchDraft, default_deployment_is_public: checked })}
              />
            </div>
          </div>

          {/* Section 5: Quotas & Refresh Loops */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-4">
            <div className="flex items-center gap-2.5 pb-2 border-b border-border/50">
              <RefreshCw className="w-4 h-4 text-primary" />
              <div>
                <h3 className="text-sm font-semibold text-foreground">Quota & Reconcile Loops</h3>
                <p className="text-xs text-muted-foreground">
                  Intervals for headless quota queries and Kaggle kernel reconciliations.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="space-y-1.5">
                <Label htmlFor="orch-quota-refresh" className="text-xs font-medium text-foreground">Quota Refresh Interval (Minutes)</Label>
                <Input
                  id="orch-quota-refresh"
                  type="number"
                  step="0.5"
                  min="0.5"
                  max="120"
                  value={orchDraft.quota_refresh_interval_minutes ?? 10.0}
                  onChange={(e) =>
                    setOrchDraft({
                      ...orchDraft,
                      quota_refresh_interval_minutes: parseFloat(e.target.value) || 10.0,
                    })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="orch-reconcile" className="text-xs font-medium text-foreground">Kernel Reconcile Interval (Seconds)</Label>
                <Input
                  id="orch-reconcile"
                  type="number"
                  min="30"
                  max="3600"
                  value={orchDraft.deployment_reconcile_interval_seconds ?? 300}
                  onChange={(e) =>
                    setOrchDraft({
                      ...orchDraft,
                      deployment_reconcile_interval_seconds: parseInt(e.target.value, 10) || 300,
                    })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>
            </div>
          </div>

          {/* Section 6: Hugging Face Authentication Token */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-4">
            <div className="flex items-center justify-between pb-2 border-b border-border/50">
              <div className="flex items-center gap-2.5">
                <Key className="w-4 h-4 text-primary" />
                <div>
                  <h3 className="text-sm font-semibold text-foreground">Hugging Face API Token</h3>
                  <p className="text-xs text-muted-foreground">
                    Required for accessing gated models (e.g. Llama-3, Gemma-2). Hot-reloads immediately.
                  </p>
                </div>
              </div>
              {(orchData as any)?.authentication?.hf_token_configured && (
                <Badge variant="outline" className="text-[10px] text-green-400 border-green-500/30">
                  Configured: {(orchData as any)?.authentication?.hf_token_masked}
                </Badge>
              )}
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="orch-hf-token" className="text-xs font-medium text-foreground">Token</Label>
              <Input
                id="orch-hf-token"
                type="password"
                placeholder={
                  (orchData as any)?.authentication?.hf_token_configured
                    ? '•••••••• (Leave blank to keep current token)'
                    : 'hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'
                }
                value={hfTokenInput}
                onChange={(e) => setHfTokenInput(e.target.value)}
                className="bg-background text-sm font-mono"
              />
            </div>
          </div>

          {/* Section 7: Scheduled Auto-Kill */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-4">
            <div className="flex items-center justify-between pb-2 border-b border-border/50">
              <div className="flex items-center gap-2.5">
                <ShieldAlert className="w-4 h-4 text-amber-400" />
                <div>
                  <h3 className="text-sm font-semibold text-foreground">Scheduled Worker Auto-Kill</h3>
                  <p className="text-xs text-muted-foreground">
                    Kolkata Time Zone (Asia/Kolkata, IST UTC+5:30). Automatically terminates unlocked workers daily.
                  </p>
                </div>
              </div>
              <Switch
                id="orch-auto-kill"
                aria-label="Enable scheduled worker auto-kill"
                checked={Boolean(orchDraft.scheduled_auto_kill_enabled)}
                onCheckedChange={(checked) =>
                  setOrchDraft({ ...orchDraft, scheduled_auto_kill_enabled: checked })
                }
              />
            </div>

            <div className="flex items-center justify-between">
              <div className="space-y-0.5">
                <Label htmlFor="orch-auto-kill-time" className="text-xs font-medium text-foreground">Auto-Kill Time (IST / Kolkata)</Label>
                <p className="text-[11px] text-muted-foreground">Daily 24-hour execution time format (HH:MM).</p>
              </div>
              <Input
                id="orch-auto-kill-time"
                type="time"
                value={orchDraft.scheduled_auto_kill_time ?? '03:00'}
                onChange={(e) => setOrchDraft({ ...orchDraft, scheduled_auto_kill_time: e.target.value })}
                disabled={!orchDraft.scheduled_auto_kill_enabled}
                className="w-32 h-8 text-sm font-mono text-center bg-background"
              />
            </div>
          </div>

          {/* Save Orchestrator Actions */}
          <div className="flex items-center justify-end gap-3 pt-4">
            {orchSaved && (
              <span className="text-xs text-green-400 font-mono flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5" /> Saved & Hot-Reloaded!
              </span>
            )}
            <Button
              onClick={handleSaveOrch}
              disabled={isSavingOrch}
              className="gap-1.5 min-w-[140px]"
              data-testid="button-save-orch-settings"
            >
              {isSavingOrch ? <Loader2 className="w-3.5 h-3.5 animate-spin mr-1" /> : <Save className="w-3.5 h-3.5" />}
              Save Orchestrator
            </Button>
          </div>
        </TabsContent>

        {/* ----------------------------------------------------------------- */}
        {/* PROXY SETTINGS TAB */}
        {/* ----------------------------------------------------------------- */}
        <TabsContent value="proxy" className="space-y-6 focus-visible:outline-none">
          {isProxyError && (
            <QueryErrorState
              title="Failed to load proxy settings"
              error={proxyError}
              onRetry={() => refetchProxy()}
              isRetrying={isLoadingProxy}
              compact
            />
          )}
          {/* Proxy Bootstrap Info */}
          <div className="rounded-xl border border-border/60 bg-card/60 p-4 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Network className="w-5 h-5 text-primary" />
              <div>
                <p className="text-xs font-semibold text-foreground">
                  Proxy Server Target: {proxyBootstrap.proxy_url || 'http://127.0.0.1:8000'}
                </p>
                <p className="text-[11px] text-muted-foreground font-mono">
                  Worker Secret: {proxyBootstrap.worker_secret_configured ? 'Configured ✓' : 'Default/Unset'} | Admin Secret: {proxyBootstrap.orchestrator_secret_configured ? 'Configured ✓' : 'Default/Unset'}
                </p>
              </div>
            </div>
            <Badge variant="outline" className="font-mono text-[10px]">
              Proxy Settings Hot-Reloadable
            </Badge>
          </div>

          {/* Proxy Section 1: Client API Keys */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-4">
            <div className="flex items-center gap-2.5 pb-2 border-b border-border/50">
              <Key className="w-4 h-4 text-primary" />
              <div>
                <h3 className="text-sm font-semibold text-foreground">Client API Keys</h3>
                <p className="text-xs text-muted-foreground">
                  Authorized Bearer tokens for external OpenAI-compatible inference clients. One per line.
                </p>
              </div>
            </div>

            <Textarea
              rows={3}
              value={clientApiKeysInput}
              onChange={(e) => setClientApiKeysInput(e.target.value)}
              placeholder="sk-your-api-key-1&#10;sk-your-api-key-2"
              aria-label="Client API keys, one per line"
              className="min-h-[80px] bg-background text-xs font-mono"
              data-testid="textarea-proxy-api-keys"
            />
          </div>

          {/* Proxy Section 2: Queue & Request Timeouts */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-4">
            <div className="flex items-center gap-2.5 pb-2 border-b border-border/50">
              <Layers className="w-4 h-4 text-primary" />
              <div>
                <h3 className="text-sm font-semibold text-foreground">Queue & Timeouts</h3>
                <p className="text-xs text-muted-foreground">
                  Configure queue depth, request limits, long-poll timeouts, and stream watchdog limits.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="space-y-1.5">
                <Label htmlFor="proxy-max-queue" className="text-xs font-medium text-foreground">Max Queue Per Worker</Label>
                <Input
                  id="proxy-max-queue"
                  type="number"
                  value={proxyDraft.max_queue_size_per_worker ?? 100}
                  onChange={(e) =>
                    setProxyDraft({ ...proxyDraft, max_queue_size_per_worker: parseInt(e.target.value, 10) || 100 })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="proxy-request-timeout" className="text-xs font-medium text-foreground">Request Timeout (Seconds)</Label>
                <Input
                  id="proxy-request-timeout"
                  type="number"
                  value={proxyDraft.request_timeout_seconds ?? 300}
                  onChange={(e) =>
                    setProxyDraft({ ...proxyDraft, request_timeout_seconds: parseInt(e.target.value, 10) || 300 })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="proxy-longpoll-timeout" className="text-xs font-medium text-foreground">Long-Poll Timeout (Seconds)</Label>
                <Input
                  id="proxy-longpoll-timeout"
                  type="number"
                  value={proxyDraft.long_poll_timeout_seconds ?? 40}
                  onChange={(e) =>
                    setProxyDraft({ ...proxyDraft, long_poll_timeout_seconds: parseInt(e.target.value, 10) || 40 })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="proxy-ack-timeout" className="text-xs font-medium text-foreground">Job Delivery ACK Timeout (s)</Label>
                <Input
                  id="proxy-ack-timeout"
                  type="number"
                  value={proxyDraft.job_delivery_ack_timeout_seconds ?? 15}
                  onChange={(e) =>
                    setProxyDraft({
                      ...proxyDraft,
                      job_delivery_ack_timeout_seconds: parseInt(e.target.value, 10) || 15,
                    })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="proxy-stalled-stream" className="text-xs font-medium text-foreground">Stalled Stream Watchdog (s)</Label>
                <Input
                  id="proxy-stalled-stream"
                  type="number"
                  value={proxyDraft.stalled_stream_grace_seconds ?? 15}
                  onChange={(e) =>
                    setProxyDraft({
                      ...proxyDraft,
                      stalled_stream_grace_seconds: parseInt(e.target.value, 10) || 15,
                    })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="proxy-max-retries" className="text-xs font-medium text-foreground">Max Job Retries</Label>
                <Input
                  id="proxy-max-retries"
                  type="number"
                  value={proxyDraft.max_job_retries ?? 1}
                  onChange={(e) =>
                    setProxyDraft({ ...proxyDraft, max_job_retries: parseInt(e.target.value, 10) || 1 })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>
            </div>
          </div>

          {/* Proxy Section 3: WebSocket & Worker Heartbeats */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-4">
            <div className="flex items-center gap-2.5 pb-2 border-b border-border/50">
              <Activity className="w-4 h-4 text-primary" />
              <div>
                <h3 className="text-sm font-semibold text-foreground">WebSocket Transport & Heartbeats</h3>
                <p className="text-xs text-muted-foreground">
                  Heartbeat tracking and reconnect grace periods for outbound Kaggle worker connections.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="space-y-1.5">
                <Label htmlFor="proxy-ws-heartbeat-interval" className="text-xs font-medium text-foreground">WS Heartbeat Interval (s)</Label>
                <Input
                  id="proxy-ws-heartbeat-interval"
                  type="number"
                  value={proxyDraft.ws_heartbeat_interval ?? 20}
                  onChange={(e) =>
                    setProxyDraft({ ...proxyDraft, ws_heartbeat_interval: parseInt(e.target.value, 10) || 20 })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="proxy-ws-heartbeat-timeout" className="text-xs font-medium text-foreground">WS Heartbeat Timeout (s)</Label>
                <Input
                  id="proxy-ws-heartbeat-timeout"
                  type="number"
                  value={proxyDraft.ws_heartbeat_timeout ?? 60}
                  onChange={(e) =>
                    setProxyDraft({ ...proxyDraft, ws_heartbeat_timeout: parseInt(e.target.value, 10) || 60 })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="proxy-reconnect-grace" className="text-xs font-medium text-foreground">Worker Reconnect Grace (s)</Label>
                <Input
                  id="proxy-reconnect-grace"
                  type="number"
                  value={proxyDraft.worker_reconnect_grace_seconds ?? 30}
                  onChange={(e) =>
                    setProxyDraft({
                      ...proxyDraft,
                      worker_reconnect_grace_seconds: parseInt(e.target.value, 10) || 30,
                    })
                  }
                  className="bg-background text-sm font-mono"
                />
              </div>
            </div>
          </div>

          {/* Proxy Section 4: CORS Origins */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-4">
            <div className="flex items-center justify-between pb-2 border-b border-border/50">
              <div className="flex items-center gap-2.5">
                <Network className="w-4 h-4 text-primary" />
                <div>
                  <Label id="proxy-cors-label" className="text-sm font-semibold text-foreground">CORS Origins</Label>
                  <p className="text-xs text-muted-foreground">Allowed web origins for direct browser clients.</p>
                </div>
              </div>
              <Switch
                aria-labelledby="proxy-cors-label"
                checked={Boolean(proxyDraft.cors_enabled)}
                onCheckedChange={(checked) => setProxyDraft({ ...proxyDraft, cors_enabled: checked })}
              />
            </div>

            <Textarea
              rows={2}
              value={corsOriginsInput}
              onChange={(e) => setCorsOriginsInput(e.target.value)}
              placeholder="*&#10;https://my-app.example.com"
              disabled={!proxyDraft.cors_enabled}
              aria-label="Allowed CORS origins, one per line"
              className="bg-background text-xs font-mono"
            />
          </div>

          {/* Proxy Section 5: Inference Request Logging */}
          <div className="rounded-xl border border-border/60 bg-card shadow-sm shadow-black/5 p-5 space-y-4">
            <div className="flex items-center gap-2.5 pb-2 border-b border-border/50">
              <ScrollText className="w-4 h-4 text-primary" />
              <div>
                <h3 className="text-sm font-semibold text-foreground">Inference Request Logging</h3>
                <p className="text-xs text-muted-foreground">
                  Retention window for the OpenAI inference request & response history surfaced in the Logs tab.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="space-y-1.5">
                <Label htmlFor="proxy-inference-log-retention" className="text-xs font-medium text-foreground">Inference Log Retention (Days)</Label>
                <Input
                  id="proxy-inference-log-retention"
                  type="number"
                  step="1"
                  min="0"
                  value={proxyDraft.inference_log_retention_days ?? 3}
                  onChange={(e) => {
                    const val = parseFloat(e.target.value);
                    setProxyDraft({
                      ...proxyDraft,
                      inference_log_retention_days: Number.isNaN(val) ? 3 : Math.max(0, val),
                    });
                  }}
                  className="bg-background text-sm font-mono"
                  data-testid="input-inference-log-retention-days"
                />
                <p className="text-[10px] text-muted-foreground">
                  Logs older than this are automatically removed from the proxy (default 3 days). Applies when you save Proxy Settings.
                </p>
              </div>
            </div>
          </div>

          {/* Save Proxy Actions */}
          <div className="flex items-center justify-end gap-3 pt-4">
            {proxySaved && (
              <span className="text-xs text-green-400 font-mono flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5" /> Saved & Hot-Reloaded!
              </span>
            )}
            <Button
              onClick={handleSaveProxy}
              disabled={isSavingProxy}
              className="gap-1.5 min-w-[140px]"
              data-testid="button-save-proxy-settings"
            >
              {isSavingProxy ? <Loader2 className="w-3.5 h-3.5 animate-spin mr-1" /> : <Save className="w-3.5 h-3.5" />}
              Save Proxy Settings
            </Button>
          </div>
        </TabsContent>
      </Tabs>

      {/* Accounts Edit/Add Modal */}
      <AccountManageModal
        open={accountModalOpen}
        onOpenChange={setAccountModalOpen}
        accountToEdit={selectedAccountToEdit}
      />

      <ConfirmDialog
        open={!!accountToDelete}
        onOpenChange={(open) => { if (!open) setAccountToDelete(null); }}
        title="Remove Kaggle account?"
        description={
          <>
            Account <span className="font-mono text-foreground">{accountToDelete}</span> will be
            deleted from Redis along with its stored credentials. Any running deployments on this
            account are unaffected until they stop, but it can no longer be scheduled.
          </>
        }
        confirmLabel="Remove account"
        loading={deleteAccountMutation.isPending}
        onConfirm={confirmDeleteAccount}
      />
    </div>
  );
}
