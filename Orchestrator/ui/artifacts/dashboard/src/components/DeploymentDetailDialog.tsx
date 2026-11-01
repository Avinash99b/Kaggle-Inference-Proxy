import { useState } from 'react';
import { useGetDeployment, getGetDeploymentQueryKey } from '@workspace/api-client-react';
import type { Deployment } from '@workspace/api-client-react';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { useToast } from '@/hooks/use-toast';
import { downloadDeploymentNotebook } from '@/lib/notebookDownload';
import { StatusBadge } from '@/components/StatusBadge';
import { QueryErrorState } from '@/components/QueryErrorState';
import { cn } from '@/lib/utils';
import { formatDistanceToNow } from 'date-fns';
import {
  Loader2,
  Download,
  ExternalLink,
  Copy,
  Globe,
  Lock,
  Cpu,
  Activity,
  Repeat,
  AlertCircle,
} from 'lucide-react';

export interface DeploymentDetailDialogProps {
  deploymentId: string | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 py-1.5">
      <span className="text-xs text-muted-foreground shrink-0">{label}</span>
      <span className="text-xs font-mono text-foreground text-right break-all min-w-0">
        {children}
      </span>
    </div>
  );
}

function DetailChip({
  active,
  icon,
  labelOn,
  labelOff,
}: {
  active: boolean;
  icon: React.ReactNode;
  labelOn: string;
  labelOff: string;
}) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium border',
        active
          ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/25'
          : 'bg-amber-500/10 text-amber-400 border-amber-500/25',
      )}
    >
      {icon}
      {active ? labelOn : labelOff}
    </span>
  );
}

/**
 * Read-only detail view for a single deployment. Fetches the full record lazily
 * (only while open) so the list endpoint can stay lightweight, and always offers
 * a native notebook download that works even when the record is missing fields.
 */
export function DeploymentDetailDialog({
  deploymentId,
  open,
  onOpenChange,
}: DeploymentDetailDialogProps) {
  const { toast } = useToast();
  const [isDownloading, setIsDownloading] = useState(false);
  const [copied, setCopied] = useState(false);

  const { data: deployment, isLoading, isError, error, refetch, isFetching } =
    useGetDeployment(deploymentId ?? '', {
      query: {
        enabled: open && Boolean(deploymentId),
        queryKey: getGetDeploymentQueryKey(deploymentId ?? ''),
      },
    });

  const handleCopyId = async () => {
    if (!deploymentId) return;
    try {
      await navigator.clipboard.writeText(deploymentId);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      toast({ variant: 'destructive', title: 'Could not copy deployment id' });
    }
  };

  const handleDownload = async () => {
    if (!deploymentId) return;
    setIsDownloading(true);
    try {
      await downloadDeploymentNotebook({
        deployment_id: deploymentId,
        model_name: deployment?.model_name ?? null,
      });
      toast({ title: 'Notebook downloaded', description: 'The generated .ipynb was saved.' });
    } catch (err) {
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
      setIsDownloading(false);
    }
  };

  const dep = deployment as Deployment | undefined;
  const notebookStatus: string = dep?.notebook_status ?? dep?.status ?? 'unknown';
  const workloadType = dep?.workload_type ?? 'model';

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        className="sm:max-w-[560px] max-h-[90vh] overflow-y-auto border-border bg-card shadow-xl shadow-black/20"
        data-testid="dialog-deployment-detail"
      >
        <DialogHeader>
          <DialogTitle className="text-foreground flex items-center gap-2">
            {dep?.model_name || 'Deployment detail'}
          </DialogTitle>
          <DialogDescription className="flex items-center gap-2 flex-wrap">
            {dep ? (
              <>
                <StatusBadge status={notebookStatus} />
                <span className="text-[10px] font-mono uppercase tracking-wide text-muted-foreground">
                  {workloadType}
                </span>
              </>
            ) : (
              'Loading deployment details…'
            )}
          </DialogDescription>
        </DialogHeader>

        {isError ? (
          <QueryErrorState
            compact
            title="Failed to load deployment"
            error={error}
            onRetry={() => refetch()}
            isRetrying={isFetching}
          />
        ) : isLoading ? (
          <div className="flex items-center justify-center gap-2 py-12 text-xs text-muted-foreground">
            <Loader2 className="w-4 h-4 animate-spin" />
            Loading deployment…
          </div>
        ) : !dep ? (
          <div className="py-10 text-center text-xs text-muted-foreground">
            This deployment could not be found. It may have been deleted.
          </div>
        ) : (
          <div className="space-y-4 pt-1">
            <div className="rounded-lg border border-border/60 bg-background/50 p-3 divide-y divide-border/40">
              <Row label="Deployment ID">
                <span className="inline-flex items-center gap-1.5">
                  {dep.deployment_id}
                  <button
                    type="button"
                    onClick={handleCopyId}
                    className="text-muted-foreground hover:text-foreground transition-colors"
                    aria-label="Copy deployment id"
                  >
                    <Copy className="w-3 h-3" />
                  </button>
                  {copied && <span className="text-[10px] text-emerald-400">copied</span>}
                </span>
              </Row>
              <Row label="Account">{dep.account_id}</Row>
              <Row label="Type">{workloadType}</Row>
              {dep.model_repo && <Row label="Repo">{dep.model_repo}</Row>}
              {dep.model_file && <Row label="File">{dep.model_file}</Row>}
              {dep.mmproj_file && <Row label="Projector">{dep.mmproj_file}</Row>}
              <Row label="Created">
                {formatDistanceToNow(new Date(dep.created_at * 1000), { addSuffix: true })}
              </Row>
              {dep.started_at != null && (
                <Row label="Started">
                  {formatDistanceToNow(new Date(dep.started_at * 1000), { addSuffix: true })}
                </Row>
              )}
              {dep.rotation_status && <Row label="Rotation">{dep.rotation_status}</Row>}
            </div>

            {dep.recovered_from_kaggle && (
              <div
                className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-400"
                data-testid="notice-recovered-from-kaggle"
              >
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>
                  <span className="font-semibold">Recovered from Kaggle.</span>{' '}
                  This record was reconstructed from the live notebook because its
                  local state was lost, so its workload spec (repo/file/source) is
                  unavailable. It cannot be restarted in place — redeploy it with a
                  full specification instead.
                </span>
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2">
              <DetailChip
                active={dep.is_public !== false}
                icon={
                  dep.is_public !== false ? (
                    <Globe className="w-3 h-3" />
                  ) : (
                    <Lock className="w-3 h-3" />
                  )
                }
                labelOn="Public notebook"
                labelOff="Private notebook"
              />
              <DetailChip
                active={dep.enable_gpu !== false}
                icon={<Cpu className="w-3 h-3" />}
                labelOn="GPU"
                labelOff="CPU only"
              />
              <DetailChip
                active={!!dep.is_persistent}
                icon={<Repeat className="w-3 h-3" />}
                labelOn="Persistent"
                labelOff="Single session"
              />
              <DetailChip
                active={!!dep.keep_alive}
                icon={<Activity className="w-3 h-3" />}
                labelOn="Keep alive"
                labelOff="Exits on finish"
              />
            </div>

            {dep.notebook_url && (
              <div className="space-y-1">
                <span className="text-xs text-muted-foreground">Kaggle Notebook</span>
                <a
                  href={dep.notebook_url}
                  target="_blank"
                  rel="noreferrer"
                  className="flex items-center gap-1.5 text-xs text-primary hover:underline font-mono break-all"
                  data-testid="link-deployment-notebook"
                >
                  <ExternalLink className="w-3 h-3 shrink-0" />
                  {dep.notebook_url}
                </a>
              </div>
            )}

            {dep.error_message && (
              <div className="bg-destructive/10 rounded-sm border border-destructive/30">
                <div className="px-2 pt-2 text-[10px] font-semibold uppercase tracking-wide text-destructive-text">
                  Error
                </div>
                <pre className="max-h-40 overflow-y-auto px-2 pb-2 text-destructive-text text-xs font-mono whitespace-pre-wrap break-all">
                  {dep.error_message}
                </pre>
              </div>
            )}

            <div className="flex justify-end gap-2 pt-1">
              {dep.notebook_url && (
                <Button variant="outline" size="sm" asChild className="border-border/60">
                  <a href={dep.notebook_url} target="_blank" rel="noreferrer">
                    <ExternalLink className="w-3.5 h-3.5 mr-1.5" />
                    Open Notebook
                  </a>
                </Button>
              )}
              <Button
                variant="secondary"
                size="sm"
                onClick={handleDownload}
                disabled={isDownloading}
                className="border border-border/60 bg-background hover:bg-muted"
                data-testid="button-download-notebook"
              >
                {isDownloading ? (
                  <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
                ) : (
                  <Download className="w-3.5 h-3.5 mr-1.5" />
                )}
                Download Notebook
              </Button>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}