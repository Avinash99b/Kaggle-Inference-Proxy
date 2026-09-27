import { useState, useEffect, useMemo } from 'react';
import { useCreateDeployment, useListAccounts } from '@workspace/api-client-react';
import type { Deployment } from '@workspace/api-client-react';
import { useQueryInvalidation } from '@/hooks/useQueryInvalidation';
import { useToast } from '@/hooks/use-toast';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Button } from '@/components/ui/button';
import { Label } from '@/components/ui/label';
import {
  LlamaConfigFields,
  DEFAULT_LLAMA_CONFIG,
  buildConfigFromState,
  parseGpuConfig,
} from '@/components/LlamaConfigFields';
import { Loader2, AlertCircle, RotateCcw, Eye } from 'lucide-react';
import { cn } from '@/lib/utils';

// ---------------------------------------------------------------------------
// RedeployModal
// ---------------------------------------------------------------------------
//
// Redeploys an existing deployment's model configuration (same repo / file /
// name / reserved hours) onto a different Kaggle account. The user picks the
// target account; the model config itself is carried over as-is.

interface RedeployModalProps {
  isOpen: boolean;
  onClose: () => void;
  deployment: Deployment | null;
}

export function RedeployModal({ isOpen, onClose, deployment }: RedeployModalProps) {
  const { data: accountsData } = useListAccounts();
  const createDeployment = useCreateDeployment();
  const { invalidateAll } = useQueryInvalidation();
  const { toast } = useToast();

  const [selectedAccountId, setSelectedAccountId] = useState('');
  const [llamaConfig, setLlamaConfig] = useState(DEFAULT_LLAMA_CONFIG);

  // Reset the picker whenever the modal opens for a (possibly different)
  // deployment.
  useEffect(() => {
    if (isOpen) setSelectedAccountId('');
  }, [isOpen, deployment?.deployment_id]);

  // Load the deployment's saved llama.cpp config (if any) into the form.
  useEffect(() => {
    if (isOpen && deployment) {
      setLlamaConfig(parseGpuConfig(deployment.config));
    }
  }, [isOpen, deployment]);

  const accounts = useMemo(() => {
    const list = accountsData?.accounts ?? [];
    return [...list].sort((a, b) => b.gpu_quota_remaining_seconds - a.gpu_quota_remaining_seconds);
  }, [accountsData]);

  const selectedAccount = accounts.find((a) => a.account_id === selectedAccountId) ?? null;

  const hours = useMemo(() => {
    if (!deployment?.quota_reserved_seconds) return 1;
    return Math.max(0.1, deployment.quota_reserved_seconds / 3600);
  }, [deployment]);

  const requestedSeconds = hours * 3600;
  const isOverQuota = selectedAccount ? requestedSeconds > selectedAccount.gpu_quota_remaining_seconds : false;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!deployment || !selectedAccountId) return;

    const isModel = !deployment.workload_type || deployment.workload_type === 'model';

    createDeployment.mutate(
      {
        data: {
          account_id: selectedAccountId,
          workload_type: deployment.workload_type || 'model',
          workload_spec: deployment.workload_spec || undefined,
          model_repo: deployment.model_repo || undefined,
          model_file: deployment.model_file || undefined,
          mmproj_file: deployment.mmproj_file || undefined,
          model_name: deployment.model_name || undefined,
          estimated_quota_hours: hours,
          config: isModel ? buildConfigFromState(llamaConfig) : (deployment.config || undefined),
          keep_alive: deployment.keep_alive || undefined,
          is_persistent: deployment.is_persistent || undefined,
          rotation_strategy: (deployment.rotation_strategy as any) || undefined,
        },
      },
      {
        onSuccess: (data) => {
          toast({
            title: 'Deployment redeployed',
            description: data.notebook_url
              ? `Notebook: ${data.notebook_url}`
              : 'Setting up worker…',
          });
          invalidateAll();
          onClose();
        },
        onError: (error) => {
          toast({
            variant: 'destructive',
            title: 'Failed to redeploy model',
            description: error.message || 'Unknown error occurred',
          });
        },
      },
    );
  };

  return (
    <Dialog open={isOpen} onOpenChange={(open) => !open && onClose()}>
<DialogContent
        className="sm:max-w-[480px] border-border bg-card shadow-xl shadow-black/20 scrollbar-hide"
        data-testid="modal-redeploy"
      >
        <DialogHeader>
          <DialogTitle className="text-foreground">Redeploy Model</DialogTitle>
          <DialogDescription>
            Deploy this model configuration on another Kaggle account.
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit} className="space-y-4 pt-4">
          {/* Model config summary (read-only) */}
          <div className="rounded-md bg-background/50 border border-border/50 p-3 space-y-1.5">
            <div className="flex justify-between items-center text-xs">
              <span className="text-muted-foreground">Model / Name</span>
              <span className="font-mono text-foreground font-medium truncate max-w-[260px]" title={deployment?.model_name || ''}>
                {deployment?.model_name || 'Workload'}
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-muted-foreground">Repo / Type</span>
              <span className="font-mono text-foreground font-medium truncate max-w-[260px]" title={deployment?.model_repo || ''}>
                {deployment?.model_repo || deployment?.workload_type || 'workload'}
              </span>
            </div>
            <div className="flex justify-between items-center text-xs">
              <span className="text-muted-foreground">File</span>
              <span className="font-mono text-foreground font-medium truncate max-w-[260px]" title={deployment?.model_file || ''}>
                {deployment?.model_file || '-'}
              </span>
            </div>
            {deployment?.mmproj_file && (
              <div className="flex justify-between items-center text-xs">
                <span className="text-muted-foreground flex items-center gap-1">
                  <Eye className="w-3.5 h-3.5 text-primary" />
                  Vision Projector
                </span>
                <span className="font-mono text-primary font-medium truncate max-w-[260px]" title={deployment?.mmproj_file}>
                  {deployment?.mmproj_file}
                </span>
              </div>
            )}
            <div className="flex justify-between items-center text-xs">
              <span className="text-muted-foreground">Reserved</span>
              <span className="font-mono text-foreground font-medium">
                {hours.toFixed(1)}h
              </span>
            </div>
          </div>

          {/* llama.cpp / GPU settings */}
          <LlamaConfigFields value={llamaConfig} onChange={setLlamaConfig} />

          {/* Target account picker */}
          <div className="space-y-1.5">
            <Label className="text-foreground text-sm">Target Account</Label>
            <Select value={selectedAccountId} onValueChange={setSelectedAccountId}>
              <SelectTrigger
                className="bg-background border-border font-mono text-sm"
                data-testid="select-redeploy-account"
              >
                <SelectValue placeholder="Select an account" />
              </SelectTrigger>
              <SelectContent>
                {accounts.length === 0 ? (
                  <div className="px-2 py-1.5 text-sm text-muted-foreground">No accounts available</div>
                ) : (
                  accounts.map((account) => {
                    const busy = account.has_deployment;
                    const disabled = busy;
                    const remainingH = (account.gpu_quota_remaining_seconds / 3600).toFixed(1);
                    return (
                      <SelectItem
                        key={account.account_id}
                        value={account.account_id}
                        disabled={disabled}
                        className="font-mono text-sm"
                      >
                        {account.username}
                        {` · ${remainingH}h left`}
                        {busy ? ' · busy' : ''}
                      </SelectItem>
                    );
                  })
                )}
              </SelectContent>
            </Select>

            {selectedAccount && (
              <div className="flex items-center justify-between text-xs text-muted-foreground font-mono px-1">
                <span>
                  {selectedAccount.username} — {selectedAccount.account_id}
                </span>
                <span className={cn(isOverQuota && 'text-destructive')}>
                  {(selectedAccount.gpu_quota_remaining_seconds / 3600).toFixed(1)}h remaining
                </span>
              </div>
            )}

            {isOverQuota && (
              <p className="text-sm text-destructive flex items-center gap-1.5 mt-1 animate-in fade-in">
                <AlertCircle className="w-4 h-4 shrink-0" />
                Exceeds the selected account's remaining quota
              </p>
            )}
          </div>

          {/* Actions */}
          <div className="flex justify-end gap-2 pt-2">
            <Button type="button" variant="outline" onClick={onClose} data-testid="button-redeploy-cancel">
              Cancel
            </Button>
            <Button
              type="submit"
              disabled={!selectedAccountId || createDeployment.isPending}
              data-testid="button-submit-redeploy"
            >
              {createDeployment.isPending ? (
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              ) : (
                <RotateCcw className="w-4 h-4 mr-2" />
              )}
              Redeploy
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}