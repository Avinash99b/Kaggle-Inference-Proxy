import { useEffect, useMemo, useRef, useState } from 'react';
import { useBulkDeploy, useGetOrchestratorSettings } from '@workspace/api-client-react';
import type { BulkDeployInput } from '@workspace/api-client-react';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import { Textarea } from '@/components/ui/textarea';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { useToast } from '@/hooks/use-toast';
import { cn } from '@/lib/utils';
import { Loader2, Layers, AlertCircle, Cpu, Globe } from 'lucide-react';

export interface BulkDeployDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onJobStarted: (jobId: string) => void;
}

type WorkloadType = 'model' | 'script' | 'notebook';

const DEFAULT_SCRIPT = "print('Hello from Kaggle Workload!')\n";

const DEFAULT_STATE = {
  workloadType: 'model' as WorkloadType,
  count: '3',
  // model
  modelRepo: '',
  modelFile: '',
  modelName: '',
  mmprojFile: '',
  // script
  scriptSource: DEFAULT_SCRIPT,
  scriptEntrypoint: 'main.py',
  // notebook
  notebookJson: '',
  // shared
  enableGpu: true,
  isPublic: null as boolean | null,
};

/**
 * Compact dialog that requests the same workload across multiple Kaggle
 * accounts in a single `POST /api/bulk-deployments` call. The backend owns the
 * job; this component only surfaces the accepted `job_id` via `onJobStarted`.
 *
 * Deliberately omits `account_id` (accounts are auto-selected server-side) and
 * `estimated_quota_hours` (never sent for bulk operations).
 */
export function BulkDeployDialog({ open, onOpenChange, onJobStarted }: BulkDeployDialogProps) {
  const { toast } = useToast();
  const bulkDeploy = useBulkDeploy();
  const { data: orchestratorSettings, isError: settingsError } = useGetOrchestratorSettings();
  const [form, setForm] = useState(DEFAULT_STATE);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Resolved runtime default notebook visibility. `null` means settings are not
  // resolved yet (loading, errored, or missing the field) — in that case we must
  // NOT assume public, and the value is omitted from outgoing requests so the
  // backend applies its own runtime default.
  const runtimeDefaultIsPublic = useMemo<boolean | null>(() => {
    if (settingsError) return null;
    const v = (orchestratorSettings as any)?.deployment?.default_deployment_is_public;
    return typeof v === 'boolean' ? v : null;
  }, [orchestratorSettings, settingsError]);
  const settingsResolved = runtimeDefaultIsPublic !== null;

  // Tracks whether the user explicitly toggled Public this dialog session, so
  // late-arriving settings never clobber an explicit choice.
  const isPublicTouchedRef = useRef(false);
  const isInitializedRef = useRef(false);
  // Until the backend default is known, show an unresolved/disabled switch.
  // A settings error keeps it disabled rather than displaying a misleading
  // public choice; omitting is_public lets the backend apply its own default.
  const visibilityPending = !settingsResolved && !isPublicTouchedRef.current;

  // Populate a fresh form once per open session; reset the session refs on
  // close. Visibility is only seeded from settings once they are known.
  useEffect(() => {
    if (!open) {
      isInitializedRef.current = false;
      isPublicTouchedRef.current = false;
      return;
    }
    if (isInitializedRef.current) return;
    isInitializedRef.current = true;
    setForm({
      ...DEFAULT_STATE,
      isPublic: runtimeDefaultIsPublic,
    });
  }, [open, runtimeDefaultIsPublic]);

  // Seed Public from runtime settings that arrive after the dialog has already
  // opened. Applies only while the switch is untouched.
  useEffect(() => {
    if (!open || isPublicTouchedRef.current) return;
    if (runtimeDefaultIsPublic === null) return;
    setForm((prev) =>
      prev.isPublic === runtimeDefaultIsPublic ? prev : { ...prev, isPublic: runtimeDefaultIsPublic },
    );
  }, [open, runtimeDefaultIsPublic]);

  const set = <K extends keyof typeof DEFAULT_STATE>(key: K, value: (typeof DEFAULT_STATE)[K]) => {
    setForm((prev) => ({ ...prev, [key]: value }));
    setErrorMessage(null);
  };

  const reset = () => {
    isPublicTouchedRef.current = false;
    setForm({
      ...DEFAULT_STATE,
      isPublic: runtimeDefaultIsPublic,
    });
    setErrorMessage(null);
  };

  const validate = (): { payload: BulkDeployInput } | { error: string } => {
    const countNum = Number(form.count);
    if (!Number.isInteger(countNum) || countNum < 1 || countNum > 100) {
      return { error: 'Count must be a whole number between 1 and 100.' };
    }

    if (form.workloadType === 'model') {
      if (!form.modelRepo.trim()) return { error: 'HuggingFace repository is required for model deployments.' };
      if (!form.modelFile.trim()) return { error: 'A model file (.gguf) is required for model deployments.' };
    } else if (form.workloadType === 'script') {
      if (!form.scriptSource.trim()) return { error: 'Script source cannot be empty.' };
    } else {
      if (!form.notebookJson.trim()) return { error: 'Notebook JSON is required.' };
      let parsed: unknown;
      try {
        parsed = JSON.parse(form.notebookJson);
      } catch {
        return { error: 'Notebook JSON is not valid JSON.' };
      }
      if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
        return { error: 'Notebook JSON must be a JSON object.' };
      }
      if (!Array.isArray((parsed as { cells?: unknown }).cells)) {
        return { error: 'Notebook JSON must contain a "cells" array.' };
      }
    }

    const payload: BulkDeployInput = {
      count: countNum,
      workload_type: form.workloadType,
      enable_gpu: form.enableGpu,
    };

    // Only send an explicit visibility when the user toggled it, or when the
    // runtime default is known. If settings have not resolved and the user
    // never touched the switch, omit `is_public` entirely so the backend applies
    // its own (possibly private) default rather than us forcing public.
    if (isPublicTouchedRef.current || settingsResolved) {
      payload.is_public = form.isPublic ?? false;
    }

    if (form.workloadType === 'model') {
      payload.model_repo = form.modelRepo.trim();
      payload.model_file = form.modelFile.trim();
      if (form.modelName.trim()) payload.model_name = form.modelName.trim();
      if (form.mmprojFile.trim()) payload.mmproj_file = form.mmprojFile.trim();
    } else if (form.workloadType === 'script') {
      payload.workload_spec = {
        script_source: form.scriptSource,
        entrypoint: form.scriptEntrypoint.trim() || 'main.py',
      };
    } else {
      payload.workload_spec = {
        notebook_json: JSON.parse(form.notebookJson),
      };
    }

    return { payload };
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const result = validate();
    if ('error' in result) {
      setErrorMessage(result.error);
      toast({ variant: 'destructive', title: 'Cannot start bulk deploy', description: result.error });
      return;
    }

    bulkDeploy.mutate(
      { data: result.payload },
      {
        onSuccess: (job) => {
          toast({
            title: 'Bulk deployment accepted',
            description: `${result.payload.count} ${form.workloadType} deployment(s) queued (job ${job.job_id}).`,
          });
          onJobStarted(job.job_id);
          reset();
          onOpenChange(false);
        },
        onError: (err) => {
          const message = (err as Error)?.message || 'The bulk deployment request failed.';
          setErrorMessage(message);
          toast({ variant: 'destructive', title: 'Bulk deploy failed', description: message });
        },
      },
    );
  };

  const isSubmitting = bulkDeploy.isPending;

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!next) setErrorMessage(null);
        onOpenChange(next);
      }}
    >
      <DialogContent
        className="sm:max-w-[520px] max-h-[90vh] overflow-y-auto border-border bg-card shadow-xl shadow-black/20"
        data-testid="dialog-bulk-deploy"
      >
        <DialogHeader>
          <DialogTitle className="text-foreground flex items-center gap-2">
            <Layers className="w-5 h-5 text-primary" />
            Bulk Deploy Workload
          </DialogTitle>
          <DialogDescription>
            Deploy the same workload across multiple available Kaggle accounts in one request.
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit} className="space-y-4 pt-1">
          <div className="grid grid-cols-3 gap-2.5">
            <div className="col-span-2 space-y-1.5">
              <Label htmlFor="bulk-workload-type" className="text-foreground text-xs">Deployment Type</Label>
              <Select
                value={form.workloadType}
                onValueChange={(v) => set('workloadType', v as WorkloadType)}
              >
                <SelectTrigger
                  id="bulk-workload-type"
                  className="w-full h-9 border-border bg-background text-xs"
                  data-testid="select-bulk-workload-type"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="model" className="text-xs">Model</SelectItem>
                  <SelectItem value="script" className="text-xs">Python Script</SelectItem>
                  <SelectItem value="notebook" className="text-xs">Notebook</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="bulk-count" className="text-foreground text-xs">Count</Label>
              <Input
                id="bulk-count"
                type="number"
                min={1}
                max={100}
                step={1}
                value={form.count}
                onChange={(e) => set('count', e.target.value)}
                className="h-9 bg-background font-mono text-xs border-border"
                data-testid="input-bulk-count"
              />
            </div>
          </div>

          {form.workloadType === 'model' && (
            <div className="space-y-3">
              <div className="space-y-1.5">
                <Label htmlFor="bulk-model-repo" className="text-foreground text-xs">HuggingFace Repository</Label>
                <Input
                  id="bulk-model-repo"
                  placeholder="e.g. Qwen/Qwen3-8B-GGUF"
                  value={form.modelRepo}
                  onChange={(e) => set('modelRepo', e.target.value)}
                  className="bg-background font-mono text-xs border-border"
                  data-testid="input-bulk-model-repo"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="bulk-model-file" className="text-foreground text-xs">Model File (.gguf)</Label>
                <Input
                  id="bulk-model-file"
                  placeholder="e.g. model-Q4_K_M.gguf"
                  value={form.modelFile}
                  onChange={(e) => set('modelFile', e.target.value)}
                  className="bg-background font-mono text-xs border-border"
                  data-testid="input-bulk-model-file"
                />
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1.5">
                  <Label htmlFor="bulk-model-name" className="text-foreground text-xs">Display Name (optional)</Label>
                  <Input
                    id="bulk-model-name"
                    placeholder="My model"
                    value={form.modelName}
                    onChange={(e) => set('modelName', e.target.value)}
                    className="bg-background text-xs border-border"
                    data-testid="input-bulk-model-name"
                  />
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="bulk-mmproj" className="text-foreground text-xs">MMPROJ (optional)</Label>
                  <Input
                    id="bulk-mmproj"
                    placeholder="mmproj-F16.gguf"
                    value={form.mmprojFile}
                    onChange={(e) => set('mmprojFile', e.target.value)}
                    className="bg-background font-mono text-xs border-border"
                    data-testid="input-bulk-mmproj"
                  />
                </div>
              </div>
            </div>
          )}

          {form.workloadType === 'script' && (
            <div className="space-y-3">
              <div className="space-y-1.5">
                <Label htmlFor="bulk-script-source" className="text-foreground text-xs">Python Script Source</Label>
                <Textarea
                  id="bulk-script-source"
                  value={form.scriptSource}
                  onChange={(e) => set('scriptSource', e.target.value)}
                  rows={7}
                  placeholder="# Enter Python script here..."
                  className="min-h-[150px] rounded-md border-border bg-background p-2.5 font-mono text-xs text-foreground focus-visible:ring-ring"
                  data-testid="textarea-bulk-script-source"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="bulk-script-entrypoint" className="text-foreground text-xs">Entrypoint (optional)</Label>
                <Input
                  id="bulk-script-entrypoint"
                  placeholder="main.py"
                  value={form.scriptEntrypoint}
                  onChange={(e) => set('scriptEntrypoint', e.target.value)}
                  className="bg-background font-mono text-xs border-border"
                  data-testid="input-bulk-script-entrypoint"
                />
              </div>
            </div>
          )}

          {form.workloadType === 'notebook' && (
            <div className="space-y-1.5">
              <Label htmlFor="bulk-notebook-json" className="text-foreground text-xs">
                Notebook JSON (must contain a &ldquo;cells&rdquo; array)
              </Label>
              <Textarea
                id="bulk-notebook-json"
                value={form.notebookJson}
                onChange={(e) => set('notebookJson', e.target.value)}
                rows={8}
                placeholder={'{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}'}
                className="min-h-[170px] rounded-md border-border bg-background p-2.5 font-mono text-xs text-foreground focus-visible:ring-ring"
                data-testid="textarea-bulk-notebook-json"
              />
            </div>
          )}

          {/* Shared flags */}
          <div className="p-3 rounded-lg border border-border/70 bg-muted/30 space-y-3">
            <div className="flex items-center justify-between">
              <Label htmlFor="bulk-enable-gpu" className="text-foreground text-xs font-medium flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-primary" />
                Enable GPU
              </Label>
              <Switch
                id="bulk-enable-gpu"
                checked={form.enableGpu}
                onCheckedChange={(v) => set('enableGpu', v)}
                data-testid="switch-bulk-enable-gpu"
              />
            </div>
            <div className="flex items-center justify-between pt-1 border-t border-border/40">
              <Label htmlFor="bulk-is-public" className="text-foreground text-xs font-medium flex items-center gap-1.5">
                <Globe className="w-3.5 h-3.5 text-sky-400" />
                Public Notebook
              </Label>
              <Switch
                id="bulk-is-public"
                 checked={form.isPublic ?? false}
                disabled={visibilityPending}
                onCheckedChange={(v) => {
                  isPublicTouchedRef.current = true;
                  set('isPublic', v);
                }}
                data-testid="switch-bulk-is-public"
              />
            </div>
          </div>

          {errorMessage && (
            <p className="text-xs text-destructive-text flex items-center gap-1.5" role="alert">
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
              {errorMessage}
            </p>
          )}

          <div className="flex justify-end gap-2 pt-1">
            <Button type="button" variant="outline" size="sm" onClick={() => onOpenChange(false)} disabled={isSubmitting}>
              Cancel
            </Button>
            <Button
              type="submit"
              size="sm"
              disabled={isSubmitting}
              className={cn(isSubmitting && 'opacity-80')}
              data-testid="button-submit-bulk-deploy"
            >
              {isSubmitting && <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />}
              Start Bulk Deploy
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
