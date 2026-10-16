import { useEffect, useMemo, useRef, useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { customFetch } from '@workspace/api-client-react';
import type { Deployment } from '@workspace/api-client-react';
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
import { Badge } from '@/components/ui/badge';
import { useToast } from '@/hooks/use-toast';
import { cn } from '@/lib/utils';
import { Loader2, RotateCcw, AlertCircle, FileJson, FileCode, Info } from 'lucide-react';
import { stripOrchestratorManagedCells } from './DeployModal';

/** Per-deployment outcome returned by `POST /api/bulk-redeploy`. */
export interface BulkRedeployResultItem {
  deployment_id: string;
  status: string;
  account_id?: string | null;
  new_deployment_id?: string | null;
  error?: string | null;
}

/** Aggregate response from `POST /api/bulk-redeploy`. */
export interface BulkRedeployResponse {
  requested: number;
  created: number;
  failed: number;
  not_found: number;
  results: BulkRedeployResultItem[];
}

/** Optional per-deployment overrides applied to every redeployed deployment. */
export interface BulkRedeployOverrides {
  notebook_json?: Record<string, unknown>;
  notebook_filename?: string;
  script_source?: string;
  script_entrypoint?: string;
}

export interface BulkRedeployRequest {
  deployment_ids: string[];
  overrides?: BulkRedeployOverrides;
}

export interface BulkRedeployDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Selected deployments resolved from the current list (may be a subset of `deploymentIds`). */
  deployments: Deployment[];
  /** All selected deployment ids, including any that are not in `deployments`. */
  deploymentIds: string[];
  onDone?: (result: BulkRedeployResponse) => void;
}

const TYPE_BADGE_CLASS: Record<string, string> = {
  model: 'bg-primary/10 text-primary border-primary/20',
  script: 'bg-sky-500/10 text-sky-400 border-sky-500/20',
  notebook: 'bg-amber-500/10 text-amber-400 border-amber-500/20',
};

/**
 * Creates a NEW deployment for each selected deployment by calling
 * `POST /api/bulk-redeploy`. Optionally lets the user upload a replacement
 * `.ipynb` (notebook-type) and/or `.py` (script-type) that overrides the source
 * for every redeployed deployment of that type.
 */
export function BulkRedeployDialog({
  open,
  onOpenChange,
  deployments,
  deploymentIds,
  onDone,
}: BulkRedeployDialogProps) {
  const { toast } = useToast();

  // Optional override state. Files are read client-side; only their contents
  // (and the notebook/entrypoint filename) are sent to the backend.
  const [notebookJson, setNotebookJson] = useState<Record<string, unknown> | null>(null);
  const [notebookFilename, setNotebookFilename] = useState<string | null>(null);
  const [notebookFileName, setNotebookFileName] = useState<string | null>(null);
  const [scriptSource, setScriptSource] = useState<string | null>(null);
  const [scriptEntrypoint, setScriptEntrypoint] = useState('main.py');
  const [scriptFileName, setScriptFileName] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const notebookInputRef = useRef<HTMLInputElement>(null);
  const scriptInputRef = useRef<HTMLInputElement>(null);

  // Which override inputs are relevant to the current selection.
  const hasNotebook = useMemo(
    () => deployments.some((d) => d.workload_type === 'notebook'),
    [deployments],
  );
  const hasScript = useMemo(
    () => deployments.some((d) => d.workload_type === 'script'),
    [deployments],
  );
  const hasModel = useMemo(
    () => deployments.some((d) => d.workload_type === 'model' || !d.workload_type),
    [deployments],
  );

  const count = deploymentIds.length;

  // Compact, deterministic display order; unresolved ids (selected on another
  // page) fall back to the bare id.
  const rows = useMemo(
    () => {
      const byId = new Map(deployments.map((d) => [d.deployment_id, d]));
      return [...deploymentIds]
        .map((id) => ({ id, dep: byId.get(id) }))
        .sort((a, b) => {
          const an = a.dep?.model_name || a.id;
          const bn = b.dep?.model_name || b.id;
          return an.localeCompare(bn);
        });
    },
    [deploymentIds, deployments],
  );

  const reset = () => {
    setNotebookJson(null);
    setNotebookFilename(null);
    setNotebookFileName(null);
    setScriptSource(null);
    setScriptEntrypoint('main.py');
    setScriptFileName(null);
    setErrorMessage(null);
    // Clear the native inputs so re-selecting the same file re-fires `change`.
    if (notebookInputRef.current) notebookInputRef.current.value = '';
    if (scriptInputRef.current) scriptInputRef.current.value = '';
  };

  // Fresh state on every open; clear it once the dialog closes.
  useEffect(() => {
    if (!open) {
      reset();
    }
  }, [open]);

  const bulkRedeploy = useMutation({
    mutationFn: (payload: BulkRedeployRequest) =>
      customFetch<BulkRedeployResponse>('/api/bulk-redeploy', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }),
    onSuccess: (result) => {
      // Feedback + selection reset are owned by the caller (`onDone`).
      onDone?.(result);
      reset();
      onOpenChange(false);
    },
    onError: (err) => {
      const message = (err as Error)?.message || 'The bulk redeploy request failed.';
      setErrorMessage(message);
      toast({ variant: 'destructive', title: 'Bulk redeploy failed', description: message });
    },
  });

  const handleNotebookFile = async (file: File | undefined) => {
    if (!file) {
      setNotebookJson(null);
      setNotebookFilename(null);
      setNotebookFileName(null);
      return;
    }
    try {
      const text = await file.text();
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch {
        throw new Error('Notebook file is not valid JSON.');
      }
      if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('Notebook file must be a JSON object.');
      }
      if (!Array.isArray((parsed as { cells?: unknown }).cells)) {
        throw new Error('Notebook file must contain a "cells" array.');
      }
      // Drop orchestrator-managed injection cells before sending so the backend
      // regenerates them from the deployment's own config.
      setNotebookJson(stripOrchestratorManagedCells(parsed) as Record<string, unknown>);
      setNotebookFilename(file.name || 'notebook.ipynb');
      setNotebookFileName(file.name || 'notebook.ipynb');
      setErrorMessage(null);
    } catch (err) {
      setNotebookJson(null);
      setNotebookFilename(null);
      setNotebookFileName(null);
      if (notebookInputRef.current) notebookInputRef.current.value = '';
      const message = (err as Error)?.message || 'Could not read the notebook file.';
      setErrorMessage(message);
      toast({ variant: 'destructive', title: 'Invalid notebook file', description: message });
    }
  };

  const handleScriptFile = async (file: File | undefined) => {
    if (!file) {
      setScriptSource(null);
      setScriptFileName(null);
      return;
    }
    try {
      const text = await file.text();
      setScriptSource(text);
      setScriptEntrypoint(file.name || 'main.py');
      setScriptFileName(file.name || 'main.py');
      setErrorMessage(null);
    } catch (err) {
      setScriptSource(null);
      setScriptFileName(null);
      if (scriptInputRef.current) scriptInputRef.current.value = '';
      const message = (err as Error)?.message || 'Could not read the Python file.';
      setErrorMessage(message);
      toast({ variant: 'destructive', title: 'Invalid Python file', description: message });
    }
  };

  const validate = (): string | null => {
    if (count === 0) return 'Select at least one deployment to redeploy.';
    if (hasNotebook && notebookFileName && !notebookJson) {
      return 'The notebook file could not be parsed. Re-select a valid .ipynb file or leave it empty.';
    }
    if (hasScript && scriptFileName && scriptSource === null) {
      return 'The Python file could not be read. Re-select a valid .py file or leave it empty.';
    }
    return null;
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const error = validate();
    if (error) {
      setErrorMessage(error);
      toast({ variant: 'destructive', title: 'Cannot bulk redeploy', description: error });
      return;
    }

    const payload: BulkRedeployRequest = { deployment_ids: [...deploymentIds] };
    const overrides: BulkRedeployOverrides = {};
    if (notebookJson) {
      overrides.notebook_json = notebookJson;
      overrides.notebook_filename = notebookFilename ?? 'notebook.ipynb';
    }
    if (scriptSource !== null) {
      overrides.script_source = scriptSource;
      overrides.script_entrypoint = scriptEntrypoint.trim() || 'main.py';
    }
    if (Object.keys(overrides).length > 0) payload.overrides = overrides;

    bulkRedeploy.mutate(payload);
  };

  const isSubmitting = bulkRedeploy.isPending;

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!next) {
          reset();
          if (isSubmitting) return;
        }
        onOpenChange(next);
      }}
    >
      <DialogContent
        className="sm:max-w-[560px] max-h-[90vh] overflow-y-auto border-border bg-card shadow-xl shadow-black/20"
        data-testid="dialog-bulk-redeploy"
      >
        <DialogHeader>
          <DialogTitle className="text-foreground flex items-center gap-2">
            <RotateCcw className="w-5 h-5 text-primary" />
            Bulk Redeploy
          </DialogTitle>
          <DialogDescription>
            Creates a new deployment for each selected deployment using its existing config.
            Optionally override the source with an uploaded file.
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit} className="space-y-4 pt-1">
          {/* Selected deployments */}
          <div className="space-y-1.5">
            <Label className="text-foreground text-xs">
              {count} deployment{count !== 1 ? 's' : ''} selected
            </Label>
            <ul
              className="max-h-44 overflow-y-auto rounded-md border border-border/60 bg-background/50 divide-y divide-border/40"
              data-testid="list-bulk-redeploy-deployments"
            >
              {rows.map(({ id, dep }) => {
                const type = dep?.workload_type ?? 'model';
                return (
                  <li
                    key={id}
                    className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 px-2.5 py-1.5"
                  >
                    <div className="flex items-center gap-2 min-w-0 flex-1">
                      <span className="text-xs text-foreground truncate" title={dep?.model_name || id}>
                        {dep?.model_name || id}
                      </span>
                      <Badge
                        variant="outline"
                        className={cn(
                          'text-[10px] font-mono font-semibold px-1.5 py-0',
                          TYPE_BADGE_CLASS[type] ?? TYPE_BADGE_CLASS.model,
                        )}
                      >
                        {type}
                      </Badge>
                    </div>
                    <span className="text-[10px] font-mono text-muted-foreground shrink-0">
                      {dep?.account_id ?? 'unknown account'}
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>

          {/* Notebook override */}
          {hasNotebook && (
            <div className="space-y-1.5">
              <Label htmlFor="bulk-redeploy-notebook" className="text-foreground text-xs flex items-center gap-1.5">
                <FileJson className="w-3.5 h-3.5 text-amber-400" />
                Notebook file (.ipynb)
              </Label>
              <Input
                id="bulk-redeploy-notebook"
                type="file"
                accept=".ipynb,application/json"
                ref={notebookInputRef}
                onChange={(e) => handleNotebookFile(e.target.files?.[0])}
                disabled={isSubmitting}
                className="bg-background text-xs border-border max-w-full file:mr-2 file:rounded file:border-0 file:bg-muted file:px-2 file:py-1 file:text-xs file:text-foreground"
                data-testid="input-bulk-redeploy-notebook"
              />
              <p className="text-[11px] text-muted-foreground">
                Optional — overrides each notebook deployment's source. Leave empty to reuse the
                existing notebook.
              </p>
              {notebookFileName && (
                <p className="text-[11px] text-primary font-mono truncate" title={notebookFileName}>
                  {notebookFileName}
                </p>
              )}
            </div>
          )}

          {/* Script override */}
          {hasScript && (
            <div className="space-y-1.5">
              <Label htmlFor="bulk-redeploy-script" className="text-foreground text-xs flex items-center gap-1.5">
                <FileCode className="w-3.5 h-3.5 text-sky-400" />
                Python file (.py)
              </Label>
              <Input
                id="bulk-redeploy-script"
                type="file"
                accept=".py,text/x-python"
                ref={scriptInputRef}
                onChange={(e) => handleScriptFile(e.target.files?.[0])}
                disabled={isSubmitting}
                className="bg-background text-xs border-border max-w-full file:mr-2 file:rounded file:border-0 file:bg-muted file:px-2 file:py-1 file:text-xs file:text-foreground"
                data-testid="input-bulk-redeploy-script"
              />
              <p className="text-[11px] text-muted-foreground">
                Optional — overrides each script deployment's source. Leave empty to reuse the
                existing script.
              </p>
              {scriptFileName && (
                <p className="text-[11px] text-primary font-mono truncate" title={`${scriptFileName} → ${scriptEntrypoint}`}>
                  {scriptFileName} → entrypoint {scriptEntrypoint}
                </p>
              )}
            </div>
          )}

          {/* Model deployments need no upload */}
          {hasModel && (
            <p className="text-[11px] text-muted-foreground flex items-start gap-1.5 rounded-md border border-border/60 bg-muted/20 px-2.5 py-2">
              <Info className="w-3.5 h-3.5 shrink-0 mt-0.5 text-primary" />
              Model deployments redeploy with their existing model config — no upload needed.
            </p>
          )}

          {errorMessage && (
            <p className="text-xs text-destructive-text flex items-center gap-1.5" role="alert">
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
              {errorMessage}
            </p>
          )}

          <div className="flex flex-wrap justify-end gap-2 pt-1">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => onOpenChange(false)}
              disabled={isSubmitting}
              data-testid="button-cancel-bulk-redeploy"
            >
              Cancel
            </Button>
            <Button
              type="submit"
              size="sm"
              disabled={isSubmitting || count === 0}
              className={cn(isSubmitting && 'opacity-80')}
              data-testid="button-submit-bulk-redeploy"
            >
              {isSubmitting && <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />}
              Redeploy {count}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}