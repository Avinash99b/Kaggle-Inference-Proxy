import { useState, useEffect, useMemo, useRef } from 'react';
import {
  useCreateDeployment,
  useListAccounts,
  useGetOrchestratorSettings,
  useBulkDeploy,
} from '@workspace/api-client-react';
import type { Deployment } from '@workspace/api-client-react';
import { useHuggingFaceGgufFiles, isMmprojFile, isMainModelFile } from '@/hooks/useHuggingFaceGgufFiles';
import { BULK_DEPLOY_JOB_STORAGE_KEY } from '@/hooks/useBulkDeployJob';
import { useQueryInvalidation } from '@/hooks/useQueryInvalidation';
import { useToast } from '@/hooks/use-toast';
import { ConfirmDialog } from './ConfirmDialog';
import {
  LlamaConfigFields,
  DEFAULT_LLAMA_CONFIG,
  buildConfigFromState,
  parseGpuConfig,
} from '@/components/LlamaConfigFields';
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
import { useSettings } from '@/context/SettingsContext';
import {
  Loader2,
  AlertCircle,
  ChevronDown,
  Check,
  HardDrive,
  Star,
  Search,
  Eye,
  FileCode,
  Layers,
  Repeat,
  Activity,
  Upload,
  Cpu,
  RotateCcw,
  Globe,
  Hash,
} from 'lucide-react';
import { cn } from '@/lib/utils';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function formatSize(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(0)} MB`;
  return `${bytes} B`;
}

function extractQuant(filename: string | undefined): string | null {
  if (!filename) return null;
  const parts = filename.split('/');
  const base = (parts.pop() ?? filename).replace(/-\d+-of-\d+\.gguf$/i, '');
  const m = base.match(/[-._]((?:IQ|Q|F|BF)\d+[\w]*)\.gguf$/i);
  if (m) return m[1].toUpperCase();
  // Repos that group quantizations into folders (e.g. `UD-Q4_K_M/…`) carry the
  // quant label in the directory name instead of the file name.
  for (let i = parts.length - 1; i >= 0; i -= 1) {
    const segment = parts[i];
    if (!segment) continue;
    const stripped = segment.replace(/^UD-/i, '');
    if (/^(?:IQ|Q|F|BF)\d[\w-]*$/i.test(stripped)) return stripped.toUpperCase();
  }
  return null;
}

/** The subfolder a model file lives in (empty for a repo-root file). */
function folderOf(path: string): string {
  const idx = path.lastIndexOf('/');
  return idx > 0 ? path.slice(0, idx) : '';
}

/** A clean default deployment name from a model file path (shard suffix dropped). */
function defaultModelName(path: string): string {
  const base = path.split('/').pop() ?? path;
  return base.replace(/-\d+-of-\d+\.gguf$/i, '').replace(/\.gguf$/i, '');
}

const RECOMMENDED_QUANTS = new Set(['Q4_K_M', 'Q5_K_M', 'Q6_K']);

// ---------------------------------------------------------------------------
// Notebook managed-cell normalization
//
// The orchestrator injects three "managed" cells into a notebook at deploy
// time (env vars, pip requirements, keep-alive loop). When a previously
// rendered/deployed notebook is re-uploaded or re-submitted on redeploy, those
// cells must be stripped so they are not duplicated. Managed cells are
// identified by exact stable id, or by an exact reserved source marker for
// legacy notebooks rendered before stable ids existed. Generic user cells
// (e.g. a plain `!pip install ...`) are deliberately never treated as managed.
// ---------------------------------------------------------------------------

const NB_INJECTED_ENV_MARKER = '[orchestrator] Injected notebook environment with';
const NB_INJECTED_REQS_MARKER = '[orchestrator] Injected notebook dependencies:';
const NB_INJECTED_KEEPALIVE_MARKER =
  '[orchestrator] Notebook execution finished. Entering keep-alive loop...';

type ManagedCellKind = 'env' | 'reqs' | 'keepalive';

// Single source of truth for identifying the three orchestrator-managed cells:
// exact stable id (preferred) or exact reserved source marker (legacy cells
// rendered before ids were stable). Both stripping and value extraction derive
// from this, so generic user cells (e.g. a plain `!pip install ...`) are never
// treated as managed.
const NB_MANAGED_CELL_KINDS: ReadonlyArray<{
  kind: ManagedCellKind;
  id: string;
  marker: string;
}> = [
  { kind: 'env', id: 'nb-injected-env-cell', marker: NB_INJECTED_ENV_MARKER },
  { kind: 'reqs', id: 'nb-injected-reqs-cell', marker: NB_INJECTED_REQS_MARKER },
  { kind: 'keepalive', id: 'nb-injected-keepalive-cell', marker: NB_INJECTED_KEEPALIVE_MARKER },
];

/** Reserved env keys managed by the orchestrator; never user-editable. */
const RESERVED_ENV_KEYS = new Set(['WORKER_ID', 'DEPLOYMENT_ID', 'ORCHESTRATOR_URL']);

/** Join a notebook cell's `source` (string or list-of-lines) into one string. */
function sourceToString(source: unknown): string {
  if (typeof source === 'string') return source;
  if (Array.isArray(source)) return source.map((line) => String(line)).join('');
  return '';
}

/** Which managed cell is this (by exact id or reserved marker), or null. */
function managedNotebookCellKind(cell: unknown): ManagedCellKind | null {
  if (!cell || typeof cell !== 'object') return null;
  const c = cell as Record<string, unknown>;
  const text = sourceToString(c.source);
  for (const { kind, id, marker } of NB_MANAGED_CELL_KINDS) {
    if (c.id === id || text.includes(marker)) return kind;
  }
  return null;
}

/** True when a cell is an orchestrator-managed injection cell. */
function isManagedNotebookCell(cell: unknown): boolean {
  return managedNotebookCellKind(cell) !== null;
}

/**
 * Remove orchestrator-managed cells from a notebook without mutating the
 * original or disturbing user cells/order. Returns a shallow-cloned notebook
 * with a filtered cells array; non-notebook input is returned unchanged.
 */
export function stripOrchestratorManagedCells(notebook: any): any {
  if (!notebook || typeof notebook !== 'object' || !Array.isArray(notebook.cells)) {
    return notebook;
  }
  return {
    ...notebook,
    cells: notebook.cells.filter((cell: unknown) => !isManagedNotebookCell(cell)),
  };
}

/**
 * Recover user env vars from a rendered notebook's injected env cell. Parses
 * only the JSON literal between `env_config =` and `os.environ.update` (never
 * evaluates code) and drops orchestrator-reserved keys. Returns {} when no
 * managed env cell is present or parsing fails.
 */
function extractInjectedEnvVars(notebook: any): Record<string, string> {
  if (!notebook || typeof notebook !== 'object' || !Array.isArray(notebook.cells)) {
    return {};
  }
  for (const cell of notebook.cells) {
    if (managedNotebookCellKind(cell) !== 'env') continue;
    const c = cell as Record<string, unknown>;
    const text = sourceToString(c.source);

    const start = text.indexOf('env_config');
    if (start === -1) continue;
    const eq = text.indexOf('=', start);
    if (eq === -1) continue;
    const updateIdx = text.indexOf('os.environ.update');
    if (updateIdx === -1 || updateIdx <= eq) continue;
    const jsonText = text.slice(eq + 1, updateIdx).trim();
    if (!jsonText) continue;

    try {
      const parsed = JSON.parse(jsonText);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) continue;
      const out: Record<string, string> = {};
      for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
        if (!k || RESERVED_ENV_KEYS.has(k)) continue;
        if (v === null || v === undefined) continue;
        out[k] = typeof v === 'string' ? v : String(v);
      }
      return out;
    } catch {
      return {};
    }
  }
  return {};
}

/** Render an env-var record as KEY=VALUE lines for the textarea. */
function envVarsToLines(env: Record<string, unknown> | undefined | null): string {
  if (!env) return '';
  return Object.entries(env)
    .map(([k, v]) => `${k}=${v}`)
    .join('\n');
}

/**
 * The exact command shape the orchestrator emits for managed requirements:
 * `!pip install -q --no-warn-conflicts "pkg" "pkg==1.2.3"`. Only lines carrying
 * this exact generated command are parsed, so an arbitrary user pip cell (even
 * one using the same flags) is never mistaken for a managed requirements cell.
 */
const NB_INJECTED_REQS_COMMAND_PREFIX = '!pip install -q --no-warn-conflicts ';

/**
 * Extract the double-quoted requirement tokens from a single emitted command
 * line using a small quoted-token scanner (never executes the line). Handles
 * tokens containing spaces and version specifiers because the emitter wraps
 * each token in double quotes. Backslash escapes inside quotes are honoured so
 * a literal `\"` does not terminate a token early.
 */
function parseQuotedRequirementTokens(line: string): string[] {
  const tokens: string[] = [];
  let current: string | null = null;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '\\' && current !== null && i + 1 < line.length) {
      current += line[i + 1];
      i += 1;
      continue;
    }
    if (ch === '"') {
      if (current === null) {
        current = '';
      } else {
        const token = current.trim();
        if (token) tokens.push(token);
        current = null;
      }
      continue;
    }
    if (current !== null) current += ch;
  }
  return tokens;
}

/**
 * Recover managed requirements from a rendered notebook's injected reqs cell.
 * Parses only the exact generated `!pip install -q --no-warn-conflicts ...`
 * command (never evaluates code) and returns [] when no managed reqs cell is
 * present or parsing yields nothing.
 */
function extractInjectedRequirements(notebook: any): string[] {
  if (!notebook || typeof notebook !== 'object' || !Array.isArray(notebook.cells)) {
    return [];
  }
  for (const cell of notebook.cells) {
    if (managedNotebookCellKind(cell) !== 'reqs') continue;
    const text = sourceToString((cell as Record<string, unknown>).source);

    for (const rawLine of text.split('\n')) {
      const line = rawLine.trim();
      if (!line.startsWith(NB_INJECTED_REQS_COMMAND_PREFIX)) continue;
      const tokens = parseQuotedRequirementTokens(
        line.slice(NB_INJECTED_REQS_COMMAND_PREFIX.length),
      );
      if (tokens.length > 0) return tokens;
    }
  }
  return [];
}

// ---------------------------------------------------------------------------
// Model file combobox
// ---------------------------------------------------------------------------

interface ModelFilePickerProps {
  files: { path: string; size: number }[];
  value: string;
  onChange: (v: string) => void;
  disabled: boolean;
  isLoading: boolean;
  placeholder: string;
}

function FileRow({
  file,
  isSelected,
  isActive = false,
  onSelect,
  onHover,
}: {
  file: { path: string; size: number };
  isSelected: boolean;
  isActive?: boolean;
  onSelect: (path: string) => void;
  onHover?: () => void;
}) {
  const quant = extractQuant(file.path);
  const isRecommended = quant ? RECOMMENDED_QUANTS.has(quant) : false;
  const displayName = file.path.split('/').pop() ?? file.path;
  const folder = folderOf(file.path);

  return (
    <button
      type="button"
      role="option"
      aria-selected={isSelected}
      onClick={() => onSelect(file.path)}
      onMouseEnter={onHover}
      className={cn(
        'flex w-full items-start gap-2 px-3 py-3 text-left active:bg-accent sm:py-2.5 sm:hover:bg-accent',
        isActive && 'bg-accent',
        isSelected && 'bg-primary/5',
      )}
    >
      <Check
        className={cn(
          'w-3.5 h-3.5 shrink-0 mt-0.5',
          isSelected ? 'text-primary opacity-100' : 'opacity-0',
        )}
      />

      <div className="flex flex-col min-w-0 flex-1 gap-1">
        <div className="flex items-center gap-1.5 flex-wrap min-w-0">
          <span
            className={cn(
              'font-mono text-xs break-all',
              isSelected ? 'text-primary font-medium' : 'text-foreground',
            )}
          >
            {displayName}
          </span>

          {folder && (
            <span className="inline-flex items-center text-[9px] px-1 py-0.5 rounded bg-muted text-muted-foreground/80 shrink-0 font-mono">
              {folder}
            </span>
          )}

          {isRecommended && (
            <span className="inline-flex items-center gap-0.5 text-[9px] font-bold px-1 py-0.5 rounded-full bg-primary/10 text-primary border border-primary/20 shrink-0">
              <Star className="w-2 h-2 fill-current" />
              Recommended
            </span>
          )}

          {quant && !isRecommended && (
            <span className="inline-flex items-center text-[9px] font-bold px-1 py-0.5 rounded bg-secondary text-muted-foreground shrink-0 font-mono">
              {quant}
            </span>
          )}
        </div>

        <span className="text-[10px] text-muted-foreground/60 font-mono flex items-center gap-1">
          <HardDrive className="w-2.5 h-2.5" />
          {formatSize(file.size)}
        </span>
      </div>
    </button>
  );
}

function ModelFilePicker({
  files,
  value,
  onChange,
  disabled,
  isLoading,
  placeholder,
}: ModelFilePickerProps) {
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    function onClickOutside(e: MouseEvent) {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    }
    document.addEventListener('mousedown', onClickOutside);
    return () => document.removeEventListener('mousedown', onClickOutside);
  }, []);

  useEffect(() => {
    if (!open) return;
    setActiveIndex(0);
    const id = requestAnimationFrame(() => searchRef.current?.focus());
    return () => cancelAnimationFrame(id);
  }, [open]);

  const handleOpen = () => {
    if (disabled) return;
    setSearch('');
    setOpen((prev) => !prev);
  };

  const handleClose = () => {
    setOpen(false);
    setSearch('');
    triggerRef.current?.focus();
  };

  const handleSelect = (path: string) => {
    onChange(path);
    handleClose();
  };

  const filtered = useMemo(() => {
    if (!search) return files;
    const lower = search.toLowerCase();
    return files.filter((f) => f.path.toLowerCase().includes(lower));
  }, [files, search]);

  const handleTriggerKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      handleOpen();
    }
  };

  const handleListKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      handleClose();
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIndex((i) => Math.min(i + 1, Math.max(filtered.length - 1, 0)));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIndex((i) => Math.max(i - 1, 0));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      const file = filtered[activeIndex];
      if (file) handleSelect(file.path);
    }
  };

  const selected = files.find((f) => f.path === value);
  const displayName = selected
    ? (selected.path.split('/').pop() ?? selected.path)
    : (value ? (value.split('/').pop() ?? value) : null);
  const quant = extractQuant(selected?.path ?? value);

  let listContent = null;
  if (isLoading) {
    listContent = (
      <div className="flex items-center justify-center gap-2 py-6 text-xs text-muted-foreground">
        <Loader2 className="w-3.5 h-3.5 animate-spin" />
        <span>Fetching files from HuggingFace…</span>
      </div>
    );
  } else if (files.length === 0) {
    listContent = (
      <div className="py-6 text-center text-xs text-muted-foreground/70">
        No matching files found in this repo
      </div>
    );
  } else if (filtered.length === 0) {
    listContent = (
      <div className="py-6 text-center text-xs text-muted-foreground/70">
        No files match &ldquo;{search}&rdquo;
      </div>
    );
  } else {
    listContent = filtered.map((file, idx) => (
      <FileRow
        key={file.path}
        file={file}
        isSelected={file.path === value}
        isActive={idx === activeIndex}
        onSelect={handleSelect}
        onHover={() => setActiveIndex(idx)}
      />
    ));
  }

  return (
    <div ref={containerRef} className="relative">
      <button
        ref={triggerRef}
        type="button"
        disabled={disabled}
        onClick={handleOpen}
        onKeyDown={handleTriggerKeyDown}
        aria-haspopup="listbox"
        aria-expanded={open}
        className={cn(
          'flex h-10 w-full items-center justify-between rounded-md border border-border bg-background px-3 py-2 text-sm',
          'hover:bg-accent/50 focus:outline-none focus:ring-1 focus:ring-ring transition-colors',
          disabled && 'cursor-not-allowed opacity-50',
          open && 'ring-1 ring-ring',
        )}
      >
        <div className="flex items-center gap-2 min-w-0 flex-1">
          {displayName ? (
            <div className="flex items-center gap-1.5 min-w-0">
              <span className="font-mono text-xs text-foreground truncate">{displayName}</span>
              {quant && (
                <span className="inline-flex items-center text-[9px] font-bold px-1 py-0.5 rounded bg-secondary text-muted-foreground shrink-0 font-mono">
                  {quant}
                </span>
              )}
            </div>
          ) : (
            <span className="text-muted-foreground text-xs">{placeholder}</span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0 ml-2">
          {isLoading && <Loader2 className="w-3.5 h-3.5 animate-spin text-muted-foreground" />}
          <ChevronDown className={cn('w-4 h-4 text-muted-foreground transition-transform', open && 'rotate-180')} />
        </div>
      </button>

      {open && (
        <div
          className={cn(
            'absolute z-50 top-[calc(100%+4px)] left-0 w-full',
            'rounded-md border border-border bg-card shadow-xl shadow-black/25',
            'flex flex-col overflow-hidden',
          )}
          style={{ maxHeight: 'min(320px, 60vh)' }}
        >
          <div className="shrink-0 border-b border-border/60 px-2 py-1.5">
            <div className="relative">
              <Search className="absolute left-2 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-muted-foreground/60" />
              <input
                ref={searchRef}
                type="text"
                value={search}
                onChange={(e) => { setSearch(e.target.value); setActiveIndex(0); }}
                onKeyDown={handleListKeyDown}
                placeholder="Search files…"
                aria-label="Search model files"
                className="w-full h-8 pl-7 pr-2 rounded border border-transparent bg-background text-xs font-mono focus:outline-none focus:border-border"
              />
            </div>
          </div>

          <div role="listbox" aria-label="Model files" className="overflow-y-auto divide-y divide-border/40">
            {listContent}
          </div>

          {files.length > 0 && (
            <div className="shrink-0 border-t border-border/50 px-3 py-1.5 flex items-center justify-between">
              <span className="text-[10px] text-muted-foreground/50 font-mono">
                {filtered.length} of {files.length} file{files.length !== 1 ? 's' : ''}
              </span>
              {selected && (
                <button
                  type="button"
                  className="text-[10px] text-muted-foreground/50 hover:text-muted-foreground transition-colors"
                  onClick={() => { onChange(''); handleClose(); }}
                >
                  Clear
                </button>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function isAccountAtCapacity(acc: any): boolean {
  if (!acc) return false;
  if (typeof acc.at_capacity === 'boolean') return acc.at_capacity;
  const current = typeof acc.active_deployment_count === 'number'
    ? acc.active_deployment_count
    : (acc.has_deployment ? 1 : 0);
  const max = typeof acc.max_deployments === 'number' ? acc.max_deployments : 1;
  return current >= max;
}

function getAccountDeploymentLabel(acc: any): string {
  const current = typeof acc.active_deployment_count === 'number'
    ? acc.active_deployment_count
    : (acc.has_deployment ? 1 : 0);
  const max = typeof acc.max_deployments === 'number' ? acc.max_deployments : 1;
  return `${current}/${max} deployments`;
}

// ---------------------------------------------------------------------------
// DeployModal
// ---------------------------------------------------------------------------

interface DeployModalProps {
  isOpen: boolean;
  onClose: () => void;
  accountId?: string;
  initialDeployment?: Deployment | null;
  /**
   * Called with the server-assigned job id when a bulk deployment (count > 1)
   * is accepted, so the parent can attach its progress panel to the job.
   */
  onBulkJobStarted?: (jobId: string) => void;
}

type WorkloadTab = 'model' | 'script' | 'notebook';

export function DeployModal({
  isOpen,
  onClose,
  accountId,
  initialDeployment,
  onBulkJobStarted,
}: DeployModalProps) {
  const { sessionLimitHours } = useSettings();
  const { data: accountsData } = useListAccounts();
  const {
    data: orchestratorSettings,
    isSuccess: orchestratorSettingsLoaded,
    isLoading: orchestratorSettingsLoading,
  } = useGetOrchestratorSettings();
  const accounts = useMemo(() => {
    const list = accountsData?.accounts ?? [];
    return [...list].sort((a, b) => b.gpu_quota_remaining_seconds - a.gpu_quota_remaining_seconds);
  }, [accountsData]);

  // Deployment default visibility comes from runtime settings. We deliberately
  // do NOT fall back to `true` before the settings query resolves: submitting a
  // premature `is_public: true` would force a public notebook even when the
  // runtime default is private. `null` means "not resolved yet", in which case
  // the payload omits `is_public` entirely and the backend applies its own
  // runtime default. Read reactively so a late settings load still seeds the
  // switch without clobbering an explicit user toggle.
  const resolvedDefaultIsPublic: boolean | null = useMemo(() => {
    if (!orchestratorSettingsLoaded) return null;
    const v = (orchestratorSettings as any)?.deployment?.default_deployment_is_public;
    return typeof v === 'boolean' ? v : true;
  }, [orchestratorSettings, orchestratorSettingsLoaded]);

  const [selectedAccountId, setSelectedAccountId] = useState<string>(accountId || '');
  const [activeTab, setActiveTab] = useState<WorkloadTab>('model');

  // Model Tab States
  const [repo, setRepo] = useState('');
  const [debouncedRepo, setDebouncedRepo] = useState('');
  const [modelFile, setModelFile] = useState('');
  const [mmprojFile, setMmprojFile] = useState('');
  const [modelName, setModelName] = useState('');
  const [llamaConfig, setLlamaConfig] = useState(DEFAULT_LLAMA_CONFIG);

  // Script Tab States
  const [scriptSource, setScriptSource] = useState("print('Hello from Kaggle Workload!')\n");
  const [scriptName, setScriptName] = useState('my-python-task');
  const [scriptRequirements, setScriptRequirements] = useState('');
  const [scriptEnvVars, setScriptEnvVars] = useState('');

  // Notebook Tab States
  const [notebookJson, setNotebookJson] = useState<any>(null);
  const [notebookFileName, setNotebookFileName] = useState('');
  const [notebookName, setNotebookName] = useState('my-notebook-task');
  const [notebookRequirements, setNotebookRequirements] = useState('');
  const [notebookEnvVars, setNotebookEnvVars] = useState('');

  // Execution & Hardware Settings
  const [enableGpu, setEnableGpu] = useState(true);
  const [isPersistent, setIsPersistent] = useState(false);
  // `null` = runtime default not resolved yet (new deployments). Explicit user
  // toggles and redeploys always produce a boolean.
  const [isPublic, setIsPublic] = useState<boolean | null>(resolvedDefaultIsPublic);
  const [keepAlive, setKeepAlive] = useState(false);
  const [rotationStrategy, setRotationStrategy] = useState<'drain' | 'stop_then_start'>('drain');
  // How many copies of this configuration to create. 1 = a single, account-targeted
  // deployment; >1 = a bulk job spread across eligible accounts (account_id ignored).
  const [deploymentCount, setDeploymentCount] = useState('1');
  const [confirmDiscard, setConfirmDiscard] = useState(false);

  const { toast } = useToast();
  const { invalidateAll } = useQueryInvalidation();
  const createDeployment = useCreateDeployment();
  const bulkDeploy = useBulkDeploy();

  // Clamp the raw string input to the backend-supported range (1..100).
  const deploymentCountValue = Math.max(
    1,
    Math.min(100, Math.floor(Number(deploymentCount) || 1)),
  );
  const isBulkDeploy = deploymentCountValue > 1;

  const isInitializedRef = useRef(false);
  const lastDeploymentIdRef = useRef<string | null>(null);
  // Tracks whether the user explicitly toggled Public this modal session, so
  // late-arriving settings never clobber an explicit choice.
  const publicVisibilityTouchedRef = useRef(false);

  // Populate or reset state when modal opens
  useEffect(() => {
    if (!isOpen) {
      isInitializedRef.current = false;
      lastDeploymentIdRef.current = null;
      publicVisibilityTouchedRef.current = false;
      return;
    }

    const currentDepId = initialDeployment?.deployment_id || null;
    if (isInitializedRef.current && lastDeploymentIdRef.current === currentDepId) {
      return;
    }
    isInitializedRef.current = true;
    lastDeploymentIdRef.current = currentDepId;

    if (initialDeployment) {
      const targetAcc = initialDeployment.account_id || accountId || '';
      const matched = accounts.find((a) => a.username === targetAcc);
      if (matched && !isAccountAtCapacity(matched)) {
        setSelectedAccountId(targetAcc);
      } else {
        const firstAvailable = accounts.find((a) => !isAccountAtCapacity(a));
        setSelectedAccountId(firstAvailable?.username || targetAcc || accounts[0]?.username || '');
      }

      const type = (initialDeployment.workload_type as WorkloadTab) || 'model';
      setActiveTab(type);

      const spec = (initialDeployment.workload_spec as any) || {};

      if (type === 'model') {
        setRepo(initialDeployment.model_repo || '');
        setDebouncedRepo(initialDeployment.model_repo || '');
        setModelFile(initialDeployment.model_file || '');
        setMmprojFile(initialDeployment.mmproj_file || '');
        setModelName(initialDeployment.model_name || '');
        setLlamaConfig(parseGpuConfig(initialDeployment.config));
      } else if (type === 'script') {
        setScriptSource(spec.script_source || spec.script || "print('Hello from Kaggle Workload!')\n");
        setScriptName(initialDeployment.model_name || 'my-python-task');
        setScriptRequirements((spec.requirements || []).join(', '));
        const envStr = Object.entries(spec.env_vars || {}).map(([k, v]) => `${k}=${v}`).join('\n');
        setScriptEnvVars(envStr);
      } else if (type === 'notebook') {
        setNotebookJson(spec.notebook_json || null);
        setNotebookFileName(spec.filename || 'notebook.ipynb');
        setNotebookName(initialDeployment.model_name || 'my-notebook-task');
        setNotebookRequirements((spec.requirements || []).join(', '));
        // Prefer the authoritative stored env_vars; fall back to recovering them
        // from a previously rendered notebook's injected env cell.
        const storedEnv = spec.env_vars;
        const resolvedEnv =
          storedEnv && typeof storedEnv === 'object' && !Array.isArray(storedEnv) && Object.keys(storedEnv).length > 0
            ? storedEnv
            : extractInjectedEnvVars(spec.notebook_json || spec.notebook);
        setNotebookEnvVars(envVarsToLines(resolvedEnv));
      }

      setEnableGpu(initialDeployment.enable_gpu !== false);
      setIsPersistent(!!initialDeployment.is_persistent);
      setIsPublic(initialDeployment.is_public !== false);
      setKeepAlive(!!initialDeployment.keep_alive);
      setRotationStrategy((initialDeployment.rotation_strategy as any) || 'drain');
      setDeploymentCount('1');
    } else {
      const preferred = accounts.find((a) => a.username === accountId);
      if (preferred && !isAccountAtCapacity(preferred)) {
        setSelectedAccountId(preferred.username);
      } else {
        const firstAvailable = accounts.find((a) => !isAccountAtCapacity(a));
        setSelectedAccountId(firstAvailable?.username || accountId || accounts[0]?.username || '');
      }
      setRepo('');
      setDebouncedRepo('');
      setModelFile('');
      setMmprojFile('');
      setModelName('');
      setLlamaConfig(DEFAULT_LLAMA_CONFIG);
      setScriptSource("print('Hello from Kaggle Workload!')\n");
      setScriptName('my-python-task');
      setScriptRequirements('');
      setScriptEnvVars('');
      setNotebookJson(null);
      setNotebookFileName('');
      setNotebookName('my-notebook-task');
      setNotebookRequirements('');
      setNotebookEnvVars('');
      setEnableGpu(true);
      setIsPersistent(false);
      setIsPublic(resolvedDefaultIsPublic);
      setKeepAlive(false);
      setRotationStrategy('drain');
      setDeploymentCount('1');
    }
  }, [isOpen, initialDeployment, accountId, resolvedDefaultIsPublic]);

  // Seed Public from runtime settings when they arrive after the modal has
  // already opened. Only applies to new deployments, and never clobbers an
  // explicit user toggle.
  useEffect(() => {
    if (!isOpen || initialDeployment) return;
    if (publicVisibilityTouchedRef.current) return;
    if (resolvedDefaultIsPublic === null) return;
    setIsPublic(resolvedDefaultIsPublic);
  }, [isOpen, initialDeployment, resolvedDefaultIsPublic]);

  // Handle accounts loading asynchronously after modal opens, without resetting form state
  useEffect(() => {
    if (!isOpen || accounts.length === 0) return;
    setSelectedAccountId((prev) => {
      if (prev && accounts.some((a) => a.username === prev)) {
        return prev;
      }
      const preferred = accountId && accounts.find((a) => a.username === accountId);
      if (preferred && !isAccountAtCapacity(preferred)) {
        return preferred.username;
      }
      const firstAvailable = accounts.find((a) => !isAccountAtCapacity(a));
      return firstAvailable?.username || accounts[0]?.username || '';
    });
  }, [isOpen, accounts, accountId]);

  const selectedAccount = accounts.find((a) => a.username === selectedAccountId) || accounts[0];
  const isSelectedAccountFull = Boolean(selectedAccount && isAccountAtCapacity(selectedAccount));

  useEffect(() => {
    if (activeTab !== 'model') return;
    const timer = setTimeout(() => {
      setDebouncedRepo(repo.length >= 3 ? repo : '');
    }, 300);
    return () => clearTimeout(timer);
  }, [repo, activeTab]);

  useEffect(() => {
    if (activeTab !== 'model') return;
    // On redeploy the repo is seeded from the previous deployment, so the
    // debounced repo transition ('' -> model_repo) fires right after the init
    // effect. That transition must NOT wipe the quant/mmproj files preselected
    // from the previous deployment; only a genuine user edit of the repo should
    // clear them. Re-apply the previous selection while the repo still matches
    // the deployment being redeployed.
    if (
      initialDeployment &&
      debouncedRepo &&
      debouncedRepo === initialDeployment.model_repo
    ) {
      setModelFile(initialDeployment.model_file || '');
      setMmprojFile(initialDeployment.mmproj_file || '');
      return;
    }
    setModelFile('');
    setMmprojFile('');
  }, [debouncedRepo, activeTab, initialDeployment]);

  const {
    data: ggufFiles = [],
    isFetching: isFetchingFiles,
    error: filesError,
  } = useHuggingFaceGgufFiles(debouncedRepo);

  const modelCandidates = useMemo(() => {
    const main = ggufFiles.filter((f) => isMainModelFile(f.path));
    return main.length > 0 ? main : ggufFiles;
  }, [ggufFiles]);

  const mmprojCandidates = useMemo(() => {
    return ggufFiles.filter((f) => isMmprojFile(f.path));
  }, [ggufFiles]);

  const parseKeyValPairs = (text: string): Record<string, string> => {
    const res: Record<string, string> = {};
    text.split('\n').forEach((line) => {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) return;
      const idx = trimmed.indexOf('=');
      if (idx !== -1) {
        const k = trimmed.substring(0, idx).trim();
        const v = trimmed.substring(idx + 1).trim();
        if (k) res[k] = v;
      }
    });
    return res;
  };

  const handleScriptFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (evt) => {
      const content = evt.target?.result;
      if (typeof content === 'string') {
        setScriptSource(content);
        setScriptName(file.name.replace('.py', ''));
      }
    };
    reader.readAsText(file);
  };

  const handleNotebookFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (evt) => {
      const content = evt.target?.result;
      if (typeof content === 'string') {
        try {
          const parsed = JSON.parse(content);
          if (!parsed.cells) throw new Error('Missing cells in notebook JSON');

          // Recover values previously injected by the orchestrator before the
          // managed cells are stripped, so re-uploading a rendered/deployed
          // notebook repopulates the editable env/requirements controls instead
          // of silently dropping them. Both extractors only parse the exact
          // generated cells and never execute notebook code.
          const recoveredEnv = extractInjectedEnvVars(parsed);
          const recoveredReqs = extractInjectedRequirements(parsed);

          // Store a stripped base notebook (managed env/req/keepalive cells
          // removed) so regeneration produces exactly one managed cell of each
          // kind. User cells and their order are preserved.
          setNotebookJson(stripOrchestratorManagedCells(parsed));
          setNotebookFileName(file.name);
          setNotebookName(file.name.replace('.ipynb', ''));
          setNotebookEnvVars(Object.keys(recoveredEnv).length > 0 ? envVarsToLines(recoveredEnv) : '');
          setNotebookRequirements(recoveredReqs.length > 0 ? recoveredReqs.join(', ') : '');
        } catch (err: any) {
          toast({
            variant: 'destructive',
            title: 'Invalid notebook file',
            description: err?.message || 'Could not parse JSON',
          });
        }
      }
    };
    reader.readAsText(file);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();

    const targetAccId = selectedAccountId || accountId;
    // For count > 1 the backend spreads copies across eligible accounts and
    // ignores `account_id`, so the single-account target is not required.
    if (!isBulkDeploy && !targetAccId) {
      toast({ variant: 'destructive', title: 'Please select a Kaggle account' });
      return;
    }

    const gpuSetting = activeTab === 'model' ? true : enableGpu;

    // New deployments: while runtime settings are still loading (`isPublic`
    // null) omit `is_public` so the backend applies its configured default
    // instead of being forced public. Redeploys always preserve the existing
    // deployment's visibility, independent of runtime settings. Any resolved or
    // explicitly toggled value is sent as-is.
    const isPublicPayload =
      isPublic !== null
        ? isPublic
        : initialDeployment
        ? initialDeployment.is_public !== false
        : undefined;

    let payload: any = {
      account_id: targetAccId,
      workload_type: activeTab,
      enable_gpu: gpuSetting,
      is_persistent: isPersistent,
      keep_alive: keepAlive,
      rotation_strategy: rotationStrategy,
    };
    if (isPublicPayload !== undefined) {
      payload.is_public = isPublicPayload;
    }

    if (activeTab === 'model') {
      if (!modelFile || !repo) return;
      payload = {
        ...payload,
        model_repo: repo,
        model_file: modelFile,
        mmproj_file: mmprojFile || undefined,
        model_name: modelName || defaultModelName(modelFile) || modelFile,
        config: buildConfigFromState(llamaConfig),
      };
    } else if (activeTab === 'script') {
      if (!scriptSource.trim()) return;
      const reqs = scriptRequirements.split(/[\n,]/).map((r) => r.trim()).filter(Boolean);
      const envVars = parseKeyValPairs(scriptEnvVars);
      payload = {
        ...payload,
        model_name: scriptName || 'python-script',
        workload_spec: {
          script_source: scriptSource,
          entrypoint: 'main.py',
          requirements: reqs,
          env_vars: envVars,
          keep_alive: keepAlive,
        },
      };
    } else if (activeTab === 'notebook') {
      if (!notebookJson) return;
      const reqs = notebookRequirements.split(/[\n,]/).map((r) => r.trim()).filter(Boolean);
      const envVars = parseKeyValPairs(notebookEnvVars);
      payload = {
        ...payload,
        model_name: notebookName || 'jupyter-notebook',
        workload_spec: {
          notebook_json: stripOrchestratorManagedCells(notebookJson),
          filename: notebookFileName || 'notebook.ipynb',
          requirements: reqs,
          env_vars: envVars,
          keep_alive: keepAlive,
        },
      };
    }

    if (deploymentCountValue <= 1) {
      createDeployment.mutate(
        { data: payload },
        {
          onSuccess: (data) => {
            toast({
              title: initialDeployment ? 'Workload redeployed' : 'Deployment started',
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
              title: 'Failed to deploy workload',
              description: error.message || 'Unknown error occurred',
            });
          },
        },
      );
      return;
    }

    // Bulk path: fan the configuration out across eligible accounts. The
    // backend ignores `account_id` and spreads the copies, so it is dropped.
    const bulkPayload: any = { ...payload, count: deploymentCountValue };
    delete bulkPayload.account_id;

    bulkDeploy.mutate(
      { data: bulkPayload },
      {
        onSuccess: (job) => {
          toast({
            title: `${deploymentCountValue} deployments queued`,
            description: `Job ${job.job_id.slice(0, 8)} started across available accounts.`,
          });
          try {
            window.localStorage.setItem(BULK_DEPLOY_JOB_STORAGE_KEY, job.job_id);
          } catch {
            /* ignore storage failures — the parent still receives the job id */
          }
          onBulkJobStarted?.(job.job_id);
          invalidateAll();
          onClose();
        },
        onError: (err) => {
          toast({
            variant: 'destructive',
            title: 'Failed to start bulk deploy',
            description: (err as Error)?.message || 'Unknown error',
          });
        },
      },
    );
  };

  const pickerDisabled = !debouncedRepo || isFetchingFiles;
  const pickerPlaceholder = filesError
    ? 'Error loading files'
    : debouncedRepo && !isFetchingFiles && ggufFiles.length === 0
    ? 'No .gguf files found'
    : 'Select a model file';

  const isSubmitDisabled =
    createDeployment.isPending ||
    bulkDeploy.isPending ||
    (!isBulkDeploy && (!selectedAccountId || isSelectedAccountFull)) ||
    (activeTab === 'model' && (!modelFile || !repo)) ||
    (activeTab === 'script' && !scriptSource.trim()) ||
    (activeTab === 'notebook' && !notebookJson);

  // Detect meaningful unsaved input so a backdrop click doesn't silently
  // discard a pasted script or uploaded notebook.
  const isDirty = useMemo(() => {
    if (initialDeployment) return false; // editing an existing deployment is re-submitted
    return Boolean(
      repo.trim() ||
      modelName.trim() ||
      (activeTab === 'script' && scriptSource.trim() !== "print('Hello from Kaggle Workload!')") ||
      (activeTab === 'notebook' && notebookJson) ||
      scriptRequirements.trim() ||
      scriptEnvVars.trim() ||
      notebookRequirements.trim() ||
      notebookEnvVars.trim(),
    );
  }, [initialDeployment, repo, modelName, activeTab, scriptSource, notebookJson, scriptRequirements, scriptEnvVars, notebookRequirements, notebookEnvVars]);

  const requestClose = () => {
    if (isDirty) {
      setConfirmDiscard(true);
    } else {
      onClose();
    }
  };

  return (
    <>
    <Dialog
      open={isOpen}
      onOpenChange={(open) => {
        if (!open) requestClose();
      }}
    >
      <DialogContent
        className="sm:max-w-[540px] max-h-[90vh] overflow-y-auto border-border bg-card shadow-xl shadow-black/20"
        data-testid="modal-deploy"
        onPointerDownOutside={(e) => {
          if (isDirty) {
            e.preventDefault();
            setConfirmDiscard(true);
          }
        }}
        onEscapeKeyDown={(e) => {
          if (isDirty) {
            e.preventDefault();
            setConfirmDiscard(true);
          }
        }}
      >
        <DialogHeader>
          <DialogTitle className="text-foreground flex items-center gap-2">
            {initialDeployment ? (
              <>
                <RotateCcw className="w-5 h-5 text-primary" />
                Redeploy Workload
              </>
            ) : (
              <>
                <Layers className="w-5 h-5 text-primary" />
                Deploy Workload
              </>
            )}
          </DialogTitle>
          <DialogDescription>
            {initialDeployment
              ? `Re-configure and launch workload on an available Kaggle account.`
              : `Configure and deploy a model, Python script, or Jupyter notebook.`}
          </DialogDescription>
        </DialogHeader>

        {/* Target Account Selector */}
        <div className="space-y-1.5 pt-1">
          <Label htmlFor="deploy-account" className="text-foreground text-xs">Target Kaggle Account</Label>
          <Select value={selectedAccountId} onValueChange={setSelectedAccountId}>
            <SelectTrigger
              id="deploy-account"
              className="w-full h-9 border-border bg-background text-xs text-foreground font-mono"
              data-testid="select-target-account"
            >
              <SelectValue placeholder="Select an account" />
            </SelectTrigger>
            <SelectContent>
              {accounts.map((acc: any) => {
                const label = getAccountDeploymentLabel(acc);
                const full = isAccountAtCapacity(acc);
                return (
                  <SelectItem key={acc.username} value={acc.username} disabled={full} className="font-mono text-xs">
                    {acc.username} — {label} — {(acc.gpu_quota_remaining_seconds / 3600).toFixed(1)}h GPU remaining{full ? ' (Full)' : ''}
                  </SelectItem>
                );
              })}
            </SelectContent>
          </Select>
          {isSelectedAccountFull && !isBulkDeploy && (
            <p className="text-[11px] text-destructive-text flex items-center gap-1 font-mono mt-1" role="alert">
              <AlertCircle className="w-3 h-3 shrink-0" />
              Account has reached its deployment limit ({getAccountDeploymentLabel(selectedAccount)}). Choose another account or increase the limit in Settings.
            </p>
          )}
        </div>

        {/* Workload Type Switcher */}
        <div role="tablist" aria-label="Workload type" className="grid grid-cols-3 gap-1 bg-muted/60 p-1 rounded-lg border border-border/40 mt-1">
          <button
            type="button"
            role="tab"
            id="deploy-tab-model"
            aria-selected={activeTab === 'model'}
            onClick={() => setActiveTab('model')}
            className={cn(
              'flex items-center justify-center gap-1.5 py-1.5 text-xs font-medium rounded-md transition-all focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
              activeTab === 'model'
                ? 'bg-background text-foreground shadow-sm'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            <Layers className="w-3.5 h-3.5" />
            LLM Model
          </button>
          <button
            type="button"
            role="tab"
            id="deploy-tab-script"
            aria-selected={activeTab === 'script'}
            onClick={() => setActiveTab('script')}
            className={cn(
              'flex items-center justify-center gap-1.5 py-1.5 text-xs font-medium rounded-md transition-all focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
              activeTab === 'script'
                ? 'bg-background text-foreground shadow-sm'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            <FileCode className="w-3.5 h-3.5" />
            Python Script
          </button>
          <button
            type="button"
            role="tab"
            id="deploy-tab-notebook"
            aria-selected={activeTab === 'notebook'}
            onClick={() => setActiveTab('notebook')}
            className={cn(
              'flex items-center justify-center gap-1.5 py-1.5 text-xs font-medium rounded-md transition-all focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
              activeTab === 'notebook'
                ? 'bg-background text-foreground shadow-sm'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            <Upload className="w-3.5 h-3.5" />
            Notebook (.ipynb)
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 pt-2">
          {/* TAB 1: MODEL */}
          {activeTab === 'model' && (
            <div role="tabpanel" id="deploy-panel-model" aria-labelledby="deploy-tab-model" className="space-y-3.5">
              <div className="space-y-1.5">
                <Label htmlFor="deploy-repo" className="text-foreground text-xs">HuggingFace Repo ID</Label>
                <Input
                  id="deploy-repo"
                  placeholder="e.g. Qwen/Qwen3-8B-GGUF"
                  value={repo}
                  onChange={(e) => setRepo(e.target.value)}
                  className="bg-background font-mono text-xs border-border"
                  data-testid="input-repo"
                />
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <Label className="text-foreground text-xs">Model File (.gguf)</Label>
                  {isFetchingFiles && (
                    <span className="flex items-center gap-1 text-[10px] text-muted-foreground">
                      <Loader2 className="w-3 h-3 animate-spin" /> Fetching…
                    </span>
                  )}
                </div>

                <ModelFilePicker
                  files={modelCandidates}
                  value={modelFile}
                  onChange={setModelFile}
                  disabled={pickerDisabled || modelCandidates.length === 0}
                  isLoading={isFetchingFiles}
                  placeholder={pickerPlaceholder}
                />
              </div>

              {mmprojCandidates.length > 0 && (
                <div className="space-y-1.5 p-2.5 rounded-lg border border-primary/20 bg-primary/5">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-1.5">
                      <Eye className="w-3.5 h-3.5 text-primary" />
                      <Label className="text-foreground text-xs font-medium">Vision Projector (MMPROJ)</Label>
                    </div>
                  </div>
                  <ModelFilePicker
                    files={mmprojCandidates}
                    value={mmprojFile}
                    onChange={setMmprojFile}
                    disabled={pickerDisabled}
                    isLoading={isFetchingFiles}
                    placeholder="None (Text Only)"
                  />
                </div>
              )}

              <div className="space-y-1.5">
                <Label htmlFor="deploy-model-name" className="text-foreground text-xs">Deployment Name (optional)</Label>
                <Input
                  id="deploy-model-name"
                  placeholder={modelFile ? defaultModelName(modelFile) : 'My model'}
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  className="bg-background text-xs border-border"
                />
              </div>

              <LlamaConfigFields value={llamaConfig} onChange={setLlamaConfig} />
            </div>
          )}

          {/* TAB 2: PYTHON SCRIPT */}
          {activeTab === 'script' && (
            <div role="tabpanel" id="deploy-panel-script" aria-labelledby="deploy-tab-script" className="space-y-3.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="deploy-script-source" className="text-foreground text-xs">Python Script Source (.py)</Label>
                <label className="cursor-pointer text-[11px] font-medium text-primary hover:underline flex items-center gap-1">
                  <Upload className="w-3 h-3" /> Upload .py file
                  <input type="file" accept=".py" className="hidden" onChange={handleScriptFileUpload} />
                </label>
              </div>

              <Textarea
                id="deploy-script-source"
                value={scriptSource}
                onChange={(e) => setScriptSource(e.target.value)}
                placeholder="# Enter Python script here..."
                rows={7}
                className="min-h-[160px] rounded-md border-border bg-background p-2.5 font-mono text-xs text-foreground focus-visible:ring-ring"
              />

              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1.5">
                  <Label htmlFor="deploy-script-name" className="text-foreground text-xs">Workload Name</Label>
                  <Input
                    id="deploy-script-name"
                    value={scriptName}
                    onChange={(e) => setScriptName(e.target.value)}
                    className="bg-background text-xs border-border"
                  />
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="deploy-script-reqs" className="text-foreground text-xs">Pip Dependencies (comma separated)</Label>
                  <Input
                    id="deploy-script-reqs"
                    placeholder="e.g. pandas, requests, torch"
                    value={scriptRequirements}
                    onChange={(e) => setScriptRequirements(e.target.value)}
                    className="bg-background text-xs border-border font-mono"
                  />
                </div>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="deploy-script-env" className="text-foreground text-xs">Environment Variables (KEY=VALUE per line)</Label>
                <Textarea
                  id="deploy-script-env"
                  value={scriptEnvVars}
                  onChange={(e) => setScriptEnvVars(e.target.value)}
                  placeholder="API_KEY=xyz&#10;BATCH_SIZE=32"
                  rows={2}
                  className="min-h-[60px] rounded-md border-border bg-background p-2 font-mono text-xs text-foreground focus-visible:ring-ring"
                />
              </div>
            </div>
          )}

          {/* TAB 3: NOTEBOOK */}
          {activeTab === 'notebook' && (
            <div role="tabpanel" id="deploy-panel-notebook" aria-labelledby="deploy-tab-notebook" className="space-y-3.5">
              <div className="space-y-1.5">
                <Label htmlFor="deploy-notebook-file" className="text-foreground text-xs">Upload Jupyter Notebook (.ipynb)</Label>
                <div className="flex items-center gap-2">
                  <Input
                    id="deploy-notebook-file"
                    type="file"
                    accept=".ipynb"
                    onChange={handleNotebookFileUpload}
                    className="bg-background text-xs border-border"
                  />
                </div>
                {notebookFileName && (
                  <p className="text-[11px] text-green-400 font-mono flex items-center gap-1 mt-1">
                    <Check className="w-3 h-3" /> Loaded {notebookFileName} ({notebookJson?.cells?.length || 0} cells)
                  </p>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1.5">
                  <Label htmlFor="deploy-notebook-name" className="text-foreground text-xs">Workload Name</Label>
                  <Input
                    id="deploy-notebook-name"
                    value={notebookName}
                    onChange={(e) => setNotebookName(e.target.value)}
                    className="bg-background text-xs border-border"
                  />
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="deploy-notebook-reqs" className="text-foreground text-xs">Extra Pip Packages</Label>
                  <Input
                    id="deploy-notebook-reqs"
                    placeholder="e.g. matplotlib, scipy"
                    value={notebookRequirements}
                    onChange={(e) => setNotebookRequirements(e.target.value)}
                    className="bg-background text-xs border-border font-mono"
                  />
                </div>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="deploy-notebook-env" className="text-foreground text-xs">Environment Variables (KEY=VALUE per line)</Label>
                <Textarea
                  id="deploy-notebook-env"
                  value={notebookEnvVars}
                  onChange={(e) => setNotebookEnvVars(e.target.value)}
                  placeholder="MODE=train&#10;DEBUG=1"
                  rows={2}
                  className="min-h-[60px] rounded-md border-border bg-background p-2 font-mono text-xs text-foreground focus-visible:ring-ring"
                />
              </div>
            </div>
          )}

          {/* ACCELERATOR HARDWARE SELECTOR (Shown ONLY for Script & Notebook) */}
          {activeTab !== 'model' && (
            <div className="p-3 rounded-lg border border-border/70 bg-muted/30 space-y-2">
              <div className="flex items-center justify-between">
                <div className="space-y-0.5">
                  <Label className="text-foreground text-xs font-medium flex items-center gap-1.5">
                    <Cpu className="w-3.5 h-3.5 text-primary" />
                    Hardware Accelerator
                  </Label>
                  <p className="text-[10px] text-muted-foreground">
                    {enableGpu
                      ? 'Runs on Nvidia Tesla GPU (consumes weekly GPU quota).'
                      : 'Runs in CPU-only container (does not consume GPU quota).'}
                  </p>
                </div>
                <div className="flex items-center rounded-md bg-background border border-border p-0.5" role="group" aria-label="Hardware accelerator">
                  <button
                    type="button"
                    aria-pressed={enableGpu}
                    onClick={() => setEnableGpu(true)}
                    className={cn(
                      'px-2.5 py-1 text-xs font-medium rounded transition-all focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
                      enableGpu
                        ? 'bg-primary text-primary-foreground shadow-sm'
                        : 'text-muted-foreground hover:text-foreground',
                    )}
                  >
                    GPU
                  </button>
                  <button
                    type="button"
                    aria-pressed={!enableGpu}
                    onClick={() => setEnableGpu(false)}
                    className={cn(
                      'px-2.5 py-1 text-xs font-medium rounded transition-all focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring',
                      !enableGpu
                        ? 'bg-primary text-primary-foreground shadow-sm'
                        : 'text-muted-foreground hover:text-foreground',
                    )}
                  >
                    CPU Only
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* PERSISTENT & EXECUTION SETTINGS (Common) */}
          <div className="p-3 rounded-lg border border-border/70 bg-muted/30 space-y-3">
            <div className="flex items-center justify-between">
              <div className="space-y-0.5">
                <Label htmlFor="deploy-persistent" className="text-foreground text-xs font-medium flex items-center gap-1.5">
                  <Repeat className="w-3.5 h-3.5 text-blue-400" />
                  Persistent Deployment (Auto-Rotation)
                </Label>
                <p className="text-[10px] text-muted-foreground">
                  Continuously rotates sessions before the {sessionLimitHours}-hour limit expires across available accounts.
                </p>
              </div>
              <Switch
                id="deploy-persistent"
                checked={isPersistent}
                onCheckedChange={setIsPersistent}
              />
            </div>

            {isPersistent && (
              <div className="pt-2 border-t border-border/40 grid grid-cols-2 gap-2 text-xs">
                <div className="space-y-1">
                  <Label htmlFor="deploy-rotation" className="text-[10px] text-muted-foreground">Rotation Strategy</Label>
                  <Select
                    value={rotationStrategy}
                    onValueChange={(v) => setRotationStrategy(v as 'drain' | 'stop_then_start')}
                  >
                    <SelectTrigger id="deploy-rotation" className="w-full h-8 bg-background border-border text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="drain">Drain (Zero-Downtime Overlap)</SelectItem>
                      <SelectItem value="stop_then_start">Stop-Then-Start (Cold)</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>
            )}

            <div className="flex items-center justify-between pt-1 border-t border-border/40">
              <div className="space-y-0.5">
                <Label htmlFor="deploy-keepalive" className="text-foreground text-xs font-medium flex items-center gap-1.5">
                  <Activity className="w-3.5 h-3.5 text-emerald-400" />
                  Keep Alive Daemons
                </Label>
                <p className="text-[10px] text-muted-foreground">
                  Keeps container running after script/notebook execution completes.
                </p>
              </div>
              <Switch
                id="deploy-keepalive"
                checked={keepAlive}
                onCheckedChange={setKeepAlive}
              />
            </div>

            <div className="flex items-center justify-between pt-1 border-t border-border/40">
              <div className="space-y-0.5">
                <Label htmlFor="deploy-public" className="text-foreground text-xs font-medium flex items-center gap-1.5">
                  <Globe className="w-3.5 h-3.5 text-sky-400" />
                  Public Deployment
                  {isPublic === null && orchestratorSettingsLoading && (
                    <Loader2 className="w-3 h-3 animate-spin text-muted-foreground" />
                  )}
                </Label>
                <p className="text-[10px] text-muted-foreground">
                  {isPublic === null && orchestratorSettingsLoading
                    ? 'Loading default visibility...'
                    : 'Make the Kaggle notebook publicly visible.'}
                </p>
              </div>
              <Switch
                id="deploy-public"
                checked={isPublic ?? false}
                disabled={isPublic === null && orchestratorSettingsLoading}
                onCheckedChange={(v) => {
                  publicVisibilityTouchedRef.current = true;
                  setIsPublic(v);
                }}
              />
            </div>

            <div className="pt-2 border-t border-border/40 space-y-1.5">
              <div className="space-y-0.5">
                <Label htmlFor="deploy-count" className="text-foreground text-xs font-medium flex items-center gap-1.5">
                  <Hash className="w-3.5 h-3.5 text-violet-400" />
                  Deployment Count
                </Label>
                <p className="text-[10px] text-muted-foreground">
                  How many deployments of this configuration to create. Values above 1 are
                  spread across available Kaggle accounts.
                </p>
              </div>
              <Input
                id="deploy-count"
                type="number"
                min={1}
                max={100}
                step={1}
                value={deploymentCount}
                onChange={(e) => setDeploymentCount(e.target.value)}
                className="bg-background text-xs border-border font-mono w-24"
                data-testid="input-deployment-count"
              />
              {isBulkDeploy && (
                <p
                  className="text-[10px] text-amber-400 flex items-center gap-1 font-mono"
                  data-testid="text-bulk-deploy-note"
                  role="status"
                >
                  <AlertCircle className="w-3 h-3 shrink-0" />
                  {deploymentCountValue} copies will be spread across accounts — the target
                  account above is ignored.
                </p>
              )}
            </div>
          </div>

          {/* Form Actions */}
          <div className="flex justify-end gap-2 pt-2">
            <Button type="button" variant="outline" size="sm" onClick={requestClose}>
              Cancel
            </Button>
            <Button type="submit" size="sm" disabled={isSubmitDisabled}>
              {(createDeployment.isPending || bulkDeploy.isPending) && (
                <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
              )}
              {initialDeployment ? 'Redeploy' : 'Deploy'} {activeTab === 'model' ? 'Model' : activeTab === 'script' ? 'Script' : 'Notebook'}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>

    <ConfirmDialog
      open={confirmDiscard}
      onOpenChange={setConfirmDiscard}
      title="Discard this configuration?"
      description="You have unsaved workload configuration. Closing will discard it."
      confirmLabel="Discard"
      cancelLabel="Keep editing"
      onConfirm={() => { setConfirmDiscard(false); onClose(); }}
    />
    </>
  );
}
