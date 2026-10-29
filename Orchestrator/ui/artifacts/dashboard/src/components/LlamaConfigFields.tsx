import { useState } from 'react';
import type { DeploymentConfig } from '@workspace/api-client-react';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { ChevronDown, Cpu } from 'lucide-react';
import { cn } from '@/lib/utils';

// ---------------------------------------------------------------------------
// llama-server / worker config form fields.
//
// Controls the per-deployment config override that is written as a partial
// inference_server_config.json in the generated notebook and merged over the
// worker's DEFAULT_CONFIG key-by-key. Only non-default values are emitted.
// The worker launches the native llama-server binary; these map to CLI flags.
// ---------------------------------------------------------------------------

type SplitMode = 'none' | 'layer' | 'row';
type CacheType = 'q4_0' | 'q8_0';

export interface LlamaConfigState {
  enable_embeddings: boolean;
  enable_jev: boolean;
  enable_mtp: boolean;
  spec_draft_n_max?: number | null;
  gpu: {
    split_mode: SplitMode;
    flash_attn: boolean;
    n_ctx: string; // "max" or a number string
    n_batch: string;
    n_ubatch: string;
    n_threads: string;
    n_gpu_layers: string;
    parallel: string;
    tensor_split: string; // comma-separated, empty = auto
    cache_type_k: CacheType | null;
    cache_type_v: CacheType | null;
  };
  vram: {
    min_n_ctx: string;
    oom_shrink_factor: string;
    max_oom_retries: string;
    max_auto_n_ctx: string;
  };
}

export const DEFAULT_LLAMA_CONFIG: LlamaConfigState = {
  enable_embeddings: false,
  enable_jev: false,
  enable_mtp: false,
  spec_draft_n_max: null,
  gpu: {
    split_mode: 'layer',
    flash_attn: true,
    n_ctx: 'max',
    n_batch: '1024',
    n_ubatch: '512',
    n_threads: '0',
    n_gpu_layers: '-1',
    parallel: '1',
    tensor_split: '',
    cache_type_k: null,
    cache_type_v: null,
  },
  vram: {
    min_n_ctx: '256',
    oom_shrink_factor: '0.75',
    max_oom_retries: '4',
    max_auto_n_ctx: '32768',
  },
};

function parseGpuConfig(config?: DeploymentConfig): LlamaConfigState {
  const gpu = (config?.gpu ?? {}) as Record<string, unknown>;
  const vram = (config?.vram_management ?? {}) as Record<string, unknown>;
  return {
    enable_embeddings: Boolean(config?.enable_embeddings),
    enable_jev: Boolean(config?.enable_jev),
    enable_mtp: config?.enable_mtp === true,
    spec_draft_n_max: config?.spec_draft_n_max ?? null,
    gpu: {
      split_mode: ((gpu.split_mode as SplitMode) ?? 'layer'),
      flash_attn: gpu.flash_attn === undefined ? true : Boolean(gpu.flash_attn),
      n_ctx: gpu.n_ctx === undefined ? 'max' : String(gpu.n_ctx),
      n_batch: gpu.n_batch === undefined ? '1024' : String(gpu.n_batch),
      n_ubatch: gpu.n_ubatch === undefined ? '512' : String(gpu.n_ubatch),
      n_threads: gpu.n_threads === undefined ? '0' : String(gpu.n_threads),
      n_gpu_layers: gpu.n_gpu_layers === undefined ? '-1' : String(gpu.n_gpu_layers),
      parallel: gpu.parallel === undefined ? '1' : String(gpu.parallel),
      tensor_split: Array.isArray(gpu.tensor_split) ? gpu.tensor_split.join(',') : '',
      cache_type_k: (gpu.cache_type_k as CacheType) ?? null,
      cache_type_v: (gpu.cache_type_v as CacheType) ?? null,
    },
    vram: {
      min_n_ctx: vram.min_n_ctx === undefined ? '256' : String(vram.min_n_ctx),
      oom_shrink_factor: vram.oom_shrink_factor === undefined ? '0.75' : String(vram.oom_shrink_factor),
      max_oom_retries: vram.max_oom_retries === undefined ? '4' : String(vram.max_oom_retries),
      max_auto_n_ctx: vram.max_auto_n_ctx === undefined ? '32768' : String(vram.max_auto_n_ctx),
    },
  };
}

function intOrUndefined(value: string): number | undefined {
  const parsed = parseInt(value, 10);
  return Number.isNaN(parsed) ? undefined : parsed;
}

/** Build the partial DeploymentConfig from the form state (undefined = unset). */
export function buildConfigFromState(state: LlamaConfigState): DeploymentConfig | undefined {
  const resConfig: DeploymentConfig = {};
  if (state.enable_embeddings) resConfig.enable_embeddings = true;
  if (state.enable_jev) resConfig.enable_jev = true;
  if (state.enable_mtp) {
    resConfig.enable_mtp = true;
    if (typeof state.spec_draft_n_max === 'number') {
      resConfig.spec_draft_n_max = state.spec_draft_n_max;
    }
  }

  const gpu: NonNullable<DeploymentConfig['gpu']> = {};
  if (state.gpu.split_mode !== 'layer') gpu.split_mode = state.gpu.split_mode;
  if (state.gpu.flash_attn !== true) gpu.flash_attn = state.gpu.flash_attn;
  if (state.gpu.n_ctx !== 'max') {
    const parsed = intOrUndefined(state.gpu.n_ctx);
    if (parsed !== undefined) gpu.n_ctx = parsed;
  }
  if (state.gpu.n_batch !== '1024') {
    const parsed = intOrUndefined(state.gpu.n_batch);
    if (parsed !== undefined) gpu.n_batch = parsed;
  }
  if (state.gpu.n_ubatch !== '512') {
    const parsed = intOrUndefined(state.gpu.n_ubatch);
    if (parsed !== undefined) gpu.n_ubatch = parsed;
  }
  if (state.gpu.n_threads !== '0') {
    const parsed = intOrUndefined(state.gpu.n_threads);
    if (parsed !== undefined) gpu.n_threads = parsed;
  }
  if (state.gpu.n_gpu_layers !== '-1') {
    const parsed = intOrUndefined(state.gpu.n_gpu_layers);
    if (parsed !== undefined) gpu.n_gpu_layers = parsed;
  }
  if (state.gpu.parallel !== '1') {
    const parsed = intOrUndefined(state.gpu.parallel);
    if (parsed !== undefined) gpu.parallel = parsed;
  }
  const split = state.gpu.tensor_split
    .split(',')
    .map((s) => parseFloat(s.trim()))
    .filter((n) => !Number.isNaN(n));
  if (split.length > 0) gpu.tensor_split = split;
  if (state.gpu.cache_type_k) gpu.cache_type_k = state.gpu.cache_type_k;
  if (state.gpu.cache_type_v) gpu.cache_type_v = state.gpu.cache_type_v;
  if (Object.keys(gpu).length > 0) resConfig.gpu = gpu;

  const vram: NonNullable<DeploymentConfig['vram_management']> = {};
  if (state.vram.min_n_ctx !== '256') {
    const parsed = intOrUndefined(state.vram.min_n_ctx);
    if (parsed !== undefined) vram.min_n_ctx = parsed;
  }
  if (state.vram.oom_shrink_factor !== '0.75') {
    const parsed = parseFloat(state.vram.oom_shrink_factor);
    if (!Number.isNaN(parsed)) vram.oom_shrink_factor = parsed;
  }
  if (state.vram.max_oom_retries !== '4') {
    const parsed = intOrUndefined(state.vram.max_oom_retries);
    if (parsed !== undefined) vram.max_oom_retries = parsed;
  }
  if (state.vram.max_auto_n_ctx !== '32768') {
    const parsed = intOrUndefined(state.vram.max_auto_n_ctx);
    if (parsed !== undefined) vram.max_auto_n_ctx = parsed;
  }
  if (Object.keys(vram).length > 0) resConfig.vram_management = vram;

  return Object.keys(resConfig).length > 0 ? resConfig : undefined;
}

// ---------------------------------------------------------------------------

interface LlamaConfigFieldsProps {
  value: LlamaConfigState;
  onChange: (v: LlamaConfigState) => void;
  /** True when only one GPU is available (dual-GPU controls are moot). */
  singleGpu?: boolean;
}

function Row({
  label,
  hint,
  description,
  htmlFor,
  children,
}: {
  label: string;
  hint?: string;
  description?: string;
  htmlFor?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={htmlFor} className="text-foreground text-sm">{label}</Label>
        {hint && <span className="text-[11px] text-muted-foreground/70 font-mono">{hint}</span>}
      </div>
      {description && <p className="text-xs text-muted-foreground">{description}</p>}
      {children}
    </div>
  );
}

export function LlamaConfigFields({ value, onChange, singleGpu = false }: LlamaConfigFieldsProps) {
  const [open, setOpen] = useState(false);
  const gpu = value.gpu;
  const vram = value.vram;

  const set = (patch: Partial<LlamaConfigState['gpu']>) =>
    onChange({ ...value, gpu: { ...gpu, ...patch } });
  const setVram = (patch: Partial<LlamaConfigState['vram']>) =>
    onChange({ ...value, vram: { ...vram, ...patch } });

  return (
    <div className="rounded-md border border-border/60 bg-background/40">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-controls="llama-config-panel"
        className="flex w-full items-center justify-between px-3 py-2.5 text-left rounded-md focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        data-testid="toggle-llama-config"
      >
        <span className="flex items-center gap-2 text-sm font-medium text-foreground">
          <Cpu className="w-4 h-4 text-muted-foreground" />
          llama-server / GPU settings
        </span>
        <span className="flex items-center gap-2">
          {!open && (
            <span className="text-[11px] text-muted-foreground font-mono">
              {gpu.split_mode}
              {singleGpu ? '' : ` · ${gpu.n_gpu_layers === '-1' ? 'all-layers' : gpu.n_gpu_layers}`}
              {gpu.n_ctx !== 'max' ? ` · ${gpu.n_ctx}` : ''}
              {gpu.cache_type_k ? ` · TQ:${gpu.cache_type_k.toUpperCase()}` : ''}
              {value.enable_mtp ? ' · MTP' : ''}
            </span>
          )}
          <ChevronDown className={cn('w-4 h-4 text-muted-foreground transition-transform', open && 'rotate-180')} />
        </span>
      </button>

      {open && (
        <div id="llama-config-panel" className="space-y-3.5 border-t border-border/60 px-3 py-3.5">
          {/* Enable Embeddings Toggle */}
          <div className="flex items-center justify-between gap-3 p-2.5 rounded-md border border-amber-500/20 bg-amber-500/5">
            <div>
              <Label className="text-foreground text-sm font-semibold flex items-center gap-1.5 cursor-pointer" htmlFor="switch-enable-embeddings">
                Enable Vector Embeddings
              </Label>
              <p className="text-xs text-muted-foreground mt-0.5">
                Launches llama-server with <code className="font-mono text-[11px] text-amber-400">--embeddings</code> to serve <code className="font-mono text-[11px] text-amber-400">POST /v1/embeddings</code>.
              </p>
            </div>
            <Switch
              id="switch-enable-embeddings"
              checked={value.enable_embeddings}
              onCheckedChange={(v) => onChange({ ...value, enable_embeddings: v })}
              data-testid="switch-enable-embeddings"
            />
          </div>

          {/* Jev / System One decision-model mode */}
          <div className="flex items-center justify-between gap-3 p-2.5 rounded-md border border-teal-500/20 bg-teal-500/5">
            <div>
              <Label className="text-foreground text-sm font-semibold flex items-center gap-1.5 cursor-pointer" htmlFor="switch-enable-jev">
                Enable Jev (System One) mode
              </Label>
              <p className="text-xs text-muted-foreground mt-0.5">
                Launches the worker with Jev / System One enabled to serve <code className="font-mono text-[11px] text-teal-400">POST /v1/systemone</code> for decision models.
              </p>
            </div>
            <Switch
              id="switch-enable-jev"
              checked={value.enable_jev}
              onCheckedChange={(v) => onChange({ ...value, enable_jev: v })}
              data-testid="switch-enable-jev"
            />
          </div>

          {/* Native MTP speculative decoding */}
          <div className="flex items-center justify-between gap-3 p-2.5 rounded-md border border-violet-500/20 bg-violet-500/5">
            <div>
              <Label className="text-foreground text-sm font-semibold flex items-center gap-1.5 cursor-pointer" htmlFor="switch-enable-mtp">
                Native MTP speculative decoding
              </Label>
              <p className="text-xs text-muted-foreground mt-0.5">
                Enables draft model for speculative decoding (<code className="font-mono text-[11px] text-violet-400">--spec-type draft-mtp</code>). Only enable for models with MTP layers.
              </p>
            </div>
            <Switch
              id="switch-enable-mtp"
              checked={value.enable_mtp}
              onCheckedChange={(v) => onChange({ ...value, enable_mtp: v })}
              data-testid="switch-enable-mtp"
            />
          </div>

          {/* MTP Draft N-Max */}
          {value.enable_mtp && (
            <div className="rounded-md border border-violet-500/20 bg-violet-500/5 p-2.5 space-y-2.5">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <Label className="text-foreground text-sm font-semibold flex items-center gap-1.5 cursor-pointer" htmlFor="select-spec-draft-n-max">
                    Draft tokens per step (--spec-draft-n-max)
                  </Label>
                  <p className="text-xs text-muted-foreground mt-0.5">
                    Maximum number of speculative tokens the draft model generates per generation step. Higher values increase speculative throughput but use more VRAM. Recommended: 2-6 tokens.
                  </p>
                </div>
                <Select
                  value={value.spec_draft_n_max ? value.spec_draft_n_max.toString() : 'auto'}
                  onValueChange={(str) => onChange({ ...value, spec_draft_n_max: (str && str !== 'auto') ? parseInt(str, 10) : null })}
                  data-testid="select-spec-draft-n-max"
                >
                  <SelectTrigger id="select-spec-draft-n-max" className="bg-background border-border font-mono text-sm" disabled={!value.enable_mtp}>
                    <SelectValue placeholder="Default (server default)" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="auto" title="Use server default (auto-detected based on model architecture).">Default (auto)</SelectItem>
                    <SelectItem value="1" title="Single-token draft. Conservative, minimal VRAM usage.">1 (single token)</SelectItem>
                    <SelectItem value="2" title="2-token draft. Good balance of speed and VRAM efficiency. Recommended default.">2 (tokens)</SelectItem>
                    <SelectItem value="3" title="3-token draft. Higher throughput, moderate VRAM usage.">3 (tokens)</SelectItem>
                    <SelectItem value="4" title="4-token draft. Maximum speculative acceleration, higher VRAM usage.">4 (tokens)</SelectItem>
                    <SelectItem value="6" title="6-token draft. Maximum speculative tokens. Best for models with strong MTP support.">6 (tokens)</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>
          )}

          {/* KV Cache Quantization */}
          <div className="rounded-md border border-cyan-500/20 bg-cyan-500/5 p-2.5 space-y-2.5">
            <div className="flex items-center justify-between gap-3">
              <div>
                <Label className="text-foreground text-sm font-semibold flex items-center gap-1.5 cursor-pointer" htmlFor="switch-kv-cache">
                  KV Cache Quantization
                </Label>
                <p className="text-xs text-muted-foreground mt-0.5">
                  Quantize the KV cache (<code className="font-mono text-[11px] text-cyan-400">--cache-type-k/-v</code>) to save VRAM with minimal quality loss.{' '}
                  <code className="font-mono text-[11px] text-cyan-400">Q4_0</code> recommended on T4: saves ~75% KV VRAM, only ~4% TPS drop.
                </p>
              </div>
              <Switch
                id="switch-kv-cache"
                checked={gpu.cache_type_k !== null}
                onCheckedChange={(enabled) => {
                  if (enabled) {
                    set({ cache_type_k: 'q4_0', cache_type_v: 'q4_0' });
                  } else {
                    set({ cache_type_k: null, cache_type_v: null });
                  }
                }}
                data-testid="switch-turboquant"
              />
            </div>
            {gpu.cache_type_k !== null && (
              <div className="pt-1">
                <Label htmlFor="select-turboquant-level" className="text-foreground text-xs mb-1 block">Quantization level</Label>
                <Select
                  value={gpu.cache_type_k ?? 'q4_0'}
                  onValueChange={(v) => set({ cache_type_k: v as CacheType, cache_type_v: v as CacheType })}
                >
                  <SelectTrigger id="select-turboquant-level" className="bg-background border-border font-mono text-sm" data-testid="select-turboquant-level">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="q4_0" title="4-bit quantized KV cache. Best on Turing (T4) GPUs: ~4% TPS drop, 75% KV VRAM saved.">
                      Q4_0 (4-bit, recommended)
                    </SelectItem>
                    <SelectItem value="q8_0" title="8-bit quantized KV cache. Avoid on T4: higher TPS penalty. Better for Ampere+ GPUs.">
                      Q8_0 (8-bit)
                    </SelectItem>
                  </SelectContent>
                </Select>
              </div>
            )}
          </div>

          <Row
            label="Split mode"
            hint="--split-mode"
            htmlFor="llama-split-mode"
            description="How the model is split across GPUs. LAYER is the safe default on Turing (T4); ROW requires split-buffer support (Ampere+) and fails on T4. NONE forces a single GPU."
          >
            <Select
              value={gpu.split_mode}
              onValueChange={(v) => set({ split_mode: v as SplitMode })}
              disabled={singleGpu}
            >
              <SelectTrigger id="llama-split-mode" className="bg-background border-border font-mono text-sm" data-testid="select-split-mode">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="row" title="Split rows across GPUs (requires split-buffer support; not available on T4)">
                  ROW
                </SelectItem>
                <SelectItem value="layer" title="Split whole layers across GPUs">
                  LAYER
                </SelectItem>
                <SelectItem value="none" title="Single GPU (no split)">
                  NONE
                </SelectItem>
              </SelectContent>
            </Select>
          </Row>

          <Row label="Flash attention" hint="--flash-attn on" htmlFor="llama-flash-attn">
            <Switch
              id="llama-flash-attn"
              checked={gpu.flash_attn}
              onCheckedChange={(v) => set({ flash_attn: v })}
              data-testid="switch-flash-attn"
            />
          </Row>

          <Row label="Context window (n_ctx)" hint='"max" = auto from OOM cap' htmlFor="llama-n-ctx">
            <Input
              id="llama-n-ctx"
              value={gpu.n_ctx}
              onChange={(e) => set({ n_ctx: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              placeholder="max"
              data-testid="input-n-ctx"
            />
          </Row>

          <Row label="Batch size (n_batch)" hint="--batch-size" htmlFor="llama-n-batch">
            <Input
              id="llama-n-batch"
              type="number"
              value={gpu.n_batch}
              onChange={(e) => set({ n_batch: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              data-testid="input-n-batch"
            />
          </Row>

          <Row label="Micro-batch size (n_ubatch)" hint="--ubatch-size" htmlFor="llama-n-ubatch">
            <Input
              id="llama-n-ubatch"
              type="number"
              value={gpu.n_ubatch}
              onChange={(e) => set({ n_ubatch: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              data-testid="input-n-ubatch"
            />
          </Row>

          <Row label="GPU layers (n_gpu_layers)" hint="-1 = all" htmlFor="llama-n-gpu-layers">
            <Input
              id="llama-n-gpu-layers"
              type="number"
              value={gpu.n_gpu_layers}
              onChange={(e) => set({ n_gpu_layers: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              data-testid="input-n-gpu-layers"
            />
          </Row>

          <Row label="CPU threads (n_threads)" hint="0 = auto" htmlFor="llama-n-threads">
            <Input
              id="llama-n-threads"
              type="number"
              value={gpu.n_threads}
              onChange={(e) => set({ n_threads: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              data-testid="input-n-threads"
            />
          </Row>

          <Row label="Parallel slots (parallel)" hint="1 = strict cancellation" htmlFor="llama-parallel">
            <Input
              id="llama-parallel"
              type="number"
              value={gpu.parallel}
              onChange={(e) => set({ parallel: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              data-testid="input-parallel"
            />
          </Row>

          <Row label="Tensor split ratios" hint="e.g. 0.5, 0.5; empty = auto" htmlFor="llama-tensor-split">
            <Input
              id="llama-tensor-split"
              value={gpu.tensor_split}
              onChange={(e) => set({ tensor_split: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              placeholder="0.5, 0.5"
              data-testid="input-tensor-split"
            />
          </Row>

          {/* OOM / context-shrink policy */}
          <div className="rounded-md border border-orange-500/20 bg-orange-500/5 p-2.5 space-y-3">
            <div>
              <Label className="text-foreground text-sm font-semibold">Resource OOM policy</Label>
              <p className="text-xs text-muted-foreground mt-0.5">
                Controls how the worker shrinks context and retries when llama-server runs out of memory at startup.
              </p>
            </div>
            <Row label="Max auto context (max_auto_n_ctx)" hint="starting n_ctx for 'max'" htmlFor="llama-max-auto-n-ctx">
              <Input
                id="llama-max-auto-n-ctx"
                type="number"
                value={vram.max_auto_n_ctx}
                onChange={(e) => setVram({ max_auto_n_ctx: e.target.value })}
                className="bg-background font-mono text-sm border-border"
                data-testid="input-max-auto-n-ctx"
              />
            </Row>
            <Row label="Minimum context (min_n_ctx)" hint="OOM shrink floor" htmlFor="llama-min-n-ctx">
              <Input
                id="llama-min-n-ctx"
                type="number"
                value={vram.min_n_ctx}
                onChange={(e) => setVram({ min_n_ctx: e.target.value })}
                className="bg-background font-mono text-sm border-border"
                data-testid="input-min-n-ctx"
              />
            </Row>
            <Row label="OOM shrink factor" hint="per retry, e.g. 0.75" htmlFor="llama-oom-shrink-factor">
              <Input
                id="llama-oom-shrink-factor"
                type="number"
                step="0.05"
                value={vram.oom_shrink_factor}
                onChange={(e) => setVram({ oom_shrink_factor: e.target.value })}
                className="bg-background font-mono text-sm border-border"
                data-testid="input-oom-shrink-factor"
              />
            </Row>
            <Row label="Max OOM retries" hint="before giving up" htmlFor="llama-max-oom-retries">
              <Input
                id="llama-max-oom-retries"
                type="number"
                value={vram.max_oom_retries}
                onChange={(e) => setVram({ max_oom_retries: e.target.value })}
                className="bg-background font-mono text-sm border-border"
                data-testid="input-max-oom-retries"
              />
            </Row>
          </div>
        </div>
      )}
    </div>
  );
}

export { parseGpuConfig };