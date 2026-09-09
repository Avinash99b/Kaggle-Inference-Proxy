import { useState, useEffect } from 'react';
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
// llama.cpp / worker config form fields.
//
// Controls the per-deployment config override that gets written as a partial
// inference_server_config.json in the generated notebook and merged over the
// worker's DEFAULT_CONFIG key-by-key. Only non-default values are emitted.
// ---------------------------------------------------------------------------

export interface LlamaConfigState {
  enable_embeddings: boolean;
  gpu: {
    attempt_dual_gpu_split: boolean;
    split_mode: 'tensor' | 'layer' | 'auto';
    flash_attn: boolean;
    force_cublas: boolean;
    offload_kqv: boolean;
    use_mmap: boolean;
    n_ctx: string; // "max" or a number string
    n_batch: string;
    n_threads: string;
    n_gpu_layers: string;
    tensor_split: string; // comma-separated, empty = auto
    // TurboQuant KV cache quantization.
    // null/undefined = disabled (FP16 default).
    // "q4_0" = 4-bit (recommended on T4: ~4% TPS drop, 75% KV VRAM saved).
    // "q8_0" = 8-bit (avoid on T4: 26% TPS penalty).
    cache_type_k: string | null;
    cache_type_v: string | null;
  };
}

export const DEFAULT_LLAMA_CONFIG: LlamaConfigState = {
  enable_embeddings: false,
  gpu: {
    attempt_dual_gpu_split: true,
    split_mode: 'tensor',
    flash_attn: true,
    force_cublas: true,
    offload_kqv: true,
    use_mmap: true,
    n_ctx: 'max',
    n_batch: '1024',
    n_threads: '0',
    n_gpu_layers: '-1',
    tensor_split: '',
    cache_type_k: null,
    cache_type_v: null,
  },
};

function parseGpuConfig(config?: DeploymentConfig): LlamaConfigState {
  const gpu = config?.gpu ?? {};
  return {
    enable_embeddings: Boolean(config?.enable_embeddings),
    gpu: {
      attempt_dual_gpu_split: gpu.attempt_dual_gpu_split ?? true,
      split_mode: gpu.split_mode ?? 'tensor',
      flash_attn: gpu.flash_attn ?? true,
      force_cublas: gpu.force_cublas ?? true,
      offload_kqv: gpu.offload_kqv ?? true,
      use_mmap: gpu.use_mmap ?? true,
      n_ctx: gpu.n_ctx === undefined ? 'max' : String(gpu.n_ctx),
      n_batch: gpu.n_batch === undefined ? '1024' : String(gpu.n_batch),
      n_threads: gpu.n_threads === undefined ? '0' : String(gpu.n_threads),
      n_gpu_layers: gpu.n_gpu_layers === undefined ? '-1' : String(gpu.n_gpu_layers),
      tensor_split: gpu.tensor_split?.join(',') ?? '',
      cache_type_k: gpu.cache_type_k ?? null,
      cache_type_v: gpu.cache_type_v ?? null,
    },
  };
}

/** Build the partial DeploymentConfig from the form state (undefined = unset). */
export function buildConfigFromState(state: LlamaConfigState): DeploymentConfig | undefined {
  const resConfig: DeploymentConfig = {};
  if (state.enable_embeddings) {
    resConfig.enable_embeddings = true;
  }
  const gpu: NonNullable<DeploymentConfig['gpu']> = {};
  if (state.gpu.attempt_dual_gpu_split !== true) gpu.attempt_dual_gpu_split = state.gpu.attempt_dual_gpu_split;
  if (state.gpu.split_mode !== 'tensor') gpu.split_mode = state.gpu.split_mode;
  if (state.gpu.flash_attn !== true) gpu.flash_attn = state.gpu.flash_attn;
  if (state.gpu.force_cublas !== true) gpu.force_cublas = state.gpu.force_cublas;
  if (state.gpu.offload_kqv !== true) gpu.offload_kqv = state.gpu.offload_kqv;
  if (state.gpu.use_mmap !== true) gpu.use_mmap = state.gpu.use_mmap;
  if (state.gpu.n_ctx !== 'max') {
    const parsed = parseInt(state.gpu.n_ctx, 10);
    if (!Number.isNaN(parsed)) gpu.n_ctx = parsed;
  }
  if (state.gpu.n_batch !== '1024') {
    const parsed = parseInt(state.gpu.n_batch, 10);
    if (!Number.isNaN(parsed)) gpu.n_batch = parsed;
  }
  if (state.gpu.n_threads !== '0') {
    const parsed = parseInt(state.gpu.n_threads, 10);
    if (!Number.isNaN(parsed)) gpu.n_threads = parsed;
  }
  if (state.gpu.n_gpu_layers !== '-1') {
    const parsed = parseInt(state.gpu.n_gpu_layers, 10);
    if (!Number.isNaN(parsed)) gpu.n_gpu_layers = parsed;
  }
  const split = state.gpu.tensor_split
    .split(',')
    .map((s) => parseFloat(s.trim()))
    .filter((n) => !Number.isNaN(n));
  if (split.length > 0) gpu.tensor_split = split;

  // TurboQuant KV cache quantization: only emit when enabled (non-null).
  if (state.gpu.cache_type_k) gpu.cache_type_k = state.gpu.cache_type_k as NonNullable<typeof gpu.cache_type_k>;
  if (state.gpu.cache_type_v) gpu.cache_type_v = state.gpu.cache_type_v as NonNullable<typeof gpu.cache_type_v>;

  if (Object.keys(gpu).length > 0) resConfig.gpu = gpu;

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
  children,
}: {
  label: string;
  hint?: string;
  description?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <Label className="text-foreground text-sm">{label}</Label>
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

  const set = (patch: Partial<LlamaConfigState['gpu']>) =>
    onChange({ ...value, gpu: { ...gpu, ...patch } });

  return (
    <div className="rounded-md border border-border/60 bg-background/40">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-3 py-2.5 text-left"
        data-testid="toggle-llama-config"
      >
        <span className="flex items-center gap-2 text-sm font-medium text-foreground">
          <Cpu className="w-4 h-4 text-muted-foreground" />
          llama.cpp / GPU settings
        </span>
        <span className="flex items-center gap-2">
          {!open && (
            <span className="text-[11px] text-muted-foreground font-mono">
              {gpu.split_mode}
              {singleGpu ? '' : ` · ${gpu.attempt_dual_gpu_split ? 'dual-GPU' : 'single'}`}
              {gpu.n_ctx !== 'max' ? ` · ${gpu.n_ctx}` : ''}
              {gpu.cache_type_k ? ` · TQ:${gpu.cache_type_k.toUpperCase()}` : ''}
            </span>
          )}
          <ChevronDown className={cn('w-4 h-4 text-muted-foreground transition-transform', open && 'rotate-180')} />
        </span>
      </button>

      {open && (
        <div className="space-y-3.5 border-t border-border/60 px-3 py-3.5">
          {/* Enable Embeddings Toggle */}
          <div className="flex items-center justify-between gap-3 p-2.5 rounded-md border border-amber-500/20 bg-amber-500/5">
            <div>
              <Label className="text-foreground text-sm font-semibold flex items-center gap-1.5 cursor-pointer" htmlFor="switch-enable-embeddings">
                Enable Vector Embeddings
              </Label>
              <p className="text-xs text-muted-foreground mt-0.5">
                Loads model with <code className="font-mono text-[11px] text-amber-400">ENABLE_EMBEDDINGS="1"</code> to serve <code className="font-mono text-[11px] text-amber-400">POST /v1/embeddings</code> API calls.
              </p>
            </div>
            <Switch
              id="switch-enable-embeddings"
              checked={value.enable_embeddings}
              onCheckedChange={(v) => onChange({ ...value, enable_embeddings: v })}
              data-testid="switch-enable-embeddings"
            />
          </div>

          {/* TurboQuant KV Cache Quantization */}
          <div className="rounded-md border border-cyan-500/20 bg-cyan-500/5 p-2.5 space-y-2.5">
            <div className="flex items-center justify-between gap-3">
              <div>
                <Label className="text-foreground text-sm font-semibold flex items-center gap-1.5 cursor-pointer" htmlFor="switch-turboquant">
                  TurboQuant KV Cache
                </Label>
                <p className="text-xs text-muted-foreground mt-0.5">
                  Quantize the KV cache to save VRAM with minimal quality loss.{' '}
                  <code className="font-mono text-[11px] text-cyan-400">Q4_0</code> recommended on T4: saves ~75% KV VRAM, only ~4% TPS drop, 0% quality loss.
                </p>
              </div>
              <Switch
                id="switch-turboquant"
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
                <Label className="text-foreground text-xs mb-1 block">Quantization level</Label>
                <Select
                  value={gpu.cache_type_k ?? 'q4_0'}
                  onValueChange={(v) => set({ cache_type_k: v, cache_type_v: v })}
                >
                  <SelectTrigger className="bg-background border-border font-mono text-sm" data-testid="select-turboquant-level">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="q4_0" title="4-bit quantized KV cache. Best on Turing (T4) GPUs: ~4% TPS drop, 75% KV VRAM saved, 0% quality loss.">
                      Q4_0 (4-bit, recommended)
                    </SelectItem>
                    <SelectItem value="q8_0" title="8-bit quantized KV cache. Avoid on T4: 26% TPS penalty. Better for Ampere+ GPUs.">
                      Q8_0 (8-bit)
                    </SelectItem>
                  </SelectContent>
                </Select>
                <p className="text-[11px] text-muted-foreground mt-1">
                  {gpu.cache_type_k === 'q4_0'
                    ? 'Saves ~3.2 GB VRAM at 262K ctx. ~48.7 TPS (vs 50.7 FP16). Zero quality loss on retrieval benchmarks.'
                    : 'Saves ~1.7 GB VRAM at 262K ctx. ~37.3 TPS (vs 50.7 FP16). Avoid on Turing T4 due to dequantization overhead.'}
                </p>
              </div>
            )}
          </div>

          {/* Dual GPU / tensor parallelism */}
          <div className="flex items-center justify-between gap-3">
            <div>
              <Label className="text-foreground text-sm">Use both GPUs</Label>
              <p className="text-xs text-muted-foreground">
                Split across all detected GPUs when available.
              </p>
            </div>
            <Switch
              checked={gpu.attempt_dual_gpu_split}
              onCheckedChange={(v) => set({ attempt_dual_gpu_split: v })}
              disabled={singleGpu}
              data-testid="switch-dual-gpu"
            />
          </div>

          <Row
            label="Tensor parallelism"
            hint="split mode"
            description="Controls how model layers are split across GPUs. TENSOR is fastest on dual-T4 setups."
          >
            <Select
              value={gpu.split_mode}
              onValueChange={(v) =>
                set({ split_mode: v as LlamaConfigState['gpu']['split_mode'] })
              }
              disabled={!gpu.attempt_dual_gpu_split}
            >
              <SelectTrigger className="bg-background border-border font-mono text-sm" data-testid="select-split-mode">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="tensor" title="Split tensors across GPUs (fastest, ~2× LAYER on dual-T4)">
                  TENSOR
                </SelectItem>
                <SelectItem value="layer" title="Split whole layers across GPUs">
                  LAYER
                </SelectItem>
                <SelectItem value="auto" title="Try TENSOR, fall back to LAYER">
                  AUTO
                </SelectItem>
              </SelectContent>
            </Select>
          </Row>

          <Row label="Flash attention" hint="llama.cpp">
            <Switch
              checked={gpu.flash_attn}
              onCheckedChange={(v) => set({ flash_attn: v })}
              data-testid="switch-flash-attn"
            />
          </Row>

          <Row label="Force CUBLAS" hint="GGML_CUDA_FORCE_CUBLAS=1">
            <Switch
              checked={gpu.force_cublas}
              onCheckedChange={(v) => set({ force_cublas: v })}
              data-testid="switch-force-cublas"
            />
          </Row>

          <Row label="Offload KQV" hint="offload_kqv=True">
            <Switch
              checked={gpu.offload_kqv}
              onCheckedChange={(v) => set({ offload_kqv: v })}
              data-testid="switch-offload-kqv"
            />
          </Row>

          <Row label="Use mmap" hint="use_mmap=True">
            <Switch
              checked={gpu.use_mmap}
              onCheckedChange={(v) => set({ use_mmap: v })}
              data-testid="switch-use-mmap"
            />
          </Row>

          <Row label="Context window (n_ctx)" hint='"max" = GGUF train ctx'>
            <Input
              value={gpu.n_ctx}
              onChange={(e) => set({ n_ctx: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              placeholder="max"
              data-testid="input-n-ctx"
            />
          </Row>

          <Row label="Batch size (n_batch)">
            <Input
              type="number"
              value={gpu.n_batch}
              onChange={(e) => set({ n_batch: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              data-testid="input-n-batch"
            />
          </Row>

          <Row label="GPU layers (n_gpu_layers)" hint="-1 = all">
            <Input
              type="number"
              value={gpu.n_gpu_layers}
              onChange={(e) => set({ n_gpu_layers: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              data-testid="input-n-gpu-layers"
            />
          </Row>

          <Row label="CPU threads (n_threads)" hint="0 = auto">
            <Input
              type="number"
              value={gpu.n_threads}
              onChange={(e) => set({ n_threads: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              data-testid="input-n-threads"
            />
          </Row>

          <Row label="Tensor split ratios" hint="e.g. 0.5, 0.5; empty = auto">
            <Input
              value={gpu.tensor_split}
              onChange={(e) => set({ tensor_split: e.target.value })}
              className="bg-background font-mono text-sm border-border"
              placeholder="0.5, 0.5"
              data-testid="input-tensor-split"
            />
          </Row>
        </div>
      )}
    </div>
  );
}

export { parseGpuConfig };