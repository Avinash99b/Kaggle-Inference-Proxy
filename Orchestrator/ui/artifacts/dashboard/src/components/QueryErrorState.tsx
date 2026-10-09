import { AlertCircle, RefreshCw, WifiOff } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';

export interface QueryErrorStateProps {
  title?: string;
  error?: unknown;
  onRetry?: () => void;
  isRetrying?: boolean;
  className?: string;
  compact?: boolean;
}

function messageFor(error: unknown): string {
  if (typeof navigator !== 'undefined' && navigator.onLine === false) {
    return 'You appear to be offline. Check your network connection and try again.';
  }
  const status = (error as { status?: number })?.status;
  if (typeof status === 'number') {
    if (status === 502 || status === 503 || status === 504) {
      return 'The orchestrator is unreachable right now. It may be restarting.';
    }
    if (status === 401 || status === 403) {
      return 'Your session is no longer authorized. Please log in again.';
    }
    if (status >= 500) {
      return `The server returned an error (${status}).`;
    }
  }
  const msg = (error as { message?: string })?.message;
  return msg || 'Something went wrong while loading this data.';
}

/**
 * Standardised inline error state used across every data-bound tab so failures
 * never masquerade as empty states. Includes a retry affordance.
 */
export function QueryErrorState({
  title = 'Failed to load data',
  error,
  onRetry,
  isRetrying = false,
  className,
  compact = false,
}: QueryErrorStateProps) {
  const offline = typeof navigator !== 'undefined' && navigator.onLine === false;
  const Icon = offline ? WifiOff : AlertCircle;
  const message = messageFor(error);

  return (
    <div
      role="alert"
      className={cn(
        'flex flex-col items-center justify-center gap-3 rounded-lg border border-destructive/40 bg-destructive/10 text-center',
        compact ? 'p-4' : 'py-12 px-6',
        className,
      )}
    >
      <Icon className="w-6 h-6 text-destructive-text" aria-hidden="true" />
      <div className="space-y-1">
        <p className="text-sm font-medium text-foreground">{title}</p>
        <p className="text-xs text-muted-foreground max-w-md">{message}</p>
      </div>
      {onRetry && (
        <Button variant="outline" size="sm" onClick={onRetry} disabled={isRetrying}>
          <RefreshCw className={cn('w-3.5 h-3.5 mr-1.5', isRetrying && 'animate-spin')} />
          Try again
        </Button>
      )}
    </div>
  );
}