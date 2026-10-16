import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';

/**
 * Read-only, syntax-highlighted JSON viewer with line numbers.
 *
 * Extracted from `ProxyDashboardTab` so the request/response bodies rendered
 * there and in `LogsTab` share one implementation (highlighting, line numbers,
 * scrolling) instead of drifting apart.
 *
 * By default the viewer is capped at `max-h-[420px]` and scrolls itself. Pass
 * `fill` to instead stretch to the available height and act as the single
 * scroll region (used by the Logs dialog so it does not nest scroll containers).
 */
export function JsonViewer({
  data,
  fill = false,
  className,
}: {
  data: unknown;
  fill?: boolean;
  className?: string;
}) {
  if (data === undefined || data === null) {
    return (
      <div
        className={cn(
          'p-4 bg-slate-950/80 rounded-md border border-border/60 text-slate-500 text-xs font-mono',
          fill && 'flex-1 min-h-0',
          className,
        )}
      >
        null
      </div>
    );
  }

  const jsonString = typeof data === 'string' ? data : JSON.stringify(data, null, 2);
  const tokenRegex = /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?|[{}[\]:,])/g;
  const lines = jsonString.split('\n');

  return (
    <div
      className={cn(
        'w-full min-w-0 bg-slate-950/90 border border-border/60 rounded-md p-3 overflow-auto font-mono text-[11px] leading-relaxed select-all shadow-inner',
        fill ? 'flex-1 min-h-0' : 'max-h-[420px] h-auto',
        className,
      )}
    >
      <div className="table w-full border-collapse font-mono">
        {lines.map((line, lineIdx) => {
          let lastIndex = 0;
          const lineTokens: ReactNode[] = [];
          tokenRegex.lastIndex = 0;
          let match: RegExpExecArray | null;

          while ((match = tokenRegex.exec(line)) !== null) {
            const matchStr = match[0];
            const matchStart = match.index;

            if (matchStart > lastIndex) {
              lineTokens.push(line.slice(lastIndex, matchStart));
            }

            if (/^"/.test(matchStr)) {
              if (/:$/.test(matchStr)) {
                const keyStr = matchStr.slice(0, -1);
                lineTokens.push(
                  <span key={lineTokens.length} className="text-sky-400 font-semibold">{keyStr}</span>
                );
                lineTokens.push(<span key={lineTokens.length + '_c'} className="text-slate-400">:</span>);
              } else {
                lineTokens.push(
                  <span key={lineTokens.length} className="text-emerald-300">{matchStr}</span>
                );
              }
            } else if (/true|false/.test(matchStr)) {
              lineTokens.push(
                <span key={lineTokens.length} className="text-pink-400 font-semibold">{matchStr}</span>
              );
            } else if (/null/.test(matchStr)) {
              lineTokens.push(
                <span key={lineTokens.length} className="text-slate-500 italic">{matchStr}</span>
              );
            } else if (/-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?/.test(matchStr) && !/[{}[\]:,]/.test(matchStr)) {
              lineTokens.push(
                <span key={lineTokens.length} className="text-amber-300 font-medium">{matchStr}</span>
              );
            } else {
              lineTokens.push(
                <span key={lineTokens.length} className="text-slate-400">{matchStr}</span>
              );
            }

            lastIndex = tokenRegex.lastIndex;
          }

          if (lastIndex < line.length) {
            lineTokens.push(line.slice(lastIndex));
          }

          return (
            <div key={lineIdx} className="table-row">
              <span className="table-cell select-none text-right pr-2.5 text-slate-600 text-[10px] leading-relaxed w-7 font-mono border-r border-slate-800/80">
                {lineIdx + 1}
              </span>
              <span className="table-cell pl-3 leading-relaxed whitespace-pre font-mono">
                {lineTokens}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}