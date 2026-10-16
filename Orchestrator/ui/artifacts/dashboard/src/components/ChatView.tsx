import { useMemo } from 'react';
import { cn } from '@/lib/utils';
import { Badge } from '@/components/ui/badge';
import { Wrench, MessageSquare } from 'lucide-react';
import { Markdown } from './Markdown';

/**
 * Renders the full conversation of an inference request/response as
 * alternating, markdown-rendered chat bubbles:
 *   - system   -> red
 *   - assistant-> green
 *   - user     -> blue
 *   - tool/error -> amber/red
 *
 * The request messages (if any) are shown in order, followed by the assistant
 * response, so the whole exchange is visible in one scrollable view.
 */

export interface ChatViewEntry {
  request?: Record<string, any> | null;
  response?: Record<string, any> | null;
  endpoint?: string;
}

type Role = 'system' | 'user' | 'assistant' | 'tool' | 'error';

interface Bubble {
  role: Role;
  text: string;
  reasoning?: string;
  toolCalls?: any[];
  name?: string;
}

const ROLE_STYLES: Record<Role, { label: string; badge: string; bubble: string }> = {
  system: {
    label: 'system',
    badge: 'text-red-400 border-red-500/40 bg-red-500/10',
    bubble: 'border-red-500/30 bg-red-500/5',
  },
  user: {
    label: 'user',
    badge: 'text-blue-400 border-blue-500/40 bg-blue-500/10',
    bubble: 'border-blue-500/30 bg-blue-500/5',
  },
  assistant: {
    label: 'assistant',
    badge: 'text-green-400 border-green-500/40 bg-green-500/10',
    bubble: 'border-green-500/30 bg-green-500/5',
  },
  tool: {
    label: 'tool',
    badge: 'text-amber-400 border-amber-500/40 bg-amber-500/10',
    bubble: 'border-amber-500/30 bg-amber-500/5',
  },
  error: {
    label: 'error',
    badge: 'text-red-400 border-red-500/40 bg-red-500/10',
    bubble: 'border-red-500/30 bg-red-500/5',
  },
};

function normalizeRole(role: unknown): Role {
  const value = String(role ?? 'user').toLowerCase();
  if (value === 'system') return 'system';
  if (value === 'assistant') return 'assistant';
  if (value === 'tool' || value === 'function') return 'tool';
  if (value === 'error') return 'error';
  return 'user';
}

/** Flatten a message `content` (string or multimodal block array) to text. */
function contentToText(content: unknown): string {
  if (typeof content === 'string') return content;
  if (content == null) return '';
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (typeof part === 'string') {
        parts.push(part);
        continue;
      }
      if (!part || typeof part !== 'object') continue;
      const record = part as Record<string, any>;
      if (typeof record.text === 'string') {
        parts.push(record.text);
      } else if (
        'image_url' in record ||
        'image' in record ||
        String(record.type ?? '').toLowerCase().includes('image')
      ) {
        // Images are already redacted server-side; show the placeholder.
        parts.push('<Image>');
      } else {
        parts.push(JSON.stringify(record));
      }
    }
    return parts.join('\n');
  }
  return String(content);
}

function buildBubbles(entry: ChatViewEntry): Bubble[] {
  const request = entry.request || {};
  const response = entry.response || {};
  const bubbles: Bubble[] = [];

  if (Array.isArray(request.messages)) {
    for (const message of request.messages) {
      if (!message || typeof message !== 'object') continue;
      const record = message as Record<string, any>;
      bubbles.push({
        role: normalizeRole(record.role),
        text: contentToText(record.content),
        reasoning:
          typeof record.reasoning_content === 'string' ? record.reasoning_content : undefined,
        toolCalls: Array.isArray(record.tool_calls) ? record.tool_calls : undefined,
        name: typeof record.name === 'string' ? record.name : undefined,
      });
    }
  } else if (typeof request.prompt === 'string') {
    bubbles.push({ role: 'user', text: request.prompt });
  } else if (Array.isArray(request.prompt)) {
    bubbles.push({ role: 'user', text: request.prompt.map((p) => String(p)).join('\n') });
  } else if (request.input != null) {
    const inputs = Array.isArray(request.input) ? request.input : [request.input];
    bubbles.push({
      role: 'user',
      text: inputs
        .map((item) => (typeof item === 'string' ? item : JSON.stringify(item)))
        .join('\n'),
    });
  }

  const choice = Array.isArray(response.choices) ? response.choices[0] : null;
  const message = choice && typeof choice === 'object' ? choice.message : null;
  if (message && typeof message === 'object') {
    bubbles.push({
      role: 'assistant',
      text: contentToText(message.content),
      reasoning:
        typeof message.reasoning_content === 'string' ? message.reasoning_content : undefined,
      toolCalls: Array.isArray(message.tool_calls) ? message.tool_calls : undefined,
    });
  } else if (choice && typeof choice.text === 'string') {
    bubbles.push({ role: 'assistant', text: choice.text });
  } else if (choice && Array.isArray(choice.text)) {
    bubbles.push({
      role: 'assistant',
      text: choice.text.map((t: unknown) => String(t)).join('\n'),
    });
  }

  if (response.error) {
    bubbles.push({
      role: 'error',
      text:
        typeof response.error === 'string'
          ? response.error
          : JSON.stringify(response.error, null, 2),
    });
  }

  return bubbles;
}

function ToolCallList({ toolCalls }: { toolCalls: any[] }) {
  return (
    <div className="mt-1.5 space-y-1">
      {toolCalls.map((call, index) => {
        const fn = call && typeof call === 'object' ? call.function : null;
        return (
          <div
            key={index}
            className="flex items-start gap-1.5 rounded border border-border/50 bg-black/30 px-2 py-1 font-mono text-[10px]"
          >
            <Wrench className="mt-0.5 h-3 w-3 shrink-0 text-amber-400" />
            <div className="min-w-0">
              <div className="text-amber-300">
                {fn?.name ?? call?.type ?? 'tool_call'}
              </div>
              {fn?.arguments ? (
                <div className="whitespace-pre-wrap break-all text-muted-foreground">
                  {String(fn.arguments)}
                </div>
              ) : null}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function BubbleView({ bubble }: { bubble: Bubble }) {
  const style = ROLE_STYLES[bubble.role] ?? ROLE_STYLES.tool;
  const empty = !bubble.text && !bubble.reasoning && !(bubble.toolCalls && bubble.toolCalls.length);
  const align = bubble.role === 'user' ? 'justify-end' : 'justify-start';
  return (
    <div className={cn('flex w-full', align)} data-role={bubble.role}>
      <div className="flex max-w-[85%] flex-col gap-1">
        <div className={cn('flex items-center gap-2', bubble.role === 'user' && 'justify-end')}>
          <Badge
            variant="outline"
            className={cn('font-mono text-[10px] uppercase', style.badge)}
          >
            {style.label}
          </Badge>
          {bubble.name ? (
            <span className="font-mono text-[10px] text-muted-foreground">{bubble.name}</span>
          ) : null}
        </div>
        <div className={cn('rounded-lg border px-3 py-2 text-xs', style.bubble)}>
          {bubble.reasoning ? (
            <details className="mb-1.5">
              <summary className="cursor-pointer text-[10px] uppercase text-muted-foreground">
                reasoning
              </summary>
              <div className="mt-1 border-l-2 border-border/50 pl-2 text-muted-foreground">
                <Markdown text={bubble.reasoning} />
              </div>
            </details>
          ) : null}
          {bubble.text ? (
            <Markdown text={bubble.text} />
          ) : empty ? (
            <span className="italic text-muted-foreground">(empty)</span>
          ) : null}
          {bubble.toolCalls && bubble.toolCalls.length > 0 ? (
            <ToolCallList toolCalls={bubble.toolCalls} />
          ) : null}
        </div>
      </div>
    </div>
  );
}

export function ChatView({ entry }: { entry: ChatViewEntry }) {
  const bubbles = useMemo(() => buildBubbles(entry), [entry]);

  if (bubbles.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center text-xs text-muted-foreground">
        <MessageSquare className="mr-2 h-4 w-4" />
        No chat messages found in this request.
      </div>
    );
  }

  return (
    <div
      className="flex-1 min-h-0 space-y-3 overflow-y-auto pr-1"
      data-testid="chat-view"
    >
      {bubbles.map((bubble, index) => (
        <BubbleView key={index} bubble={bubble} />
      ))}
    </div>
  );
}