import { useMemo, type ReactNode } from 'react';
import { cn } from '@/lib/utils';

/**
 * Minimal dependency-free Markdown renderer for chat bubbles.
 *
 * Supports the subset that shows up in LLM prompts/messages: fenced code
 * blocks, ATX headings, unordered/ordered lists, blockquotes, horizontal
 * rules, and inline bold / italic / strikethrough / inline-code / links.
 *
 * It builds React nodes directly (never `dangerouslySetInnerHTML`), so
 * untrusted model output is escaped by React rather than executed.
 */

type Block =
  | { kind: 'code'; lang?: string; code: string }
  | { kind: 'heading'; level: number; text: string }
  | { kind: 'ul'; items: string[] }
  | { kind: 'ol'; items: string[] }
  | { kind: 'quote'; text: string }
  | { kind: 'hr' }
  | { kind: 'p'; text: string };

const INLINE_SOURCE =
  '(\\*\\*[^*]+\\*\\*|__[^_]+__|\\*[^*\\n]+\\*|_[^_\\n]+_|`[^`]+`|~~[^~]+~~|\\[[^\\]\\n]+\\]\\([^)\\s]+\\))';

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  const re = new RegExp(INLINE_SOURCE, 'g');
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let i = 0;
  while ((match = re.exec(text)) !== null) {
    if (match.index > lastIndex) nodes.push(text.slice(lastIndex, match.index));
    const tok = match[0];
    const key = `${keyPrefix}-i${i++}`;
    if (tok.startsWith('**') || tok.startsWith('__')) {
      nodes.push(
        <strong key={key} className="font-semibold text-foreground">
          {tok.slice(2, -2)}
        </strong>,
      );
    } else if (tok.startsWith('~~')) {
      nodes.push(
        <del key={key} className="opacity-70">
          {tok.slice(2, -2)}
        </del>,
      );
    } else if (tok.startsWith('`')) {
      nodes.push(
        <code
          key={key}
          className="rounded bg-black/40 px-1 py-0.5 font-mono text-[0.85em] text-amber-200 break-all"
        >
          {tok.slice(1, -1)}
        </code>,
      );
    } else if (tok.startsWith('[')) {
      const link = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(tok);
      if (link) {
        nodes.push(
          <a
            key={key}
            href={link[2]}
            target="_blank"
            rel="noreferrer noopener"
            className="text-primary underline underline-offset-2"
          >
            {link[1]}
          </a>,
        );
      } else {
        nodes.push(tok);
      }
    } else {
      nodes.push(
        <em key={key} className="italic">
          {tok.slice(1, -1)}
        </em>,
      );
    }
    lastIndex = re.lastIndex;
  }
  if (lastIndex < text.length) nodes.push(text.slice(lastIndex));
  return nodes;
}

function parseMarkdown(src: string): Block[] {
  const blocks: Block[] = [];
  // Split on fenced code fences: odd indices are code, even are prose.
  const segments = src.split('```');
  segments.forEach((segment, si) => {
    if (si % 2 === 1) {
      const newline = segment.indexOf('\n');
      let lang: string | undefined;
      let code = segment;
      if (newline >= 0) {
        lang = segment.slice(0, newline).trim() || undefined;
        code = segment.slice(newline + 1);
      }
      blocks.push({ kind: 'code', lang, code: code.replace(/\n$/, '') });
      return;
    }

    let paragraph: string[] = [];
    let list: { ordered: boolean; items: string[] } | null = null;
    let quote: string[] = [];

    const flushParagraph = () => {
      if (paragraph.length) {
        blocks.push({ kind: 'p', text: paragraph.join('\n') });
        paragraph = [];
      }
    };
    const flushList = () => {
      if (list) {
        blocks.push(list.ordered ? { kind: 'ol', items: list.items } : { kind: 'ul', items: list.items });
        list = null;
      }
    };
    const flushQuote = () => {
      if (quote.length) {
        blocks.push({ kind: 'quote', text: quote.join('\n') });
        quote = [];
      }
    };
    const flushAll = () => {
      flushParagraph();
      flushList();
      flushQuote();
    };

    for (const raw of segment.split('\n')) {
      const line = raw.replace(/\s+$/, '');
      if (!line.trim()) {
        flushAll();
        continue;
      }
      const heading = /^(#{1,6})\s+(.*)$/.exec(line);
      if (heading) {
        flushAll();
        blocks.push({ kind: 'heading', level: heading[1].length, text: heading[2] });
        continue;
      }
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(line.trim())) {
        flushAll();
        blocks.push({ kind: 'hr' });
        continue;
      }
      const unordered = /^\s*[-*+]\s+(.*)$/.exec(line);
      if (unordered) {
        flushParagraph();
        flushQuote();
        if (!list || list.ordered) {
          flushList();
          list = { ordered: false, items: [] };
        }
        list.items.push(unordered[1]);
        continue;
      }
      const ordered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
      if (ordered) {
        flushParagraph();
        flushQuote();
        if (!list || !list.ordered) {
          flushList();
          list = { ordered: true, items: [] };
        }
        list.items.push(ordered[1]);
        continue;
      }
      const blockquote = /^>\s?(.*)$/.exec(line);
      if (blockquote) {
        flushParagraph();
        flushList();
        quote.push(blockquote[1]);
        continue;
      }
      flushList();
      flushQuote();
      paragraph.push(line);
    }
    flushAll();
  });
  return blocks;
}

function renderBlock(block: Block, index: number): ReactNode {
  const key = `md-b${index}`;
  switch (block.kind) {
    case 'code':
      return (
        <pre
          key={key}
          className="my-1.5 overflow-x-auto rounded-md border border-border/60 bg-black/50 p-2.5 text-[11px] leading-relaxed"
        >
          {block.lang ? (
            <div className="mb-1 font-sans text-[9px] uppercase tracking-wide text-muted-foreground">
              {block.lang}
            </div>
          ) : null}
          <code className="whitespace-pre font-mono text-foreground/90">{block.code}</code>
        </pre>
      );
    case 'heading': {
      const size =
        block.level <= 1 ? 'text-base' : block.level === 2 ? 'text-sm' : 'text-xs';
      return (
        <div key={key} className={cn('mt-2 mb-1 font-semibold text-foreground break-words', size)}>
          {renderInline(block.text, key)}
        </div>
      );
    }
    case 'ul':
      return (
        <ul key={key} className="my-1 list-disc space-y-0.5 pl-5">
          {block.items.map((item, j) => (
            <li key={`${key}-${j}`}>{renderInline(item, `${key}-${j}`)}</li>
          ))}
        </ul>
      );
    case 'ol':
      return (
        <ol key={key} className="my-1 list-decimal space-y-0.5 pl-5">
          {block.items.map((item, j) => (
            <li key={`${key}-${j}`}>{renderInline(item, `${key}-${j}`)}</li>
          ))}
        </ol>
      );
    case 'quote':
      return (
        <blockquote
          key={key}
          className="my-1 border-l-2 border-border/60 pl-3 text-muted-foreground"
        >
          {renderInline(block.text, key)}
        </blockquote>
      );
    case 'hr':
      return <hr key={key} className="my-2 border-border/50" />;
    case 'p':
    default:
      return (
        <p key={key} className="my-1 whitespace-pre-wrap break-words">
          {renderInline(block.text, key)}
        </p>
      );
  }
}

export function Markdown({ text, className }: { text: string; className?: string }) {
  const src = typeof text === 'string' ? text : String(text ?? '');
  const blocks = useMemo(() => parseMarkdown(src), [src]);
  return (
    <div className={cn('text-xs leading-relaxed', className)}>
      {blocks.map((block, i) => renderBlock(block, i))}
    </div>
  );
}