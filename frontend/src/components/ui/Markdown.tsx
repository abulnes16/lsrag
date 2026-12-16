import { Fragment, type ReactNode } from "react";

function safeUrl(url: string): string | null {
  const trimmed = url.trim();
  if (/^https?:\/\//i.test(trimmed) || /^mailto:/i.test(trimmed)) return trimmed;
  return null;
}

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  let buffer = "";
  let index = 0;
  let key = 0;
  const nextKey = () => `${keyPrefix}-${key++}`;

  const pushText = () => {
    if (!buffer) return;
    nodes.push(buffer);
    buffer = "";
  };

  while (index < text.length) {
    if (text.startsWith("**", index) || text.startsWith("__", index)) {
      const marker = text.slice(index, index + 2);
      const end = text.indexOf(marker, index + 2);
      if (end > index + 1) {
        pushText();
        nodes.push(<strong key={nextKey()}>{renderInline(text.slice(index + 2, end), nextKey())}</strong>);
        index = end + 2;
        continue;
      }
    }

    if (text[index] === "`") {
      const end = text.indexOf("`", index + 1);
      if (end > index) {
        pushText();
        nodes.push(
          <code key={nextKey()} className="rounded bg-bg px-1 py-0.5 font-mono text-[0.9em]">
            {text.slice(index + 1, end)}
          </code>,
        );
        index = end + 1;
        continue;
      }
    }

    if (text[index] === "[") {
      const labelEnd = text.indexOf("]", index + 1);
      if (labelEnd > index && text[labelEnd + 1] === "(") {
        const hrefEnd = text.indexOf(")", labelEnd + 2);
        if (hrefEnd > labelEnd) {
          const label = text.slice(index + 1, labelEnd);
          const href = safeUrl(text.slice(labelEnd + 2, hrefEnd));
          pushText();
          nodes.push(
            href ? (
              <a key={nextKey()} href={href} rel="noreferrer noopener" className="underline decoration-focus underline-offset-2">
                {label}
              </a>
            ) : (
              <Fragment key={nextKey()}>{label}</Fragment>
            ),
          );
          index = hrefEnd + 1;
          continue;
        }
      }
    }

    if (text[index] === "*" && text[index + 1] !== "*") {
      const end = text.indexOf("*", index + 1);
      if (end > index + 1 && !text.slice(index + 1, end).includes("\n")) {
        pushText();
        nodes.push(<em key={nextKey()}>{renderInline(text.slice(index + 1, end), nextKey())}</em>);
        index = end + 1;
        continue;
      }
    }

    buffer += text[index];
    index += 1;
  }

  pushText();
  return nodes;
}

type Block =
  | { type: "p"; text: string }
  | { type: "h"; level: 1 | 2 | 3; text: string }
  | { type: "ul"; items: string[] }
  | { type: "ol"; items: string[] }
  | { type: "code"; text: string }
  | { type: "quote"; text: string };

function parseBlocks(source: string): Block[] {
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  const blocks: Block[] = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (line.trim() === "") {
      index += 1;
      continue;
    }

    if (line.startsWith("```")) {
      const buffer: string[] = [];
      index += 1;
      while (index < lines.length && !lines[index].startsWith("```")) {
        buffer.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      blocks.push({ type: "code", text: buffer.join("\n") });
      continue;
    }

    const heading = /^(#{1,3})\s+(.*)$/.exec(line);
    if (heading) {
      blocks.push({ type: "h", level: heading[1].length as 1 | 2 | 3, text: heading[2] });
      index += 1;
      continue;
    }

    if (/^>\s?/.test(line)) {
      const buffer: string[] = [];
      while (index < lines.length && /^>\s?/.test(lines[index])) {
        buffer.push(lines[index].replace(/^>\s?/, ""));
        index += 1;
      }
      blocks.push({ type: "quote", text: buffer.join("\n") });
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      const items: string[] = [];
      while (index < lines.length && /^\s*[-*+]\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^\s*[-*+]\s+/, ""));
        index += 1;
      }
      blocks.push({ type: "ul", items });
      continue;
    }

    if (/^\s*\d+[.)]\s+/.test(line)) {
      const items: string[] = [];
      while (index < lines.length && /^\s*\d+[.)]\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^\s*\d+[.)]\s+/, ""));
        index += 1;
      }
      blocks.push({ type: "ol", items });
      continue;
    }

    const buffer = [line];
    index += 1;
    while (
      index < lines.length &&
      lines[index].trim() !== "" &&
      !/^(#{1,3}\s|```|>\s?|\s*[-*+]\s+|\s*\d+[.)]\s+)/.test(lines[index])
    ) {
      buffer.push(lines[index]);
      index += 1;
    }
    blocks.push({ type: "p", text: buffer.join("\n") });
  }

  return blocks;
}

const headingTag = {
  1: "h3",
  2: "h4",
  3: "h5",
} as const;

const headingClass = {
  1: "text-xl font-semibold",
  2: "text-lg font-semibold",
  3: "text-base font-semibold",
} as const;

export function Markdown({ text }: { text: string }) {
  const blocks = parseBlocks(text);
  if (blocks.length === 0) return null;

  return (
    <div className="max-w-[75ch] space-y-3 break-words text-[15px] leading-relaxed text-text">
      {blocks.map((block, index) => {
        const key = `block-${index}`;
        if (block.type === "code") {
          return (
            <pre key={key} className="overflow-x-auto rounded-lg border border-border bg-bg p-3 font-mono text-sm leading-relaxed break-normal">
              <code>{block.text}</code>
            </pre>
          );
        }
        if (block.type === "h") {
          const Tag = headingTag[block.level];
          return (
            <Tag key={key} className={headingClass[block.level]}>
              {renderInline(block.text, key)}
            </Tag>
          );
        }
        if (block.type === "ul" || block.type === "ol") {
          const List = block.type === "ul" ? "ul" : "ol";
          return (
            <List key={key} className={block.type === "ul" ? "list-disc space-y-1 pl-5" : "list-decimal space-y-1 pl-5"}>
              {block.items.map((item, itemIndex) => (
                <li key={`${key}-${itemIndex}`} className="whitespace-pre-line">
                  {renderInline(item, `${key}-${itemIndex}`)}
                </li>
              ))}
            </List>
          );
        }
        if (block.type === "quote") {
          return (
            <blockquote key={key} className="whitespace-pre-line border-l-2 border-border-strong pl-3">
              {renderInline(block.text, key)}
            </blockquote>
          );
        }
        return (
          <p key={key} className="whitespace-pre-line">
            {renderInline(block.text, key)}
          </p>
        );
      })}
    </div>
  );
}
