"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/shared/cn";

const LINKS = [
  { href: "/", label: "Chat" },
  { href: "/experiment", label: "Experiment" },
];

export function SiteHeader() {
  const pathname = usePathname();

  return (
    <header className="border-b border-border bg-surface">
      <div className="mx-auto flex w-full max-w-[1440px] flex-col gap-3 px-4 py-3 sm:flex-row sm:items-center sm:justify-between md:px-8">
        <div>
          <Link href="/" className="text-xl font-semibold tracking-tight text-text">
            LSRAG
          </Link>
          <p className="text-sm text-text-muted">Light Sovereign Retrieval-Augmented Generation</p>
        </div>
        <nav aria-label="Primary" className="flex flex-wrap gap-1">
          {LINKS.map((link) => {
            const active = link.href === "/" ? pathname === "/" : pathname.startsWith(link.href);
            return (
              <Link
                key={link.href}
                href={link.href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "rounded-lg border-b-2 px-3 py-2 text-sm font-medium",
                  active ? "border-focus bg-bg text-text" : "border-transparent text-text-muted hover:bg-bg hover:text-text",
                )}
              >
                {link.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
