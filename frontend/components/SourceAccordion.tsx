"use client";

import React from "react";
import { CheckCircle2, ChevronDown, FileText } from "lucide-react";
import type { SourceDoc } from "@/lib/types";

interface SourceAccordionProps {
  sources: Array<SourceDoc | string>;
}

export function SourceAccordion({ sources }: SourceAccordionProps) {
  if (!sources || sources.length === 0) return null;

  return (
    <details className="rounded-lg bg-[#111827] border border-[#293548] overflow-hidden group">
      <summary className="flex items-center justify-between px-4 py-2.5 cursor-pointer select-none hover:bg-[#263349] transition-colors list-none">
        <div className="flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-[#10B981]" />
          <span className="text-[13px] font-medium text-[#F1F5F9]">
            Verified Sources ({sources.length} chunks)
          </span>
        </div>
        <ChevronDown className="w-4 h-4 text-[#94A3B8] transition-transform duration-200 group-open:rotate-180" />
      </summary>

      <div className="p-4 pt-3 border-t border-[#293548] flex flex-col gap-3 bg-[#111827]">
        {/* Compact Source Chips */}
        <div className="flex flex-wrap gap-2">
          {sources.map((src, idx) => {
            if (typeof src === "string") return null;
            return (
              <span
                key={`${src.doc_name}-${src.page}-${idx}`}
                className="inline-flex items-center gap-1.5 px-2 py-1 rounded-md bg-[#1E293B] border border-[#293548] font-mono text-[12px] text-[#F1F5F9]"
              >
                <FileText className="w-3.5 h-3.5 text-[#3B82F6]" />
                {src.doc_name} · p. {src.page}
              </span>
            );
          })}
        </div>

        {/* Evidence Cards */}
        <div className="grid grid-cols-1 gap-2.5">
          {sources.map((src, idx) => {
            const isObj = typeof src !== "string";
            const headerLabel = isObj
              ? `Chunk ${idx + 1} · ${src.doc_name} · Page ${src.page}`
              : `Chunk ${idx + 1}`;
            const textBody = isObj ? src.text : src;

            return (
              <article
                key={idx}
                className="rounded-lg bg-[#1E293B] border border-[#293548] overflow-hidden"
              >
                <header className="px-3.5 py-2 bg-[#111827] border-b border-[#293548]">
                  <span className="font-mono text-[12px] text-[#F1F5F9]">
                    {headerLabel}
                  </span>
                </header>
                <div className="p-3.5">
                  <p className="font-mono text-[12.5px] leading-relaxed text-[#94A3B8] whitespace-pre-wrap">
                    {textBody}
                  </p>
                </div>
              </article>
            );
          })}
        </div>
      </div>
    </details>
  );
}
