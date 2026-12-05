"use client";

import React from "react";
import { CheckCircle2, FileText } from "lucide-react";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import type { SourceDoc } from "@/lib/types";

interface SourceAccordionProps {
  sources: Array<SourceDoc | string>;
}

export function SourceAccordion({ sources }: SourceAccordionProps) {
  if (!sources || sources.length === 0) return null;

  return (
    <Accordion className="rounded-lg bg-[#111827] border border-[#293548] px-4">
      <AccordionItem value="sources" className="border-b-0">
        <AccordionTrigger className="py-3 hover:no-underline cursor-pointer">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-[#10B981]" />
            <span className="text-[13px] font-medium text-[#F1F5F9]">
              Verified Sources ({sources.length} chunks)
            </span>
          </div>
        </AccordionTrigger>

        <AccordionContent className="pt-2 pb-4 border-t border-[#293548] flex flex-col gap-3">
          {/* Compact Source Chips */}
          <div className="flex flex-wrap gap-2">
            {sources.map((src, idx) => {
              if (typeof src === "string") return null;
              return (
                <Badge
                  key={`${src.doc_name}-${src.page}-${idx}`}
                  variant="outline"
                  className="gap-1.5 px-2 py-1 rounded-md bg-[#1E293B] border-[#293548] font-mono text-[12px] text-[#F1F5F9] font-normal"
                >
                  <FileText className="w-3.5 h-3.5 text-[#3B82F6]" />
                  {src.doc_name} · p. {src.page}
                </Badge>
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
                <Card
                  key={idx}
                  className="bg-[#1E293B] border-[#293548] py-0 gap-0 overflow-hidden shadow-none"
                >
                  <CardHeader className="px-3.5 py-2 bg-[#111827] border-b border-[#293548]">
                    <span className="font-mono text-[12px] text-[#F1F5F9]">
                      {headerLabel}
                    </span>
                  </CardHeader>
                  <CardContent className="p-3.5">
                    <p className="font-mono text-[12.5px] leading-relaxed text-[#94A3B8] whitespace-pre-wrap">
                      {textBody}
                    </p>
                  </CardContent>
                </Card>
              );
            })}
          </div>
        </AccordionContent>
      </AccordionItem>
    </Accordion>
  );
}
