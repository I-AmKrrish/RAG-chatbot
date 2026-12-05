"use client";

import React, { useRef, useState } from "react";
import Link from "next/link";
import {
  BarChart3,
  BookOpen,
  MessageSquare,
  Plus,
  RotateCcw,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Switch } from "@/components/ui/switch";
import type {
  ChatSession,
  EvalRun,
  IndexedDocument,
  RetrievalMode,
} from "@/lib/types";

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
  dbReady: boolean;
  documents: IndexedDocument[];
  selectedScope: string;
  onSelectScope: (scope: string) => void;
  retrievalMode: RetrievalMode;
  onSelectRetrievalMode: (mode: RetrievalMode) => void;
  sessions: ChatSession[];
  activeSessionId: string;
  onNewChat: () => void;
  onSelectSession: (id: string) => void;
  onClearSession: () => void;
  onDeleteSession: (id: string) => void;
  onUploadPdfs: (files: File[], append: boolean) => Promise<void>;
  isIndexing: boolean;
  latestRun?: EvalRun | null;
}

export function Sidebar({
  mobileOpen,
  onCloseMobile,
  dbReady,
  documents,
  selectedScope,
  onSelectScope,
  retrievalMode,
  onSelectRetrievalMode,
  sessions,
  activeSessionId,
  onNewChat,
  onSelectSession,
  onClearSession,
  onDeleteSession,
  onUploadPdfs,
  isIndexing,
  latestRun,
}: SidebarProps) {
  const [appendMode, setAppendMode] = useState(true);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const pdfs = Array.from(fileList).filter((f) =>
      f.name.toLowerCase().endsWith(".pdf")
    );
    if (pdfs.length === 0) return;
    await onUploadPdfs(pdfs, appendMode);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const content = (
    <aside className="flex flex-col justify-between h-full bg-[#111827] border-r border-[#293548] w-[300px] shrink-0">
      <div className="flex flex-col gap-4 p-4 overflow-y-auto">
        {/* Brand Header */}
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-[#1E293B] border border-[#293548] flex items-center justify-center text-[#3B82F6]">
              <BookOpen className="w-4 h-4" />
            </div>
            <div className="flex flex-col">
              <span className="text-[15px] font-semibold text-[#F1F5F9] leading-none">
                DocMind
              </span>
              <span className="font-mono text-[11px] text-[#94A3B8] mt-1">
                Editorial RAG
              </span>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <Button
              type="button"
              size="sm"
              onClick={onNewChat}
              className="rounded-full bg-[#2563EB] hover:bg-[#1D4ED8] text-white h-8 px-3 text-[12px] cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5 mr-1" />
              New Chat
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              onClick={onCloseMobile}
              aria-label="Close sidebar"
              className="lg:hidden h-7 w-7 text-[#94A3B8] hover:text-[#F1F5F9]"
            >
              <X className="w-4 h-4" />
            </Button>
          </div>
        </div>

        {/* Shared Workspace Navigation */}
        <nav aria-label="Workspace views" className="flex flex-col gap-1">
          <Link
            href="/"
            aria-current="page"
            className="flex items-center gap-2.5 px-3 py-2 rounded-lg bg-[#002E6A] text-[#D8E2FF] border border-[#3B82F6] text-[13px] font-medium transition-colors"
          >
            <MessageSquare className="w-4 h-4 text-[#3B82F6]" />
            <span>Research Workspace</span>
          </Link>
          <Link
            href="/evaluation"
            className="flex items-center gap-2.5 px-3 py-2 rounded-lg text-[#94A3B8] hover:text-[#F1F5F9] hover:bg-[#263349] text-[13px] font-medium transition-colors"
          >
            <BarChart3 className="w-4 h-4" />
            <span>Evaluation &amp; Analytics</span>
          </Link>
        </nav>

        {/* Knowledge Library Panel */}
        <Card className="bg-[#1E293B] border-[#293548] p-3 gap-3 shadow-none">
          <div className="flex items-center justify-between">
            <h2 className="text-[12px] font-medium text-[#94A3B8]">
              Knowledge Library
            </h2>
            <Badge
              variant="outline"
              className="font-mono text-[11px] bg-[#111827] border-[#293548] text-[#94A3B8] tabular-nums"
            >
              {documents.length} PDF{documents.length === 1 ? "" : "s"}
            </Badge>
          </div>

          <div
            role="button"
            tabIndex={0}
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              void handleFiles(e.dataTransfer.files);
            }}
            className={`rounded-md border border-dashed p-3 flex flex-col items-center text-center gap-1 cursor-pointer transition-colors duration-150 ${
              dragActive
                ? "border-[#3B82F6] bg-[#263349]"
                : "border-[#293548] bg-[#111827] hover:bg-[#263349] hover:border-[#3B82F6]"
            }`}
          >
            <Upload className="w-4 h-4 text-[#3B82F6]" />
            <span className="text-[12px] font-medium text-[#F1F5F9]">
              {isIndexing ? "Indexing PDFs..." : "Drop PDFs or click to index"}
            </span>
            <span className="font-mono text-[11px] text-[#94A3B8]">
              Multi-PDF · ChromaDB
            </span>
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              multiple
              className="hidden"
              onChange={(e) => void handleFiles(e.target.files)}
            />
          </div>

          <div className="flex items-center justify-between">
            <label
              htmlFor="append-switch"
              className="text-[13px] text-[#F1F5F9] cursor-pointer"
            >
              Append to library
            </label>
            <Switch
              id="append-switch"
              checked={appendMode}
              onCheckedChange={setAppendMode}
            />
          </div>

          <div className="flex flex-col gap-1">
            <label
              htmlFor="scope-select"
              className="text-[12px] font-medium text-[#94A3B8]"
            >
              Knowledge Scope
            </label>
            <select
              id="scope-select"
              value={selectedScope}
              onChange={(e) => onSelectScope(e.target.value)}
              className="w-full rounded-md bg-[#111827] border border-[#293548] px-2.5 py-1.5 font-mono text-[12px] text-[#F1F5F9] focus:border-[#3B82F6] focus:outline-none"
            >
              <option value="All Documents">
                All Documents ({documents.length})
              </option>
              {documents.map((doc) => (
                <option key={`${doc.filter_key}:${doc.filter_value}`} value={doc.doc_name}>
                  {doc.doc_name}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <div className="flex items-center justify-between">
              <span className="text-[12px] font-medium text-[#94A3B8]">
                Retrieval Engine
              </span>
              <span className="font-mono text-[11px] text-[#10B981]">
                {retrievalMode === "hybrid" ? "BM25 + Dense" : "Cosine MMR"}
              </span>
            </div>
            <div className="flex flex-col gap-1 p-1 rounded-md bg-[#111827] border border-[#293548]">
              <button
                type="button"
                onClick={() => onSelectRetrievalMode("hybrid")}
                className={`w-full px-2.5 py-1.5 rounded text-left text-[12px] font-medium flex items-center justify-between transition-colors cursor-pointer ${
                  retrievalMode === "hybrid"
                    ? "bg-[#263349] text-[#F1F5F9] border border-[#293548]"
                    : "text-[#94A3B8] hover:text-[#F1F5F9]"
                }`}
              >
                <span>Hybrid + FlashRank</span>
                {retrievalMode === "hybrid" && (
                  <span className="font-mono text-[11px] text-[#10B981]">Default</span>
                )}
              </button>
              <button
                type="button"
                onClick={() => onSelectRetrievalMode("mmr")}
                className={`w-full px-2.5 py-1.5 rounded text-left text-[12px] font-medium flex items-center justify-between transition-colors cursor-pointer ${
                  retrievalMode === "mmr"
                    ? "bg-[#263349] text-[#F1F5F9] border border-[#293548]"
                    : "text-[#94A3B8] hover:text-[#F1F5F9]"
                }`}
              >
                <span>Standard MMR</span>
              </button>
            </div>
          </div>
        </Card>

        {/* RAG Evaluation Mini Summary */}
        {latestRun && (
          <Card className="bg-[#131C2E] border-[#293548] p-3 gap-2 shadow-none">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium text-[#94A3B8] uppercase tracking-wider">
                Latest Benchmark
              </span>
              <Link
                href="/evaluation"
                className="font-mono text-[11px] text-[#3B82F6] hover:underline"
              >
                Details →
              </Link>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded bg-[#111827] border border-[#293548] px-2.5 py-1.5">
                <div className="font-mono text-[10px] text-[#94A3B8]">Hit@4</div>
                <div className="font-mono text-[14px] font-medium text-[#10B981] tabular-nums">
                  {(latestRun.mean_hit_rate * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded bg-[#111827] border border-[#293548] px-2.5 py-1.5">
                <div className="font-mono text-[10px] text-[#94A3B8]">MRR</div>
                <div className="font-mono text-[14px] font-medium text-[#3B82F6] tabular-nums">
                  {latestRun.mean_mrr.toFixed(3)}
                </div>
              </div>
            </div>
          </Card>
        )}

        {/* Thread History */}
        <section className="flex flex-col gap-2">
          <div className="flex items-center justify-between px-1">
            <h2 className="text-[11px] font-medium text-[#94A3B8] uppercase tracking-wider">
              Thread History
            </h2>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClearSession}
                title="Clear active thread messages"
                className="text-[#94A3B8] hover:text-[#F1F5F9] cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
              <span className="font-mono text-[11px] text-[#94A3B8]">SQLite</span>
            </div>
          </div>

          <ul className="flex flex-col gap-1">
            {sessions.map((sess) => {
              const isActive = sess.id === activeSessionId;
              return (
                <li key={sess.id}>
                  <div
                    onClick={() => onSelectSession(sess.id)}
                    className={`group flex items-center justify-between gap-2 px-3 py-2 rounded-lg cursor-pointer transition-colors ${
                      isActive
                        ? "bg-[#263349] border border-[#293548]"
                        : "border border-transparent hover:bg-[#263349] hover:border-[#293548]"
                    }`}
                  >
                    <div className="flex flex-col min-w-0">
                      <span className="text-[13px] font-medium text-[#F1F5F9] truncate">
                        {sess.title}
                      </span>
                      <span className="font-mono text-[11px] text-[#94A3B8] tabular-nums">
                        {sess.updated_at?.slice(0, 10)}
                      </span>
                    </div>
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      aria-label="Delete thread"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteSession(sess.id);
                      }}
                      className="opacity-0 group-hover:opacity-100 h-6 w-6 text-[#94A3B8] hover:text-[#EF4444] hover:bg-[#1E293B] cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </Button>
                  </div>
                </li>
              );
            })}
          </ul>
        </section>
      </div>

      {/* System Footer */}
      <footer className="p-4 border-t border-[#293548] bg-[#111827] flex flex-col gap-1">
        {dbReady ? (
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-[#10B981] shrink-0" />
            <span className="font-mono text-[12px] text-[#10B981]">
              READY · {documents.length} docs indexed
            </span>
          </div>
        ) : (
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-[#EF4444] shrink-0" />
            <span className="font-mono text-[12px] text-[#EF4444]">
              NO INDEX LOADED
            </span>
          </div>
        )}
        <span className="font-mono text-[11px] text-[#94A3B8]">
          ChromaDB · FlashRank · Groq · SQLite
        </span>
      </footer>
    </aside>
  );

  return (
    <>
      <div className="hidden lg:block h-screen sticky top-0">{content}</div>
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div className="fixed inset-0 bg-black/60" onClick={onCloseMobile} />
          <div className="relative z-50 h-full">{content}</div>
        </div>
      )}
    </>
  );
}
