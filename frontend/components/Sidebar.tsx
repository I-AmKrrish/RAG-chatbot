"use client";

import React, { useRef, useState } from "react";
import {
  BookOpen,
  Plus,
  Upload,
  Trash2,
  X,
  RotateCcw,
} from "lucide-react";
import type { ChatSession, IndexedDocument, RetrievalMode } from "@/lib/types";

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
      <div className="flex flex-col gap-5 p-4 overflow-y-auto">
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
            <button
              type="button"
              onClick={onNewChat}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-full bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-[12px] font-medium transition-colors duration-150 cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>New Chat</span>
            </button>
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close sidebar"
              className="lg:hidden inline-flex items-center justify-center w-7 h-7 rounded-md text-[#94A3B8] hover:text-[#F1F5F9] hover:bg-[#1E293B]"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Knowledge Library Panel */}
        <section className="flex flex-col gap-3 rounded-lg bg-[#1E293B] border border-[#293548] p-3">
          <div className="flex items-center justify-between">
            <h2 className="text-[12px] font-medium text-[#94A3B8]">
              Knowledge Library
            </h2>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded-full bg-[#111827] border border-[#293548] text-[#94A3B8] tabular-nums">
              {documents.length} PDF{documents.length === 1 ? "" : "s"}
            </span>
          </div>

          {/* Drag & Drop Multi-PDF Uploader */}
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

          {/* Append to Library Toggle */}
          <label className="flex items-center justify-between cursor-pointer select-none">
            <span className="text-[13px] text-[#F1F5F9]">Append to library</span>
            <input
              type="checkbox"
              checked={appendMode}
              onChange={(e) => setAppendMode(e.target.checked)}
              className="sr-only peer"
            />
            <span className="relative inline-flex h-5 w-9 shrink-0 items-center rounded-full bg-[#111827] border border-[#293548] peer-checked:bg-[#2563EB] peer-checked:border-[#2563EB] transition-colors">
              <span
                className={`inline-block h-3.5 w-3.5 rounded-full bg-[#F1F5F9] transition-transform ${
                  appendMode ? "translate-x-4" : "translate-x-0.5"
                }`}
              />
            </span>
          </label>

          {/* Knowledge Scope Selector */}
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

          {/* Retrieval Engine Segmented Toggle */}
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
        </section>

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
                    <button
                      type="button"
                      aria-label="Delete thread"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteSession(sess.id);
                      }}
                      className="opacity-0 group-hover:opacity-100 inline-flex items-center justify-center w-6 h-6 rounded text-[#94A3B8] hover:text-[#EF4444] hover:bg-[#1E293B] transition-opacity cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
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
          <div
            className="fixed inset-0 bg-black/60"
            onClick={onCloseMobile}
          />
          <div className="relative z-50 h-full">{content}</div>
        </div>
      )}
    </>
  );
}
