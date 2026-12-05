"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { AnimatePresence, motion } from "motion/react";
import {
  ArrowUp,
  FolderOpen,
  GitCompare,
  Layers,
  Loader2,
  Menu,
  ShieldAlert,
  ShieldCheck,
  Sigma,
  TrendingUp,
  Zap,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import {
  clearSession,
  createSession,
  deleteSession,
  fetchDocuments,
  fetchEvaluations,
  fetchSessionDetail,
  fetchSessions,
  ingestPdfs,
  sendChatQuery,
} from "@/lib/api";
import type {
  ChatMessage,
  ChatSession,
  EvalRun,
  IndexedDocument,
  RetrievalMode,
} from "@/lib/types";
import { Sidebar } from "./Sidebar";
import { SourceAccordion } from "./SourceAccordion";

const STARTER_PROMPTS = [
  {
    title: "Summarize architecture",
    desc: "Map out layers, gating mechanisms, and data flow.",
    prompt: "Summarize the main architecture described in the documents.",
    icon: Layers,
  },
  {
    title: "Key equations & terms",
    desc: "Extract formal notation and parameter definitions.",
    prompt: "List the key equations or formal definitions in the documents.",
    icon: Sigma,
  },
  {
    title: "Compare core concepts",
    desc: "Cross-reference findings across indexed papers.",
    prompt: "Compare the core concepts discussed across the indexed documents.",
    icon: GitCompare,
  },
];

function isRefusalText(text: string): boolean {
  return text.toLowerCase().includes("could not find the answer");
}

export function Workspace() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [dbReady, setDbReady] = useState(false);
  const [documents, setDocuments] = useState<IndexedDocument[]>([]);
  const [selectedScope, setSelectedScope] = useState("All Documents");
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");

  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string>("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [latestRun, setLatestRun] = useState<EvalRun | null>(null);

  const [input, setInput] = useState("");
  const [isQuerying, setIsQuerying] = useState(false);
  const [isIndexing, setIsIndexing] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  useEffect(() => {
    async function init() {
      try {
        const [docRes, sessRes, evalRes] = await Promise.all([
          fetchDocuments("chroma_db"),
          fetchSessions(30),
          fetchEvaluations().catch(() => ({ runs: [] })),
        ]);
        setDbReady(docRes.db_ready);
        setDocuments(docRes.documents);

        if (evalRes.runs.length > 0) {
          setLatestRun(evalRes.runs[evalRes.runs.length - 1]);
        }

        if (sessRes.sessions.length > 0) {
          setSessions(sessRes.sessions);
          const firstId = sessRes.sessions[0].id;
          setActiveSessionId(firstId);
          const detail = await fetchSessionDetail(firstId);
          setMessages(detail.messages);
        } else {
          const created = await createSession("New Chat");
          setSessions([created.session]);
          setActiveSessionId(created.session.id);
          setMessages([]);
        }
      } catch (err) {
        setErrorBanner(
          err instanceof Error
            ? `Backend unavailable: ${err.message}. Start FastAPI with 'uvicorn api:app --reload'.`
            : "Backend unavailable."
        );
      }
    }
    void init();
  }, []);

  const activeSession = sessions.find((s) => s.id === activeSessionId);
  const activeTitle = activeSession?.title || "New Chat";

  const handleNewChat = async () => {
    setErrorBanner(null);
    const created = await createSession("New Chat");
    setSessions((prev) => [created.session, ...prev]);
    setActiveSessionId(created.session.id);
    setMessages([]);
    setMobileOpen(false);
  };

  const handleSelectSession = async (id: string) => {
    setErrorBanner(null);
    setActiveSessionId(id);
    const detail = await fetchSessionDetail(id);
    setMessages(detail.messages);
    setMobileOpen(false);
  };

  const handleClearSession = async () => {
    if (!activeSessionId) return;
    const res = await clearSession(activeSessionId);
    setMessages([]);
    setSessions((prev) =>
      prev.map((s) => (s.id === activeSessionId ? res.session : s))
    );
  };

  const handleDeleteSession = async (id: string) => {
    await deleteSession(id);
    const remaining = sessions.filter((s) => s.id !== id);
    if (remaining.length > 0) {
      setSessions(remaining);
      if (id === activeSessionId) {
        setActiveSessionId(remaining[0].id);
        const detail = await fetchSessionDetail(remaining[0].id);
        setMessages(detail.messages);
      }
    } else {
      const created = await createSession("New Chat");
      setSessions([created.session]);
      setActiveSessionId(created.session.id);
      setMessages([]);
    }
  };

  const handleUploadPdfs = async (files: File[], append: boolean) => {
    setErrorBanner(null);
    setIsIndexing(true);
    try {
      const res = await ingestPdfs(files, "chroma_db", append);
      setDbReady(true);
      setDocuments(res.documents);
      setSelectedScope("All Documents");
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "PDF indexing failed.");
    } finally {
      setIsIndexing(false);
    }
  };

  const submitQuery = async (questionText: string) => {
    const trimmed = questionText.trim();
    if (!trimmed || !activeSessionId || isQuerying || !dbReady) return;

    setErrorBanner(null);
    setInput("");
    setIsQuerying(true);

    const optimisticUser: ChatMessage = { role: "user", content: trimmed };
    setMessages((prev) => [...prev, optimisticUser]);

    try {
      const matchedDoc =
        selectedScope !== "All Documents"
          ? documents.find((d) => d.doc_name === selectedScope)
          : undefined;

      const res = await sendChatQuery({
        sessionId: activeSessionId,
        question: trimmed,
        dbDir: "chroma_db",
        searchType: retrievalMode,
        filterKey: matchedDoc?.filter_key,
        filterValue: matchedDoc?.filter_value,
      });

      const assistantMsg: ChatMessage = {
        role: "assistant",
        content: res.answer,
        sources: res.source_docs,
      };
      setMessages((prev) => [...prev, assistantMsg]);
      setSessions((prev) =>
        prev.map((s) => (s.id === res.session.id ? res.session : s))
      );
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setIsQuerying(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.2 }}
      className="min-h-screen flex bg-[#0B1120] text-[#F1F5F9]"
    >
      <Sidebar
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        dbReady={dbReady}
        documents={documents}
        selectedScope={selectedScope}
        onSelectScope={setSelectedScope}
        retrievalMode={retrievalMode}
        onSelectRetrievalMode={setRetrievalMode}
        sessions={sessions}
        activeSessionId={activeSessionId}
        onNewChat={() => void handleNewChat()}
        onSelectSession={(id) => void handleSelectSession(id)}
        onClearSession={() => void handleClearSession()}
        onDeleteSession={(id) => void handleDeleteSession(id)}
        onUploadPdfs={handleUploadPdfs}
        isIndexing={isIndexing}
        latestRun={latestRun}
      />

      <div className="flex-1 flex flex-col min-w-0 min-h-screen">
        {/* Sticky Top Context Bar */}
        <header className="sticky top-0 z-20 bg-[#111827]/95 backdrop-blur-md border-b border-[#293548] px-6 py-3 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label="Open workspace sidebar"
              className="lg:hidden inline-flex items-center justify-center w-8 h-8 rounded-md bg-[#1E293B] border border-[#293548] text-[#F1F5F9]"
            >
              <Menu className="w-4 h-4" />
            </button>
            <h1 className="text-[15px] font-semibold text-[#F1F5F9] truncate">
              {activeTitle}
            </h1>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <Badge
              variant="outline"
              className="gap-1.5 px-2.5 py-1 rounded-full bg-[#1E293B] border-[#293548] font-mono text-[12px] text-[#F1F5F9] font-normal"
            >
              <FolderOpen className="w-3.5 h-3.5 text-[#3B82F6]" />
              Scope: {selectedScope}
            </Badge>
            <Badge
              variant="outline"
              className="hidden sm:inline-flex gap-1.5 px-2.5 py-1 rounded-full bg-[#1E293B] border-[#293548] font-mono text-[12px] text-[#F1F5F9] font-normal"
            >
              <Zap className="w-3.5 h-3.5 text-[#10B981]" />
              Engine: {retrievalMode === "hybrid" ? "Hybrid + Re-rank" : "Standard MMR"}
            </Badge>
          </div>
        </header>

        {/* Centered 820px Conversational Canvas */}
        <main className="flex-1 flex flex-col justify-between max-w-[820px] w-full mx-auto px-4 sm:px-6 py-6 gap-6">
          {errorBanner && (
            <div className="rounded-lg bg-[#68000A] border border-[#EF4444] text-[#FFDAD7] px-4 py-3 text-[13px]">
              {errorBanner}
            </div>
          )}

          {messages.length === 0 ? (
            <motion.section
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25, ease: "easeOut" }}
              className="flex flex-col gap-6 my-auto py-6"
            >
              <Card className="rounded-xl bg-[#111827] border-[#293548] p-6 gap-3 shadow-none">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="w-5 h-5 text-[#10B981]" />
                  <h2 className="text-[18px] font-semibold text-[#F1F5F9]">
                    Strictly Grounded Document Research
                  </h2>
                </div>
                <p className="text-[15px] leading-relaxed text-[#94A3B8]">
                  Every DocMind answer is synthesized exclusively from your indexed PDF chunks
                  with verifiable page citations. If a claim is outside your Knowledge Scope,
                  DocMind enforces a strict boundary refusal instead of guessing.
                </p>
                {dbReady ? (
                  <Badge
                    variant="outline"
                    className="gap-2 px-3 py-1.5 rounded-md bg-[#003824] border-[#10B981] text-[#6FFBBE] font-mono text-[12px] w-fit font-normal"
                  >
                    <span className="w-2 h-2 rounded-full bg-[#10B981]" />
                    Vector store ready · {documents.length} PDF(s) indexed in ChromaDB
                  </Badge>
                ) : (
                  <Badge
                    variant="outline"
                    className="gap-2 px-3 py-1.5 rounded-md bg-[#68000A] border-[#EF4444] text-[#FFDAD7] font-mono text-[12px] w-fit font-normal"
                  >
                    No database loaded — drop PDFs in the left rail to begin
                  </Badge>
                )}
              </Card>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {STARTER_PROMPTS.map((item) => {
                  const Icon = item.icon;
                  return (
                    <motion.button
                      key={item.title}
                      type="button"
                      whileHover={{ y: -2 }}
                      whileTap={{ scale: 0.98 }}
                      disabled={!dbReady || isQuerying}
                      onClick={() => void submitQuery(item.prompt)}
                      className="text-left rounded-lg bg-[#111827] border border-[#293548] p-4 hover:bg-[#263349] hover:border-[#3B82F6] disabled:opacity-50 disabled:cursor-not-allowed transition-colors cursor-pointer flex flex-col gap-1.5"
                    >
                      <div className="flex items-center gap-2">
                        <Icon className="w-4 h-4 text-[#3B82F6] shrink-0" />
                        <span className="text-[13px] font-semibold text-[#F1F5F9]">
                          {item.title}
                        </span>
                      </div>
                      <p className="text-[12px] text-[#94A3B8]">{item.desc}</p>
                    </motion.button>
                  );
                })}

                <motion.div whileHover={{ y: -2 }} whileTap={{ scale: 0.98 }}>
                  <Link
                    href="/evaluation"
                    className="h-full rounded-lg bg-[#131C2E] border border-[#293548] p-4 hover:bg-[#263349] hover:border-[#10B981] transition-colors flex flex-col gap-1.5"
                  >
                    <div className="flex items-center gap-2">
                      <TrendingUp className="w-4 h-4 text-[#10B981] shrink-0" />
                      <span className="text-[13px] font-semibold text-[#F1F5F9]">
                        Evaluate Quality
                      </span>
                    </div>
                    <p className="text-[12px] text-[#94A3B8]">
                      Track Hit@4, MRR, and RAGAS analytics.
                    </p>
                  </Link>
                </motion.div>
              </div>
            </motion.section>
          ) : (
            <section className="flex flex-col gap-6">
              <AnimatePresence initial={false}>
                {messages.map((msg, idx) => {
                  if (msg.role === "user") {
                    return (
                      <motion.div
                        key={`u-${idx}`}
                        initial={{ opacity: 0, y: 10 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.18, ease: "easeOut" }}
                        className="flex justify-end"
                      >
                        <div className="max-w-[72%] rounded-2xl rounded-br-sm bg-[#1D4ED8] text-white px-4 py-3 text-[15px] leading-relaxed whitespace-pre-wrap">
                          {msg.content}
                        </div>
                      </motion.div>
                    );
                  }

                  const refusal = isRefusalText(msg.content);
                  return (
                    <motion.div
                      key={`a-${idx}`}
                      initial={{ opacity: 0, y: 12 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.22, ease: "easeOut" }}
                      className="flex flex-col gap-2.5"
                    >
                      <article
                        className={`rounded-lg bg-[#131C2E] border border-[#293548] p-5 flex flex-col gap-3 border-l-[3px] ${
                          refusal ? "border-l-[#F59E0B]" : "border-l-[#3B82F6]"
                        }`}
                      >
                        <header className="flex items-center justify-between gap-2">
                          {refusal ? (
                            <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#472A00] border border-[#F59E0B] text-[#FFDDB8] text-[12px] font-medium">
                              <ShieldAlert className="w-3.5 h-3.5" />
                              Strict Refusal · Out of Domain
                            </span>
                          ) : (
                            <span className="text-[12px] font-medium text-[#3B82F6] uppercase tracking-wider">
                              DocMind · Grounded Answer
                            </span>
                          )}
                        </header>
                        <div className="text-[15px] leading-relaxed text-[#F1F5F9] whitespace-pre-wrap">
                          {msg.content}
                        </div>
                      </article>

                      {msg.sources && msg.sources.length > 0 && (
                        <SourceAccordion sources={msg.sources} />
                      )}
                    </motion.div>
                  );
                })}
              </AnimatePresence>

              {/* Animated Retrieval Loading Card */}
              <AnimatePresence>
                {isQuerying && (
                  <motion.div
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -4 }}
                    className="rounded-lg bg-[#131C2E] border border-[#293548] border-l-[3px] border-l-[#3B82F6] p-4 flex items-center gap-3"
                  >
                    <Loader2 className="w-4 h-4 text-[#3B82F6] animate-spin shrink-0" />
                    <div className="flex flex-col gap-0.5">
                      <span className="font-mono text-[12px] text-[#F1F5F9]">
                        Retrieving via{" "}
                        {retrievalMode === "hybrid"
                          ? "BM25 + Dense + FlashRank"
                          : "Standard MMR"}
                        ...
                      </span>
                      <span className="font-mono text-[11px] text-[#94A3B8]">
                        Synthesizing grounded response with page citations
                      </span>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </section>
          )}

          {/* Sticky Floating Composer */}
          <div className="sticky bottom-4 z-20 pt-2">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void submitQuery(input);
              }}
              className="rounded-xl bg-[#111827]/90 backdrop-blur-md border border-[#293548] p-2 flex flex-col gap-1.5"
            >
              <div className="flex items-center gap-2">
                <Input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  disabled={!dbReady || isQuerying}
                  placeholder={
                    dbReady
                      ? "Ask a grounded question across your PDFs (Enter to send)..."
                      : "Upload PDFs in the sidebar to enable chat..."
                  }
                  className="flex-1 bg-transparent border-0 shadow-none focus-visible:ring-0 px-3 py-2 text-[15px] text-[#F1F5F9] placeholder:text-[#94A3B8]"
                />
                <motion.div whileTap={{ scale: 0.92 }}>
                  <Button
                    type="submit"
                    size="icon"
                    disabled={!dbReady || isQuerying || !input.trim()}
                    aria-label="Send query"
                    className="w-9 h-9 rounded-full bg-[#2563EB] hover:bg-[#1D4ED8] text-white cursor-pointer shrink-0"
                  >
                    <ArrowUp className="w-4 h-4" />
                  </Button>
                </motion.div>
              </div>
            </form>
          </div>
        </main>
      </div>
    </motion.div>
  );
}
