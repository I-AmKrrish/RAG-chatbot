"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { motion } from "motion/react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  BarChart3,
  BookOpen,
  CheckCircle2,
  Clock,
  MessageSquare,
  ShieldCheck,
  AlertTriangle,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import {
  fetchDocuments,
  fetchEvaluationDetail,
  fetchEvaluations,
} from "@/lib/api";
import type { EvalQuestionRow, EvalRun } from "@/lib/types";

const CHART_TOOLTIP_STYLE = {
  backgroundColor: "#111827",
  borderColor: "#293548",
  borderRadius: "8px",
  color: "#F1F5F9",
  fontSize: "12px",
  fontFamily: "var(--font-jetbrains-mono), monospace",
};

export function EvaluationDashboard() {
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [selectedLabel, setSelectedLabel] = useState<string>("");
  const [questions, setQuestions] = useState<EvalQuestionRow[]>([]);
  const [splitFilter, setSplitFilter] = useState<string>("all");
  const [searchFilter, setSearchFilter] = useState<string>("all");
  const [dbReady, setDbReady] = useState(false);
  const [docCount, setDocCount] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    async function load() {
      try {
        const [evalRes, docRes] = await Promise.all([
          fetchEvaluations(),
          fetchDocuments("chroma_db").catch(() => ({ db_ready: false, documents: [] })),
        ]);
        setRuns(evalRes.runs);
        setDbReady(docRes.db_ready);
        setDocCount(docRes.documents.length);
        if (evalRes.runs.length > 0) {
          const latest = evalRes.runs[evalRes.runs.length - 1];
          setSelectedLabel(latest.label);
        }
      } catch (err) {
        setErrorMsg(
          err instanceof Error ? err.message : "Failed to load evaluation runs."
        );
      }
    }
    void load();
  }, []);

  const filteredRuns = useMemo(() => {
    return runs.filter((r) => {
      if (splitFilter !== "all" && r.split !== splitFilter) return false;
      if (searchFilter !== "all" && r.search_type !== searchFilter) return false;
      return true;
    });
  }, [runs, splitFilter, searchFilter]);

  const activeRun = useMemo(() => {
    return (
      filteredRuns.find((r) => r.label === selectedLabel) ||
      filteredRuns[filteredRuns.length - 1] ||
      runs[runs.length - 1] ||
      null
    );
  }, [filteredRuns, runs, selectedLabel]);

  useEffect(() => {
    if (!activeRun?.label) return;
    fetchEvaluationDetail(activeRun.label)
      .then((res) => setQuestions(res.questions))
      .catch(() => setQuestions([]));
  }, [activeRun?.label]);

  const sparkData = useMemo(
    () =>
      filteredRuns.map((r) => ({
        label: r.label,
        hitRate: Number((r.mean_hit_rate * 100).toFixed(1)),
        mrr: Number(r.mean_mrr.toFixed(3)),
        faithfulness: Number(r.mean_faithfulness.toFixed(3)),
        relevancy: Number(r.mean_answer_relevancy.toFixed(3)),
        precision: Number((r.mean_context_precision * 100).toFixed(1)),
        recall: Number((r.mean_context_recall * 100).toFixed(1)),
      })),
    [filteredRuns]
  );

  const refusalPieData = useMemo(() => {
    if (!activeRun) return [];
    const correctRef = Number((activeRun.correct_refusal_rate * 100).toFixed(1));
    const falseRef = Number((activeRun.false_refusal_rate * 100).toFixed(1));
    const grounded = Math.max(0, Number((100 - falseRef).toFixed(1)));
    return [
      { name: "Grounded Pass", value: grounded, color: "#10B981" },
      { name: "Correct Refusal", value: correctRef, color: "#3B82F6" },
      { name: "False Refusal", value: falseRef, color: "#F59E0B" },
    ];
  }, [activeRun]);

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.2 }}
      className="min-h-screen flex bg-[#0B1120] text-[#F1F5F9]"
    >
      {/* Shared Left Workspace Rail */}
      <aside className="hidden lg:flex flex-col justify-between h-screen sticky top-0 bg-[#111827] border-r border-[#293548] w-[280px] shrink-0">
        <div className="flex flex-col gap-4 p-4 overflow-y-auto">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-[#1E293B] border border-[#293548] flex items-center justify-center text-[#3B82F6]">
              <BookOpen className="w-4 h-4" />
            </div>
            <div className="flex flex-col">
              <span className="text-[15px] font-semibold text-[#F1F5F9] leading-none">
                DocMind
              </span>
              <span className="font-mono text-[11px] text-[#94A3B8] mt-1">
                RAG Analytics
              </span>
            </div>
          </div>

          <nav aria-label="Workspace views" className="flex flex-col gap-1">
            <Link
              href="/"
              className="flex items-center gap-2.5 px-3 py-2 rounded-lg text-[#94A3B8] hover:text-[#F1F5F9] hover:bg-[#263349] text-[13px] font-medium transition-colors"
            >
              <MessageSquare className="w-4 h-4" />
              <span>Research Workspace</span>
            </Link>
            <Link
              href="/evaluation"
              aria-current="page"
              className="flex items-center gap-2.5 px-3 py-2 rounded-lg bg-[#002E6A] text-[#D8E2FF] border border-[#3B82F6] text-[13px] font-medium transition-colors"
            >
              <BarChart3 className="w-4 h-4 text-[#3B82F6]" />
              <span>Evaluation &amp; Analytics</span>
            </Link>
          </nav>

          {/* Saved Evaluation Runs */}
          <section className="flex flex-col gap-2">
            <h2 className="text-[11px] font-medium text-[#94A3B8] uppercase tracking-wider px-1">
              Evaluation Runs ({filteredRuns.length})
            </h2>
            <ul className="flex flex-col gap-1">
              {filteredRuns.map((run) => {
                const isSelected = activeRun?.label === run.label;
                return (
                  <li key={`${run.label}-${run.timestamp}`}>
                    <button
                      type="button"
                      onClick={() => setSelectedLabel(run.label)}
                      className={`w-full text-left px-3 py-2 rounded-lg border transition-colors cursor-pointer ${
                        isSelected
                          ? "bg-[#263349] border-[#3B82F6]"
                          : "bg-transparent border-transparent hover:bg-[#263349] hover:border-[#293548]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[12px] font-medium text-[#F1F5F9] truncate">
                          {run.label}
                        </span>
                        <span className="font-mono text-[11px] text-[#10B981]">
                          {(run.mean_hit_rate * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="font-mono text-[11px] text-[#94A3B8] mt-0.5">
                        {run.split} · {run.search_type} · n={run.n_questions}
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>
        </div>

        <footer className="p-4 border-t border-[#293548] bg-[#111827] flex flex-col gap-1">
          <div className="flex items-center gap-2">
            <span
              className={`w-2 h-2 rounded-full ${
                dbReady ? "bg-[#10B981]" : "bg-[#EF4444]"
              }`}
            />
            <span
              className={`font-mono text-[12px] ${
                dbReady ? "text-[#10B981]" : "text-[#EF4444]"
              }`}
            >
              {dbReady ? `READY · ${docCount} docs` : "NO INDEX LOADED"}
            </span>
          </div>
          <span className="font-mono text-[11px] text-[#94A3B8]">
            results/runs.csv · RAGAS
          </span>
        </footer>
      </aside>

      {/* Main Evaluation Canvas */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Header + Filter Strip */}
        <header className="sticky top-0 z-20 bg-[#111827]/95 backdrop-blur-md border-b border-[#293548] px-6 py-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="lg:hidden font-mono text-[12px] text-[#3B82F6] hover:underline"
            >
              ← Workspace
            </Link>
            <h1 className="text-[18px] font-semibold text-[#F1F5F9]">
              Evaluation &amp; Analytics
            </h1>
            {activeRun && (
              <Badge
                variant="outline"
                className="font-mono text-[11px] bg-[#1E293B] border-[#293548] text-[#3B82F6]"
              >
                {activeRun.label}
              </Badge>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Filter by split"
              value={splitFilter}
              onChange={(e) => setSplitFilter(e.target.value)}
              className="rounded-md bg-[#1E293B] border border-[#293548] px-2.5 py-1.5 font-mono text-[12px] text-[#F1F5F9] focus:border-[#3B82F6] focus:outline-none"
            >
              <option value="all">Split: All</option>
              <option value="dev">Split: dev</option>
              <option value="heldout">Split: heldout</option>
            </select>
            <select
              aria-label="Filter by retrieval engine"
              value={searchFilter}
              onChange={(e) => setSearchFilter(e.target.value)}
              className="rounded-md bg-[#1E293B] border border-[#293548] px-2.5 py-1.5 font-mono text-[12px] text-[#F1F5F9] focus:border-[#3B82F6] focus:outline-none"
            >
              <option value="all">Engine: All</option>
              <option value="hybrid">Engine: hybrid</option>
              <option value="mmr">Engine: mmr</option>
              <option value="similarity">Engine: similarity</option>
            </select>
          </div>
        </header>

        <main className="p-6 max-w-[1200px] w-full mx-auto flex flex-col gap-6">
          {errorMsg && (
            <div className="rounded-lg bg-[#68000A] border border-[#EF4444] text-[#FFDAD7] px-4 py-3 text-[13px]">
              {errorMsg}
            </div>
          )}

          {/* 4 Hero KPI Sparkline Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
            {[
              {
                title: "Hit Rate @ 4",
                value: activeRun
                  ? `${(activeRun.mean_hit_rate * 100).toFixed(1)}%`
                  : "—",
                dataKey: "hitRate",
                color: "#10B981",
                sub: activeRun ? `${activeRun.search_type} · ${activeRun.split}` : "",
              },
              {
                title: "Mean Reciprocal Rank",
                value: activeRun ? activeRun.mean_mrr.toFixed(4) : "—",
                dataKey: "mrr",
                color: "#3B82F6",
                sub: "Rank-weighted precision",
              },
              {
                title: "Faithfulness (RAGAS)",
                value:
                  activeRun && activeRun.mean_faithfulness > 0
                    ? activeRun.mean_faithfulness.toFixed(4)
                    : "N/A",
                dataKey: "faithfulness",
                color: "#6366F1",
                sub: "Groundedness vs context",
              },
              {
                title: "Answer Relevancy",
                value:
                  activeRun && activeRun.mean_answer_relevancy > 0
                    ? activeRun.mean_answer_relevancy.toFixed(4)
                    : "N/A",
                dataKey: "relevancy",
                color: "#F59E0B",
                sub: "Query alignment score",
              },
            ].map((kpi, idx) => (
              <motion.div
                key={kpi.title}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.2, delay: idx * 0.05 }}
              >
                <Card className="bg-[#111827] border-[#293548] p-4 gap-2 shadow-none">
                  <div className="flex items-center justify-between">
                    <span className="text-[12px] font-medium text-[#94A3B8]">
                      {kpi.title}
                    </span>
                    <span className="font-mono text-[11px] text-[#94A3B8]">
                      {kpi.sub}
                    </span>
                  </div>
                  <div className="font-mono text-[24px] font-semibold text-[#F1F5F9] tabular-nums">
                    {kpi.value}
                  </div>
                  <div className="h-[52px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={sparkData}>
                        <Area
                          type="monotone"
                          dataKey={kpi.dataKey}
                          stroke={kpi.color}
                          fill={kpi.color}
                          fillOpacity={0.18}
                          strokeWidth={2}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </Card>
              </motion.div>
            ))}
          </div>

          {/* Middle Row: Benchmark Comparison BarChart + Refusal & Grounding Donut */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <Card className="lg:col-span-2 bg-[#111827] border-[#293548] p-5 gap-4 shadow-none">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-[15px] font-semibold text-[#F1F5F9]">
                    Benchmark Comparison
                  </h2>
                  <p className="text-[12px] text-[#94A3B8]">
                    Hit Rate @ 4 (%) and MRR (×100) across evaluation runs
                  </p>
                </div>
              </div>
              <div className="h-[250px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={sparkData.map((d) => ({
                      ...d,
                      mrrPct: Number((d.mrr * 100).toFixed(1)),
                    }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#293548" />
                    <XAxis
                      dataKey="label"
                      stroke="#94A3B8"
                      fontSize={11}
                      tickLine={false}
                    />
                    <YAxis
                      stroke="#94A3B8"
                      fontSize={11}
                      domain={[0, 100]}
                      tickLine={false}
                    />
                    <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                    <Bar
                      dataKey="hitRate"
                      name="Hit Rate @ 4 (%)"
                      fill="#10B981"
                      radius={[4, 4, 0, 0]}
                    />
                    <Bar
                      dataKey="mrrPct"
                      name="MRR (×100)"
                      fill="#3B82F6"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card className="bg-[#111827] border-[#293548] p-5 gap-4 shadow-none">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-[15px] font-semibold text-[#F1F5F9]">
                    Refusal &amp; Grounding
                  </h2>
                  <p className="text-[12px] text-[#94A3B8]">
                    Boundary enforcement on {activeRun?.label || "run"}
                  </p>
                </div>
                <ShieldCheck className="w-4 h-4 text-[#10B981]" />
              </div>

              <div className="h-[170px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={refusalPieData}
                      dataKey="value"
                      nameKey="name"
                      innerRadius={45}
                      outerRadius={70}
                      paddingAngle={3}
                    >
                      {refusalPieData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                  </PieChart>
                </ResponsiveContainer>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div className="rounded-md bg-[#1E293B] border border-[#293548] p-2.5">
                  <div className="text-[11px] text-[#94A3B8]">Correct Refusal</div>
                  <div className="font-mono text-[15px] font-semibold text-[#10B981]">
                    {activeRun
                      ? `${(activeRun.correct_refusal_rate * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
                <div className="rounded-md bg-[#1E293B] border border-[#293548] p-2.5">
                  <div className="text-[11px] text-[#94A3B8]">False Refusal</div>
                  <div className="font-mono text-[15px] font-semibold text-[#F59E0B]">
                    {activeRun
                      ? `${(activeRun.false_refusal_rate * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
              </div>
            </Card>
          </div>

          {/* Bottom Row: Metric Trends + Operational Stats */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <Card className="lg:col-span-2 bg-[#111827] border-[#293548] p-5 gap-4 shadow-none">
              <h2 className="text-[15px] font-semibold text-[#F1F5F9]">
                Metric Trends
              </h2>
              <div className="h-[210px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={sparkData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#293548" />
                    <XAxis dataKey="label" stroke="#94A3B8" fontSize={11} />
                    <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 100]} />
                    <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                    <Area
                      type="monotone"
                      dataKey="hitRate"
                      name="Hit Rate @ 4 (%)"
                      stroke="#10B981"
                      fill="#10B981"
                      fillOpacity={0.15}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card className="bg-[#111827] border-[#293548] p-5 gap-3 shadow-none">
              <h2 className="text-[15px] font-semibold text-[#F1F5F9]">
                Operational Telemetry
              </h2>
              <div className="flex flex-col gap-2.5">
                <div className="flex items-center justify-between rounded-md bg-[#1E293B] border border-[#293548] px-3 py-2">
                  <span className="flex items-center gap-2 text-[13px] text-[#94A3B8]">
                    <Clock className="w-4 h-4 text-[#3B82F6]" />
                    Mean Latency
                  </span>
                  <span className="font-mono text-[13px] text-[#F1F5F9]">
                    {activeRun ? `${activeRun.mean_latency.toFixed(2)}s` : "—"}
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-md bg-[#1E293B] border border-[#293548] px-3 py-2">
                  <span className="flex items-center gap-2 text-[13px] text-[#94A3B8]">
                    <Activity className="w-4 h-4 text-[#10B981]" />
                    Questions / Errors
                  </span>
                  <span className="font-mono text-[13px] text-[#F1F5F9]">
                    {activeRun
                      ? `${activeRun.n_questions} / ${activeRun.n_errors}`
                      : "—"}
                  </span>
                </div>
                <div className="rounded-md bg-[#1E293B] border border-[#293548] px-3 py-2 flex flex-col gap-1">
                  <span className="text-[11px] text-[#94A3B8]">Models</span>
                  <span className="font-mono text-[11px] text-[#F1F5F9] truncate">
                    Chat: {activeRun?.chat_model || "—"}
                  </span>
                  <span className="font-mono text-[11px] text-[#94A3B8] truncate">
                    Judge: {activeRun?.judge_model || "—"}
                  </span>
                </div>
              </div>
            </Card>
          </div>

          {/* Per-Question Audit Table */}
          {questions.length > 0 && (
            <Card className="bg-[#111827] border-[#293548] p-5 gap-3 shadow-none">
              <div className="flex items-center justify-between">
                <h2 className="text-[15px] font-semibold text-[#F1F5F9]">
                  Per-Question Audit ({activeRun?.label})
                </h2>
                <span className="font-mono text-[12px] text-[#94A3B8]">
                  {questions.length} items
                </span>
              </div>
              <div className="overflow-x-auto rounded-md border border-[#293548]">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="bg-[#1E293B] border-b border-[#293548] font-mono text-[11px] text-[#94A3B8]">
                      <th className="px-3 py-2">ID</th>
                      <th className="px-3 py-2">Question</th>
                      <th className="px-3 py-2">Type</th>
                      <th className="px-3 py-2">Hit@4</th>
                      <th className="px-3 py-2">MRR</th>
                      <th className="px-3 py-2">Refusal</th>
                      <th className="px-3 py-2">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#293548] text-[12px]">
                    {questions.map((q) => (
                      <tr key={q.id} className="hover:bg-[#1E293B]/60">
                        <td className="px-3 py-2 font-mono text-[#3B82F6]">
                          {q.id}
                        </td>
                        <td className="px-3 py-2 text-[#F1F5F9] max-w-[380px] truncate">
                          {q.question}
                        </td>
                        <td className="px-3 py-2 font-mono text-[#94A3B8]">
                          {q.type}
                        </td>
                        <td className="px-3 py-2 font-mono">
                          {q.hit_rate === null ? (
                            <span className="text-[#94A3B8]">N/A</span>
                          ) : q.hit_rate === 1 ? (
                            <span className="inline-flex items-center gap-1 text-[#10B981]">
                              <CheckCircle2 className="w-3.5 h-3.5" /> 1
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-[#F59E0B]">
                              <AlertTriangle className="w-3.5 h-3.5" /> 0
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2 font-mono text-[#F1F5F9]">
                          {q.mrr === null ? "N/A" : q.mrr.toFixed(2)}
                        </td>
                        <td className="px-3 py-2 font-mono">
                          {q.refusal_detected ? (
                            <span className="text-[#F59E0B]">Yes</span>
                          ) : (
                            <span className="text-[#94A3B8]">No</span>
                          )}
                        </td>
                        <td className="px-3 py-2 font-mono text-[#94A3B8]">
                          {q.latency_seconds.toFixed(2)}s
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </main>
      </div>
    </motion.div>
  );
}
