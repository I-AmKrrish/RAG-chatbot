import type {
  ChatMessage,
  ChatSession,
  EvalQuestionRow,
  EvalRun,
  IndexedDocument,
  RetrievalMode,
  SourceDoc,
} from "./types";

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = errBody.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function fetchDocuments(dbDir = "chroma_db") {
  return apiFetch<{ db_ready: boolean; documents: IndexedDocument[] }>(
    `/api/documents?db_dir=${encodeURIComponent(dbDir)}`
  );
}

export async function ingestPdfs(files: File[], dbDir = "chroma_db", append = false) {
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  form.append("db_dir", dbDir);
  form.append("append", String(append));
  return apiFetch<{
    status: string;
    uploaded_files: string[];
    chunks_added: number;
    documents: IndexedDocument[];
  }>("/api/ingest", {
    method: "POST",
    body: form,
  });
}

export function fetchSessions(limit = 30) {
  return apiFetch<{ sessions: ChatSession[] }>(`/api/sessions?limit=${limit}`);
}

export function createSession(title = "New Chat", documentName = "") {
  return apiFetch<{ session: ChatSession }>("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, document_name: documentName }),
  });
}

export function fetchSessionDetail(sessionId: string) {
  return apiFetch<{ session: ChatSession; messages: ChatMessage[] }>(
    `/api/sessions/${encodeURIComponent(sessionId)}`
  );
}

export function clearSession(sessionId: string) {
  return apiFetch<{ status: string; session: ChatSession }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/clear`,
    { method: "POST" }
  );
}

export function deleteSession(sessionId: string) {
  return apiFetch<{ status: string }>(
    `/api/sessions/${encodeURIComponent(sessionId)}`,
    { method: "DELETE" }
  );
}

export function sendChatQuery(params: {
  sessionId: string;
  question: string;
  dbDir?: string;
  searchType: RetrievalMode;
  filterKey?: string | null;
  filterValue?: string | null;
}) {
  return apiFetch<{
    answer: string;
    is_refusal: boolean;
    source_docs: SourceDoc[];
    latency_seconds: number;
    session: ChatSession;
  }>("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: params.sessionId,
      question: params.question,
      db_dir: params.dbDir || "chroma_db",
      search_type: params.searchType,
      filter_key: params.filterKey || null,
      filter_value: params.filterValue || null,
    }),
  });
}

export function fetchEvaluations() {
  return apiFetch<{ runs: EvalRun[] }>("/api/evaluations");
}

export function fetchEvaluationDetail(label: string) {
  return apiFetch<{ label: string; questions: EvalQuestionRow[] }>(
    `/api/evaluations/${encodeURIComponent(label)}`
  );
}
