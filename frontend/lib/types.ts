export interface IndexedDocument {
  doc_name: string;
  filter_key: string;
  filter_value: string;
}

export interface SourceDoc {
  text: string;
  doc_name: string;
  page: number;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  created_at?: string;
  sources?: Array<SourceDoc | string>;
}

export interface ChatSession {
  id: string;
  title: string;
  document_name: string;
  created_at: string;
  updated_at: string;
}

export type RetrievalMode = "hybrid" | "mmr";

export interface EvalRun {
  label: string;
  timestamp: string;
  split: string;
  search_type: string;
  n_questions: number;
  n_errors: number;
  mean_latency: number;
  mean_hit_rate: number;
  mean_mrr: number;
  correct_refusal_rate: number;
  false_refusal_rate: number;
  mean_faithfulness: number;
  mean_answer_relevancy: number;
  mean_context_precision: number;
  mean_context_recall: number;
  k: number;
  chunk_size: number;
  chat_model: string;
  judge_model: string;
}

export interface EvalQuestionRow {
  id: string;
  question: string;
  type: string;
  split: string;
  latency_seconds: number;
  hit_rate: number | null;
  mrr: number | null;
  refusal_detected: boolean;
  source_pages: number[];
  retrieved_pages: number[];
  error: string;
}
