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
