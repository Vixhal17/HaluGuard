export type VerdictLabel = "SUPPORTED" | "CONTRADICTED" | "NOT ENOUGH INFO";

export type VerifierType = "llm" | "nli";

export type InputMode = "question" | "answer";

export interface CheckRequest {
  question?: string;
  custom_answer?: string;
  verifier: VerifierType;
}

export interface ClaimResult {
  claim: string;
  label: VerdictLabel;
  confidence: number;
  reason: string;
  evidence: string;
  source_url: string;
}

export interface PipelineStats {
  total: number;
  supported: number;
  contradicted: number;
  not_enough_info: number;
}

export interface CheckResponse {
  question: string;
  original_answer: string;
  claims: ClaimResult[];
  corrected_answer: string;
  stats: PipelineStats;
  time_taken_seconds: number;
}

export interface ExamplesResponse {
  examples: string[];
}

export type PipelineStage =
  | "generating"
  | "splitting"
  | "verifying"
  | "correcting";

export interface StreamStatusEvent {
  type: "status";
  stage: PipelineStage;
  message: string;
  index?: number;
  total?: number;
}

export interface StreamAnswerEvent {
  type: "answer";
  original_answer: string;
  question: string;
}

export interface StreamClaimsExtractedEvent {
  type: "claims_extracted";
  claims: string[];
  total: number;
}

export interface StreamClaimVerifiedEvent {
  type: "claim_verified";
  claim: ClaimResult;
  index: number;
  total: number;
}

export interface StreamCompleteEvent {
  type: "complete";
  result: CheckResponse;
}

export interface StreamErrorEvent {
  type: "error";
  status?: number;
  detail: string;
}

export type PipelineStreamEvent =
  | StreamStatusEvent
  | StreamAnswerEvent
  | StreamClaimsExtractedEvent
  | StreamClaimVerifiedEvent
  | StreamCompleteEvent
  | StreamErrorEvent;
