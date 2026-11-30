"use client";

import { useEffect, useRef, useState } from "react";
import { AnswerComparison } from "@/components/AnswerComparison";
import { ClaimCard } from "@/components/ClaimCard";
import { ErrorAlert } from "@/components/ErrorAlert";
import { PipelineStepper } from "@/components/PipelineStepper";
import { QuestionInput } from "@/components/QuestionInput";
import { ScoreCard } from "@/components/ScoreCard";
import { getExamples, streamCheckAnswer } from "@/lib/api";
import type {
  CheckResponse,
  ClaimResult,
  InputMode,
  PipelineStage,
  VerdictLabel,
  VerifierType,
} from "@/types";

type RequestStatus = "idle" | "loading" | "success" | "error";
type ClaimFilter = "ALL" | VerdictLabel;

interface HistoryEntry {
  id: string;
  label: string;
  response: CheckResponse;
}

const HISTORY_STORAGE_KEY = "hallucination_detector_history_v1";
const MAX_HISTORY_ITEMS = 5;

const FILTER_OPTIONS: ReadonlyArray<{ id: ClaimFilter; label: string }> = [
  { id: "ALL", label: "All" },
  { id: "CONTRADICTED", label: "Contradicted" },
  { id: "SUPPORTED", label: "Supported" },
  { id: "NOT ENOUGH INFO", label: "Not Enough Info" },
];

export default function HomePage() {
  const [inputText, setInputText] = useState<string>("");
  const [mode, setMode] = useState<InputMode>("question");
  const [verifier, setVerifier] = useState<VerifierType>("llm");
  const [examples, setExamples] = useState<string[]>([]);
  const [examplesError, setExamplesError] = useState<string | null>(null);
  const [status, setStatus] = useState<RequestStatus>("idle");
  const [result, setResult] = useState<CheckResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [claimFilter, setClaimFilter] = useState<ClaimFilter>("ALL");
  const [history, setHistory] = useState<HistoryEntry[]>([]);

  const [streamStage, setStreamStage] = useState<PipelineStage>("generating");
  const [streamMessage, setStreamMessage] = useState<string>(
    "Connecting to verification pipeline..."
  );
  const [streamAnswer, setStreamAnswer] = useState<string | null>(null);
  const [streamClaims, setStreamClaims] = useState<ClaimResult[]>([]);
  const [streamTotalClaims, setStreamTotalClaims] = useState<number | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let initialHistory: HistoryEntry[] = [];
    try {
      const rawHistory = window.localStorage.getItem(HISTORY_STORAGE_KEY);
      if (rawHistory) {
        const parsed = JSON.parse(rawHistory) as HistoryEntry[];
        if (Array.isArray(parsed)) {
          initialHistory = parsed.slice(0, MAX_HISTORY_ITEMS);
        }
      }
    } catch {
      // Ignore corrupt localStorage history.
    }

    queueMicrotask(() => {
      if (initialHistory.length > 0) {
        setHistory(initialHistory);
      }
    });

    getExamples()
      .then((items) => {
        setExamples(items);
        setExamplesError(null);
      })
      .catch(() => {
        setExamplesError(
          "Backend offline: example questions could not be loaded."
        );
      });

    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
    };
  }, []);

  function saveToHistory(response: CheckResponse) {
    const label =
      response.question && response.question !== "Custom text verification"
        ? response.question
        : response.original_answer.slice(0, 60);
    const entry: HistoryEntry = {
      id: `${Date.now()}`,
      label,
      response,
    };
    setHistory((prev) => {
      const deduplicated = prev.filter((item) => item.label !== label);
      const next = [entry, ...deduplicated].slice(0, MAX_HISTORY_ITEMS);
      try {
        window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage errors.
      }
      return next;
    });
  }

  function handleSelectHistory(entry: HistoryEntry) {
    if (status === "loading") return;
    setResult(entry.response);
    setClaimFilter("ALL");
    setErrorMessage(null);
    setStatus("success");
  }

  function handleClearHistory() {
    setHistory([]);
    try {
      window.localStorage.removeItem(HISTORY_STORAGE_KEY);
    } catch {
      // Ignore storage errors.
    }
  }

  function clearErrorIfNeeded() {
    if (status === "error") {
      setErrorMessage(null);
      setStatus("idle");
    }
  }

  function handleInputChange(value: string) {
    setInputText(value);
    clearErrorIfNeeded();
  }

  function handleModeChange(nextMode: InputMode) {
    setMode(nextMode);
    clearErrorIfNeeded();
  }

  function handleSelectExample(example: string) {
    setMode("question");
    setInputText(example);
    clearErrorIfNeeded();
  }

  async function handleSubmit() {
    const trimmed = inputText.trim();
    const minLength = mode === "answer" ? 10 : 5;
    const maxLength = mode === "answer" ? 3000 : 500;
    if (trimmed.length < minLength || trimmed.length > maxLength) {
      setErrorMessage(
        `Input must be between ${minLength} and ${maxLength} characters.`
      );
      setResult(null);
      setStatus("error");
      return;
    }

    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setStatus("loading");
    setErrorMessage(null);
    setResult(null);
    setClaimFilter("ALL");
    setStreamStage(mode === "answer" ? "splitting" : "generating");
    setStreamMessage("Connecting to verification pipeline...");
    setStreamAnswer(null);
    setStreamClaims([]);
    setStreamTotalClaims(null);

    try {
      let receivedComplete = false;
      for await (const event of streamCheckAnswer(
        trimmed,
        verifier,
        mode,
        controller.signal
      )) {
        if (event.type === "status") {
          setStreamStage(event.stage);
          setStreamMessage(event.message);
        } else if (event.type === "answer") {
          setStreamAnswer(event.original_answer);
        } else if (event.type === "claims_extracted") {
          setStreamTotalClaims(event.total);
        } else if (event.type === "claim_verified") {
          setStreamClaims((prev) => [...prev, event.claim]);
        } else if (event.type === "complete") {
          receivedComplete = true;
          setResult(event.result);
          setStatus("success");
          saveToHistory(event.result);
        } else if (event.type === "error") {
          throw new Error(event.detail);
        }
      }

      if (!receivedComplete && !controller.signal.aborted) {
        throw new Error("Stream ended before pipeline completed.");
      }
    } catch (err: unknown) {
      if (controller.signal.aborted) {
        return;
      }
      const message =
        err instanceof Error ? err.message : "An unexpected error occurred.";
      setErrorMessage(message);
      setStatus("error");
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  }

  const isLoading = status === "loading";
  const filteredClaims = result
    ? result.claims.filter(
        (claim) => claimFilter === "ALL" || claim.label === claimFilter
      )
    : [];

  return (
    <div className="min-h-screen bg-page text-primary">
      <header className="border-b border-border bg-surface">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <div className="space-y-0.5">
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="text-lg font-semibold text-primary sm:text-xl">
                LLM Hallucination Detector
              </h1>
              <span className="rounded-full border border-border bg-subtle px-2.5 py-0.5 text-xs font-medium text-secondary">
                Groq LLM · Wikipedia · DeBERTa NLI
              </span>
            </div>
            <p className="text-xs text-secondary sm:text-sm">
              Decompose answers into atomic claims, verify against Wikipedia,
              and synthesize grounded corrections.
            </p>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-4 py-8 sm:px-6 space-y-6">
        <QuestionInput
          inputText={inputText}
          mode={mode}
          verifier={verifier}
          examples={examples}
          examplesError={examplesError}
          isLoading={isLoading}
          showEmptyHelp={status === "idle"}
          onInputChange={handleInputChange}
          onModeChange={handleModeChange}
          onVerifierChange={setVerifier}
          onSelectExample={handleSelectExample}
          onSubmit={handleSubmit}
        />

        {history.length > 0 && !isLoading && (
          <section
            aria-label="Recent checks"
            className="rounded-xl border border-border bg-surface p-4 shadow-sm space-y-2.5"
          >
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-semibold uppercase tracking-wide text-secondary">
                Recent Checks
              </h2>
              <button
                type="button"
                onClick={handleClearHistory}
                className="text-xs font-medium text-secondary hover:text-primary"
              >
                Clear history
              </button>
            </div>
            <div className="flex flex-wrap gap-2">
              {history.map((entry) => (
                <button
                  key={entry.id}
                  type="button"
                  onClick={() => handleSelectHistory(entry)}
                  className="max-w-xs truncate rounded-lg border border-border bg-subtle px-3 py-1.5 text-xs font-medium text-primary transition-colors hover:bg-page focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                  title={entry.label}
                >
                  {entry.label}
                </button>
              ))}
            </div>
          </section>
        )}

        {status === "error" && errorMessage && (
          <ErrorAlert
            message={errorMessage}
            isLoading={isLoading}
            onRetry={handleSubmit}
          />
        )}

        {isLoading && (
          <div className="space-y-4">
            <PipelineStepper
              currentStage={streamStage}
              message={streamMessage}
              verifiedCount={streamClaims.length}
              totalClaims={streamTotalClaims}
              skipGeneration={mode === "answer"}
            />

            {streamAnswer && (
              <section
                aria-label="Generated answer draft"
                className="rounded-xl border border-border bg-surface p-5 shadow-sm space-y-2"
              >
                <h2 className="text-xs font-semibold uppercase tracking-wide text-secondary">
                  {mode === "answer" ? "Input Answer" : "Generated Answer"}
                </h2>
                <p className="text-sm text-primary whitespace-pre-wrap leading-relaxed">
                  {streamAnswer}
                </p>
              </section>
            )}

            {streamClaims.length > 0 && (
              <section
                aria-label="Streaming verified claims"
                className="space-y-3"
              >
                <h2 className="text-base font-semibold text-primary">
                  Claims Verified ({streamClaims.length}
                  {streamTotalClaims !== null
                    ? ` of ${streamTotalClaims}`
                    : ""}
                  )
                </h2>
                <div className="space-y-3">
                  {streamClaims.map((claim, index) => (
                    <ClaimCard
                      key={`${index}-${claim.claim}`}
                      claim={claim}
                      index={index}
                    />
                  ))}
                </div>
              </section>
            )}
          </div>
        )}

        {status === "success" && result && (
          <div className="space-y-6">
            <ScoreCard
              stats={result.stats}
              timeTakenSeconds={result.time_taken_seconds}
            />

            <AnswerComparison
              originalAnswer={result.original_answer}
              correctedAnswer={result.corrected_answer}
            />

            <section aria-label="Verified claims" className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-base font-semibold text-primary">
                  Verified Claims ({filteredClaims.length})
                </h2>

                <div
                  className="flex flex-wrap items-center gap-1.5"
                  role="group"
                  aria-label="Filter claims by verdict"
                >
                  {FILTER_OPTIONS.map((option) => {
                    const count =
                      option.id === "ALL"
                        ? result.claims.length
                        : result.claims.filter((c) => c.label === option.id)
                            .length;
                    const active = claimFilter === option.id;
                    return (
                      <button
                        key={option.id}
                        type="button"
                        onClick={() => setClaimFilter(option.id)}
                        className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                          active
                            ? "border-accent bg-accent text-accent-text"
                            : "border-border bg-surface text-secondary hover:bg-subtle hover:text-primary"
                        }`}
                      >
                        {option.label} ({count})
                      </button>
                    );
                  })}
                </div>
              </div>

              {filteredClaims.length === 0 ? (
                <div className="rounded-xl border border-border bg-surface p-6 text-center text-sm text-secondary">
                  No claims match the selected filter.
                </div>
              ) : (
                <div className="space-y-3">
                  {filteredClaims.map((claim, index) => (
                    <ClaimCard
                      key={`${index}-${claim.claim}`}
                      claim={claim}
                      index={result.claims.indexOf(claim)}
                    />
                  ))}
                </div>
              )}
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
