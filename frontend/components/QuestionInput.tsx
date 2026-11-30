"use client";

import type { FormEvent, KeyboardEvent } from "react";
import type { InputMode, VerifierType } from "@/types";

interface QuestionInputProps {
  inputText: string;
  mode: InputMode;
  verifier: VerifierType;
  examples: string[];
  examplesError: string | null;
  isLoading: boolean;
  showEmptyHelp: boolean;
  onInputChange: (value: string) => void;
  onModeChange: (mode: InputMode) => void;
  onVerifierChange: (verifier: VerifierType) => void;
  onSelectExample: (example: string) => void;
  onSubmit: () => void;
}

const MODE_OPTIONS: ReadonlyArray<{ id: InputMode; label: string }> = [
  { id: "question", label: "Ask Question" },
  { id: "answer", label: "Check Existing Answer" },
];

const VERIFIER_OPTIONS: ReadonlyArray<{ id: VerifierType; label: string }> = [
  { id: "llm", label: "LLM Judge" },
  { id: "nli", label: "NLI Model" },
];

const BUTTON_BASE =
  "rounded-lg border text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-page disabled:opacity-50 disabled:cursor-not-allowed";

export function QuestionInput({
  inputText,
  mode,
  verifier,
  examples,
  examplesError,
  isLoading,
  showEmptyHelp,
  onInputChange,
  onModeChange,
  onVerifierChange,
  onSelectExample,
  onSubmit,
}: QuestionInputProps) {
  const minLength = mode === "answer" ? 10 : 5;
  const maxLength = mode === "answer" ? 3000 : 500;
  const trimmedLength = inputText.trim().length;
  const canSubmit = !isLoading && trimmedLength >= minLength && trimmedLength <= maxLength;

  function handleFormSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (canSubmit) onSubmit();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (canSubmit) onSubmit();
    }
  }

  return (
    <form
      onSubmit={handleFormSubmit}
      className="rounded-xl border border-border bg-surface p-5 shadow-sm space-y-4"
    >
      <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Input mode">
        {MODE_OPTIONS.map((option) => (
          <button
            key={option.id}
            type="button"
            disabled={isLoading}
            aria-pressed={mode === option.id}
            onClick={() => onModeChange(option.id)}
            className={`${BUTTON_BASE} px-3 py-2 ${
              mode === option.id
                ? "border-accent bg-accent text-accent-text"
                : "border-border bg-surface text-primary hover:bg-subtle"
            }`}
          >
            {option.label}
          </button>
        ))}
      </div>

      <div className="space-y-2">
        <label htmlFor="question-input" className="block text-base font-medium text-primary">
          {mode === "answer" ? "Existing Answer Text" : "Question"}
        </label>
        <textarea
          id="question-input"
          rows={mode === "answer" ? 4 : 3}
          maxLength={maxLength}
          value={inputText}
          disabled={isLoading}
          onChange={(event) => onInputChange(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            mode === "answer"
              ? "Paste an LLM answer to fact-check against Wikipedia..."
              : "Ask a factual question to verify..."
          }
          className="w-full rounded-md border border-border bg-page px-3 py-2 text-base text-primary placeholder:text-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-page disabled:opacity-50 disabled:cursor-not-allowed"
        />
        <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-secondary">
          <span>
            {showEmptyHelp
              ? `Enter ${minLength}-${maxLength} characters${mode === "question" ? " or pick an example below." : "."}`
              : "Press Enter to submit, Shift+Enter for a new line."}
          </span>
          <span>{trimmedLength}/{maxLength}</span>
        </div>
      </div>

      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-2" role="group" aria-label="Verifier">
          <span className="text-sm font-medium text-secondary">Verifier:</span>
          {VERIFIER_OPTIONS.map((option) => (
            <button
              key={option.id}
              type="button"
              disabled={isLoading}
              aria-pressed={verifier === option.id}
              onClick={() => onVerifierChange(option.id)}
              className={`${BUTTON_BASE} px-3 py-2 ${
                verifier === option.id
                  ? "border-accent bg-accent text-accent-text"
                  : "border-border bg-surface text-primary hover:bg-subtle"
              }`}
            >
              {option.label}
            </button>
          ))}
        </div>

        <button
          type="submit"
          disabled={!canSubmit}
          className={`${BUTTON_BASE} inline-flex items-center justify-center gap-2 border-accent bg-accent px-4 py-2 text-accent-text hover:bg-accent-hover`}
        >
          {isLoading && (
            <svg className="h-4 w-4 animate-spin" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
            </svg>
          )}
          <span>{isLoading ? "Checking..." : "Check Answer"}</span>
        </button>
      </div>

      {mode === "question" && examples.length > 0 && (
        <div className="space-y-2 border-t border-border pt-3">
          <p className="text-sm font-medium text-secondary">Example questions</p>
          <div className="flex flex-wrap gap-2">
            {examples.map((example) => (
              <button
                key={example}
                type="button"
                disabled={isLoading}
                onClick={() => onSelectExample(example)}
                className={`${BUTTON_BASE} border-border bg-subtle px-3 py-2 text-left text-primary hover:bg-page`}
              >
                {example}
              </button>
            ))}
          </div>
        </div>
      )}

      {mode === "question" && examplesError && (
        <p className="border-t border-border pt-3 text-sm text-secondary">
          {examplesError}
        </p>
      )}
    </form>
  );
}
