"use client";

import { useState } from "react";
import type { ClaimResult, VerdictLabel } from "@/types";

interface ClaimCardProps {
  claim: ClaimResult;
  index: number;
}

const LABEL_STYLES: Record<VerdictLabel, string> = {
  SUPPORTED:
    "border-supported-border bg-supported-bg text-supported-text",
  CONTRADICTED:
    "border-contradicted-border bg-contradicted-bg text-contradicted-text",
  "NOT ENOUGH INFO":
    "border-nei-border bg-nei-bg text-nei-text",
};

const BORDER_ACCENT_STYLES: Record<VerdictLabel, string> = {
  SUPPORTED: "border-l-supported-text",
  CONTRADICTED: "border-l-contradicted-text",
  "NOT ENOUGH INFO": "border-l-nei-text",
};

const CONFIDENCE_BAR_STYLES: Record<VerdictLabel, string> = {
  SUPPORTED: "bg-supported-text",
  CONTRADICTED: "bg-contradicted-text",
  "NOT ENOUGH INFO": "bg-nei-text",
};

export function ClaimCard({ claim, index }: ClaimCardProps) {
  const [isEvidenceOpen, setIsEvidenceOpen] = useState<boolean>(false);
  const confidencePercent = Math.round(claim.confidence * 100);

  return (
    <article
      className={`rounded-xl border border-border border-l-4 ${BORDER_ACCENT_STYLES[claim.label]} bg-surface p-5 shadow-sm space-y-3`}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-md bg-subtle px-2 py-0.5 text-xs font-semibold text-secondary">
            Claim {index + 1}
          </span>
          <span
            className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${LABEL_STYLES[claim.label]}`}
          >
            {claim.label}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <div
            className="h-1.5 w-16 overflow-hidden rounded-full bg-subtle border border-border"
            aria-hidden="true"
          >
            <div
              className={`h-full ${CONFIDENCE_BAR_STYLES[claim.label]}`}
              style={{ width: `${confidencePercent}%` }}
            />
          </div>
          <span className="text-xs font-medium text-secondary">
            {confidencePercent}% confidence
          </span>
        </div>
      </div>

      <p className="text-base font-medium leading-relaxed text-primary">
        {claim.claim}
      </p>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <button
          type="button"
          aria-expanded={isEvidenceOpen}
          onClick={() => setIsEvidenceOpen((open) => !open)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-subtle px-3 py-1.5 text-xs font-medium text-primary transition-colors hover:bg-page focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-page"
        >
          <span>{isEvidenceOpen ? "Hide evidence" : "Show evidence"}</span>
          <svg
            className={`h-3.5 w-3.5 transition-transform ${
              isEvidenceOpen ? "rotate-180" : ""
            }`}
            viewBox="0 0 20 20"
            fill="currentColor"
            aria-hidden="true"
          >
            <path
              fillRule="evenodd"
              d="M5.23 7.21a.75.75 0 011.06.02L10 11.168l3.71-3.938a.75.75 0 111.08 1.04l-4.25 4.5a.75.75 0 01-1.08 0l-4.25-4.5a.75.75 0 01.02-1.06z"
              clipRule="evenodd"
            />
          </svg>
        </button>

        {claim.source_url && (
          <a
            href={claim.source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-lg border border-border bg-surface px-2.5 py-1.5 text-xs font-medium text-accent transition-colors hover:bg-subtle focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-page"
          >
            <span>Wikipedia Source</span>
            <svg
              className="h-3 w-3"
              viewBox="0 0 20 20"
              fill="currentColor"
              aria-hidden="true"
            >
              <path
                fillRule="evenodd"
                d="M4.25 5.5a.75.75 0 00-.75.75v8.5c0 .414.336.75.75.75h8.5a.75.75 0 00.75-.75v-4a.75.75 0 011.5 0v4A2.25 2.25 0 0112.75 17h-8.5A2.25 2.25 0 012 14.75v-8.5A2.25 2.25 0 014.25 4h5a.75.75 0 010 1.5h-5z"
                clipRule="evenodd"
              />
              <path
                fillRule="evenodd"
                d="M6.194 12.753a.75.75 0 001.06.053L16.5 4.44v2.81a.75.75 0 001.5 0v-4.5a.75.75 0 00-.75-.75h-4.5a.75.75 0 000 1.5h2.553l-9.056 8.194a.75.75 0 00-.053 1.06z"
                clipRule="evenodd"
              />
            </svg>
          </a>
        )}
      </div>

      {isEvidenceOpen && (
        <div className="rounded-lg border border-border bg-subtle p-4 space-y-3 text-sm">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wide text-secondary">
              Reasoning
            </p>
            <p className="mt-1 text-primary leading-relaxed">{claim.reason}</p>
          </div>
          <div>
            <p className="text-xs font-semibold uppercase tracking-wide text-secondary">
              Retrieved Wikipedia Passage
            </p>
            <div className="mt-1 max-h-48 overflow-y-auto rounded-md border border-border bg-surface p-3 text-xs leading-relaxed text-secondary whitespace-pre-line">
              {claim.evidence || "No matching Wikipedia evidence was found."}
            </div>
          </div>
        </div>
      )}
    </article>
  );
}
