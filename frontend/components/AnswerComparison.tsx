"use client";

import { useState } from "react";

interface AnswerComparisonProps {
  originalAnswer: string;
  correctedAnswer: string;
}

interface DiffSegment {
  text: string;
  changed: boolean;
}

interface DualDiff {
  originalSegments: DiffSegment[];
  correctedSegments: DiffSegment[];
}

function computeDualWordDiff(original: string, corrected: string): DualDiff {
  const a = original.split(/(\s+)/);
  const b = corrected.split(/(\s+)/);
  const m = a.length;
  const n = b.length;

  const dp: number[][] = Array.from({ length: m + 1 }, () =>
    Array<number>(n + 1).fill(0)
  );
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      dp[i][j] =
        a[i] === b[j]
          ? 1 + dp[i + 1][j + 1]
          : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const originalSegments: DiffSegment[] = [];
  const correctedSegments: DiffSegment[] = [];
  let i = 0;
  let j = 0;

  while (i < m || j < n) {
    if (i < m && j < n && a[i] === b[j]) {
      originalSegments.push({ text: a[i], changed: false });
      correctedSegments.push({ text: b[j], changed: false });
      i++;
      j++;
    } else if (i < m && (j >= n || dp[i + 1][j] >= dp[i][j + 1])) {
      originalSegments.push({ text: a[i], changed: a[i].trim().length > 0 });
      i++;
    } else if (j < n) {
      correctedSegments.push({ text: b[j], changed: b[j].trim().length > 0 });
      j++;
    }
  }

  return { originalSegments, correctedSegments };
}

export function AnswerComparison({
  originalAnswer,
  correctedAnswer,
}: AnswerComparisonProps) {
  const [copied, setCopied] = useState<boolean>(false);
  const isUnchanged = originalAnswer.trim() === correctedAnswer.trim();
  const { originalSegments, correctedSegments } = isUnchanged
    ? {
        originalSegments: [{ text: originalAnswer, changed: false }],
        correctedSegments: [{ text: correctedAnswer, changed: false }],
      }
    : computeDualWordDiff(originalAnswer, correctedAnswer);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(correctedAnswer);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard API unavailable; ignore silently.
    }
  }

  return (
    <section
      aria-label="Answer comparison"
      className="grid grid-cols-1 gap-4 md:grid-cols-2"
    >
      <div className="rounded-xl border border-border bg-surface p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2.5">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-secondary">
            Original Answer
          </h2>
          {!isUnchanged && (
            <span className="rounded-full border border-contradicted-border bg-contradicted-bg px-2.5 py-0.5 text-xs font-medium text-contradicted-text">
              Contradictions removed
            </span>
          )}
        </div>
        <p className="whitespace-pre-line text-sm leading-relaxed text-primary">
          {originalSegments.map((segment, index) =>
            segment.changed ? (
              <del
                key={index}
                className="rounded-sm bg-contradicted-bg px-0.5 text-contradicted-text line-through"
              >
                {segment.text}
              </del>
            ) : (
              <span key={index}>{segment.text}</span>
            )
          )}
        </p>
      </div>

      <div className="rounded-xl border border-border bg-surface p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2.5">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-secondary">
              Corrected Answer
            </h2>
            <span
              className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                isUnchanged
                  ? "border-border bg-subtle text-secondary"
                  : "border-supported-border bg-supported-bg text-supported-text"
              }`}
            >
              {isUnchanged ? "Verified unchanged" : "Corrections highlighted"}
            </span>
          </div>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-md border border-border bg-subtle px-2.5 py-1 text-xs font-medium text-primary transition-colors hover:bg-page focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-page"
          >
            <svg
              className="h-3.5 w-3.5"
              viewBox="0 0 20 20"
              fill="currentColor"
              aria-hidden="true"
            >
              <path d="M7 3.5A1.5 1.5 0 018.5 2h3.879a1.5 1.5 0 011.06.44l3.122 3.12A1.5 1.5 0 0117 6.622V12.5a1.5 1.5 0 01-1.5 1.5h-1v-3.379a3 3 0 00-.879-2.121L10.5 5.379A3 3 0 008.379 4.5H7v-1z" />
              <path d="M4.5 6A1.5 1.5 0 003 7.5v9A1.5 1.5 0 004.5 18h7a1.5 1.5 0 001.5-1.5v-5.879a1.5 1.5 0 00-.44-1.06L9.44 6.439A1.5 1.5 0 008.378 6H4.5z" />
            </svg>
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
        </div>
        <p className="whitespace-pre-line text-sm leading-relaxed text-primary">
          {correctedSegments.map((segment, index) =>
            segment.changed ? (
              <mark
                key={index}
                className="rounded-sm bg-supported-bg px-1 font-medium text-supported-text"
              >
                {segment.text}
              </mark>
            ) : (
              <span key={index}>{segment.text}</span>
            )
          )}
        </p>
      </div>
    </section>
  );
}
