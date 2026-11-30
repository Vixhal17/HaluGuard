import type { PipelineStage } from "@/types";

interface PipelineStepperProps {
  currentStage: PipelineStage;
  message: string;
  verifiedCount: number;
  totalClaims: number | null;
  skipGeneration?: boolean;
}

const STAGES: ReadonlyArray<{ id: PipelineStage; label: string }> = [
  { id: "generating", label: "Generate Answer" },
  { id: "splitting", label: "Extract Claims" },
  { id: "verifying", label: "Verify Claims" },
  { id: "correcting", label: "Correct Answer" },
];

export function PipelineStepper({
  currentStage,
  message,
  verifiedCount,
  totalClaims,
  skipGeneration = false,
}: PipelineStepperProps) {
  const currentIndex = STAGES.findIndex((s) => s.id === currentStage);

  return (
    <section
      aria-label="Verification progress"
      className="rounded-xl border border-border bg-surface p-5 shadow-sm space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <span
            className="inline-block h-2.5 w-2.5 rounded-full bg-accent animate-pulse shrink-0"
            aria-hidden="true"
          />
          <p className="text-sm font-medium text-primary">{message}</p>
        </div>
        {totalClaims !== null && (
          <span className="rounded-full border border-border bg-subtle px-2.5 py-0.5 text-xs font-medium text-secondary">
            {verifiedCount} / {totalClaims} claims
          </span>
        )}
      </div>

      <ol className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {STAGES.map((stage, index) => {
          const isCompleted =
            index < currentIndex || (skipGeneration && index === 0 && currentIndex >= 1);
          const isActive = index === currentIndex;

          return (
            <li
              key={stage.id}
              className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                isActive
                  ? "border-accent bg-accent-subtle text-accent"
                  : isCompleted
                    ? "border-supported-border bg-supported-bg text-supported-text"
                    : "border-border bg-subtle text-secondary"
              }`}
            >
              {isCompleted ? (
                <svg
                  className="h-3.5 w-3.5 shrink-0"
                  viewBox="0 0 20 20"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <path
                    fillRule="evenodd"
                    d="M16.704 4.153a.75.75 0 01.143 1.052l-8 10.5a.75.75 0 01-1.127.075l-4.5-4.5a.75.75 0 011.06-1.06l3.894 3.893 7.48-9.817a.75.75 0 011.05-.143z"
                    clipRule="evenodd"
                  />
                </svg>
              ) : isActive ? (
                <svg
                  className="h-3.5 w-3.5 shrink-0 animate-spin"
                  viewBox="0 0 24 24"
                  fill="none"
                  aria-hidden="true"
                >
                  <circle
                    className="opacity-25"
                    cx="12"
                    cy="12"
                    r="10"
                    stroke="currentColor"
                    strokeWidth="4"
                  />
                  <path
                    className="opacity-75"
                    fill="currentColor"
                    d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"
                  />
                </svg>
              ) : (
                <span className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-current text-xs leading-none">
                  {index + 1}
                </span>
              )}
              <span className="truncate">{stage.label}</span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
