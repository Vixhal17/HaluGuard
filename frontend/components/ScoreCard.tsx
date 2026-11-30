import type { PipelineStats } from "@/types";

interface ScoreCardProps {
  stats: PipelineStats;
  timeTakenSeconds: number;
}

export function ScoreCard({ stats, timeTakenSeconds }: ScoreCardProps) {
  const total = stats.total;
  const supportedPct = total > 0 ? (stats.supported / total) * 100 : 0;
  const contradictedPct = total > 0 ? (stats.contradicted / total) * 100 : 0;
  const neiPct = total > 0 ? (stats.not_enough_info / total) * 100 : 0;
  const reliabilityPct = Math.round(supportedPct);

  return (
    <section
      aria-label="Verification summary"
      className="rounded-xl border border-border bg-surface p-5 shadow-sm space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-primary">
            Verification Summary
          </h2>
          <p className="text-sm text-secondary">
            {stats.contradicted === 0
              ? `No contradictions detected across ${total} ${total === 1 ? "claim" : "claims"}.`
              : `${stats.contradicted} of ${total} ${total === 1 ? "claim" : "claims"} contradicted by Wikipedia.`}
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-border bg-subtle px-3 py-1 text-xs font-medium text-secondary">
          <svg
            className="h-3.5 w-3.5"
            viewBox="0 0 20 20"
            fill="currentColor"
            aria-hidden="true"
          >
            <path
              fillRule="evenodd"
              d="M10 18a8 8 0 100-16 8 8 0 000 16zm.75-13a.75.75 0 00-1.5 0v5c0 .414.336.75.75.75h4a.75.75 0 000-1.5h-3.25V5z"
              clipRule="evenodd"
            />
          </svg>
          Completed in {timeTakenSeconds.toFixed(2)}s
        </span>
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="rounded-lg border border-border bg-subtle p-3">
          <p className="text-xs font-medium text-secondary">Reliability Score</p>
          <p className="mt-1 text-2xl font-semibold text-primary">
            {reliabilityPct}%
          </p>
        </div>
        <div className="rounded-lg border border-supported-border bg-supported-bg p-3">
          <p className="text-xs font-medium text-supported-text">Supported</p>
          <p className="mt-1 text-2xl font-semibold text-supported-text">
            {stats.supported}
          </p>
        </div>
        <div className="rounded-lg border border-contradicted-border bg-contradicted-bg p-3">
          <p className="text-xs font-medium text-contradicted-text">
            Contradicted
          </p>
          <p className="mt-1 text-2xl font-semibold text-contradicted-text">
            {stats.contradicted}
          </p>
        </div>
        <div className="rounded-lg border border-nei-border bg-nei-bg p-3">
          <p className="text-xs font-medium text-nei-text">Not Enough Info</p>
          <p className="mt-1 text-2xl font-semibold text-nei-text">
            {stats.not_enough_info}
          </p>
        </div>
      </div>

      <div
        className="flex h-2.5 w-full overflow-hidden rounded-full border border-border bg-subtle"
        role="img"
        aria-label={`Supported ${stats.supported}, Contradicted ${stats.contradicted}, Not Enough Info ${stats.not_enough_info}`}
      >
        {supportedPct > 0 && (
          <div
            className="h-full bg-supported-text transition-all"
            style={{ width: `${supportedPct}%` }}
            title={`Supported: ${stats.supported}`}
          />
        )}
        {contradictedPct > 0 && (
          <div
            className="h-full bg-contradicted-text transition-all"
            style={{ width: `${contradictedPct}%` }}
            title={`Contradicted: ${stats.contradicted}`}
          />
        )}
        {neiPct > 0 && (
          <div
            className="h-full bg-nei-text transition-all"
            style={{ width: `${neiPct}%` }}
            title={`Not enough info: ${stats.not_enough_info}`}
          />
        )}
      </div>
    </section>
  );
}
