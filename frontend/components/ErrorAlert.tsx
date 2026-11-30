interface ErrorAlertProps {
  message: string;
  isLoading: boolean;
  onRetry: () => void;
}

export function ErrorAlert({ message, isLoading, onRetry }: ErrorAlertProps) {
  return (
    <div
      role="alert"
      className="flex flex-col gap-3 rounded-md border border-border bg-subtle p-4 sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="space-y-1">
        <p className="text-base font-medium text-primary">Request failed</p>
        <p className="text-sm text-secondary">{message}</p>
      </div>

      <button
        type="button"
        disabled={isLoading}
        onClick={onRetry}
        className="self-start rounded-md border border-border bg-surface px-3 py-2 text-sm font-medium text-primary transition-colors hover:bg-page focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-page disabled:opacity-50 disabled:cursor-not-allowed sm:self-center"
      >
        Retry
      </button>
    </div>
  );
}
