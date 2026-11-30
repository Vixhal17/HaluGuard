import type {
  CheckRequest,
  CheckResponse,
  ExamplesResponse,
  InputMode,
  PipelineStreamEvent,
  VerifierType,
} from "@/types";

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");

interface FastApiValidationItem {
  msg?: string;
}

interface FastApiErrorBody {
  detail?: string | FastApiValidationItem[];
}

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as FastApiErrorBody;
    if (typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
    if (Array.isArray(body.detail)) {
      const messages = body.detail
        .map((item) => item.msg)
        .filter((msg): msg is string => Boolean(msg && msg.trim()));
      if (messages.length > 0) {
        return messages.join("; ");
      }
    }
  } catch {
    // Fall back to HTTP status text when error body is not JSON.
  }
  return `Request failed with status ${response.status}.`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new Error(
      "Unable to connect to the backend API. Check that the server is running."
    );
  }

  if (!response.ok) {
    const message = await parseErrorMessage(response);
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export async function getExamples(): Promise<string[]> {
  const data = await requestJson<ExamplesResponse>("/api/examples");
  return data.examples;
}

export async function checkAnswer(
  text: string,
  verifier: VerifierType,
  mode: InputMode = "question"
): Promise<CheckResponse> {
  const payload: CheckRequest =
    mode === "answer"
      ? { custom_answer: text, verifier }
      : { question: text, verifier };
  return requestJson<CheckResponse>("/api/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function* streamCheckAnswer(
  text: string,
  verifier: VerifierType,
  mode: InputMode = "question",
  signal?: AbortSignal
): AsyncGenerator<PipelineStreamEvent, void, unknown> {
  const payload: CheckRequest =
    mode === "answer"
      ? { custom_answer: text, verifier }
      : { question: text, verifier };

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/check/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err: unknown) {
    if (err instanceof Error && err.name === "AbortError") {
      return;
    }
    throw new Error(
      "Unable to connect to the backend API. Check that the server is running."
    );
  }

  if (!response.ok) {
    const message = await parseErrorMessage(response);
    throw new Error(message);
  }

  if (!response.body) {
    throw new Error("Backend response did not provide a readable stream.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() ?? "";

      for (const block of blocks) {
        const lines = block.split("\n");
        let dataStr = "";

        for (const line of lines) {
          if (line.startsWith("data:")) {
            dataStr = line.slice(5).trim();
          }
        }

        if (dataStr) {
          try {
            const parsed = JSON.parse(dataStr) as PipelineStreamEvent;
            yield parsed;
          } catch {
            // Ignore malformed JSON event chunks
          }
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}
