export type Action = "ALLOW" | "WARN" | "FALLBACK" | "ABORT"
export type Stream = "trusted" | "near_ood" | "corrupted" | "malformed"

export type Event = {
  stream: Stream
  action: Action
  rule: string
  reasons: string[]
  prediction: string | null
  latency_ms: number
  seq: number
  signals: Record<string, number> | null
}

export type Stats = {
  counts: Partial<Record<Action, number>>
  events: Event[]
  audit: { n: number; ok: boolean; first_bad: number | null; head: string }
}

export const api = {
  stats: async (): Promise<Stats> => {
    const r = await fetch("/api/stats")
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
    return r.json()
  },
  fire: async (s: Stream): Promise<Event> => {
    const r = await fetch(`/api/traffic/${s}`, { method: "POST" })
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
    return r.json()
  },
}

export const ACTIONS: Action[] = ["ALLOW", "WARN", "FALLBACK", "ABORT"]
export const ACTION: Record<Action, { label: string; note: string; color: string }> = {
  ALLOW: { label: "Allow", note: "Inside the envelope; the model's prediction is served.", color: "var(--allow)" },
  WARN: { label: "Warn", note: "One signal outside its limit; served, flagged for review.", color: "var(--warn)" },
  FALLBACK: { label: "Fallback", note: "Envelope exit or ambiguity; the safe-mode fallback answers instead.", color: "var(--fallback)" },
  ABORT: { label: "Abort", note: "Rejected: malformed input, or both feature-space detectors past 99.7.", color: "var(--abort)" },
}

export const STREAMS: { id: Stream; label: string; note: string }[] = [
  { id: "trusted", label: "Trusted frame", note: "A held-out digit from the classes the model was trained on" },
  { id: "near_ood", label: "Unseen class", note: "A digit 6 to 9: plausible pixels, a class the model never saw" },
  { id: "corrupted", label: "Corrupted frame", note: "A trusted digit, inverted or buried in heavy noise" },
  { id: "malformed", label: "Malformed frame", note: "All NaN: should never reach the model" },
]

/** Envelope limits as configured in dashboard/app.py (calibrated percentiles). */
export const SIGNALS: { id: string; label: string; limit: number; note: string }[] = [
  { id: "internal", label: "Internal (fused)", limit: 97, note: "Mean of Mahalanobis and kNN, re-calibrated. The main envelope boundary." },
  { id: "mahalanobis", label: "Mahalanobis", limit: 99, note: "Parametric distance in the penultimate layer." },
  { id: "knn", label: "kNN", limit: 99, note: "Distance to the 10th nearest training feature." },
  { id: "msp", label: "Max softmax", limit: 99, note: "Output-space confidence; strongest single signal for unseen classes." },
  { id: "energy", label: "Energy", limit: 99, note: "Output-space logit energy. Inverts under corruption, so it is not fused." },
]
