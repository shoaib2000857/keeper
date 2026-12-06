/*
 * The envelope tape: the console's one bold element. Each column is one request, oldest on the
 * left; each row is a detector signal, shaded by its calibrated percentile. Grey while the
 * request sits inside the envelope, amber past a signal's limit, red past the 99.7 abort line.
 * The strip above each column is the action the policy took.
 */
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { ACTION, SIGNALS, STREAMS, type Event } from "@/lib/api"

function fill(p: number, limit: number) {
  if (p >= 99.7) return "var(--abort)"
  if (p >= limit) return "var(--warn)"
  // inside the envelope: a quiet grey ramp that only darkens near the limit
  const t = Math.max(0, (p - 50) / (limit - 50))
  return `color-mix(in oklch, var(--ink) ${Math.round(4 + 22 * t * t)}%, var(--card))`
}

export function Tape({ events, capacity = 40 }: { events: Event[]; capacity?: number }) {
  const cols = [...events].reverse()
  const pad = Math.max(0, capacity - cols.length)
  return (
    <div className="grid grid-cols-[132px_minmax(0,1fr)] gap-x-3" data-testid="tape">
      <div />
      <div className="grid gap-[3px]" style={{ gridTemplateColumns: `repeat(${capacity}, minmax(0, 1fr))` }}>
        {cols.map((e) => (
          <Tooltip key={e.seq}>
            <TooltipTrigger render={<div className="h-2.5 rounded-[2px]" style={{ background: ACTION[e.action].color }} aria-label={`Request ${e.seq}: ${e.action}`} />} />
            <TooltipContent><EventTip e={e} /></TooltipContent>
          </Tooltip>
        ))}
        {Array.from({ length: pad }, (_, i) => <div key={`p${i}`} className="h-2.5 rounded-[2px] bg-muted" />)}
      </div>

      {SIGNALS.map((s) => (
        <div key={s.id} className="contents">
          <div className="flex items-center justify-between gap-2 pt-[3px] text-[13px]">
            <Tooltip>
              <TooltipTrigger render={<span className="cursor-default truncate font-medium" />}>{s.label}</TooltipTrigger>
              <TooltipContent className="max-w-64">{s.note} Limit: {s.limit}th percentile.</TooltipContent>
            </Tooltip>
            <span className="text-[12px] tabular-nums text-muted-foreground">{s.limit}</span>
          </div>
          <div className="grid gap-[3px] pt-[3px]" style={{ gridTemplateColumns: `repeat(${capacity}, minmax(0, 1fr))` }}>
            {cols.map((e) => {
              const p = e.signals?.[s.id]
              return p == null
                ? <div key={e.seq} className="h-8 rounded-[2px] bg-[repeating-linear-gradient(135deg,var(--muted)_0_3px,transparent_3px_6px)] ring-1 ring-inset ring-abort/30" title="No reading: rejected before the model" />
                : <div key={e.seq} className="h-8 rounded-[2px]" style={{ background: fill(p, s.limit) }} title={`${s.label}: ${p.toFixed(1)}th percentile`} />
            })}
            {Array.from({ length: pad }, (_, i) => <div key={`p${i}`} className="h-8 rounded-[2px] border border-dashed border-border" />)}
          </div>
        </div>
      ))}
    </div>
  )
}

export function EventTip({ e }: { e: Event }) {
  return (
    <div className="grid gap-0.5">
      <span className="font-medium">Request {e.seq}: {ACTION[e.action].label.toLowerCase()}</span>
      <span>{STREAMS.find((s) => s.id === e.stream)?.label}, rule {e.rule}</span>
      {e.reasons.length > 0 && <span className="opacity-80">{e.reasons.join("; ")}</span>}
    </div>
  )
}
