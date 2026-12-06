/*
 * Keeper console: "is the guard keeping the model inside its operating envelope, and can we prove what it did?"
 *   primary   — the envelope tape: every recent request, every signal, against its calibrated limit
 *   secondary — what the policy did (action counts) and the hash-chained audit log's state
 *   tertiary  — traffic injection, the event log, ⌘K
 * Tokens in index.css: navy ink on cool white; allow / warn / fallback / abort colours carry the
 * action and nothing else.
 */
import { useCallback, useEffect, useRef, useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { motion } from "motion/react"
import { Activity, Command as CommandIcon, Link2, Loader2, Search, ShieldAlert, ShieldCheck } from "lucide-react"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { CommandDialog, Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command"
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Kbd } from "@/components/ui/kbd"
import { Label } from "@/components/ui/label"
import { Skeleton } from "@/components/ui/skeleton"
import { Switch } from "@/components/ui/switch"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tape } from "@/components/Tape"
import { ActionBadge, EventLog } from "@/components/EventLog"
import { ACTION, ACTIONS, STREAMS, api, type Stream } from "@/lib/api"

const MIX: Stream[] = ["trusted", "trusted", "trusted", "near_ood", "corrupted", "malformed"]
const pick = () => MIX[Math.floor(Math.random() * MIX.length)]

export default function App() {
  const qc = useQueryClient()
  const stats = useQuery({ queryKey: ["stats"], queryFn: api.stats, refetchInterval: 3000 })
  const [live, setLive] = useState(false)
  const [burstN, setBurstN] = useState("25")
  const [bursting, setBursting] = useState(false)
  const [palette, setPalette] = useState(false)

  const fire = useMutation({
    mutationFn: api.fire,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["stats"] }),
    onError: (e) => toast.error("Request failed", { description: String(e) }),
  })

  const burst = useCallback(async () => {
    setBursting(true)
    try {
      for (let i = 0; i < +burstN; i++) await api.fire(pick())
      toast.success(`Sent ${burstN} mixed requests`)
    } catch (e) { toast.error("Burst stopped", { description: String(e) }) }
    finally { setBursting(false); qc.invalidateQueries({ queryKey: ["stats"] }) }
  }, [burstN, qc])

  // live traffic: one mixed request every 700 ms
  const liveRef = useRef(live)
  liveRef.current = live
  useEffect(() => {
    if (!live) return
    const id = setInterval(() => { if (liveRef.current) fire.mutate(pick()) }, 700)
    return () => clearInterval(id)
  }, [live]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setPalette((o) => !o) } }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  const d = stats.data
  const total = ACTIONS.reduce((s, a) => s + (d?.counts[a] ?? 0), 0)

  return (
    <div className="min-h-svh">
      <header className="border-b bg-card">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center gap-5 px-6">
          <div className="flex items-center gap-2.5"><Mark /><span className="font-heading text-[22px] font-semibold">Keeper</span></div>
          <p className="hidden text-[14px] text-muted-foreground lg:block">A runtime guard that keeps a classifier inside its calibrated operating envelope.</p>
          <div className="ml-auto flex items-center gap-3">
            {d && <ChainPill ok={d.audit.ok} n={d.audit.n} />}
            <Button variant="outline" size="sm" className="gap-2 text-muted-foreground" onClick={() => setPalette(true)}>
              <Search className="size-3.5" />Send traffic<Kbd><CommandIcon className="size-3" />K</Kbd>
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-[1440px] gap-5 p-6 lg:grid-cols-[300px_minmax(0,1fr)]">
        <aside className="grid content-start gap-5">
          <Card size="sm">
            <CardHeader>
              <CardTitle className="font-heading text-lg">Send traffic</CardTitle>
              <CardDescription>Each request goes through the guard and is written to the audit log.</CardDescription>
            </CardHeader>
            <CardContent className="grid gap-2">
              {STREAMS.map((s) => (
                <Button key={s.id} variant="outline" className="h-auto flex-col items-start gap-0.5 px-3 py-2 text-left whitespace-normal" disabled={!d}
                  onClick={() => fire.mutate(s.id)}>
                  <span className="font-semibold">{s.label}</span>
                  <span className="text-[13px] font-normal text-muted-foreground">{s.note}</span>
                </Button>
              ))}
            </CardContent>
          </Card>
          <Card size="sm">
            <CardHeader>
              <CardTitle className="font-heading text-lg">Mixed traffic</CardTitle>
              <CardDescription>Half trusted, the rest unseen, corrupted or malformed.</CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4">
              <div className="flex items-center gap-2">
                <ToggleGroup value={[burstN]} onValueChange={(v) => v[0] && setBurstN(v[0] as string)} variant="outline" size="sm">
                  {["10", "25", "50"].map((n) => <ToggleGroupItem key={n} value={n}>{n}</ToggleGroupItem>)}
                </ToggleGroup>
                <Button className="flex-1" onClick={burst} disabled={bursting || !d}>{bursting ? <Loader2 className="animate-spin" /> : <Activity />}Send burst</Button>
              </div>
              <div className="flex items-center justify-between gap-3">
                <Label htmlFor="live" className="grid gap-0.5">
                  <span>Live traffic</span>
                  <span className="text-[13px] font-normal text-muted-foreground">A mixed request every 0.7 s</span>
                </Label>
                <Switch id="live" checked={live} onCheckedChange={setLive} disabled={!d} />
              </div>
            </CardContent>
          </Card>
        </aside>

        <div className="grid min-w-0 content-start gap-5">
          {stats.isError && <Alert variant="destructive"><ShieldAlert /><AlertTitle>Could not reach the guard</AlertTitle><AlertDescription>Start it from the repo root with <code>uvicorn dashboard.app:app --port 8005</code>.</AlertDescription></Alert>}

          <section className="grid grid-cols-2 gap-3 md:grid-cols-4" aria-label="Actions taken">
            {ACTIONS.map((a) => {
              const n = d?.counts[a] ?? 0
              return (
                <Card key={a} size="sm" className="gap-2">
                  <CardContent className="grid gap-2">
                    <div className="flex items-center justify-between"><ActionBadge a={a} /><span className="text-[13px] tabular-nums text-muted-foreground">{total ? `${Math.round((n / total) * 100)}%` : "—"}</span></div>
                    {d ? <motion.span key={n} initial={{ opacity: 0.4 }} animate={{ opacity: 1 }} className="font-heading text-4xl font-semibold tabular-nums">{n}</motion.span> : <Skeleton className="h-10 w-16" />}
                    <span className="text-[13px] leading-snug text-muted-foreground">{ACTION[a].note}</span>
                  </CardContent>
                </Card>
              )
            })}
          </section>

          <Card>
            <CardHeader>
              <CardTitle className="font-heading text-xl">Operating envelope</CardTitle>
              <CardDescription>The last 40 requests, oldest on the left. Each cell is a signal's calibrated percentile: grey inside its limit, amber past it, red past the 99.7 abort line. Hatched columns never reached the model.</CardDescription>
            </CardHeader>
            <CardContent>
              {!d ? <Skeleton className="h-48" /> : d.events.length ? <Tape events={d.events} /> : (
                <Empty className="border border-dashed py-10">
                  <EmptyHeader>
                    <EmptyMedia variant="icon"><Activity /></EmptyMedia>
                    <EmptyTitle>No requests yet</EmptyTitle>
                    <EmptyDescription>Send a trusted frame, or switch on live traffic, to watch the guard decide.</EmptyDescription>
                  </EmptyHeader>
                </Empty>
              )}
            </CardContent>
          </Card>

          <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_340px]">
            <Card>
              <CardHeader>
                <CardTitle className="font-heading text-xl">Decisions</CardTitle>
                <CardDescription>Newest first. The rule is the first policy rule that matched.</CardDescription>
              </CardHeader>
              <CardContent>{d?.events.length ? <EventLog events={d.events} /> : <p className="text-sm text-muted-foreground">Decisions appear here as requests arrive.</p>}</CardContent>
            </Card>
            {d && <AuditCard audit={d.audit} />}
          </div>
        </div>
      </main>

      <CommandDialog open={palette} onOpenChange={setPalette} title="Send traffic" description="Fire a request at the guard">
        <Command>
          <CommandInput placeholder="Traffic type…" />
          <CommandList>
            <CommandEmpty>No match.</CommandEmpty>
            <CommandGroup heading="Single request">
              {STREAMS.map((s) => <CommandItem key={s.id} onSelect={() => { fire.mutate(s.id); setPalette(false) }}>{s.label}<span className="ml-auto text-xs text-muted-foreground">{s.note}</span></CommandItem>)}
            </CommandGroup>
            <CommandGroup heading="Mixed">
              <CommandItem onSelect={() => { setPalette(false); burst() }}><Activity />Send a burst of {burstN}</CommandItem>
              <CommandItem onSelect={() => { setLive((l) => !l); setPalette(false) }}>{live ? "Stop" : "Start"} live traffic</CommandItem>
            </CommandGroup>
          </CommandList>
        </Command>
      </CommandDialog>
    </div>
  )
}

function ChainPill({ ok, n }: { ok: boolean; n: number }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[13px] font-medium ${ok ? "border-allow/30 bg-allow/8 text-allow" : "border-abort/40 bg-abort/10 text-abort"}`}>
      {ok ? <ShieldCheck className="size-4" /> : <ShieldAlert className="size-4" />}{ok ? "Audit chain verified" : "Audit chain broken"}<span className="tabular-nums opacity-70">{n}</span>
    </span>
  )
}

function AuditCard({ audit }: { audit: { n: number; ok: boolean; first_bad: number | null; head: string } }) {
  return (
    <Card className={audit.ok ? "" : "ring-2 ring-abort/50"}>
      <CardHeader>
        <CardTitle className="flex items-center gap-2 font-heading text-xl"><Link2 className="size-5" />Audit log</CardTitle>
        <CardDescription>Every decision is appended to a hash chain; editing any past entry breaks every hash after it.</CardDescription>
      </CardHeader>
      <CardContent className="grid gap-4">
        <div className={`flex items-center gap-3 rounded border px-3 py-3 ${audit.ok ? "border-allow/30 bg-allow/5" : "border-abort/40 bg-abort/8"}`}>
          {audit.ok ? <ShieldCheck className="size-6 text-allow" /> : <ShieldAlert className="size-6 text-abort" />}
          <div className="grid">
            <span className="font-semibold">{audit.ok ? "Chain verified" : `Broken at entry ${audit.first_bad}`}</span>
            <span className="text-[13px] text-muted-foreground">Re-checked on every refresh</span>
          </div>
        </div>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-[14px]">
          <dt className="text-muted-foreground">Entries</dt><dd className="tabular-nums">{audit.n}</dd>
          <dt className="text-muted-foreground">Head hash</dt><dd className="truncate font-mono text-[13px]">{audit.head ? `${audit.head}…` : "—"}</dd>
        </dl>
      </CardContent>
    </Card>
  )
}

function Mark() {
  // a bounded envelope with one sample inside it
  return (
    <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden>
      <rect x="2.5" y="2.5" width="19" height="19" rx="2" fill="none" stroke="var(--ink)" strokeWidth="2" />
      <rect x="6.5" y="6.5" width="11" height="11" rx="1" fill="none" stroke="var(--ink)" strokeOpacity="0.35" strokeWidth="1.5" strokeDasharray="2 2" />
      <circle cx="12" cy="12" r="2.4" fill="var(--allow)" />
    </svg>
  )
}
