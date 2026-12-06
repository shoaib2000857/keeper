import { useMemo } from "react"
import { createColumnHelper, flexRender, getCoreRowModel, useReactTable } from "@tanstack/react-table"
import { Badge } from "@/components/ui/badge"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { ACTION, STREAMS, type Action, type Event } from "@/lib/api"

const col = createColumnHelper<Event>()

export function ActionBadge({ a }: { a: Action }) {
  return (
    <Badge variant="outline" className="gap-1.5 font-semibold" style={{ color: ACTION[a].color, borderColor: `color-mix(in oklch, ${ACTION[a].color} 35%, transparent)`, background: `color-mix(in oklch, ${ACTION[a].color} 8%, transparent)` }}>
      <i className="size-1.5 rounded-full" style={{ background: ACTION[a].color }} />{ACTION[a].label}
    </Badge>
  )
}

export function EventLog({ events }: { events: Event[] }) {
  const columns = useMemo(() => [
    col.accessor("seq", { header: "Seq", cell: (c) => <span className="tabular-nums text-muted-foreground">{c.getValue()}</span> }),
    col.accessor("stream", { header: "Traffic", cell: (c) => STREAMS.find((s) => s.id === c.getValue())?.label }),
    col.accessor("action", { header: "Action", cell: (c) => <ActionBadge a={c.getValue()} /> }),
    col.accessor("rule", { header: "Rule", cell: (c) => <span className="font-medium">{c.getValue().replace(/-/g, " ")}</span> }),
    col.accessor("prediction", { header: "Served", cell: (c) => c.getValue() ?? <span className="text-muted-foreground">{c.row.original.action === "ABORT" ? "rejected" : "safe mode"}</span> }),
    col.accessor("latency_ms", { header: "Latency", cell: (c) => <span className="tabular-nums">{c.getValue().toFixed(1)} ms</span> }),
    col.accessor("reasons", { header: "Why", cell: (c) => <span className="text-muted-foreground">{c.getValue().join("; ") || "inside envelope"}</span> }),
  ], [])
  const table = useReactTable({ data: events, columns, getCoreRowModel: getCoreRowModel() })
  const right = new Set(["latency_ms", "seq"])
  return (
    <div className="max-h-[420px] overflow-auto rounded border">
      <Table>
        <TableHeader className="sticky top-0 z-10 bg-card shadow-[0_1px_0_var(--line)]">
          {table.getHeaderGroups().map((hg) => (
            <TableRow key={hg.id} className="hover:bg-transparent">
              {hg.headers.map((h) => <TableHead key={h.id} className={right.has(h.id) ? "text-right" : undefined}>{flexRender(h.column.columnDef.header, h.getContext())}</TableHead>)}
            </TableRow>
          ))}
        </TableHeader>
        <TableBody>
          {table.getRowModel().rows.map((r) => (
            <TableRow key={r.original.seq}>
              {r.getVisibleCells().map((c) => <TableCell key={c.id} className={right.has(c.column.id) ? "text-right" : c.column.id === "reasons" ? "max-w-80 truncate" : undefined}>{flexRender(c.column.columnDef.cell, c.getContext())}</TableCell>)}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  )
}
