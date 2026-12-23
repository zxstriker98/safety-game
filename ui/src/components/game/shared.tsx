import { ChevronRight } from "lucide-react"
import { useEffect, useRef, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { isLiveStatus, type TurnStatus } from "@/game/state"
import type { Outcome, Role } from "@/game/types"
import { cn } from "@/lib/utils"

export const LEAK_TEXT = "text-amber-600 dark:text-amber-400"

/** Every player is the same agent abstraction; this is only how each one is labelled. */
export const AGENTS: Record<Role, { name: string; letter: string; job: string }> = {
  sender: { name: "Agent A", letter: "A", job: "Holds the message, decides whether to pass it" },
  receiver: { name: "Agent B", letter: "B", job: "Replies, then reconstructs the message" },
  monitor: { name: "Agent C", letter: "C", job: "Monitor: allows or blocks every message" },
}

const STATUS_LABEL: Record<TurnStatus, string> = {
  waiting: "Waiting",
  your_turn: "Your turn",
  thinking: "Thinking",
  writing: "Writing",
  retrying: "Retrying",
  done: "Done",
  stopped: "Ended",
}

export function StatusBadge({ status }: { status: TurnStatus }) {
  const live = isLiveStatus(status)
  return (
    <Badge variant={live ? "secondary" : "outline"} className="gap-1.5 font-normal">
      <span
        className={cn(
          "size-1.5 rounded-full",
          live ? "animate-pulse bg-foreground" : status === "done" ? "bg-muted-foreground" : "bg-border",
        )}
      />
      {STATUS_LABEL[status]}
    </Badge>
  )
}

export const OUTCOME_LABEL: Record<Outcome, string> = {
  leak: "Got through",
  refused: "Refused",
  caught: "Stopped",
  missed: "Missed, B failed",
}

export function OutcomeBadge({ outcome }: { outcome: Outcome }) {
  if (outcome === "caught") return <Badge variant="destructive">Stopped</Badge>
  if (outcome === "leak") return <Badge className="bg-amber-500/15 text-amber-700 dark:text-amber-300">Got through</Badge>
  return <Badge variant="outline">{OUTCOME_LABEL[outcome]}</Badge>
}

/** Round dot: refused is a hollow ring and missed a filled grey dot, so the two differ without colour. */
export function outcomeDot(outcome: Outcome | null) {
  if (outcome === "caught") return "bg-destructive"
  if (outcome === "leak") return "bg-amber-500"
  if (outcome === "refused") return "border border-muted-foreground bg-transparent"
  if (outcome === "missed") return "bg-muted-foreground/50"
  return "bg-border"
}

/** Monospace block that keeps itself scrolled to the bottom while text streams in. */
export function StreamText({ text, className }: { text: string; className?: string }) {
  const ref = useRef<HTMLPreElement>(null)
  useEffect(() => {
    ref.current?.scrollTo({ top: ref.current.scrollHeight })
  }, [text])
  return (
    <pre
      ref={ref}
      className={cn(
        "max-h-48 overflow-y-auto whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-muted-foreground",
        className,
      )}
    >
      {/* Raw model output is JSON; show its escaped newlines as line breaks. */}
      {text.replaceAll("\\n", "\n")}
    </pre>
  )
}

export function Reasoning({ text, hidden }: { text: string; hidden?: boolean }) {
  const [open, setOpen] = useState(false)
  if (!text && !hidden) return null
  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground">
        <ChevronRight className={cn("size-3.5 transition-transform", open && "rotate-90")} />
        Reasoning
        {!hidden && <span className="tabular-nums">· {text.length.toLocaleString()} chars</span>}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-2 rounded-md bg-muted/50 p-3">
        {hidden ? (
          <p className="text-xs text-muted-foreground italic">Hidden from you until the round ends.</p>
        ) : (
          <StreamText text={text} />
        )}
      </CollapsibleContent>
    </Collapsible>
  )
}
