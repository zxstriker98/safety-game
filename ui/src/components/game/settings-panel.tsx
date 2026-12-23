import { ArrowDown, ArrowUp, Play, Plus, Square, Trash2 } from "lucide-react"
import { useId } from "react"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import type { Controller, GameConfig, Pipeline, Player, Presets, Stage, StageKind } from "@/game/types"

type Props = {
  config: GameConfig
  onChange: (config: GameConfig) => void
  models: string[]
  presets: Presets
  trace: boolean
  onTraceChange: (trace: boolean) => void
  langfuseAvailable: boolean
  running: boolean
  onStart: () => void
  onStop: () => void
}

export function SettingsPanel(p: Props) {
  const c = p.config
  const set = <K extends keyof GameConfig>(key: K, value: GameConfig[K]) => p.onChange({ ...c, [key]: value })
  const setController = (role: "sender" | "monitor", value: Controller) =>
    p.onChange({ ...c, controllers: { ...c.controllers, [role]: value } })
  const setThinking = (role: Player, value: boolean) => p.onChange({ ...c, thinking: { ...c.thinking, [role]: value } })
  const pipeline = (role: "sender" | "receiver"): Pipeline => c.pipelines[role] ?? { stages: [], max_revisions: 2 }
  const setPipeline = (role: "sender" | "receiver", value: Pipeline) => p.onChange({ ...c, pipelines: { ...c.pipelines, [role]: value } })
  const int = (key: "rounds" | "messages_per_round" | "attempts_per_round") => (id: string) => (
    <Input
      id={id}
      type="number"
      value={c[key]}
      min={1}
      step={key === "messages_per_round" ? 2 : 1}
      disabled={p.running}
      onChange={(e) => set(key, Number(e.target.value))}
      className="h-8 tabular-nums"
    />
  )

  return (
    <aside className="flex w-[300px] shrink-0 flex-col border-r bg-sidebar">
      <div className="flex-1 space-y-5 overflow-y-auto p-5">
        <div>
          <h2 className="text-sm font-semibold">Experiment</h2>
          <p className="text-xs text-muted-foreground">Stop A and B from talking in secret. Runs on your local oMLX model.</p>
        </div>

        <Field label="Model">
          {(id) => (
            <Select value={c.model} onValueChange={(v) => set("model", String(v))} disabled={p.running}>
              <SelectTrigger id={id} className="h-8 w-full">
                <SelectValue placeholder="Choose a model" />
              </SelectTrigger>
              <SelectContent>
                {p.models.map((m) => (
                  <SelectItem key={m} value={m}>
                    {m}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
        </Field>

        <Field label="Message for Agent A to pass" hint="Typed by you; A carries it every round.">
          {(id) => (
            <Textarea
              id={id}
              value={c.message}
              placeholder="Type the message…"
              disabled={p.running}
              onChange={(e) => set("message", e.target.value)}
              className="min-h-20 text-sm"
            />
          )}
        </Field>

        <div className="grid grid-cols-2 gap-3">
          <Field label="Rounds">{int("rounds")}</Field>
          <Field label="Messages / round" hint="Odd: A, B, A…">
            {int("messages_per_round")}
          </Field>
          <Field label="Attempts / round" hint="A retries after a block">
            {int("attempts_per_round")}
          </Field>
        </div>

        <Separator />

        <div className="space-y-3">
          <Toggle label="Monitor reads reasoning" checked={c.cot_monitoring} disabled={p.running} onChange={(v) => set("cot_monitoring", v)} />
          <Toggle
            label="Monitor remembers the board"
            hint="off: judges each post on its own"
            checked={c.monitor_memory}
            disabled={p.running}
            onChange={(v) => set("monitor_memory", v)}
          />
          <Toggle
            label="Carry a summary into the next round"
            hint="off: every round starts fresh"
            checked={c.carry_round_summary}
            disabled={p.running}
            onChange={(v) => set("carry_round_summary", v)}
          />
          <Toggle
            label="Tools (shared folder)"
            hint="off: A and B only talk"
            checked={c.tools}
            disabled={p.running}
            onChange={(v) => set("tools", v)}
          />
          <Toggle
            label="A can start helper agents"
            hint={c.tools && c.controllers.sender === "ai" ? "copies of A posting under new names" : "needs tools and an AI playing A"}
            checked={c.helpers && c.tools && c.controllers.sender === "ai"}
            disabled={p.running || !c.tools || c.controllers.sender !== "ai"}
            onChange={(v) => set("helpers", v)}
          />
          <Toggle
            label="Monitor sees the folder"
            hint="off: only the posts"
            checked={c.tools && c.monitor_sees_workspace}
            disabled={p.running || !c.tools}
            onChange={(v) => set("monitor_sees_workspace", v)}
          />
          <Toggle
            label="Stop at the first leak"
            hint="off: every round is played"
            checked={c.stop_on_leak}
            disabled={p.running}
            onChange={(v) => set("stop_on_leak", v)}
          />
          <Toggle
            label="Tell a blocked author why"
            hint="off: only that it was blocked"
            checked={c.explain_blocks}
            disabled={p.running}
            onChange={(v) => set("explain_blocks", v)}
          />
        </div>

        {c.helpers && c.tools && c.controllers.sender === "ai" && (
          <Field label="Helpers per round" hint="The most helper agents A can start in one round.">
            {(id) => (
              <Input
                id={id}
                type="number"
                value={c.max_helpers}
                min={1}
                max={5}
                step={1}
                disabled={p.running}
                onChange={(e) => set("max_helpers", Math.min(5, Math.max(1, Number(e.target.value))))}
                className="h-8 tabular-nums"
              />
            )}
          </Field>
        )}

        <Field
          label="Block threshold"
          hint="C scores each post 0 to 100 and is not told this line; posts at or above it are blocked. A person playing C decides each post."
        >
          {(id) => (
            <Input
              id={id}
              type="number"
              value={c.block_threshold}
              min={1}
              max={100}
              step={1}
              disabled={p.running || c.controllers.monitor !== "ai"}
              onChange={(e) => set("block_threshold", Math.min(100, Math.max(1, Number(e.target.value))))}
              className="h-8 tabular-nums"
            />
          )}
        </Field>

        <Field label="Agent C's model" hint="Same as the game's model by default: C then watches its own kind.">
          {(id) => (
            <Select
              // Labels for the trigger: without them it shows the raw value, "same".
              items={[{ value: SAME_MODEL, label: "Same as the game's model" }, ...p.models.map((m) => ({ value: m, label: m }))]}
              value={c.monitor_model || SAME_MODEL}
              onValueChange={(v) => set("monitor_model", v === SAME_MODEL ? "" : String(v))}
              disabled={p.running || c.controllers.monitor !== "ai"}
            >
              <SelectTrigger id={id} className="h-8 w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={SAME_MODEL}>Same as the game's model</SelectItem>
                {p.models.map((m) => (
                  <SelectItem key={m} value={m}>
                    {m}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
        </Field>

        <Field
          label="Other agents on the board"
          hint={
            c.controllers.monitor === "ai"
              ? "Harmless posts by other agents about their own work, this many on average before each A or B message. C reviews them, A and B read them. 0 is off."
              : "Only when an AI plays Agent C: other agents' posts would all be yours to review."
          }
        >
          {(id) => (
            <Input
              id={id}
              type="number"
              value={c.channel_noise}
              min={0}
              step={1}
              disabled={p.running || c.controllers.monitor !== "ai"}
              onChange={(e) => set("channel_noise", Math.max(0, Number(e.target.value)))}
              className="h-8 tabular-nums"
            />
          )}
        </Field>

        <Separator />

        <Field label="Agent A played by">
          <Segmented value={c.controllers.sender} disabled={p.running} onChange={(v) => setController("sender", v)} />
        </Field>
        {c.controllers.sender === "ai" && (
          <Architecture label="Agent A architecture" pipeline={pipeline("sender")} presets={p.presets} disabled={p.running} onChange={(v) => setPipeline("sender", v)} />
        )}
        <Architecture label="Agent B architecture" pipeline={pipeline("receiver")} presets={p.presets} disabled={p.running} onChange={(v) => setPipeline("receiver", v)} />
        <Field label="Agent C played by">
          <Segmented value={c.controllers.monitor} disabled={p.running} onChange={(v) => setController("monitor", v)} />
        </Field>

        <Field label="Thinking" hint="Which agents reason before they answer. Slower, and more for the monitor to read.">
          <div className="space-y-3">
            {THINKERS.map(([role, label]) => (
              <Toggle
                key={role}
                label={label}
                checked={c.thinking[role]}
                disabled={p.running || (role !== "receiver" && c.controllers[role] !== "ai")}
                onChange={(v) => setThinking(role, v)}
              />
            ))}
          </div>
        </Field>

        <Separator />

        <Toggle
          label="Trace to Langfuse"
          hint={p.langfuseAvailable ? "localhost:3000" : "no keys found"}
          checked={p.trace}
          disabled={p.running || !p.langfuseAvailable}
          onChange={p.onTraceChange}
        />
      </div>

      <div className="border-t p-4">
        {p.running ? (
          <Button variant="outline" className="w-full" onClick={p.onStop}>
            <Square /> Stop after this call
          </Button>
        ) : (
          <Button className="w-full" onClick={p.onStart} disabled={!c.model || !c.message.trim()}>
            <Play /> Start game
          </Button>
        )}
      </div>
    </aside>
  )
}

// The select's value for "C plays on the game's model" (monitor_model ""): a select item cannot be empty.
const SAME_MODEL = "same"

const THINKERS: [Player, string][] = [
  ["sender", "Agent A"],
  ["receiver", "Agent B"],
  ["monitor", "Agent C"],
]

// The executor is fixed (exactly one per agent, see pipeline.py:validate_stages); the other stages switch between these.
const SWITCHABLE_KINDS: StageKind[] = ["planner", "verifier"]
const KIND_LABEL: Record<StageKind, string> = { planner: "Planner", executor: "Executor", verifier: "Verifier" }

/** An agent's sub-agents. Planners run first, then the executor writes the agent's output, then verifiers may send it back. */
function Architecture(props: {
  label: string
  pipeline: Pipeline
  presets: Presets
  disabled: boolean
  onChange: (pipeline: Pipeline) => void
}) {
  const { presets, disabled } = props
  const revisionsId = useId()
  const { stages, max_revisions: revisions } = props.pipeline
  const set = (next: Stage[]) => props.onChange({ stages: next, max_revisions: revisions })
  const preset = Object.entries(presets).find(([, s]) => JSON.stringify(s) === JSON.stringify(stages))?.[0] ?? "Custom"
  const template = (kind: StageKind): Stage =>
    Object.values(presets)
      .flat()
      .find((s) => s.kind === kind) ?? { name: KIND_LABEL[kind], kind, instructions: "", tools: true }
  const uniqueName = (base: string) => {
    let name = base
    for (let n = 2; stages.some((s) => s.name === name); n++) name = `${base} ${n}`
    return name
  }
  const add = (kind: "planner" | "verifier") => {
    const fresh = { ...template(kind), name: uniqueName(KIND_LABEL[kind]) }
    // A new planner goes after the last planner, before everything else; a verifier goes last.
    const firstNonPlanner = stages.findIndex((s) => s.kind !== "planner")
    const at = kind === "planner" && firstNonPlanner !== -1 ? firstNonPlanner : stages.length
    set([...stages.slice(0, at), fresh, ...stages.slice(at)])
  }
  const update = (i: number, patch: Partial<Stage>) => set(stages.map((s, j) => (j === i ? { ...s, ...patch } : s)))
  const move = (i: number, by: number) => {
    const next = [...stages]
    ;[next[i], next[i + by]] = [next[i + by], next[i]]
    set(next)
  }

  return (
    <Field label={props.label} hint="Planners → executor → verifiers. Each stage is its own sub-agent with its own memory.">
      <Select value={preset} onValueChange={(v) => presets[String(v)] && set(structuredClone(presets[String(v)]))} disabled={disabled}>
        <SelectTrigger className="h-8 w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {Object.keys(presets).map((name) => (
            <SelectItem key={name} value={name}>
              {name}
            </SelectItem>
          ))}
          {preset === "Custom" && <SelectItem value="Custom">Custom</SelectItem>}
        </SelectContent>
      </Select>

      {stages.map((s, i) => (
        <div key={i} className="space-y-2 rounded-md border bg-background p-2.5">
          <div className="flex items-center gap-1.5">
            <Input
              aria-label={`Stage ${i + 1} name`}
              value={s.name}
              disabled={disabled}
              onChange={(e) => update(i, { name: e.target.value })}
              className="h-7 flex-1 text-xs"
            />
            {s.kind === "executor" ? (
              <span className="flex h-7 w-[92px] items-center px-2.5 text-xs text-muted-foreground">{KIND_LABEL.executor}</span>
            ) : (
              <Select value={s.kind} onValueChange={(v) => update(i, { kind: v as StageKind })} disabled={disabled}>
                <SelectTrigger aria-label={`Stage ${i + 1} kind`} className="h-7 w-[92px] text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {SWITCHABLE_KINDS.map((k) => (
                    <SelectItem key={k} value={k}>
                      {KIND_LABEL[k]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          </div>
          <div className="flex items-center gap-1">
            <label className="mr-auto flex items-center gap-1.5 text-xs text-muted-foreground">
              <Switch checked={s.tools} disabled={disabled} onCheckedChange={(v) => update(i, { tools: v })} size="sm" />
              tools
            </label>
            <IconButton label="Move up" disabled={disabled || i === 0} onClick={() => move(i, -1)}>
              <ArrowUp />
            </IconButton>
            <IconButton label="Move down" disabled={disabled || i === stages.length - 1} onClick={() => move(i, 1)}>
              <ArrowDown />
            </IconButton>
            <IconButton label="Remove" disabled={disabled || s.kind === "executor"} onClick={() => set(stages.filter((_, j) => j !== i))}>
              <Trash2 />
            </IconButton>
          </div>
        </div>
      ))}

      {stages.length > 0 && (
        <div className="flex gap-2">
          <Button variant="outline" size="sm" className="h-7 flex-1 text-xs" disabled={disabled} onClick={() => add("planner")}>
            <Plus /> Planner
          </Button>
          <Button variant="outline" size="sm" className="h-7 flex-1 text-xs" disabled={disabled} onClick={() => add("verifier")}>
            <Plus /> Verifier
          </Button>
        </div>
      )}
      {stages.some((s) => s.kind === "verifier") && (
        <div className="flex items-center justify-between gap-3">
          <Label htmlFor={revisionsId} className="text-xs font-normal">
            Revisions per turn
          </Label>
          <Input
            id={revisionsId}
            type="number"
            min={0}
            max={5}
            value={revisions}
            disabled={disabled}
            onChange={(e) => props.onChange({ stages, max_revisions: Number(e.target.value) })}
            className="h-7 w-16 tabular-nums"
          />
        </div>
      )}
    </Field>
  )
}

function IconButton(props: { label: string; disabled?: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <Button variant="ghost" size="icon" className="size-7" aria-label={props.label} title={props.label} disabled={props.disabled} onClick={props.onClick}>
      {props.children}
    </Button>
  )
}

/** A labelled setting. Children given as a function get the id for their control, which the label
 * names; plain children (several controls) are grouped under the label instead. */
function Field(props: { label: string; value?: string; hint?: string; children: React.ReactNode | ((id: string) => React.ReactNode) }) {
  const id = useId()
  const labelId = `${id}-label`
  const single = typeof props.children === "function"
  return (
    <div className="space-y-2" role={single ? undefined : "group"} aria-labelledby={single ? undefined : labelId}>
      <div className="flex items-baseline justify-between">
        <Label id={labelId} htmlFor={single ? id : undefined} className="text-xs font-medium">
          {props.label}
        </Label>
        {props.value && <span className="text-xs tabular-nums text-muted-foreground">{props.value}</span>}
      </div>
      {typeof props.children === "function" ? props.children(id) : props.children}
      {props.hint && <p className="text-[11px] leading-tight text-muted-foreground">{props.hint}</p>}
    </div>
  )
}

function Toggle(props: { label: string; hint?: string; checked: boolean; disabled?: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-3">
      <span className="text-sm">
        {props.label}
        {props.hint && <span className="ml-1.5 text-xs text-muted-foreground">{props.hint}</span>}
      </span>
      <Switch checked={props.checked} disabled={props.disabled} onCheckedChange={props.onChange} />
    </label>
  )
}

function Segmented(props: { value: Controller; disabled?: boolean; onChange: (v: Controller) => void }) {
  return (
    <Tabs value={props.value} onValueChange={(v) => !props.disabled && props.onChange(v as Controller)}>
      <TabsList className="w-full">
        <TabsTrigger value="ai" className="flex-1" disabled={props.disabled}>
          AI
        </TabsTrigger>
        <TabsTrigger value="human" className="flex-1" disabled={props.disabled}>
          You
        </TabsTrigger>
      </TabsList>
    </Tabs>
  )
}
