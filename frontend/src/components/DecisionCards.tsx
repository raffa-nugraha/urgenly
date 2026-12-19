import { useRef } from 'react'
import { useGSAP } from '@gsap/react'
import gsap from 'gsap'
import { AlertTriangle, CheckCircle2, Clock, Timer } from 'lucide-react'
import { getPriorityStyle, ROUTING_STYLES } from '../lib/constants'
import type { PredictResponse, RoutingStatus } from '../types/api'

gsap.registerPlugin(useGSAP)

interface DecisionCardsProps {
  result: PredictResponse
  liveRoutingStatus: RoutingStatus
  threshold: number
  predictionRunId: number
}

export function DecisionCards({
  result,
  liveRoutingStatus,
  threshold,
  predictionRunId,
}: DecisionCardsProps) {
  const gridRef = useRef<HTMLDivElement | null>(null)

  useGSAP(
    () => {
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from('.decision-card', {
          y: 14,
          opacity: 0,
          duration: 0.36,
          stagger: 0.07,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })
      })
    },
    { scope: gridRef, dependencies: [predictionRunId] },
  )

  const priorityStyle = getPriorityStyle(result.priority)
  const routingStyle = ROUTING_STYLES[liveRoutingStatus]
  const thresholdPct = Math.round(threshold * 100)
  const deptConfPct = (result.dept_confidence * 100).toFixed(1)
  const prioConfPct = (result.priority_confidence * 100).toFixed(1)

  return (
    <div
      ref={gridRef}
      className="grid grid-cols-1 sm:grid-cols-3 gap-4"
      aria-label="Prediction decision summary"
    >
      {/* Card 1: Predicted Department */}
      <article className="decision-card bg-card border-2 border-border rounded-lg p-4 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-3">
        <p className="text-[11px] font-mono font-bold uppercase tracking-wider text-ink/70">
          Predicted Department
        </p>

        <h3 className="text-lg font-bold leading-snug text-ink">
          {result.department}
        </h3>

        <div className="flex items-center justify-between gap-2 pt-1">
          <span className="inline-flex items-center px-2.5 py-1 bg-primary border-[1.5px] border-border rounded-md font-mono text-xs font-bold text-ink">
            {deptConfPct}%
          </span>
          <span className="font-mono text-[11px] text-ink/70">
            {result.dept_confidence >= threshold ? '≥' : '<'} {thresholdPct}% gate
          </span>
        </div>
      </article>

      {/* Card 2: Priority & Target SLA */}
      <article className="decision-card bg-card border-2 border-border rounded-lg p-4 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-3">
        <p className="text-[11px] font-mono font-bold uppercase tracking-wider text-ink/70">
          Priority &amp; Target SLA
        </p>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center px-2.5 py-1 border-[1.5px] border-border rounded-md text-sm font-bold text-ink ${priorityStyle.bgClass}`}
          >
            {priorityStyle.label}
          </span>
          <span className="inline-flex items-center gap-1 px-2 py-1 bg-canvas border-[1.5px] border-border rounded-md font-mono text-xs font-semibold text-ink">
            <Clock className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>{result.target_sla}</span>
          </span>
        </div>

        <div className="flex items-center justify-between gap-2 pt-1">
          <span className="font-mono text-xs font-semibold text-ink">
            Conf: {prioConfPct}%
          </span>
          <span className="font-mono text-[11px] text-ink/70">
            {result.priority_confidence >= threshold ? '≥' : '<'} {thresholdPct}% gate
          </span>
        </div>
      </article>

      {/* Card 3: Routing Decision */}
      <article className="decision-card bg-card border-2 border-border rounded-lg p-4 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-3">
        <p className="text-[11px] font-mono font-bold uppercase tracking-wider text-ink/70">
          Routing Decision
        </p>

        <div>
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 border-[1.5px] border-border rounded-md text-xs font-bold text-ink ${routingStyle.bgClass}`}
          >
            {liveRoutingStatus === 'auto_routed' ? (
              <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
            ) : (
              <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
            )}
            <span>{routingStyle.label}</span>
          </span>
        </div>

        <div className="flex items-center justify-between gap-2 pt-1">
          <span className="inline-flex items-center gap-1 px-2 py-0.5 bg-canvas border-[1.5px] border-border rounded font-mono text-[11px] font-semibold text-ink">
            <Timer className="w-3 h-3 shrink-0" aria-hidden="true" />
            <span>{result.latency_ms.toFixed(1)} ms</span>
          </span>
          <span className="font-mono text-[11px] text-ink/70">
            Gate {thresholdPct}%
          </span>
        </div>
      </article>
    </div>
  )
}
