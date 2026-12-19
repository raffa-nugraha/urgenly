import { useRef } from 'react'
import { useGSAP } from '@gsap/react'
import gsap from 'gsap'

gsap.registerPlugin(useGSAP)

interface BatchKpiCardsProps {
  totalCount: number
  autoRoutedCount: number
  manualReviewCount: number
  criticalCount: number
  batchRunId: number
}

export function BatchKpiCards({
  totalCount,
  autoRoutedCount,
  manualReviewCount,
  criticalCount,
  batchRunId,
}: BatchKpiCardsProps) {
  const gridRef = useRef<HTMLDivElement | null>(null)

  useGSAP(
    () => {
      if (batchRunId === 0) return
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from('.batch-kpi-card', {
          y: 14,
          opacity: 0,
          duration: 0.36,
          stagger: 0.06,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })
      })
    },
    { scope: gridRef, dependencies: [batchRunId] },
  )

  const autoPct =
    totalCount > 0 ? ((autoRoutedCount / totalCount) * 100).toFixed(1) : '0.0'
  const manualPct =
    totalCount > 0 ? ((manualReviewCount / totalCount) * 100).toFixed(1) : '0.0'

  return (
    <div
      ref={gridRef}
      className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4"
      aria-label="Batch triage KPI summary"
    >
      {/* Card 1: Total Tickets */}
      <article className="batch-kpi-card bg-[#E0F2FE] border-2 border-border rounded-lg p-4 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-2.5">
        <p className="text-[11px] font-mono font-bold uppercase tracking-wider text-ink/75">
          Total Tickets
        </p>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-mono text-3xl font-bold text-ink">
            {totalCount}
          </span>
          <span className="px-2 py-0.5 bg-card border-[1.5px] border-border rounded font-mono text-[11px] font-bold text-ink">
            Queue
          </span>
        </div>
      </article>

      {/* Card 2: Auto-Routed */}
      <article className="batch-kpi-card bg-[#E6FCF2] border-2 border-border rounded-lg p-4 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-2.5">
        <p className="text-[11px] font-mono font-bold uppercase tracking-wider text-ink/75">
          Auto-Routed
        </p>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-mono text-3xl font-bold text-ink">
            {autoRoutedCount}
          </span>
          <span className="px-2.5 py-0.5 bg-auto-routed border-[1.5px] border-border rounded font-mono text-xs font-bold text-ink">
            {autoPct}%
          </span>
        </div>
      </article>

      {/* Card 3: Manual Review */}
      <article className="batch-kpi-card bg-[#FFF9DB] border-2 border-border rounded-lg p-4 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-2.5">
        <p className="text-[11px] font-mono font-bold uppercase tracking-wider text-ink/75">
          Manual Review
        </p>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-mono text-3xl font-bold text-ink">
            {manualReviewCount}
          </span>
          <span className="px-2.5 py-0.5 bg-manual-review border-[1.5px] border-border rounded font-mono text-xs font-bold text-ink">
            {manualPct}%
          </span>
        </div>
      </article>

      {/* Card 4: Critical SLA */}
      <article className="batch-kpi-card bg-[#FFE8E8] border-2 border-border rounded-lg p-4 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-2.5">
        <p className="text-[11px] font-mono font-bold uppercase tracking-wider text-ink/75">
          Critical SLA (Under 15m)
        </p>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-mono text-3xl font-bold text-ink">
            {criticalCount}
          </span>
          <span className="px-2.5 py-0.5 bg-critical border-[1.5px] border-border rounded font-mono text-xs font-bold text-ink">
            Urgent
          </span>
        </div>
      </article>
    </div>
  )
}
