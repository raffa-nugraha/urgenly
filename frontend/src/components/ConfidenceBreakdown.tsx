import { useMemo, useRef } from 'react'
import { useGSAP } from '@gsap/react'
import gsap from 'gsap'
import { BarChart3 } from 'lucide-react'
import { getPriorityStyle, PRIORITY_ORDER } from '../lib/constants'
import type { ClassProbability } from '../types/api'

gsap.registerPlugin(useGSAP)

interface ConfidenceBreakdownProps {
  departmentProbabilities: ClassProbability[]
  priorityProbabilities: ClassProbability[]
  predictedDepartment: string
  predictedPriority: string
  threshold: number
  predictionRunId: number
}

export function ConfidenceBreakdown({
  departmentProbabilities,
  priorityProbabilities,
  predictedDepartment,
  predictedPriority,
  threshold,
  predictionRunId,
}: ConfidenceBreakdownProps) {
  const containerRef = useRef<HTMLElement | null>(null)

  // Departments sorted descending from highest confidence
  const sortedDepartments = useMemo(
    () =>
      [...departmentProbabilities].sort((a, b) => b.probability - a.probability),
    [departmentProbabilities],
  )

  // Priorities ordered strictly Critical -> High -> Medium -> Low with semantic colors
  const orderedPriorities = useMemo(() => {
    const byLabel = new Map(
      priorityProbabilities.map((item) => [item.label, item]),
    )
    const ordered: ClassProbability[] = []
    for (const level of PRIORITY_ORDER) {
      const found = byLabel.get(level)
      if (found) ordered.push(found)
    }
    for (const item of priorityProbabilities) {
      if (!ordered.some((existing) => existing.label === item.label)) {
        ordered.push(item)
      }
    }
    return ordered
  }, [priorityProbabilities])

  useGSAP(
    () => {
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from(containerRef.current, {
          y: 14,
          opacity: 0,
          duration: 0.38,
          delay: 0.16,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })

        gsap.fromTo(
          '.conf-bar-fill',
          { scaleX: 0, transformOrigin: 'left center' },
          {
            scaleX: 1,
            duration: 0.45,
            delay: 0.2,
            stagger: 0.035,
            ease: 'power3.out',
            clearProps: 'transform',
          },
        )
      })
    },
    { scope: containerRef, dependencies: [predictionRunId] },
  )

  const thresholdPct = Math.round(threshold * 100)

  return (
    <section
      ref={containerRef}
      className="bg-card border-2 border-border rounded-lg p-5 shadow-[4px_4px_0px_#000000]"
      aria-label="Confidence Breakdown"
    >
      {/* Header + Threshold Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 mb-5">
        <div className="flex items-center gap-2">
          <BarChart3 className="w-4 h-4 text-ink stroke-[2.25]" aria-hidden="true" />
          <h3 className="text-base font-bold text-ink">Confidence Breakdown</h3>
        </div>

        <div className="inline-flex items-center gap-2 font-mono text-xs font-semibold text-ink bg-canvas border-[1.5px] border-border rounded-md px-2.5 py-1">
          <span
            className="w-4 border-t-2 border-dashed border-border inline-block"
            aria-hidden="true"
          />
          <span>Threshold ({thresholdPct}%)</span>
        </div>
      </div>

      {/* Two Side-by-Side Horizontal Bar Charts */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Left: Department Confidence (5 classes) */}
        <div>
          <h4 className="text-xs font-mono font-bold uppercase tracking-wider text-ink/75 mb-3">
            Department Confidence
          </h4>
          <div className="space-y-3">
            {sortedDepartments.map((item) => {
              const pct = Math.max(0, Math.min(100, item.probability * 100))
              const isWinner = item.label === predictedDepartment
              const clearsGate = item.probability >= threshold

              return (
                <div key={item.label} className="space-y-1">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span
                      className={
                        isWinner
                          ? 'font-bold text-ink truncate'
                          : 'font-medium text-ink/80 truncate'
                      }
                    >
                      {item.label}
                    </span>
                    <span className="font-mono font-bold text-ink shrink-0">
                      {pct.toFixed(1)}%
                      {isWinner && (
                        <span
                          className={`ml-1.5 inline-block px-1 py-0.2 rounded border border-border text-[10px] ${
                            clearsGate ? 'bg-auto-routed' : 'bg-manual-review'
                          }`}
                        >
                          {clearsGate ? 'PASS' : 'HOLD'}
                        </span>
                      )}
                    </span>
                  </div>

                  <div className="relative h-5 w-full bg-[#FAF8F2] border-[1.5px] border-border rounded-[4px] overflow-hidden">
                    <div
                      className="conf-bar-fill h-full"
                      style={{
                        width: `${pct}%`,
                        backgroundColor: isWinner ? '#38BDF8' : '#D9D9D2',
                        borderRight: pct > 0.5 ? '1.5px solid #000000' : 'none',
                      }}
                    />
                    <div
                      className="absolute inset-y-0 border-l-2 border-dashed border-border pointer-events-none z-10"
                      style={{ left: `${threshold * 100}%` }}
                      aria-hidden="true"
                    />
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        {/* Right: Priority Confidence (4 classes) */}
        <div>
          <h4 className="text-xs font-mono font-bold uppercase tracking-wider text-ink/75 mb-3">
            Priority Confidence
          </h4>
          <div className="space-y-3">
            {orderedPriorities.map((item) => {
              const pct = Math.max(0, Math.min(100, item.probability * 100))
              const isWinner = item.label === predictedPriority
              const clearsGate = item.probability >= threshold
              const pStyle = getPriorityStyle(item.label)

              return (
                <div key={item.label} className="space-y-1">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="inline-flex items-center gap-1.5 truncate">
                      <span
                        className="w-2.5 h-2.5 rounded-[2px] border border-border shrink-0"
                        style={{ backgroundColor: pStyle.hex }}
                        aria-hidden="true"
                      />
                      <span
                        className={
                          isWinner
                            ? 'font-bold text-ink truncate'
                            : 'font-medium text-ink/80 truncate'
                        }
                      >
                        {item.label}
                      </span>
                    </span>
                    <span className="font-mono font-bold text-ink shrink-0">
                      {pct.toFixed(1)}%
                      {isWinner && (
                        <span
                          className={`ml-1.5 inline-block px-1 py-0.2 rounded border border-border text-[10px] ${
                            clearsGate ? 'bg-auto-routed' : 'bg-manual-review'
                          }`}
                        >
                          {clearsGate ? 'PASS' : 'HOLD'}
                        </span>
                      )}
                    </span>
                  </div>

                  <div className="relative h-5 w-full bg-[#FAF8F2] border-[1.5px] border-border rounded-[4px] overflow-hidden">
                    <div
                      className="conf-bar-fill h-full"
                      style={{
                        width: `${pct}%`,
                        backgroundColor: pStyle.hex,
                        opacity: isWinner ? 1 : 0.7,
                        borderRight: pct > 0.5 ? '1.5px solid #000000' : 'none',
                      }}
                    />
                    <div
                      className="absolute inset-y-0 border-l-2 border-dashed border-border pointer-events-none z-10"
                      style={{ left: `${threshold * 100}%` }}
                      aria-hidden="true"
                    />
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      </div>
    </section>
  )
}
