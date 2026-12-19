import { useMemo, useState } from 'react'
import { Grid3X3 } from 'lucide-react'
import type { ConfusionMatrixData } from '../types/api'

type MatrixTarget = 'department' | 'priority'

interface ConfusionMatrixCardProps {
  matrices: {
    department: ConfusionMatrixData
    priority: ConfusionMatrixData
  }
}

interface HoveredCellInfo {
  trueLabel: string
  predLabel: string
  count: number
  rowTotal: number
  rowPct: number
}

const SHORT_LABEL_MAP: Record<string, string> = {
  'Billing & Payments': 'Billing',
  'Customer Service & General': 'Cust. Svc',
  'IT & Infrastructure': 'IT & Infra',
  'Product Support': 'Product',
  'Technical Support': 'Technical',
  Low: 'Low',
  Medium: 'Medium',
  High: 'High',
  Critical: 'Critical',
}

function getShortLabel(label: string): string {
  return SHORT_LABEL_MAP[label] ?? label.slice(0, 10)
}

function getCellBackground(ratio: number): string {
  if (ratio <= 0) return '#FFFFFF'
  if (ratio < 0.18) return '#F0F9FF'
  if (ratio < 0.38) return '#E0F2FE'
  if (ratio < 0.62) return '#7DD3FC'
  return '#38BDF8'
}

export function ConfusionMatrixCard({ matrices }: ConfusionMatrixCardProps) {
  const [activeTarget, setActiveTarget] = useState<MatrixTarget>('department')
  const [hoveredCell, setHoveredCell] = useState<HoveredCellInfo | null>(null)

  const currentMatrix = matrices[activeTarget]

  const rowTotals = useMemo(
    () =>
      currentMatrix.matrix.map((row) =>
        row.reduce((sum, count) => sum + count, 0),
      ),
    [currentMatrix],
  )

  return (
    <section
      className="bench-viz-card bg-card border-2 border-border rounded-lg p-5 shadow-[4px_4px_0px_#000000] flex flex-col justify-between gap-4"
      aria-label="Confusion Matrix"
    >
      {/* Header + Segmented Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Grid3X3
              className="w-4 h-4 text-ink stroke-[2.25]"
              aria-hidden="true"
            />
            <h3 className="text-base font-bold text-ink">Confusion Matrix</h3>
          </div>
          <p className="font-mono text-[11px] text-ink/70 mt-0.5">
            Rows = True Label · Columns = Predicted Label
          </p>
        </div>

        <div
          role="group"
          aria-label="Select confusion matrix target"
          className="inline-flex items-center gap-1.5"
        >
          {(['department', 'priority'] as const).map((target) => {
            const isActive = activeTarget === target
            return (
              <button
                key={target}
                type="button"
                aria-pressed={isActive}
                onClick={() => {
                  setActiveTarget(target)
                  setHoveredCell(null)
                }}
                className={
                  isActive
                    ? 'px-3 py-1.5 text-xs font-bold border-2 border-border rounded-md bg-primary text-ink shadow-[2px_2px_0px_#000000] cursor-pointer'
                    : 'px-3 py-1.5 text-xs font-semibold border-2 border-border rounded-md bg-card text-ink brutal-press-sm cursor-pointer hover:bg-canvas'
                }
              >
                {target === 'department' ? 'Department' : 'Priority'}
              </button>
            )
          })}
        </div>
      </div>

      {/* Matrix Grid */}
      <div className="overflow-x-auto">
        <table className="w-full border-collapse table-fixed min-w-[360px]">
          <thead>
            <tr>
              <th className="w-[104px] p-1.5 text-left font-mono text-[10px] font-bold uppercase text-ink/65">
                True \ Pred
              </th>
              {currentMatrix.labels.map((colLabel) => (
                <th
                  key={colLabel}
                  title={`Predicted: ${colLabel}`}
                  className="p-1.5 text-center font-mono text-[10px] font-bold text-ink truncate"
                >
                  {getShortLabel(colLabel)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {currentMatrix.labels.map((rowLabel, rowIdx) => {
              const rowValues = currentMatrix.matrix[rowIdx] ?? []
              const rowTotal = rowTotals[rowIdx] ?? 0

              return (
                <tr key={rowLabel}>
                  <th
                    title={`True: ${rowLabel} (n=${rowTotal})`}
                    className="p-1.5 pr-2 text-left font-mono text-[11px] font-bold text-ink truncate"
                  >
                    {getShortLabel(rowLabel)}
                  </th>
                  {currentMatrix.labels.map((colLabel, colIdx) => {
                    const count = rowValues[colIdx] ?? 0
                    const ratio = rowTotal > 0 ? count / rowTotal : 0
                    const isDiagonal = rowIdx === colIdx
                    const rowPct = ratio * 100

                    return (
                      <td key={`${rowLabel}-${colLabel}`} className="p-1">
                        <div
                          onMouseEnter={() =>
                            setHoveredCell({
                              trueLabel: rowLabel,
                              predLabel: colLabel,
                              count,
                              rowTotal,
                              rowPct,
                            })
                          }
                          onMouseLeave={() => setHoveredCell(null)}
                          title={`True: ${rowLabel} → Pred: ${colLabel}: ${count} tickets (${rowPct.toFixed(1)}%)`}
                          style={{ backgroundColor: getCellBackground(ratio) }}
                          className={`h-11 sm:h-12 border-[1.5px] border-border rounded-[4px] flex flex-col items-center justify-center cursor-default transition-transform hover:-translate-y-[1px] ${
                            isDiagonal ? 'ring-1 ring-inset ring-border' : ''
                          }`}
                        >
                          <span className="font-mono text-xs sm:text-sm font-bold text-ink leading-none">
                            {count}
                          </span>
                          <span className="font-mono text-[9px] font-semibold text-ink/75 mt-0.5 leading-none">
                            {rowPct.toFixed(0)}%
                          </span>
                        </div>
                      </td>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* Hover Inspection Caption + Color Scale Legend */}
      <div className="pt-2 border-t border-border/20 flex flex-wrap items-center justify-between gap-2 text-xs">
        <p className="font-mono text-[11px] font-semibold text-ink">
          {hoveredCell ? (
            <>
              True <span className="underline">{hoveredCell.trueLabel}</span> →
              Pred <span className="underline">{hoveredCell.predLabel}</span>:{' '}
              <strong>{hoveredCell.count}</strong> / {hoveredCell.rowTotal} (
              {hoveredCell.rowPct.toFixed(1)}%)
            </>
          ) : (
            <span className="text-ink/70">
              Hover any cell to inspect exact ticket count &amp; row share.
            </span>
          )}
        </p>

        <div
          className="inline-flex items-center gap-1 font-mono text-[10px] font-bold text-ink/75"
          aria-label="Row proportion color scale"
        >
          <span>0%</span>
          {['#FFFFFF', '#F0F9FF', '#E0F2FE', '#7DD3FC', '#38BDF8'].map((hex) => (
            <span
              key={hex}
              className="w-3.5 h-3 border border-border rounded-[2px]"
              style={{ backgroundColor: hex }}
            />
          ))}
          <span>100%</span>
        </div>
      </div>
    </section>
  )
}
