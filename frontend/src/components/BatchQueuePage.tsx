import { useMemo, useRef, useState } from 'react'
import { useGSAP } from '@gsap/react'
import gsap from 'gsap'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Clock,
  Download,
  FileSpreadsheet,
  FilterX,
  Loader2,
  SlidersHorizontal,
  Timer,
  Upload,
} from 'lucide-react'
import Papa from 'papaparse'
import {
  fetchSamples,
  predictBatchFile,
  predictBatchJson,
} from '../lib/api'
import {
  DEFAULT_THRESHOLD,
  getPriorityStyle,
  MAX_THRESHOLD,
  MIN_THRESHOLD,
  PRIORITY_ORDER,
  ROUTING_STYLES,
} from '../lib/constants'
import type {
  BatchPredictResponse,
  BatchSampleTicket,
  EvaluatedBatchTicket,
  RoutingStatus,
} from '../types/api'
import { BatchKpiCards } from './BatchKpiCards'

gsap.registerPlugin(useGSAP)

const PAGE_SIZE = 25

const PRIORITY_RANK_MAP: Record<string, number> = {
  Critical: 0,
  High: 1,
  Medium: 2,
  Low: 3,
}

interface BatchQueuePageProps {
  batchSampleTickets: BatchSampleTicket[]
  departmentClasses: string[]
  maxBatchSize: number
  samplesLoading: boolean
}

export function BatchQueuePage({
  batchSampleTickets,
  departmentClasses,
  maxBatchSize,
  samplesLoading,
}: BatchQueuePageProps) {
  const pageRef = useRef<HTMLDivElement | null>(null)
  const tableCardRef = useRef<HTMLElement | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const [batchData, setBatchData] = useState<BatchPredictResponse | null>(null)
  const [sourceLabel, setSourceLabel] = useState<string | null>(null)
  const [batchRunId, setBatchRunId] = useState(0)

  const [isProcessing, setIsProcessing] = useState(false)
  const [isDragOver, setIsDragOver] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const [thresholdPercent, setThresholdPercent] = useState(
    Math.round(DEFAULT_THRESHOLD * 100),
  )

  // Table filters & pagination state
  const [deptFilter, setDeptFilter] = useState('ALL')
  const [priorityFilter, setPriorityFilter] = useState('ALL')
  const [statusFilter, setStatusFilter] = useState<'ALL' | RoutingStatus>('ALL')
  const [currentPage, setCurrentPage] = useState(1)
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({})

  const threshold = thresholdPercent / 100

  // Subtle initial page entrance
  useGSAP(
    () => {
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from('.batch-control-card', {
          y: 16,
          opacity: 0,
          duration: 0.38,
          stagger: 0.08,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })
      })
    },
    { scope: pageRef },
  )

  // Animate bottom queue table card ONLY when a brand-new batch completes
  useGSAP(
    () => {
      if (batchRunId === 0) return
      const mm = gsap.matchMedia()
      mm.add('(prefers-reduced-motion: no-preference)', () => {
        gsap.from(tableCardRef.current, {
          y: 14,
          opacity: 0,
          duration: 0.38,
          delay: 0.12,
          ease: 'power3.out',
          clearProps: 'transform,opacity',
        })
      })
    },
    { scope: pageRef, dependencies: [batchRunId] },
  )

  const resetTableViewState = () => {
    setDeptFilter('ALL')
    setPriorityFilter('ALL')
    setStatusFilter('ALL')
    setCurrentPage(1)
    setExpandedIds({})
  }

  const handleUploadCsvFile = async (file: File) => {
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setErrorMessage(
        `Invalid file "${file.name}". Please upload a UTF-8 '.csv' file with 'subject' and 'body' columns.`,
      )
      return
    }

    setErrorMessage(null)
    setIsProcessing(true)

    try {
      const response = await predictBatchFile(file)
      setBatchData(response)
      setSourceLabel(file.name)
      resetTableViewState()
      setBatchRunId((prev) => prev + 1)
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : 'Failed to process the uploaded CSV file.',
      )
    } finally {
      setIsProcessing(false)
    }
  }

  const handleLoadSampleQueue = async () => {
    setErrorMessage(null)
    setIsProcessing(true)

    try {
      let ticketsToRun = batchSampleTickets
      if (ticketsToRun.length === 0) {
        const samples = await fetchSamples()
        ticketsToRun = samples.batch_sample_tickets
      }

      if (ticketsToRun.length === 0) {
        throw new Error('No sample queue tickets are available from the API.')
      }

      const response = await predictBatchJson(ticketsToRun)
      setBatchData(response)
      setSourceLabel(`Sample Queue (${response.total_tickets} unseen test tickets)`)
      resetTableViewState()
      setBatchRunId((prev) => prev + 1)
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : 'Failed to load and analyze the sample queue.',
      )
    } finally {
      setIsProcessing(false)
    }
  }

  const handleFileInputChange = (
    event: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const selected = event.target.files?.[0]
    event.target.value = ''
    if (selected) {
      void handleUploadCsvFile(selected)
    }
  }

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setIsDragOver(false)
    if (isProcessing) return
    const dropped = event.dataTransfer.files?.[0]
    if (dropped) {
      void handleUploadCsvFile(dropped)
    }
  }

  // Instant 0 ms client-side re-evaluation & priority sorting on threshold drag
  const evaluatedTickets = useMemo<EvaluatedBatchTicket[]>(() => {
    if (!batchData) return []

    return batchData.results
      .map((item) => {
        const routingStatus: RoutingStatus =
          item.dept_confidence >= threshold &&
          item.priority_confidence >= threshold
            ? 'auto_routed'
            : 'manual_review'
        const minConfidence = Math.min(
          item.dept_confidence,
          item.priority_confidence,
        )
        const priorityRank = PRIORITY_RANK_MAP[item.priority] ?? 99
        return {
          ...item,
          routingStatus,
          minConfidence,
          priorityRank,
        }
      })
      .sort((a, b) => {
        if (a.priorityRank !== b.priorityRank) {
          return a.priorityRank - b.priorityRank
        }
        if (a.minConfidence !== b.minConfidence) {
          return a.minConfidence - b.minConfidence
        }
        return a.row_index - b.row_index
      })
  }, [batchData, threshold])

  // Instant 0 ms KPI counts
  const kpiStats = useMemo(() => {
    let autoRouted = 0
    let manualReview = 0
    let critical = 0

    for (const row of evaluatedTickets) {
      if (row.routingStatus === 'auto_routed') {
        autoRouted += 1
      } else {
        manualReview += 1
      }
      if (row.priority === 'Critical') {
        critical += 1
      }
    }

    return {
      total: evaluatedTickets.length,
      autoRouted,
      manualReview,
      critical,
    }
  }, [evaluatedTickets])

  // Populate Department dropdown cleanly from API health classes + result data
  const departmentOptions = useMemo(() => {
    const unique = new Set<string>(departmentClasses)
    for (const row of evaluatedTickets) {
      unique.add(row.department)
    }
    return Array.from(unique).sort((a, b) => a.localeCompare(b))
  }, [departmentClasses, evaluatedTickets])

  // Instant 0 ms filtering
  const filteredTickets = useMemo(() => {
    return evaluatedTickets.filter((row) => {
      if (deptFilter !== 'ALL' && row.department !== deptFilter) return false
      if (priorityFilter !== 'ALL' && row.priority !== priorityFilter) {
        return false
      }
      if (statusFilter !== 'ALL' && row.routingStatus !== statusFilter) {
        return false
      }
      return true
    })
  }, [evaluatedTickets, deptFilter, priorityFilter, statusFilter])

  const hasActiveFilters =
    deptFilter !== 'ALL' || priorityFilter !== 'ALL' || statusFilter !== 'ALL'

  // Pagination slice (clamped safely if filters shrink total pages)
  const totalPages = Math.max(1, Math.ceil(filteredTickets.length / PAGE_SIZE))
  const safePage = Math.min(currentPage, totalPages)
  const startIdx = (safePage - 1) * PAGE_SIZE
  const paginatedTickets = useMemo(
    () => filteredTickets.slice(startIdx, startIdx + PAGE_SIZE),
    [filteredTickets, startIdx],
  )

  const handleToggleExpand = (ticketId: string) => {
    setExpandedIds((prev) => ({
      ...prev,
      [ticketId]: !prev[ticketId],
    }))
  }

  const handleExportCsv = () => {
    if (filteredTickets.length === 0) return

    const rowsForExport = filteredTickets.map((row) => ({
      ticket_id: row.ticket_id,
      subject: row.subject,
      body: row.body,
      department: row.department,
      dept_confidence: row.dept_confidence,
      priority: row.priority,
      priority_confidence: row.priority_confidence,
      target_sla: row.target_sla,
      routing_status: row.routingStatus,
      threshold_used: Number(threshold.toFixed(2)),
    }))

    const csvText = Papa.unparse(rowsForExport, {
      columns: [
        'ticket_id',
        'subject',
        'body',
        'department',
        'dept_confidence',
        'priority',
        'priority_confidence',
        'target_sla',
        'routing_status',
        'threshold_used',
      ],
    })

    const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'urgenly_triaged_tickets.csv'
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
    URL.revokeObjectURL(url)
  }

  const autoRatioPct =
    kpiStats.total > 0 ? (kpiStats.autoRouted / kpiStats.total) * 100 : 0

  return (
    <div ref={pageRef} className="space-y-6">
      {/* Top Control Row (~45% Left Upload, ~55% Right Threshold Simulator) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        {/* Left Card: Upload Support Tickets */}
        <section
          className="batch-control-card lg:col-span-5 bg-card border-2 border-border rounded-lg shadow-[4px_4px_0px_#000000] overflow-hidden flex flex-col"
          aria-label="Upload Support Tickets"
        >
          <div className="bg-[#BAE6FD] border-b-2 border-border px-5 py-3 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <FileSpreadsheet
                className="w-4 h-4 text-ink stroke-[2.25]"
                aria-hidden="true"
              />
              <h2 className="text-base font-bold text-ink">
                Upload Support Tickets
              </h2>
            </div>

            <span className="px-2 py-0.5 bg-card border-[1.5px] border-border rounded font-mono text-[11px] font-bold text-ink">
              Max {maxBatchSize} rows
            </span>
          </div>

          <div className="p-5 flex-1 flex flex-col justify-between gap-4">
            {/* Drag-and-Drop CSV Zone */}
            <div
              role="button"
              tabIndex={0}
              aria-label="Drop or select a CSV ticket file"
              onClick={() => {
                if (!isProcessing) fileInputRef.current?.click()
              }}
              onKeyDown={(e) => {
                if (
                  !isProcessing &&
                  (e.key === 'Enter' || e.key === ' ')
                ) {
                  e.preventDefault()
                  fileInputRef.current?.click()
                }
              }}
              onDragOver={(e) => {
                e.preventDefault()
                if (!isProcessing) setIsDragOver(true)
              }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={handleDrop}
              className={`border-2 border-dashed border-border rounded-lg p-5 text-center transition-colors cursor-pointer ${
                isDragOver ? 'bg-[#E0F2FE]' : 'bg-[#FAF8F2] hover:bg-[#F3F0E6]'
              } ${isProcessing ? 'opacity-65 cursor-wait' : ''}`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                onChange={handleFileInputChange}
                className="hidden"
              />
              <Upload
                className="w-6 h-6 text-ink mx-auto mb-2 stroke-[2.25]"
                aria-hidden="true"
              />
              <p className="text-sm font-bold text-ink">
                Drop tickets <span className="font-mono">.csv</span> here
              </p>
              <p className="font-mono text-[11px] text-ink/75 mt-1">
                Up to {maxBatchSize} rows · Columns: subject, body
              </p>
            </div>

            {/* Sample Queue Button + Status */}
            <div className="space-y-3">
              <button
                type="button"
                disabled={isProcessing}
                onClick={() => {
                  void handleLoadSampleQueue()
                }}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 bg-medium border-2 border-border rounded-md shadow-[4px_4px_0px_#000000] text-sm font-bold text-ink brutal-press cursor-pointer disabled:opacity-70 disabled:cursor-wait"
              >
                {isProcessing ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                    <span>Processing Batch Queue...</span>
                  </>
                ) : (
                  <>
                    <FileSpreadsheet
                      className="w-4 h-4 stroke-[2.25]"
                      aria-hidden="true"
                    />
                    <span>
                      Load Sample Queue
                      {samplesLoading ? '' : ` (${batchSampleTickets.length || 100})`}
                    </span>
                  </>
                )}
              </button>

              {batchData && sourceLabel && (
                <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-canvas border-[1.5px] border-border rounded-md font-mono text-[11px] font-semibold text-ink">
                  <span className="truncate" title={sourceLabel}>
                    Source: {sourceLabel}
                  </span>
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 bg-card border border-border rounded shrink-0">
                    <Timer className="w-3 h-3" aria-hidden="true" />
                    <span>{batchData.latency_ms.toFixed(0)} ms</span>
                  </span>
                </div>
              )}

              {errorMessage && (
                <div
                  role="alert"
                  className="flex items-start gap-2 p-3 bg-critical border-2 border-border rounded-md shadow-[2px_2px_0px_#000000] text-xs font-semibold text-ink"
                >
                  <AlertCircle
                    className="w-4 h-4 shrink-0 mt-0.5"
                    aria-hidden="true"
                  />
                  <span>{errorMessage}</span>
                </div>
              )}
            </div>
          </div>
        </section>

        {/* Right Card: Confidence Threshold Simulator */}
        <section
          className="batch-control-card lg:col-span-7 bg-card border-2 border-border rounded-lg shadow-[4px_4px_0px_#000000] overflow-hidden flex flex-col"
          aria-label="Confidence Threshold Simulator"
        >
          <div className="bg-canvas border-b-2 border-border px-5 py-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <SlidersHorizontal
                className="w-4 h-4 text-ink stroke-[2.25]"
                aria-hidden="true"
              />
              <h2 className="text-base font-bold text-ink">
                Confidence Threshold Simulator
              </h2>
            </div>

            <span className="px-2.5 py-0.5 bg-auto-routed border-[1.5px] border-border rounded font-mono text-xs font-bold text-ink shadow-[2px_2px_0px_#000000]">
              Instant · 0 ms
            </span>
          </div>

          <div className="p-5 flex-1 flex flex-col justify-between gap-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="space-y-1 max-w-md">
                <label
                  htmlFor="batch-threshold-slider"
                  className="block text-sm font-bold text-ink"
                >
                  Active Confidence Gate
                </label>
                <p className="text-xs text-ink/75 leading-relaxed">
                  Drag to simulate automation rate vs. human review load in real
                  time.
                </p>
              </div>

              <output
                htmlFor="batch-threshold-slider"
                className="px-4 py-2 bg-primary border-2 border-border rounded-md shadow-[3px_3px_0px_#000000] font-mono text-2xl font-bold text-ink"
              >
                {thresholdPercent}%
              </output>
            </div>

            <div>
              <input
                id="batch-threshold-slider"
                type="range"
                min={Math.round(MIN_THRESHOLD * 100)}
                max={Math.round(MAX_THRESHOLD * 100)}
                step={1}
                value={thresholdPercent}
                onChange={(e) => setThresholdPercent(Number(e.target.value))}
                className="brutal-slider w-full cursor-pointer"
              />
              <div className="flex items-center justify-between font-mono text-[11px] font-semibold text-ink/70 mt-1.5">
                <span>50% (More Auto)</span>
                <span>65% Default</span>
                <span>95% (Strict Review)</span>
              </div>
            </div>

            {/* Live Automation vs Manual Review Split Bar */}
            <div className="space-y-1.5 pt-1">
              <div className="flex items-center justify-between font-mono text-[11px] font-semibold text-ink">
                <span>
                  Auto-Routed: {autoRatioPct.toFixed(1)}% ({kpiStats.autoRouted})
                </span>
                <span>
                  Manual Review:{' '}
                  {kpiStats.total > 0 ? (100 - autoRatioPct).toFixed(1) : '0.0'}% (
                  {kpiStats.manualReview})
                </span>
              </div>
              <div className="h-4 w-full bg-[#FAF8F2] border-[1.5px] border-border rounded-[4px] overflow-hidden flex">
                {kpiStats.total > 0 && (
                  <>
                    <div
                      className="h-full bg-auto-routed"
                      style={{
                        width: `${autoRatioPct}%`,
                        borderRight:
                          autoRatioPct > 0 && autoRatioPct < 100
                            ? '1.5px solid #000000'
                            : 'none',
                      }}
                    />
                    <div
                      className="h-full bg-manual-review flex-1"
                    />
                  </>
                )}
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* KPI Summary Row (4 Neo-Brutalist Cards) */}
      <BatchKpiCards
        totalCount={kpiStats.total}
        autoRoutedCount={kpiStats.autoRouted}
        manualReviewCount={kpiStats.manualReview}
        criticalCount={kpiStats.critical}
        batchRunId={batchRunId}
      />

      {/* Bottom Main Card: Priority-Sorted Triage Queue */}
      <section
        ref={tableCardRef}
        className="bg-card border-2 border-border rounded-lg shadow-[4px_4px_0px_#000000] overflow-hidden"
        aria-label="Priority-Sorted Triage Queue"
      >
        {/* Table Card Header + Filter/Export Toolbar */}
        <div className="border-b-2 border-border bg-canvas px-5 py-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-bold text-ink">
                Priority-Sorted Triage Queue
              </h2>
              <p className="text-xs text-ink/70 mt-0.5">
                Sorted automatically from Critical SLA to Low priority, surfacing
                lowest-confidence items first within each tier.
              </p>
            </div>

            <button
              type="button"
              disabled={filteredTickets.length === 0}
              onClick={handleExportCsv}
              className="inline-flex items-center gap-2 px-4 py-2 bg-primary border-2 border-border rounded-md shadow-[4px_4px_0px_#000000] text-xs sm:text-sm font-bold text-ink brutal-press cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
            >
              <Download className="w-4 h-4 stroke-[2.25]" aria-hidden="true" />
              <span>Export Triaged CSV</span>
            </button>
          </div>

          {/* Filter Dropdowns */}
          <div className="flex flex-wrap items-center gap-2.5 pt-1">
            <select
              aria-label="Filter by Department"
              value={deptFilter}
              onChange={(e) => {
                setDeptFilter(e.target.value)
                setCurrentPage(1)
              }}
              className="px-3 py-1.5 bg-card border-[1.5px] border-border rounded-md text-xs font-semibold text-ink cursor-pointer focus:outline-none focus:bg-[#FAF8F2]"
            >
              <option value="ALL">All Departments</option>
              {departmentOptions.map((dept) => (
                <option key={dept} value={dept}>
                  {dept}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by Priority"
              value={priorityFilter}
              onChange={(e) => {
                setPriorityFilter(e.target.value)
                setCurrentPage(1)
              }}
              className="px-3 py-1.5 bg-card border-[1.5px] border-border rounded-md text-xs font-semibold text-ink cursor-pointer focus:outline-none focus:bg-[#FAF8F2]"
            >
              <option value="ALL">All Priorities</option>
              {PRIORITY_ORDER.map((prio) => (
                <option key={prio} value={prio}>
                  {prio}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by Routing Status"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value as 'ALL' | RoutingStatus)
                setCurrentPage(1)
              }}
              className="px-3 py-1.5 bg-card border-[1.5px] border-border rounded-md text-xs font-semibold text-ink cursor-pointer focus:outline-none focus:bg-[#FAF8F2]"
            >
              <option value="ALL">All Statuses</option>
              <option value="auto_routed">Auto-Routed</option>
              <option value="manual_review">Needs Manual Review</option>
            </select>

            {batchData && (
              <span className="px-2.5 py-1 bg-card border-[1.5px] border-border rounded-md font-mono text-xs font-bold text-ink">
                {hasActiveFilters
                  ? `${filteredTickets.length} of ${evaluatedTickets.length} shown`
                  : `${evaluatedTickets.length} shown`}
              </span>
            )}

            {hasActiveFilters && (
              <button
                type="button"
                onClick={() => {
                  setDeptFilter('ALL')
                  setPriorityFilter('ALL')
                  setStatusFilter('ALL')
                  setCurrentPage(1)
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1 bg-card border-[1.5px] border-border rounded-md text-xs font-semibold text-ink brutal-press-sm cursor-pointer"
              >
                <FilterX className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Reset Filters</span>
              </button>
            )}
          </div>
        </div>

        {/* Table Body / Empty States */}
        {!batchData ? (
          <div className="p-10 text-center space-y-4">
            <div className="w-12 h-12 mx-auto bg-[#FAF8F2] border-2 border-border rounded-lg shadow-[3px_3px_0px_#000000] flex items-center justify-center">
              <FileSpreadsheet className="w-6 h-6 text-ink" aria-hidden="true" />
            </div>
            <div className="space-y-1 max-w-md mx-auto">
              <h3 className="text-lg font-bold text-ink">
                No Ticket Queue Loaded Yet
              </h3>
              <p className="text-sm text-ink/75">
                Upload a CSV file above or load 100 unseen English test tickets
                from the backend to simulate automated routing and SLA queues.
              </p>
            </div>
            <button
              type="button"
              disabled={isProcessing}
              onClick={() => {
                void handleLoadSampleQueue()
              }}
              className="inline-flex items-center gap-2 px-5 py-2.5 bg-medium border-2 border-border rounded-md shadow-[4px_4px_0px_#000000] text-sm font-bold text-ink brutal-press cursor-pointer disabled:opacity-70"
            >
              {isProcessing ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                  <span>Loading Sample Tickets...</span>
                </>
              ) : (
                <>
                  <FileSpreadsheet className="w-4 h-4" aria-hidden="true" />
                  <span>Load 100 Sample Tickets</span>
                </>
              )}
            </button>
          </div>
        ) : filteredTickets.length === 0 ? (
          <div className="p-10 text-center space-y-3">
            <p className="text-sm font-bold text-ink">
              No tickets match the active filters.
            </p>
            <button
              type="button"
              onClick={() => {
                setDeptFilter('ALL')
                setPriorityFilter('ALL')
                setStatusFilter('ALL')
                setCurrentPage(1)
              }}
              className="inline-flex items-center gap-1.5 px-4 py-2 bg-card border-2 border-border rounded-md shadow-[2px_2px_0px_#000000] text-xs font-bold text-ink brutal-press-sm cursor-pointer"
            >
              <FilterX className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Reset Filters</span>
            </button>
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="bg-[#FAF8F2] border-b-2 border-border text-[11px] font-mono font-bold uppercase tracking-wider text-ink">
                    <th className="py-3 px-4 min-w-[280px]">Ticket</th>
                    <th className="py-3 px-4 min-w-[175px]">Department</th>
                    <th className="py-3 px-4 min-w-[170px]">Priority &amp; SLA</th>
                    <th className="py-3 px-4 min-w-[160px]">Confidence</th>
                    <th className="py-3 px-4 min-w-[175px]">Routing Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y-[1.5px] divide-border/20 text-sm">
                  {paginatedTickets.map((row) => {
                    const prioStyle = getPriorityStyle(row.priority)
                    const routeStyle = ROUTING_STYLES[row.routingStatus]
                    const isExpanded = Boolean(expandedIds[row.ticket_id])
                    const hasLongBody = row.body.length > 115
                    const deptPasses = row.dept_confidence >= threshold
                    const prioPasses = row.priority_confidence >= threshold

                    return (
                      <tr
                        key={row.ticket_id}
                        className="hover:bg-[#FAF8F2]/80 align-top transition-colors"
                      >
                        {/* Ticket Column */}
                        <td className="py-3.5 px-4">
                          <div className="flex items-center gap-2 mb-1">
                            <span className="px-1.5 py-0.5 bg-canvas border border-border rounded font-mono text-[10px] font-bold text-ink shrink-0">
                              {row.ticket_id}
                            </span>
                            <span className="font-bold text-ink leading-snug">
                              {row.subject || '(No subject)'}
                            </span>
                          </div>

                          <p className="text-xs text-ink/80 leading-relaxed">
                            {isExpanded || !hasLongBody
                              ? row.body
                              : `${row.body.slice(0, 115).trimEnd()}...`}
                          </p>

                          {hasLongBody && (
                            <button
                              type="button"
                              onClick={() => handleToggleExpand(row.ticket_id)}
                              className="mt-1.5 inline-flex items-center gap-1 font-mono text-[11px] font-bold text-ink underline decoration-2 underline-offset-2 cursor-pointer"
                            >
                              {isExpanded ? (
                                <>
                                  <span>Show less</span>
                                  <ChevronUp className="w-3 h-3" aria-hidden="true" />
                                </>
                              ) : (
                                <>
                                  <span>Read full message</span>
                                  <ChevronDown className="w-3 h-3" aria-hidden="true" />
                                </>
                              )}
                            </button>
                          )}
                        </td>

                        {/* Department Column */}
                        <td className="py-3.5 px-4 font-bold text-ink">
                          {row.department}
                        </td>

                        {/* Priority & SLA Column */}
                        <td className="py-3.5 px-4">
                          <div className="flex flex-col items-start gap-1.5">
                            <span
                              className={`inline-flex items-center px-2.5 py-0.5 border-[1.5px] border-border rounded text-xs font-bold text-ink ${prioStyle.bgClass}`}
                            >
                              {prioStyle.label}
                            </span>
                            <span className="inline-flex items-center gap-1 font-mono text-[11px] font-semibold text-ink/80">
                              <Clock className="w-3 h-3" aria-hidden="true" />
                              <span>{row.target_sla}</span>
                            </span>
                          </div>
                        </td>

                        {/* Confidence Column */}
                        <td className="py-3.5 px-4">
                          <div className="space-y-1 font-mono text-xs">
                            <div className="flex items-center gap-1.5">
                              <span
                                className={`w-2 h-2 rounded-full border border-border shrink-0 ${
                                  deptPasses ? 'bg-auto-routed' : 'bg-manual-review'
                                }`}
                                title={
                                  deptPasses
                                    ? 'Department clears threshold'
                                    : 'Department below threshold'
                                }
                              />
                              <span className="text-ink/70">Dept:</span>
                              <span className="font-bold text-ink">
                                {(row.dept_confidence * 100).toFixed(1)}%
                              </span>
                            </div>

                            <div className="flex items-center gap-1.5">
                              <span
                                className={`w-2 h-2 rounded-full border border-border shrink-0 ${
                                  prioPasses ? 'bg-auto-routed' : 'bg-manual-review'
                                }`}
                                title={
                                  prioPasses
                                    ? 'Priority clears threshold'
                                    : 'Priority below threshold'
                                }
                              />
                              <span className="text-ink/70">Prio:</span>
                              <span className="font-bold text-ink">
                                {(row.priority_confidence * 100).toFixed(1)}%
                              </span>
                            </div>
                          </div>
                        </td>

                        {/* Routing Status Column */}
                        <td className="py-3.5 px-4">
                          <span
                            className={`inline-flex items-center gap-1.5 px-2.5 py-1 border-[1.5px] border-border rounded-md text-xs font-bold text-ink ${routeStyle.bgClass}`}
                          >
                            {row.routingStatus === 'auto_routed' ? (
                              <CheckCircle2
                                className="w-3.5 h-3.5 shrink-0"
                                aria-hidden="true"
                              />
                            ) : (
                              <AlertTriangle
                                className="w-3.5 h-3.5 shrink-0"
                                aria-hidden="true"
                              />
                            )}
                            <span>{routeStyle.label}</span>
                          </span>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>

            {/* Pagination Controls when filtered rows > 25 */}
            {filteredTickets.length > PAGE_SIZE && (
              <div className="border-t-2 border-border bg-canvas px-5 py-3 flex flex-wrap items-center justify-between gap-3">
                <span className="font-mono text-xs font-semibold text-ink">
                  Showing {startIdx + 1}–
                  {Math.min(startIdx + PAGE_SIZE, filteredTickets.length)} of{' '}
                  {filteredTickets.length} · Page {safePage} of {totalPages}
                </span>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={safePage <= 1}
                    onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                    className="inline-flex items-center gap-1 px-3 py-1.5 bg-card border-[1.5px] border-border rounded-md font-mono text-xs font-bold text-ink brutal-press-sm cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
                  >
                    <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Prev</span>
                  </button>

                  <button
                    type="button"
                    disabled={safePage >= totalPages}
                    onClick={() =>
                      setCurrentPage((p) => Math.min(totalPages, p + 1))
                    }
                    className="inline-flex items-center gap-1 px-3 py-1.5 bg-card border-[1.5px] border-border rounded-md font-mono text-xs font-bold text-ink brutal-press-sm cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
                  >
                    <span>Next</span>
                    <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </section>
    </div>
  )
}
