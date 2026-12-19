import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { LiveTesterPage } from './components/LiveTesterPage'
import { Navbar } from './components/Navbar'
import { fetchBenchmark, fetchHealth, fetchSamples } from './lib/api'
import { pathnameFromRoute, routeFromPathname } from './lib/constants'
import type {
  ApiConnectionStatus,
  AppRoute,
  BatchSampleTicket,
  BenchmarkResponse,
  HealthResponse,
  QuickPresetTicket,
} from './types/api'

const BatchQueuePage = lazy(() =>
  import('./components/BatchQueuePage').then((m) => ({
    default: m.BatchQueuePage,
  })),
)

const BenchmarkPage = lazy(() =>
  import('./components/BenchmarkPage').then((m) => ({
    default: m.BenchmarkPage,
  })),
)

export default function App() {
  const [activeRoute, setActiveRoute] = useState<AppRoute>(() =>
    routeFromPathname(window.location.pathname),
  )
  const [apiStatus, setApiStatus] = useState<ApiConnectionStatus>('connecting')
  const [health, setHealth] = useState<HealthResponse | null>(null)

  const [quickPresets, setQuickPresets] = useState<QuickPresetTicket[]>([])
  const [batchSampleTickets, setBatchSampleTickets] = useState<
    BatchSampleTicket[]
  >([])
  const [samplesLoading, setSamplesLoading] = useState(true)
  const [samplesError, setSamplesError] = useState<string | null>(null)

  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null)
  const [benchmarkLoading, setBenchmarkLoading] = useState(true)
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null)

  // Initial health, samples, and benchmark prefetch on mount (async continuations only)
  useEffect(() => {
    let cancelled = false

    fetchHealth()
      .then((data) => {
        if (!cancelled) {
          setHealth(data)
          setApiStatus(data.model_ready ? 'online' : 'offline')
        }
      })
      .catch(() => {
        if (!cancelled) {
          setApiStatus('offline')
        }
      })

    fetchSamples()
      .then((data) => {
        if (!cancelled) {
          setQuickPresets(data.quick_presets)
          setBatchSampleTickets(data.batch_sample_tickets)
          setSamplesError(null)
          setSamplesLoading(false)
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setSamplesError(
            err instanceof Error ? err.message : 'Unable to load sample data.',
          )
          setSamplesLoading(false)
        }
      })

    fetchBenchmark()
      .then((data) => {
        if (!cancelled) {
          setBenchmark(data)
          setBenchmarkError(null)
          setBenchmarkLoading(false)
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setBenchmarkError(
            err instanceof Error
              ? err.message
              : 'Unable to load benchmark evaluation metrics.',
          )
          setBenchmarkLoading(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [])

  const handleRetryBenchmark = useCallback(async () => {
    setBenchmarkLoading(true)
    setBenchmarkError(null)
    try {
      const data = await fetchBenchmark()
      setBenchmark(data)
    } catch (err) {
      setBenchmarkError(
        err instanceof Error
          ? err.message
          : 'Unable to load benchmark evaluation metrics.',
      )
    } finally {
      setBenchmarkLoading(false)
    }
  }, [])

  // Explicit user-triggered retry from Navbar or offline preset banner
  const handleRetryConnection = useCallback(async () => {
    setApiStatus('connecting')
    let isUp = false
    try {
      const data = await fetchHealth()
      setHealth(data)
      isUp = data.model_ready
      setApiStatus(isUp ? 'online' : 'offline')
    } catch {
      setApiStatus('offline')
    }

    if (isUp && (quickPresets.length === 0 || batchSampleTickets.length === 0)) {
      setSamplesLoading(true)
      setSamplesError(null)
      try {
        const data = await fetchSamples()
        setQuickPresets(data.quick_presets)
        setBatchSampleTickets(data.batch_sample_tickets)
      } catch (err) {
        setSamplesError(
          err instanceof Error ? err.message : 'Unable to load sample data.',
        )
      } finally {
        setSamplesLoading(false)
      }
    }

    if (isUp && !benchmark) {
      await handleRetryBenchmark()
    }
  }, [
    batchSampleTickets.length,
    benchmark,
    handleRetryBenchmark,
    quickPresets.length,
  ])

  // Sync browser back/forward navigation with active tab
  useEffect(() => {
    const handlePopState = () => {
      setActiveRoute(routeFromPathname(window.location.pathname))
    }
    window.addEventListener('popstate', handlePopState)
    return () => window.removeEventListener('popstate', handlePopState)
  }, [])

  const handleNavigate = useCallback((nextRoute: AppRoute) => {
    const targetPath = pathnameFromRoute(nextRoute)
    if (window.location.pathname !== targetPath) {
      window.history.pushState({ route: nextRoute }, '', targetPath)
    }
    setActiveRoute(nextRoute)
  }, [])

  return (
    <div className="min-h-screen bg-canvas text-ink font-sans flex flex-col">
      <Navbar
        activeRoute={activeRoute}
        onNavigate={handleNavigate}
        apiStatus={apiStatus}
        onRetryHealth={() => {
          void handleRetryConnection()
        }}
      />

      <main className="flex-1 w-full max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8">
        {activeRoute === 'tester' && (
          <LiveTesterPage
            quickPresets={quickPresets}
            samplesLoading={samplesLoading}
            samplesError={samplesError}
            onRetrySamples={() => {
              void handleRetryConnection()
            }}
          />
        )}

        {activeRoute === 'batch' && (
          <Suspense
            fallback={
              <div className="max-w-md mx-auto bg-card border-2 border-border rounded-lg p-6 shadow-[4px_4px_0px_#000000] text-center font-mono text-xs font-bold text-ink">
                Loading Batch Queue...
              </div>
            }
          >
            <BatchQueuePage
              batchSampleTickets={batchSampleTickets}
              departmentClasses={health?.department_classes ?? []}
              maxBatchSize={health?.max_batch_size ?? 500}
              samplesLoading={samplesLoading}
            />
          </Suspense>
        )}

        {activeRoute === 'benchmark' && (
          <Suspense
            fallback={
              <div className="max-w-md mx-auto bg-card border-2 border-border rounded-lg p-6 shadow-[4px_4px_0px_#000000] text-center font-mono text-xs font-bold text-ink">
                Loading Model Benchmark...
              </div>
            }
          >
            <BenchmarkPage
              benchmark={benchmark}
              loading={benchmarkLoading}
              error={benchmarkError}
              onRetry={() => {
                void handleRetryBenchmark()
              }}
            />
          </Suspense>
        )}
      </main>
    </div>
  )
}
