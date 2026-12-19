import type {
  BatchPredictResponse,
  BatchTicketInput,
  BenchmarkResponse,
  HealthResponse,
  PredictRequest,
  PredictResponse,
  SamplesResponse,
} from '../types/api'

const rawBaseUrl = import.meta.env.VITE_API_BASE_URL as string | undefined
export const API_BASE_URL = (rawBaseUrl?.trim() || 'http://127.0.0.1:8000').replace(
  /\/+$/,
  '',
)

export class ApiError extends Error {
  status?: number

  constructor(message: string, status?: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function extractErrorDetail(response: Response): Promise<string> {
  try {
    const data: unknown = await response.json()
    if (data && typeof data === 'object' && 'detail' in data) {
      const detail = (data as { detail: unknown }).detail
      if (typeof detail === 'string' && detail.trim()) {
        return detail
      }
      if (Array.isArray(detail) && detail.length > 0) {
        const first = detail[0] as { msg?: unknown }
        if (first && typeof first.msg === 'string' && first.msg.trim()) {
          // Strip Pydantic's "Value error, " prefix for cleaner user-facing copy
          return first.msg.replace(/^Value error,\s*/i, '')
        }
      }
    }
  } catch {
    // Response was not JSON; fall back to HTTP status text
  }
  return `Request failed with HTTP ${response.status} (${response.statusText || 'Error'}).`
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path}`
  const isFormData = init?.body instanceof FormData
  let response: Response

  try {
    response = await fetch(url, {
      ...init,
      headers: {
        Accept: 'application/json',
        ...(!isFormData && init?.body ? { 'Content-Type': 'application/json' } : {}),
        ...init?.headers,
      },
    })
  } catch {
    throw new ApiError(
      `Cannot connect to Urgenly API (${API_BASE_URL}). Please verify that the FastAPI server is running.`,
    )
  }

  if (!response.ok) {
    const message = await extractErrorDetail(response)
    throw new ApiError(message, response.status)
  }

  return (await response.json()) as T
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health')
}

export function fetchSamples(): Promise<SamplesResponse> {
  return requestJson<SamplesResponse>('/api/samples')
}

export function predictTicket(payload: PredictRequest): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/api/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function predictBatchFile(file: File): Promise<BatchPredictResponse> {
  const formData = new FormData()
  formData.append('file', file)
  return requestJson<BatchPredictResponse>('/api/predict-batch', {
    method: 'POST',
    body: formData,
  })
}

export function predictBatchJson(
  tickets: BatchTicketInput[],
): Promise<BatchPredictResponse> {
  return requestJson<BatchPredictResponse>('/api/predict-batch', {
    method: 'POST',
    body: JSON.stringify({ tickets }),
  })
}

export function fetchBenchmark(): Promise<BenchmarkResponse> {
  return requestJson<BenchmarkResponse>('/api/benchmark')
}
