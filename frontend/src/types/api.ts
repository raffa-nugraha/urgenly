export type AppRoute = 'tester' | 'batch' | 'benchmark'

export type RoutingStatus = 'auto_routed' | 'manual_review'

export type PriorityLevel = 'Critical' | 'High' | 'Medium' | 'Low'

export type SignalSource = 'department' | 'priority' | 'both'

export type ApiConnectionStatus = 'connecting' | 'online' | 'offline'

export interface HealthResponse {
  status: 'ok'
  model_ready: boolean
  embedding_model: string
  calibration_method: string
  department_classes: string[]
  priority_classes: string[]
  sla_mapping: Record<string, string>
  default_threshold: number
  max_batch_size: number
}

export interface QuickPresetTicket {
  id: string
  label: string
  description: string
  subject: string
  body: string
}

export interface BatchSampleTicket {
  subject: string
  body: string
}

export interface SamplesResponse {
  quick_presets: QuickPresetTicket[]
  batch_sample_tickets: BatchSampleTicket[]
}

export interface PredictRequest {
  subject: string
  body: string
  threshold: number
}

export interface ClassProbability {
  label: string
  probability: number
}

export interface SignalKeyword {
  term: string
  score: number
  source: SignalSource
  matched_in_text: boolean
}

export interface PredictResponse {
  department: string
  dept_confidence: number
  priority: string
  priority_confidence: number
  target_sla: string
  routing_status: RoutingStatus
  threshold_used: number
  department_probabilities: ClassProbability[]
  priority_probabilities: ClassProbability[]
  signal_keywords: SignalKeyword[]
  cleaned_text: string
  latency_ms: number
}

// ---------------------------------------------------------------------------
// Phase 6: Batch Queue & Automation Simulator Types
// ---------------------------------------------------------------------------
export interface BatchTicketInput {
  subject: string
  body: string
}

export interface BatchTicketResult {
  row_index: number
  ticket_id: string
  subject: string
  body: string
  department: string
  dept_confidence: number
  priority: string
  priority_confidence: number
  target_sla: string
  department_probabilities: ClassProbability[]
  priority_probabilities: ClassProbability[]
}

export interface BatchPredictResponse {
  total_tickets: number
  latency_ms: number
  default_threshold: number
  results: BatchTicketResult[]
}

export interface EvaluatedBatchTicket extends BatchTicketResult {
  routingStatus: RoutingStatus
  minConfidence: number
  priorityRank: number
}

// ---------------------------------------------------------------------------
// Phase 6: Model Benchmark & Error Analysis Types
// ---------------------------------------------------------------------------
export interface PerClassMetrics {
  precision: number
  recall: number
  f1: number
  support: number
}

export interface BenchmarkModelMetrics {
  name: string
  description: string
  macro_f1_department: number
  macro_f1_priority: number
  macro_f1_overall: number
  critical_recall: number
  department_accuracy: number
  priority_accuracy: number
  avg_latency_ms: number
  p50_latency_ms: number
  p95_latency_ms: number
  per_class_department: Record<string, PerClassMetrics>
  per_class_priority: Record<string, PerClassMetrics>
}

export interface CalibrationScorePair {
  log_loss: number
  brier_score: number
}

export interface CalibrationOofEntry {
  val_oof_log_loss: number
  val_oof_brier_score: number
}

export interface TargetCalibrationReport {
  target: string
  chosen_method: string
  selection_criterion: string
  val_before_calibration: CalibrationScorePair
  val_oof_comparison: {
    sigmoid: CalibrationOofEntry
    isotonic: CalibrationOofEntry
  }
  val_after_final_calibration: CalibrationScorePair
  test_before_calibration: CalibrationScorePair
  test_after_calibration: CalibrationScorePair
}

export interface ConfusionMatrixData {
  labels: string[]
  matrix: number[][]
}

export interface ThresholdTradeoffPoint {
  threshold: number
  automation_rate: number
  manual_review_rate: number
  auto_routed_count: number
  manual_review_count: number
  dept_accuracy_on_auto: number | null
  priority_accuracy_on_auto: number | null
  combined_accuracy_on_auto: number | null
  joint_exact_match_on_auto: number | null
}

export interface ErrorSpotlightItem {
  ticket_id: string
  error_type: string
  subject: string
  body_snippet: string
  true_department: string
  predicted_department: string
  dept_confidence: number
  true_priority: string
  predicted_priority: string
  priority_confidence: number
  routing_at_default_gate: RoutingStatus
  analysis: string
}

export interface BenchmarkResponse {
  generated_at_utc: string
  evaluation_split: string
  test_set_size: number
  default_confidence_threshold: number
  latency_measurement_protocol: string
  models: {
    baseline: BenchmarkModelMetrics
    main: BenchmarkModelMetrics
  }
  comparison?: {
    baseline: BenchmarkModelMetrics
    main: BenchmarkModelMetrics
  }
  calibration: {
    department: TargetCalibrationReport
    priority: TargetCalibrationReport
  }
  confusion_matrices: {
    department: ConfusionMatrixData
    priority: ConfusionMatrixData
  }
  threshold_tradeoff_definition: {
    confidence_gate_rule: string
    combined_accuracy_on_auto: string
    joint_exact_match_on_auto: string
  }
  threshold_tradeoff_curve: ThresholdTradeoffPoint[]
  threshold_curve?: ThresholdTradeoffPoint[]
  error_spotlight: ErrorSpotlightItem[]
}
