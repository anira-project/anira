import type { PlanQueryBackend } from './PlanReport'

// The web's spelling of anira.hpp's `anira::ext`: the two kinds a job's options carry, which the
// submit consumes itself. A model entry's and a context's kinds (`ext::Entry`,
// `ext::ProviderOptions`) come with their JSON files on the web.

/**
 * The "job_variant" kind, on a job's options (`JobOptionsHandle.ext`; `anira_ext_job_variant`),
 * the web's `anira::ext::JobVariant`: the variant the job runs on, whatever the handler's
 * selection names. The submit resolves the job's plan as `InferenceHandler.setVariant` resolves the
 * selection's: the plan of the variant on the backend selected at the submit (on the one a
 * `JobBackend` beside it names instead), and the selection does not move. A variant without a plan
 * there refuses the submit with `ANIRA_ERROR_NOT_FOUND`, and no Ticket is made.
 */
export class JobVariant {
  /** The variant's index in the inference stage's list (`PlanInfo.variant`). */
  readonly variant: number

  constructor({ variant = 0 }: { variant?: number } = {}) {
    this.variant = variant
  }
}

/**
 * The "job_backend" kind, on a job's options (`JobOptionsHandle.ext`; `anira_ext_job_backend`),
 * the web's `anira::ext::JobBackend`: the backend the job runs on, whatever the handler's selection
 * names, as `InferenceHandler.setBackend` takes it
 * (`new ext.JobBackend({ backend: { engine: anira_engine.ANIRA_ENGINE_ONNXRUNTIME } })`). The
 * submit resolves the job's plan as `setBackend` resolves the selection's: the first plan of the
 * variant selected at the submit (of the one a `JobVariant` beside it names instead) with every
 * property the backend names, and the selection does not move. A backend without a plan for that
 * variant refuses the submit with `ANIRA_ERROR_NOT_FOUND`, and no Ticket is made.
 */
export class JobBackend {
  /** The engine and the provider, each exact or left out, as `PlanReport.find` reads them. */
  readonly backend: PlanQueryBackend

  constructor({ backend = {} }: { backend?: PlanQueryBackend } = {}) {
    this.backend = { ...backend }
  }
}
