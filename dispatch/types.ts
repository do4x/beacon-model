export interface Staff {
  id: string;
  department: string;
  skills: string[];
  /** Only "liber" staff can be assigned. The dispatcher sets "ocupat" on assignment. */
  status: string;
  active_task_ids: string[];
  last_gps: { x: number; y: number; at?: string } | null;
  stats: { tasks_done: number; tasks_received: number };
  /** Every other field of the staff model (name, shift, zones...) is kept as is. */
  [key: string]: unknown;
}

export interface ReportInput {
  id?: string;
  type: string;
  description: string;
  x: number;
  y: number;
  severity: number;
  staff_required?: number;
  has_concurrency?: boolean;
  /** Override what the requirements config says for this type. */
  required_skills?: string[];
  /** An empty list means any department. */
  required_departments?: string[];
}

export interface Report {
  id: string;
  type: string;
  description: string;
  x: number;
  y: number;
  severity: number;
  staff_required: number;
  required_skills: string[];
  required_departments: string[];
  created_at: string;
  status: "queued" | "assigned" | "done";
  assigned_staff_ids: string[];
  staff_still_needed: number;
  /** The key is absent when the report competes with no other report. */
  has_concurrency?: true;
  /** The tag came with the input, so dispatch passes never remove it. */
  concurrency_from_input?: true;
}

export interface State {
  staff: Staff[];
  reports: Report[];
}

export interface Requirement {
  skills: string[];
  /** An empty list means any department. */
  departments: string[];
  /** Stricter needs, used when the description contains one of the keywords. */
  escalations?: { keywords: string[]; skills?: string[]; departments?: string[] }[];
}

export type Requirements = Record<string, Requirement>;

/** Skills assumed for staff whose entry has no skills key. */
export type DepartmentSkills = Record<string, string[]>;

export interface Assignment {
  report_id: string;
  staff_id: string;
  distance: number;
}
