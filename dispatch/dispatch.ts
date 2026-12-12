import type { Assignment, Report, ReportInput, Requirements, Staff, State } from "./types.ts";

// These functions update the given state in place. store.ts saves it only if none of them throws.

/** Lowercase and without diacritics, so "Sângerează" matches the keyword "sange". */
const normalize = (text: string) => text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();

/** True if a word in the text starts with the keyword. */
function mentions(text: string, keyword: string): boolean {
  const words = (s: string) => " " + normalize(s).split(/[^\p{L}\p{N}]+/u).filter(Boolean).join(" ");
  return words(text).includes(words(keyword));
}

function resolveNeeds(input: ReportInput, requirements: Requirements) {
  const base = Object.hasOwn(requirements, input.type) ? requirements[input.type] : undefined;
  if (!base && !(input.required_skills && input.required_departments)) {
    throw new Error(
      `unknown report type "${input.type}": add it to the requirements config, ` +
        "or give required_skills and required_departments in the report",
    );
  }
  const escalation = base?.escalations?.find((e) => e.keywords.some((k) => mentions(input.description, k)));
  return {
    required_skills: input.required_skills ?? escalation?.skills ?? base!.skills,
    required_departments: input.required_departments ?? escalation?.departments ?? base!.departments,
  };
}

function nextId(reports: Report[]): string {
  const numbers = reports.map((r) => Number(/^rep-(\d+)$/.exec(r.id)?.[1] ?? 0));
  return `rep-${String(Math.max(0, ...numbers) + 1).padStart(3, "0")}`;
}

export function addReport(state: State, input: ReportInput, requirements: Requirements, now: Date): Report {
  if (state.reports.some((r) => r.id === input.id)) throw new Error(`report ${input.id} already exists`);
  const needed = input.staff_required ?? 1;
  const report: Report = {
    id: input.id ?? nextId(state.reports),
    type: input.type,
    description: input.description,
    x: input.x,
    y: input.y,
    severity: input.severity,
    staff_required: needed,
    ...resolveNeeds(input, requirements),
    created_at: now.toISOString(),
    status: "queued",
    assigned_staff_ids: [],
    staff_still_needed: needed,
    ...(input.has_concurrency && { has_concurrency: true, concurrency_from_input: true }),
  };
  state.reports.push(report);
  return report;
}

/**
 * Add staff, or update those whose id exists. Someone on a report stays on it, but a
 * status such as "offline" is kept, so they get no new report after this one.
 */
export function upsertStaff(state: State, incoming: Staff[]): void {
  for (const person of incoming) {
    const index = state.staff.findIndex((s) => s.id === person.id);
    if (index === -1) {
      state.staff.push(person);
      continue;
    }
    const { active_task_ids, stats } = state.staff[index]!;
    const status = active_task_ids.length > 0 && person.status === "liber" ? "ocupat" : person.status;
    state.staff[index] = { ...person, active_task_ids, stats, status };
  }
}

/** Right department and all the required skills, whether or not they are free. */
export function isQualified(person: Staff, report: Report): boolean {
  return (
    (report.required_departments.length === 0 || report.required_departments.includes(person.department)) &&
    report.required_skills.every((skill) => person.skills.includes(skill))
  );
}

const isAvailable = (person: Staff) =>
  person.status === "liber" && person.active_task_ids.length === 0 && person.last_gps !== null;

const distance = (person: Staff, report: Report) =>
  Math.hypot(person.last_gps!.x - report.x, person.last_gps!.y - report.y);

/**
 * Tag reports that share a candidate. Such reports are always tagged together, so
 * between them severity decides, unless one arrived with the tag: that one goes first.
 */
function tagConcurrency(waiting: Report[], free: Staff[]): void {
  const contested = new Set<Report>();
  for (const person of free) {
    const wantedBy = waiting.filter((r) => isQualified(person, r));
    if (wantedBy.length > 1) wantedBy.forEach((r) => contested.add(r));
  }
  for (const report of waiting) {
    if (contested.has(report) || report.concurrency_from_input) report.has_concurrency = true;
    else delete report.has_concurrency;
  }
}

const tagRank = (r: Report) => (r.concurrency_from_input ? 2 : r.has_concurrency ? 1 : 0);

const byPriority = (a: Report, b: Report) =>
  tagRank(b) - tagRank(a) ||
  b.severity - a.severity ||
  Date.parse(a.created_at) - Date.parse(b.created_at);

/** Reports still waiting for staff, the next one to be served first. */
export const getQueue = (state: State): Report[] =>
  state.reports.filter((r) => r.status === "queued").sort(byPriority);

/** Give free staff to the waiting reports. Reports left short stay queued. */
export function dispatch(state: State): Assignment[] {
  const free = new Set(state.staff.filter(isAvailable));
  tagConcurrency(getQueue(state), [...free]);

  const assignments: Assignment[] = [];
  for (const report of getQueue(state)) {
    const nearest = [...free]
      .filter((s) => isQualified(s, report))
      .sort((a, b) => distance(a, report) - distance(b, report))
      .slice(0, report.staff_still_needed);

    for (const person of nearest) {
      free.delete(person);
      person.status = "ocupat";
      person.active_task_ids.push(report.id);
      person.stats.tasks_received++;
      report.assigned_staff_ids.push(person.id);
      report.staff_still_needed--;
      assignments.push({
        report_id: report.id,
        staff_id: person.id,
        distance: Math.round(distance(person, report) * 10) / 10,
      });
    }
    if (report.staff_still_needed === 0) report.status = "assigned";
  }
  return assignments;
}

/** Close a report and free everyone who was on it. */
export function completeReport(state: State, id: string): void {
  const report = state.reports.find((r) => r.id === id);
  if (!report) throw new Error(`report ${id} not found`);
  if (report.status === "done") throw new Error(`report ${id} is already done`);
  report.status = "done";
  report.staff_still_needed = 0;
  for (const person of state.staff.filter((s) => report.assigned_staff_ids.includes(s.id))) {
    person.active_task_ids = person.active_task_ids.filter((taskId) => taskId !== id);
    person.stats.tasks_done++;
    if (person.status === "ocupat" && person.active_task_ids.length === 0) person.status = "liber";
  }
}
