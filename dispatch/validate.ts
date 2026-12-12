import type { DepartmentSkills, ReportInput, Requirements, Staff } from "./types.ts";

type Json = Record<string, unknown>;

function check(ok: boolean, message: string): asserts ok {
  if (!ok) throw new Error(message);
}

const isObject = (v: unknown): v is Json => typeof v === "object" && v !== null && !Array.isArray(v);
const isText = (v: unknown): v is string => typeof v === "string" && v.trim() !== "";
const isTextList = (v: unknown): v is string[] => Array.isArray(v) && v.every(isText);
const isCount = (v: unknown) => Number.isInteger(v) && (v as number) >= 0;

export function parseReport(v: unknown): ReportInput {
  check(isObject(v), "report: must be an object");
  check(isText(v.type), "report: type must be a non-empty string");
  check(typeof v.description === "string", "report: description must be a string");
  for (const key of ["x", "y", "severity"]) {
    check(Number.isFinite(v[key]), `report: ${key} must be a number`);
  }
  check(v.id === undefined || isText(v.id), "report: id must be a non-empty string");
  check(
    v.staff_required === undefined || (isCount(v.staff_required) && v.staff_required !== 0),
    "report: staff_required must be a whole number of at least 1",
  );
  check(
    v.has_concurrency === undefined || typeof v.has_concurrency === "boolean",
    "report: has_concurrency must be true or false",
  );
  for (const key of ["required_skills", "required_departments"]) {
    check(v[key] === undefined || isTextList(v[key]), `report: ${key} must be a list of strings`);
  }
  return v as unknown as ReportInput;
}

/**
 * Accepts the full staff model and the short one, with x and y in place of last_gps.
 * Missing skills come from the department; missing tasks and stats start empty.
 */
export function parseStaff(v: unknown, departmentSkills: DepartmentSkills): Staff {
  check(isObject(v) && isText(v.id), "staff: id must be a non-empty string");
  const at = `staff ${v.id}`;
  check(isText(v.department), `${at}: department must be a non-empty string`);
  check(isText(v.status), `${at}: status must be a non-empty string`);

  const { x, y, ...rest } = v;
  const defaults = Object.hasOwn(departmentSkills, v.department) ? departmentSkills[v.department]! : [];
  const person: Json = {
    ...rest,
    skills: v.skills ?? [...defaults],
    active_task_ids: v.active_task_ids ?? [],
    last_gps: v.last_gps === undefined ? { x, y } : v.last_gps,
    stats: v.stats ?? { tasks_done: 0, tasks_received: 0 },
  };
  const { skills, active_task_ids, last_gps, stats } = person;
  check(isTextList(skills), `${at}: skills must be a list of strings`);
  check(isTextList(active_task_ids), `${at}: active_task_ids must be a list of strings`);
  check(
    last_gps === null || (isObject(last_gps) && Number.isFinite(last_gps.x) && Number.isFinite(last_gps.y)),
    `${at}: needs a position, either numeric x and y or last_gps`,
  );
  check(
    isObject(stats) && isCount(stats.tasks_done) && isCount(stats.tasks_received),
    `${at}: stats needs tasks_done and tasks_received`,
  );
  return person as unknown as Staff;
}

export function parseDepartmentSkills(v: unknown): DepartmentSkills {
  check(isObject(v), "department skills: must be an object keyed by department");
  for (const [department, skills] of Object.entries(v)) {
    check(isTextList(skills), `department skills ${department}: must be a list of strings`);
  }
  return v as DepartmentSkills;
}

export function parseRequirements(v: unknown): Requirements {
  check(isObject(v), "requirements: must be an object keyed by report type");
  for (const [type, r] of Object.entries(v)) {
    const at = `requirements ${type}`;
    check(isObject(r) && isTextList(r.skills) && isTextList(r.departments), `${at}: needs skills and departments lists`);
    check(r.escalations === undefined || Array.isArray(r.escalations), `${at}: escalations must be a list`);
    for (const e of (r.escalations ?? []) as unknown[]) {
      check(isObject(e) && isTextList(e.keywords), `${at}: each escalation needs a keywords list`);
      check(e.skills === undefined || isTextList(e.skills), `${at}: escalation skills must be a list of strings`);
      check(e.departments === undefined || isTextList(e.departments), `${at}: escalation departments must be a list of strings`);
    }
  }
  return v as unknown as Requirements;
}
