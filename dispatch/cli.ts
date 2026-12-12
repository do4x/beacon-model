import { join } from "node:path";
import { parseArgs } from "node:util";
import { addReport, completeReport, dispatch, getQueue, isQualified, upsertStaff } from "./dispatch.ts";
import { loadState, readJson, updateState } from "./store.ts";
import type { State } from "./types.ts";
import { parseDepartmentSkills, parseReport, parseRequirements, parseStaff } from "./validate.ts";

const USAGE = `Usage: node cli.ts <command> [options]

  staff <file>      add or update staff (one object or an array)
  report <file>     add reports (one object or an array)
  complete <id>     close a report and free its staff
  run               try the queue again
  queue             show the waiting reports

Every command except queue also assigns free staff to waiting reports.

  --state <file>    default: data/state.json
  --config <dir>    default: config`;

const toList = (v: unknown): unknown[] => (Array.isArray(v) ? v : [v]);

const describeQueue = (state: State) =>
  getQueue(state).map((r) => ({
    id: r.id,
    type: r.type,
    severity: r.severity,
    staff_still_needed: r.staff_still_needed,
    assigned_staff_ids: r.assigned_staff_ids,
    ...(r.has_concurrency && { has_concurrency: true }),
    // Waiting cannot fix this: too few people have the right skills and department.
    ...(state.staff.filter((s) => isQualified(s, r)).length < r.staff_required && {
      warning: "not enough qualified staff exist, even counting busy and unavailable staff",
    }),
  }));

function main(): void {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      state: { type: "string", default: join(import.meta.dirname, "data/state.json") },
      config: { type: "string", default: join(import.meta.dirname, "config") },
    },
  });
  const [command, target] = positionals;

  let change: (state: State) => void;
  if (command === "queue") {
    console.log(JSON.stringify({ queue: describeQueue(loadState(values.state)) }, null, 2));
    return;
  } else if (command === "run") {
    change = () => {};
  } else if (command === "staff" && target) {
    const departmentSkills = parseDepartmentSkills(readJson(join(values.config, "department-skills.json")));
    const staff = toList(readJson(target)).map((v) => parseStaff(v, departmentSkills));
    change = (state) => upsertStaff(state, staff);
  } else if (command === "report" && target) {
    const inputs = toList(readJson(target)).map(parseReport);
    const requirements = parseRequirements(readJson(join(values.config, "requirements.json")));
    change = (state) => inputs.forEach((input) => addReport(state, input, requirements, new Date()));
  } else if (command === "complete" && target) {
    change = (state) => completeReport(state, target);
  } else {
    throw new Error(USAGE);
  }

  const result = updateState(values.state, (state) => {
    change(state);
    return { assignments: dispatch(state), queue: describeQueue(state) };
  });
  console.log(JSON.stringify(result, null, 2));
}

try {
  main();
} catch (error) {
  console.error((error as Error).message);
  process.exitCode = 1;
}
