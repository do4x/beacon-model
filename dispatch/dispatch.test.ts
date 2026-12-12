import assert from "node:assert/strict";
import { execFile, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { promisify } from "node:util";
import { addReport, completeReport, dispatch, getQueue, upsertStaff } from "./dispatch.ts";
import type { ReportInput, Staff, State } from "./types.ts";
import { parseDepartmentSkills, parseReport, parseRequirements, parseStaff } from "./validate.ts";

const NOW = new Date("2026-07-18T22:30:00+03:00");
const dir = import.meta.dirname;
const readExample = (path: string) => JSON.parse(readFileSync(join(dir, path), "utf8"));
const requirements = parseRequirements(readExample("config/requirements.json"));
const roxana: Staff = parseStaff({
  id: "stf-006",
  name: "Roxana Cojocaru",
  department: "securitate",
  skills: ["stingator", "gestionare_multimi", "comunicare_radio", "prim_ajutor"],
  status: "liber",
  active_task_ids: [],
  last_gps: { x: 2524, y: 1557, at: "2026-07-18T22:25:00+03:00" },
  stats: { tasks_done: 0, tasks_received: 0 },
}, {});

/** A free first-aider standing at (x, 0). */
const person = (id: string, x: number, extra: Partial<Staff> = {}): Staff => ({
  ...structuredClone(roxana),
  id,
  last_gps: { x, y: 0, at: NOW.toISOString() },
  ...extra,
});
const report = (extra: Partial<ReportInput> = {}): ReportInput => ({
  type: "medical", description: "Persoană leșinată", x: 0, y: 0, severity: 2, ...extra,
});
const setup = (staff: Staff[], ...inputs: ReportInput[]): State => {
  const state: State = { staff, reports: [] };
  for (const input of inputs) addReport(state, input, requirements, NOW);
  return state;
};
const assigned = (state: State) => state.reports.map((r) => r.assigned_staff_ids);

test("assigns the nearest staff and updates both sides", () => {
  const state = setup([person("far", 50), person("near", -5), person("mid", 20)], report({ staff_required: 2 }));
  const result = dispatch(state);
  assert.deepEqual(result.map((a) => [a.staff_id, a.distance]), [["near", 5], ["mid", 20]]);
  assert.equal(state.reports[0]!.status, "assigned");
  const near = state.staff[1]!;
  assert.deepEqual([near.status, near.active_task_ids, near.stats.tasks_received], ["ocupat", ["rep-001"], 1]);
});

test("skips staff who are unqualified, unavailable, busy or without a position", () => {
  const state = setup(
    [
      person("no-skill", 1, { skills: ["stingator"] }),
      person("on-break", 1, { status: "pauza" }),
      person("has-task", 1, { active_task_ids: ["other"] }),
      person("offline", 1, { status: "offline" }),
      person("no-gps", 1, { last_gps: null }),
    ],
    report(),
  );
  assert.deepEqual(dispatch(state), []);
  assert.equal(getQueue(state)[0]!.staff_still_needed, 1);
});

test("first aid takes any department, fractures and bleeding need medical", () => {
  const cases: [string, string][] = [
    ["Persoană leșinată lângă scenă", "guard"],
    ["Circulație întreruptă, persoană amețită", "guard"],
    ["Și-a rupt brațul", "medic"],
    ["Fractură la mână", "medic"],
    ["SÂNGEREAZĂ puternic", "medic"],
  ];
  for (const [description, expected] of cases) {
    const state = setup([person("guard", 1), person("medic", 90, { department: "medical" })], report({ description }));
    dispatch(state);
    assert.deepEqual(assigned(state), [[expected]], description);
  }
});

test("needs given in the report override the config", () => {
  const state = setup(
    [person("guard", 1), person("tech", 9, { department: "tehnic", skills: ["electric"] })],
    report({ type: "new-type", required_skills: ["electric"], required_departments: ["tehnic"] }),
  );
  dispatch(state);
  assert.deepEqual(assigned(state), [["tech"]]);
  assert.throws(() => addReport(state, report({ type: "new-type" }), requirements, NOW), /unknown report type/);
});

test("a partly staffed report waits with a counter until staff are freed", () => {
  const state = setup([person("a", 1), person("b", 2)], report({ severity: 3 }), report({ staff_required: 2 }));
  dispatch(state);
  assert.deepEqual(assigned(state), [["a"], ["b"]]);
  assert.deepEqual(getQueue(state).map((r) => [r.id, r.staff_still_needed]), [["rep-002", 1]]);

  completeReport(state, "rep-001");
  dispatch(state);
  assert.deepEqual(assigned(state)[1], ["b", "a"]);
  assert.deepEqual(getQueue(state), []);
  assert.deepEqual(state.staff[0]!.stats, { tasks_done: 1, tasks_received: 2 });
  assert.throws(() => completeReport(state, "rep-001"), /already done/);
});

test("competing reports are tagged and the most severe wins", () => {
  const state = setup([person("a", 1)], report({ severity: 1 }), report({ severity: 3 }), report({ description: "fractura" }));
  dispatch(state);
  assert.deepEqual(assigned(state), [[], ["a"], []]);
  assert.deepEqual(state.reports.map((r) => "has_concurrency" in r), [true, true, false]);

  completeReport(state, "rep-002");
  dispatch(state);
  assert.deepEqual(assigned(state)[0], ["a"]);
  assert.equal("has_concurrency" in state.reports[0]!, false);
});

test("a tag from the input goes first and is kept", () => {
  const state = setup([person("a", 1)], report({ severity: 3 }), report({ severity: 1, has_concurrency: true }));
  dispatch(state);
  assert.deepEqual(assigned(state), [[], ["a"]]);
  assert.equal(state.reports[1]!.has_concurrency, true);
  assert.equal("has_concurrency" in setup([], report({ has_concurrency: false })).reports[0]!, false);
});

test("equal reports are served oldest first", () => {
  const state = setup([person("a", 1)], report());
  addReport(state, report(), requirements, new Date(NOW.getTime() - 60_000));
  dispatch(state);
  assert.deepEqual(assigned(state), [[], ["a"]]);
});

test("updating staff adds new people and does not free busy ones", () => {
  const state = setup([person("a", 1)], report());
  dispatch(state);
  upsertStaff(state, [person("a", 70, { skills: ["nou"] }), person("b", 1)]);
  const [a, b] = state.staff;
  assert.deepEqual([a!.status, a!.active_task_ids, a!.skills, a!.last_gps!.x], ["ocupat", ["rep-001"], ["nou"], 70]);
  assert.equal(b!.status, "liber");

  upsertStaff(state, [person("a", 1, { status: "offline" })]);
  completeReport(state, "rep-001");
  assert.equal(state.staff[0]!.status, "offline");
});

test("short staff entries get their department's skills and a position", () => {
  const defaults = parseDepartmentSkills(readExample("config/department-skills.json"));
  const short = { id: "s", department: "medical", status: "liber", x: 3, y: 4 };
  const s = parseStaff(short, defaults);
  assert.deepEqual([s.skills, s.last_gps, s.active_task_ids], [["prim_ajutor"], { x: 3, y: 4 }, []]);
  assert.deepEqual(parseStaff({ ...short, skills: [] }, defaults).skills, []);
  assert.deepEqual(parseStaff({ ...short, department: "curatenie" }, defaults).skills, []);
  assert.throws(() => parseStaff({ ...short, x: undefined }, defaults), /position/);
});

test("invalid input is rejected", () => {
  for (const bad of [{ x: "1" }, { severity: null }, { staff_required: 0 }, { staff_required: 1.5 }, { has_concurrency: "da" }]) {
    assert.throws(() => parseReport({ ...report(), ...bad }), /^Error: report:/);
  }
  assert.throws(() => parseStaff({ ...roxana, skills: "prim_ajutor" }, {}), /skills/);
});

test("cli: simultaneous processes never assign a person twice, and bad batches save nothing", async (t) => {
  const temp = mkdtempSync(join(tmpdir(), "dispatch-"));
  t.after(() => rmSync(temp, { recursive: true, force: true }));
  const file = (name: string, data: unknown) => {
    writeFileSync(join(temp, name), JSON.stringify(data));
    return join(temp, name);
  };
  const statePath = join(temp, "state.json");
  const args = (...command: string[]) => [join(dir, "cli.ts"), ...command, "--state", statePath];
  const load = (): State => JSON.parse(readFileSync(statePath, "utf8"));

  const run = promisify(execFile);
  await run(process.execPath, args("staff", file("staff.json", [1, 2, 3, 4, 5].map((n) => person(`s${n}`, n)))));
  const one = file("report.json", report());
  await Promise.all(Array.from({ length: 12 }, () => run(process.execPath, args("report", one))));

  const state = load();
  assert.equal(new Set(state.reports.map((r) => r.id)).size, 12);
  assert.deepEqual(assigned(state).flat().sort(), ["s1", "s2", "s3", "s4", "s5"]);
  assert.equal(getQueue(state).length, 7);

  const bad = spawnSync(process.execPath, args("report", file("bad.json", [report(), report({ type: "nope" })])), { encoding: "utf8" });
  assert.equal(bad.status, 1);
  assert.match(bad.stderr, /unknown report type "nope"/);
  assert.equal(load().reports.length, 12);
});
