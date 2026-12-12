import { closeSync, existsSync, mkdirSync, openSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import type { State } from "./types.ts";

const LOCK_TIMEOUT_MS = 10_000;

export function readJson(path: string): unknown {
  const text = readFileSync(path, "utf8").replace(/^\uFEFF/, "");
  try {
    return JSON.parse(text);
  } catch (error) {
    throw new Error(`${path} is not valid JSON: ${(error as Error).message}`);
  }
}

export function loadState(path: string): State {
  return existsSync(path) ? (readJson(path) as State) : { staff: [], reports: [] };
}

function acquireLock(path: string): void {
  const deadline = Date.now() + LOCK_TIMEOUT_MS;
  while (true) {
    try {
      closeSync(openSync(path, "wx"));
      return;
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      // Windows reports EPERM while another process is deleting the lock.
      if (code !== "EEXIST" && code !== "EPERM") throw error;
      if (Date.now() > deadline) {
        throw new Error(`could not lock the state (${code}). If no other command is running, delete ${path}`);
      }
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 20);
    }
  }
}

/** Load, change and save the state while no other process can. Nothing is saved if `change` throws. */
export function updateState<T>(path: string, change: (state: State) => T): T {
  mkdirSync(dirname(path), { recursive: true });
  const lock = `${path}.lock`;
  acquireLock(lock);
  try {
    const state = loadState(path);
    const result = change(state);
    writeFileSync(`${path}.tmp`, JSON.stringify(state, null, 2) + "\n");
    renameSync(`${path}.tmp`, path);
    return result;
  } finally {
    rmSync(lock, { force: true });
  }
}
