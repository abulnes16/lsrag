import { toErrorMessage } from "@/services/api";

export type Timed<T> =
  | { ok: true; value: T; ms: number }
  | { ok: false; error: string; ms: number };

export async function timed<T>(work: () => Promise<T>): Promise<Timed<T>> {
  const start = performance.now();
  try {
    const value = await work();
    return { ok: true, value, ms: performance.now() - start };
  } catch (error) {
    return { ok: false, error: toErrorMessage(error), ms: performance.now() - start };
  }
}
