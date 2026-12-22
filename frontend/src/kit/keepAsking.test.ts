import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { keepAsking, RETRIES } from "./keepAsking";

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

describe("asking the engine", () => {
  it("asks again after a failure, and gets over it", async () => {
    const ask = vi.fn().mockRejectedValueOnce(new Error("no")).mockResolvedValue("picture");
    const got = vi.fn();
    const failed = vi.fn();
    keepAsking(ask, got, failed, 150);
    await vi.advanceTimersByTimeAsync(150);
    expect([failed.mock.calls.length, got.mock.calls.length]).toEqual([1, 0]);
    await vi.advanceTimersByTimeAsync(RETRIES[0]);
    expect(got).toHaveBeenCalledWith("picture");
    await vi.advanceTimersByTimeAsync(60000);
    expect(ask).toHaveBeenCalledTimes(2); // answered: it stops
  });
  it("gives up in the end: a target that is not there is not asked for for ever", async () => {
    const ask = vi.fn().mockRejectedValue(new Error("none"));
    keepAsking(ask, vi.fn(), vi.fn());
    await vi.advanceTimersByTimeAsync(600000);
    expect(ask).toHaveBeenCalledTimes(1 + RETRIES.length);
  });
  it("says nothing once stopped, not even what was already on its way", async () => {
    let answer = (_: string) => {};
    const got = vi.fn();
    const stop = keepAsking(() => new Promise<string>((r) => (answer = r)), got, vi.fn());
    await vi.advanceTimersByTimeAsync(0);
    stop();
    answer("late");
    await vi.advanceTimersByTimeAsync(0);
    expect(got).not.toHaveBeenCalled();
  });
});
