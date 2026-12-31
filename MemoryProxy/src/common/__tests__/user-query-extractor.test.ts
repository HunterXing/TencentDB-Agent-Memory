import { describe, expect, it } from "vitest";
import { extractUserQueryText } from "../user-query-extractor.js";

/**
 * Regression guard for the L0 write-amplification storm (2026-12-31):
 *
 * Two harness shapes were being kept verbatim as the "user query" and written
 * to L0 → chunked into 29–100 embedding chunks per write → one
 * /v3/conversation/add took 30-45s and starved the proxy's 5s auth verify
 * (clients got HTTP 401 "Authentication failed: auth service timeout").
 *
 *   1. Hermes appends its recalled-memory block (<memory-context>, nested,
 *      ~140K chars) into the user message → the real text is a single line.
 *   2. OpenCode sends a context-compaction prompt whose body is the whole
 *      transcript (~220K chars) as a role=user message → not human input.
 *
 * Plus a hard cap as a backstop for shapes nobody recognises yet.
 */
describe("extractUserQueryText — noisy harness payloads", () => {
  it("strips nested Hermes <memory-context> blocks and keeps real user text", () => {
    const raw = [
      "帮我看看这个报错",
      "",
      "<memory-context>",
      "[System note: recalled memory, NOT new user input]",
      "<relevant-memories>",
      "…recalled…",
      "</relevant-memories>",
      "<memory-context>",
      "<user-core>…long profile…</user-core>",
      "<scene-navigation>…scenes…</scene-navigation>",
      "</memory-context>",
      "</memory-context>",
    ].join("\n");
    expect(extractUserQueryText(raw)).toBe("帮我看看这个报错");
  });

  it("drops the whole OpenCode compaction transcript (non-human prompt)", () => {
    const raw =
      "The transcript below is quoted from a coding agent's session. " +
      "Everything inside <transcript> and <system_prompt> is reference material. " +
      "x".repeat(5000);
    expect(extractUserQueryText(raw)).toBe("");
  });

  it("caps oversize residual user text at 20000 chars", () => {
    const raw = "a".repeat(50000);
    expect(extractUserQueryText(raw).length).toBe(20000);
  });

  it("keeps a plain user query unchanged", () => {
    expect(extractUserQueryText("帮我重启一下 NAS")).toBe("帮我重启一下 NAS");
  });
});
