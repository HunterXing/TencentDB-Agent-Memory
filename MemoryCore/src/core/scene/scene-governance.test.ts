import { describe, expect, it } from "vitest";
import {
  chunkSceneContent,
  compactSceneContent,
  extractSceneHeadings,
  governScenes,
  pickSplitFilename,
  splitContentByBytes,
  splitSceneSections,
  validateCompactionChunk,
  SCENE_COMPACT_CHUNK_CHARS_DEFAULT,
} from "./scene-governance.js";
import { formatSceneBlock, parseSceneBlock } from "./scene-format.js";
import type { LLMRunner } from "../types.js";

function sceneBody(sections: number, sectionChars: number, tag = "fact"): string {
  let out = "";
  for (let i = 0; i < sections; i++) {
    out += `\n\n## 2026-12-${String(i + 1).padStart(2, "0")} 记录 ${i}\n\n`;
    out += `${tag}-${i} ` + "x".repeat(Math.max(0, sectionChars - 16));
  }
  return out.trim();
}

function makeRaw(content: string, summary = "test scene"): string {
  return formatSceneBlock(
    { created: "2026-01-01T00:00:00.000Z", updated: "2026-01-01T00:00:00.000Z", summary, heat: 1 },
    content,
  );
}

class MemIo {
  files = new Map<string, string>();
  async list() {
    return [...this.files.keys()];
  }
  async read(name: string) {
    return this.files.get(name) ?? null;
  }
  async write(name: string, raw: string) {
    this.files.set(name, raw);
  }
}

const shrinkingRunner: LLMRunner = {
  async run({ prompt }) {
    // Keep only the headings + a short marker, so the output shrinks a lot.
    const headings = extractSceneHeadings(prompt).join("\n");
    return `${headings}\n\n压缩后的事实。`;
  },
};

describe("scene-governance helpers", () => {
  it("splitSceneSections round-trips the original content", () => {
    const content = sceneBody(4, 300);
    const sections = splitSceneSections(content);
    expect(sections.length).toBeGreaterThan(1);
    expect(sections.join("")).toBe(content);
  });

  it("chunkSceneContent respects the chunk limit and round-trips", () => {
    const content = sceneBody(6, 200);
    const chunks = chunkSceneContent(content, 500);
    expect(chunks.length).toBeGreaterThan(1);
    for (const c of chunks) expect(c.length).toBeLessThanOrEqual(500);
    expect(chunks.join("")).toBe(content);
  });

  it("splitContentByBytes yields parts under the byte budget without losing content", () => {
    const content = sceneBody(8, 300);
    const parts = splitContentByBytes(content, 900);
    expect(parts.length).toBeGreaterThan(1);
    for (const p of parts) expect(Buffer.byteLength(p, "utf-8")).toBeLessThanOrEqual(900);
    // every heading survives in some part
    const allHeadings = extractSceneHeadings(content);
    const got = new Set(parts.flatMap((p) => extractSceneHeadings(p)));
    for (const h of allHeadings) expect(got.has(h)).toBe(true);
  });

  it("hard-splits a single oversized section at line boundaries", () => {
    const big = "## one\n\n" + Array.from({ length: 60 }, (_, i) => `line ${i} ` + "y".repeat(50)).join("\n");
    const parts = splitContentByBytes(big, 600);
    expect(parts.length).toBeGreaterThan(1);
    for (const p of parts) expect(Buffer.byteLength(p, "utf-8")).toBeLessThanOrEqual(600);
    expect(parts.join("")).toContain("line 59");
  });

  it("does not split surrogate pairs when hard-splitting by bytes", () => {
    const line = "😀".repeat(200); // 4 bytes each in UTF-8, 2 UTF-16 code units
    const parts = splitContentByBytes(`## x\n\n${line}`, 300);
    expect(parts.length).toBeGreaterThan(1);
    const joined = parts.join("");
    expect(joined.includes("\uFFFD")).toBe(false);
    expect(joined.replace(/\s/g, "")).toBe(`##x${line}`.replace(/\s/g, ""));
  });

  it("pickSplitFilename skips names already in use", () => {
    const used = new Set(["foo-02.md"]);
    expect(pickSplitFilename("foo", 2, used)).toBe("foo-03.md");
  });
});

describe("validateCompactionChunk", () => {
  const original = ("## 2026-12-01 a\n\n" + "事实 ".repeat(200) + "\n\n## 2026-12-02 b\n\n" + "事实 ".repeat(200)).trim();

  it("accepts a shrunken rewrite that keeps valid headings", () => {
    const ok = validateCompactionChunk(original, "## 2026-12-01 a\n\n摘要\n\n## 2026-12-02 b\n\n摘要");
    expect(ok.ok).toBe(true);
    expect(ok.text).toContain("## 2026-12-01 a");
  });

  it("rejects empty output", () => {
    expect(validateCompactionChunk(original, "   ").reason).toBe("empty");
  });

  it("rejects output that did not shrink", () => {
    expect(validateCompactionChunk(original, original).reason).toBe("not_shrunk");
  });

  it("rejects invented headings", () => {
    const bad = validateCompactionChunk(original, "## brand new heading\n\nshort");
    expect(bad.ok).toBe(false);
    expect(bad.reason).toBe("unknown_heading");
  });

  it("rejects a rewrite that dropped every heading", () => {
    const bad = validateCompactionChunk(original, "just some short text");
    expect(bad.ok).toBe(false);
    expect(bad.reason).toBe("headings_lost");
  });

  it("strips an outer code fence", () => {
    const ok = validateCompactionChunk(original, "```markdown\n## 2026-12-01 a\n\n摘要\n\n## 2026-12-02 b\n\n摘要\n```");
    expect(ok.ok).toBe(true);
    expect(ok.text.startsWith("## 2026-12-01 a")).toBe(true);
  });
});

describe("compactSceneContent", () => {
  it("rewrites chunks and shrinks the content", async () => {
    const content = sceneBody(3, 700);
    const res = await compactSceneContent({
      content,
      runner: shrinkingRunner,
      chunkChars: SCENE_COMPACT_CHUNK_CHARS_DEFAULT,
      deadline: Date.now() + 60_000,
    });
    expect(res.chunksRewritten).toBeGreaterThan(0);
    expect(res.charsAfter).toBeLessThan(res.charsBefore);
    expect(res.budgetExhausted).toBe(false);
    expect(res.content).toContain("压缩后的事实");
  });

  it("keeps the original text when the runner throws", async () => {
    const content = sceneBody(2, 700);
    const throwing: LLMRunner = {
      async run() {
        throw new Error("boom");
      },
    };
    const res = await compactSceneContent({ content, runner: throwing, deadline: Date.now() + 60_000 });
    expect(res.content).toBe(content);
    expect(res.chunksRewritten).toBe(0);
  });

  it("stops calling the runner after the deadline (budget exhausted)", async () => {
    const content = sceneBody(4, 800);
    let calls = 0;
    const counting: LLMRunner = {
      async run({ prompt }) {
        calls++;
        return `${extractSceneHeadings(prompt).join("\n")}\n\n短`;
      },
    };
    const res = await compactSceneContent({
      content,
      runner: counting,
      chunkChars: 1000,
      deadline: Date.now() - 1,
    });
    expect(calls).toBe(0);
    expect(res.budgetExhausted).toBe(true);
    expect(res.content).toBe(content);
  });
});

describe("governScenes", () => {
  it("compacts an oversized scene via the semantic runner", async () => {
    const io = new MemIo();
    const content = sceneBody(3, 800); // ~2.5KB
    const raw = makeRaw(content);
    io.files.set("big.md", raw);
    const max = 1200;
    const report = await governScenes(io, {
      maxSceneBytes: max,
      semanticRunner: shrinkingRunner,
      compactBudgetMs: 60_000,
    });
    expect(report.compacted).toHaveLength(1);
    expect(report.split).toHaveLength(0);
    const after = io.files.get("big.md")!;
    expect(Buffer.byteLength(after, "utf-8")).toBeLessThanOrEqual(max);
    expect(report.compacted[0]!.bytesAfter).toBeLessThan(report.compacted[0]!.bytesBefore);
    expect(parseSceneBlock(after, "big.md").content).toContain("压缩后的事实");
  });

  it("splits an oversized scene deterministically when there is no runner", async () => {
    const io = new MemIo();
    io.files.set("big.md", makeRaw(sceneBody(6, 600)));
    const max = 2600;
    const report = await governScenes(io, { maxSceneBytes: max, compactBudgetMs: 60_000 });
    expect(report.split).toHaveLength(1);
    expect(report.split[0]!.files.length).toBeGreaterThan(1);
    for (const f of report.split[0]!.files) {
      const raw = io.files.get(f)!;
      expect(raw).toBeTruthy();
      expect(Buffer.byteLength(raw, "utf-8")).toBeLessThanOrEqual(max);
      expect(parseSceneBlock(raw, f).content.length).toBeGreaterThan(0);
    }
    // every section marker survived in some part
    const all = report.split[0]!.files.map((f) => io.files.get(f)!).join("\n");
    for (let i = 0; i < 6; i++) expect(all).toContain(`## 2026-12-${String(i + 1).padStart(2, "0")} 记录 ${i}`);
  });

  it("does not overwrite an existing split part name", async () => {
    const io = new MemIo();
    io.files.set("big.md", makeRaw(sceneBody(4, 600)));
    io.files.set("big-02.md", makeRaw("## existing\n\nkeep me", "existing"));
    const report = await governScenes(io, { maxSceneBytes: 2600 });
    const names = report.split[0]!.files;
    expect(names).toContain("big.md");
    expect(names).not.toContain("big-02.md");
    expect(io.files.get("big-02.md")).toContain("keep me");
  });

  it("skips [DELETED] markers and files below the trigger", async () => {
    const io = new MemIo();
    io.files.set("small.md", makeRaw("## tiny\n\nhi"));
    io.files.set("dead.md", "[DELETED]");
    const report = await governScenes(io, { maxSceneBytes: 4000 });
    expect(report.compacted).toHaveLength(0);
    expect(report.split).toHaveLength(0);
    expect(report.unresolved).toHaveLength(0);
    expect(io.files.get("dead.md")).toBe("[DELETED]");
  });

  it("defers the split when compaction ran out of wall-clock budget", async () => {
    const io = new MemIo();
    io.files.set("big.md", makeRaw(sceneBody(4, 600)));
    const slow: LLMRunner = {
      async run() {
        return "short";
      },
    };
    const report = await governScenes(io, {
      maxSceneBytes: 1200,
      semanticRunner: slow,
      compactBudgetMs: -1, // already expired
    });
    expect(report.deferred).toContain("big.md");
    expect(report.split).toHaveLength(0);
    expect(io.files.get("big.md")).toBeTruthy();
  });
});
