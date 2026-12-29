import { describe, expect, it } from "vitest";
import { mkdtemp, mkdir, writeFile, readFile, readdir } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { SceneExtractor } from "./scene-extractor.js";
import { formatSceneBlock, parseSceneBlock } from "./scene-format.js";
import { extractSceneHeadings } from "./scene-governance.js";
import type { LLMRunner } from "../types.js";

function sceneBody(sections: number, sectionChars: number): string {
  let out = "";
  for (let i = 0; i < sections; i++) {
    out += `\n\n## 2026-12-${String(i + 1).padStart(2, "0")} 记录 ${i}\n\n`;
    out += `fact-${i} ` + "x".repeat(Math.max(0, sectionChars - 16));
  }
  return out.trim();
}

function sceneRaw(content: string): string {
  return formatSceneBlock(
    { created: "2026-01-01T00:00:00.000Z", updated: "2026-01-01T00:00:00.000Z", summary: "test scene", heat: 1 },
    content,
  );
}

async function setupDir(content: string): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), "scene-gov-"));
  await mkdir(path.join(dir, "scene_blocks"), { recursive: true });
  await mkdir(path.join(dir, ".metadata"), { recursive: true });
  await writeFile(path.join(dir, "scene_blocks", "big.md"), sceneRaw(content), "utf-8");
  return dir;
}

const emptyRunner: LLMRunner = { async run() { return ""; } };

describe("SceneExtractor governance wiring", () => {
  it("compacts oversized scenes after extract() using the semantic runner", async () => {
    const dir = await setupDir(sceneBody(3, 900));
    const semantic: LLMRunner = {
      async run({ prompt }) {
        return `${extractSceneHeadings(prompt).join("\n")}\n\n压缩后的事实。`;
      },
    };
    const ex = new SceneExtractor({
      dataDir: dir,
      config: {},
      maxScenes: 20,
      maxSceneBytes: 2200,
      llmRunner: emptyRunner,
      semanticLlmRunner: semantic,
    });
    const res = await ex.extract([{ content: "hello", created_at: "2026-12-29T00:00:00.000Z" }]);
    expect(res.success).toBe(true);
    const raw = await readFile(path.join(dir, "scene_blocks", "big.md"), "utf-8");
    expect(Buffer.byteLength(raw, "utf-8")).toBeLessThanOrEqual(2200);
    expect(parseSceneBlock(raw, "big.md").content).toContain("压缩后的事实");
  });

  it("splits oversized scenes after extract() when no semantic runner is given", async () => {
    const dir = await setupDir(sceneBody(5, 700));
    const ex = new SceneExtractor({
      dataDir: dir,
      config: {},
      maxScenes: 20,
      maxSceneBytes: 2200,
      llmRunner: emptyRunner,
    });
    const res = await ex.extract([{ content: "hello", created_at: "2026-12-29T00:00:00.000Z" }]);
    expect(res.success).toBe(true);
    const files = (await readdir(path.join(dir, "scene_blocks"))).filter((f) => f.endsWith(".md")).sort();
    expect(files.length).toBeGreaterThan(1);
    for (const f of files) {
      const raw = await readFile(path.join(dir, "scene_blocks", f), "utf-8");
      expect(Buffer.byteLength(raw, "utf-8")).toBeLessThanOrEqual(2200);
    }
  });
});
