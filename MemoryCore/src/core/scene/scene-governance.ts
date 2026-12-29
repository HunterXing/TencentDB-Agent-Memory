/**
 * Scene block size governance.
 *
 * Three cooperating layers, applied to every scene block after an L2 run:
 *
 *   1. Hard cap      — a scene block must never stay larger than
 *                      `maxSceneBytes`. Growth is already rejected by the
 *                      write-back guard (`enforceSceneSizeLimit`); this pass
 *                      closes the remaining gap by shrinking or splitting any
 *                      file that is still over the cap.
 *   2. Semantic       — scenes at/over `compactThresholdBytes` (80% of the cap
 *      compaction       by default) are rewritten by a text-only LLM runner:
 *                      duplicated narration, superseded states and no-op
 *                      entries ("re-checked, nothing new") are dropped while
 *                      still-valid facts are kept. Work is chunked so a single
 *                      call stays under the gateway timeout, and every chunk is
 *                      validated before it is accepted (non-empty, smaller,
 *                      no invented headings).
 *   3. Auto split     — if semantic compaction cannot bring a file under the
 *                      cap (runner unavailable, compaction rejected, or still
 *                      too large), the content is split on `##` section
 *                      boundaries into `name.md`, `name-02.md`, ... so every
 *                      part fits the cap. The split is deterministic and
 *                      lossless.
 *
 * Everything here is pure I/O-abstracted so it can be unit-tested without a
 * network or a filesystem: the caller passes list/read/write callbacks.
 */

import type { LLMRunner, Logger, TraceContext } from "../types.js";
import { buildTraceParams } from "../types.js";
import { parseSceneBlock, formatSceneBlock } from "./scene-format.js";
import type { SceneBlockMeta } from "./scene-format.js";

/** Scenes at/over this fraction of `maxSceneBytes` become compaction candidates. */
export const SCENE_COMPACT_THRESHOLD_RATIO = 0.8;
/** Compaction aims for this fraction of the original content length. */
export const SCENE_COMPACT_TARGET_RATIO = 0.5;
/** Max characters sent to the LLM in one compaction call. */
export const SCENE_COMPACT_CHUNK_CHARS_DEFAULT = 12_000;
/** Chunks below this size are kept verbatim (not worth an LLM call). */
export const SCENE_COMPACT_MIN_CHUNK_CHARS = 400;
/** Wall-clock budget for LLM compaction inside one governance pass. */
export const SCENE_COMPACT_BUDGET_MS_DEFAULT = 120_000;
/** Per-call LLM timeout for one compaction request. */
export const SCENE_COMPACT_CALL_TIMEOUT_MS_DEFAULT = 180_000;
/** A rewritten chunk must be smaller than the original, and the scene must shrink at least this much. */
export const SCENE_COMPACT_MIN_SHRINK_RATIO = 0.02;

export interface SceneGovernanceIo {
  list(): Promise<string[]>;
  read(filename: string): Promise<string | null>;
  write(filename: string, raw: string): Promise<void>;
}

export interface SceneGovernanceOptions {
  /** Hard upper bound for a single scene file (bytes, UTF-8). */
  maxSceneBytes: number;
  /** Override compaction trigger (defaults to 80% of maxSceneBytes). */
  compactThresholdBytes?: number;
  /** Text-only LLM runner; when absent semantic compaction is skipped. */
  semanticRunner?: LLMRunner;
  /** Max chars per compaction LLM call (default 12000). */
  compactChunkChars?: number;
  /** Wall-clock budget for all compaction LLM calls of this pass (default 120000). */
  compactBudgetMs?: number;
  /** Per-call timeout (default 180000). */
  compactCallTimeoutMs?: number;
  logger?: Logger;
  instanceId?: string;
  traceContext?: TraceContext;
  /** Injectable clock (tests). */
  now?: () => number;
}

export interface SceneCompactionRecord {
  filename: string;
  bytesBefore: number;
  bytesAfter: number;
  charsBefore: number;
  charsAfter: number;
  chunksTotal: number;
  chunksRewritten: number;
  chunksSkipped: number;
  /** true when the wall-clock budget ran out before every chunk was tried. */
  budgetExhausted: boolean;
}

export interface SceneSplitRecord {
  filename: string;
  files: string[];
  bytesBefore: number;
}

export interface SceneGovernanceReport {
  compacted: SceneCompactionRecord[];
  split: SceneSplitRecord[];
  /** Oversized files whose compaction/split is deferred to a later run. */
  deferred: string[];
  /** Files that remain over the cap after this pass (should normally be empty). */
  unresolved: string[];
}

// ──────────────────────────────────────────────────────────────────────────
// Markdown section / chunk helpers
// ──────────────────────────────────────────────────────────────────────────

/**
 * Split markdown content at `## ` heading lines. The returned sections
 * concatenate back to the original string exactly (no characters dropped).
 */
export function splitSceneSections(content: string): string[] {
  const starts: number[] = [];
  const re = /^## /gm;
  let m: RegExpExecArray | null;
  while ((m = re.exec(content)) !== null) starts.push(m.index);
  if (starts.length === 0) return [content];
  const sections: string[] = [];
  if (starts[0]! > 0) sections.push(content.slice(0, starts[0]!));
  for (let i = 0; i < starts.length; i++) {
    const start = starts[i]!;
    const end = i + 1 < starts.length ? starts[i + 1]! : content.length;
    sections.push(content.slice(start, end));
  }
  return sections.filter((s) => s.length > 0);
}

/** Split a long string at line boundaries into pieces <= limit characters. */
function hardSplitTextByChars(text: string, limit: number): string[] {
  const safeLimit = Math.max(16, limit);
  const out: string[] = [];
  let cur = "";
  const lines = text.match(/[^\n]*\n|[^\n]+$/g) ?? [text];
  for (const line of lines) {
    if (line.length <= safeLimit) {
      if (cur.length > 0 && cur.length + line.length > safeLimit) {
        out.push(cur);
        cur = "";
      }
      cur += line;
      continue;
    }
    if (cur.length > 0) {
      out.push(cur);
      cur = "";
    }
    // Long single line: split on code-point boundaries (keeps surrogate pairs whole).
    let buf = "";
    for (const ch of Array.from(line)) {
      if (buf.length > 0 && buf.length + ch.length > safeLimit) {
        out.push(buf);
        buf = "";
      }
      buf += ch;
    }
    cur = buf;
  }
  if (cur.length > 0) out.push(cur);
  return out;
}

/** Split a long string at line / code-point boundaries into pieces <= limit bytes. */
function hardSplitTextByBytes(text: string, limitBytes: number): string[] {
  const safeLimit = Math.max(16, limitBytes);
  const out: string[] = [];
  let cur = "";
  const curBytes = () => Buffer.byteLength(cur, "utf-8");
  const lines = text.match(/[^\n]*\n|[^\n]+$/g) ?? [text];
  for (const line of lines) {
    const lineBytes = Buffer.byteLength(line, "utf-8");
    if (lineBytes <= safeLimit) {
      if (cur.length > 0 && curBytes() + lineBytes > safeLimit) {
        out.push(cur);
        cur = "";
      }
      cur += line;
      continue;
    }
    if (cur.length > 0) {
      out.push(cur);
      cur = "";
    }
    let buf = "";
    for (const ch of Array.from(line)) {
      const chBytes = Buffer.byteLength(ch, "utf-8");
      if (buf.length > 0 && Buffer.byteLength(buf, "utf-8") + chBytes > safeLimit) {
        out.push(buf);
        buf = "";
      }
      buf += ch;
    }
    cur = buf;
  }
  if (cur.length > 0) out.push(cur);
  return out;
}

/**
 * Chunk scene content for semantic compaction. Prefers `##` section
 * boundaries; an over-long section is split further by lines. Chunks
 * concatenate back to the original string.
 */
export function chunkSceneContent(content: string, maxChars: number): string[] {
  const limit = Math.max(SCENE_COMPACT_MIN_CHUNK_CHARS, Math.floor(maxChars));
  const sections = splitSceneSections(content);
  const chunks: string[] = [];
  let cur = "";
  for (const sec of sections) {
    if (sec.length > limit) {
      if (cur.length > 0) {
        chunks.push(cur);
        cur = "";
      }
      for (const piece of hardSplitTextByChars(sec, limit)) chunks.push(piece);
      continue;
    }
    if (cur.length > 0 && cur.length + sec.length > limit) {
      chunks.push(cur);
      cur = "";
    }
    cur += sec;
  }
  if (cur.length > 0) chunks.push(cur);
  return chunks;
}

/**
 * Deterministically split scene content so each part is <= maxBytes UTF-8.
 * Sections are kept whole whenever possible; only a section that alone
 * exceeds the budget is hard-split by line / code point.
 */
export function splitContentByBytes(content: string, maxBytes: number): string[] {
  const limit = Math.max(64, Math.floor(maxBytes));
  const sections = splitSceneSections(content);
  const parts: string[] = [];
  let cur = "";
  const flush = () => {
    if (cur.trim().length > 0) parts.push(cur.trim());
    cur = "";
  };
  for (const sec of sections) {
    const secBytes = Buffer.byteLength(sec, "utf-8");
    if (secBytes > limit) {
      flush();
      for (const piece of hardSplitTextByBytes(sec, limit)) {
        if (piece.trim().length > 0) parts.push(piece.trim());
      }
      continue;
    }
    if (cur.length > 0 && Buffer.byteLength(cur, "utf-8") + secBytes > limit) flush();
    cur += sec;
  }
  flush();
  return parts.length > 0 ? parts : [content.trim()];
}

// ──────────────────────────────────────────────────────────────────────────
// Semantic compaction
// ──────────────────────────────────────────────────────────────────────────

export const SCENE_COMPACT_SYSTEM_PROMPT = [
  "你是一个长期记忆库（scene block）的编辑，任务是把它压缩成更短、但事实仍然正确的版本。",
  "",
  "必须删除（压缩的来源）：",
  "1. 同一件事被反复复述的流水账——保留最完整、最新的一版，删掉中间重复的叙述。",
  "2. 已经失效的旧状态：旧端口、旧域名、旧路径、旧版本号、旧镜像 tag、已下线服务、已废弃方案、已被推翻的临时结论。",
  "3. 无信息条目：像「复检（零新增）」「再次召回，无新事实」「仅计热度」「N 天内第 X 次」这类只计数的记录。",
  "4. 冗余的元话语、客套与自我声明。",
  "",
  "必须保留（一个都不能丢）：",
  "- 仍然成立的硬事实：机器/服务清单、IP/端口/域名/路径/仓库名、账号与密钥的位置（不写明文值）、架构拓扑、明确的偏好与铁律、判据与口径、已验证的根因、关键操作规程与禁忌。",
  "- 故障类：根因、修复动作、验收方式，三者齐全。",
  "- 授权分档：哪些可自主做、哪些必须先问。",
  "- 金额、额度、容量、计费口径的具体数字。",
  "",
  "输出要求：",
  "- 只输出压缩后的 Markdown 正文，不要前言、解释或代码块围栏。",
  "- 保留原有 `##` / `###` 标题结构，标题文字不得改写、不得发明新标题；可合并冗余小节。",
  "- 不要编造原文没有的信息；保持连贯叙述。",
].join("\n");

export function buildSceneCompactionPrompt(chunk: string, targetChars: number): string {
  return (
    `请把下面这段记忆库片段压缩到约 ${targetChars} 字符左右（原文 ${chunk.length} 字符），` +
    `不得丢失仍然成立的事实。\n\n` +
    `原文：\n${chunk}`
  );
}

function stripOuterCodeFence(text: string): string {
  const t = text.trim();
  if (!t.startsWith("```")) return t;
  const lines = t.split("\n");
  if (lines.length < 2) return t;
  if (!lines[lines.length - 1]!.trim().startsWith("```")) return t;
  return lines.slice(1, -1).join("\n").trim();
}

/** Collect `##` / `###` heading lines (trimmed) for the structural guard. */
export function extractSceneHeadings(md: string): string[] {
  const out: string[] = [];
  for (const line of md.split("\n")) {
    const trimmed = line.trim();
    if (/^#{2,3}\s+/.test(trimmed)) out.push(trimmed);
  }
  return out;
}

export interface CompactionChunkValidation {
  ok: boolean;
  reason?: string;
  text: string;
}

/**
 * Structural validation for one rewritten chunk. Rejects empty output,
 * outputs that did not shrink, and outputs that invent headings absent from
 * the source chunk.
 */
export function validateCompactionChunk(original: string, rewrittenRaw: string): CompactionChunkValidation {
  const text = stripOuterCodeFence(rewrittenRaw);
  if (!text) return { ok: false, reason: "empty", text };
  const originalBytes = Buffer.byteLength(original, "utf-8");
  const rewrittenBytes = Buffer.byteLength(text, "utf-8");
  if (rewrittenBytes >= originalBytes) return { ok: false, reason: "not_shrunk", text };

  const originalHeadings = extractSceneHeadings(original);
  const rewrittenHeadings = extractSceneHeadings(text);
  if (originalHeadings.length > 0) {
    if (rewrittenHeadings.length === 0) return { ok: false, reason: "headings_lost", text };
    const allowed = new Set(originalHeadings);
    const unknown = rewrittenHeadings.filter((h) => !allowed.has(h));
    if (unknown.length > 0) return { ok: false, reason: "unknown_heading", text };
  } else if (rewrittenHeadings.length > 0) {
    return { ok: false, reason: "unknown_heading", text };
  }
  return { ok: true, text };
}

export interface CompactSceneContentOptions {
  content: string;
  runner: LLMRunner;
  /** Target fraction of the original length (default 0.5). */
  targetRatio?: number;
  chunkChars?: number;
  callTimeoutMs?: number;
  /** Epoch ms deadline shared across the governance pass. */
  deadline?: number;
  now?: () => number;
  logger?: Logger;
  instanceId?: string;
  traceContext?: TraceContext;
}

export interface CompactSceneContentResult {
  content: string;
  charsBefore: number;
  charsAfter: number;
  chunksTotal: number;
  chunksRewritten: number;
  chunksSkipped: number;
  budgetExhausted: boolean;
}

/**
 * Rewrite a scene body chunk by chunk with the text-only runner. Chunks that
 * fail validation (or calls that throw) fall back to their original text;
 * hitting the wall-clock deadline keeps the remaining chunks verbatim and
 * marks `budgetExhausted` so the caller can continue on a later run.
 */
export async function compactSceneContent(
  opts: CompactSceneContentOptions,
): Promise<CompactSceneContentResult> {
  const now = opts.now ?? Date.now;
  const targetRatio = opts.targetRatio ?? SCENE_COMPACT_TARGET_RATIO;
  const chunkChars = opts.chunkChars ?? SCENE_COMPACT_CHUNK_CHARS_DEFAULT;
  const deadline = opts.deadline ?? Number.POSITIVE_INFINITY;
  const chunks = chunkSceneContent(opts.content, chunkChars);

  let out = "";
  let chunksRewritten = 0;
  let chunksSkipped = 0;
  let budgetExhausted = false;

  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i]!;
    if (chunk.trim().length < SCENE_COMPACT_MIN_CHUNK_CHARS) {
      out += chunk;
      continue;
    }
    if (now() >= deadline) {
      budgetExhausted = true;
      chunksSkipped++;
      out += chunk;
      continue;
    }
    const targetChars = Math.max(
      80,
      Math.min(Math.floor(chunk.length * targetRatio), Math.floor(chunk.length * 0.9)),
    );
    let rawOut: string;
    try {
      const traceParams = buildTraceParams("memory.scene-compact", opts.traceContext);
      rawOut = await opts.runner.run({
        systemPrompt: SCENE_COMPACT_SYSTEM_PROMPT,
        prompt: buildSceneCompactionPrompt(chunk, targetChars),
        taskId: `scene-compact-${i}`,
        instanceId: opts.instanceId,
        timeoutMs: opts.callTimeoutMs ?? SCENE_COMPACT_CALL_TIMEOUT_MS_DEFAULT,
        ...traceParams,
      });
    } catch (err) {
      chunksSkipped++;
      opts.logger?.warn?.(
        `[scene-governance] compaction chunk ${i} failed: ${err instanceof Error ? err.message : String(err)}`,
      );
      out += chunk;
      continue;
    }
    const checked = validateCompactionChunk(chunk, rawOut ?? "");
    if (!checked.ok) {
      chunksSkipped++;
      opts.logger?.debug?.(
        `[scene-governance] compaction chunk ${i} rejected (${checked.reason}): ` +
          `${Buffer.byteLength(chunk, "utf-8")}B -> ${Buffer.byteLength(rawOut ?? "", "utf-8")}B`,
      );
      out += chunk;
      continue;
    }
    out += checked.text;
    if (!out.endsWith("\n")) out += "\n";
    chunksRewritten++;
  }

  return {
    content: chunksRewritten > 0 ? out : opts.content,
    charsBefore: opts.content.length,
    charsAfter: chunksRewritten > 0 ? out.length : opts.content.length,
    chunksTotal: chunks.length,
    chunksRewritten,
    chunksSkipped,
    budgetExhausted,
  };
}

// ──────────────────────────────────────────────────────────────────────────
// Governance pass
// ──────────────────────────────────────────────────────────────────────────

function padPartNumber(n: number): string {
  return String(n).padStart(2, "0");
}

/**
 * Pick a free filename for split part `index` (1-based, index>=2) of `base`.
 * Existing names are never overwritten.
 */
export function pickSplitFilename(base: string, index: number, usedNames: Set<string>): string {
  let n = index;
  for (;;) {
    const candidate = `${base}-${padPartNumber(n)}.md`;
    if (!usedNames.has(candidate)) return candidate;
    n++;
  }
}

export async function governScenes(
  io: SceneGovernanceIo,
  opts: SceneGovernanceOptions,
): Promise<SceneGovernanceReport> {
  const report: SceneGovernanceReport = { compacted: [], split: [], deferred: [], unresolved: [] };
  const maxBytes = opts.maxSceneBytes;
  if (!Number.isFinite(maxBytes) || maxBytes <= 0) return report;

  const now = opts.now ?? Date.now;
  const triggerBytes = Math.max(
    1,
    Math.floor(opts.compactThresholdBytes ?? maxBytes * SCENE_COMPACT_THRESHOLD_RATIO),
  );
  const deadline = now() + (opts.compactBudgetMs ?? SCENE_COMPACT_BUDGET_MS_DEFAULT);

  const files = (await io.list()).filter((f) => f.endsWith(".md"));
  const usedNames = new Set(files);

  // Load oversized candidates; the largest goes first so a limited budget is
  // spent where it matters most.
  const candidates: Array<{ filename: string; raw: string; bytes: number }> = [];
  for (const filename of files) {
    const raw = await io.read(filename);
    if (!raw) continue;
    if (raw.trim() === "[DELETED]") continue;
    const bytes = Buffer.byteLength(raw, "utf-8");
    if (bytes >= Math.min(triggerBytes, maxBytes)) {
      candidates.push({ filename, raw, bytes });
    }
  }
  candidates.sort((a, b) => b.bytes - a.bytes);

  for (const item of candidates) {
    let raw = item.raw;
    let bytes = item.bytes;
    const block = parseSceneBlock(raw, item.filename);
    let compactionDeferred = false;

    // Layer 2: semantic compaction (LLM).
    if (opts.semanticRunner && bytes >= triggerBytes) {
      if (now() >= deadline) {
        compactionDeferred = true;
      } else {
        const res = await compactSceneContent({
          content: block.content,
          runner: opts.semanticRunner,
          chunkChars: opts.compactChunkChars,
          callTimeoutMs: opts.compactCallTimeoutMs,
          deadline,
          now,
          logger: opts.logger,
          instanceId: opts.instanceId,
          traceContext: opts.traceContext,
        });
        compactionDeferred = res.budgetExhausted;
        if (res.chunksRewritten > 0 && res.charsAfter < res.charsBefore) {
          const newRaw = formatSceneBlock(
            { ...block.meta, updated: new Date(now()).toISOString() },
            res.content,
          );
          const newBytes = Buffer.byteLength(newRaw, "utf-8");
          if (newBytes < bytes) {
            await io.write(item.filename, newRaw);
            raw = newRaw;
            bytes = newBytes;
            report.compacted.push({
              filename: item.filename,
              bytesBefore: item.bytes,
              bytesAfter: newBytes,
              charsBefore: res.charsBefore,
              charsAfter: res.charsAfter,
              chunksTotal: res.chunksTotal,
              chunksRewritten: res.chunksRewritten,
              chunksSkipped: res.chunksSkipped,
              budgetExhausted: res.budgetExhausted,
            });
            opts.logger?.info?.(
              `[scene-governance] compacted "${item.filename}": ${item.bytes}B -> ${newBytes}B ` +
                `chunks=${res.chunksRewritten}/${res.chunksTotal}`,
            );
          }
        }
      }
    }

    // Layer 1 + 3: hard cap via deterministic auto-split.
    if (bytes > maxBytes) {
      if (compactionDeferred) {
        // Compaction still has chunks to rewrite; give it another run instead
        // of doing an irreversible split mid-way.
        report.deferred.push(item.filename);
        opts.logger?.warn?.(
          `[scene-governance] " ${item.filename}" still ${bytes}B > ${maxBytes}B; ` +
            `compaction deferred to next run`,
        );
        continue;
      }
      const after = parseSceneBlock(raw, item.filename);
      const splitResult = await splitSceneIntoParts(io, item.filename, after, maxBytes, usedNames, now);
      if (splitResult) {
        report.split.push({
          filename: item.filename,
          files: splitResult.files,
          bytesBefore: item.bytes,
        });
        opts.logger?.info?.(
          `[scene-governance] split "${item.filename}" (${bytes}B) into ` +
            `${splitResult.files.length} parts: ${splitResult.files.join(", ")}`,
        );
      } else {
        report.unresolved.push(item.filename);
        opts.logger?.warn?.(
          `[scene-governance] " ${item.filename}" exceeds ${maxBytes}B but cannot be split`,
        );
      }
    }
  }

  return report;
}

/**
 * Split one parsed scene into parts each fitting the byte cap. Returns the
 * resulting filenames, or null when no split could be applied.
 */
async function splitSceneIntoParts(
  io: SceneGovernanceIo,
  filename: string,
  block: ReturnType<typeof parseSceneBlock>,
  maxBytes: number,
  usedNames: Set<string>,
  now: () => number,
): Promise<{ files: string[] } | null> {
  const base = filename.replace(/\.md$/, "");
  // Reserve room for the META block written into every part (summary gets a
  // " (part N/M)" suffix). Compute with a worst-case part marker.
  const probeMeta: SceneBlockMeta = { ...block.meta, summary: `${block.meta.summary} (part 99/99)` };
  const metaOverhead = Buffer.byteLength(formatSceneBlock(probeMeta, ""), "utf-8") + 16;
  const partBudget = maxBytes - metaOverhead;
  if (partBudget < 256) return null;

  const parts = splitContentByBytes(block.content, partBudget);
  if (parts.length <= 1) return null;

  const nowIso = new Date(now()).toISOString();
  const files: string[] = [];
  for (let i = 0; i < parts.length; i++) {
    const meta: SceneBlockMeta = {
      ...block.meta,
      updated: nowIso,
      summary:
        parts.length > 1 ? `${block.meta.summary} (part ${i + 1}/${parts.length})` : block.meta.summary,
    };
    const raw = formatSceneBlock(meta, parts[i]!);
    if (Buffer.byteLength(raw, "utf-8") > maxBytes) return null; // safety: never write over cap
  }
  // Names: part 1 keeps the original filename; the rest use -02, -03, ...
  for (let i = 0; i < parts.length; i++) {
    let name: string;
    if (i === 0) {
      name = filename;
    } else {
      name = pickSplitFilename(base, i + 1, usedNames);
      while (usedNames.has(name)) name = pickSplitFilename(base, i + 2, usedNames);
    }
    usedNames.add(name);
    files.push(name);
  }
  for (let i = 0; i < parts.length; i++) {
    const meta: SceneBlockMeta = {
      ...block.meta,
      updated: nowIso,
      summary: `${block.meta.summary} (part ${i + 1}/${parts.length})`,
    };
    await io.write(files[i]!, formatSceneBlock(meta, parts[i]!));
  }
  return { files };
}
