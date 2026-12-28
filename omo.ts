import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

const HERE = import.meta.dirname;
const URL = "http://127.0.0.1:8791/v1/spotlight";
const MODEL = "vulkan-qwen3-1.7b";
const FOLDER = path.join(os.tmpdir(), `omo-spotlight-${os.userInfo().uid}`);
const ANSWER_MS = 5_000;
const RESTART_MS = 60_000;
const LONG_CHARS = 8_000;
const LONG_LINES = 40;
const KEEP_CHARS = 4_000;
const HEAD_LINES = 3;
const TAIL_LINES = 8;
const MAX_LINE = 400;

type Block = { type: string; text?: string };
type ToolResult = {
	toolCallId: string;
	input: Record<string, unknown>;
	content: Block[];
};
type Omo = {
	on(event: "before_agent_start", handler: (event: { prompt: string }) => void): void;
	on(event: "tool_result", handler: (event: ToolResult, ctx: { signal?: AbortSignal }) => unknown, options: { tools: string[] }): void;
};

let startedAt = Number.NEGATIVE_INFINITY;

function startServer(): void {
	if (Date.now() - startedAt < RESTART_MS) return;
	startedAt = Date.now();
	const log = fs.openSync(path.join(FOLDER, "server.log"), "a", 0o600);
	const python = path.join(HERE, ".venv", "bin", "python");
	const child = spawn(python, ["server.py", `--model=${MODEL}`], { cwd: HERE, detached: true, stdio: ["ignore", log, log] });
	child.once("error", error => fs.appendFileSync(path.join(FOLDER, "server.log"), `${error.message}\n`));
	child.unref();
	fs.closeSync(log);
}

async function rank(items: string[], intent: string, task: string, source: string, signal?: AbortSignal): Promise<number[] | undefined> {
	const timeout = AbortSignal.timeout(ANSWER_MS);
	const body = { state: { task, intent }, source, items, questions: { key: { probe: "To get {intent}, the key line is: `" } } };
	let response: Response;
	try {
		response = await fetch(URL, { method: "POST", body: JSON.stringify(body), signal: signal ? AbortSignal.any([signal, timeout]) : timeout });
	} catch (error) {
		if (!signal?.aborted && !timeout.aborted) startServer();
		return undefined;
	}
	if (!response.ok) return undefined;
	return ((await response.json()) as { answers: { key: { scores: number[] } } }).answers.key.scores;
}

/** The first and last lines, then the best-scored ones with their neighbours while they fit. */
function choose(lines: string[], scores: Map<number, number>): Set<number> {
	const kept = new Set<number>();
	let used = 0;
	const keep = (at: number) => {
		if (at < 0 || at >= lines.length || kept.has(at)) return;
		kept.add(at);
		used += Math.min(lines[at].length, MAX_LINE) + 1;
	};
	for (let i = 0; i < HEAD_LINES; i++) keep(i);
	for (let i = lines.length - TAIL_LINES; i < lines.length; i++) keep(i);
	const best = [...scores].sort(([a, x], [b, y]) => y / lines[b].length ** 0.25 - x / lines[a].length ** 0.25);
	for (const [at] of best) {
		if (used >= KEEP_CHARS) break;
		for (const near of [at, at - 1, at + 1]) keep(near);
	}
	return kept;
}

function render(lines: string[], kept: Set<number>, file: string): string {
	const out: string[] = [];
	for (let i = 0; i < lines.length; i++) {
		if (kept.has(i)) {
			out.push(lines[i].length > MAX_LINE ? `${lines[i].slice(0, MAX_LINE)}… [line ${i + 1} cut]` : lines[i]);
			continue;
		}
		const from = i;
		while (i + 1 < lines.length && !kept.has(i + 1)) i++;
		out.push(`… [lines ${from + 1}-${i + 1}]`);
	}
	return `${out.join("\n")}\n\n[${lines.length - kept.size} of ${lines.length} lines hidden by local ranking. Before relying on what is missing, read them with the read tool: ${file}]`;
}

export default function localSpotlight(omo: Omo): void {
	fs.mkdirSync(FOLDER, { recursive: true, mode: 0o700 });
	let task = "";
	omo.on("before_agent_start", event => {
		task = event.prompt;
	});
	omo.on(
		"tool_result",
		async (event, ctx) => {
			const source = String(event.input.code ?? "");
			if (source.includes(FOLDER)) return undefined;
			const texts = event.content.filter(block => block.type === "text");
			const longest = texts.reduce((a, b) => ((b.text?.length ?? 0) > (a?.text?.length ?? 0) ? b : a), texts[0]);
			const text = longest?.text ?? "";
			const lines = text.split("\n");
			if (text.length < LONG_CHARS || lines.length < LONG_LINES) return undefined;
			const asked = lines.flatMap((line, i) => (line.trim() ? [i] : []));
			const intent = String(event.input.summary ?? task);
			const scores = await rank(asked.map(i => lines[i]), intent, task, source, ctx.signal);
			if (!scores) return undefined;
			const file = path.join(FOLDER, `${event.toolCallId.replace(/\W/g, "_")}.txt`);
			const shaped = render(lines, choose(lines, new Map(asked.map((at, i) => [at, scores[i]]))), file);
			if (shaped.length > text.length / 2) return undefined;
			fs.writeFileSync(file, text, { mode: 0o600 });
			return { content: event.content.map(block => (block === longest ? { ...block, text: shaped } : block)) };
		},
		// Not bash: code in an eval cell calls it for data, and those events cannot be told from direct calls.
		{ tools: ["eval"] },
	);
}
