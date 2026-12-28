/**
 * Local ranking for omo, which has no Spotlight of its own: keeps the lines of long tool output that
 * matter for the call, using the same server as the omp extension. Link this file into
 * ~/.omo/agent/extensions. Whenever ranking is not possible, the output is left as it was.
 */
import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@code-yeongyu/senpi";

const URL_ = "http://127.0.0.1:8791/v1/spotlight";
const ROOT = path.dirname(fs.realpathSync(fileURLToPath(import.meta.url)));
const HOME = path.join(process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache"), "omp-local-spotlight");
const ORIGINALS = path.join(HOME, "omo");
const KEEP_ORIGINALS_MS = 7 * 24 * 60 * 60_000;
const TOOLS = ["eval", "bash", "powershell", "bash_output", "grep", "webfetch", "read"];
/** The only files `read` may shorten, and only when read whole: an edit needs the exact text of the others. */
const LOG_FILE = /\.(log|out|err|txt|jsonl|csv|tsv)$/i;
const PROBE = "To get {intent}, the key line is: `";
const MIN_CHARS = 6_000;
const MIN_LINES = 40;
const KEPT_SHARE = 0.2;
const MIN_KEPT_CHARS = 2_000;
/** One line of minified JSON would otherwise use up everything that may be kept. */
const MAX_LINE_CHARS = 500;
const ALWAYS_KEPT = { first: 3, last: 5 };
const ANSWER_MS = 5_000;

type Text = { type: "text"; text: string };

function startServer(): void {
	const python = path.join(ROOT, ".venv", "bin", "python");
	if (!fs.existsSync(python)) return;
	fs.mkdirSync(HOME, { recursive: true });
	const log = fs.openSync(path.join(HOME, "omo-server.log"), "w");
	// A second server exits by itself, because the first one holds the port.
	const child = spawn(python, ["server.py"], { cwd: ROOT, detached: true, stdio: ["ignore", log, log] });
	child.on("error", () => {});
	child.unref();
	fs.closeSync(log);
}

function removeOldOriginals(): void {
	if (!fs.existsSync(ORIGINALS)) return;
	for (const name of fs.readdirSync(ORIGINALS)) {
		const folder = path.join(ORIGINALS, name);
		if (Date.now() - fs.statSync(folder).mtimeMs > KEEP_ORIGINALS_MS) fs.rmSync(folder, { recursive: true, force: true });
	}
}

/** Tools can finish together, and each request has 5 seconds from when it arrives, so they are sent one by one. */
let ranking: Promise<unknown> = Promise.resolve();
function rankInTurn(...request: Parameters<typeof rank>): ReturnType<typeof rank> {
	const turn = ranking.then(() => rank(...request));
	ranking = turn;
	return turn;
}

async function rank(items: string[], source: string, task: string, intent: string, signal?: AbortSignal): Promise<number[] | undefined> {
	const timeout = AbortSignal.timeout(ANSWER_MS);
	try {
		const response = await fetch(URL_, {
			method: "POST",
			body: JSON.stringify({ items, source, state: { task, intent }, questions: { key: { probe: PROBE } } }),
			signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
		});
		return response.ok ? (await response.json()).answers.key.scores : undefined;
	} catch (error) {
		// It exits after 30 minutes without a request. This output stays whole; the next one finds it running.
		if (!timeout.aborted && !signal?.aborted) startServer();
		return undefined;
	}
}

/** The best lines and their neighbours, up to the budget, in their original order. */
function choose(lines: string[], scores: number[]): Set<number> {
	const kept = new Set([...lines.keys()].filter(i => i < ALWAYS_KEPT.first || i >= lines.length - ALWAYS_KEPT.last));
	let budget = Math.max(MIN_KEPT_CHARS, KEPT_SHARE * lines.reduce((sum, line) => sum + line.length + 1, 0));
	const keep = (i: number) => {
		if (i < 0 || i >= lines.length || kept.has(i)) return;
		kept.add(i);
		budget -= lines[i].length + 1;
	};
	for (const i of [...lines.keys()].sort((a, b) => scores[b] - scores[a])) {
		if (budget <= 0) break;
		for (const near of [i, i - 1, i + 1]) keep(near);
	}
	return kept;
}

function clip(line: string): string {
	const cut = line.length - MAX_LINE_CHARS;
	return cut > 0 ? `${line.slice(0, MAX_LINE_CHARS)}… [${cut} more characters]` : line;
}

function render(lines: string[], kept: Set<number>, original: string): string {
	const out: string[] = [];
	for (let i = 0; i < lines.length; i++) {
		if (kept.has(i)) {
			out.push(lines[i]);
			continue;
		}
		const from = i + 1;
		while (i + 1 < lines.length && !kept.has(i + 1)) i++;
		out.push(`… [lines ${from}-${i + 1} cut]`);
	}
	return `${out.join("\n")}\n\n[Local Spotlight kept ${kept.size} of ${lines.length} lines. Read ${original} for the full output.]`;
}

export default function localSpotlight(pi: ExtensionAPI): void {
	let on = true;
	let task = "";
	const asked = new Set<string>();
	const total = { outputs: 0, before: 0, after: 0, unranked: 0 };

	pi.on("session_start", async () => {
		removeOldOriginals();
		const response = await fetch(URL_, { signal: AbortSignal.timeout(2_000) }).catch(() => undefined);
		if (!response) startServer();
	});
	pi.on("before_agent_start", event => {
		if (event.trigger === "prompt") task = event.prompt;
	});
	pi.on("message_end", event => {
		if (event.message.role !== "assistant") return;
		for (const part of event.message.content) if (part.type === "toolCall") asked.add(part.id);
	});

	pi.on(
		"tool_result",
		async (event, ctx) => {
			// Any other result goes to code in an eval cell that called the tool, which needs all of it.
			if (!asked.delete(event.toolCallId) || !on) return;
			const input = event.input as Record<string, unknown>;
			if (event.toolName === "read" && (!LOG_FILE.test(String(input.path)) || input.offset || input.limit)) return;
			const source = String(input.command ?? input.code ?? input.pattern ?? input.url ?? input.path ?? "");
			// Someone reading an original back wants what was cut.
			if (source.includes(ORIGINALS)) return;
			const intent = String(input.summary ?? input.description ?? "") || task;
			let changed = false;
			const content = [];
			for (const [index, part] of event.content.entries()) {
				const { text } = part as Text;
				const lines = part.type === "text" ? text.split("\n").map(clip) : [];
				if (lines.length < MIN_LINES || text.length < MIN_CHARS) {
					content.push(part);
					continue;
				}
				const scores = await rankInTurn(lines, source, task, intent, ctx.signal);
				if (!scores) {
					total.unranked++;
					content.push(part);
					continue;
				}
				const folder = path.join(ORIGINALS, ctx.sessionManager.getSessionId());
				const original = path.join(folder, `${event.toolCallId.replace(/[^\w-]/g, "_")}-${index}.log`);
				const shorter = render(lines, choose(lines, scores), original);
				if (shorter.length >= text.length) {
					content.push(part);
					continue;
				}
				fs.mkdirSync(folder, { recursive: true, mode: 0o700 });
				fs.writeFileSync(original, text, { mode: 0o600 });
				total.outputs++;
				total.before += text.length;
				total.after += shorter.length;
				content.push({ ...part, text: shorter } as Text);
				changed = true;
			}
			return changed ? { content } : undefined;
		},
		{ tools: TOOLS },
	);

	pi.registerCommand("local-spotlight", {
		description: "Keep only the relevant lines of long tool output in this session: on, off or status",
		argumentHint: "on|off|status",
		requiresArguments: false,
		handler: async (args, ctx) => {
			const action = args.trim();
			if (action === "on" || action === "off") on = action === "on";
			const saved = total.before ? Math.round(100 * (1 - total.after / total.before)) : 0;
			ctx.ui.notify(`Local Spotlight is ${on ? "on" : "off"}: ${total.outputs} outputs shortened by ${saved}%, ${total.unranked} left whole because ranking failed.`, "info");
		},
	});
}
