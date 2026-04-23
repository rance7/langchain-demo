import { mkdir, readdir, readFile, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import * as z from "zod";
import pdfParse from "pdf-parse";
import { createAgent, initChatModel, tool } from "langchain";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { Document } from "@langchain/core/documents";
import { ProxyAgent, fetch as undiciFetch, setGlobalDispatcher } from "undici";
import { EnvConfigBase, getEnvConfig } from "@ts-all/index";

interface EnvConfig extends EnvConfigBase {
    apiKey: string;
}

const proxyUrl = "http://127.0.0.1:7890";

setGlobalDispatcher(new ProxyAgent(proxyUrl));
console.log(`[代理] 已设置全局代理: ${proxyUrl}`);

async function checkNetworkConnectivity(): Promise<boolean> {
    console.log("[网络检查] 正在检查网络连通性...");
    console.log(`[网络检查] 使用代理: ${proxyUrl}`);

    try {
        const dispatcher = new ProxyAgent(proxyUrl);

        const response = await undiciFetch("https://www.google.com", {
            dispatcher,
            signal: AbortSignal.timeout(10000),
        });

        if (response.status < 500) {
            console.log("✅ [网络检查] Google 连通性检查成功!");
            console.log(`[网络检查] HTTP 状态码: ${response.status}`);
            return true;
        } else {
            console.warn(`⚠️ [网络检查] Google 返回异常状态: ${response.status}`);
            return false;
        }
    } catch (error: any) {
        console.error("❌ [网络检查] 网络连通性检查失败!");
        console.error(`[网络检查] 错误信息: ${error.message}`);
        let cause = error.cause;
        while (cause) {
            console.error(`[网络检查] 原因: ${cause.message ?? cause}`);
            cause = cause.cause;
        }
        return false;
    }
}

type AgentKind = "doc" | "code" | "log" | "rag" | "auto";

function parseCliArgs(): { agent: AgentKind; task: string } {
    const args = process.argv.slice(2);
    let agent: AgentKind = "auto";
    const taskParts: string[] = [];

    for (let i = 0; i < args.length; i += 1) {
        const current = args[i];

        if (current === "--agent" && args[i + 1]) {
            const candidate = args[i + 1] as AgentKind;
            if (candidate === "doc" || candidate === "code" || candidate === "log" || candidate === "rag" || candidate === "auto") {
                agent = candidate;
                i += 1;
                continue;
            }
            throw new Error(`不支持的 agent 类型: ${args[i + 1]}`);
        }

        if (current === "--task" && args[i + 1]) {
            taskParts.push(args[i + 1]);
            i += 1;
            continue;
        }

        taskParts.push(current);
    }

    const task = taskParts.join(" ").trim();
    if (!task) {
        throw new Error("请提供任务文本，例如: --agent doc --task \"把 ./docs/a.pdf 转成 markdown\"");
    }

    return { agent, task };
}

function routeAgent(task: string): Exclude<AgentKind, "auto"> {
    const lower = task.toLowerCase();

    if (
        lower.includes("rag") ||
        lower.includes("知识库") ||
        lower.includes("检索") ||
        lower.includes("问答") ||
        lower.includes("向量")
    ) {
        return "rag";
    }

    if (lower.includes("pdf") || lower.includes("markdown") || lower.includes("md") || lower.includes("文档")) {
        return "doc";
    }

    if (lower.includes("log") || lower.includes("日志") || lower.includes("错误") || lower.includes("异常")) {
        return "log";
    }

    return "code";
}

async function collectKnowledgeFiles(sourceDir: string, allowedExtensions: Set<string>): Promise<string[]> {
    const absolute = path.resolve(sourceDir);
    const queue = [absolute];
    const result: string[] = [];

    while (queue.length > 0) {
        const current = queue.pop() as string;
        const entries = await readdir(current, { withFileTypes: true });

        for (const entry of entries) {
            const fullPath = path.join(current, entry.name);
            if (entry.isDirectory()) {
                queue.push(fullPath);
                continue;
            }

            if (!entry.isFile()) {
                continue;
            }

            const ext = path.extname(entry.name).toLowerCase();
            if (allowedExtensions.has(ext)) {
                result.push(fullPath);
            }
        }
    }

    return result;
}

async function readKnowledgeFile(filePath: string): Promise<string> {
    const ext = path.extname(filePath).toLowerCase();

    if (ext === ".pdf") {
        const buffer = await readFile(filePath);
        const parsed = await pdfParse(buffer);
        return parsed.text;
    }

    const raw = await readFile(filePath, "utf8");
    if (ext === ".json") {
        try {
            const parsed = JSON.parse(raw);
            return JSON.stringify(parsed, null, 2);
        } catch {
            return raw;
        }
    }

    return raw;
}

function textToMarkdown(content: string, sourceName: string): string {
    const cleaned = content.replace(/\r\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
    const paragraphs = cleaned
        .split(/\n\s*\n/g)
        .map((block) => block.replace(/\n/g, " ").replace(/\s{2,}/g, " ").trim())
        .filter(Boolean)
        .map((block) => `${block}\n`)
        .join("\n");

    return `# ${sourceName}\n\n${paragraphs}`;
}

function extractAgentText(result: unknown): string {
    if (!result || typeof result !== "object") {
        return String(result);
    }

    const typed = result as { messages?: Array<{ content?: unknown }> };
    const last = typed.messages?.[typed.messages.length - 1];
    if (typeof last?.content === "string") {
        return last.content;
    }

    return JSON.stringify(result, null, 2);
}

async function main() {
    const apiKey = process.env.apiKey;
    if (!apiKey) {
        throw new Error("缺少环境变量 apiKey");
    }

    // 检查网络连通性
    const isConnected = await checkNetworkConnectivity();
    if (!isConnected) {
        console.error("[错误] 网络不通, 程序终止");
        process.exit(1);
    }

    console.log("\n[进程] 网络连通, 继续执行 LangChain 代理...\n");

    const model = await initChatModel("google-genai:gemini-2.0-flash", { apiKey });

    const pdfToMarkdownTool = tool(
        async ({ pdfPath, outputMarkdownPath }) => {
            const inputAbsolute = path.resolve(pdfPath);
            const outputAbsolute = path.resolve(
                outputMarkdownPath ?? `${path.join(path.dirname(inputAbsolute), path.basename(inputAbsolute, ".pdf"))}.md`,
            );

            const dataBuffer = await readFile(inputAbsolute);
            const parsed = await pdfParse(dataBuffer);
            const markdown = textToMarkdown(parsed.text, path.basename(inputAbsolute));

            await mkdir(path.dirname(outputAbsolute), { recursive: true });
            await writeFile(outputAbsolute, markdown, "utf8");

            return `已生成 Markdown: ${outputAbsolute}`;
        },
        {
            name: "pdf_to_markdown",
            description: "读取 PDF 文件并生成 markdown 文件",
            schema: z.object({
                pdfPath: z.string().describe("PDF 文件路径，例如 ./docs/spec.pdf"),
                outputMarkdownPath: z.string().optional().describe("输出 md 文件路径，例如 ./docs/spec.md"),
            }),
        },
    );

    const writeCodeTool = tool(
        async ({ filePath, content }) => {
            const absolute = path.resolve(filePath);
            await mkdir(path.dirname(absolute), { recursive: true });
            await writeFile(absolute, content, "utf8");
            return `代码已写入: ${absolute}`;
        },
        {
            name: "write_code_file",
            description: "将生成的代码写入指定文件",
            schema: z.object({
                filePath: z.string().describe("目标文件路径，例如 ./src/new-module.ts"),
                content: z.string().describe("完整代码内容"),
            }),
        },
    );

    const summarizeLogTool = tool(
        async ({ logPath, level = "all", maxLines = 200 }) => {
            const absolute = path.resolve(logPath);
            const content = await readFile(absolute, "utf8");
            const lines = content.split(/\r?\n/).filter(Boolean);
            const head = lines.slice(0, maxLines);

            const target = level.toLowerCase();
            const filtered =
                target === "all"
                    ? head
                    : head.filter((line) => line.toLowerCase().includes(target) || line.toLowerCase().includes(`[${target}]`));

            const preview = filtered.slice(0, 50).join("\n");
            return `日志文件: ${absolute}\n总行数: ${lines.length}\n筛选级别: ${level}\n命中行数: ${filtered.length}\n\n预览:\n${preview}`;
        },
        {
            name: "summarize_logs",
            description: "读取日志并按级别筛选，返回摘要和关键片段",
            schema: z.object({
                logPath: z.string().describe("日志路径，例如 ./logs/app.log"),
                level: z.enum(["all", "error", "warn", "info", "debug"]).optional(),
                maxLines: z.number().int().positive().max(5000).optional(),
            }),
        },
    );

    const retrieveKnowledgeTool = tool(
        async ({ sourceDir = "./docs", question, topK = 4, chunkSize = 1000, chunkOverlap = 150 }) => {
            const absoluteDir = path.resolve(sourceDir);
            const dirStat = await stat(absoluteDir);
            if (!dirStat.isDirectory()) {
                throw new Error(`知识库路径不是目录: ${absoluteDir}`);
            }

            const allowed = new Set([".md", ".txt", ".pdf", ".json"]);
            const files = await collectKnowledgeFiles(absoluteDir, allowed);
            if (files.length === 0) {
                return `知识库目录 ${absoluteDir} 下未找到可读文件(.md/.txt/.pdf/.json)`;
            }

            const docs = await Promise.all(
                files.map(async (filePath) => {
                    const content = (await readKnowledgeFile(filePath)).trim();
                    return {
                        pageContent: content,
                        metadata: {
                            source: path.relative(process.cwd(), filePath).replace(/\\/g, "/"),
                        },
                    };
                }),
            );

            const nonEmptyDocs = docs.filter((d) => d.pageContent.length > 0);
            if (nonEmptyDocs.length === 0) {
                return `知识库目录 ${absoluteDir} 的文件为空，无法构建检索上下文`;
            }

            const splitter = new RecursiveCharacterTextSplitter({ chunkSize, chunkOverlap });
            const chunks = await splitter.splitDocuments(nonEmptyDocs);

            const embeddings = new GoogleGenerativeAIEmbeddings({
                apiKey,
                model: "text-embedding-004",
            });

            const vectorStore = await MemoryVectorStore.fromDocuments(chunks, embeddings);
            const hits = await vectorStore.similaritySearch(question, topK);

            if (hits.length === 0) {
                return "未检索到相关上下文";
            }

            const references = hits
                .map((doc: Document, index: number) => {
                    const source = String(doc.metadata?.source ?? "unknown");
                    const snippet = doc.pageContent.replace(/\s+/g, " ").slice(0, 450);
                    return `片段${index + 1} | 来源: ${source}\n${snippet}`;
                })
                .join("\n\n");

            return [
                `知识库目录: ${absoluteDir}`,
                `扫描文件数: ${files.length}`,
                `分块数: ${chunks.length}`,
                `检索问题: ${question}`,
                "",
                references,
            ].join("\n");
        },
        {
            name: "retrieve_knowledge",
            description: "从本地知识库目录检索相关片段，为问答提供上下文",
            schema: z.object({
                sourceDir: z.string().optional().describe("知识库目录路径，默认 ./docs"),
                question: z.string().describe("用户问题"),
                topK: z.number().int().positive().max(10).optional().describe("返回片段数，默认 4"),
                chunkSize: z.number().int().positive().max(3000).optional().describe("切片大小，默认 1000"),
                chunkOverlap: z.number().int().nonnegative().max(1000).optional().describe("切片重叠，默认 150"),
            }),
        },
    );

    const documentAgent = createAgent({
        model,
        tools: [pdfToMarkdownTool],
        systemPrompt: "你是文档处理 Agent。遇到 PDF 转 Markdown 的任务时，必须调用工具执行。",
    });

    const codeAgent = createAgent({
        model,
        tools: [writeCodeTool],
        systemPrompt: "你是代码 Agent。必要时调用写文件工具将代码落盘。",
    });

    const logAgent = createAgent({
        model,
        tools: [summarizeLogTool],
        systemPrompt: "你是日志 Agent。优先提取错误根因、时间点和修复建议。",
    });

    const ragAgent = createAgent({
        model,
        tools: [retrieveKnowledgeTool],
        systemPrompt:
            "你是 RAG Agent。处理知识库问答时必须先调用 retrieve_knowledge 工具获取上下文，再基于工具结果回答；如果上下文不足要明确说明。",
    });

    const { agent, task } = parseCliArgs();
    const chosen = agent === "auto" ? routeAgent(task) : agent;

    const runner =
        chosen === "doc" ? documentAgent : chosen === "log" ? logAgent : chosen === "rag" ? ragAgent : codeAgent;

    console.log(`[Multi-Agent] 路由到: ${chosen}`);
    const result = await runner.invoke({
        messages: [{ role: "user", content: task }],
    });

    console.log("\n[Agent 输出]\n");
    console.log(extractAgentText(result));
}

const envConf: EnvConfig = {
    apiKey: 'GOOGLE_API_KEY',
};

const isDebug: boolean = process.env['DEBUG'] == 'true' || process.argv.includes('--debug');
const allowEmptyEnv: boolean = process.env['ALLOW_EMPTY_ENV'] == 'true' || process.argv.includes('--allowEmptyEnv');

if (isDebug) { console.info('Running with DEBUG flag...'); }

getEnvConfig(envConf, allowEmptyEnv || isDebug, isDebug);

main().catch((error) => {
    console.error("[致命错误]", error);
    process.exit(1);
});