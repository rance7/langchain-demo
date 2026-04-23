import * as z from "zod";
import { createAgent, initChatModel, tool } from "langchain";
import { ProxyAgent, fetch as undiciFetch, setGlobalDispatcher } from "undici";

const apiKey = "";
const proxyUrl = "http://127.0.0.1:7890";

// 全局代理：拦截所有原生 fetch（包括 LangChain 内部的 Gemini API 请求）
setGlobalDispatcher(new ProxyAgent(proxyUrl));
console.log(`[代理] 已设置全局代理: ${proxyUrl}`);

// 检查网络连通性
async function checkNetworkConnectivity(): Promise<boolean> {
    console.log("[网络检查] 正在检查网络连通性...");
    console.log(`[网络检查] 使用代理: ${proxyUrl}`);

    try {
        const dispatcher = new ProxyAgent(proxyUrl);

        const response = await undiciFetch("https://www.google.com", {
            dispatcher,
            signal: AbortSignal.timeout(10000),
        });

        // Google 通常会返回 200 或 301 重定向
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
        // 打印根本原因
        let cause = error.cause;
        while (cause) {
            console.error(`[网络检查] 原因: ${cause.message ?? cause}`);
            cause = cause.cause;
        }
        return false;
    }
}

// 主程序
async function main() {
    // 先检查网络连通性
    const isConnected = await checkNetworkConnectivity();

    if (!isConnected) {
        console.error("[错误] 网络不通, 程序终止");
        process.exit(1);
    }

    console.log("\n[进程] 网络连通, 继续执行 LangChain 代理...\n");

    const getWeather = tool(
        ({ city }) => `${city} 天气总是晴朗！`,
        {
            name: "get_weather",
            description: "获取指定城市的天气",
            schema: z.object({
                city: z.string(),
            }),
        },
    );

    console.log("[LangChain] 初始化 Google GenAI 模型...");
    const model = await initChatModel("google-genai:gemini-2.0-flash", {
        apiKey,
    });
    console.log("[LangChain] 模型初始化成功!");

    console.log("[LangChain] 创建代理...");
    const agent = createAgent({
        model: model,
        tools: [getWeather],
    });
    console.log("[LangChain] 代理创建成功!\n");

    console.log("[LangChain] 开始调用代理...");
    const result = await agent.invoke({
        messages: [{ role: "user", content: "上海市闵行区天气如何？" }],
    });

    console.log("\n[LangChain] 代理响应:");
    console.log(result);
}

// 执行主程序
main().catch((error) => {
    console.error("[致命错误]", error);
    process.exit(1);
});