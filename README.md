# langchain-demo

LangChain 多 Agent 示例，支持文档处理、代码生成、日志分析和本地知识库 RAG 检索问答。

## 环境变量

- `GOOGLE_API_KEY`: Gemini API Key
- `apiKey`: 当前程序读取的环境变量名（建议将其映射到 `GOOGLE_API_KEY`）

## 运行

`npm run start -- --agent rag --task "基于 ./docs 回答：项目里如何做日志分析？"`

也可以使用自动路由：

`npm run start -- --task "请在知识库里检索并回答这个问题：xxx"`

## Agent 类型

- `doc`: PDF 转 Markdown
- `code`: 代码生成与写文件
- `log`: 日志摘要与问题定位
- `rag`: 本地知识库检索增强问答
- `auto`: 根据任务内容自动路由

## RAG 知识库目录

RAG 默认读取 `./docs` 目录，递归扫描以下文件类型：

- `.md`
- `.txt`
- `.pdf`
- `.json`

如果知识库目录不存在或为空，RAG Agent 会返回明确错误信息。
