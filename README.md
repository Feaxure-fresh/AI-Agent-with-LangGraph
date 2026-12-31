# 从零开始构建一个AI Agent

Title: Build An AI Agent From Scratch

这是我用 LangGraph 从零构建 AI Agent 的学习笔记。最初，我用 LangChain 的 `create_agent` 跑通了简单的一问一答。随着工具和记忆的加入，我开始关心两个问题：除了对话历史，Agent 还能从哪里获取回答所需的信息？如果第一次尝试没达到要求，它又该怎样利用这次结果继续完成任务？

带着这两个问题，我们会用 LangGraph 的 `StateGraph` 搭建一个**能结合本地文件和网络资料回答问题，并根据反馈调整执行过程的对话式 Agent**。在网页上，你可以围绕上传的文件连续提问。在图中，你可以看到信息如何在节点之间传递，以及一次检查如何让流程回到前面的节点。

读完这篇笔记，你可以学会：

1. 接入大语言模型，让 Agent 根据问题选择 Wikipedia 或网络搜索工具。
2. 用检查点和 `thread_id` 保存多轮对话，在不同会话之间切换。
3. 通过 Agent Chat UI 上传本地文件，把文件内容和用户的问题一起传给 Agent，让它依据材料作答。
4. 用 `StateGraph` 构建有环图，让检查节点把反馈写入状态，再通过条件边决定返回哪个节点、何时结束。

完整实现见 [命令行入口](main.py)、[工具定义](tool.py) 和 [LangGraph 工作流](agent_graph.py)。运行前请安装 [依赖](requirements.txt)，将 [配置模板](keys.env.example) 复制为 `keys.env` 并填写所选模型的密钥。[examples/](examples/) 保留笔记中的分步示例。

**目录**　[准备工作](#准备工作) · [功能实现](#功能实现) · [langgraph进阶](#langgraph进阶)

## 准备工作

### 1、安装packages

> [!NOTE]
> langchain新版本（v1.0+）仅支持python 3.10+，在python 3.9及以下版本安装的均是旧版本langchain（v0.3），以下代码均是基于新版本langchain构建。

<details>
<summary><strong>📦 查看 requirements.txt</strong></summary>

[requirements.txt](examples/requirements.txt#L1-L14)

</details>

### 2、选择你的大模型API

从LLM提供方的官方网站获取API key，例如OpenAI的API key获取网址如下：
https://platform.openai.com/api-keys

将API key保存至keys.env文件下：

```dotenv
LLM_PROVIDER="openai" # 需为选择的模型补充 API key
# OpenAI
# Set the OPENAI_BASE_URL to None if you want to use original OpenAI model
OPENAI_BASE_URL="None"
OPENAI_MODEL="gpt-4.1"
OPENAI_API_KEY=""
# Anthropic
ANTHROPIC_MODEL=""
ANTHROPIC_API_KEY=""
```

## 功能实现

### 1、构建agent的LLM大脑

<details>
<summary><strong>main.py · 第一步：单轮问答</strong></summary>

```python
import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

def build_llm():
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "anthropic":
        model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        return ChatAnthropic(model=model, temperature=0.2)

    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY")
    kwargs = {"model": model, "temperature": 0.2}
    if base_url and base_url.lower() != "none":
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    return ChatOpenAI(**kwargs)

def main():
    load_dotenv(dotenv_path="keys.env")

    llm = build_llm()

    query = input("Ask a question: ").strip()
    agent = create_agent(
        model=llm,
        system_prompt="You are a helpful research assistant.",
    )
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = result.get("messages", [])
    if messages:
        print(messages[-1].content)
    else:
        print("No response returned.")

if __name__ == "__main__":
    main()
```

</details>

agent.invoke相当于智能体逻辑的“启动按钮”。它接收你的输入，将其送入推理循环，并在智能体完成“思考”和使用工具后返回最终结果。

我们可以通过提供system_prompt来控制智能体处理任务的方式。如果没有提供system_prompt，智能体将直接从消息中推断任务。

<details>
<summary><strong>💬 运行示例 · What is a whale?</strong></summary>

```text
问题：What is a whale?
回答：Whales are large marine mammals that belong to the order Cetacea, which
also includes dolphins and porpoises. They are characterized by their
streamlined bodies, the absence of hair, and the presence of a thick layer of
blubber that helps insulate them in cold water...
```

</details>

### 2、为agent加入工具

LLM 智能体循环运行工具以实现目标。智能体持续运行，直到满足停止条件为止——即模型发出最终输出或达到迭代次数限制。

![react](assets/react.png)

智能体遵循 ReAct（“推理 + 行动”）模式，在简短的推理步骤和有针对性的工具调用之间交替进行，并将由此产生的观察结果输入到后续决策中，直到能够给出最终答案。

<details open>
<summary><strong>🧠 ReAct 推理与行动过程示例</strong></summary>

```text
Prompt: 确定目前最流行的无线耳机型号并确认其供货情况。
● Reasoning: “受欢迎程度是有时间限制的，我需要使用提供的搜索工具。”
● Acting: Call search_products("wireless headphones")
==============================  Tool Message ===============================
找到 5 款与“无线耳机”匹配的产品。前 5 个结果：WH-1000XM5，……
● Reasoning: “我需要先确认排名第一的商品是否有货才能回答。”
● Acting: Call check_inventory("WH-1000XM5")
==============================  Tool Message ===============================
产品 WH-1000XM5：库存 10 台
● Reasoning: “我掌握了最热门的型号及其库存状态。现在我可以回答用户的问题了。”
● Acting: 输出最终答案
===============================  AI Message ================================
我找到了10副无线耳机（型号WH-1000XM5）……
```

</details>

下面让我们为agent定义一个tool.py，支持Wiki搜索和网络搜索：

[tool.py](examples/tool.py#L1-L31)

下面我们修改构建agent时的操作，将我们构建的工具传入agent，并告诉他必要时请使用工具：

<details>
<summary><strong>main.py · 第二步：接入搜索工具</strong></summary>

```python
import os
from tool import build_tools
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

def build_llm():
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "anthropic":
        model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        return ChatAnthropic(model=model, temperature=0.2)

    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY")
    kwargs = {"model": model, "temperature": 0.2}
    if base_url and base_url.lower() != "none":
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    return ChatOpenAI(**kwargs)

def main():
    load_dotenv(dotenv_path="keys.env")

    llm = build_llm()

    query = input("Ask a question: ").strip()
    tools = build_tools()
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a helpful research assistant. Use the tools when they are useful.",
    )
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = result.get("messages", [])
    if messages:
        print(messages[-1].content)
    else:
        print("No response returned.")

if __name__ == "__main__":
    main()
```

</details>

<details>
<summary><strong>🔍 运行结果 · Wikipedia 搜索</strong></summary>

```text
问题：What is a whale?
回答：Using tool: wiki_search
Whales are a diverse group of fully aquatic placental marine mammals that
belong to the infraorder Cetacea. This group primarily includes large members,
excluding dolphins and porpoises, although from a formal perspective, dolphins
and porpoises can also be classified as whales...
```

在Wiki搜索的结果：

![whale](assets/whale.png)

</details>

<details>
<summary><strong>🌐 运行结果 · 网络搜索</strong></summary>

```text
问题：Who is Feaxure-fresh in GitHub?
回答：
Using tool: internet_search
Using tool: internet_search
Using tool: internet_search
Feaxure-fresh is a GitHub user associated with a repository called
**TL-Fault-Diagnosis-Library**. The user appears to be involved in projects
related to fault diagnosis employing transfer learning techniques...
```

</details>

### 3、为agent加入记忆

AI 应用需要记忆来跨多个交互共享上下文。在 LangGraph 中，可以添加两种类型的记忆：

- 添加短期记忆作为Agent状态（state）的一部分，以支持多轮对话。

- 添加长期记忆，用于跨会话存储用户特定数据或应用级数据。

长期记忆就像一个关于用户的“个人知识库”，即使你使用新的 thread_id 创建一个全新的线程，它仍然会被保留下来。例如，当你反复地用python跟Agent对话时，在创建一个新的会话后，即使不加强调Agent仍会默认采用python为你生成代码。

下面我们基于MemorySaver方法为Agent简单添加一个保存在内存中的短期记忆：

<details>
<summary><strong>main.py · 第三步：加入短期记忆与会话切换</strong></summary>

```python
import os
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from tool import build_tools
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

def build_llm():
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "anthropic":
        model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        return ChatAnthropic(model=model, temperature=0.2)

    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY")
    kwargs = {"model": model, "temperature": 0.2}
    if base_url and base_url.lower() != "none":
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    return ChatOpenAI(**kwargs)

def main():
    load_dotenv(dotenv_path="keys.env")

    tools = build_tools()
    llm = build_llm()

    checkpointer = MemorySaver()
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a helpful research assistant. Use the tools when they are useful.",
        checkpointer=checkpointer,
    )
    session_id = "default"
    while True:
        query = input(f"You[{session_id}]: ").strip()
        if not query:
            print("Please enter a question or type 'exit' to quit.")
            continue
        if query.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            break
        if query.startswith("/switch "):
            new_session = query.replace("/switch ", "", 1).strip()
            if not new_session:
                print("Usage: /switch <session_id>")
                continue
            session_id = new_session
            print(f"Switched to session: {session_id}")
            continue

        config = {"configurable": {"thread_id": session_id}}
        result = agent.invoke({"messages": [HumanMessage(content=query)]}, config=config)
        messages = result.get("messages", [])
        if messages:
            print(f"Assistant: {messages[-1].content}")
        else:
            print("Assistant: No response returned.")

if __name__ == "__main__":
    main()
```

</details>

当运行：

```python
result = agent.invoke({"messages": [HumanMessage(content=query)]}, config=config)
```

Agent的执行顺序：

1. 查看 config["configurable"]["thread_id"]（在本例中为 session_id，例如 "default" 或 "projectA"）。

2. 从检查点加载该 thread_id 的最后一个检查点（如果有）。该检查点包含之前回合的完整消息（以及任何其他state）。

3. 将新输入（新的 HumanMessage）与该状态合并，并运行graph。

4. 在相关步骤完成后，将新状态保存回同一 thread_id 下的检查点。

<details>
<summary><strong>💾 运行结果 · 多轮对话与会话切换</strong></summary>

```text
You[default]: Please call me Lilith.
Assistant: Of course, Lilith! How can I assist you today?
You[default]: /switch projectA
Switched to session: projectA
You[projectA]: Hi. What is my name?
Assistant: I don’t know your name yet. You haven’t told me! If you’d like, you 
can share your name, and I’ll remember it for this conversation.
You[projectA]: /switch default
Switched to session: default
You[default]: What is my name?
Assistant: Your name is Lilith.
```

</details>

### 4、为agent创建一个可交互网页

我们不需要会使用HTML自己编写网页，Agent Chat UI 为我们提供了一个对话界面，可用于与任何 LangChain Agent进行交互。

https://github.com/langchain-ai/agent-chat-ui

首先，构建一个json作为配置文件：

- dependencies: 要添加到 Python 导入路径中的路径（因为需要导入tool.py和main.py中的方法，故路径设置为当前路径）；

- env: 需要导入的environment文件；

- graphs: 要注册的graph定义。local_agent为我们注册graph的ID，agent_graph:graph代表导入agent_graph.py模块中的graph对象作为编译后的Agent。

```json
{
  "dependencies": ["."],
  "env": "keys.env",
  "graphs": {
    "local_agent": "agent_graph:graph"
  }
}
```

其次，创建agent_graph.py作为Agent的定义：

<details>
<summary><strong>agent_graph.py · 第一步：注册网页对话助手</strong></summary>

```python
from dotenv import load_dotenv
from langchain.agents import create_agent

from tool import build_tools
from main import build_llm

load_dotenv(dotenv_path="keys.env")

tools = build_tools()
llm = build_llm()

graph = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful research assistant. Use the tools when they are useful.",
)
```

</details>

最后，运行下面的命令行代码：

```bash
langgraph dev --config ./langgraph.json --host 0.0.0.0 --port 2024 --no-browser
```

在Agent Chat UI（<https://agentchat.vercel.app/>）中填入如下配置：

![config](assets/config.png)

点击 Continue 就能与我们构建于 agent_graph.py 中的 Agent 在交互界面上对话了！！

<details>
<summary><strong>🖥️ 运行结果 · Agent Chat UI 网页交互</strong></summary>

![chat](assets/chat.png)

![email](assets/email.png)

</details>

## langgraph进阶

### 1、从langchain到langgraph

#### LangChain：线性的“链”

LangChain 的核心思想是 DAG（有向无环图）。它的逻辑通常是单向流动的：输入 -> 提示词 -> 模型 -> 输出。虽然它能处理一些简单的分支，但它本质上是线性的。

痛点：当我们需要 AI 思考后发现不对、再跳回上一步重新执行（即“循环”）时，LangChain 的 `Chain` 结构会变得非常臃肿且难以维护。

#### LangGraph：循环的“图”

LangGraph 是在 LangChain 之上构建的库，它引入了状态机的概念。

循环能力（Cycles）：它允许节点之间相互指向。例如：Agent 执行任务 -> 检查结果 -> 结果不合格 -> 跳回执行步骤。

状态管理（State）：它内置了持久化状态，可以手动干预 Agent 的下一步决策，支持“人在回路中”（Human-in-the-loop）。

多智能体协作：它是目前构建多 Agent（Multi-agent）系统最理想的工具，能清晰地定义不同 Agent 之间的流转规则。

#### 基于 StateGraph 构建 Workflow

#### StateGraph定义

StateGraph 是一个带状态的有向图。它的核心特性在于其共享状态 (Shared State)：图中所有的节点都会读取并更新同一个状态对象。

- 状态 (State)：通常是一个 Python 的 TypedDict 或 Pydantic 方法，记录了任务执行过程中的所有信息（如用户输入、AI 生成的中间结果、工具调用历史等）。

- 节点 (Nodes)：执行具体逻辑的函数（比如调用 LLM、查询数据库）。

- 边 (Edges)：定义节点之间的流转方向（比如 A 执行完必须去 B，或者根据条件决定去 B 还是 C）。

#### 建graph步骤

**第一步：定义状态**

```python
from langgraph.graph.message import MessagesState
# MessagesState is a TypedDict that defines:
# {
#   使用  Annotated 告诉  Graph 如何合并新消息（比如：追加而不是覆盖）
#   "messages": Annotated[list[AnyMessage], add_messages]
# }
```

MessagesState 是一种特殊的 LangGraph 状态，它保存一个带注释的消息列表，并使用 add_messages 函数来管理这些消息。该列表可以包含来自用户、AI助手甚至工具的消息。

**第二步：定义节点**

节点就是普通的函数，它接收 state，处理后返回要更新的字段。

```python
def process_file_attachments(state: Annotated[dict, add_messages]):
    # Process state
    return {"messages": processed_messages}  # Returns state update
```

**第三步：构建图**

<details>
<summary><strong>构建图 · 从文件处理节点到 Agent 节点</strong></summary>

```python
# Create the Graph
workflow = StateGraph(MessagesState)
# Add Nodes to the Graph
workflow.add_node("process_files", process_file_attachments)
workflow.add_node("agent", invoke_agent)
# Define the Flow (Edges)
workflow.set_entry_point("process_files")  # Where to start
workflow.add_edge("process_files", "agent")  # Linear flow
workflow.add_edge("agent", END)  # End the workflow
```

</details>

**第四步：编译与执行**

```python
graph = workflow.compile()  # Creates an executable graph
```

### 2、上传文件解析

#### 早期/拼接式多模态模型

处理流程：

- 特征提取 (Feature Extraction)：系统使用一个已经训练好的独立模型（如 CLIP 处理图像，Whisper 处理音频）来扫描文件。这些编码器会将图片或音频转化成一串高维向量（Embedding）。

- 文本化载入：在极少数更简单的系统中，会先用一个模型生成“文字描述”（如：图中有一只猫），然后把这段文字塞进 Prompt 传给 LLM。

- 模态桥接 (Projection Layer)：既然 LLM 只懂文本向量，系统会通过一个名为 Projector（连接层，通常是一个简单的线性层或微型神经网络），将图像向量“翻译”成 LLM 能听懂的伪文本向量（Visual Tokens）。

- 最终推理：LLM 将这些经过翻译的“视觉标记”当作特殊的文本，连同提问一起处理。

#### 现代原生多模态模型

处理流程：

- 直接标记化 (Native Tokenization)：图像不再提取抽象特征，而是将图像切成 16x16 的小块（Patches），直接通过 Vision Transformer 转换成视觉 Token。

- 交织输入 (Interleaved Input)：所有的 Token（文字的、图像的、音频的）被扔进同一个 Transformer 序列中。模型在处理时，注意力机制（Attention）会同时计算“文本”和“像素块”之间的相互关系。

- 原生理解：它能直接“看到”图片中物体的空间位置（坐标），或者“听到”声音里的情绪波动，因为这些信息在 Token 化阶段就被保留并被模型直接感知。

训练方法：端到端（End-to-End）

- 交织数据训练 (Interleaved Pre-training)：模型在预训练阶段就会阅读大量的“图文混排”网页、带有字幕的视频。

- 统一预测目标 (Unified Next-Token Prediction)：训练目标不再仅仅是“预测下一个词”，而是“预测序列中的下一个 Token”。这个 Token 可能是一个字，也可能是一个像素块。

- 目标：通过这种训练，模型学会了图像 Token 和文本 Token 之间的天然联系（例如：看到“太阳”这个词，它脑子里的神经元反应和看到“黄色圆形像素块”的反应是高度一致的）。

- 多模态联合优化：与拼接式不同，原生模型在训练时通常不冻结任何部分。这意味着在学习看图的过程中，它的语言能力也会发生微妙的进化，从而实现更深层的“理解”。

#### langgraph实现

用户在网页上上传本地文件后，Agent 怎样才能结合文件内容回答问题？这里以 PDF 为例，在 `agent_graph.py` 中增加一个文件处理节点，先提取附件中的文字，再把它和用户的问题一起传给模型。

<details>
<summary><strong>agent_graph.py · 第二步：读取 PDF 并调用 Agent</strong></summary>

```python
import base64
import io
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import MessagesState, add_messages
from pypdf import PdfReader
from typing import Annotated

from tool import build_tools
from main import build_llm

load_dotenv(dotenv_path="keys.env")

tools = build_tools()
llm = build_llm()


def _read_pdf_from_base64(data_b64: str, filename: str = "document.pdf") -> str:
    """Extract text from PDF sent as base64 (agent-chat-ui format)."""
    try:
        data = base64.b64decode(data_b64)
        reader = PdfReader(io.BytesIO(data))
        parts = []
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                parts.append(f"--- Page {i} ---\n{text}")
        return "\n\n".join(parts) if parts else "[No text could be extracted from the PDF.]"
    except Exception as e:
        return f"[Error reading PDF {filename}: {str(e)}]"


def process_file_attachments(state: Annotated[dict, add_messages]):
    """Process PDF attachments from base64: extract content and replace file blocks with text."""
    messages = state.get("messages", [])
    processed_messages = []

    for message in messages:
        if not isinstance(message, HumanMessage) or not isinstance(message.content, list):
            processed_messages.append(message)
            continue

        text_parts = []
        pdf_parts = []
        needs_processing = False

        for block in message.content:
            if not isinstance(block, dict):
                continue

            block_type = block.get("type", "")
            if block_type == "text":
                if t := block.get("text"):
                    text_parts.append(str(t))
            elif block_type == "file":
                data_b64 = block.get("data")
                mime = block.get("mimeType", block.get("mime_type", "")) or ""
                filename = (block.get("metadata") or {}).get("filename") or (block.get("metadata") or {}).get("name") or "document.pdf"

                if isinstance(data_b64, str) and "pdf" in mime.lower():
                    needs_processing = True
                    pdf_parts.append(f"\n\n[PDF Content from {filename}]:\n{_read_pdf_from_base64(data_b64, filename)}")
                # Skip non-PDF files silently

        if needs_processing:
            combined = "".join(text_parts) + "".join(pdf_parts)
            processed_messages.append(HumanMessage(content=combined, id=getattr(message, "id", None)))
        else:
            processed_messages.append(message)

    return {"messages": processed_messages}


# Create the base agent
base_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful research assistant. Use the tools when they are useful. When PDF files are uploaded, their content will be automatically extracted and included in the conversation.",
)

# Create a wrapper function to invoke the agent
def invoke_agent(state: Annotated[dict, add_messages]):
    """Invoke the base agent with the processed messages."""
    result = base_agent.invoke(state)
    return result

# Create a wrapper graph that processes file attachments first
workflow = StateGraph(MessagesState)

# Add node to process file attachments
workflow.add_node("process_files", process_file_attachments)
# Add the agent invocation as a node
workflow.add_node("agent", invoke_agent)

# Set entry point
workflow.set_entry_point("process_files")
# After processing files, go to agent
workflow.add_edge("process_files", "agent")
# Agent returns the result with messages
workflow.add_edge("agent", END)

# Compile the graph
graph = workflow.compile()
```

</details>

entry point：entry point是图启动时运行的第一个或几个节点。可以使用虚拟 START 节点的 add_edge 方法将节点添加到要执行的第一个节点，从而指定进入图的位置：

```python
from langgraph.graph import START

graph.add_edge(START, "node_a")
```

<details>
<summary><strong>📄 运行结果 · PDF 文件解析</strong></summary>

Query:

![query](assets/query.png)

Answer:

![pdf](assets/pdf.png)

![answer](assets/answer.png)

</details>

### 3、构建有环graph

前面的图从文件处理一路走到模型生成，回答一旦生成，流程就结束了。现在我们给图加一条回到 `agent` 的边，让上一次的执行结果也能参与下一次生成。

这里用字数要求来演示这个回路。`check_length` 检查回答的长度，如果还没达标，就把调整提示写入状态。条件边根据检查结果决定是回到 `agent` 再试一次，还是结束流程。

![process_files → agent → check_length，continue 从右侧返回 agent，end 退出到 END](assets/agent-loop.svg)

下面我们来实现check_length方法：

下面三个折叠块都是对上一版 `agent_graph.py` 的局部修改。先把新增的导入放到文件顶部，再把检查函数放在创建 `workflow` 之前。

<details>
<summary><strong>agent_graph.py · 第三步：添加字数检查与调整提示</strong></summary>

```python
import re
import uuid
from typing import Optional, Tuple
from langchain_core.messages import AIMessage, ToolMessage

def _is_chinese(text: str) -> bool:
    """Check if text contains Chinese characters."""
    if not text:
        return False
    # Check for Chinese characters (CJK Unified Ideographs)
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]+')
    return bool(chinese_pattern.search(text))

def _extract_length_requirement(text: str) -> Optional[Tuple[str, int]]:
    """
    Extract length requirement from Chinese text.
    Returns tuple (comparison_type, length) or None.
    comparison_type: 'less' (<), 'greater' (>), 'less_equal' (<=), 'greater_equal' (>=)
    """
    if not text:
        return None

    # Patterns to match: " 小于 100 字 ", " 大于 50 字 ", " 不超过 100 字 ", " 不少于 50 字 ", etc.
    patterns = [
        (r'小于(\d+)字', 'less'),
        (r'少于(\d+)字', 'less'),
        (r'不超过(\d+)字', 'less_equal'),
        (r'不大于(\d+)字', 'less_equal'),
        (r'大于(\d+)字', 'greater'),
        (r'多于(\d+)字', 'greater'),
        (r'不少于(\d+)字', 'greater_equal'),
        (r'不小于(\d+)字', 'greater_equal'),
        (r'等于(\d+)字', 'equal'),
        (r'(\d+)字以内', 'less_equal'),
        (r'(\d+)字以上', 'greater_equal'),
    ]

    for pattern, comp_type in patterns:
        match = re.search(pattern, text)
        if match:
            length = int(match.group(1))
            return (comp_type, length)

    return None

def _check_length(content: str, requirement: Tuple[str, int]) -> Tuple[bool, str]:
    """
    Check if content length meets requirement.
    Returns (meets_requirement, adjustment_prompt)
    """
    comp_type, target_length = requirement
    actual_length = len(content)

    meets = False
    if comp_type == 'less':
        meets = actual_length < target_length
    elif comp_type == 'less_equal':
        meets = actual_length <= target_length
    elif comp_type == 'greater':
        meets = actual_length > target_length
    elif comp_type == 'greater_equal':
        meets = actual_length >= target_length
    elif comp_type == 'equal':
        meets = actual_length == target_length

    if meets:
        return (True, "")

    # Generate explicit adjustment prompt based on comp_type
    if comp_type == 'less':
        return (False, f" 请使用小于 {target_length} 字 ")
    elif comp_type == 'less_equal':
        return (False, f" 请使用不超过 {target_length} 字 ")
    elif comp_type == 'greater':
        return (False, f" 请使用大于 {target_length} 字 ")
    elif comp_type == 'greater_equal':
        return (False, f" 请使用不少于 {target_length} 字 ")
    elif comp_type == 'equal':
        return (False, f" 请使用等于 {target_length} 字 ")
    else:
        return (False, " 请调整回答长度 ")

def check_length(state: Annotated[dict, add_messages]):
    """
    Check if the last AI message meets length requirements.
    Only checks Chinese content. If not Chinese, returns as-is.
    Accumulates debug_info and hides intermediate responses.
    """
    messages = state.get("messages", [])

    # Count adjustment attempts - look for explicit prompts like " 请使用不少于 100 字 "
    adjustment_count = sum(1 for msg in messages
                          if isinstance(msg, HumanMessage) and
                          isinstance(msg.content, str) and
                          (" 请使用" in msg.content and " 字 " in msg.content))

    # Maximum retry limit to prevent infinite loops
    MAX_RETRIES = 5

    # Find the last AI message
    last_ai_message = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            last_ai_message = msg
            break

    if not last_ai_message:
        # No AI message yet, proceed to agent
        return state

    # Extract content from last AI message
    content = last_ai_message.content
    if isinstance(content, list):
        # Extract text from content list
        text_content = ""
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_content += str(block.get("text", ""))
            elif isinstance(block, str):
                text_content += block
        content = text_content
    else:
        content = str(content)

    # Remove any existing debug_info from content (in case of retries)
    # Split by debug_info marker to get clean content
    if " 🔍  [ 长度检查调试信息 ]" in content:
        parts = content.split(" 🔍  [ 长度检查调试信息 ]")
        content = parts[0].strip()

    # Check if content is Chinese
    if not _is_chinese(content):
        # Not Chinese, return as-is
        return state

    # Find length requirement from human messages (skip adjustment prompts)
    length_requirement = None
    original_user_message = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            msg_content = msg.content
            if isinstance(msg_content, list):
                text_content = ""
                for block in msg_content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_content += str(block.get("text", ""))
                    elif isinstance(block, str):
                        text_content += block
                msg_content = text_content
            else:
                msg_content = str(msg_content)

            # Skip adjustment prompts
            if " 请使用" in msg_content and " 字 " in msg_content:
                continue

            requirement = _extract_length_requirement(msg_content)
            if requirement:
                length_requirement = requirement
                original_user_message = msg
                break

    if not length_requirement:
        # No length requirement found, return as-is
        return state

    # Check length
    meets_requirement, adjustment_prompt = _check_length(content, length_requirement)

    # Prepare debugging information
    comp_type, target_length = length_requirement
    current_length = len(content)
    attempt_number = adjustment_count + 1

    # Format requirement description
    req_desc = {
        'less': f' 小于 {target_length} 字 ',
        'less_equal': f' 不超过 {target_length} 字 ',
        'greater': f' 大于 {target_length} 字 ',
        'greater_equal': f' 不少于 {target_length} 字 ',
        'equal': f' 等于 {target_length} 字 '
    }.get(comp_type, f'{comp_type} {target_length} 字 ')

    # Create debugging info string (compact format)
    debug_info = f" 🔍  [ 长度检查调试信息 ] 检查次数 : 第  {attempt_number} 次 当前回答长度 : {current_length} 字  目标要求 : {req_desc} 状态 : {'✓ 符合要求 ' if meets_requirement else '✗ 需要调整 '}"
    if not meets_requirement:
        debug_info += f" 调整指令 : {adjustment_prompt}"
    debug_info += "\n"

    # Check if we've reached max retries or requirement is met
    is_final = meets_requirement or adjustment_count >= MAX_RETRIES

    if is_final:
        # This is the final check - collect all debug_info and create final message
        all_debug_info = []
        all_ai_contents = []

        # Collect debug_info and clean content from all AI messages
        for msg in messages:
            if isinstance(msg, AIMessage):
                msg_content = str(msg.content)

                # Extract clean content (remove debug_info if present)
                if " 🔍  [ 长度检查调试信息 ]" in msg_content:
                    parts = msg_content.split(" 🔍  [ 长度检查调试信息 ]")
                    clean_content = parts[0].strip()
                    # Extract debug_info
                    for part in parts[1:]:
                        debug_line = " 🔍  [ 长度检查调试信息 ]" + part.split("\n")[0]
                        all_debug_info.append(debug_line)
                else:
                    clean_content = msg_content.strip()

                # Store clean content (we'll use the last one)
                if clean_content:
                    all_ai_contents.append(clean_content)

        # Add current debug_info
        all_debug_info.append(debug_info.strip())

        # Use the last clean content (or current content if no previous ones)
        final_clean_content = content if not all_ai_contents else all_ai_contents[-1]

        # Build final messages list: ONLY keep original user message
        # Filter out ALL intermediate messages (AI responses, adjustment prompts, etc.)
        final_messages = []

        # Find and keep ONLY the original user message (the one with length requirement)
        for msg in messages:
            # Skip any message with do-not-render- prefix
            msg_id = getattr(msg, 'id', None) or ''
            if msg_id.startswith('do-not-render-'):
                continue

            # Keep ONLY the original user message (not adjustment prompts)
            if isinstance(msg, HumanMessage):
                msg_content = str(msg.content)
                if not (" 请使用" in msg_content and " 字 " in msg_content):
                    final_messages.append(msg)
                    break  # Only keep the first original user message
            # Skip ALL AI messages - they'll be replaced by final one
            elif isinstance(msg, AIMessage):
                continue
            # Skip ToolMessages - we'll add our own
            elif isinstance(msg, ToolMessage):
                continue

        # Create tool call structure for debug info to display as Tool Result
        tool_call_id = f"call_{uuid.uuid4().hex[:12]}"

        # Create AIMessage with tool_call for length_check
        # This will show as a tool call in the UI
        ai_with_tool_call = AIMessage(
            content="",
            tool_calls=[{
                "id": tool_call_id,
                "name": "length_check",
                "args": {}
            }]
        )
        final_messages.append(ai_with_tool_call)

        # Create ToolMessage for debug info (will show as Tool Result in UI)
        debug_tool_result = "\n".join(all_debug_info)
        tool_message = ToolMessage(
            content=debug_tool_result,
            tool_call_id=tool_call_id,
            name="length_check"
        )
        final_messages.append(tool_message)

        # Add final AI message with clean content only
        final_messages.append(AIMessage(content=final_clean_content))

        return {"messages": final_messages}
    else:
        # Not final yet - hide intermediate messages and store debug_info
        updated_messages = []

        for msg in messages:
            # Replace the last AI message with a hidden version that includes debug_info
            if msg == last_ai_message:
                # Store debug_info appended to the message for later collection
                if isinstance(msg.content, str):
                    updated_content = msg.content + debug_info
                elif isinstance(msg.content, list):
                    updated_content = list(msg.content)
                    updated_content.append({"type": "text", "text": debug_info})
                else:
                    updated_content = str(msg.content) + debug_info

                # Hide intermediate AI message from UI by prefixing ID
                msg_id = getattr(msg, 'id', None) or f"ai-{uuid.uuid4().hex[:12]}"
                hidden_id = f"do-not-render-{msg_id}"
                # Replace the message with hidden version
                updated_messages.append(AIMessage(content=updated_content, id=hidden_id))
            else:
                # Keep other messages as-is, but also hide any that already have the prefix
                updated_messages.append(msg)

        # Add adjustment prompt - hide it from UI by prefixing ID
        adjustment_msg = HumanMessage(content=adjustment_prompt)
        adjustment_msg_id = getattr(adjustment_msg, 'id', None) or f"human-{uuid.uuid4().hex[:12]}"
        adjustment_msg.id = f"do-not-render-{adjustment_msg_id}"
        updated_messages.append(adjustment_msg)

        return {"messages": updated_messages}
```

</details>

1. 统计调整尝试次数（跟踪重试次数）
2. 查找最后一条 AI 消息
3. 检查内容是否为中文（如果不是中文则跳过）
4. 通过字符串匹配从用户消息中提取长度要求（例如，“等于 25 字”）
5. 比较实际长度与目标长度
6. 生成调试信息（尝试次数、当前长度、目标长度、状态）

下面需要基于当前调试信息state构建决策点，判断是否要继续循环，修改graph的workflow以构建环：

将上一版的 `workflow.add_edge("agent", END)` 替换为下面的代码，保留最后的 `graph = workflow.compile()`。

<details>
<summary><strong>agent_graph.py · 第四步：根据检查结果重试或结束</strong></summary>

```python
def should_continue(state: Annotated[dict, add_messages]) -> str:
    """
    Determine if we should continue looping or end.
    Checks if the last message is a HumanMessage with explicit adjustment prompt
    that was added by check_length (i.e., comes right after an AIMessage).
    """
    messages = state.get("messages", [])
    if not messages or len(messages) < 2:
        return "end"

    last_message = messages[-1]
    second_last_message = messages[-2]

    # Check if last message is an explicit adjustment prompt and second last is an AI message
    # This indicates check_length added the adjustment prompt
    if isinstance(last_message, HumanMessage) and isinstance(second_last_message, AIMessage):
        content = last_message.content
        if isinstance(content, str):
            # Check if it's an explicit adjustment prompt (e.g., " 请使用不少于 100 字 ")
            if " 请使用" in content and " 字 " in content:
                return "continue"

    return "end"

# Add length check node
workflow.add_node("check_length", check_length)
workflow.add_edge("agent", "check_length")

# Conditional edge: continue to agent if adjustment needed, otherwise end
workflow.add_conditional_edges(
    "check_length",
    should_continue,
    {
        "continue": "agent",
        "end": END,
    }
)
```

</details>

决策点should_continue：

如果满足要求或达到最大重试次数 → 最终状态

步骤 a：收集所有尝试的调试信息

步骤 b：创建用于调试显示的工具调用结构

步骤 c：构建最终响应，返回最终状态

如果未满足要求 → 继续循环

步骤 a：将调试信息存储在隐藏消息中

步骤 b：添加带有 do-not-render-prefix 的调整提示（例如，“请使用等于 25 个字”）

步骤 c：返回状态以进行下一次迭代

此外，add_conditional_edges启用基于state的动态路线。

下面调整agent调用的后处理，隐藏prompt调整过程的HumanMessage和中间的不符合要求的AIMessage，将debug信息置于Tool Result中，使得chat用户界面更简洁专业：

<details>
<summary><strong>agent_graph.py · 第五步：替换 invoke_agent，隐藏中间消息</strong></summary>

```python
# Create a wrapper function to invoke the agent
def invoke_agent(state: Annotated[dict, add_messages]):
    """Invoke the base agent with the processed messages."""
    result = base_agent.invoke(state)

    # Immediately hide AI messages if there's a length requirement
    # This prevents them from showing in the UI before check_length processes them
    messages = result.get("messages", [])
    has_length_requirement = False

    # Check if any human message has a length requirement
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            msg_content = msg.content
            if isinstance(msg_content, list):
                text_content = ""
                for block in msg_content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_content += str(block.get("text", ""))
                    elif isinstance(block, str):
                        text_content += block
                msg_content = text_content
            else:
                msg_content = str(msg_content)

            # Skip adjustment prompts
            if " 请使用" in str(msg_content) and " 字 " in str(msg_content):
                continue

            if _extract_length_requirement(str(msg_content)):
                has_length_requirement = True
                break

    # If there's a length requirement, hide ALL AI messages immediately
    # check_length will decide which ones to show in the final state
    if has_length_requirement:
        updated_messages = []
        for msg in messages:
            if isinstance(msg, AIMessage):
                # Hide all AI messages - check_length will add the final one
                msg_id = getattr(msg, 'id', None) or f"ai-{uuid.uuid4().hex[:12]}"
                hidden_id = f"do-not-render-{msg_id}"
                # Preserve all attributes
                hidden_msg = AIMessage(
                    content=msg.content,
                    id=hidden_id,
                    tool_calls=getattr(msg, 'tool_calls', None),
                    response_metadata=getattr(msg, 'response_metadata', None)
                )
                updated_messages.append(hidden_msg)
            else:
                updated_messages.append(msg)
        return {"messages": updated_messages}

    return result
```

</details>

<details>
<summary><strong>🔄 运行结果 · 字数检查与自动调整</strong></summary>

![length](assets/length.png)

</details>
