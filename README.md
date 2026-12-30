# 从零开始构建一个AI Agent

Title: Build An AI Agent From Scratch

**目录**　[准备工作](#准备工作) · [功能实现](#功能实现) · [langgraph进阶](#langgraph进阶) · [附件](#附件)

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

[main.py](examples/main.py#L1-L41)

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

[with_tools.py](examples/with_tools.py#L1-L9)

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

[memory.py](examples/memory.py#L1-L38)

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

- dependencies: 要添加到 Python 导入路径中的路径（因为需要导入tools.py和main.py中的方法，故路径设置为当前路径）；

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

[agent_graph.py](examples/agent_graph.py#L1-L16)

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

[workflow.py](examples/workflow.py#L1-L9)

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

下面我们修改agent_graph.py，使其支持读取传入的pdf文件，并将内容与prompt一起输入到LLM中：

[pdf_graph.py](examples/pdf_graph.py#L1-L105)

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

下面我们为Agent加入一个loop，例如加入一个check_length方法用以检测Agent返回的字数，如果字数不符合要求，则修改提示词让Agent重新生成，直到符合要求：

![process_files → agent → check_length，continue 从右侧返回 agent，end 退出到 END](assets/agent-loop.svg)

下面我们来实现check_length方法：

[check_length.py](examples/check_length.py#L1-L302)

1. 统计调整尝试次数（跟踪重试次数）
2. 查找最后一条 AI 消息
3. 检查内容是否为中文（如果不是中文则跳过）
4. 通过字符串匹配从用户消息中提取长度要求（例如，“等于 25 字”）
5. 比较实际长度与目标长度
6. 生成调试信息（尝试次数、当前长度、目标长度、状态）

下面需要基于当前调试信息state构建决策点，判断是否要继续循环，修改graph的workflow以构建环：

[route.py](examples/route.py#L1-L37)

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

[postprocess.py](examples/postprocess.py#L1-L55)

<details>
<summary><strong>🔄 运行结果 · 字数检查与自动调整</strong></summary>

![length](assets/length.png)

</details>

## 附件

代码库链接：[AI-Agent-with-LangGraph](./)
