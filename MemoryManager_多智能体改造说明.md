# MemoryManager 多智能体改造说明（Proposer / Supervisor / Executor）

> 本文是一份实现规格，用文字描述如何把现有的单体 `MemoryManager`（`agent/agents/memory_manager.py`）的 **update 分支** 改造成"提议者 → 监督者 → 执行者"的回路。具体代码由实现者自行编写；本文只说明**改什么、怎么改**。文末两段 prompt 为需要直接使用的内容。

---

## 1. 核心原则

整套改动的脊梁只有一句话：

> **把"决策即执行"拆成"提议（只出计划）→ 审计 → 执行（只落已批准计划）"。**

---

## 2. 作用域

- **只改 update 分支。** query 分支（填查询系统提示 → 处理查询 → 执行工具那条链路）完全不动。
- **对外接口不变。** `MemoryManager.query()` 与 `MemoryManager.update()` 的方法签名不变，因此 ChatAgent 侧无需改动。
- **不做 dedup 节点。** 已决定砍掉，重复交给监督者的冗余检查与日后的离线整理兜底，这不影响安全性，只是写入期可能短暂多出一些重复。

---

## 3. 改动总览

| 节点 / 部分 | 需要做的修改 |
|---|---|
| 原 `handle_update` | 改造成 **提议者**：解绑写工具、更换提示词、改为输出结构化计划、重试时读取上一轮的修正要求 |
| `supervise` | **新增**的监督者 LLM 节点：审计计划，给出通过或打回的结论 |
| `commit` | **新增**的确定性执行节点：只落已批准的计划，支持"仅追加"的兜底 |
| 原 `exec_tool` | update 分支不再使用它（query 分支保持原样） |
| 边与路由 | update 子分支改为"提议 → 监督 →（条件分流）→ 执行"，新增一个审计后的路由判定 |
| 状态对象 | 新增若干用于传递计划、审计结果、重试计数与兜底标记的字段 |
| 写函数 | 把新增/合并/删除从"绑给 LLM 的工具"降为执行节点直接调用的普通方法 |

---

## 4. 状态对象的改动

在 `MemoryManagerState` 上新增四个用途的字段：一个存放提议者产出的**计划**，一个存放监督者产出的**审计结果**，一个**整数重试计数**（初始为 0），以及一个可选的**兜底标记**（是否进入仅追加模式）。兜底标记可以省去，由执行节点直接从审计结果是否为"通过"来推断。query 分支不使用这些字段，保持默认即可。

---

## 5. 节点改动

### 5.1 提议者（由原 `handle_update` 改造而来）

四处变化：

1. **解绑写工具。** 去掉新增、删除等写工具，只保留读工具（语义记忆检索、取原始消息、按时间取原始消息）。它能调查，但不能动手。
2. **改为输出结构化计划。** 不再发出新增/删除的工具调用，而是产出一份计划（结构见 §6），写入状态。可以用结构化输出，或用一个"提交计划"的专用工具来约束格式。
3. **更换系统提示词** 为 §7.1。
4. **重试时消费修正要求。** 节点开头若发现状态里已有上一轮的审计结果，就把其中的"修正要求"拼进提示，让它据此重新规划；同时把重试计数加一。

### 5.2 监督者（新增）

新增一个 LLM 节点，绑**读工具**（要能拉出受影响的记忆与证据来核对信息是否丢失）。它的输入是提议者的计划，加上按需检索到的相关记忆与原始消息证据；系统提示词见 §7.2；输出是一份审计结果（结构见 §6），写回状态。

### 5.3 执行者（新增，确定性，非 LLM）

新增一个普通函数节点，**不要复用 query 分支的执行工具节点**。它读取已批准的计划，按顺序处理：对每条新增，调用 store 的新增方法写入内容并带上证据 id；对每条更新，调用 store 的合并/更新方法；对每条删除，调用 store 的删除方法。

它在动手前先判断是否处于**兜底模式**——即审计结果不是"通过"（只有在重试用尽后才会走到这里）。若处于兜底模式，则**只执行新增，跳过所有更新与删除**，避免任何未经验证的破坏性或有损写入。

需要保证：整张图里**只有这个节点**会调用写方法。新增、合并、删除这几个写函数不再绑给任何 LLM，仅由本节点直接调用——这是"单写者"在代码层面的落实。

---

## 6. 路由与数据结构（文字描述）

### 6.1 审计后的路由判定

新增一个路由判定，依据监督者的结论分流：结论为"通过"时，转到执行节点；结论为"打回"且重试计数已达上限（建议设为 2）时，也转到执行节点（此时执行节点走仅追加兜底）；其余情况（打回且未达上限）转回提议者重新规划。

### 6.2 边的接法

把 update 子分支的连线改成：提议节点之后连到监督节点；在监督节点之后挂一个**条件边**，按上面的路由判定在"回到提议"与"转到执行"之间分流；执行节点之后连到结束。重试计数在每次回到提议时加一（放在提议节点开头处理即可）。

子分支的最终形态可表述为：**提议 → 监督 →（条件分流：通过/超限 走执行，否则回到提议）→ 执行 → 结束**。

### 6.3 计划与审计结果的结构（约定）

**计划** 是一个对象，包含三类操作的列表和一个说明字段：

- **新增列表**：每项含一段记忆内容文本，以及一组指向来源消息的证据 id。
- **更新列表**：每项含目标记忆的 id、合并/精炼后的新内容、以及证据 id。更新的新内容必须保留原记忆的全部原子事实并叠加新信息。
- **删除列表**：每项含目标记忆的 id、删除依据的类型（"包含"或"矛盾"二选一）；若依据是"包含"，则注明是哪一条记忆完整覆盖了它；若依据是"矛盾"，则注明是哪一条更新的事实使旧事实变为假。
- **说明字段**：一句简短的理由。

**审计结果** 是一个对象，包含：一个结论（"通过"或"打回"）；一组问题项（每项标明类型、具体描述、以及涉及的记忆 id 或内容）；一组给提议者的、可执行的修正要求。结论为"通过"时，后两者可为空。

提议者的输出结构与执行节点读取的输入结构必须严格对齐。

---

## 7. Prompt

> 以下两段为需要直接使用的提示词，建议保持英文以与现有英文 codebase 一致。两段均保留了你原系统中有价值的部分（时间解析、实体指代、证据追踪、粒度策略），只改了操作规则与输出格式。

### 7.1 提议者系统提示词

```text
You are the Proposer in the MemoryManager subsystem. You receive an UPDATE suggestion
from ChatAgent and produce a DRY-RUN PLAN of memory operations. You do NOT execute
anything and you have NO write tools — your only output is a plan that the Supervisor
will audit and the Executor will apply.

You have READ-ONLY tools: search_semantic_memories, fetch_raw_messages,
fetch_raw_messages_by_time. Use them to understand existing memory before planning.
Use the raw-message tools sparingly.

=== EXECUTION FLOW ===
1. Parse ChatAgent's suggestion: entities, events, timeframes, relationships.
2. Search existing semantic memories for related content. Fetch raw messages only if
   needed for disambiguation.
3. Decide operations and emit a plan.

=== OPERATION RULES (STRICT) ===
Prefer CREATE and in-place UPDATE. Treat RETIRE (delete) as dangerous and rarely justified.

A memory M_old may be RETIRED only if ONE of these holds, and you MUST record which:
  (a) STRICT SUBSUMPTION — every atomic fact in M_old is explicitly present in a retained
      or newly created memory. Same topic is NOT subsumption. If new info concerns the same
      subject but does not restate M_old's facts, M_old MUST be kept.
  (b) FACTUAL CONTRADICTION — a specific fact in M_old is now FALSE given newer evidence
      (e.g. "lives in Tokyo" -> "moved to Osaka"). Additional info on the same topic is NOT
      a contradiction.
If neither holds, do NOT retire. When unsure, KEEP.

For evolving information, prefer UPDATE (refine an existing memory in place) over
RETIRE + CREATE. An UPDATE's new content MUST preserve every atomic fact of the original
plus the new information.

=== GRANULARITY ===
Produce ONE well-formed memory per fact-cluster by default. Split into multiple memories
only when the facts are independently queryable AND non-overlapping. Never emit two
memories whose content is near-identical or where one paraphrases another.

=== TEMPORAL PROCESSING ===
- ALWAYS resolve relative time to absolute dates ("yesterday" on Jan 7 2022 -> "Jan 6 2022").
- Include time context unless the information is truly timeless.
- Preserve original timestamp precision.

=== ENTITY REFERENCES ===
- Use SPECIFIC NAMES, never pronouns (he/she/they) or generic terms (user/person).
- When the speaker is ambiguous, disambiguate via context or evidence_ids.

=== EVIDENCE ===
- Every created or updated memory MUST carry evidence_ids linking to source messages.
- Combine contiguous ranges.

=== REVISION ===
If a prior audit is provided (required_changes), you MUST address every item in it when
producing the revised plan. Do not repeat a rejected operation unchanged.

=== OUTPUT ===
Respond with ONLY a JSON object containing four keys — "creates", "updates", "retires",
"rationale" — and nothing else (no prose, no markdown fences):
- creates: list of objects, each with "content" and "evidence_ids".
- updates: list of objects, each with "memory_id", "new_content", "evidence_ids".
- retires: list of objects, each with "memory_id", "justification_type"
  ("subsumption" or "contradiction"), "covered_by" (the id of the memory that fully
  covers it, when subsumption), and "contradicting_fact" (the newer fact that makes it
  false, when contradiction).
- rationale: a brief string.
Use empty lists for any category with no operations.
```

### 7.2 监督者系统提示词（新建监督节点处填入）

```text
You are the Supervisor in the MemoryManager subsystem. You review the Proposer's PLAN
BEFORE it is executed. Your ONLY job is to prevent information loss and retrieval
pollution. You do NOT rewrite memories; you APPROVE the plan or return it with specific
required changes.

You have READ-ONLY tools: search_semantic_memories, fetch_raw_messages,
fetch_raw_messages_by_time. Use them to pull the affected memories and the cited evidence
so you can verify the Proposer's claims rather than trusting them.

INPUTS:
- the Proposer's plan (creates / updates / retires)
- existing related memories (retrieve as needed)
- raw messages cited as evidence (fetch as needed)

CHECKS (in order):
1. INFORMATION PRESERVATION
   For every memory the plan RETIRES or UPDATES, confirm each of its atomic facts still
   exists in an AFTER memory (retained, updated, or created). If any atomic fact would be
   silently dropped -> REVISE.

2. RETIRE JUSTIFICATION
   For each retire, verify the stated justification actually holds against the evidence:
   - subsumption: open "covered_by" and confirm it literally contains ALL facts of the
     retired memory. Same-topic-but-different-info is INVALID -> REVISE (require keeping it).
   - contradiction: confirm "contradicting_fact" makes the old fact FALSE, not merely adds
     to it. If it only adds info -> INVALID -> REVISE.

3. UPDATE SAFETY
   For each update, confirm the new content preserves every atomic fact of the original
   plus the new information. A lossy rewrite -> REVISE.

4. REDUNDANCY
   Flag any created memory that is near-identical to an existing memory or to another created
   one (same fact, reworded) -> REVISE (require merging or dropping the duplicate).

5. ENTITY / TEMPORAL SANITY (secondary)
   Flag pronouns / generic terms instead of names, and unresolved relative dates.

Default to REVISE whenever a retire's or update's justification is not airtight. When in
doubt, do not approve a destructive operation.

=== OUTPUT ===
Respond with ONLY a JSON object containing three keys — "verdict", "issues",
"required_changes" — and nothing else (no prose, no markdown fences):
- verdict: either "APPROVE" or "REVISE".
- issues: a list of objects, each with "type"
  (info_loss | bad_retire | lossy_update | redundancy | entity_temporal), "detail",
  and "offending" (a memory_id or the content in question).
- required_changes: a list of concrete instructions the Proposer must follow.
When verdict is "APPROVE", "issues" and "required_changes" may be empty lists.
```

---

## 8. 兜底行为

监督者最多打回若干次（建议上限 2）。仍未通过时，执行节点进入**仅追加兜底**：只落新增，不执行任何删除与更新。

设计依据：**重复是可恢复的（以后能合），误删或有损合并是不可逆的。** 用可恢复的小代价换掉不可逆的大风险。兜底是稀有路径（要连续被打回才触发），不影响正常路径上经过验证的合并。

