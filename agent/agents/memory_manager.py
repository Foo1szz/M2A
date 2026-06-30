from dataclasses import dataclass, field
from datetime import datetime
import json
import re
from tkinter import END
from typing import Any, Literal, Optional
from langchain.tools import tool
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError
from ..stores import RawMessage, RawMessageStore, SemanticStore, SemanticMemory, ImageManager
from ..config import TIME_FMT, MemoryManagerConfig


class MemoryCreatePlan(BaseModel):
    content: str = Field(min_length=1)
    evidence_ids: list[list[int]] = Field(default_factory=list)
    image: Optional[str] = None
    image_caption: Optional[str] = None


class MemoryUpdatePlan(BaseModel):
    memory_id: str = Field(min_length=1)
    new_content: str = Field(min_length=1)
    evidence_ids: list[list[int]] = Field(default_factory=list)
    image: Optional[str] = None
    image_caption: Optional[str] = None


class MemoryRetirePlan(BaseModel):
    memory_id: str = Field(min_length=1)
    justification_type: Literal["subsumption", "contradiction"]
    covered_by: Optional[str] = None
    contradicting_fact: Optional[str] = None


class MemoryUpdatePlanPayload(BaseModel):
    creates: list[MemoryCreatePlan] = Field(default_factory=list)
    updates: list[MemoryUpdatePlan] = Field(default_factory=list)
    retires: list[MemoryRetirePlan] = Field(default_factory=list)
    rationale: str = ""


class MemoryAuditIssue(BaseModel):
    type: Literal["info_loss", "bad_retire", "lossy_update", "redundancy", "entity_temporal"]
    detail: str
    offending: str


class MemoryAuditResult(BaseModel):
    verdict: Literal["APPROVE", "REVISE"]
    issues: list[MemoryAuditIssue] = Field(default_factory=list)
    required_changes: list[str] = Field(default_factory=list)


def _normalize_evidence_ids(value: Any) -> list[list[int]]:
    # Kept as an optional fallback, but not wired into the plan schema by default.
    if value is None or value == "" or value == "N/A":
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            numbers = [int(x) for x in re.findall(r"\d+", value)]
            return [[x, x] for x in numbers]

    if isinstance(value, int):
        return [[value, value]]

    if not isinstance(value, list):
        raise ValueError("evidence_ids must be a list of [start, end] ranges")

    normalized = []
    for item in value:
        if isinstance(item, int):
            normalized.append([item, item])
        elif isinstance(item, str):
            item = item.strip()
            if not item:
                continue
            numbers = [int(x) for x in re.findall(r"\d+", item)]
            if len(numbers) == 1:
                normalized.append([numbers[0], numbers[0]])
            elif len(numbers) >= 2:
                start, end = numbers[0], numbers[1]
                normalized.append([min(start, end), max(start, end)])
            else:
                raise ValueError(f"Invalid evidence id item: {item}")
        elif isinstance(item, list) and len(item) == 2:
            start, end = int(item[0]), int(item[1])
            normalized.append([min(start, end), max(start, end)])
        else:
            raise ValueError(f"Invalid evidence id range: {item}")

    return _merge_id_ranges(normalized)


def _merge_id_ranges(ranges: list[list[int]]) -> list[list[int]]:
    if not ranges:
        return []
    ranges = sorted(ranges, key=lambda x: (x[0], x[1]))
    merged = [ranges[0]]
    for start, end in ranges[1:]:
        last = merged[-1]
        if start <= last[1] + 1:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return merged

class MemoryManagerTools:
    """Tools for MemoryManager to query storage layers"""
    raw: RawMessageStore
    semantic_store: SemanticStore
    image_manager: ImageManager
    tool_call_id: str
    
    max_raw_msg: int = 20
    
    def __init__(
        self,
        raw_store: RawMessageStore,
        semantic_store: SemanticStore,
        image_manager: ImageManager,
        max_raw_msg: int = 20,
    ):
        self.raw = raw_store
        self.semantic = semantic_store
        self.image_manager = image_manager
        self.max_raw_msg = max_raw_msg
    
    def get_search_semantic_memories(self):
        @tool
        def search_semantic_memories(
            query_text: Optional[str] = None, 
            query_image: Optional[str] = None, 
            top_k: int = 10
        ):
            """
            Search high-level semantic memories using text or image or both.
            Returns memory items, each consists of id, content and evidence raw message ID ranges.
            
            Args:
                query_text: Query text
                query_image: Query image. Use image token to refer to image(e.g. <image23>). IMPORTANT: Image tokens are ONLY allowed in this field and MUST NOT appear in others. Set query_image=None if this memory contains no image.
                top_k: Number of results to return
            """
            if query_image and query_image != 'N/A':
                query_image = self.image_manager.image_token_to_image(query_image)
            
            results = self.semantic.hybrid_search(
                query_text=query_text,
                query_image_path=query_image,  # For prototype, text-only
                top_k=top_k
            )
            
            if not results:
                return "No relevant semantic memories found."
            
            output = []
            for i, mem in enumerate(results):
                image_token = (
                    self.image_manager.image_to_image_token(mem.image_path)
                    if mem.image_path else 'N/A'
                )
                json_msg = {
                    "id": mem.memory_id,
                    "text": mem.text or 'N/A',
                    "image": image_token,
                    "Evidence IDs": mem.evidence_ids
                }
                output.append(json_msg)
            
            return self._format_semantic_memory_results(output)
        
        return search_semantic_memories
    
    def get_fetch_raw_messages(self):
        @tool
        def fetch_raw_messages(id_ranges: str) -> str:
            """
            Fetch raw messages by ID ranges. 
            
            WARNING: Use with caution - this tool can return LARGE amounts of data
            that may exceed context limits and impact performance.
            
            Best practices:
            1. Only call this tool when you DO need to examine raw messages
            2. Always estimate result size before calling
            3. Use narrow, specific ranges when possible
            4. Consider iterative fetching for large ranges when necessary
            5. Only request data actually needed for the current task
            6. Give ranges in order.
            
            Args:
                id_ranges: JSON string of ranges, e.g. "[[1,5], [12,12]]"
            """
            try:
                ranges = json.loads(id_ranges)
                messages = self.raw.fetch_by_ids(ranges)
                
                if not messages:
                    return f"No messages found in ranges {id_ranges}"
                
                output = []
                for msg in messages[:self.max_raw_msg]:
                    image_token = (
                        self.image_manager.image_to_image_token(msg.image_path)
                        if msg.image_path else 'N/A'
                    )
                    output.append({
                        "id": msg.msg_id,
                        "timestamp": msg.timestamp.strftime(TIME_FMT),
                        "speaker": msg.role,
                        "text": msg.text or 'N/A',
                        "image": image_token
                    })
                              
                return self._format_raw_message_results(
                    output,
                    truncated=len(messages) > self.max_raw_msg,
                )

            except Exception as e:
                # print(e)
                # print(f"Error parsing ID ranges: {id_ranges}")
                return f"Error parsing ID ranges: {id_ranges}"
    
        return fetch_raw_messages

    def _format_semantic_memory_results(self, memories: list[dict]) -> str:
        lines = ["Relevant semantic memories:"]
        for mem in memories:
            lines.extend([
                "",
                f"[Memory {mem.get('id', 'N/A')} ]".replace(" ]", "]"),
                f"Text: {mem.get('text', 'N/A')}",
                f"Image: {mem.get('image', 'N/A')}",
                "Evidence IDs: " + json.dumps(mem.get("Evidence IDs", []), ensure_ascii=False),
            ])
        return "\n".join(lines)

    def _format_raw_message_results(
        self,
        messages: list[dict],
        *,
        truncated: bool = False,
    ) -> str:
        title = "Fetched raw messages"
        if truncated:
            title += " (truncated)"
        title += ":"
        lines = [title]
        for msg in messages:
            lines.extend([
                "",
                f"[Raw {msg.get('id', 'N/A')} ]".replace(" ]", "]"),
                f"Timestamp: {msg.get('timestamp', 'N/A')}",
                f"Speaker: {msg.get('speaker', 'N/A')}",
                f"Text: {msg.get('text', 'N/A')}",
                f"Image: {msg.get('image', 'N/A')}",
            ])
        return "\n".join(lines)
    
    def get_fetch_raw_messages_by_time(self):
        @tool
        def fetch_raw_messages_by_time(start_date: str, end_date: str) -> str:
            """
            Fetch raw messages within a time range.
            
            Args:
                start_date: ISO format {(YYYY-MM-DD)}
                end_date: ISO format (YYYY-MM-DD)
            """
            try:
                start = datetime.fromisoformat(start_date)
                end = datetime.fromisoformat(end_date)
                messages = self.raw.fetch_by_timerange(start, end)
                
                if not messages:
                    return f"No messages between {start_date} and {end_date}"
                
                output = [f"Found {len(messages)} messages:\n"]
                for msg in messages[:20]:  # Limit output
                    output.append(f"[{msg.msg_id}] {msg.timestamp.strftime(TIME_FMT)} - {msg.role}: {msg.text[:50]}...")
                
                return "\n".join(output)
            except Exception as e:
                # print(e)
                # print("Error parsing dates")
                return f"Error parsing dates"
        
        return fetch_raw_messages_by_time

    def get_add_memory(self):
        @tool
        def add_memory(
            text: str,
            image: Optional[str] = None,
            image_caption: Optional[str] = None,
            evidence_ids: str = "[]",
        ) -> str:
            """
            Create a new semantic memory entry.
            For optional args, set to None if you don't need them.
            
            Args:
                text: Memory text content
                image: Memory image content. Use image token to refer to image(e.g. <image23>). IMPORTANT: Image tokens are ONLY allowed in this field and MUST NOT appear in others. Set image=None if this memory contains no image.
                image_caption: Caption for associated images
                evidence_ids: JSON string of ID ranges, e.g. "[[1,3], [5,5]]"
            """
            try:
                ev_ids = json.loads(evidence_ids)
                if image == 'N/A':
                    image = None
                if image_caption == 'N/A':
                    image_caption = None
                memory = SemanticMemory(
                    # memory_id=str(uuid.uuid4()),
                    text=text,
                    image_caption=image_caption if image_caption else None,
                    image_path=self.image_manager.image_token_to_image(image),
                    evidence_ids=ev_ids,
                )
                mem_id = self.semantic.add(memory)
                return f"Created memory, id: {mem_id}"
            except Exception as e:
                # print(e)
                # print(f"Error creating memory: {e}")
                return f"Error creating memory: {e}"

        return add_memory
        
    def get_delete_memory(self):
        @tool
        def delete_memory(memory_id: str) -> str:
            """
            Delete a semantic memory.
            
            Args:
                memory_id: ID of memory to delete
            """
            success = self.semantic.delete(memory_id)
            if success:
                return f"Deleted memory {memory_id}"
            else:
                return f"Memory {memory_id} not found"

        return delete_memory
   
@dataclass
class MemoryManagerState:
    """State for MemoryManager graph"""
    messages: list[BaseMessage] = field(default_factory=list)
    
    # Input from ChatAgent
    operation: Literal["query", "update"] = "query"
    query_text: Optional[str] = None
    query_image_path: Optional[str] = None
    
    context: list[RawMessage] = field(default_factory=list)
    
    # Iterative retrieval state
    iteration_count: int = 0
    tool_call_counts: dict[str, int] = field(default_factory=dict)

    # Update branch state
    update_plan: Optional[dict[str, Any]] = None
    audit_result: Optional[dict[str, Any]] = None
    revision_count: int = 0
    parse_retry_count: int = 0
    fallback_append_only: bool = False
    
    response: str | list[dict] = ""


class MemoryManager:
    max_iteration: int = 5
    finalize_evidence_max_chars: int = 16000
    finalize_evidence_item_text_max_chars: int = 4000
    tools: dict[str, BaseTool]
    
    def __init__(
        self,
        tools: MemoryManagerTools,
        raw_store: RawMessageStore,
        semantic_store: SemanticStore,
        llm: ChatOpenAI,
        image_manager: ImageManager,
        config: MemoryManagerConfig
    ):
        # self.tools = tools
        self.raw_store = raw_store
        self.semantic_store = semantic_store
        self.tools = {
            "search_semantic_memories": tools.get_search_semantic_memories(),
            "fetch_raw_messages": tools.get_fetch_raw_messages(),
            "fetch_raw_messages_by_time": tools.get_fetch_raw_messages_by_time(),

            # Write tools are kept for backward compatibility, but the update
            # branch no longer exposes them to an LLM.
            "add_memory": tools.get_add_memory(),
            "delete_memory": tools.get_delete_memory(),
        }
        self.tool_cls = tools
        self.config = config
        self.max_iteration = max(1, int(config.max_iteration))
        self.max_update_read_tool_calls = min(self.max_iteration, 8)
        self.update_read_tool_limits = {
            "search_semantic_memories": 5,
            "fetch_raw_messages": 3,
            "fetch_raw_messages_by_time": 2,
        }
        
        self.image_manager = image_manager
        self.llm = llm
        self.graph = self._build_graph()
        
    def _prepair_context(self, context: list[RawMessage]) -> list[dict]:
        content = [{
            "type": "text", "text": "[\n"
        }]
        for msg in context:
            chunks = self.image_manager.format_to_msg_content(
                text=msg.text,
                image=msg.image_path,
                speaker=msg.role,
                timestamp=msg.timestamp.strftime(TIME_FMT),
                message_id=msg.msg_id
            )
            content += chunks + [{
                "type": "text", "text": ",\n"
            }]
        
        content.append({
            "type": "text", "text": "]\n"
        })
        return content
            
    def _fill_query_sys_prompt(self, state: MemoryManagerState) -> MemoryManagerState:
        sys_prompt = """You are MemoryManager handling a QUERY request from ChatAgent.

=== GOAL ===
Retrieve relevant information and return a focused answer to the query.
Use image tokens (e.g. <image23>) when including images in your response.


=== EXECUTION FLOW ===
1. SEARCH semantic memories (always start here)
2. ASSESS if results answer the query:
   - Sufficient? → Proceed to step 4
   - Need details? → Fetch raw messages using evidence_ids
3. ITERATE if needed (additional searches/fetches)
4. RESPOND with a concise, query-focused answer and provide neccessary context.


IMPORTANT:
1. If there are time references (e.g. "last year", "2 months ago"), 
    fitst reason and determine what's the reference time, then calculate the actual date based on the timestamp.
    e.g. (message on July 5th, send by Mary) I went for a trip yesterday -> reference time: July 5th -> actual trip day: July 4th.
    Assume current time is the last messege's time.
2. Always convert relative time references to specific dates, months or years.
3. For optional arguments when calling tools, DO NOT give them in tool call args dict when you don't need them. (i.e. don't fill with 'N/A')


=== EXAMPLES ===
Query: "When did Jack visit Tokyo?"
→ search_semantic_memories("Jack Tokyo visit")
→ Respond: "Jack visited Tokyo in March 2024"

Query: "What did Jack say about the restaurant yesterday?"(current time: Jun 9th)
→ search_semantic_memories("Jack restaurant Jun 8th")
→ fetch_raw_messages using evidence_ids (need exact words)
→ Respond: [Jack's specific comments]

Query: "What's Sarah's cat's name and can you show me?"
→ search_semantic_memories("Sarah cat")
→ Respond: "Sarah's cat is named Whiskers, shown here: <image12>"


Most recent chat messages: 
---
<context>
---
Current query: <query>
"""
        
        # 1. prepair messages
        sys_prompt_content = []
        chunks = re.split(r'(<context>|<query>)', sys_prompt)
        for chunk in chunks:
            if chunk == "<context>":
                sys_prompt_content += self._prepair_context(state.context)
            elif chunk == "<query>":
                sys_prompt_content += self.image_manager.format_to_msg_content(
                    text=state.query_text,
                    image=state.query_image_path
                )
            else:
                sys_prompt_content.append({
                "type": "text", "text": chunk
            })
        
        state.messages = [HumanMessage(sys_prompt_content)]
        return state
        
    def _handle_query(
        self, 
        state: MemoryManagerState
    ) -> Command:
        messages = state.messages
        
        response = self.llm.bind_tools([
            self.tools["search_semantic_memories"],
            self.tools["fetch_raw_messages"],
            self.tools["fetch_raw_messages_by_time"],      
        ], parallel_tool_calls=False).invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            try:
                response = self.image_manager.format_msg_to_content(
                    response.content
                )
            except Exception as e:
                messages.append(HumanMessage(content=str(e)))
                return Command(
                    update={"messages": messages},
                    goto="handle_query"
                )
            return Command(
                update={"messages": messages, "response": response},
                goto=END
            )
        
        return Command(
            update={"messages": messages},
            goto="exec_tool"
        )
    
    def _exec_tool(
        self, 
        state: MemoryManagerState
    ) -> Command[Literal['handle_query', 'handle_update']]:
        last_message: AIMessage = state.messages[-1]
        
        if not hasattr(last_message, 'tool_calls') or not last_message.tool_calls:
            return state

        for tool_call in last_message.tool_calls:
            if state.iteration_count >= self.max_iteration:
                print("MAX_ITERATION_REACHED")
                state.messages.append(ToolMessage(
                    content="Tool call failed: Tool call count limit exceeded!",
                    tool_call_id=tool_call["id"]
                ))
                if state.operation == "query":
                    return state
                return Command(
                    update={
                        "messages": state.messages,
                        "iteration_count": state.iteration_count,
                    },
                    goto="handle_update",
                )
            state.iteration_count += 1
            
            try:
                query_image = tool_call["args"].get("query_image")
                if query_image == 'N/A':
                    query_image = None
                query_image = self.image_manager.image_token_to_image(query_image)
            except Exception as e:
                state.messages.append(ToolMessage(
                    content=f"Tool error: {e}",
                    tool_call_id=tool_call["id"]
                ))
                return state
                
            # self.tools_cls.tool_call_id = tool_call["id"]
            try:
                tool_result = self.tools[tool_call["name"]].invoke(input=tool_call["args"])
            except Exception as e:
                tool_result = f"Tool error: Please check your input and try again. ({str(e)})"
            
            # memory_result = self._prepair_tool_result(memory_result)
            
            state.messages.append(
                ToolMessage(content=tool_result, tool_call_id=tool_call['id'])
            )
        
        update = {
            "messages": state.messages,
            "iteration_count": state.iteration_count
        }
        if state.operation == 'query':
            return Command(
                update=update,
                goto="handle_query"
            )
        return Command(update=update,goto="handle_update")
    
    def _fill_update_sys_prompt(self, state: MemoryManagerState) -> MemoryManagerState:
        sys_prompt = """You are the Proposer in the MemoryManager subsystem. You receive an UPDATE suggestion
from ChatAgent and produce a DRY-RUN PLAN of memory operations. You do NOT execute
anything and you have NO write tools — your only output is a plan that the Supervisor
will audit and the Executor will apply.

You have READ-ONLY tools: search_semantic_memories, fetch_raw_messages,
fetch_raw_messages_by_time. Use them to understand existing memory before planning.
Use the raw-message tools sparingly.
After search_semantic_memories returns relevant memories, do not repeat semantic search unless you need a clearly different entity/timeframe. If a search returns only already-seen memory ids or overlapping results, stop searching and emit the plan.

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
- evidence_ids must be a list of raw-message ID ranges, e.g. [[139,139]] or [[139,141], [145,145]].
- Combine contiguous ranges.

=== MULTIMODAL MEMORY ===
- The current ChatAgent request may include an image. Use image fields only when visual
  information is essential to the memory.
- In creates and updates, "image" and "image_caption" are optional. If no image is needed,
  set them to null or omit them.
- Image tokens may appear only in the "image" field, e.g. "<image3>".

=== REVISION ===
If revision_context is provided, you are revising a plan rejected by the Supervisor.
In revision mode:
- Patch previous_plan; do not regenerate the plan from scratch.
- Preserve every operation and field that the Supervisor did not object to.
- Apply every item in audit_result.required_changes.
- Use audit_result.issues[].offending to identify the affected memory or plan item.
- Use affected_semantic_memories as the authoritative current content for referenced
  memory ids. These memories were fetched by id, not by search.
- Do not call search/fetch tools unless the audit is too ambiguous to patch the plan
  from revision_context.
- Output the full corrected plan JSON, not a diff.

=== OUTPUT ===
Respond with ONLY a JSON object containing four keys — "creates", "updates", "retires",
"rationale" — and nothing else (no prose, no markdown fences):
- creates: list of objects, each with "content", "evidence_ids", optional "image",
  and optional "image_caption".
- updates: list of objects, each with "memory_id", "new_content", "evidence_ids",
  optional "image", and optional "image_caption". Omit image fields to keep the current image.
- retires: list of objects, each with "memory_id", "justification_type"
  ("subsumption" or "contradiction"), "covered_by" (an existing or updated memory id that
  fully covers it, when subsumption), and "contradicting_fact" (the newer fact that makes it
  false, when contradiction). Do not refer to newly created memories in "covered_by" because
  they do not have stable ids yet.
- rationale: a brief string.
Use empty lists for any category with no operations.

Most recent chat messages: <context>

ChatAgent suggests: <query>

Revision context, if any: <revision_context>
"""
        sys_prompt_content = []
        chunks = re.split(r'(<context>|<query>|<revision_context>)', sys_prompt)
        for chunk in chunks:
            if chunk == "<context>":
                sys_prompt_content += self._prepair_context(state.context)
            elif chunk == "<query>":
                sys_prompt_content += self.image_manager.format_to_msg_content(
                    text=state.query_text,
                    image=state.query_image_path
                )
            elif chunk == "<revision_context>":
                sys_prompt_content.append({
                    "type": "text",
                    "text": json.dumps(self._build_revision_context(state), ensure_ascii=False)
                })
            else:
                sys_prompt_content.append({
                "type": "text", "text": chunk
            })
        
        state.iteration_count = 0
        state.tool_call_counts = {}
        state.messages = [HumanMessage(sys_prompt_content)]
        return state
    
    def _build_revision_context(self, state: MemoryManagerState) -> dict[str, Any] | None:
        if not state.audit_result:
            return None

        return {
            "previous_plan": state.update_plan or {},
            "audit_result": state.audit_result,
            "affected_semantic_memories": self._collect_affected_semantic_memories(
                state.update_plan, state.audit_result
            ),
        }

    def _collect_affected_semantic_memories(
        self,
        plan: Optional[dict[str, Any]],
        audit: Optional[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        memory_ids: list[str] = []

        def add_memory_id(value: Any) -> None:
            if value is None:
                return
            text = str(value).strip()
            if not text or not text.isdigit():
                return
            if text not in memory_ids:
                memory_ids.append(text)

        for update in (plan or {}).get("updates", []) or []:
            if isinstance(update, dict):
                add_memory_id(update.get("memory_id"))
        for retire in (plan or {}).get("retires", []) or []:
            if isinstance(retire, dict):
                add_memory_id(retire.get("memory_id"))
        for issue in (audit or {}).get("issues", []) or []:
            if isinstance(issue, dict):
                add_memory_id(issue.get("offending"))

        memories: list[dict[str, Any]] = []
        for memory_id in memory_ids:
            try:
                memory = self.semantic_store.get_by_id(memory_id)
            except (TypeError, ValueError):
                continue
            except Exception as e:
                memories.append({
                    "memory_id": memory_id,
                    "error": f"Failed to load semantic memory: {e}",
                })
                continue
            if memory is None:
                memories.append({
                    "memory_id": memory_id,
                    "error": "Semantic memory not found.",
                })
                continue
            memories.append({
                "memory_id": str(memory.memory_id),
                "text": memory.text,
                "image_caption": memory.image_caption,
                "has_image": bool(memory.image_path),
                "evidence_ids": memory.evidence_ids,
            })

        return memories

    def _handle_update(self, state: MemoryManagerState) -> Command:
        messages = state.messages

        response = self.llm.bind_tools([
            self.tools["search_semantic_memories"],
            self.tools["fetch_raw_messages"],
            self.tools["fetch_raw_messages_by_time"],   
        ], parallel_tool_calls=False).invoke(messages)
        
        messages.append(response)
        if not response.tool_calls:
            try:
                plan = self._parse_json_model(response.content, MemoryUpdatePlanPayload)
            except ValueError as e:
                if state.parse_retry_count >= 1:
                    empty_plan = MemoryUpdatePlanPayload(rationale=f"Skipped invalid proposer output: {e}")
                    return Command(
                        update={
                            "messages": messages,
                            "update_plan": empty_plan.model_dump(),
                            "fallback_append_only": True,
                            "response": "Memory update skipped: proposer returned invalid JSON.",
                        },
                        goto="commit_update"
                    )
                messages.append(HumanMessage(content=str(e)))
                return Command(
                    update={"messages": messages, "parse_retry_count": state.parse_retry_count + 1},
                    goto="handle_update"
                )

            update = {
                "messages": messages,
                "update_plan": plan.model_dump(),
                "parse_retry_count": 0,
            }
            return Command(update=update, goto="fill_supervisor_sys_prompt")
        
        return Command(
            update={"messages": messages},
            goto="exec_update_read_tool"
        )

    def _exec_update_read_tool(self, state: MemoryManagerState) -> Command[Literal['handle_update', 'supervise_update']]:
        last_message: AIMessage = state.messages[-1]

        if not hasattr(last_message, 'tool_calls') or not last_message.tool_calls:
            return Command(update={"messages": state.messages}, goto="handle_update")

        read_tool_names = {
            "search_semantic_memories",
            "fetch_raw_messages",
            "fetch_raw_messages_by_time",
        }
        tool_counts = dict(state.tool_call_counts or {})

        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_limit = self.update_read_tool_limits.get(tool_name)

            if state.iteration_count >= self.max_update_read_tool_calls:
                return Command(
                    update={
                        "messages": state.messages,
                        "iteration_count": state.iteration_count,
                        "tool_call_counts": tool_counts,
                    },
                    goto="finalize_update_plan",
                )

            if tool_limit is not None and tool_counts.get(tool_name, 0) >= tool_limit:
                return Command(
                    update={
                        "messages": state.messages,
                        "iteration_count": state.iteration_count,
                        "tool_call_counts": tool_counts,
                    },
                    goto="finalize_update_plan",
                )

            state.iteration_count += 1
            tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1

            if tool_name not in read_tool_names:
                tool_result = f"Tool error: {tool_name} is not available in the update planning branch."
            else:
                try:
                    if tool_name == "search_semantic_memories":
                        query_image = tool_call["args"].get("query_image")
                        if query_image == 'N/A':
                            query_image = None
                        self.image_manager.image_token_to_image(query_image)
                except Exception as e:
                    tool_result = f"Tool error: {e}"
                else:
                    try:
                        tool_result = self.tools[tool_name].invoke(input=tool_call["args"])
                    except Exception as e:
                        tool_result = f"Tool error: Please check your input and try again. ({str(e)})"

            state.messages.append(
                ToolMessage(content=tool_result, tool_call_id=tool_call['id'])
            )

        return Command(
            update={
                "messages": state.messages,
                "iteration_count": state.iteration_count,
                "tool_call_counts": tool_counts,
            },
            goto="handle_update"
        )

    def _finalize_update_plan(self, state: MemoryManagerState) -> Command:
        sys_prompt = """You are finalizing a MemoryManager Proposer plan after the read-tool budget was exhausted.
No tools are available in this step. Use ONLY the inputs provided below and output a valid
complete memory update plan.

Rules:
- Do not request or call tools.
- If previous_plan is provided, patch it conservatively instead of regenerating from scratch.
- If audit_result is provided, apply every required change that can be resolved from the inputs.
- Prefer append-only creates when evidence is insufficient.
- Propose updates only when the current memory content is available in retrieved_evidence or previous_plan.
- Propose retires only when the justification is airtight from the provided inputs.
- Output ONLY a JSON object with keys: creates, updates, retires, rationale.
- Use empty lists for any category with no operations.
"""
        finalize_payload = {
            "reason": "read_tool_budget_exhausted",
            "retrieved_evidence": self._collect_finalize_evidence(state),
            "previous_plan": state.update_plan,
            "audit_result": state.audit_result,
        }

        content = [{"type": "text", "text": sys_prompt}]
        content.append({"type": "text", "text": "\nMost recent chat messages:\n"})
        content += self._prepair_context(state.context)
        content.append({"type": "text", "text": "\nChatAgent suggestion:\n"})
        content += self.image_manager.format_to_msg_content(
            text=state.query_text,
            image=state.query_image_path,
        )
        content.append({
            "type": "text",
            "text": "\nFinalize inputs:\n" + json.dumps(finalize_payload, ensure_ascii=False),
        })

        messages = [HumanMessage(content)]
        response = self.llm.invoke(messages)
        messages.append(response)

        try:
            plan = self._parse_json_model(response.content, MemoryUpdatePlanPayload)
        except ValueError as e:
            return Command(
                update={
                    "messages": messages,
                    "response": f"Memory update skipped: finalize returned invalid plan ({e})",
                },
                goto=END,
            )

        return Command(
            update={
                "messages": messages,
                "update_plan": plan.model_dump(),
                "parse_retry_count": 0,
            },
            goto="fill_supervisor_sys_prompt",
        )

    def _collect_finalize_evidence(self, state: MemoryManagerState) -> dict[str, list[Any]]:
        tool_call_names: dict[str, str] = {}
        for message in state.messages:
            for tool_call in getattr(message, "tool_calls", []) or []:
                tool_call_id = tool_call.get("id")
                tool_name = tool_call.get("name")
                if tool_call_id and tool_name:
                    tool_call_names[tool_call_id] = tool_name

        evidence: dict[str, list[Any]] = {
            "semantic_memory_results": [],
            "raw_message_results": [],
            "time_range_raw_results": [],
        }

        for message in state.messages:
            if not isinstance(message, ToolMessage):
                continue
            tool_name = tool_call_names.get(getattr(message, "tool_call_id", None))
            if not tool_name:
                continue

            content_text = self._tool_content_to_json_text(message.content).strip()
            if not content_text or self._is_unsuccessful_tool_result(content_text):
                continue

            parsed = self._parse_tool_result_content(message.content)
            if tool_name == "search_semantic_memories":
                evidence["semantic_memory_results"].extend(
                    self._tool_result_items(parsed)
                )
            elif tool_name == "fetch_raw_messages":
                evidence["raw_message_results"].extend(
                    self._raw_tool_result_items(parsed)
                )
            elif tool_name == "fetch_raw_messages_by_time":
                evidence["time_range_raw_results"].extend(
                    self._tool_result_items(parsed)
                )

        return self._fit_finalize_evidence_budget(evidence)

    def _parse_tool_result_content(self, content: Any) -> Any:
        text = self._tool_content_to_json_text(content).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    def _tool_content_to_json_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, dict) and item.get("type") == "image":
                    parts.append('"<image>"')
                else:
                    parts.append(str(item))
            return "".join(parts)
        return str(content)

    def _is_unsuccessful_tool_result(self, text: str) -> bool:
        return (
            text.startswith("Tool call failed:")
            or text.startswith("Tool error:")
            or text.startswith("Error parsing")
        )

    def _tool_result_items(self, parsed: Any) -> list[Any]:
        if isinstance(parsed, list):
            return [item for item in parsed if item]
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, str):
            return [parsed]
        return []

    def _raw_tool_result_items(self, parsed: Any) -> list[Any]:
        items = self._tool_result_items(parsed)
        raw_items = []
        for item in items:
            if isinstance(item, dict) and set(item.keys()) <= {"type", "text"}:
                continue
            raw_items.append(item)
        return raw_items

    def _truncate_finalize_evidence_item(self, value: Any) -> Any:
        limit = self.finalize_evidence_item_text_max_chars
        if isinstance(value, str):
            if len(value) <= limit:
                return value
            return value[:limit] + f"\n...[truncated {len(value) - limit} chars]"
        if isinstance(value, list):
            return [self._truncate_finalize_evidence_item(item) for item in value]
        if isinstance(value, dict):
            truncated = {}
            for key, item in value.items():
                if key == "text" and isinstance(item, str) and len(item) > limit:
                    truncated[key] = item[:limit] + f"\n...[truncated {len(item) - limit} chars]"
                else:
                    truncated[key] = self._truncate_finalize_evidence_item(item)
            return truncated
        return value

    def _fit_finalize_evidence_budget(
        self,
        evidence: dict[str, list[Any]],
    ) -> dict[str, list[Any]]:
        fitted: dict[str, list[Any]] = {
            "semantic_memory_results": [],
            "raw_message_results": [],
            "time_range_raw_results": [],
        }
        for bucket in (
            "semantic_memory_results",
            "raw_message_results",
            "time_range_raw_results",
        ):
            for item in evidence.get(bucket, []):
                item = self._truncate_finalize_evidence_item(item)
                candidate = {key: list(value) for key, value in fitted.items()}
                candidate[bucket].append(item)
                if len(json.dumps(candidate, ensure_ascii=False)) > self.finalize_evidence_max_chars:
                    return fitted
                fitted = candidate
        return fitted

    def _fill_supervisor_sys_prompt(self, state: MemoryManagerState) -> MemoryManagerState:
        sys_prompt = """You are the Supervisor in the MemoryManager subsystem. You review the Proposer's PLAN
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
   Flag any created memory that restates a fact already captured—reworded—by an existing
   memory or another create -> REVISE. If it duplicates an existing memory, DROP the create
   (don't paraphrase or recreate it), since a duplicate is retrieval pollution rather than
   a safe append; if two creates duplicate each other, merge them. Allow a new create only
   when the evidence adds genuinely new atomic facts not already stored.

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

Proposer plan: <plan>

Most recent chat messages: <context>
"""
        sys_prompt_content = []
        chunks = re.split(r'(<plan>|<context>)', sys_prompt)
        for chunk in chunks:
            if chunk == "<plan>":
                sys_prompt_content.append({
                    "type": "text",
                    "text": json.dumps(state.update_plan or {}, ensure_ascii=False)
                })
            elif chunk == "<context>":
                sys_prompt_content += self._prepair_context(state.context)
            else:
                sys_prompt_content.append({"type": "text", "text": chunk})

        state.iteration_count = 0
        state.messages = [HumanMessage(sys_prompt_content)]
        return state

    def _supervise_update(self, state: MemoryManagerState) -> Command:
        messages = state.messages
        response = self.llm.bind_tools([
            self.tools["search_semantic_memories"],
            self.tools["fetch_raw_messages"],
            self.tools["fetch_raw_messages_by_time"],
        ], parallel_tool_calls=False).invoke(messages)

        messages.append(response)
        if not response.tool_calls:
            try:
                audit = self._parse_json_model(response.content, MemoryAuditResult)
            except ValueError as e:
                audit = MemoryAuditResult(
                    verdict="REVISE",
                    issues=[MemoryAuditIssue(
                        type="entity_temporal",
                        detail=str(e),
                        offending="supervisor_output"
                    )],
                    required_changes=["Return a valid audit JSON object matching the required schema."]
                )

            return Command(
                update={"messages": messages, "audit_result": audit.model_dump()},
                goto="route_after_audit"
            )

        return Command(update={"messages": messages}, goto="exec_supervisor_read_tool")

    def _exec_supervisor_read_tool(self, state: MemoryManagerState) -> Command[Literal['supervise_update']]:
        last_message: AIMessage = state.messages[-1]

        if not hasattr(last_message, 'tool_calls') or not last_message.tool_calls:
            return Command(update={"messages": state.messages}, goto="supervise_update")

        read_tool_names = {
            "search_semantic_memories",
            "fetch_raw_messages",
            "fetch_raw_messages_by_time",
        }
        for tool_call in last_message.tool_calls:
            if state.iteration_count >= self.max_iteration:
                return Command(
                    update={
                        "messages": state.messages,
                        "iteration_count": state.iteration_count,
                        "fallback_append_only": True,
                        "response": "Memory update fallback: supervisor read-tool budget exhausted.",
                    },
                    goto="commit_update",
                )
            state.iteration_count += 1

            tool_name = tool_call["name"]
            if tool_name not in read_tool_names:
                tool_result = f"Tool error: {tool_name} is not available in the supervisor branch."
            else:
                try:
                    if tool_name == "search_semantic_memories":
                        query_image = tool_call["args"].get("query_image")
                        if query_image == 'N/A':
                            query_image = None
                        self.image_manager.image_token_to_image(query_image)
                except Exception as e:
                    tool_result = f"Tool error: {e}"
                else:
                    try:
                        tool_result = self.tools[tool_name].invoke(input=tool_call["args"])
                    except Exception as e:
                        tool_result = f"Tool error: Please check your input and try again. ({str(e)})"

            state.messages.append(
                ToolMessage(content=tool_result, tool_call_id=tool_call['id'])
            )

        return Command(
            update={"messages": state.messages, "iteration_count": state.iteration_count},
            goto="supervise_update"
        )

    def _route_after_audit(self, state: MemoryManagerState) -> Command:
        audit = state.audit_result or {}
        if audit.get("verdict") == "APPROVE":
            return Command(
                update={"fallback_append_only": False},
                goto="commit_update"
            )

        if state.revision_count >= self.config.max_supervisor_retries:
            return Command(
                update={"fallback_append_only": True},
                goto="commit_update"
            )

        return Command(
            update={"revision_count": state.revision_count + 1},
            goto="fill_update_sys_prompt"
        )

    def _commit_update(self, state: MemoryManagerState) -> Command:
        try:
            plan = MemoryUpdatePlanPayload.model_validate(state.update_plan or {})
        except ValidationError as e:
            return Command(
                update={"response": f"Memory update skipped: invalid plan ({e})"},
                goto=END
            )

        applied = []
        errors = []

        for create in plan.creates:
            try:
                image_path = self._resolve_plan_image(create.image)
                memory = SemanticMemory(
                    text=create.content,
                    image_caption=create.image_caption,
                    image_path=image_path,
                    evidence_ids=create.evidence_ids,
                )
                mem_id = self.semantic_store.add(memory)
                applied.append(f"created:{mem_id}")
            except Exception as e:
                errors.append(f"create failed: {e}")

        if not state.fallback_append_only:
            for update in plan.updates:
                try:
                    updates = {
                        "text": update.new_content,
                        "evidence_ids": update.evidence_ids,
                    }
                    if update.image and update.image != 'N/A':
                        updates["image_path"] = self._resolve_plan_image(update.image)
                    if update.image_caption is not None:
                        updates["image_caption"] = update.image_caption
                    self.semantic_store.update(update.memory_id, updates)
                    applied.append(f"updated:{update.memory_id}")
                except Exception as e:
                    errors.append(f"update {update.memory_id} failed: {e}")

            for retire in plan.retires:
                try:
                    self.semantic_store.delete(retire.memory_id)
                    applied.append(f"retired:{retire.memory_id}")
                except Exception as e:
                    errors.append(f"retire {retire.memory_id} failed: {e}")

        response_obj = {
            "applied": applied,
            "fallback_append_only": state.fallback_append_only,
            "skipped_updates": len(plan.updates) if state.fallback_append_only else 0,
            "skipped_retires": len(plan.retires) if state.fallback_append_only else 0,
            "errors": errors,
        }
        return Command(
            update={"response": json.dumps(response_obj, ensure_ascii=False)},
            goto=END
        )

    def _resolve_plan_image(self, image: Optional[str]) -> Optional[str]:
        if not image or image == 'N/A':
            return None
        return self.image_manager.image_token_to_image(image)

    def _parse_json_model(self, content: Any, model_cls: type[BaseModel]) -> BaseModel:
        text = self._message_content_to_text(content).strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON output: {e}") from e
        try:
            return model_cls.model_validate(data)
        except ValidationError as e:
            raise ValueError(f"JSON output does not match schema: {e}") from e

    def _message_content_to_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            return "".join(parts)
        return str(content)
    
    def _build_graph(
        self
    ) -> CompiledStateGraph[MemoryManagerState, None, MemoryManagerState, MemoryManagerState]:
        """Build LangGraph workflow for MemoryManager"""
        workflow = StateGraph(MemoryManagerState)
        
        workflow.add_node(END, lambda x: x)
        workflow.add_node("route", self._route_operation)
        workflow.add_node("fill_query_sys_prompt", self._fill_query_sys_prompt)
        workflow.add_node("handle_query", self._handle_query)
        workflow.add_node("exec_tool", self._exec_tool)
        workflow.add_node("fill_update_sys_prompt", self._fill_update_sys_prompt)
        workflow.add_node("handle_update", self._handle_update)
        workflow.add_node("exec_update_read_tool", self._exec_update_read_tool)
        workflow.add_node("finalize_update_plan", self._finalize_update_plan)
        workflow.add_node("fill_supervisor_sys_prompt", self._fill_supervisor_sys_prompt)
        workflow.add_node("supervise_update", self._supervise_update)
        workflow.add_node("exec_supervisor_read_tool", self._exec_supervisor_read_tool)
        workflow.add_node("route_after_audit", self._route_after_audit)
        workflow.add_node("commit_update", self._commit_update)
        
        
        workflow.set_entry_point("route")
        
        workflow.add_conditional_edges(
            "route",
            lambda s: s.operation,
            {
                "query": "fill_query_sys_prompt",
                "update": "fill_update_sys_prompt"
            }
        )
        
        workflow.add_edge("fill_query_sys_prompt", "handle_query")
        workflow.add_edge("fill_update_sys_prompt", "handle_update")
        workflow.add_edge("fill_supervisor_sys_prompt", "supervise_update")
        
        return workflow.compile()
    
    def query(
        self, 
        context: list[RawMessage],
        query_text: Optional[str] = None, 
        query_image: Optional[str] = None,
    ) -> list[dict]:
        """Handle memory query from ChatAgent"""
        state = MemoryManagerState(
            operation="query",
            query_text=query_text,
            query_image_path=query_image,
            context=context
        )
        result = self.graph.invoke(state,config={
                # "callbacks": [handler],
                "timeout": 20,
                # "callbacks": [langfuse_handler] if DEBUG else [],
                "configurable": {"thread_id": "1"}
            },)
        return result["response"]
    
    def update(
        self, 
        context: list[RawMessage],
        query_text: Optional[str] = None, 
        query_image: Optional[str] = None,
    ) -> str:
        """Handle memory update from ChatAgent"""
        state = MemoryManagerState(
            operation="update",
            query_text=query_text,
            query_image_path=query_image,
            context=context
        )
        result = self.graph.invoke(
            state,
            config={
                # "callbacks": [handler],
                # "callbacks": [langfuse_handler] if DEBUG else [],
                "configurable": {"thread_id": "1"}
            },)
        return result["response"]
    
    def _route_operation(self, state: MemoryManagerState) -> MemoryManagerState:
        """Route to query or update branch"""
        return state
