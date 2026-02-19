import os
import sys
import logging
import google.cloud.logging

sys.path.append("..")
from callback_logging import log_query_to_model, log_model_response
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent, LoopAgent, ParallelAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool
from google.adk.models import Gemini
from google.genai import types
from google.adk.tools import exit_loop

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

model_name = os.getenv("MODEL")
print(f"Using model: {model_name}")

RETRY_OPTIONS = types.HttpRetryOptions(initial_delay=1, attempts=6)

# ==========================================
# 1. Tools (เครื่องมือสำหรับ Agent)
# ==========================================

def append_to_state(
    tool_context: ToolContext, field: str, response: str
) -> dict[str, str]:
    """Append new output to an existing state key."""
    existing_state = tool_context.state.get(field, [])
    tool_context.state[field] = existing_state + [response]
    logging.info(f"[Added to {field}] {response}")
    return {"status": "success"}

def write_file(
    tool_context: ToolContext,
    directory: str,
    filename: str,
    content: str
) -> dict[str, str]:
    """Write content to a .txt file."""
    target_path = os.path.join(directory, filename)
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(content)
    return {"status": "success"}

# ==========================================
# 2. Agents (ฝั่งสืบสวน - Parallel)
# ==========================================

admirer_agent = Agent(
    name="admirer_agent",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Researches only the positive achievements and contributions.",
    instruction="""
    TOPIC: { TOPIC? }
    JUDGE_FEEDBACK: { judge_feedback? }

    INSTRUCTIONS:
    1. You are the Defense Attorney (The Admirer) for { TOPIC? }.
    2. Use your Wikipedia tool EXACTLY ONCE to search for: "{ TOPIC? } achievements".
    3. Read the result and write a short summary of the positive achievements.
    4. Use the 'append_to_state' tool EXACTLY ONCE to save your summary to the field 'pos_data'.
    5. CRITICAL: After calling 'append_to_state', you MUST STOP. Do not use any more tools.
    """,
    before_model_callback=log_query_to_model,
    after_model_callback=log_model_response,
    tools=[
        LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())),
        append_to_state,
    ]
)

critic_agent = Agent(
    name="critic_agent",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Researches only the controversies, failures, and criticisms.",
    instruction="""
    TOPIC: { TOPIC? }
    JUDGE_FEEDBACK: { judge_feedback? }

    INSTRUCTIONS:
    1. You are the Prosecutor (The Critic) for { TOPIC? }.
    2. Use your Wikipedia tool EXACTLY ONCE to search for: "{ TOPIC? } controversies".
    3. Read the result and write a short summary of the criticisms or failures.
    4. Use the 'append_to_state' tool EXACTLY ONCE to save your summary to the field 'neg_data'.
    5. CRITICAL: After calling 'append_to_state', you MUST STOP. Do not use any more tools.
    """,
    before_model_callback=log_query_to_model,
    after_model_callback=log_model_response,
    tools=[
        LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())),
        append_to_state,
    ]
)

investigation_team = ParallelAgent(
    name="investigation_team",
    sub_agents=[admirer_agent, critic_agent]
)

# ==========================================
# 3. Agents (ฝั่งตัดสินและควบคุมลูป - Loop)
# ==========================================

judge_agent = Agent(
    name="judge_agent",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Evaluates if the gathered data is balanced and sufficient.",
    instruction="""
    TOPIC: { TOPIC? }
    POSITIVE DATA: { pos_data? }
    NEGATIVE DATA: { neg_data? }

    INSTRUCTIONS:
    - You are the Judge.
    - Check POSITIVE DATA and NEGATIVE DATA. 
    - If BOTH sides have data, you MUST call the 'exit_loop' tool IMMEDIATELY and STOP.
    - If any side is completely empty, use 'append_to_state' EXACTLY ONCE to write feedback to 'judge_feedback', then STOP.
    """,
    before_model_callback=log_query_to_model,
    after_model_callback=log_model_response,
    tools=[append_to_state, exit_loop]
)

court_session = LoopAgent(
    name="court_session",
    description="Iterates through research and review to build a balanced case.",
    sub_agents=[
        investigation_team,
        judge_agent
    ],
    max_iterations=4, 
)

# ==========================================
# 4. Agents (ฝั่งสรุปผล - Sequential & File Writer)
# ==========================================

verdict_writer = Agent(
    name="verdict_writer",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Writes the final balanced historical report.",
    instruction="""
    TOPIC: { TOPIC? }
    POSITIVE DATA: { pos_data? }
    NEGATIVE DATA: { neg_data? }

    INSTRUCTIONS:
    - Act as an objective historian. Write a comprehensive, neutral report about { TOPIC? } in Thai language.
    - Compare and contrast the POSITIVE DATA and NEGATIVE DATA.
    - Summarize the final verdict.
    - Use your 'write_file' tool to create a .txt file:
        - filename: "verdict.txt"
        - directory: "historical_reports"
        - content: The full report you just wrote.
    """,
    generate_content_config=types.GenerateContentConfig(temperature=0),
    tools=[write_file],
)

historical_court_system = SequentialAgent(
    name="historical_court_system",
    description="The complete flow for the Historical Court.",
    sub_agents=[
        court_session,   
        verdict_writer   
    ],
)

# ==========================================
# 5. Root Agent (จุดเริ่มต้น)
# ==========================================

root_agent = Agent(
    name="greeter",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Welcomes the user and asks for a historical topic.",
    instruction="""
    INSTRUCTIONS:
    - Greet the user in Thai: "สวัสดีครับ ผมคือ AI ศาลประวัติศาสตร์ โปรดระบุชื่อบุคคลหรือเหตุการณ์ที่คุณต้องการให้สืบสวนครับ"
    - Wait for the user to reply.
    - When the user replies, use the 'append_to_state' tool (field="TOPIC", response=user's input) to store their answer.
    - IMMEDIATELY after saving the state, transfer the conversation to the 'historical_court_system' agent. Do not ask any more questions.
    """,
    generate_content_config=types.GenerateContentConfig(temperature=0),
    tools=[append_to_state],
    sub_agents=[historical_court_system],
)