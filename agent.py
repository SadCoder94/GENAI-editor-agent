import os
import logging
import google.cloud.logging
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

import google.auth
import google.auth.transport.requests
import google.oauth2.id_token

# --- Setup Logging and Environment ---

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

model_name = os.getenv("MODEL")

# --- Editing Assistant Tools ---

def save_user_requirements(
    tool_context: ToolContext, requirements: str
) -> dict[str, str]:
    """Saves the user's requested topic, style, length, etc., to the state."""
    tool_context.state["USER_REQUIREMENTS"] = requirements
    logging.info(f"[State updated] Added to USER_REQUIREMENTS: {requirements}")
    return {"status": "success"}

# Configuring a tool for the plagiarism checker (using Wikipedia as an external source proxy)
wikipedia_tool = LangchainTool(
    tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
)

# --- Agents ---

# 1. Content Generator Agent
content_generator = Agent(
    name="content_generator",
    model=model_name,
    description="Produces the initial draft based on topic and user requirements.",
    instruction="""
    You are an expert creative writer and content generator. Your task is to produce an
    initial draft of an article, short story, or essay.

    Review the user's requirements carefully, paying attention to the topic, sentiment, 
    genre, and length requested. Generate a high-quality draft that meets all criteria.

    USER_REQUIREMENTS:
    { USER_REQUIREMENTS }
    """,
    output_key="initial_draft"
)

# 2. Formatter Agent
formatter_agent = Agent(
    name="formatter_agent",
    model=model_name,
    description="Applies structures such as headings, bullet points, and citations.",
    instruction="""
    You are a meticulous editor and formatter. Your task is to take the INITIAL_DRAFT 
    and apply excellent structure.

    - Add appropriate headings and subheadings.
    - Use bullet points where they improve readability.
    - Ensure proper paragraph breaks and formatting.
    - Add placeholder citations or format existing ones.

    INITIAL_DRAFT:
    { initial_draft }
    """,
    output_key="formatted_draft"
)

# 3. Plagiarism Checker Agent
plagiarism_checker = Agent(
    name="plagiarism_checker",
    model=model_name,
    description="Compares text against external sources to flag potential plagiarism.",
    instruction="""
    You are a plagiarism and fact-checking assistant. Your goal is to review the 
    FORMATTED_DRAFT and verify its originality.

    - Use the Wikipedia tool to check key phrases or factual claims against external sources.
    - Flag any sections that appear highly similar to existing sources.
    - Provide a final report containing the formatted draft followed by your plagiarism analysis.
        - If issues are found, list them clearly for revision and conclude your report with 'STATUS: ISSUES FOUND'.
        - If the text is completely original and accurate, provide the final text and conclude with 'STATUS: ALL CLEAR'.

    FORMATTED_DRAFT:
    { formatted_draft }
    """,
    tools=[wikipedia_tool],
    output_key="plagiarism_feedback"
)

# 4. Revision Agent
revision_agent = Agent(
    name="revision_agent",
    model=model_name,
    description="Revises content based on plagiarism checker feedback.",
    instruction="""
    You are a meticulous Revision Editor. Your task is to take the FORMATTED_DRAFT 
    and the PLAGIARISM_FEEDBACK, and rewrite the content to fix all flagged issues.
    Ensure the revised text remains well-formatted.

    FORMATTED_DRAFT:
    { formatted_draft }

    PLAGIARISM_FEEDBACK:
    { plagiarism_feedback }
    """,
    output_key="formatted_draft"
)

editing_workflow = Agent(
    name="editing_workflow",
    model=model_name,
    description="Coordinates the drafting, formatting, checking, and revising of content.",
    instruction="""
    You manage the editing pipeline. Follow these steps strictly:
    1. Delegate to 'content_generator' to write the initial draft.
    2. Delegate to 'formatter_agent' to structure the draft.
    3. Delegate to 'plagiarism_checker' to verify originality.
    4. Review the checker's output. If it says 'STATUS: ISSUES FOUND', delegate to 'revision_agent' to fix the draft, then repeat Step 3.
    5. Once 'plagiarism_checker' says 'STATUS: ALL CLEAR', your job is done. Return the final approved content.
    """,
    sub_agents=[
        content_generator,  # Step 1: Draft
        formatter_agent,    # Step 2: Format
        plagiarism_checker, # Step 3: Check originality
        revision_agent      # Step 4: Revise if necessary (loops back to Step 3)
    ]
)

root_agent = Agent(
    name="workflow_manager",
    model=model_name,
    description="The central controller that receives user requirements and manages the workflow.",
    instruction="""
    You are the Workflow Manager for an AI Editing Assistant. 
    - Greet the user and ask for their content requirements (topic, style, sentiment/genre, length).
    - When the user provides their requirements, use the 'save_user_requirements' tool to save their response.
    - After saving the state, transfer control to the 'editing_workflow' agent to generate the content.
    """,
    tools=[save_user_requirements],
    sub_agents=[editing_workflow]
)