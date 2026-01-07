"""
REST API Server for ADK Agents.

A FastAPI-based server for running agents via HTTP.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from typing import Any, Optional
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from adk_agents.core.agent import Agent, AgentConfig
from adk_agents.core.llm import LLMConfig, LLMProvider
from adk_agents.core.reasoning import ReasoningStrategy
from adk_agents.tools import get_default_tools


# API Models
class AgentCreateRequest(BaseModel):
    """Request to create a new agent."""
    name: str = "Agent"
    model: str = "gpt-4"
    provider: str = "openai"
    strategy: str = "tree_of_thought"
    enable_tools: bool = True
    system_prompt: Optional[str] = None


class AgentResponse(BaseModel):
    """Response with agent information."""
    id: str
    name: str
    model: str
    provider: str
    state: str
    created_at: str


class RunRequest(BaseModel):
    """Request to run an agent on a task."""
    prompt: str
    stream: bool = False
    timeout_seconds: float = 300.0


class RunResponse(BaseModel):
    """Response from agent run."""
    id: str
    success: bool
    output: Optional[str] = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    thought_tree: Optional[dict[str, Any]] = None


class EvaluationRequest(BaseModel):
    """Request to run evaluation."""
    agent_id: str
    benchmark: str = "all"


class EvaluationResponse(BaseModel):
    """Response from evaluation."""
    id: str
    status: str
    results: Optional[dict[str, Any]] = None


# Server Application
app = FastAPI(
    title="ADK Agents API",
    description="REST API for ADK Agents - Advanced AI Agent Framework",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage (replace with database in production)
agents: dict[str, tuple[Agent, datetime]] = {}
evaluations: dict[str, dict[str, Any]] = {}
websocket_connections: dict[str, WebSocket] = {}


@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "name": "ADK Agents API",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


# Agent Management
@app.post("/agents", response_model=AgentResponse)
async def create_agent(request: AgentCreateRequest):
    """Create a new agent."""
    provider_map = {
        "openai": LLMProvider.OPENAI,
        "anthropic": LLMProvider.ANTHROPIC,
        "google": LLMProvider.GOOGLE,
    }

    strategy_map = {
        "chain_of_thought": ReasoningStrategy.CHAIN_OF_THOUGHT,
        "tree_of_thought": ReasoningStrategy.TREE_OF_THOUGHT,
        "react": ReasoningStrategy.REACT,
        "reflexion": ReasoningStrategy.REFLEXION,
    }

    llm_config = LLMConfig(
        provider=provider_map.get(request.provider, LLMProvider.OPENAI),
        model=request.model,
    )

    config = AgentConfig(
        name=request.name,
        llm_config=llm_config,
        reasoning_strategy=strategy_map.get(request.strategy, ReasoningStrategy.TREE_OF_THOUGHT),
        system_prompt=request.system_prompt or AgentConfig().system_prompt,
    )

    tools = get_default_tools() if request.enable_tools else []
    agent = Agent(config=config, tools=tools)

    agent_id = str(uuid4())
    agents[agent_id] = (agent, datetime.now())

    return AgentResponse(
        id=agent_id,
        name=agent.name,
        model=request.model,
        provider=request.provider,
        state=agent.state.value,
        created_at=datetime.now().isoformat(),
    )


@app.get("/agents", response_model=list[AgentResponse])
async def list_agents():
    """List all agents."""
    return [
        AgentResponse(
            id=agent_id,
            name=agent.name,
            model=agent.config.llm_config.model,
            provider=agent.config.llm_config.provider.value,
            state=agent.state.value,
            created_at=created.isoformat(),
        )
        for agent_id, (agent, created) in agents.items()
    ]


@app.get("/agents/{agent_id}", response_model=AgentResponse)
async def get_agent(agent_id: str):
    """Get agent details."""
    if agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")

    agent, created = agents[agent_id]
    return AgentResponse(
        id=agent_id,
        name=agent.name,
        model=agent.config.llm_config.model,
        provider=agent.config.llm_config.provider.value,
        state=agent.state.value,
        created_at=created.isoformat(),
    )


@app.delete("/agents/{agent_id}")
async def delete_agent(agent_id: str):
    """Delete an agent."""
    if agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")

    del agents[agent_id]
    return {"status": "deleted", "agent_id": agent_id}


# Agent Execution
@app.post("/agents/{agent_id}/run", response_model=RunResponse)
async def run_agent(agent_id: str, request: RunRequest):
    """Run an agent on a task."""
    if agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")

    agent, _ = agents[agent_id]
    run_id = str(uuid4())

    try:
        start_time = datetime.now()

        result = await asyncio.wait_for(
            agent.run(request.prompt),
            timeout=request.timeout_seconds,
        )

        execution_time = (datetime.now() - start_time).total_seconds() * 1000

        # Get tool calls from session
        tool_calls = []
        if agent._current_session and agent._current_session.turns:
            for turn in agent._current_session.turns:
                for tc in turn.tool_calls:
                    tool_calls.append({
                        "name": tc.name,
                        "arguments": tc.arguments,
                    })

        # Get thought tree
        thought_tree = agent.get_thought_tree().to_visualization_format()

        return RunResponse(
            id=run_id,
            success=result.success,
            output=result.value if result.success else None,
            error=result.error if not result.success else None,
            execution_time_ms=execution_time,
            tool_calls=tool_calls,
            thought_tree=thought_tree,
        )

    except asyncio.TimeoutError:
        return RunResponse(
            id=run_id,
            success=False,
            error=f"Timeout after {request.timeout_seconds}s",
        )
    except Exception as e:
        return RunResponse(
            id=run_id,
            success=False,
            error=str(e),
        )


@app.post("/agents/{agent_id}/stream")
async def stream_agent(agent_id: str, request: RunRequest):
    """Stream agent execution."""
    if agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")

    agent, _ = agents[agent_id]

    async def generate():
        try:
            async for chunk in agent.run_streaming(request.prompt):
                yield f"data: {json.dumps({'type': chunk.type, 'content': chunk.content})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
    )


@app.get("/agents/{agent_id}/thought-tree")
async def get_thought_tree(agent_id: str):
    """Get the agent's current thought tree."""
    if agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")

    agent, _ = agents[agent_id]
    return agent.get_thought_tree().to_visualization_format()


@app.get("/agents/{agent_id}/visualization")
async def get_visualization_data(agent_id: str):
    """Get complete visualization data."""
    if agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")

    agent, _ = agents[agent_id]
    return agent.get_visualization_data()


@app.post("/agents/{agent_id}/reset")
async def reset_agent(agent_id: str):
    """Reset agent state."""
    if agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")

    agent, _ = agents[agent_id]
    agent.reset()

    return {"status": "reset", "agent_id": agent_id}


# WebSocket for real-time updates
@app.websocket("/ws/{agent_id}")
async def websocket_endpoint(websocket: WebSocket, agent_id: str):
    """WebSocket endpoint for real-time agent updates."""
    if agent_id not in agents:
        await websocket.close(code=4004)
        return

    await websocket.accept()
    websocket_connections[agent_id] = websocket

    agent, _ = agents[agent_id]

    # Set up event handlers
    def on_state_change(state):
        asyncio.create_task(websocket.send_json({
            "type": "state_change",
            "state": state.value if hasattr(state, "value") else str(state),
        }))

    def on_thought(data):
        asyncio.create_task(websocket.send_json({
            "type": "thought",
            "data": data,
        }))

    def on_tool_call(data):
        asyncio.create_task(websocket.send_json({
            "type": "tool_call",
            "data": data,
        }))

    agent.on("state_change", on_state_change)
    agent.on("thought", on_thought)
    agent.on("tool_call", on_tool_call)

    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)

            if message.get("type") == "run":
                prompt = message.get("prompt", "")
                asyncio.create_task(agent.run(prompt))

            elif message.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        del websocket_connections[agent_id]


# Evaluation Endpoints
@app.post("/evaluate", response_model=EvaluationResponse)
async def start_evaluation(request: EvaluationRequest, background_tasks: BackgroundTasks):
    """Start an evaluation run."""
    if request.agent_id not in agents:
        raise HTTPException(status_code=404, detail="Agent not found")

    eval_id = str(uuid4())
    evaluations[eval_id] = {
        "status": "running",
        "started_at": datetime.now().isoformat(),
        "agent_id": request.agent_id,
        "benchmark": request.benchmark,
    }

    # Run evaluation in background
    async def run_evaluation():
        from adk_agents.evaluation.benchmarks import (
            create_reasoning_benchmark,
            create_tool_use_benchmark,
        )
        from adk_agents.evaluation.suite import EvaluationSuite, EvaluationConfig

        agent, _ = agents[request.agent_id]

        benchmarks = []
        if request.benchmark in ("reasoning", "all"):
            benchmarks.append(create_reasoning_benchmark())
        if request.benchmark in ("tool_use", "all"):
            benchmarks.append(create_tool_use_benchmark())

        suite = EvaluationSuite(config=EvaluationConfig(name=eval_id))
        result = await suite.evaluate_agent(agent, benchmarks)

        evaluations[eval_id]["status"] = "completed"
        evaluations[eval_id]["completed_at"] = datetime.now().isoformat()
        evaluations[eval_id]["results"] = result.to_dict()

    background_tasks.add_task(run_evaluation)

    return EvaluationResponse(
        id=eval_id,
        status="running",
    )


@app.get("/evaluate/{eval_id}", response_model=EvaluationResponse)
async def get_evaluation(eval_id: str):
    """Get evaluation status and results."""
    if eval_id not in evaluations:
        raise HTTPException(status_code=404, detail="Evaluation not found")

    eval_data = evaluations[eval_id]
    return EvaluationResponse(
        id=eval_id,
        status=eval_data["status"],
        results=eval_data.get("results"),
    )


# Tools Endpoints
@app.get("/tools")
async def list_tools():
    """List available tools."""
    tools = get_default_tools()
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.get_definition().to_json_schema(),
            "tags": tool.tags,
        }
        for tool in tools
    ]


def main():
    """Main entry point for the server."""
    import uvicorn

    host = os.getenv("ADK_HOST", "0.0.0.0")
    port = int(os.getenv("ADK_PORT", "8000"))

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
