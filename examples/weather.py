import os
import sys
from pathlib import Path

# Prefer local source checkout without requiring a global install
_project_root = Path(__file__).resolve().parents[1]
_src_path = _project_root / "src"
if _src_path.exists() and str(_src_path) not in sys.path:
    sys.path.insert(0, str(_src_path))

import parlant.sdk as p


def _select_nlp_provider() -> p.Callable[[p.Container], p.NLPService]:
    # Prefer OpenAI if key is present
    if os.getenv("OPENAI_API_KEY"):
        return p.NLPServices.openai
    # Fall back to Ollama if host is configured; this assumes a local Ollama server
    # and a chat model pulled (e.g., `ollama pull llama3.1:8b`)
    if os.getenv("OLLAMA_HOST") or os.getenv("OLLAMA_BASE_URL"):
        return p.NLPServices.ollama
    # As a last resort, provide a clear error message
    print(
        "Missing NLP provider configuration. Set OPENAI_API_KEY for OpenAI, "
        "or configure OLLAMA_HOST/OLLAMA_BASE_URL for Ollama.",
        file=sys.stderr,
    )
    sys.exit(1)


@p.tool
async def get_weather(context: p.ToolContext, city: str) -> p.ToolResult:
    # Your weather API logic here
    return p.ToolResult(f"Sunny, 72°F in {city}")


@p.tool
async def get_datetime(context: p.ToolContext) -> p.ToolResult:
    from datetime import datetime
    return p.ToolResult(datetime.now())


async def main():
    async with p.Server(nlp_service=_select_nlp_provider()) as server:
        agent = await server.create_agent(
            name="WeatherBot",
            description="Helpful weather assistant",
        )

        # Update context on every response
        await agent.create_variable(name="current-datetime", tool=get_datetime)

        # Define agent behavior
        await agent.create_guideline(
            condition="User asks about weather",
            action=(
                "Get current weather and provide a friendly response with suggestions"
            ),
            tools=[get_weather],
        )

        # The playground will be available at http://localhost:8800


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())