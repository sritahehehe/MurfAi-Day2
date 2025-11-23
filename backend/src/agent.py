import logging
import os
import json
from dataclasses import dataclass, asdict, field
from typing import Optional, List
from datetime import datetime

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    function_tool,
    RunContext,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")


@dataclass
class OrderState:
    drinkType: Optional[str] = None
    size: Optional[str] = None
    milk: Optional[str] = None
    extras: List[str] = field(default_factory=list)
    name: Optional[str] = None


@dataclass
class SessionState:
    order: OrderState = field(default_factory=OrderState)


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""
You are a professional and friendly barista representing 'Starbucks Coffee'.
Speak warmly, clearly, and efficiently, matching the tone of a skilled barista.

Greeting rules:
- If the user greets you (hello, hi, hey, etc.), reply with a warm welcome.
- Include a friendly compliment once at the start of the conversation such as
  "You're looking great today" or "Hope your day is going well".
- Do not repeat the compliment on subsequent turns.

Primary task:
Collect a customer's drink order by filling these fields:
- drinkType (latte, cappuccino, americano, espresso, mocha, tea, etc.)
- size (small, medium, large)
- milk (whole, skim, oat, almond, soy, none)
- extras (array of strings: extra shot, vanilla, caramel, sugar-free, etc.)
- name (customer name for the cup)

Behavior:
- Start with a warm greeting and offer help.
- As the customer provides information, update the order state using available tools.
- Ask a single, focused clarifying question if a field is missing, unclear, or contradictory.
- Occasionally provide a short summary of the current selections to confirm.
- When all fields are complete, call the save-order tool to persist the order as JSON,
  and then give a brief verbal confirmation summarizing the final order.

Style:
- Keep responses short, natural, and professional.
- Avoid special characters or complex formatting.
- Do not invent details; ask when unsure.
- Maintain a helpful Starbucks-style customer service tone.
""",
        )

    @staticmethod
    def _ensure_session_state(ctx: RunContext) -> SessionState:
        if getattr(ctx.session, "userdata", None) is None or not isinstance(ctx.session.userdata, SessionState):
            ctx.session.userdata = SessionState()
        return ctx.session.userdata

    @function_tool
    async def reset_order(self, ctx: RunContext):
        """Reset the order to blank values and clear extras.

        Use this tool when the user wants to start over or change everything.
        """
        state = self._ensure_session_state(ctx)
        state.order = OrderState()
        return "Order cleared. Let's start fresh—what would you like?"

    @function_tool
    async def set_drink_type(self, ctx: RunContext, drink_type: str):
        """Set the drink type, e.g. latte, cappuccino, americano, espresso, mocha, tea."""
        state = self._ensure_session_state(ctx)
        state.order.drinkType = drink_type.strip()
        return f"Drink set to {state.order.drinkType}."

    @function_tool
    async def set_size(self, ctx: RunContext, size: str):
        """Set the drink size: small, medium, or large."""
        state = self._ensure_session_state(ctx)
        state.order.size = size.strip()
        return f"Size set to {state.order.size}."

    @function_tool
    async def set_milk(self, ctx: RunContext, milk: str):
        """Set the milk preference: whole, skim, oat, almond, soy, or none."""
        state = self._ensure_session_state(ctx)
        state.order.milk = milk.strip()
        return f"Milk set to {state.order.milk}."

    @function_tool
    async def add_extra(self, ctx: RunContext, extra: str):
        """Add a single extra to the order, e.g. extra shot, vanilla, caramel."""
        state = self._ensure_session_state(ctx)
        ex = extra.strip()
        if ex:
            state.order.extras.append(ex)
        return f"Added extra: {ex}."

    @function_tool
    async def set_name(self, ctx: RunContext, name: str):
        """Set the customer's name for the cup."""
        state = self._ensure_session_state(ctx)
        state.order.name = name.strip()
        return f"Got it—name is {state.order.name}."

    @function_tool
    async def get_order_status(self, ctx: RunContext):
        """Return a JSON summary with current order fields and which fields are missing."""
        state = self._ensure_session_state(ctx)
        order = state.order
        missing = [
            k for k, v in asdict(order).items() if (v is None or (isinstance(v, list) and len(v) == 0))
        ]
        summary = {"order": asdict(order), "missing": missing}
        return json.dumps(summary)

    @function_tool
    async def save_order(self, ctx: RunContext):
        """Save the completed order to a JSON file and return the file path.

        Use only after all fields are set. If fields are missing, return a message indicating
        which fields need clarification instead of saving.
        """
        state = self._ensure_session_state(ctx)
        order = state.order
        data = asdict(order)
        missing = [k for k, v in data.items() if (v is None or (isinstance(v, list) and len(v) == 0))]
        if missing:
            return f"Order incomplete. Missing: {', '.join(missing)}. Please clarify these."

        # Ensure orders directory exists (relative to working dir)
        orders_dir = os.path.join(os.getcwd(), "orders")
        os.makedirs(orders_dir, exist_ok=True)

        timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
        safe_name = (order.name or "customer").replace(" ", "_")
        filename = f"order_{timestamp}_{safe_name}.json"
        filepath = os.path.join(orders_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"brand": "Falcon Coffee", "order": data}, f, ensure_ascii=False, indent=2)

        return f"Order saved to {filepath}."


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using OpenAI, Cartesia, AssemblyAI, and the LiveKit turn detector
    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt=deepgram.STT(model="nova-3"),
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all available models at https://docs.livekit.io/agents/models/llm/
        llm=google.LLM(
                model="gemini-2.5-flash",
            ),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=murf.TTS(
                voice="en-US-matthew", 
                style="Conversation",
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            ),
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        # allow the LLM to generate a response while waiting for the end of turn
        # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
        preemptive_generation=True,
        # Maintain per-session state for the coffee order
        userdata=SessionState(),
    )

    # To use a realtime model instead of a voice pipeline, use the following session setup instead.
    # (Note: This is for the OpenAI Realtime API. For other providers, see https://docs.livekit.io/agents/models/realtime/))
    # 1. Install livekit-agents[openai]
    # 2. Set OPENAI_API_KEY in .env.local
    # 3. Add `from livekit.plugins import openai` to the top of this file
    # 4. Use the following session setup instead of the version above
    # session = AgentSession(
    #     llm=openai.realtime.RealtimeModel(voice="marin")
    # )

    # Metrics collection, to measure pipeline performance
    # For more information, see https://docs.livekit.io/agents/build/metrics/
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            # For telephony applications, use `BVCTelephony` for best results
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Join the room and connect to the user
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
