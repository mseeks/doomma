"""The agent's single decision-maker.

One model call per tick: it sees the frame sequence plus a tiny HUD and the
recent-action trail, and returns one action word. There is no tier escalation,
no heuristic policy, and no deterministic guard over its choice — whatever the
model picks (that parses to a valid action) is what the game executes. When the
output can't be parsed, the configured fallback stands in and the decision is
marked accordingly.
"""

from __future__ import annotations

from doomma.action import Action
from doomma.config import AgentConfig
from doomma.decision import PARSE_FAILURE_NOTE, Decision, DecisionContext
from doomma.ports import ModelRequest, VisionModel

# Floors and headroom for the context window. It must hold every attached frame
# (~image_tokens each), the system prompt, AND the full reasoning trace plus the
# action word (num_predict). If it can't, long traces get truncated, never emit
# an action, and fall back to NOOP — so we size it to all three plus slack.
_MIN_CONTEXT_TOKENS = 2048
_CONTEXT_HEADROOM_TOKENS = 1024


class Decider:
    """Turns a `DecisionContext` into a `Decision` via one model call."""

    def __init__(
        self,
        *,
        model: VisionModel,
        model_tag: str,
        system_prompt: str,
        config: AgentConfig,
    ) -> None:
        self._model = model
        self._model_tag = model_tag
        self._system_prompt = system_prompt
        self._config = config

    async def decide(self, context: DecisionContext) -> Decision:
        """Ask the model for one action and record how it answered."""
        request = ModelRequest(
            model=self._model_tag,
            system=self._system_prompt,
            prompt=context.to_prompt(),
            frames=context.frames,
            sampling=self._config.sampling,
            num_ctx=self._context_window_for(len(context.frames)),
        )
        response = await self._model.generate(request)
        action = Action.parse(response.text)
        return Decision(
            model=self._model_tag,
            action=action if action is not None else self._config.fallback_action,
            latency_ms=response.latency_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            raw_output=response.text,
            note="" if action is not None else PARSE_FAILURE_NOTE,
            thinking=response.thinking,
        )

    def _context_window_for(self, frame_count: int) -> int:
        """Size ``num_ctx`` to the frames, the prompt, and the reasoning trace."""
        frames = max(1, frame_count)
        budget = (
            self._config.image_tokens * frames
            + self._config.sampling.num_predict
            + _CONTEXT_HEADROOM_TOKENS
        )
        return max(_MIN_CONTEXT_TOKENS, budget)
