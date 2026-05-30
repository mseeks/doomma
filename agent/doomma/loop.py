"""The game loop — deliberately thin.

Every tick: observe, summarize the HUD, ask the model for one action, step the
game, narrate it. There is no tier router, no heuristic policy, and no
deterministic guard over the model's choice; the only non-model behaviour here
is episode reset and shipping telemetry.

Memory is a short rolling trail of recent actions paired with a rolling buffer
of recent frames (oldest→newest), so the model can perceive motion from the
pixels and correlate it with what it just did.
"""

from __future__ import annotations

from collections import deque

from doomma.action import Action
from doomma.config import AgentConfig
from doomma.decider import Decider
from doomma.decision import DecisionContext
from doomma.observation import GameState
from doomma.perception import Frame, Hud
from doomma.ports import Environment, TelemetrySink


class GameLoop:
    """Drives one agent through episodes until cancelled."""

    def __init__(
        self,
        *,
        environment: Environment,
        decider: Decider,
        telemetry: TelemetrySink,
        config: AgentConfig,
    ) -> None:
        self._environment = environment
        self._decider = decider
        self._telemetry = telemetry
        self._config = config
        self._recent_actions: deque[Action] = deque(maxlen=config.memory.recent_actions)
        self._frames: deque[Frame] = deque(maxlen=config.vision.frames)

    async def run(self) -> None:
        """Play forever: reset on episode end, decide-and-step otherwise."""
        self._telemetry.publish_status("resetting")
        state = await self._environment.reset()
        self._broadcast(state)

        while True:
            if state.terminal:
                self._telemetry.publish_status("episode done; resetting")
                state = await self._environment.reset()
                self._recent_actions.clear()
                self._frames.clear()
                self._broadcast(state)
                continue

            if state.frame is not None:
                self._frames.append(state.frame)

            context = DecisionContext(
                frames=tuple(self._frames),
                hud=Hud.from_variables(
                    state.variables, tic=state.tic, total_reward=state.total_reward
                ),
                memory=self._recent_action_trail(),
            )
            decision = await self._decider.decide(context)
            self._telemetry.publish_decision(
                decision, raw_max=self._config.telemetry.raw_output_max_bytes
            )
            self._recent_actions.append(decision.action)

            state = await self._environment.step(decision.action, self._config.tic_skip)
            self._broadcast(state)

    def _recent_action_trail(self) -> str:
        """The recent actions as a human-readable trail for the prompt."""
        return " → ".join(action.value for action in self._recent_actions)

    def _broadcast(self, state: GameState) -> None:
        """Ship the latest frame and game-state telemetry for one observation."""
        if state.frame is not None:
            self._telemetry.publish_frame(state.frame)
        self._telemetry.publish_game_state(state)
