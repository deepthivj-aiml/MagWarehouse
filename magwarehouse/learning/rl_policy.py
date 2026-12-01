"""Train independent tabular Q-learning agents for synthetic carrier yielding."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class TrafficState(IntEnum):
    CLEAR = 0
    CONFLICT_PRIORITY = 1
    CONFLICT_YIELD = 2


class TrafficAction(IntEnum):
    MOVE = 0
    WAIT = 1


@dataclass(frozen=True)
class IndependentYieldAgent:
    carrier_id: str
    q_values: np.ndarray
    episodes: int
    mean_training_return: float

    def choose_action(self, state: TrafficState) -> TrafficAction:
        return TrafficAction(int(np.argmax(self.q_values[int(state)])))

    def metrics_row(self) -> dict[str, int | float | str]:
        return {
            "carrier_id": self.carrier_id,
            "training_source": "synthetic_multi_agent_traffic",
            "episodes": self.episodes,
            "mean_training_return": self.mean_training_return,
            "clear_move_q": float(self.q_values[TrafficState.CLEAR, TrafficAction.MOVE]),
            "clear_wait_q": float(self.q_values[TrafficState.CLEAR, TrafficAction.WAIT]),
            "priority_move_q": float(self.q_values[TrafficState.CONFLICT_PRIORITY, TrafficAction.MOVE]),
            "yield_move_q": float(self.q_values[TrafficState.CONFLICT_YIELD, TrafficAction.MOVE]),
            "yield_wait_q": float(self.q_values[TrafficState.CONFLICT_YIELD, TrafficAction.WAIT]),
            "clear_action": self.choose_action(TrafficState.CLEAR).name.lower(),
            "priority_action": self.choose_action(TrafficState.CONFLICT_PRIORITY).name.lower(),
            "yield_action": self.choose_action(TrafficState.CONFLICT_YIELD).name.lower(),
        }


def train_yield_agents(
    carrier_ids: list[str], seed: int, episodes: int = 2500
) -> tuple[dict[str, IndependentYieldAgent], list[dict[str, int | float | str]]]:
    if not carrier_ids or episodes < 1:
        raise ValueError("training requires carrier IDs and at least one episode")
    agents: dict[str, IndependentYieldAgent] = {}
    rows = []
    for index, carrier_id in enumerate(carrier_ids):
        agent = _train_agent(carrier_id, seed + index, episodes)
        agents[carrier_id] = agent
        rows.append(agent.metrics_row())
    return agents, rows


def _train_agent(carrier_id: str, seed: int, episodes: int) -> IndependentYieldAgent:
    rng = np.random.default_rng(seed)
    q_values = np.zeros((3, 2), dtype=float)
    episode_returns = []
    for episode in range(episodes):
        state = TrafficState(int(rng.choice(3)))
        total_return = 0.0
        epsilon = max(0.03, 0.45 * (1.0 - episode / episodes))
        for _ in range(12):
            if rng.random() < epsilon:
                action = TrafficAction(int(rng.integers(0, 2)))
            else:
                action = TrafficAction(int(np.argmax(q_values[int(state)])))
            reward, next_state = _traffic_transition(state, action, rng)
            old_value = q_values[int(state), int(action)]
            next_value = float(np.max(q_values[int(next_state)]))
            q_values[int(state), int(action)] = old_value + 0.2 * (
                reward + 0.9 * next_value - old_value
            )
            total_return += reward
            state = next_state
        episode_returns.append(total_return)
    return IndependentYieldAgent(
        carrier_id, q_values, episodes, float(np.mean(episode_returns))
    )


def _traffic_transition(
    state: TrafficState, action: TrafficAction, rng: np.random.Generator
) -> tuple[float, TrafficState]:
    if state is TrafficState.CLEAR:
        if action is TrafficAction.MOVE:
            next_state = (
                TrafficState.CONFLICT_YIELD
                if rng.random() < 0.15
                else TrafficState.CLEAR
            )
            return 1.0, next_state
        return -0.3, TrafficState.CLEAR
    if state is TrafficState.CONFLICT_PRIORITY:
        return (1.2, TrafficState.CLEAR) if action is TrafficAction.MOVE else (-0.2, state)
    if action is TrafficAction.WAIT:
        next_state = TrafficState.CLEAR if rng.random() < 0.7 else state
        return 0.4, next_state
    return -3.0, state
