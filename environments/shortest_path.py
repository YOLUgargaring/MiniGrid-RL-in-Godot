from collections import deque
from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

from minigrid.core.actions import Actions
from minigrid.core.constants import DIR_TO_VEC, STATE_TO_IDX

from configs.doorkey import ENVIRONMENTS as DOORKEY_ENVIRONMENTS
from configs.dqn import EMPTY_ENVIRONMENTS
from environments.minigrid_episode import MiniGridEpisode


_DIRECTIONS = tuple((int(dx), int(dy)) for dx, dy in DIR_TO_VEC)
_OPEN, _CLOSED, _LOCKED = (STATE_TO_IDX[name] for name in ("open", "closed", "locked"))
_Position = tuple[int, int]


class _Terrain(NamedTuple):
    floor: frozenset[_Position]
    goal: _Position
    door: _Position | None
    key_matches_door: bool


class _State(NamedTuple):
    position: _Position
    direction: int
    key_position: _Position | None
    carrying_key: bool
    door_state: int | None


def shortest_path(episode: MiniGridEpisode) -> tuple[Actions, ...]:
    """Return a minimum-action route from the current state, independent of time remaining.

    Supports the Empty and DoorKey learning maps. The search reads the full
    world and leaves the episode untouched. Raises ValueError if no route exists.
    """
    if episode.env_id not in (*EMPTY_ENVIRONMENTS, *DOORKEY_ENVIRONMENTS):
        raise ValueError(f"no shortest-path oracle for {episode.env_id}")

    world = episode.env.unwrapped
    floor = set()
    goal = door = door_state = door_color = key_position = key_color = None
    if world.carrying is not None:
        key_color = world.carrying.color

    for y in range(world.height):
        for x in range(world.width):
            position = (x, y)
            cell = world.grid.get(x, y)
            if cell is None:
                floor.add(position)
            elif cell.type == "goal":
                goal = position
            elif cell.type == "door":
                door, door_state, door_color = position, cell.encode()[2], cell.color
            elif cell.type == "key":
                floor.add(position)
                key_position, key_color = position, cell.color

    if goal is None:
        raise ValueError("the grid has no goal")

    terrain = _Terrain(frozenset(floor), goal, door, key_color is not None and key_color == door_color)
    start = _State(episode.position, int(world.agent_dir), key_position, world.carrying is not None, door_state)
    return _search(terrain, start)


def _neighbors(terrain: _Terrain, state: _State) -> Iterator[tuple[Actions, _State]]:
    yield Actions.left, state._replace(direction=(state.direction - 1) % len(_DIRECTIONS))
    yield Actions.right, state._replace(direction=(state.direction + 1) % len(_DIRECTIONS))

    x, y = state.position
    dx, dy = _DIRECTIONS[state.direction]
    front = (x + dx, y + dy)
    if front == state.key_position:
        yield Actions.pickup, state._replace(key_position=None, carrying_key=True)
    elif front in terrain.floor:
        yield Actions.forward, state._replace(position=front)
        if state.carrying_key:
            yield Actions.drop, state._replace(key_position=front, carrying_key=False)
    elif front == terrain.goal:
        yield Actions.forward, state._replace(position=front)
    elif front == terrain.door:
        if state.door_state == _OPEN:
            yield Actions.forward, state._replace(position=front)
            yield Actions.toggle, state._replace(door_state=_CLOSED)
        elif state.door_state == _CLOSED or (
            state.door_state == _LOCKED and state.carrying_key and terrain.key_matches_door
        ):
            yield Actions.toggle, state._replace(door_state=_OPEN)


@lru_cache(maxsize=512)
def _search(terrain: _Terrain, start: _State) -> tuple[Actions, ...]:
    # Each action costs one step. Failed actions and done leave the search state unchanged.
    queue = deque([(start, ())])
    seen = {start}
    while queue:
        state, actions = queue.popleft()
        if state.position == terrain.goal:
            return actions
        for action, neighbor in _neighbors(terrain, state):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, (*actions, action)))
    raise ValueError("the goal is unreachable from this state")
