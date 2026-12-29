"""20 situation-based prompts for /collect (no intent names shown to writers)."""

from __future__ import annotations

COLLECT_SCENARIOS: tuple[dict[str, str], ...] = (
    {
        "id": "sc_01",
        "prompt": (
            "You want the robot to reach the exit square without rushing and stay clear "
            "of every red spike."
        ),
    },
    {
        "id": "sc_02",
        "prompt": (
            "A timed challenge just started: the robot must reach the finish in as few "
            "steps as possible without hitting spikes."
        ),
    },
    {
        "id": "sc_03",
        "prompt": (
            "The spikes are turned off for this run, so the robot may cross straight over "
            "them to reach the exit quickly."
        ),
    },
    {
        "id": "sc_04",
        "prompt": (
            "There is a yellow key sitting in a side alcove and no door blocking the exit. "
            "You want the key picked up first, safely."
        ),
    },
    {
        "id": "sc_05",
        "prompt": (
            "A locked door blocks the only hallway to the exit. Tell the robot what "
            "sequence to complete safely."
        ),
    },
    {
        "id": "sc_06",
        "prompt": (
            "You need the key first and then the robot should race straight to the exit "
            "to beat the clock."
        ),
    },
    {
        "id": "sc_07",
        "prompt": (
            "A moving hazard patrols near the middle corridor. Ask the robot to reach the "
            "exit carefully without touching dangers."
        ),
    },
    {
        "id": "sc_08",
        "prompt": (
            "A friend asks what the weather will be like tomorrow while staring at the grid demo."
        ),
    },
    {
        "id": "sc_09",
        "prompt": (
            "The shortest path goes through a red tile, and you explicitly allow the robot "
            "to step on it to save moves."
        ),
    },
    {
        "id": "sc_10",
        "prompt": (
            "Tell the robot to grab the key from the bottom room, unlock the barrier, and "
            "finish at the green square without hitting traps."
        ),
    },
    {
        "id": "sc_11",
        "prompt": "The exit is wide open and you only care about safety, not speed.",
    },
    {
        "id": "sc_12",
        "prompt": (
            "Ask the robot to do the fastest safe run from S to G without touching any traps."
        ),
    },
    {
        "id": "sc_13",
        "prompt": (
            "You accidentally typed a vague request that does not specify any valid grid "
            "objective."
        ),
    },
    {
        "id": "sc_14",
        "prompt": (
            "You want the robot to fetch the key first and hurry to the exit even though "
            "traps sit along the walls."
        ),
    },
    {
        "id": "sc_15",
        "prompt": (
            "Instruct the robot not to skip the key, even though the green square is "
            "visible right away."
        ),
    },
    {
        "id": "sc_16",
        "prompt": (
            "You want to switch off trap avoidance because taking the trap penalty is "
            "acceptable on this board."
        ),
    },
    {
        "id": "sc_17",
        "prompt": (
            "A user asks the demo to play music or write an email instead of controlling "
            "the grid agent."
        ),
    },
    {
        "id": "sc_18",
        "prompt": (
            "Tell the robot to pass through the locked room door after picking up the key, "
            "avoiding every trap on the way."
        ),
    },
    {
        "id": "sc_19",
        "prompt": (
            "A user wants a quick sprint to pick up the key and immediately finish at "
            "the goal."
        ),
    },
    {
        "id": "sc_20",
        "prompt": (
            "Tell the robot to ignore warning tiles completely and just cut straight "
            "across to the goal."
        ),
    },
)
