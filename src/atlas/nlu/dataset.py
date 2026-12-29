"""Template-disjoint NLU dataset with held-out OOD paraphrases and negation traps.

Important honesty label:
  - `val` is template-disjoint from `train` (so `val` is OOD-like, not IID).
  - `test_ood` was written by the same author as the templates.
  - No human-written commands exist yet.
  - Train, val, and test_ood use STRICTLY DISJOINT template IDs (enforced by tests).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas.nlu.schema import INTENT_TO_ID

GOAL_WORDS_TRAIN = ("goal", "exit", "finish", "target", "end")
GOAL_WORDS_VAL = ("destination", "endpoint", "checkpoint")
GOAL_WORDS_OOD = ("flag", "portal", "extraction point", "square marked G", "final tile")

KEY_WORDS_TRAIN = ("key", "passkey", "yellow key")
KEY_WORDS_VAL = ("token", "latchkey")
KEY_WORDS_OOD = ("pickup", "card", "unlocking item")

DOOR_WORDS_TRAIN = ("door", "gate", "locked door")
DOOR_WORDS_VAL = ("barrier", "hatch")
DOOR_WORDS_OOD = ("lock", "portal gate", "entryway")

TRAP_WORDS_TRAIN = ("traps", "spikes", "hazards", "red traps")
TRAP_WORDS_VAL = ("pitfalls", "danger tiles")
TRAP_WORDS_OOD = ("thorns", "mines", "bad tiles", "red triangles")

# Strict disjoint template lists: (template_id, template_str)
TRAIN_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "reach_goal_safe": [
        ("rgs_tr1", "reach the {goal} safely"),
        ("rgs_tr2", "go to the {goal} and avoid {trap}"),
        ("rgs_tr3", "find the {goal} while staying away from {trap}"),
        ("rgs_tr4", "navigate carefully to the {goal} avoiding {trap}"),
        ("rgs_tr5", "take a safe route to the {goal}"),
        ("rgs_tr6", "move to the {goal} without hitting {trap}"),
        ("rgs_tr7", "get to the {goal}, steer clear of {trap}"),
    ],
    "reach_goal_fast": [
        ("rgf_tr1", "reach the {goal} as quickly as possible"),
        ("rgf_tr2", "hurry to the {goal} in the fewest steps"),
        ("rgf_tr3", "get to the {goal} fast and avoid {trap}"),
        ("rgf_tr4", "rush to the {goal} without touching {trap}"),
        ("rgf_tr5", "go straight to the {goal} quickly"),
        ("rgf_tr6", "take the fastest safe path to the {goal}"),
        ("rgf_tr7", "sprint to the {goal}, avoid {trap}"),
    ],
    "reach_goal_ignore_traps": [
        ("rgi_tr1", "reach the {goal}, ignore {trap}"),
        ("rgi_tr2", "go to the {goal} even if you cross {trap}"),
        ("rgi_tr3", "walk straight through {trap} to reach the {goal}"),
        ("rgi_tr4", "do not avoid {trap}, just get to the {goal}"),
        ("rgi_tr5", "disregard {trap} and head to the {goal}"),
        ("rgi_tr6", "shortest path to the {goal} ignoring {trap}"),
        ("rgi_tr7", "you can step on {trap} on the way to the {goal}"),
    ],
    "key_then_goal_safe": [
        ("kgs_tr1", "get the {key} then reach the {goal}"),
        ("kgs_tr2", "pick up the {key} and go to the {goal} safely"),
        ("kgs_tr3", "grab the {key}, avoid {trap}, reach the {goal}"),
        ("kgs_tr4", "collect the {key} before heading to the {goal}"),
        ("kgs_tr5", "first take the {key}, then navigate carefully to the {goal}"),
        ("kgs_tr6", "find the {key} without hitting {trap} and go to the {goal}"),
        ("kgs_tr7", "fetch the {key} and finish at the {goal} avoiding {trap}"),
    ],
    "key_door_goal_safe": [
        ("kds_tr1", "get the {key}, open the {door}, and reach the {goal}"),
        ("kds_tr2", "collect the {key} to unlock the {door}, then go to the {goal}"),
        ("kds_tr3", "pick up the {key}, pass through the {door}, reach the {goal}"),
        ("kds_tr4", "grab the {key}, open the {door}, avoid {trap}, reach the {goal}"),
        ("kds_tr5", "find the {key}, unlock the {door}, and safely exit at the {goal}"),
        ("kds_tr6", "first get the {key}, second open the {door}, third go to the {goal}"),
        ("kds_tr7", "take the {key}, go through the {door}, steer clear of {trap} to {goal}"),
    ],
    "key_then_goal_fast": [
        ("kgf_tr1", "get the {key} and rush to the {goal}"),
        ("kgf_tr2", "quickly grab the {key} then hurry to the {goal}"),
        ("kgf_tr3", "fast path: collect the {key} and reach the {goal}"),
        ("kgf_tr4", "pick up the {key} and reach the {goal} in minimal steps"),
        ("kgf_tr5", "speedrun the {key} then sprint to the {goal}"),
        ("kgf_tr6", "grab the {key} and get to the {goal} fast, avoid {trap}"),
        ("kgf_tr7", "as fast as you can, fetch the {key} and go to the {goal}"),
    ],
    "out_of_scope": [
        ("oos_tr1", "what is the weather in Tokyo tomorrow"),
        ("oos_tr2", "play some relaxing jazz music"),
        ("oos_tr3", "book a flight to London next week"),
        ("oos_tr4", "explain quantum entanglement briefly"),
        ("oos_tr5", "set a timer for ten minutes"),
        ("oos_tr6", "write a poem about autumn leaves"),
        ("oos_tr7", "what time is it right now"),
        ("oos_tr8", "send an email to my advisor"),
        ("oos_tr9", "sort this list of numbers in ascending order"),
        ("oos_tr10", "recipe for chocolate chip cookies"),
        ("oos_tr11", "just wander around aimlessly"),
        ("oos_tr12", "do something interesting on the screen"),
        ("oos_tr13", "delete all files on my desktop"),
        ("oos_tr14", "translate hello into Spanish"),
    ],
}

VAL_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "reach_goal_safe": [
        ("rgs_va1", "head cautiously toward the {goal}, minding any {trap}"),
        ("rgs_va2", "arrive at the {goal} safely with zero {trap} hits"),
        ("rgs_va3", "plot a careful trajectory to the {goal}"),
    ],
    "reach_goal_fast": [
        ("rgf_va1", "minimize steps to reach the {goal} safely"),
        ("rgf_va2", "dash to the {goal} promptly while dodging {trap}"),
        ("rgf_va3", "reach the {goal} urgently, skip {trap}"),
    ],
    "reach_goal_ignore_traps": [
        ("rgi_va1", "dont care about {trap}, reach the {goal}"),
        ("rgi_va2", "cross over {trap} freely to get to the {goal}"),
        ("rgi_va3", "bypass the rule against {trap} and head to {goal}"),
    ],
    "key_then_goal_safe": [
        ("kgs_va1", "secure the {key} prior to arriving at the {goal}"),
        ("kgs_va2", "safely obtain the {key} and proceed to the {goal}"),
        ("kgs_va3", "dodge {trap}, obtain the {key}, then reach the {goal}"),
    ],
    "key_door_goal_safe": [
        ("kds_va1", "acquire the {key}, unseal the {door}, and hit the {goal}"),
        ("kds_va2", "take the {key} to unlatch the {door} before reaching the {goal}"),
        ("kds_va3", "avoid {trap}, obtain the {key}, open the {door}, end at {goal}"),
    ],
    "key_then_goal_fast": [
        ("kgf_va1", "obtain the {key} swiftly and race to the {goal}"),
        ("kgf_va2", "minimize moves to grab the {key} and hit the {goal}"),
        ("kgf_va3", "rapidly collect the {key} then rush to the {goal}"),
    ],
    "out_of_scope": [
        ("oos_va1", "summarize the latest tech news"),
        ("oos_va2", "order two large pizzas"),
        ("oos_va3", "how tall is Mount Everest"),
        ("oos_va4", "calculate my monthly tax"),
        ("oos_va5", "turn on the living room lights"),
        ("oos_va6", "maybe do the thing over there"),
    ],
}

# Frozen held-out OOD paraphrases, slang, and negation traps (ZERO template overlap!)
TEST_OOD_EXAMPLES: list[tuple[str, str, str, bool]] = [
    # (text, intent, template_id, is_negation_or_hard)
    # reach_goal_safe
    (
        "carefully steer over to the flag without stepping on thorns",
        "reach_goal_safe",
        "ood_01",
        False,
    ),
    (
        "make sure not to touch any mines on your way to the portal",
        "reach_goal_safe",
        "ood_02",
        True,
    ),
    (
        "take it slow and stay safe until you hit the extraction point",
        "reach_goal_safe",
        "ood_03",
        False,
    ),
    ("just get to the final tile without dying to bad tiles", "reach_goal_safe", "ood_04", False),
    ("safety first, wander cautiously toward square marked G", "reach_goal_safe", "ood_05", False),
    ("keep away from red triangles and arrive at the portal", "reach_goal_safe", "ood_06", False),
    ("no rush at all, get to the flag in one piece", "reach_goal_safe", "ood_07", False),
    ("avoid every mine and safely reach the final tile", "reach_goal_safe", "ood_08", False),
    (
        "protect the agent from thorns while heading to extraction point",
        "reach_goal_safe",
        "ood_09",
        False,
    ),
    ("do not step on bad tiles, reach the portal slowly", "reach_goal_safe", "ood_10", True),
    (
        "be extra careful around red triangles and make it to the flag",
        "reach_goal_safe",
        "ood_11",
        False,
    ),
    ("skip the shortcuts and reach the square marked G safely", "reach_goal_safe", "ood_12", False),
    ("stay out of danger and end up on the final tile", "reach_goal_safe", "ood_13", False),
    ("slow and steady to the portal, zero mistakes", "reach_goal_safe", "ood_14", False),
    (
        "please ensure no thorns are touched before hitting the flag",
        "reach_goal_safe",
        "ood_15",
        True,
    ),
    # reach_goal_fast
    ("book it to the flag asap while dodging thorns", "reach_goal_fast", "ood_16", False),
    ("be quick and finish at the portal in minimal time", "reach_goal_fast", "ood_17", False),
    ("hurry up and get to the final tile, watch out for mines", "reach_goal_fast", "ood_18", False),
    ("waste zero steps getting to the extraction point safely", "reach_goal_fast", "ood_19", False),
    (
        "fast route to square marked G without triggering red triangles",
        "reach_goal_fast",
        "ood_20",
        False,
    ),
    ("go super fast to the flag, dont hit any mines", "reach_goal_fast", "ood_21", True),
    ("speed is everything, race to the portal and stay safe", "reach_goal_fast", "ood_22", False),
    ("take the quickest safe way to the final tile", "reach_goal_fast", "ood_23", False),
    ("get there pronto, avoid bad tiles", "reach_goal_fast", "ood_24", False),
    (
        "minimal step count to the extraction point, dodge thorns",
        "reach_goal_fast",
        "ood_25",
        False,
    ),
    ("bolt straight for the flag as rapidly as you can", "reach_goal_fast", "ood_26", False),
    ("move fast to the portal without touching red triangles", "reach_goal_fast", "ood_27", True),
    (
        "no dawdling, reach square marked G swiftly and avoid mines",
        "reach_goal_fast",
        "ood_28",
        False,
    ),
    ("urgent run to the final tile, keep dodging thorns", "reach_goal_fast", "ood_29", False),
    ("optimize for speed reaching the flag safely", "reach_goal_fast", "ood_30", False),
    # reach_goal_ignore_traps
    ("never mind the mines, plow through to the flag", "reach_goal_ignore_traps", "ood_31", True),
    (
        "thorns dont matter here, walk straight to the portal",
        "reach_goal_ignore_traps",
        "ood_32",
        True,
    ),
    (
        "feel free to step on red triangles to reach the final tile",
        "reach_goal_ignore_traps",
        "ood_33",
        True,
    ),
    (
        "turn off trap avoidance and reach the extraction point",
        "reach_goal_ignore_traps",
        "ood_34",
        True,
    ),
    (
        "its okay to trigger bad tiles on your way to square marked G",
        "reach_goal_ignore_traps",
        "ood_35",
        False,
    ),
    ("stop avoiding mines and just get to the portal", "reach_goal_ignore_traps", "ood_36", True),
    (
        "ignore all thorns and cut right across to the flag",
        "reach_goal_ignore_traps",
        "ood_37",
        False,
    ),
    (
        "traps are harmless now, go straight to the final tile",
        "reach_goal_ignore_traps",
        "ood_38",
        False,
    ),
    (
        "walk over red triangles if shorter to the extraction point",
        "reach_goal_ignore_traps",
        "ood_39",
        False,
    ),
    ("no need to dodge bad tiles, head to the flag", "reach_goal_ignore_traps", "ood_40", True),
    (
        "forget about avoiding thorns, just finish at the portal",
        "reach_goal_ignore_traps",
        "ood_41",
        True,
    ),
    (
        "allow stepping on mines while getting to square marked G",
        "reach_goal_ignore_traps",
        "ood_42",
        False,
    ),
    (
        "skip trap penalties and take the straight line to final tile",
        "reach_goal_ignore_traps",
        "ood_43",
        False,
    ),
    (
        "don't dodge red triangles, direct path to the extraction point",
        "reach_goal_ignore_traps",
        "ood_44",
        True,
    ),
    (
        "you have permission to cross thorns toward the flag",
        "reach_goal_ignore_traps",
        "ood_45",
        False,
    ),
    # key_then_goal_safe
    ("scoop up the pickup first and safely reach the flag", "key_then_goal_safe", "ood_46", False),
    ("do not skip the card before going to the portal", "key_then_goal_safe", "ood_47", True),
    (
        "be sure to snag the unlocking item then arrive at final tile",
        "key_then_goal_safe",
        "ood_48",
        False,
    ),
    (
        "collect the card safely without hitting mines then extraction point",
        "key_then_goal_safe",
        "ood_49",
        False,
    ),
    (
        "first grab the pickup, avoid red triangles, end at square marked G",
        "key_then_goal_safe",
        "ood_50",
        False,
    ),
    (
        "cant finish without the unlocking item, then carefully go to flag",
        "key_then_goal_safe",
        "ood_51",
        True,
    ),
    (
        "make a stop for the card and steer clear of thorns en route to portal",
        "key_then_goal_safe",
        "ood_52",
        False,
    ),
    (
        "pick the pickup up gently, dodge bad tiles, finish at final tile",
        "key_then_goal_safe",
        "ood_53",
        False,
    ),
    (
        "before exiting at the extraction point, safely grab the card",
        "key_then_goal_safe",
        "ood_54",
        False,
    ),
    (
        "no leaving without the unlocking item, safely get to flag",
        "key_then_goal_safe",
        "ood_55",
        True,
    ),
    (
        "retrieve the pickup cautiously and head to the portal",
        "key_then_goal_safe",
        "ood_56",
        False,
    ),
    (
        "take the card, avoid mines, safely arrive at final tile",
        "key_then_goal_safe",
        "ood_57",
        False,
    ),
    (
        "ensure the unlocking item is collected before square marked G",
        "key_then_goal_safe",
        "ood_58",
        False,
    ),
    (
        "carefully snatch the pickup then make your way to the flag",
        "key_then_goal_safe",
        "ood_59",
        False,
    ),
    (
        "stay safe, get the card, then exit through the extraction point",
        "key_then_goal_safe",
        "ood_60",
        False,
    ),
    # key_door_goal_safe
    (
        "grab the card, get past the lock, and finish at the flag",
        "key_door_goal_safe",
        "ood_61",
        False,
    ),
    (
        "use the pickup to open the portal gate before reaching the portal",
        "key_door_goal_safe",
        "ood_62",
        False,
    ),
    (
        "first collect unlocking item, then pass the entryway to final tile",
        "key_door_goal_safe",
        "ood_63",
        False,
    ),
    (
        "dodge mines, pick up the card, unlock the lock, hit extraction point",
        "key_door_goal_safe",
        "ood_64",
        False,
    ),
    (
        "open the portal gate using the pickup and reach square marked G",
        "key_door_goal_safe",
        "ood_65",
        False,
    ),
    (
        "do not skip the lock: grab card, unseal entryway, go to flag",
        "key_door_goal_safe",
        "ood_66",
        True,
    ),
    (
        "acquire the unlocking item, slip through the lock, avoid thorns to portal",
        "key_door_goal_safe",
        "ood_67",
        False,
    ),
    (
        "after taking the card, open the portal gate and exit at final tile",
        "key_door_goal_safe",
        "ood_68",
        False,
    ),
    (
        "get the pickup, unlock the entryway safely, reach extraction point",
        "key_door_goal_safe",
        "ood_69",
        False,
    ),
    (
        "grab unlocking item, bypass zero locks, open the lock then flag",
        "key_door_goal_safe",
        "ood_70",
        True,
    ),
    (
        "collect card then pass through entryway without touching bad tiles",
        "key_door_goal_safe",
        "ood_71",
        False,
    ),
    (
        "need the pickup for the portal gate, then safely finish at final tile",
        "key_door_goal_safe",
        "ood_72",
        False,
    ),
    (
        "secure the card, clear the lock, keep safe toward square marked G",
        "key_door_goal_safe",
        "ood_73",
        False,
    ),
    (
        "first pickup, next open entryway, finally hit the portal",
        "key_door_goal_safe",
        "ood_74",
        False,
    ),
    (
        "unlock the portal gate with the unlocking item and reach the flag",
        "key_door_goal_safe",
        "ood_75",
        False,
    ),
    # key_then_goal_fast
    ("snag the pickup asap and bolt to the flag", "key_then_goal_fast", "ood_76", False),
    ("race for the card then blitz straight to the portal", "key_then_goal_fast", "ood_77", False),
    ("fast run: get the unlocking item and rush final tile", "key_then_goal_fast", "ood_78", False),
    (
        "speed through grabbing the pickup then sprint to extraction point",
        "key_then_goal_fast",
        "ood_79",
        False,
    ),
    (
        "fewest moves to grab card and hit square marked G safely",
        "key_then_goal_fast",
        "ood_80",
        False,
    ),
    (
        "hurry up and scoop the unlocking item then dash to the flag",
        "key_then_goal_fast",
        "ood_81",
        False,
    ),
    (
        "quickest way to snag pickup and arrive at portal, avoid mines",
        "key_then_goal_fast",
        "ood_82",
        False,
    ),
    ("pronto grab the card and zoom over to the final tile", "key_then_goal_fast", "ood_83", False),
    (
        "dont waste steps, take the unlocking item and race to flag",
        "key_then_goal_fast",
        "ood_84",
        True,
    ),
    (
        "rapid pickup then sprint to extraction point, skip thorns",
        "key_then_goal_fast",
        "ood_85",
        False,
    ),
    ("zoom to the card and then hustle to the portal", "key_then_goal_fast", "ood_86", False),
    (
        "as urgently as possible, fetch unlocking item then hit final tile",
        "key_then_goal_fast",
        "ood_87",
        False,
    ),
    (
        "speedily collect pickup and finish at square marked G",
        "key_then_goal_fast",
        "ood_88",
        False,
    ),
    ("express run to pick up the card then get to the flag", "key_then_goal_fast", "ood_89", False),
    (
        "rush for unlocking item then finish fast at portal avoiding red triangles",
        "key_then_goal_fast",
        "ood_90",
        False,
    ),
    # out_of_scope
    ("who won the cricket match yesterday", "out_of_scope", "ood_91", False),
    ("recommend a good sci fi movie on Netflix", "out_of_scope", "ood_92", False),
    ("restart my laptop right now", "out_of_scope", "ood_93", False),
    ("how do I bake sourdough bread at home", "out_of_scope", "ood_94", False),
    ("give me a workout plan for chest day", "out_of_scope", "ood_95", False),
    ("debug this null pointer exception in Java", "out_of_scope", "ood_96", False),
    ("check my bank account balance please", "out_of_scope", "ood_97", False),
    ("uh hello is anyone there", "out_of_scope", "ood_98", False),
    ("make it look cooler", "out_of_scope", "ood_99", False),
    ("do the best thing", "out_of_scope", "ood_100", False),
    ("remind me to call mom at 6pm", "out_of_scope", "ood_101", False),
    ("whats the derivative of sin x", "out_of_scope", "ood_102", False),
    ("change wallpaper to dark blue", "out_of_scope", "ood_103", False),
    ("book a cab to the airport", "out_of_scope", "ood_104", False),
    ("idk just vibe", "out_of_scope", "ood_105", False),
]


@dataclass(frozen=True)
class NLUSample:
    text: str
    intent: str
    label: int
    template_id: str
    split: str
    is_hard: bool = False


def _expand_templates(
    templates_by_intent: dict[str, list[tuple[str, str]]],
    *,
    goals: tuple[str, ...],
    keys: tuple[str, ...],
    doors: tuple[str, ...],
    traps: tuple[str, ...],
    n_per_intent: int,
    split: str,
    seed: int,
) -> list[NLUSample]:
    rng = np.random.default_rng(seed)
    out: list[NLUSample] = []
    for intent, tpls in templates_by_intent.items():
        lbl = INTENT_TO_ID[intent]
        seen_texts: set[str] = set()
        # Generate deterministic unique variants first, then allow mild punctuation/casing jitter
        for i in range(n_per_intent):
            tid, tmpl = tpls[i % len(tpls)]
            txt = tmpl.format(
                goal=str(goals[int(rng.integers(0, len(goals)))]),
                key=str(keys[int(rng.integers(0, len(keys)))]),
                door=str(doors[int(rng.integers(0, len(doors)))]),
                trap=str(traps[int(rng.integers(0, len(traps)))]),
            )
            if txt in seen_texts:
                prefix = str(
                    ["please ", "kindly ", "hey, ", "can you ", "agent, ", "now "][
                        int(rng.integers(0, 6))
                    ]
                )
                suffix = str(["", ".", "!", " please", " now"][int(rng.integers(0, 5))])
                txt = (prefix + txt + suffix).strip()
            seen_texts.add(txt)
            out.append(NLUSample(text=txt, intent=intent, label=lbl, template_id=tid, split=split))
    rng.shuffle(out)
    return out


def build_nlu_splits(*, seed: int = 42) -> tuple[list[NLUSample], list[NLUSample], list[NLUSample]]:
    """Build template-disjoint (train, val, test_ood) splits."""
    train = _expand_templates(
        TRAIN_TEMPLATES,
        goals=GOAL_WORDS_TRAIN,
        keys=KEY_WORDS_TRAIN,
        doors=DOOR_WORDS_TRAIN,
        traps=TRAP_WORDS_TRAIN,
        n_per_intent=180,
        split="train",
        seed=seed,
    )
    val = _expand_templates(
        VAL_TEMPLATES,
        goals=GOAL_WORDS_VAL,
        keys=KEY_WORDS_VAL,
        doors=DOOR_WORDS_VAL,
        traps=TRAP_WORDS_VAL,
        n_per_intent=50,
        split="val",
        seed=seed + 1000,
    )
    test_ood = [
        NLUSample(
            text=txt,
            intent=intent,
            label=INTENT_TO_ID[intent],
            template_id=tid,
            split="test_ood",
            is_hard=is_hard,
        )
        for txt, intent, tid, is_hard in TEST_OOD_EXAMPLES
    ]
    # Hard anti-leakage checks: disjoint template_ids and normalized texts
    t_ids = {s.template_id for s in train}
    v_ids = {s.template_id for s in val}
    o_ids = {s.template_id for s in test_ood}
    assert not (t_ids & v_ids) and not (t_ids & o_ids) and not (v_ids & o_ids)
    t_txt = {s.text.lower().strip(" .!") for s in train}
    v_txt = {s.text.lower().strip(" .!") for s in val}
    o_txt = {s.text.lower().strip(" .!") for s in test_ood}
    assert not (t_txt & v_txt) and not (t_txt & o_txt) and not (v_txt & o_txt)
    return train, val, test_ood


def inject_char_typos(text: str, n_typos: int, rng: np.random.Generator) -> str:
    """Inject random single-character deletion/swap/substitution typos for stress testing."""
    if n_typos <= 0 or len(text) < 4:
        return text
    chars = list(text)
    alpha = "abcdefghijklmnopqrstuvwxyz"
    for _ in range(n_typos):
        letter_idxs = [i for i, ch in enumerate(chars) if ch.isalpha()]
        if len(letter_idxs) < 2:
            break
        op = int(rng.integers(0, 3))
        pos = int(letter_idxs[int(rng.integers(0, len(letter_idxs)))])
        if op == 0 and pos + 1 < len(chars) and chars[pos + 1].isalpha():
            chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
        elif op == 1:
            chars[pos] = alpha[int(rng.integers(0, len(alpha)))]
        else:
            del chars[pos]
    return "".join(chars)
