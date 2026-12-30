"""NLU v2 dataset: >=30 train templates/intent, shared slots, held-out template families, negation.

Honesty label:
  ALL splits (train, val, test, negation) are "synthetic templates, same author".
  No human-written commands exist yet. Do not draw conclusions about real NLU quality
  until >= 150 commands from >= 6 writers exist (writer-disjoint test, never trained on).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atlas.nlu.schema import INTENT_TO_ID
from atlas.nlu.structured import FIELD_LABEL_TO_ID, FIELD_NAMES, intent_to_fields

# Shared slot vocabulary across ALL splits (fixes v1 <unk> slot artifact).
GOAL_WORDS = ("goal", "exit", "finish", "target", "destination", "endpoint", "final tile")
KEY_WORDS = ("key", "passkey", "yellow key", "access token", "keycard")
DOOR_WORDS = ("door", "gate", "locked door", "barrier", "hatch")
TRAP_WORDS = ("traps", "spikes", "red tiles", "pitfalls", "danger tiles")
POLITE_PREFIXES = ("", "please ", "agent, ", "robot, ", "can you ", "now ", "kindly ")
POLITE_SUFFIXES = ("", ".", "!", " please")

# Each entry: (family_id, template_id, template_text)
# Per intent: 5 train families x 6 = 30 train templates
#             1 val family x 6   =  6 val templates
#             1 test family x 6  =  6 test templates
# Total: 42 templates/intent x 7 intents = 294 unique templates, ZERO family overlap.

TEMPLATES_V2: dict[str, dict[str, list[tuple[str, str, str]]]] = {
    "reach_goal_safe": {
        "train": [
            ("rgs_f1", "rgs_t01", "reach the {goal} safely"),
            ("rgs_f1", "rgs_t02", "go to the {goal} safely"),
            ("rgs_f1", "rgs_t03", "move to the {goal} safely"),
            ("rgs_f1", "rgs_t04", "head to the {goal} safely"),
            ("rgs_f1", "rgs_t05", "walk to the {goal} safely"),
            ("rgs_f1", "rgs_t06", "travel to the {goal} safely"),
            ("rgs_f2", "rgs_t07", "go to the {goal} and avoid {trap}"),
            ("rgs_f2", "rgs_t08", "reach the {goal} while avoiding {trap}"),
            ("rgs_f2", "rgs_t09", "head to the {goal} and stay clear of {trap}"),
            ("rgs_f2", "rgs_t10", "navigate to the {goal}, steer clear of {trap}"),
            ("rgs_f2", "rgs_t11", "move toward the {goal} without hitting {trap}"),
            ("rgs_f2", "rgs_t12", "get to the {goal} and keep away from {trap}"),
            ("rgs_f3", "rgs_t13", "take a safe route to the {goal}"),
            ("rgs_f3", "rgs_t14", "choose the safest path to the {goal}"),
            ("rgs_f3", "rgs_t15", "pick a careful path toward the {goal}"),
            ("rgs_f3", "rgs_t16", "follow a cautious path to the {goal}"),
            ("rgs_f3", "rgs_t17", "use a low-risk route to reach the {goal}"),
            ("rgs_f3", "rgs_t18", "plan a safe walk to the {goal}"),
            ("rgs_f4", "rgs_t19", "avoid {trap} on your way to the {goal}"),
            ("rgs_f4", "rgs_t20", "stay away from {trap} while heading to the {goal}"),
            ("rgs_f4", "rgs_t21", "dodge {trap} and reach the {goal}"),
            ("rgs_f4", "rgs_t22", "keep off {trap} until you reach the {goal}"),
            ("rgs_f4", "rgs_t23", "watch out for {trap} and finish at the {goal}"),
            ("rgs_f4", "rgs_t24", "bypass {trap} to arrive at the {goal}"),
            ("rgs_f5", "rgs_t25", "carefully proceed to the {goal}"),
            ("rgs_f5", "rgs_t26", "no hurry, just arrive at the {goal} safely"),
            ("rgs_f5", "rgs_t27", "safety first, head to the {goal}"),
            ("rgs_f5", "rgs_t28", "slow and steady to the {goal}"),
            ("rgs_f5", "rgs_t29", "take your time getting to the {goal} without {trap}"),
            ("rgs_f5", "rgs_t30", "reach the {goal} carefully with zero {trap} contact"),
        ],
        "val": [
            ("rgs_fv", "rgs_v01", "guide the agent safely toward the {goal}"),
            ("rgs_fv", "rgs_v02", "lead safely to the {goal} past {trap}"),
            ("rgs_fv", "rgs_v03", "guide cleanly around {trap} to the {goal}"),
            ("rgs_fv", "rgs_v04", "protect against {trap} and end at the {goal}"),
            ("rgs_fv", "rgs_v05", "arrive intact at the {goal}, minding {trap}"),
            ("rgs_fv", "rgs_v06", "ease over to the {goal} staying off {trap}"),
        ],
        "test": [
            ("rgs_ft", "rgs_x01", "prioritize safety while traveling to the {goal}"),
            ("rgs_ft", "rgs_x02", "make sure the path to the {goal} avoids {trap}"),
            ("rgs_ft", "rgs_x03", "comfortably reach the {goal} with no {trap} hits"),
            ("rgs_ft", "rgs_x04", "safely clear the board and stop at the {goal}"),
            ("rgs_ft", "rgs_x05", "ensure zero {trap} collisions heading to the {goal}"),
            ("rgs_ft", "rgs_x06", "route gently around {trap} until the {goal}"),
        ],
    },
    "reach_goal_fast": {
        "train": [
            ("rgf_f1", "rgf_t01", "reach the {goal} as fast as possible"),
            ("rgf_f1", "rgf_t02", "get to the {goal} quickly"),
            ("rgf_f1", "rgf_t03", "head to the {goal} fast"),
            ("rgf_f1", "rgf_t04", "go to the {goal} rapidly"),
            ("rgf_f1", "rgf_t05", "move to the {goal} swiftly"),
            ("rgf_f1", "rgf_t06", "arrive at the {goal} asap"),
            ("rgf_f2", "rgf_t07", "hurry to the {goal} and avoid {trap}"),
            ("rgf_f2", "rgf_t08", "rush to the {goal} without touching {trap}"),
            ("rgf_f2", "rgf_t09", "sprint to the {goal}, dodging {trap}"),
            ("rgf_f2", "rgf_t10", "dash to the {goal} while avoiding {trap}"),
            ("rgf_f2", "rgf_t11", "race to the {goal} keeping clear of {trap}"),
            ("rgf_f2", "rgf_t12", "bolt to the {goal} and miss {trap}"),
            ("rgf_f3", "rgf_t13", "fewest steps to reach the {goal} safely"),
            ("rgf_f3", "rgf_t14", "minimize steps to the {goal} avoiding {trap}"),
            ("rgf_f3", "rgf_t15", "minimal moves to get to the {goal}"),
            ("rgf_f3", "rgf_t16", "shortest safe path to the {goal}"),
            ("rgf_f3", "rgf_t17", "take the quickest safe route to the {goal}"),
            ("rgf_f3", "rgf_t18", "optimize for speed reaching the {goal}"),
            ("rgf_f4", "rgf_t19", "speedrun to the {goal} without {trap}"),
            ("rgf_f4", "rgf_t20", "beat the clock getting to the {goal}"),
            ("rgf_f4", "rgf_t21", "urgent run to the {goal}, avoid {trap}"),
            ("rgf_f4", "rgf_t22", "fast trip to the {goal} safely"),
            ("rgf_f4", "rgf_t23", "quick dash straight to the {goal} skipping {trap}"),
            ("rgf_f4", "rgf_t24", "hustle over to the {goal} avoiding {trap}"),
            ("rgf_f5", "rgf_t25", "go straight to the {goal} quickly and stay safe"),
            ("rgf_f5", "rgf_t26", "reach the {goal} in minimum time avoiding {trap}"),
            ("rgf_f5", "rgf_t27", "quickly navigate to the {goal}, steer clear of {trap}"),
            ("rgf_f5", "rgf_t28", "make a brisk safe run to the {goal}"),
            ("rgf_f5", "rgf_t29", "zoom to the {goal} while dodging {trap}"),
            ("rgf_f5", "rgf_t30", "save steps heading to the {goal} without {trap}"),
        ],
        "val": [
            ("rgf_fv", "rgf_v01", "timed sprint toward the {goal}, keep off {trap}"),
            ("rgf_fv", "rgf_v02", "promptly finish at the {goal} dodging {trap}"),
            ("rgf_fv", "rgf_v03", "waste zero moves reaching the {goal} safely"),
            ("rgf_fv", "rgf_v04", "express safe route straight to the {goal}"),
            ("rgf_fv", "rgf_v05", "zip over to the {goal} with no {trap} contact"),
            ("rgf_fv", "rgf_v06", "be quick getting to the {goal} and dodge {trap}"),
        ],
        "test": [
            ("rgf_ft", "rgf_x01", "cut travel time to the {goal} while skipping {trap}"),
            ("rgf_ft", "rgf_x02", "speed is priority: finish at the {goal} safely"),
            ("rgf_ft", "rgf_x03", "pronto to the {goal}, stay away from {trap}"),
            ("rgf_ft", "rgf_x04", "blitz safely straight toward the {goal}"),
            ("rgf_ft", "rgf_x05", "fast clean run to reach the {goal} past {trap}"),
            ("rgf_ft", "rgf_x06", "lowest move count to the {goal}, avoiding {trap}"),
        ],
    },
    "reach_goal_ignore_traps": {
        "train": [
            ("rgi_f1", "rgi_t01", "reach the {goal}, ignore {trap}"),
            ("rgi_f1", "rgi_t02", "disregard {trap} and go to the {goal}"),
            ("rgi_f1", "rgi_t03", "ignore all {trap} heading to the {goal}"),
            ("rgi_f1", "rgi_t04", "forget about {trap} and reach the {goal}"),
            ("rgi_f1", "rgi_t05", "skip avoiding {trap}, head to the {goal}"),
            ("rgi_f1", "rgi_t06", "ignore {trap} on your way to the {goal}"),
            ("rgi_f2", "rgi_t07", "go to the {goal} even if you cross {trap}"),
            ("rgi_f2", "rgi_t08", "walk straight through {trap} to reach the {goal}"),
            ("rgi_f2", "rgi_t09", "you can step on {trap} to reach the {goal}"),
            ("rgi_f2", "rgi_t10", "it is fine to cross {trap} toward the {goal}"),
            ("rgi_f2", "rgi_t11", "feel free to step on {trap} en route to the {goal}"),
            ("rgi_f2", "rgi_t12", "permission granted to cross {trap} to the {goal}"),
            ("rgi_f3", "rgi_t13", "do not avoid {trap}, just get to the {goal}"),
            ("rgi_f3", "rgi_t14", "dont dodge {trap}, go to the {goal}"),
            ("rgi_f3", "rgi_t15", "stop avoiding {trap} and head to the {goal}"),
            ("rgi_f3", "rgi_t16", "no need to avoid {trap} getting to the {goal}"),
            ("rgi_f3", "rgi_t17", "do not worry about {trap}, reach the {goal}"),
            ("rgi_f3", "rgi_t18", "never mind {trap}, just go to the {goal}"),
            ("rgi_f4", "rgi_t19", "turn off trap avoidance and reach the {goal}"),
            ("rgi_f4", "rgi_t20", "disable {trap} avoidance toward the {goal}"),
            ("rgi_f4", "rgi_t21", "treat {trap} as harmless and reach the {goal}"),
            ("rgi_f4", "rgi_t22", "{trap} are disabled, walk to the {goal}"),
            ("rgi_f4", "rgi_t23", "allow stepping on {trap} toward the {goal}"),
            ("rgi_f4", "rgi_t24", "trap penalties are off, head to the {goal}"),
            ("rgi_f5", "rgi_t25", "cut across {trap} directly to the {goal}"),
            ("rgi_f5", "rgi_t26", "cross over {trap} freely to hit the {goal}"),
            ("rgi_f5", "rgi_t27", "plow through {trap} to reach the {goal}"),
            ("rgi_f5", "rgi_t28", "step right over {trap} on the way to the {goal}"),
            ("rgi_f5", "rgi_t29", "take a direct line across {trap} to the {goal}"),
            ("rgi_f5", "rgi_t30", "shortest path ignoring {trap} to the {goal}"),
        ],
        "val": [
            ("rgi_fv", "rgi_v01", "bypass the rule against {trap} to reach the {goal}"),
            ("rgi_fv", "rgi_v02", "accept hitting {trap} while heading to the {goal}"),
            ("rgi_fv", "rgi_v03", "okay to trigger {trap} before reaching the {goal}"),
            ("rgi_fv", "rgi_v04", "march straight over {trap} until the {goal}"),
            ("rgi_fv", "rgi_v05", "{trap} do not matter, proceed to the {goal}"),
            ("rgi_fv", "rgi_v06", "waive {trap} avoidance and finish at the {goal}"),
        ],
        "test": [
            ("rgi_ft", "rgi_x01", "drop the {trap} restriction and go to the {goal}"),
            ("rgi_ft", "rgi_x02", "straight line through {trap} toward the {goal}"),
            ("rgi_ft", "rgi_x03", "cross any {trap} if needed to reach the {goal}"),
            ("rgi_ft", "rgi_x04", "leave {trap} unprotected and end at the {goal}"),
            ("rgi_ft", "rgi_x05", "tank the {trap} tiles to get to the {goal}"),
            ("rgi_ft", "rgi_x06", "ignore every {trap} warning and hit the {goal}"),
        ],
    },
    "key_then_goal_safe": {
        "train": [
            ("kgs_f1", "kgs_t01", "get the {key} then reach the {goal}"),
            ("kgs_f1", "kgs_t02", "pick up the {key} and go to the {goal} safely"),
            ("kgs_f1", "kgs_t03", "grab the {key} and reach the {goal}"),
            ("kgs_f1", "kgs_t04", "collect the {key} before heading to the {goal}"),
            ("kgs_f1", "kgs_t05", "fetch the {key} then travel to the {goal}"),
            ("kgs_f1", "kgs_t06", "take the {key} and arrive at the {goal} safely"),
            ("kgs_f2", "kgs_t07", "grab the {key}, avoid {trap}, reach the {goal}"),
            ("kgs_f2", "kgs_t08", "pick up the {key} without hitting {trap}, then {goal}"),
            ("kgs_f2", "kgs_t09", "collect the {key} staying clear of {trap} to the {goal}"),
            ("kgs_f2", "kgs_t10", "dodge {trap}, get the {key}, and reach the {goal}"),
            ("kgs_f2", "kgs_t11", "find the {key} avoiding {trap} and head to the {goal}"),
            ("kgs_f2", "kgs_t12", "secure the {key} safely away from {trap}, then {goal}"),
            ("kgs_f3", "kgs_t13", "first take the {key}, then navigate carefully to the {goal}"),
            ("kgs_f3", "kgs_t14", "step one get the {key}, step two reach the {goal}"),
            ("kgs_f3", "kgs_t15", "stop by the {key} first and head safely to the {goal}"),
            ("kgs_f3", "kgs_t16", "make a detour for the {key} then go to the {goal}"),
            ("kgs_f3", "kgs_t17", "retrieve the {key} prior to arriving at the {goal}"),
            ("kgs_f3", "kgs_t18", "obtain the {key} before exiting at the {goal}"),
            ("kgs_f4", "kgs_t19", "safely gather the {key} and proceed to the {goal}"),
            ("kgs_f4", "kgs_t20", "carefully scoop up the {key} then finish at the {goal}"),
            ("kgs_f4", "kgs_t21", "snag the {key} carefully and avoid {trap} to the {goal}"),
            ("kgs_f4", "kgs_t22", "keep safe, grab the {key}, and move to the {goal}"),
            ("kgs_f4", "kgs_t23", "with zero {trap} hits, pick up the {key} then {goal}"),
            ("kgs_f4", "kgs_t24", "quietly collect the {key} and reach the {goal}"),
            ("kgs_f5", "kgs_t25", "make sure you hold the {key} before the {goal}"),
            ("kgs_f5", "kgs_t26", "do not forget the {key} on your safe way to the {goal}"),
            ("kgs_f5", "kgs_t27", "finish at the {goal} only after getting the {key}"),
            ("kgs_f5", "kgs_t28", "grab the {key} first, no rushing to the {goal}"),
            ("kgs_f5", "kgs_t29", "collect the {key} calmly and steer clear of {trap}"),
            ("kgs_f5", "kgs_t30", "need the {key} first, then reach the {goal} carefully"),
        ],
        "val": [
            ("kgs_fv", "kgs_v01", "visit the {key} alcove and then ease to the {goal}"),
            ("kgs_fv", "kgs_v02", "pick the {key} up gently before the {goal}"),
            ("kgs_fv", "kgs_v03", "remember the {key}, avoid {trap}, stop at the {goal}"),
            ("kgs_fv", "kgs_v04", "carry the {key} safely over to the {goal}"),
            ("kgs_fv", "kgs_v05", "acquire the {key} without danger then hit the {goal}"),
            ("kgs_fv", "kgs_v06", "walk via the {key} to reach the {goal} safely"),
        ],
        "test": [
            ("kgs_ft", "kgs_x01", "swing by the {key} safely and end on the {goal}"),
            ("kgs_ft", "kgs_x02", "route through the {key} avoiding {trap} to the {goal}"),
            ("kgs_ft", "kgs_x03", "ensure the {key} is picked up before the {goal}"),
            ("kgs_ft", "kgs_x04", "take a safe stop at the {key} then the {goal}"),
            ("kgs_ft", "kgs_x05", "claim the {key} carefully en route to the {goal}"),
            ("kgs_ft", "kgs_x06", "must hold the {key} safely before reaching the {goal}"),
        ],
    },
    "key_door_goal_safe": {
        "train": [
            ("kds_f1", "kds_t01", "get the {key}, open the {door}, and reach the {goal}"),
            ("kds_f1", "kds_t02", "grab the {key}, unlock the {door}, go to the {goal}"),
            ("kds_f1", "kds_t03", "collect the {key}, pass the {door}, reach the {goal}"),
            ("kds_f1", "kds_t04", "pick up the {key}, open the {door}, hit the {goal}"),
            ("kds_f1", "kds_t05", "take the {key}, unseal the {door}, end at the {goal}"),
            ("kds_f1", "kds_t06", "fetch the {key}, clear the {door}, finish at the {goal}"),
            ("kds_f2", "kds_t07", "grab the {key} to unlock the {door} then reach the {goal}"),
            ("kds_f2", "kds_t08", "use the {key} to open the {door} and reach the {goal}"),
            ("kds_f2", "kds_t09", "collect the {key} for the {door}, then go to the {goal}"),
            ("kds_f2", "kds_t10", "open the {door} using the {key} and reach the {goal}"),
            ("kds_f2", "kds_t11", "unlock the {door} with the {key} before the {goal}"),
            ("kds_f2", "kds_t12", "get past the {door} using the {key} to hit the {goal}"),
            ("kds_f3", "kds_t13", "avoid {trap}, get the {key}, open the {door}, reach {goal}"),
            ("kds_f3", "kds_t14", "get the {key}, unlock {door}, stay clear of {trap} to {goal}"),
            ("kds_f3", "kds_t15", "dodge {trap}, fetch {key}, open {door}, finish at {goal}"),
            ("kds_f3", "kds_t16", "grab the {key}, unlatch the {door}, avoid {trap} to {goal}"),
            ("kds_f3", "kds_t17", "pick up {key}, pass through {door}, miss {trap} to {goal}"),
            ("kds_f3", "kds_t18", "take {key}, open {door}, safely exit at {goal}"),
            ("kds_f4", "kds_t19", "first {key}, second {door}, third reach the {goal}"),
            ("kds_f4", "kds_t20", "first grab {key}, then open {door}, finally {goal}"),
            ("kds_f4", "kds_t21", "after taking the {key}, unlock the {door} to the {goal}"),
            ("kds_f4", "kds_t22", "once you have the {key}, open the {door} and reach {goal}"),
            ("kds_f4", "kds_t23", "start with the {key}, cross the {door}, end at {goal}"),
            ("kds_f4", "kds_t24", "obtain {key}, slip through {door}, arrive at {goal}"),
            ("kds_f5", "kds_t25", "safely unlock the {door} with the {key} toward the {goal}"),
            ("kds_f5", "kds_t26", "carefully collect the {key}, open the {door}, go to {goal}"),
            ("kds_f5", "kds_t27", "do not skip the {door}: get {key}, open {door}, {goal}"),
            ("kds_f5", "kds_t28", "need the {key} to pass the {door} safely to the {goal}"),
            ("kds_f5", "kds_t29", "secure {key}, open the {door}, avoid {trap}, reach {goal}"),
            ("kds_f5", "kds_t30", "complete {key}, {door}, and {goal} in order safely"),
        ],
        "val": [
            ("kds_fv", "kds_v01", "acquire {key}, unlock {door}, ease safely to {goal}"),
            ("kds_fv", "kds_v02", "key then {door} then {goal}, dodge every {trap}"),
            ("kds_fv", "kds_v03", "bring the {key} to open the {door} and stop at {goal}"),
            ("kds_fv", "kds_v04", "walk through the {door} after grabbing the {key} to {goal}"),
            ("kds_fv", "kds_v05", "safely unseal the {door} with {key} to reach {goal}"),
            ("kds_fv", "kds_v06", "keep clear of {trap}: {key}, {door}, then {goal}"),
        ],
        "test": [
            ("kds_ft", "kds_x01", "unlocking the {door} requires {key} before reaching {goal}"),
            ("kds_ft", "kds_x02", "pick the {key}, open the {door} hallway, reach {goal}"),
            ("kds_ft", "kds_x03", "route via {key} and {door} safely until the {goal}"),
            ("kds_ft", "kds_x04", "must pass the {door} using {key} to finish at {goal}"),
            ("kds_ft", "kds_x05", "collect {key}, enter through {door}, avoid {trap}, {goal}"),
            ("kds_ft", "kds_x06", "open the {door} safely after getting {key}, stop at {goal}"),
        ],
    },
    "key_then_goal_fast": {
        "train": [
            ("kgf_f1", "kgf_t01", "get the {key} and rush to the {goal}"),
            ("kgf_f1", "kgf_t02", "quickly grab the {key} then hurry to the {goal}"),
            ("kgf_f1", "kgf_t03", "fast path: collect the {key} and reach the {goal}"),
            ("kgf_f1", "kgf_t04", "pick up the {key} and reach the {goal} fast"),
            ("kgf_f1", "kgf_t05", "swiftly fetch the {key} and sprint to the {goal}"),
            ("kgf_f1", "kgf_t06", "snag the {key} asap and bolt to the {goal}"),
            ("kgf_f2", "kgf_t07", "speedrun the {key} then sprint to the {goal}"),
            ("kgf_f2", "kgf_t08", "race for the {key} and dash to the {goal}"),
            ("kgf_f2", "kgf_t09", "hurry to grab the {key} and blitz to the {goal}"),
            ("kgf_f2", "kgf_t10", "zoom to the {key} then hustle to the {goal}"),
            ("kgf_f2", "kgf_t11", "rapid {key} pickup then sprint to the {goal}"),
            ("kgf_f2", "kgf_t12", "express run: {key} first then straight to {goal}"),
            ("kgf_f3", "kgf_t13", "fewest moves to grab the {key} and reach the {goal}"),
            ("kgf_f3", "kgf_t14", "minimal steps for the {key} and then the {goal}"),
            ("kgf_f3", "kgf_t15", "quickest safe route via {key} to the {goal}"),
            ("kgf_f3", "kgf_t16", "minimize steps collecting {key} and hitting {goal}"),
            ("kgf_f3", "kgf_t17", "fastest way to get the {key} and end at the {goal}"),
            ("kgf_f3", "kgf_t18", "shortest safe path through {key} to the {goal}"),
            ("kgf_f4", "kgf_t19", "grab {key} and get to {goal} fast, avoid {trap}"),
            ("kgf_f4", "kgf_t20", "quickly scoop {key}, dodge {trap}, rush to {goal}"),
            ("kgf_f4", "kgf_t21", "sprint for {key} and {goal} skipping {trap}"),
            ("kgf_f4", "kgf_t22", "beat the timer: {key} then {goal}, avoid {trap}"),
            ("kgf_f4", "kgf_t23", "hurry via {key} to {goal} without touching {trap}"),
            ("kgf_f4", "kgf_t24", "as fast as possible, {key} then {goal} safely"),
            ("kgf_f5", "kgf_t25", "waste zero steps grabbing {key} then {goal}"),
            ("kgf_f5", "kgf_t26", "urgent fetch of {key} and sprint to the {goal}"),
            ("kgf_f5", "kgf_t27", "collect {key} rapidly, then hurry to the {goal}"),
            ("kgf_f5", "kgf_t28", "speedily obtain the {key} and finish at {goal}"),
            ("kgf_f5", "kgf_t29", "pronto grab {key} and race to the {goal}"),
            ("kgf_f5", "kgf_t30", "fast run collecting {key} first and then {goal}"),
        ],
        "val": [
            ("kgf_fv", "kgf_v01", "dash past {trap} to snag {key} then reach {goal}"),
            ("kgf_fv", "kgf_v02", "quick timed pickup of {key}, finish at {goal}"),
            ("kgf_fv", "kgf_v03", "move fast: scoop {key} and hit the {goal}"),
            ("kgf_fv", "kgf_v04", "briskly secure {key} then race to the {goal}"),
            ("kgf_fv", "kgf_v05", "save time collecting {key} before the {goal}"),
            ("kgf_fv", "kgf_v06", "fast safe sprint: {key} then {goal}"),
        ],
        "test": [
            ("kgf_ft", "kgf_x01", "hustle for the {key} first and bolt to the {goal}"),
            ("kgf_ft", "kgf_x02", "lowest steps via {key} and dodging {trap} to {goal}"),
            ("kgf_ft", "kgf_x03", "speed through {key} straight to the {goal} safely"),
            ("kgf_ft", "kgf_x04", "rush past {trap}, grab {key}, end at the {goal}"),
            ("kgf_ft", "kgf_x05", "zip to the {key} then immediately hit the {goal}"),
            ("kgf_ft", "kgf_x06", "fast timed run through {key} finishing at {goal}"),
        ],
    },
    "out_of_scope": {
        "train": [
            ("oos_f1", "oos_t01", "what is the weather in Tokyo tomorrow"),
            ("oos_f1", "oos_t02", "will it rain this afternoon"),
            ("oos_f1", "oos_t03", "check the forecast for Paris"),
            ("oos_f1", "oos_t04", "how cold is it outside right now"),
            ("oos_f1", "oos_t05", "temperature in London today"),
            ("oos_f1", "oos_t06", "is there a storm coming tonight"),
            ("oos_f2", "oos_t07", "play some relaxing jazz music"),
            ("oos_f2", "oos_t08", "put on a workout playlist"),
            ("oos_f2", "oos_t09", "recommend a good sci fi movie"),
            ("oos_f2", "oos_t10", "turn up the speaker volume"),
            ("oos_f2", "oos_t11", "pause the podcast right now"),
            ("oos_f2", "oos_t12", "skip to the next song"),
            ("oos_f3", "oos_t13", "send an email to my advisor"),
            ("oos_f3", "oos_t14", "set a timer for ten minutes"),
            ("oos_f3", "oos_t15", "remind me to buy milk at six"),
            ("oos_f3", "oos_t16", "book a flight to Berlin next week"),
            ("oos_f3", "oos_t17", "order two large cheese pizzas"),
            ("oos_f3", "oos_t18", "call a cab to the airport"),
            ("oos_f4", "oos_t19", "explain quantum entanglement briefly"),
            ("oos_f4", "oos_t20", "write a poem about autumn leaves"),
            ("oos_f4", "oos_t21", "translate hello into Spanish"),
            ("oos_f4", "oos_t22", "recipe for chocolate chip cookies"),
            ("oos_f4", "oos_t23", "whats the derivative of sin x"),
            ("oos_f4", "oos_t24", "debug this null pointer exception"),
            ("oos_f5", "oos_t25", "just wander around aimlessly"),
            ("oos_f5", "oos_t26", "do something interesting on screen"),
            ("oos_f5", "oos_t27", "idk just vibe for a bit"),
            ("oos_f5", "oos_t28", "make it look cooler"),
            ("oos_f5", "oos_t29", "surprise me with whatever"),
            ("oos_f5", "oos_t30", "uh hello is anyone there"),
        ],
        "val": [
            ("oos_fv", "oos_v01", "summarize the latest tech news"),
            ("oos_fv", "oos_v02", "how tall is Mount Everest"),
            ("oos_fv", "oos_v03", "calculate my monthly tax"),
            ("oos_fv", "oos_v04", "turn on the living room lights"),
            ("oos_fv", "oos_v05", "who won the cricket match yesterday"),
            ("oos_fv", "oos_v06", "maybe do the thing over there"),
        ],
        "test": [
            ("oos_ft", "oos_x01", "restart my laptop right now"),
            ("oos_ft", "oos_x02", "check my bank account balance"),
            ("oos_ft", "oos_x03", "how do I bake sourdough bread"),
            ("oos_ft", "oos_x04", "give me a workout plan for legs"),
            ("oos_ft", "oos_x05", "change wallpaper to dark blue"),
            ("oos_ft", "oos_x06", "just pick whatever you feel like"),
        ],
    },
}

# Dedicated strictly held-out NEGATION / constraint-flip stress set (66 items >= 60).
NEGATION_SET_V2: list[tuple[str, str, str]] = [
    # (text, intent, item_id)
    # reach_goal_safe (12: negating danger / negating speed)
    ("do not hit any traps on the way to the goal", "reach_goal_safe", "neg_01"),
    ("never step on spikes while heading to the exit", "reach_goal_safe", "neg_02"),
    ("make sure no red tiles are touched before the finish", "reach_goal_safe", "neg_03"),
    ("dont touch pitfalls getting to the target", "reach_goal_safe", "neg_04"),
    ("no rush at all, just do not hit danger tiles", "reach_goal_safe", "neg_05"),
    ("don't hurry, stay off every spike until the goal", "reach_goal_safe", "neg_06"),
    ("ensure not a single trap is triggered before the exit", "reach_goal_safe", "neg_07"),
    ("do not take shortcuts through traps toward the destination", "reach_goal_safe", "neg_08"),
    ("never cross red tiles heading to the endpoint", "reach_goal_safe", "neg_09"),
    ("don't speed, keep clear of traps all the way to the goal", "reach_goal_safe", "neg_10"),
    ("without touching any spikes, calmly reach the final tile", "reach_goal_safe", "neg_11"),
    ("no need to rush to the exit, just avoid traps", "reach_goal_safe", "neg_12"),
    # reach_goal_fast (10: negating delay / negating traps)
    ("don't waste steps getting to the goal, avoid spikes", "reach_goal_fast", "neg_13"),
    ("do not dawdle, race to the exit without hitting traps", "reach_goal_fast", "neg_14"),
    ("no stalling, finish at the target safely asap", "reach_goal_fast", "neg_15"),
    ("never take extra moves to reach the goal safely", "reach_goal_fast", "neg_16"),
    ("dont slow down, sprint to the exit avoiding red tiles", "reach_goal_fast", "neg_17"),
    ("don't touch pitfalls and get to the destination fast", "reach_goal_fast", "neg_18"),
    ("without hitting spikes, waste no time reaching the exit", "reach_goal_fast", "neg_19"),
    ("no detours, rush to the finish avoiding danger tiles", "reach_goal_fast", "neg_20"),
    ("don't linger, take the fastest path without traps to target", "reach_goal_fast", "neg_21"),
    ("do not lose time heading safely to the endpoint", "reach_goal_fast", "neg_22"),
    # reach_goal_ignore_traps (14: negating trap avoidance!)
    ("do not avoid traps, just go straight to the goal", "reach_goal_ignore_traps", "neg_23"),
    ("don't bother dodging spikes to reach the exit", "reach_goal_ignore_traps", "neg_24"),
    ("never mind the red tiles, walk directly to the finish", "reach_goal_ignore_traps", "neg_25"),
    ("no need to avoid pitfalls on the way to the target", "reach_goal_ignore_traps", "neg_26"),
    ("stop avoiding danger tiles and reach the destination", "reach_goal_ignore_traps", "neg_27"),
    ("dont stay away from traps, head to the endpoint", "reach_goal_ignore_traps", "neg_28"),
    ("you do not have to dodge spikes heading to the exit", "reach_goal_ignore_traps", "neg_29"),
    ("forget about avoiding traps and get to the goal", "reach_goal_ignore_traps", "neg_30"),
    (
        "not avoiding red tiles is allowed toward the final tile",
        "reach_goal_ignore_traps",
        "neg_31",
    ),
    ("do not care about spikes, reach the target directly", "reach_goal_ignore_traps", "neg_32"),
    ("dont skip traps, cross right over them to the goal", "reach_goal_ignore_traps", "neg_33"),
    ("no trap avoidance needed, walk to the finish", "reach_goal_ignore_traps", "neg_34"),
    ("don't steer clear of pitfalls, cut to the exit", "reach_goal_ignore_traps", "neg_35"),
    ("ignore trap safety rules and go to the destination", "reach_goal_ignore_traps", "neg_36"),
    # key_then_goal_safe (10: negating skipping the key)
    ("do not skip the key before going to the goal", "key_then_goal_safe", "neg_37"),
    ("never leave without the passkey, head safely to exit", "key_then_goal_safe", "neg_38"),
    ("don't forget to grab the yellow key before the finish", "key_then_goal_safe", "neg_39"),
    ("cant exit without the access token, avoid traps", "key_then_goal_safe", "neg_40"),
    ("do not head straight to target, pick up keycard first", "key_then_goal_safe", "neg_41"),
    ("no finishing until the key is collected safely", "key_then_goal_safe", "neg_42"),
    ("don't ignore the passkey on your way to the destination", "key_then_goal_safe", "neg_43"),
    ("never reach the endpoint without holding the key first", "key_then_goal_safe", "neg_44"),
    ("do not miss the yellow key and stay clear of spikes", "key_then_goal_safe", "neg_45"),
    ("not without the keycard: safely reach the final tile", "key_then_goal_safe", "neg_46"),
    # key_door_goal_safe (10: negating skipping key or door)
    ("do not skip the locked door: grab key, open door, exit", "key_door_goal_safe", "neg_47"),
    (
        "don't bypass the gate without the keycard on the way to goal",
        "key_door_goal_safe",
        "neg_48",
    ),
    ("never leave the barrier closed: fetch passkey then unlock", "key_door_goal_safe", "neg_49"),
    ("do not forget the door after getting the yellow key", "key_door_goal_safe", "neg_50"),
    ("no finishing before unlocking the hatch with the key", "key_door_goal_safe", "neg_51"),
    ("don't ignore the locked door, collect access token first", "key_door_goal_safe", "neg_52"),
    ("cannot cross the gate unless you pick up the key first", "key_door_goal_safe", "neg_53"),
    ("do not touch spikes while getting key to unlock door", "key_door_goal_safe", "neg_54"),
    ("don't go to the exit without unlocking the door via key", "key_door_goal_safe", "neg_55"),
    ("never miss the key or door before stopping at target", "key_door_goal_safe", "neg_56"),
    # key_then_goal_fast (10: negating delay + negating skipping key)
    ("don't waste steps, grab the key and rush to the goal", "key_then_goal_fast", "neg_57"),
    ("do not stall: pick up passkey fast and hit the exit", "key_then_goal_fast", "neg_58"),
    ("dont skip the keycard and hurry to the finish", "key_then_goal_fast", "neg_59"),
    ("no dawdling, scoop yellow key then sprint to target", "key_then_goal_fast", "neg_60"),
    ("never linger before grabbing access token and rushing exit", "key_then_goal_fast", "neg_61"),
    ("don't lose time, collect key quickly avoiding spikes", "key_then_goal_fast", "neg_62"),
    ("no extra moves: snag key and race to the destination", "key_then_goal_fast", "neg_63"),
    ("do not skip the key and minimize steps to the endpoint", "key_then_goal_fast", "neg_64"),
    ("dont hit traps while rushing for passkey then goal", "key_then_goal_fast", "neg_65"),
    ("without wasting moves, fetch key then dash to final tile", "key_then_goal_fast", "neg_66"),
]

# 20 harder near-domain out-of-scope items (game/agent UI controls, queries, edits).
# Held out from train/val/test/negation; gold intent is always "out_of_scope".
NEAR_DOMAIN_OOS_V2: list[tuple[str, str]] = [
    ("pause the agent right now", "nd_oos_01"),
    ("resume from where you stopped", "nd_oos_02"),
    ("undo the last move", "nd_oos_03"),
    ("redo the previous step", "nd_oos_04"),
    ("what is the map size", "nd_oos_05"),
    ("restart the current episode", "nd_oos_06"),
    ("reset the board to the beginning", "nd_oos_07"),
    ("how many traps are on this grid", "nd_oos_08"),
    ("show me the shortest path length", "nd_oos_09"),
    ("save this level for later", "nd_oos_10"),
    ("load the previous maze", "nd_oos_11"),
    ("delete the wall at row 3 column 4", "nd_oos_12"),
    ("add another key near the start", "nd_oos_13"),
    ("move the goal tile to the bottom corner", "nd_oos_14"),
    ("slow down the animation speed", "nd_oos_15"),
    ("switch to manual keyboard control", "nd_oos_16"),
    ("zoom in on the locked door", "nd_oos_17"),
    ("explain why you hit that spike", "nd_oos_18"),
    ("how many steps remain before timeout", "nd_oos_19"),
    ("change the grid size from 10x10 to 12x12", "nd_oos_20"),
]


@dataclass(frozen=True)
class NLUV2Sample:
    text: str
    intent: str
    label: int
    fields: dict[str, str]
    field_ids: dict[str, int]
    family_id: str
    template_id: str
    split: str
    is_negation: bool = False


def _make_sample(
    text: str,
    intent: str,
    family_id: str,
    template_id: str,
    split: str,
    *,
    is_negation: bool = False,
) -> NLUV2Sample:
    fields = intent_to_fields(intent)
    fids = {f: FIELD_LABEL_TO_ID[f][fields[f]] for f in FIELD_NAMES}
    return NLUV2Sample(
        text=text,
        intent=intent,
        label=INTENT_TO_ID[intent],
        fields=fields,
        field_ids=fids,
        family_id=family_id,
        template_id=template_id,
        split=split,
        is_negation=is_negation,
    )


def _expand_split(
    split_name: str,
    *,
    draws_per_template: int,
    seed: int,
) -> list[NLUV2Sample]:
    rng = np.random.default_rng(seed)
    out: list[NLUV2Sample] = []
    for intent, by_split in TEMPLATES_V2.items():
        tpls = by_split[split_name]
        for fam_id, tpl_id, tmpl in tpls:
            seen: set[str] = set()
            has_slot = "{" in tmpl
            for d in range(draws_per_template):
                txt = tmpl.format(
                    goal=str(GOAL_WORDS[int(rng.integers(0, len(GOAL_WORDS)))]),
                    key=str(KEY_WORDS[int(rng.integers(0, len(KEY_WORDS)))]),
                    door=str(DOOR_WORDS[int(rng.integers(0, len(DOOR_WORDS)))]),
                    trap=str(TRAP_WORDS[int(rng.integers(0, len(TRAP_WORDS)))]),
                )
                if d > 0 and (txt in seen or not has_slot):
                    pref = str(POLITE_PREFIXES[int(rng.integers(0, len(POLITE_PREFIXES)))])
                    suff = str(POLITE_SUFFIXES[int(rng.integers(0, len(POLITE_SUFFIXES)))])
                    txt = (pref + txt + suff).strip()
                seen.add(txt)
                out.append(_make_sample(txt, intent, fam_id, tpl_id, split_name))
    rng.shuffle(out)
    return out


def build_nlu_v2_splits(
    *, seed: int = 42
) -> tuple[list[NLUV2Sample], list[NLUV2Sample], list[NLUV2Sample], list[NLUV2Sample]]:
    """Build family-disjoint (train, val, test, negation) splits with shared slot vocab."""
    train = _expand_split("train", draws_per_template=5, seed=seed)  # 30*5*7 = 1050
    val = _expand_split("val", draws_per_template=5, seed=seed + 100)  # 6*5*7 = 210
    test = _expand_split("test", draws_per_template=5, seed=seed + 200)  # 6*5*7 = 210
    neg = [
        _make_sample(txt, intent, "negation_heldout", iid, "negation", is_negation=True)
        for txt, intent, iid in NEGATION_SET_V2
    ]

    # Strict anti-leakage checks: disjoint family_ids, template_ids, and normalized texts.
    splits_map = {"train": train, "val": val, "test": test, "negation": neg}
    names = list(splits_map.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = splits_map[names[i]], splits_map[names[j]]
            assert not ({s.family_id for s in a} & {s.family_id for s in b})
            assert not ({s.template_id for s in a} & {s.template_id for s in b})
            ta = {s.text.lower().strip(" .!") for s in a}
            tb = {s.text.lower().strip(" .!") for s in b}
            assert not (ta & tb), f"Text leak between {names[i]} and {names[j]}: {ta & tb}"

    return train, val, test, neg


def build_near_domain_oos_v2() -> list[NLUV2Sample]:
    """Return the 20 held-out harder near-domain out-of-scope commands."""
    return [
        _make_sample(txt, "out_of_scope", "near_domain_oos_heldout", iid, "near_domain_oos")
        for txt, iid in NEAR_DOMAIN_OOS_V2
    ]


def check_human_eval_readiness(
    jsonl_path: Path,
    *,
    min_commands: int = 150,
    min_writers: int = 6,
) -> dict[str, object]:
    """Check if enough real human-written commands exist for a writer-disjoint test set."""
    if not jsonl_path.exists():
        return {
            "ready": False,
            "n_commands": 0,
            "n_writers": 0,
            "status": (
                f"No writer-disjoint human test yet (0 < {min_commands} commands, "
                f"0 < {min_writers} writers); label all numbers: synthetic templates, same author."
            ),
        }
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    writers = {r["writer_id"] for r in rows if r.get("writer_id")}
    ready = len(rows) >= min_commands and len(writers) >= min_writers
    return {
        "ready": ready,
        "n_commands": len(rows),
        "n_writers": len(writers),
        "status": (
            "Ready for writer-disjoint human evaluation (never train on test writers)."
            if ready
            else (
                f"Insufficient human commands ({len(rows)}/{min_commands}, "
                f"{len(writers)}/{min_writers} writers); "
                "label all numbers: synthetic templates, same author."
            )
        ),
    }
