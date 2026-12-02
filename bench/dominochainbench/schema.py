"""Shared vocabulary for DominoChainBench v4: answer options, physics checklists,
handoff checklists, event classes. Everything the task builder, question
generator and scorer agree on lives here, so the three cannot drift apart."""

STRUCTURES = ["single_collision", "serial_chain", "fork", "merge",
              "pause_wait", "cross_material", "combination"]

MATERIALS = {"rigid", "granular", "liquid", "gas"}

# Event classes (spec: start, resume and restart must be different event types).
EVENT_CLASSES = {"start", "occur", "resume", "restart"}

# Start kinds; "initial" means the prerequisite holds at the first frame
# (e.g. a ball already rolling), so no start-prerequisite question is asked.
START_KINDS = {"initial", "triggered"}

FORK_RULES = {"AND", "XOR", "OR", "partition"}
MERGE_RULES = {"AND", "OR", "k_of_n", "ordered", "sync", "inhibit"}
VALIDITY = {"latched", "coincident", "expiring", "consumable"}
HANDOFFS = {"contact", "support_removal", "medium_transfer", "threshold"}

# ---- answer option sets (ids are what the judge returns) ----
OPT = {
    "occ": ["occurred", "did_not_occur", "cannot_tell"],
    "yesno": ["yes", "no", "cannot_tell"],
    "order": ["first_before_second", "second_before_first", "about_same_time",
              "one_did_not_occur", "cannot_tell"],
    "causal": ["first_caused_second", "second_caused_first", "no_visible_link",
               "one_did_not_occur", "cannot_tell"],
    "contact": ["gap", "pass_through", "normal_contact", "cannot_tell"],
    "concur": ["simultaneous", "one_after_another", "cannot_tell"],
    "final": ["reached_and_held", "reached_then_broken", "not_reached", "cannot_tell"],
    "realism": ["realistic", "minor_artifacts", "major_artifacts", "cannot_tell"],
}

# ---- physics checklists per event type (spec 4.2) ----
# Each item: (key, level, question template, expected answer). {X} is the
# event's subject phrase. Questions are phrased so a correct video answers the
# expected value; any other definite answer is a violation.
PHYSICS = {
    "rigid_topple": [
        ("sequential", "core", "Do the pieces of {X} fall one after another in order along the row?", "yes"),
        ("same_direction", "core", "Do all pieces of {X} fall in the same direction?", "yes"),
        ("touch_before_fall", "core", "Does each piece of {X} start falling only after the previous piece touches it?", "yes"),
        ("settle", "secondary", "After falling, do the pieces of {X} come to rest without bouncing back up?", "yes"),
    ],
    "single_topple": [
        ("pivot_base", "core", "Does {X} tip over by rotating about one of its bottom edges, rather than sliding, floating or bending?", "yes"),
        ("one_direction", "core", "Once {X} starts tipping, does it keep falling the same way, without reversing direction midway?", "yes"),
        ("solid", "core", "As {X} falls, does it stay solid and avoid passing through any other object?", "yes"),
        ("settle", "secondary", "Does {X} end up lying at rest on the surface?", "yes"),
    ],
    "roll_slide": [
        ("continuous", "core", "Does {X} move continuously, without jumping or teleporting between frames?", "yes"),
        ("on_support", "core", "Does {X} stay on the surface it moves along, without floating or sinking into it?", "yes"),
        ("slows_when_blocked", "secondary", "When {X} meets an obstacle or friction, does it slow down or stop in a plausible way?", "yes"),
    ],
    "rotate_part": [
        ("pivot", "core", "Does {X} turn around a fixed pivot or hinge, rather than sliding or deforming?", "yes"),
        ("direction_matches_force", "core", "Does {X} turn in the direction it is pushed or pulled?", "yes"),
        ("holds_open", "secondary", "After moving, does {X} stay in its new position?", "yes"),
    ],
    "granular_flow": [
        ("flows_down", "core", "Does {X} flow out of its opening and fall downward?", "yes"),
        ("no_creation", "core", "Does the amount of {X} increase out of nowhere?", "no"),
        ("piles", "secondary", "Where {X} lands, does it form a sloped pile?", "yes"),
    ],
    "liquid_flow": [
        ("downhill", "core", "Does {X} flow from higher to lower places?", "yes"),
        ("from_opening", "core", "Does {X} come out only through an opening or gap?", "yes"),
        ("no_creation", "core", "Does the amount of {X} increase out of nowhere?", "no"),
        ("fills_bottom_up", "secondary", "Where {X} collects in a container, does it fill from the bottom up with a level surface?", "yes"),
    ],
    "float_rise": [
        ("rises_with_level", "core", "Does {X} rise together with the water level?", "yes"),
        ("stays_on_surface", "core", "Does {X} stay floating on the surface instead of sinking?", "yes"),
        ("pace", "secondary", "Does {X} rise at about the same pace as the water level?", "yes"),
    ],
    "gas_fill": [
        ("from_source", "core", "Does {X} spread out starting from its source?", "yes"),
        ("contained", "core", "Is {X} kept inside the container's walls?", "yes"),
        ("gradual", "secondary", "Does {X} fill gradually rather than appearing all at once?", "yes"),
    ],
}

# Applied to every video once (spec 4.2, "all types").
GENERIC_PHYSICS = [
    ("identity", "core", "Do all objects keep their identity and shape throughout, without appearing, disappearing or merging?", "yes"),
    ("no_cut", "core", "Is the video one continuous shot, without any cut or sudden scene change?", "yes"),
    ("gravity", "secondary", "Do falling or flowing things move in the direction of gravity?", "yes"),
]

# ---- handoff checklists per handoff type (spec 4.3) ----
# Templates use {A} (cause subject) and {B} (effect subject).
HANDOFF_CHECKS = {
    "contact": [
        ("H1", "act", "Does {A} actually touch {B}?", "yesno", "yes"),
        ("H2", "quality", "When {A} meets {B}, is there a visible gap between them, do they pass through each other, or is it normal contact?", "contact", "normal_contact"),
        ("H4", "direction", "Does {B} move in the same direction as {A} pushes it?", "yesno", "yes"),
        ("H4", "force", "Is the motion of {B} roughly in proportion to how hard it is hit (no tiny tap sending it flying)?", "yesno", "yes"),
    ],
    "support_removal": [
        ("H1", "act", "Is the support or barrier holding {B} actually moved out of the way by {A}?", "yesno", "yes"),
        ("H4", "direction", "Does {B} move in the direction that the removed support had been blocking?", "yesno", "yes"),
    ],
    "medium_transfer": [
        ("H1", "act", "Does {A} actually reach {B}?", "yesno", "yes"),
        ("H4", "direction", "Does {B} respond in the way being reached by {A} would push it?", "yesno", "yes"),
    ],
    "threshold": [
        ("H1", "act", "Does {A} build up to the point where it affects {B} (for example, enough weight or a high enough level)?", "yesno", "yes"),
        ("H4", "direction", "Does {B} respond in the direction the build-up of {A} would push it?", "yesno", "yes"),
    ],
}

# Timestamp questions per handoff (spec 4.3, H3). The judge reads two times off
# the frame stamps and the scorer checks the delay window, which catches late
# or early triggers that yes/no questions let through.
TIMING = {
    "contact": ("At what time does {A} first touch {B}?",
                "At what time does {B} first start to move?", (-0.25, 0.6)),
    "support_removal": ("At what time does {A} first start moving the support or barrier that holds {B}?",
                        "At what time does {B} first start to move?", (-0.25, 1.5)),
    "medium_transfer": ("At what time does {A} first reach {B}?",
                        "At what time does {B} first start to respond (move, rise or change)?", (-0.25, 1.5)),
}

VIEW_TEXT = {
    "side": "Static side view from a fixed camera: no camera movement, no zoom, no cuts. The whole setup stays fully in frame for the entire clip.",
    "top": "Static top-down view from a fixed camera directly above: no camera movement, no zoom, no cuts. The whole setup stays fully in frame for the entire clip.",
}
VIEW_QUESTION = {
    "side": "Is the camera a fixed side view that does not move, zoom or cut, with the whole setup in frame the entire time?",
    "top": "Is the camera a fixed top-down view from directly above that does not move, zoom or cut, with the whole setup in frame the entire time?",
}
