"""Knob sets for the LLM proposer: the v7 set (7 knobs) and an extended set of 20.

Pure Python (no numpy / Isaac imports), so both the Isaac Lab env (replays, scoring) and the LLM venv
(API calls) can import it. A KnobSet does everything llm_attribution.py does for the fixed 7 knobs:
prompt text, the JSON output schema, validation, canonical candidate keys, the hypothesis class a
candidate implies, and the attribute.py ``replay_cfg`` it runs as.

Candidate keys are compatible with v7: a candidate that only changes the first 7 knobs gets exactly
the key llm_attribution.candidate_key gives it, so existing v7 replays are reused.
"""

import json
import math

import llm_attribution as llm

# knob -> (kind, nominal, lower, upper or choices, description, hypothesis class)
# kinds: int, float (positive, sampled log-uniform), float_lin (may be zero / negative, sampled uniform), enum
_V7 = {name: (*spec, None) for name, spec in llm.KNOBS.items()}
KNOBS20 = {
    **_V7,
    # numerics (do_nu)
    "robot_solver_velocity_iterations": ("int", 0, 0, 16, "PhysX solver velocity iterations of the robot articulation", "H_nu"),
    "cube_solver_velocity_iterations": ("int", 1, 0, 16, "PhysX solver velocity iterations of the cube", "H_nu"),
    "solver_type": ("enum", "TGS", None, ["TGS", "PGS"], "PhysX solver: TGS (temporal Gauss-Seidel) or PGS (projected Gauss-Seidel)", "H_nu"),
    "friction_correlation_distance": ("float", 0.00625, 0.0005, 0.05, "PhysX distance [m] within which contact points share one friction anchor", "H_nu"),
    "cube_max_depenetration_velocity": ("float", 5.0, 0.05, 100.0, "maximum velocity [m/s] PhysX uses to push the cube out of penetration", "H_nu"),
    # robot (do_theta)
    "arm_stiffness_scale": ("float", 1.0, 0.25, 4.0, "multiplier on the arm joint drives' stiffness (kp 80)", "H_theta-arm"),
    "arm_damping_scale": ("float", 1.0, 0.25, 4.0, "multiplier on the arm joint drives' damping (kd 4)", "H_theta-arm"),
    "arm_effort_limit_scale": ("float", 1.0, 0.25, 2.0, "multiplier on the arm joints' effort limits (87 / 12 N·m)", "H_theta-arm"),
    "finger_stiffness_scale": ("float", 1.0, 0.1, 4.0, "multiplier on the finger drives' stiffness (kp 2000)", "H_theta-gripper"),
    # contact material (do_theta)
    "contact_restitution": ("float_lin", 0.0, 0.0, 0.9, "coefficient of restitution of the cube and the finger pads (nominal 0: contacts do not bounce)", "H_theta-contact"),
    # object (do_theta)
    "cube_size_scale": ("float", 1.0, 0.8, 1.25, "multiplier on the cube's size (nominal edge ~5 cm)", "H_theta-cube_size"),
    # timing and sensing (do_theta)
    "control_delay_steps": ("int", 0, 0, 4, "control steps between a command and its execution on the robot (20 ms per step)", "H_other-delay"),
    "joint_position_offset_rad": ("float_lin", 0.0, -0.05, 0.05, "constant offset [rad] on the measured arm joint positions", "H_other-sensor"),
}
_V7_CLASSES = {"cube_mass_scale": "H_theta-mass", "friction_scale": "H_theta-friction", "gripper_effort_scale": "H_theta-gripper"}

# extra simulator configuration text for the knobs that SIM_CONFIG does not describe yet
SIM_CONFIG20 = {
    **llm.SIM_CONFIG,
    "solver": "PhysX TGS; robot articulation solver velocity iterations 0, cube 1",
    "contact": ("PhysX defaults for contact/rest offsets; restitution 0 (cube and finger pads); bounce threshold velocity"
                " 0.01 m/s; friction correlation distance 0.00625 m; cube max depenetration velocity 5 m/s"),
    "timing_and_sensing": "commands are executed in the control step they are sent; joint positions measured without offset",
}


class KnobSet:
    def __init__(self, name: str, knobs: dict, sim_config: dict):
        self.name, self.knobs, self.sim_config = name, knobs, sim_config

    # prompt

    def knob_text(self) -> str:
        lines = []
        for name, (kind, nominal, lo, hi, desc, _) in self.knobs.items():
            rng = f"one of {hi}" if kind == "enum" else f"[{lo}, {hi}]"
            lines.append(f"  {name}: {desc}; nominal {nominal}; allowed {rng}")
        return "\n".join(lines)

    def schema(self) -> dict:
        props = {"kind": {"type": "string", "enum": ["do_nu", "do_theta"]}, "rationale": {"type": "string"},
                 "explains": {"type": "string"}}
        for name, (kind, _, _, hi, _, _) in self.knobs.items():
            props[name] = {"type": "integer"} if kind == "int" else {"type": "string", "enum": list(hi)} if kind == "enum" else {"type": "number"}
        return {
            "type": "object",
            "properties": {
                "knob_analysis": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"knob": {"type": "string", "enum": list(self.knobs)},
                                   "if_increased": {"type": "string"}, "if_decreased": {"type": "string"}},
                    "required": ["knob", "if_increased", "if_decreased"], "additionalProperties": False}},
                "analysis": {"type": "string"},
                "candidates": {"type": "array", "items": {
                    "type": "object", "properties": props,
                    "required": ["kind", "rationale", "explains", *self.knobs], "additionalProperties": False}},
            },
            "required": ["knob_analysis", "analysis", "candidates"],
            "additionalProperties": False,
        }

    # candidates

    def validate(self, c: dict) -> dict | None:
        """Clamps every knob into its range (2 significant digits for floats); None if malformed or nominal."""
        out = {"kind": c.get("kind"), "rationale": c.get("rationale", ""), "explains": c.get("explains", "")}
        for name, (kind, nominal, lo, hi, _, _) in self.knobs.items():
            v = c.get(name, nominal)
            try:
                if kind == "enum":
                    v = v if v in hi else nominal
                elif kind == "int":
                    v = int(min(max(int(round(float(v))), lo), hi))
                else:
                    v = float(f"{min(max(float(v), lo), hi):.2g}")
                    if f"{v:.2g}" == f"{nominal:.2g}":
                        v = nominal  # a nominal with more digits (0.00625) stays nominal
            except (TypeError, ValueError):
                return None
            out[name] = v
        if all(out[n] == spec[1] for n, spec in self.knobs.items()):
            return None
        return out

    def changed(self, c: dict) -> dict:
        return {n: c[n] for n, spec in self.knobs.items() if c[n] != spec[1]}

    def key(self, c: dict) -> str:
        parts = [f"{n}={v:.3g}" if isinstance(v, float) else f"{n}={v}" for n, v in self.changed(c).items()]
        return "llm_" + "__".join(parts).replace(".", "p")

    def candidate_class(self, c: dict) -> str:
        """Class implied by the changed knobs: any numerics knob -> H_nu; otherwise the physical knob with the
        largest relative change (timing / sensing knobs count as a change of 1 in log space)."""
        changed = self.changed(c)
        if any(self.knobs[n][5] == "H_nu" or n in llm.NUMERICS_KNOBS for n in changed):
            return "H_nu"
        dev = {}
        for n, v in changed.items():
            kind, nominal = self.knobs[n][0], self.knobs[n][1]
            size = abs(math.log(v / nominal)) if kind == "float" else 1.0
            cls = self.knobs[n][5] or _V7_CLASSES[n]
            dev[cls] = max(dev.get(cls, 0.0), size)
        return max(dev, key=dev.get)

    def to_replay_cfg(self, c: dict) -> dict:
        """attribute.py replay_cfg: LiftSim keyword arguments plus cube_mass_scale / friction_scale."""
        cfg = llm.to_replay_cfg({n: c.get(n, llm.KNOBS[n][1]) for n in llm.KNOBS})
        extra = {
            "robot_solver_velocity_iterations": ("robot_velocity_iters", int),
            "cube_solver_velocity_iterations": ("cube_velocity_iters", int),
            "contact_restitution": ("restitution", float),
            "friction_correlation_distance": ("friction_correlation_distance", float),
            "cube_max_depenetration_velocity": ("cube_max_depenetration_velocity", float),
            "arm_stiffness_scale": ("arm_stiffness_scale", float),
            "arm_damping_scale": ("arm_damping_scale", float),
            "arm_effort_limit_scale": ("arm_effort_scale", float),
            "finger_stiffness_scale": ("finger_stiffness_scale", float),
            "cube_size_scale": ("cube_size_scale", float),
            "control_delay_steps": ("replay_action_delay", int),
            "joint_position_offset_rad": ("q_bias", float),
        }
        for name, value in self.changed(c).items():
            if name == "solver_type":
                cfg["solver_type"] = {"PGS": 0, "TGS": 1}[value]
            elif name in extra:
                kwarg, cast = extra[name]
                cfg[kwarg] = cast(value)
        return cfg

    def parse_reply(self, text: str) -> list[dict]:
        reply = json.loads(text)
        return [v for c in reply.get("candidates", [])[:5] if (v := self.validate(c)) is not None]


KNOB_SETS = {
    "7": KnobSet("7", _V7, llm.SIM_CONFIG),
    "20": KnobSet("20", KNOBS20, SIM_CONFIG20),
}
assert len(KNOBS20) == 20
