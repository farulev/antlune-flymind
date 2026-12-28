import os
import json
"""
Antlune FlyMind Organism, Pharmacology & Reproduction Module
- Full cellular aging (ROS, DNA damage, mitochondrial health, telomeres, synaptic integrity)
- Real Drosophila organs (hemolymph trehalose, hydration, fat body, gut, Malpighian tubules, tracheal ATP, innate immunity)
- Real biological death & autopsy cause of death
- PK/PD Pharmacology Lab (12 preset substances + custom substance builder)
- Multi-Specimen Manager (up to 10 living flies in the same 3D room, exact cloning & twin comparison)
- Biological Sex (male/female), pheromones (cVA / 7,11-HD), P1/pC1 courtship wing-song, mating & genetic offspring!
"""
import copy
import math
import random
import re
import threading
import time
from collections import deque

from flymind_engine import FlyMindBrain
from flymind_metabolism import DrosophilaMetabolismFBA
from flymind_aging_ode import DIET_PRESETS, default_pathway_state, step_aging_ode

MAX_SPECIMENS = 48

VALID_INTENTIONS = {
    "fly_to_food",
    "fly_to_light",
    "explore",
    "hover_near_user",
    "rest",
    "groom",
    "courtship",
}

PRESET_SUBSTANCES = {
    "caffeine": {
        "label": "Кофеин",
        "half_life_s": 42.0,
        "dopamine": 0.18, "excitation": 0.55, "sedation": -0.35,
        "metabolism": 0.25, "aging_ros": 0.10, "toxicity": 0.08,
        "sleep_block": 0.70,
    },
    "ethanol": {
        "label": "Этанол",
        "half_life_s": 36.0,
        "dopamine": 0.30, "excitation": 0.25, "sedation": 0.65,
        "metabolism": -0.10, "aging_ros": 0.18, "toxicity": 0.28,
        "ataxia": 0.60,
    },
    "nicotine": {
        "label": "Никотин",
        "half_life_s": 28.0,
        "dopamine": 0.35, "excitation": 0.85, "sedation": 0.0,
        "metabolism": 0.30, "aging_ros": 0.22, "toxicity": 0.42,
    },
    "amphetamine": {
        "label": "Амфетамин / Дофамин",
        "half_life_s": 45.0,
        "dopamine": 0.95, "excitation": 0.85, "sedation": -0.5,
        "metabolism": 0.65, "aging_ros": 0.35, "toxicity": 0.34,
        "atp_drain": 0.45,
    },
    "gaba_sedative": {
        "label": "ГАМК / Седатив",
        "half_life_s": 38.0,
        "dopamine": -0.10, "excitation": -0.45, "sedation": 0.92,
        "metabolism": -0.30, "aging_ros": -0.05, "toxicity": 0.12,
    },
    "octopamine": {
        "label": "Октопамин",
        "half_life_s": 32.0,
        "dopamine": 0.15, "excitation": 0.75, "sedation": -0.40,
        "metabolism": 0.40, "aging_ros": 0.08, "toxicity": 0.05,
        "octopamine_boost": 0.65,
    },
    "glucose": {
        "label": "Глюкоза / Сахар",
        "half_life_s": 25.0,
        "dopamine": 0.20, "excitation": 0.10, "sedation": 0.0,
        "metabolism": 0.35, "aging_ros": 0.03, "toxicity": 0.0,
        "glucose_boost": 0.45,
    },
    "rapamycin": {
        "label": "Рапамицин (геропротектор TOR)",
        "half_life_s": 90.0,
        "dopamine": 0.0, "excitation": -0.05, "sedation": 0.05,
        "metabolism": -0.15, "aging_ros": -0.55, "toxicity": 0.02,
        "aging_slow": 0.55,
    },
    "antioxidant": {
        "label": "Антиоксидант (ресвератрол)",
        "half_life_s": 70.0,
        "dopamine": 0.05, "excitation": 0.0, "sedation": 0.0,
        "metabolism": 0.05, "aging_ros": -0.75, "toxicity": -0.12,
        "mito_repair": 0.35,
    },
    "insecticide": {
        "label": "Инсектицид (имидаклоприд)",
        "half_life_s": 65.0,
        "dopamine": 0.0, "excitation": 1.25, "sedation": 0.35,
        "metabolism": 0.80, "aging_ros": 0.55, "toxicity": 1.20,
        "convulsions": 0.90,
    },
    "paraquat": {
        "label": "Паракват (окислительный стресс)",
        "half_life_s": 60.0,
        "dopamine": -0.25, "excitation": -0.10, "sedation": 0.20,
        "metabolism": 0.30, "aging_ros": 1.35, "toxicity": 0.72,
    },
    "bacteria": {
        "label": "Бактерии (инфекция)",
        "half_life_s": 80.0,
        "dopamine": -0.15, "excitation": -0.20, "sedation": 0.30,
        "metabolism": 0.25, "aging_ros": 0.25, "toxicity": 0.10,
        "infection_add": 0.42,
    },
}


def sanitize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u2014", " - ").replace("\u2013", "-")
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def hypoxic_coma_guard(sp) -> bool:
    return float(getattr(sp, "oxygen_pct", 21.0)) < 3.0


BRAIN_TIERS = ("bio_138k", "sentient_1m", "mega_5m", "hybrid_llm")
TIER_NEURONS = {"bio_138k": 138639, "sentient_1m": 1003639, "mega_5m": 5138639, "hybrid_llm": 1003639}
TIER_BADGE = {"bio_138k": "138 639", "sentient_1m": "1 003 639", "mega_5m": "5 138 639", "hybrid_llm": "1M + LLM"}
TIER_SUFFIX = {"bio_138k": "(Биология)", "sentient_1m": "(Разумная 1M)", "mega_5m": "(Мега 5M)", "hybrid_llm": "(LLM Сверхразум)"}
TIER_RU = {"bio_138k": "Биология 138K", "sentient_1m": "Разум 1M", "mega_5m": "Мега-спайк 5M", "hybrid_llm": "Гибридный Сверхразум LLM"}
LLM_GOALS = ("explore", "feed", "drink", "court", "groom", "rest", "avoid_danger", "swarm_lead")


def tier_from_mode(mode: str) -> str:
    if mode in BRAIN_TIERS:
        return mode
    return "sentient_1m" if mode == "sentient" else "bio_138k"


def strip_tier_suffix(name: str) -> str:
    for suf in list(TIER_SUFFIX.values()) + ["(Разумная)", "(1M)"]:
        name = name.replace(" " + suf, "").replace(suf, "")
    return name.strip()


class FlySpecimen:
    """Single biological or sentient Drosophila specimen with full cells, organs, PK/PD, sex & reproduction."""

    def __init__(
        self,
        spec_id: str,
        name: str,
        mode: str = "biology",  # "biology" | "sentient"
        sex: str = "female",    # "female" | "male"
        generation: int = 1,
        parents: list | None = None,
        genetics: dict | None = None,
        pos: tuple[float, float, float] | None = None,
        start_stage: str = "adult",
    ):
        self.id = spec_id
        self.name = sanitize_text(name)
        self.brain_tier = tier_from_mode(mode)
        self.mode = "biology" if self.brain_tier == "bio_138k" else "sentient"
        self.llm_goal = ""
        self.llm_thought = ""
        self.llm_plan = ""
        self.llm_provider = ""
        self.llm_updated = ""
        self.llm_calls = 0
        self.llm_feed = deque(maxlen=14)
        self.sex = "male" if sex == "male" else "female"
        self.generation = int(generation)
        self.parents = list(parents or [])

        # Genetics (inherited & mutated in offspring)
        g = genetics or {}
        self.genetics = {
            "lifespan_factor": round(float(g.get("lifespan_factor", random.uniform(0.92, 1.12))), 3),
            "metabolism_rate": round(float(g.get("metabolism_rate", random.uniform(0.90, 1.10))), 3),
            "toxin_resistance": round(float(g.get("toxin_resistance", random.uniform(0.90, 1.15))), 3),
            "dopamine_baseline": round(float(g.get("dopamine_baseline", random.uniform(0.32, 0.44))), 3),
        }

        # 3D Pose & Kinematics
        px, py, pz = pos if pos else (random.uniform(0.26, 0.74), random.uniform(0.26, 0.74), 0.0)
        self.x = px
        self.y = py
        self.z = pz
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.yaw = random.uniform(-math.pi, math.pi)
        self.pitch = 0.0
        self.roll = 0.0
        self.wing_hz = 0.0
        self.proboscis_ext = 0.0
        self.leg_phase = 0.0
        self.courtship_wing_ext = 0.0  # 0..1 sideways one-wing courtship song display!
        self.behavior = "walking"
        self.trail = deque(maxlen=70)
        self._turn_bias = None
        self._desc_base = None
        self._fwd_base = None
        self._flight_fatigue = 0.0
        self._cuticle_dust = random.uniform(0.05, 0.25)

        # Life, 4-Stage Metamorphosis (egg 0-1d, larva 1-5d, pupa 5-9d, adult 9+d), Aging & Death
        self.alive = True
        if start_stage == "egg":
            self.age_days = 0.0
            self.z = 0.0
            self.behavior = "egg"
        elif start_stage == "larva":
            self.age_days = 1.5
            self.z = 0.0
            self.behavior = "crawling"
        elif start_stage == "pupa":
            self.age_days = 5.5
            self.z = 0.0
            self.behavior = "pupa"
        else:
            self.age_days = 12.0  # adult imago Drosophila (lifespan ~55-65 days)
            if pos is None:
                self.z = 0.0
        self.life_stage = self._calc_life_stage()
        self.sync_stage_name()
        self.cause_of_death = ""
        self.death_age_days = None

        # Cellular Aging State
        self.cells = {
            "ros": 0.08,
            "dna_damage": 0.04,
            "mitochondrial_health": 0.96,
            "telomere_integrity": 0.95,
            "synaptic_integrity": 0.98,
        }

        # Organs & Metabolism
        self.organs = {
            "hemolymph_trehalose": 0.78,
            "hydration": 0.85,
            "fat_body": 0.76,
            "gut_fill": 0.52,
            "gut_waste": 0.12,
            "excretion_count": 0,
            "malpighian_tubules": 0.96,
            "tracheal_atp": 0.88,
            "innate_immunity": 0.90,
            "infection_load": 0.0,
            "toxicity": 0.0,
        }

        # Artificial Hormones & Neuromodulators
        self.hormones = {
            "octopamine": 0.54,
            "dopamine": self.genetics["dopamine_baseline"],
            "serotonin": 0.36,
            "energy": 0.76,
            "insulin": 0.72,
            "akh_hunger": 0.24,
            "juvenile_hormone": 0.62,
            "ecdysone": 0.40,
            "circadian_hour": 11.5,
            "sleep_pressure": 0.12,
            "libido": 0.72 if self.sex == "male" else 0.65,
            "auto_regulate": True,
        }

        # Pheromones, Courtship & Reproduction
        self.repro = {
            "cva_pheromone": 0.85 if self.sex == "male" else 0.05,
            "hd711_pheromone": 0.88 if self.sex == "female" else 0.05,
            "p1_courtship_drive": 0.0,
            "pc1_receptivity": 0.78 if self.sex == "female" else 0.0,
            "mating_state": "idle",  # idle | courting | mating | gravid
            "mate_id": "",
            "mating_timer": 0.0,
            "gravid_timer": 0.0,
            "refractory_timer": 0.0,
            "eggs_laid": 0,
            "matings_count": 0,
        }

        # Active PK/PD Substances: key -> { label, concentration, half_life_s, params }
        self.substances = {}
        # Real Coupled Scientific Aging ODE Pathway + Live iDrosophila1 FBA
        self.pathway = default_pathway_state()
        self.ode_summary = {"aging_rate_mult": 1.0, "repair_boost": 0.5, "fecundity_mult": 1.0, "diet_id": "balanced", "diet_pc": "1:8"}
        self.fba = {
            "atp_production": 54.0, "glycolysis_flux": 1.9, "tca_flux": 4.0,
            "oxphos_flux": 19.5, "lipid_synthesis": 0.25, "aa_catabolism": 0.4,
            "autophagy_flux": 0.9, "ros_byproduct": 0.25, "solver": "scipy-highs-fba", "feasible": True,
        }
        self._last_fba_ts = 0.0
        self.last_pharma_effects = {
            "dopamine": 0.0, "excitation": 0.0, "sedation": 0.0,
            "metabolism": 0.0, "aging_ros": 0.0, "toxicity": 0.0,
            "ataxia": 0.0, "convulsions": 0.0, "aging_slow": 0.0,
        }

        # Bidirectional AI State (used when mode == "sentient")
        self.ai_enabled = (self.mode == "sentient")
        self.ai_intention = ""
        self.ai_strength = 0.0
        self.ai_waypoint = None  # optional [x, y, z] executable motor target
        self.ai_cortex_boost = ""  # "", "l1", "l2", "l3"
        self.ai_dopamine_reward = 0.0
        self.ai_thought = (
            "Разумная муха готова: 1 003 639 нейронов + STDP + двусторонний ИИ."
            if self.mode == "sentient"
            else "Чистая биологическая Drosophila: 138 639 нейронов FlyWire v783, клетки, органы и инстинкты."
        )
        self.ai_backend = "ready" if self.mode == "sentient" else "off"
        self.chat_history = deque(maxlen=30)

        self.last_sensory = {
            "sugar_hz": 0.0, "water_hz": 0.0,
            "odor_left_hz": 0.0, "odor_right_hz": 0.0,
            "visual_left_hz": 0.0, "visual_right_hz": 0.0,
            "mechano_hz": 0.0, "pheromone_hz": 0.0,
        }
        self.summary_fw_spikes = 0
        self.summary_ctx_spikes = 0

    def _calc_life_stage(self) -> str:
        if self.age_days < 1.0:
            return "egg"
        if self.age_days < 5.0:
            return "larva"
        if self.age_days < 9.0:
            return "pupa"
        return "adult"

    def dev_stage_info(self):
        a = float(self.age_days)
        if a < 1.0:
            return ("egg", "Яйцо", clamp(a / 1.0, 0.0, 1.0))
        if a < 2.0:
            return ("larva_L1", "Личинка L1", clamp((a - 1.0) / 1.0, 0.0, 1.0))
        if a < 3.3:
            return ("larva_L2", "Личинка L2", clamp((a - 2.0) / 1.3, 0.0, 1.0))
        if a < 5.0:
            return ("larva_L3", "Личинка L3", clamp((a - 3.3) / 1.7, 0.0, 1.0))
        if a < 9.0:
            return ("pupa", "Куколка", clamp((a - 5.0) / 4.0, 0.0, 1.0))
        return ("adult", "Взрослая (имаго)", 1.0)

    def sync_stage_name(self):
        """Keep specimen display name aligned with its current developmental stage."""
        code, ru_label, _ = self.dev_stage_info()
        num_str = str(self.id).split("_")[-1] if "_" in str(self.id) else "1"
        if code != "adult":
            self.name = f"{ru_label} #{num_str}"
        else:
            nm = (self.name or "").strip()
            juv_prefixes = ("Яйцо", "Личинка", "Куколка")
            if not nm or any(nm.startswith(p) for p in juv_prefixes):
                sex_ru = "Самец" if self.sex == "male" else "Самка"
                self.name = f"{sex_ru} #{num_str} (F{self.generation})"

    def dose_substance(self, key: str, dose: float = 1.0, custom_spec: dict | None = None):
        if not self.alive:
            return
        dose = max(0.05, min(5.0, float(dose)))
        spec = copy.deepcopy(custom_spec) if custom_spec else copy.deepcopy(PRESET_SUBSTANCES.get(key))
        if not spec:
            return
        existing = self.substances.get(key)
        if existing:
            existing["concentration"] = min(6.0, existing["concentration"] + dose)
        else:
            self.substances[key] = {
                "key": key,
                "label": sanitize_text(spec.get("label", key)),
                "concentration": dose,
                "half_life_s": float(spec.get("half_life_s", 40.0)),
                "params": spec,
            }
        # Instant glucose/bacteria hooks
        if spec.get("glucose_boost", 0.0) > 0:
            self.organs["gut_fill"] = clamp(self.organs["gut_fill"] + 0.35 * dose)
            self.organs["hemolymph_trehalose"] = clamp(self.organs["hemolymph_trehalose"] + 0.30 * dose)
            self.organs["hydration"] = clamp(self.organs["hydration"] + 0.12 * dose)
        if spec.get("infection_add", 0.0) > 0:
            self.organs["infection_load"] = clamp(self.organs["infection_load"] + spec["infection_add"] * dose)

    def _step_pharmacology(self, dt_real: float) -> dict:
        eff = {
            "dopamine": 0.0, "excitation": 0.0, "sedation": 0.0,
            "metabolism": 0.0, "aging_ros": 0.0, "toxicity": 0.0,
            "ataxia": 0.0, "convulsions": 0.0, "aging_slow": 0.0,
            "mito_repair": 0.0, "sleep_block": 0.0, "atp_drain": 0.0,
            "octopamine_boost": 0.0,
        }
        tubule_rate = max(0.18, self.organs["malpighian_tubules"]) * self.genetics["toxin_resistance"]
        to_remove = []
        for k, sub in self.substances.items():
            c = sub["concentration"]
            hl = max(5.0, sub["half_life_s"] / tubule_rate)
            decay = math.exp(-math.log(2.0) * dt_real / hl)
            sub["concentration"] = c * decay
            if sub["concentration"] < 0.02:
                to_remove.append(k)
            p = sub["params"]
            # Hill-like saturation for receptor effects, linear for toxicity!
            sat = c / (0.65 + c)
            for ek in eff:
                if ek == "toxicity":
                    eff[ek] += float(p.get(ek, 0.0)) * c
                else:
                    eff[ek] += float(p.get(ek, 0.0)) * sat
        for k in to_remove:
            self.substances.pop(k, None)
        self.last_pharma_effects = {k: round(v, 3) for k, v in eff.items()}
        return eff

    def step_physiology(self, dt_real: float, aging_speed: float, rates: dict | None = None, diet_id: str = "balanced", metabolism: DrosophilaMetabolismFBA | None = None):
        """Advance cellular aging, organs, metabolism, immunity, PK/PD, and check REAL DEATH."""
        if not self.alive:
            self.wing_hz = 0.0
            self.behavior = "dead"
            self.roll = math.pi  # lies on back!
            self.pitch = 0.0
            self.vx = self.vy = self.vz = 0.0
            self.proboscis_ext = 0.0
            self.summary_fw_spikes = 0
            self.summary_ctx_spikes = 0
            self.brain_rates = {k: 0.0 for k in ("dn_forward", "dn_left", "dn_right", "mn9_proboscis", "groom_dn", "region_descending", "region_motor", "sugar_grn", "water_grn")}
            self.motor_out = {
                "dn_forward": 0.0, "dn_left": 0.0, "dn_right": 0.0,
                "mn9_proboscis": 0.0, "groom_dn": 0.0, "region_descending": 0.0,
                "synaptic_transmission": False,
            }
            return

        eff = self._step_pharmacology(dt_real)
        met = self.genetics["metabolism_rate"] * (1.0 + max(-0.5, eff["metabolism"]))
        is_flying = self.behavior in ("flying", "foraging", "hovering_near_user", "courting")

        # 1. Biological Age & Observable Drosophila Metamorphosis (egg -> L1 -> L2 -> L3 -> pupa -> adult)
        prev_dev_code = self.dev_stage_info()[0]
        if self.age_days < 9.0:
            # Watchable developmental pace at 1x speed (~90-120s per stage so Rodion can observe each stage)
            spd_m = min(8.0, max(1.0, math.sqrt(max(1.0, aging_speed))))
            if self.age_days < 1.0:
                dt_days = dt_real * (1.0 / 90.0) * spd_m
            elif self.age_days < 2.0:
                dt_days = dt_real * (1.0 / 90.0) * spd_m
            elif self.age_days < 3.3:
                dt_days = dt_real * (1.3 / 100.0) * spd_m
            elif self.age_days < 5.0:
                dt_days = dt_real * (1.7 / 120.0) * spd_m
            else:
                dt_days = dt_real * (4.0 / 120.0) * spd_m
        else:
            dt_days = (dt_real * max(1.0, aging_speed)) / 86400.0
        self.age_days += dt_days
        self.life_stage = self._calc_life_stage()
        new_dev_code = self.dev_stage_info()[0]
        if new_dev_code != prev_dev_code:
            self._last_stage_transition = (prev_dev_code, new_dev_code)
            self.sync_stage_name()
            if new_dev_code == "adult":
                self.z = 0.0
                self.behavior = "walking"
                self.organs["hemolymph_trehalose"] = max(self.organs["hemolymph_trehalose"], 0.72)
                self.organs["fat_body"] = max(self.organs["fat_body"], 0.65)
                self.organs["hydration"] = max(self.organs["hydration"], 0.78)

        # 1b. Real Coupled Scientific Aging ODE (DILPs -> InR/PI3K -> pAkt -> pTSC2 -> mTORC1/pS6K vs AMPK/FOXO/Autophagy)
        rapa_c = self.substances.get("rapamycin", {}).get("concentration", 0.0)
        resv_c = self.substances.get("resveratrol", {}).get("concentration", 0.0)
        metf_c = self.substances.get("metformin", {}).get("concentration", 0.0)
        para_c = self.substances.get("paraquat", {}).get("concentration", 0.0)
        eth_c = self.substances.get("ethanol", {}).get("concentration", 0.0)
        self.ode_summary = step_aging_ode(
            self.pathway, dt_days, diet_id,
            gut_fill=self.organs["gut_fill"],
            trehalose=self.organs["hemolymph_trehalose"],
            atp_level=self.organs["tracheal_atp"],
            rapamycin_conc=rapa_c, resveratrol_conc=resv_c, metformin_conc=metf_c,
        )
        # Aging multiplier genuinely driven by mTORC1/pS6K vs FOXO/Autophagy ODE + pharmacology!
        aging_mult = clamp(self.ode_summary["aging_rate_mult"] * max(0.30, 1.0 - 0.55 * eff["aging_slow"]), 0.22, 2.2)

        # 1c. Real iDrosophila1 Genome-Scale FBA (scipy HiGHS LP) throttled to 2 Hz per fly
        now_ts = time.time()
        if metabolism is not None and (now_ts - self._last_fba_ts >= 0.45):
            self._last_fba_ts = now_ts
            diet_cfg = DIET_PRESETS.get(diet_id, DIET_PRESETS["balanced"])
            carb_up = diet_cfg["carb"] * (0.25 + 0.75 * self.organs["hemolymph_trehalose"])
            prot_up = diet_cfg["protein"] * (0.25 + 0.75 * self.organs["gut_fill"])
            self.fba = metabolism.solve_fba(
                carb_uptake=carb_up,
                protein_uptake=prot_up,
                mito_health=self.cells["mitochondrial_health"],
                autophagy_drive=self.pathway["autophagy"],
                ros_stress_drug=para_c,
                ethanol_load=eth_c,
                rapamycin_load=rapa_c,
                oxygen_pct=getattr(self, "oxygen_pct", 21.0),
            )
            # Couple real FBA ATP output & ROS leak back into fly organs & cells
            atp_target = clamp(self.fba["atp_production"] / 58.0, 0.15, 0.99)
            self.organs["tracheal_atp"] = clamp(self.organs["tracheal_atp"] + 0.18 * (atp_target - self.organs["tracheal_atp"]))

        # 2. Cellular Aging (ROS, DNA damage, Mitochondria, Telomeres, Synaptic Integrity)
        c = self.cells
        o = self.organs
        h = self.hormones

        ros_prod = (0.0028 * met + (0.0018 if is_flying else 0.0005)) * dt_days * 16.0
        ros_prod += max(0.0, eff["aging_ros"]) * 0.022 * dt_real
        ros_clear = (0.012 + max(0.0, -eff["aging_ros"]) * 0.06) * dt_real
        c["ros"] = clamp(c["ros"] + ros_prod - ros_clear, 0.02, 1.0)

        # DNA damage & telomere erosion scale with biological age + ROS
        lifespan_base = 58.0 * self.genetics["lifespan_factor"]
        age_frac = self.age_days / lifespan_base
        c["dna_damage"] = clamp(c["dna_damage"] + (dt_days / lifespan_base * 0.75 * aging_mult) + c["ros"] * 0.003 * dt_real * (1.0 + age_frac), 0.0, 1.0)
        c["telomere_integrity"] = clamp(c["telomere_integrity"] - (dt_days / lifespan_base * 0.92 * aging_mult) - c["ros"] * 0.0015 * dt_real, 0.0, 1.0)

        mito_loss = (dt_days / lifespan_base * 0.96 * aging_mult) + (c["ros"] * 0.008 + c["dna_damage"] * 0.004 + o["toxicity"] * 0.012) * dt_real
        mito_repair = (eff["mito_repair"] * 0.025 + max(0.0, self.ode_summary["repair_boost"] - 0.50) * 0.012) * dt_real
        c["mitochondrial_health"] = clamp(c["mitochondrial_health"] - mito_loss + mito_repair, 0.0, 1.0)

        c["synaptic_integrity"] = clamp(
            0.45 * c["mitochondrial_health"] + 0.35 * c["telomere_integrity"] + 0.20 * (1.0 - c["dna_damage"]),
            0.0, 1.0
        )

        # 3. Organs & Metabolism
        # Gut digests food into hemolymph trehalose & fat body
        if o["gut_fill"] > 0.01:
            dig = min(o["gut_fill"], 0.045 * dt_real)
            o["gut_fill"] = clamp(o["gut_fill"] - dig)
            o["hemolymph_trehalose"] = clamp(o["hemolymph_trehalose"] + dig * 0.95)
            o["fat_body"] = clamp(o["fat_body"] + dig * 0.45)
            o["gut_waste"] = clamp(o.get("gut_waste", 0.0) + dig * 0.65 + o["toxicity"] * 0.015 * dt_real, 0.0, 1.0)

        # Stage-appropriate metabolic burn (egg & pupa burn very little; larva builds fat_body)
        if self.life_stage == "egg":
            burn_base = 0.00015 * dt_real
            hyd_burn = 0.00008 * dt_real
        elif self.life_stage == "pupa":
            burn_base = 0.00045 * dt_real
            hyd_burn = 0.00015 * dt_real
        elif self.life_stage == "larva":
            burn_base = 0.0012 * met * dt_real
            hyd_burn = 0.0004 * dt_real
        else:
            burn_base = (0.0018 if is_flying else 0.00045) * met * dt_real
            hyd_burn = (0.00065 if is_flying else 0.00022) * dt_real
        o["hemolymph_trehalose"] = clamp(o["hemolymph_trehalose"] - burn_base)
        if o["hemolymph_trehalose"] < 0.38 and o["fat_body"] > 0.01:
            mob = min(o["fat_body"], 0.018 * dt_real)
            o["fat_body"] = clamp(o["fat_body"] - mob)
            o["hemolymph_trehalose"] = clamp(o["hemolymph_trehalose"] + mob * 1.1)

        o["hydration"] = clamp(o["hydration"] - hyd_burn)

        # Tracheal ATP muscle fuel depends on mitochondria & trehalose
        atp_target = clamp(c["mitochondrial_health"] * (0.4 + 0.6 * o["hemolymph_trehalose"]) - eff["atp_drain"] * 0.45, 0.0, 1.0)
        o2_pct = float(getattr(self, "oxygen_pct", 21.0))
        if o2_pct < 21.0:
            # Hypoxia lowers the tracheal ATP ceiling (severe below 8%)
            o2_ratio = max(0.0, o2_pct / 21.0)
            atp_target = atp_target * (0.25 + 0.75 * o2_ratio) if o2_pct >= 8.0 else atp_target * max(0.04, 0.54 * (o2_pct / 8.0))
        o["tracheal_atp"] = clamp(o["tracheal_atp"] + (atp_target - o["tracheal_atp"]) * min(1.0, 0.35 * dt_real) - (0.015 * eff["atp_drain"] * dt_real), 0.0, 1.0)
        if o2_pct > 35.0:
            # Hyperoxia increases mitochondrial ROS leak and accelerates oxidative aging
            c["ros"] = clamp(c["ros"] + (o2_pct - 35.0) / 65.0 * 0.25 * dt_real, 0.0, 1.0)
        if o2_pct < 3.0 and self.alive and self.life_stage != "egg":
            self.hypoxia_exposure = getattr(self, "hypoxia_exposure", 0.0) + dt_real
        else:
            self.hypoxia_exposure = max(0.0, getattr(self, "hypoxia_exposure", 0.0) - 0.5 * dt_real)

        # Malpighian tubules (renal/detox) degrade with age & high toxicity
        tub_loss = (dt_days / lifespan_base * 0.65 * aging_mult) + max(0.0, eff["toxicity"]) * 0.006 * dt_real
        o["malpighian_tubules"] = clamp(o["malpighian_tubules"] - tub_loss, 0.05, 1.0)

        # Toxicity accumulation & renal clearance
        tox_in = max(0.0, eff["toxicity"]) * 0.036 * dt_real / self.genetics["toxin_resistance"]
        tox_out = (0.012 * o["malpighian_tubules"] + max(0.0, -eff["toxicity"]) * 0.04) * dt_real
        o["toxicity"] = clamp(o["toxicity"] + tox_in - tox_out, 0.0, 1.05)

        # Innate immunity (Toll/Imd) vs bacterial infection
        if o["infection_load"] > 0.005:
            imm_power = o["innate_immunity"] * c["mitochondrial_health"] * 0.022 * dt_real
            growth = 0.016 * dt_real * (1.0 + 0.5 * age_frac)
            o["infection_load"] = clamp(o["infection_load"] + growth - imm_power, 0.0, 1.05)
            o["innate_immunity"] = clamp(o["innate_immunity"] - 0.004 * dt_real, 0.1, 1.0)
        else:
            o["innate_immunity"] = clamp(o["innate_immunity"] + 0.003 * dt_real * c["mitochondrial_health"], 0.1, 1.0)

        # 4. Hormones updated from organs + neural rates + pharmacology
        if h.get("auto_regulate", True):
            h["circadian_hour"] = (h["circadian_hour"] + dt_real * 0.025) % 24.0
            day_drive = max(0.0, math.sin((h["circadian_hour"] - 6.0) * math.pi / 12.0))
            h["energy"] = clamp(0.55 * o["hemolymph_trehalose"] + 0.45 * o["fat_body"])
            h["insulin"] = clamp(0.8 * h["insulin"] + 0.2 * o["hemolymph_trehalose"])
            h["akh_hunger"] = clamp(1.0 - h["energy"], 0.04, 0.98)
            h["juvenile_hormone"] = clamp(0.75 * (1.0 - 0.6 * age_frac), 0.1, 0.95)
            h["ecdysone"] = 0.92 if self.life_stage == "pupa" else (0.72 if self.life_stage == "larva" else clamp(0.35 + 0.25 * day_drive - 0.15 * age_frac, 0.1, 0.90))

            r = rates or {}
            da_drive = clamp(r.get("nt_dopamine", 0.0) / 35.0, 0.0, 0.9)
            oa_drive = clamp(r.get("nt_octopamine", 0.0) / 40.0, 0.0, 0.9)
            ser_drive = clamp(r.get("nt_serotonin", 0.0) / 35.0, 0.0, 0.9)

            target_oa = clamp(0.28 + 0.35 * day_drive + 0.22 * h["akh_hunger"] + 0.20 * oa_drive + eff["octopamine_boost"] * 0.5 - 0.25 * h["sleep_pressure"], 0.08, 0.98)
            target_da = clamp(self.genetics["dopamine_baseline"] + 0.32 * da_drive + eff["dopamine"] * 0.55 + (0.25 if self.behavior in ("feeding", "mating") else 0.0), 0.08, 0.99)
            target_ser = clamp(0.24 + 0.36 * h["insulin"] + 0.22 * ser_drive + eff["sedation"] * 0.3 - 0.15 * h["akh_hunger"], 0.08, 0.98)

            h["octopamine"] = clamp(h["octopamine"] + (target_oa - h["octopamine"]) * 0.15, 0.05, 0.99)
            h["dopamine"] = clamp(h["dopamine"] + (target_da - h["dopamine"]) * 0.16, 0.05, 0.99)
            h["serotonin"] = clamp(h["serotonin"] + (target_ser - h["serotonin"]) * 0.12, 0.05, 0.99)
            sp_delta = (0.0022 if is_flying else -0.0045) * dt_real - eff["sleep_block"] * 0.05 * dt_real + max(0.0, eff["sedation"]) * 0.04 * dt_real
            h["sleep_pressure"] = clamp(h["sleep_pressure"] + sp_delta, 0.02, 0.95)
            h["libido"] = clamp(0.65 * h["juvenile_hormone"] * o["tracheal_atp"] * (1.0 - 0.5 * o["toxicity"]), 0.05, 0.98)

        # 5. CHECK REAL BIOLOGICAL DEATH CONDITIONS!
        cause = ""
        if c["mitochondrial_health"] <= 0.005 or c["telomere_integrity"] <= 0.005:
            cause = "Старость (отказ митохондрий и клеточная сенесценция)"
        elif o["toxicity"] >= 1.0:
            cause = "Передозировка / острый токсический шок"
        elif o["infection_load"] >= 1.0:
            cause = "Сепсис / бактериальная инфекция"
        elif o["fat_body"] <= 0.005 and o["hemolymph_trehalose"] <= 0.005:
            cause = "Истощение / голод"
        elif o["hydration"] <= 0.005:
            cause = "Обезвоживание"
        elif o["tracheal_atp"] <= 0.005:
            cause = "Метаболический коллапс (истощение АТФ)"
        elif float(getattr(self, "oxygen_pct", 21.0)) < 3.0 and getattr(self, "hypoxia_exposure", 0.0) > 45.0:
            cause = "Гипоксическая кома / кислородное голодание (O2 < 3%)"

        if cause:
            self.alive = False
            self.cause_of_death = cause
            self.death_age_days = round(self.age_days, 2)
            self.behavior = "dead"
            self.wing_hz = 0.0
            self.proboscis_ext = 0.0
            self.summary_fw_spikes = 0
            self.summary_ctx_spikes = 0
            self.brain_rates = {k: 0.0 for k in ("dn_forward", "dn_left", "dn_right", "mn9_proboscis", "groom_dn", "region_descending", "region_motor", "sugar_grn", "water_grn")}
            self.motor_out = {
                "dn_forward": 0.0, "dn_left": 0.0, "dn_right": 0.0,
                "mn9_proboscis": 0.0, "groom_dn": 0.0, "region_descending": 0.0,
                "synaptic_transmission": False,
            }
            self.repro["mating_state"] = "idle"
            self.repro["mate_id"] = ""

    def to_dict(self, include_trail: bool = False) -> dict:
        d = {
            "id": self.id,
            "name": self.name,
            "mode": self.mode,
            "brain_tier": self.brain_tier,
            "n_neurons": TIER_NEURONS.get(self.brain_tier, 1003639),
            "neuron_badge": TIER_BADGE.get(self.brain_tier, "1 003 639"),
            "tier_label": TIER_RU.get(self.brain_tier, ""),
            "llm": {
                "goal": self.llm_goal,
                "thought": sanitize_text(self.llm_thought),
                "plan": sanitize_text(self.llm_plan),
                "provider": self.llm_provider,
                "updated": self.llm_updated,
                "calls": self.llm_calls,
                "feed": list(self.llm_feed),
            },
            "sex": self.sex,
            "generation": self.generation,
            "parents": self.parents,
            "genetics": self.genetics,
            "alive": self.alive,
            "life_stage": self.life_stage,
            "dev_stage": self.dev_stage_info()[0],
            "dev_stage_ru": self.dev_stage_info()[1],
            "dev_progress": round(self.dev_stage_info()[2], 3),
            "motor_out": dict(getattr(self, "motor_out", {})),
            "age_days": round(self.age_days, 2),
            "cause_of_death": self.cause_of_death,
            "death_age_days": self.death_age_days,
            "x": round(self.x, 4), "y": round(self.y, 4), "z": round(self.z, 4),
            "vx": round(self.vx, 4), "vy": round(self.vy, 4), "vz": round(self.vz, 4),
            "yaw": round(self.yaw, 4), "pitch": round(self.pitch, 4), "roll": round(self.roll, 4),
            "wing_hz": round(self.wing_hz, 1),
            "proboscis_ext": round(self.proboscis_ext, 3),
            "leg_phase": round(self.leg_phase, 3),
            "courtship_wing_ext": round(self.courtship_wing_ext, 3),
            "behavior": self.behavior,
            "brain_burst": bool(time.time() < float(getattr(self, "_brain_burst_until", 0.0))),
            "role": getattr(self, "role", ""),
            "danger_memory": bool(getattr(self, "danger_memory", False)),
            "cue_assoc": round(float(getattr(self, "_cue_assoc", 0.0)), 3),
            "maze_knows": bool(getattr(self, "_maze_knows", False)),
            "cells": {k: round(v, 3) for k, v in self.cells.items()},
            "organs": {k: round(v, 3) for k, v in self.organs.items()},
            "hormones": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.hormones.items()},
            "repro": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.repro.items()},
            "substances": [
                {"key": s["key"], "label": s["label"], "concentration": round(s["concentration"], 3)}
                for s in self.substances.values()
            ],
            "pharma_effects": self.last_pharma_effects,
            "pathway": {k: round(v, 3) for k, v in self.pathway.items()},
            "ode_summary": dict(self.ode_summary),
            "fba": dict(self.fba),
            "ai": {
                "enabled": self.ai_enabled,
                "intention": self.ai_intention,
                "strength": round(self.ai_strength, 2),
                "waypoint": self.ai_waypoint,
                "cortex_boost": self.ai_cortex_boost,
                "thought": sanitize_text(self.ai_thought),
                "backend": self.ai_backend,
                "chat": list(self.chat_history),
            },
        }
        if include_trail:
            d["trail"] = list(self.trail)
        return d


# Glass chamber geometry measured from static/index.html:
# the visible glass rim (petriRim TorusGeometry radius 1.16, tube 0.012 scene units) has inner edge
# 1.148 scene units. Scene units are world units * 2, so the inner glass radius is 0.574.
# A fly spans up to 0.123 world units from its centre to the farthest wing, leg or head tip,
# so the centre of a fly is clamped to 0.574 - 0.130 = 0.444.
GLASS_INNER_RADIUS = 0.574
FLY_CLEARANCE_MARGIN = 0.130
FLY_CENTER_LIMIT = GLASS_INNER_RADIUS - FLY_CLEARANCE_MARGIN
MAZE_FLY_MARGIN = 0.068  # full body + leg clearance from interior glass divider panels


class MultiFlyWorld:
    """Shared 3D room managing multiple biological & sentient Drosophila specimens, courtship, mating & offspring."""

    def __init__(self, brain: FlyMindBrain):
        self.brain = brain
        self.lock = threading.Lock()
        self.room = {"w": 1.0, "d": 1.0, "h": 0.56, "radius": 0.56}
        self.light = {"x": 0.82, "y": 0.52, "z": 0.44, "intensity": 0.88}
        self.perch = {
            "x": 0.25, "y": 0.68, "z": 0.16,
            "radius": 0.13, "thickness": 0.016, "pedestal_radius": 0.022,
        }
        self.user_pos = {"x": 0.50, "y": 0.14, "z": 0.28}
        self.food = {"x": 0.62, "y": 0.38, "z": 0.015, "amount": 1.0, "type": "sugar"}
        self.water = {"x": 0.34, "y": 0.34, "z": 0.015, "amount": 1.0}
        self.auto_supply = True
        self.auto_clean = True
        self.frass = []
        self._frass_seq = 0
        self.total_cleaned = 0
        self.death_log = []  # full autopsy / lifespan records (kept even after corpse auto-cleanup)
        self._death_real_ts = {}  # specimen id -> real wall-clock time of death

        self.aging_speed = 1.0  # 1x, 100x, 10000x, 100000x
        self.diet_id = "balanced"  # Nutritional Geometric Framework P:C preset
        self.oxygen_pct = 21.0  # chamber O2 %, normal air 21%, range 0..100
        self.metabolism = DrosophilaMetabolismFBA()
        self.stimuli = {}
        self.event_log = deque(maxlen=50)
        self.started_at = time.time()
        self.last_tick_ts = time.time()
        self._next_num = 3

        # Swarm Intelligence (collective Boids + pheromone/foraging broadcast + shared STDP sync)
        self.swarm_enabled = False
        self.swarm_state = {
            "enabled": False,
            "coherence": 0.0,
            "goal": "Выключен",
            "goal_key": "off",
            "broadcasts": 0,
            "memory_syncs": 0,
            "active_members": 0,
            "links": [],
        }
        self._last_swarm_broadcast_ts = 0.0
        self._init_trials()

        # Default TWO specimens: BOTH Female #1 and Male #2 are Sentient 1M (1 003 639 neurons each!)
        f1 = FlySpecimen("fly_1", "Самка #1 (Разумная 1M)", mode="sentient", sex="female", pos=(0.21, 0.66, 0.16))
        f2 = FlySpecimen("fly_2", "Самец #2 (Разумная 1M)", mode="sentient", sex="male", pos=(0.29, 0.70, 0.16))
        self.specimens: dict[str, FlySpecimen] = {"fly_1": f1, "fly_2": f2}
        self.active_id = "fly_1"  # Start focused on Sentient Female #1 (1 003 639 neurons)

        self._log("Запущен Antlune FlyMind 3D: в комнате Самка #1 (Разумная 1M) и Самец #2 (Разумная 1M).")

    def _log(self, msg: str):
        self.event_log.append({
            "ts": round(time.time(), 2),
            "time": time.strftime("%H:%M:%S"),
            "text": sanitize_text(msg),
        })

    def set_oxygen(self, oxygen_pct: float) -> float:
        with self.lock:
            try:
                v = float(oxygen_pct)
            except (TypeError, ValueError):
                v = 21.0
            self.oxygen_pct = max(0.0, min(100.0, v))
            for sp in self.specimens.values():
                sp._last_fba_ts = 0.0
            self._log(f"Кислород в камере: O2 {self.oxygen_pct:.1f}%.")
            return self.oxygen_pct

    def set_diet(self, diet_id: str) -> dict:
        with self.lock:
            if diet_id not in DIET_PRESETS:
                diet_id = "balanced"
            self.diet_id = diet_id
            d = DIET_PRESETS[diet_id]
            self.food["type"] = diet_id
            # Force immediate FBA re-solve on next tick for all flies
            for sp in self.specimens.values():
                sp._last_fba_ts = 0.0
            self._log(f"Смена диеты (P:C): {d['label']} ({d['pc_ratio']}).")
            return d

    def get_active(self) -> FlySpecimen:
        if self.active_id not in self.specimens:
            self.active_id = next(iter(self.specimens))
        return self.specimens[self.active_id]

    def select_specimen(self, spec_id: str) -> bool:
        with self.lock:
            if spec_id in self.specimens:
                self.active_id = spec_id
                return True
            return False

    def _sync_mega_allocation(self):
        wants = any(getattr(sp, "brain_tier", "") == "mega_5m" for sp in self.specimens.values())
        if wants:
            if self.brain.ensure_mega():
                self._log("Мега-спайк 5M: выделена разреженная STDP-кора на 5 000 000 нейронов (ленивая аллокация).")
        else:
            if self.brain.release_mega():
                self._log("Мега-спайк 5M: ни одна особь не использует 5M, память коры освобождена (gc.collect).")

    def set_brain_tier(self, spec_id: str | None, tier: str) -> FlySpecimen | None:
        with self.lock:
            sp = self.specimens.get(spec_id or self.active_id)
            if sp is None:
                return None
            if tier not in BRAIN_TIERS:
                tier = tier_from_mode(str(tier))
            sp.brain_tier = tier
            sp.mode = "biology" if tier == "bio_138k" else "sentient"
            sp.ai_enabled = tier != "bio_138k"
            base = strip_tier_suffix(sp.name)
            sp.name = f"{base} {TIER_SUFFIX[tier]}".strip()
            if tier == "bio_138k":
                sp.ai_intention = ""
                sp.ai_waypoint = None
                sp.ai_strength = 0.0
                sp.ai_thought = "Чистая биологическая Drosophila: 138 639 нейронов FlyWire v783, рефлексы и инстинкты."
                sp.ai_backend = "off"
            elif tier == "sentient_1m":
                sp.ai_thought = "Кора 865K STDP подключена: активны 1 003 639 нейронов."
                sp.ai_backend = "ready"
            elif tier == "mega_5m":
                sp.ai_thought = "Мега-спайк кора 5 000 000 нейронов подключена: всего 5 138 639 нейронов."
                sp.ai_backend = "mega-stdp"
            else:
                sp.ai_strength = max(sp.ai_strength, 0.8)
                sp.ai_thought = "Гибридный Сверхразум: FlyWire + STDP кора снизу, живая LLM-кора сверху. Жду первую мысль LLM."
                sp.ai_backend = "llm-pending"
                sp.llm_provider = ""
            if tier != "hybrid_llm":
                sp.llm_goal = ""
            self._sync_mega_allocation()
            self._log(f"Архитектура мозга {sp.name}: {TIER_RU[tier]} ({TIER_BADGE[tier]} нейронов).")
            return sp

    def toggle_sentient(self, spec_id: str | None = None, sentient: bool | None = None) -> FlySpecimen | None:
        sp = self.specimens.get(spec_id or self.active_id)
        if sp is None:
            return None
        if sentient is None:
            target = sp.brain_tier == "bio_138k"
        else:
            target = bool(sentient)
        return self.set_brain_tier(sp.id, "sentient_1m" if target else "bio_138k")

    def set_swarm(self, enabled: bool) -> dict:
        with self.lock:
            self.swarm_enabled = bool(enabled)
            self.swarm_state["enabled"] = self.swarm_enabled
            if not self.swarm_enabled:
                self.swarm_state["coherence"] = 0.0
                self.swarm_state["goal"] = "Выключен"
                self.swarm_state["goal_key"] = "off"
                self.swarm_state["links"] = []
                self.swarm_state["active_members"] = 0
                self._log("Роевой интеллект выключен: особи действуют автономно.")
            else:
                self._log("Роевой интеллект включён: активна координация Boids, феромоны и обмен памятью STDP.")
            return dict(self.swarm_state)

    def spawn_swarm(self, target_count: int = 6) -> dict:
        with self.lock:
            target_count = max(3, min(MAX_SPECIMENS, int(target_count)))
            alive_adults = [s for s in self.specimens.values() if s.alive and s.life_stage == "adult"]
            # Upgrade existing alive adults to sentient 1M so the whole swarm has rich cortex
            for sp in alive_adults:
                if sp.mode != "sentient":
                    self.toggle_sentient(sp.id, True)
            idx = 0
            while len(self.specimens) < target_count:
                sex = "female" if (idx % 2 == 0) else "male"
                idx += 1
                num = self._next_num
                self._next_num += 1
                sid = f"fly_{num}"
                sex_ru = "Самец" if sex == "male" else "Самка"
                nm = f"{sex_ru} #{num} (Разумная 1M)"
                ang = (num * 1.15) % (2.0 * math.pi)
                pos = (
                    clamp(0.50 + 0.16 * math.cos(ang), 0.14, 0.86),
                    clamp(0.50 + 0.16 * math.sin(ang), 0.14, 0.86),
                    clamp(0.28 + 0.06 * math.sin(ang * 2.0), 0.18, 0.42),
                )
                sp = FlySpecimen(sid, nm, mode="sentient", sex=sex, pos=pos, start_stage="adult")
                sp.vx = -0.14 * math.sin(ang)
                sp.vy = 0.14 * math.cos(ang)
                sp.vz = 0.02
                self.specimens[sid] = sp
            self.swarm_enabled = True
            self.swarm_state["enabled"] = True
            self._log(f"Запущен эксперимент роевого интеллекта: {len(self.specimens)} разумных особей (самки и самцы, 1M нейронов).")
            return dict(self.swarm_state)

    def create_specimen(self, mode: str = "biology", sex: str = "female", name: str = "", start_stage: str = "adult") -> FlySpecimen | None:
        with self.lock:
            if len(self.specimens) >= MAX_SPECIMENS:
                return None
            num = self._next_num
            self._next_num += 1
            sid = f"fly_{num}"
            sex_ru = "Самец" if sex == "male" else "Самка"
            mode_ru = "Разумная 1M" if mode == "sentient" else "Биология"
            stage_tag = "Яйцо" if start_stage == "egg" else sex_ru
            nm = sanitize_text(name) if name else f"{stage_tag} #{num} ({mode_ru})"
            pos = (clamp(self.food["x"] + random.uniform(-0.09, 0.09), 0.14, 0.86),
                   clamp(self.food["y"] + random.uniform(-0.09, 0.09), 0.14, 0.86), 0.02) if start_stage == "egg" else None
            sp = FlySpecimen(sid, nm, mode=mode, sex=sex, pos=pos, start_stage=start_stage)
            self.specimens[sid] = sp
            self.active_id = sid
            self._log(f"Создана новая особь: {nm}.")
            return sp

    def clone_specimen(self, src_id: str | None = None, fresh: bool = False, sex: str | None = None) -> FlySpecimen | None:
        with self.lock:
            if len(self.specimens) >= MAX_SPECIMENS:
                return None
            src = self.specimens.get(src_id or self.active_id) or self.get_active()
            num = self._next_num
            self._next_num += 1
            sid = f"fly_{num}"
            new_sex = sex if sex in ("male", "female") else src.sex
            nm = f"Дубликат #{num} ({src.name[:16]})"
            sp = FlySpecimen(
                sid, nm, mode=src.mode, sex=new_sex,
                generation=src.generation, parents=[src.name],
                genetics=copy.deepcopy(src.genetics),
                pos=(clamp(src.x + random.uniform(-0.12, 0.12), 0.12, 0.88),
                     clamp(src.y + random.uniform(-0.12, 0.12), 0.12, 0.88),
                     clamp(src.z + 0.04, 0.12, 0.45)),
            )
            if not fresh and src.alive:
                sp.age_days = src.age_days
                sp.cells = copy.deepcopy(src.cells)
                sp.organs = copy.deepcopy(src.organs)
                sp.hormones = copy.deepcopy(src.hormones)
            else:
                sp.age_days = 1.0
            sp.brain_tier = src.brain_tier
            sp.mode = src.mode
            sp.ai_enabled = src.ai_enabled
            self.specimens[sid] = sp
            self.active_id = sid
            self._sync_mega_allocation()
            self._log(f"Создан дубликат ({'свежий age=1д' if fresh else 'точная копия'}): {nm}.")
            return sp

    def delete_specimen(self, spec_id: str) -> bool:
        with self.lock:
            if len(self.specimens) <= 1 or spec_id not in self.specimens:
                return False
            nm = self.specimens[spec_id].name
            del self.specimens[spec_id]
            if self.active_id == spec_id:
                self.active_id = next(iter(self.specimens))
            self._sync_mega_allocation()
            self._log(f"Особь удалена: {nm}.")
            return True

    def trigger_courtship(self, male_id: str | None = None, female_id: str | None = None) -> tuple[bool, str]:
        with self.lock:
            males = [s for s in self.specimens.values() if s.alive and s.life_stage == "adult" and s.sex == "male"]
            females = [s for s in self.specimens.values() if s.alive and s.life_stage == "adult" and s.sex == "female"]
            male = self.specimens.get(male_id) if male_id in self.specimens else (males[0] if males else None)
            female = self.specimens.get(female_id) if female_id in self.specimens else (females[0] if females else None)
            if not male or not female or not male.alive or not female.alive:
                return False, "Нужны живой самец и живая самка в комнате."
            # Bring them close in the center of the room and boost P1/pC1 courtship drive!
            female.x, female.y, female.z = 0.50, 0.50, 0.24
            male.x, male.y, male.z = 0.43, 0.47, 0.24
            male.hormones["libido"] = 0.96
            female.hormones["libido"] = 0.95
            female.repro["refractory_timer"] = 0.0
            female.repro["pc1_receptivity"] = 0.95
            male.repro["p1_courtship_drive"] = 0.98
            male.repro["mating_state"] = "courting"
            male.repro["mate_id"] = female.id
            female.repro["mating_state"] = "courting"
            female.repro["mate_id"] = male.id
            self._log(f"Ухаживание запущено: {male.name} поёт брачную песню крылом для {female.name}!")
            return True, f"Пара сведена: {male.name} + {female.name}"

    def feed(self, amount: float = 0.55, food_type: str = "sugar"):
        with self.lock:
            self.food["amount"] = clamp(self.food["amount"] + amount, 0.0, 1.0)
            self.food["type"] = food_type or "sugar"
            self.stimuli["sugar_scent"] = {"intensity": 0.95, "until": time.time() + 14.0}
            for sp in self.specimens.values():
                if sp.alive:
                    sp.hormones["dopamine"] = clamp(sp.hormones["dopamine"] + 0.14)
                    sp.organs["hydration"] = clamp(sp.organs["hydration"] + 0.18)
            self._log("В кормушку добавлен свежий нектар (+дофамин).")

    def refill_water(self, amount: float = 0.65):
        with self.lock:
            self.water["amount"] = clamp(self.water["amount"] + amount, 0.0, 1.0)
            self._log("Поилка пополнена свежей водой.")

    def trigger_stimulus(self, stim_type: str, intensity: float = 0.85, duration_s: float = 10.0):
        with self.lock:
            self.stimuli[stim_type] = {"intensity": clamp(intensity, 0.1, 1.0), "until": time.time() + duration_s}
            if stim_type == "light":
                self.light["intensity"] = clamp(0.5 + 0.5 * intensity, 0.2, 1.0)
                self._log("Световой импульс: зрительные доли FlyWire активированы.")
            elif stim_type == "startle":
                for sp in self.specimens.values():
                    if sp.alive:
                        sp.hormones["octopamine"] = clamp(sp.hormones["octopamine"] + 0.26)
                self._log("Вспышка тревоги: выброс октопамина.")
            elif stim_type == "groom":
                self._log("Стимул груминга: чистка лапок.")

    def _active_stim(self, name: str) -> float:
        entry = self.stimuli.get(name)
        if not entry:
            return 0.0
        if time.time() > entry["until"]:
            self.stimuli.pop(name, None)
            return 0.0
        return float(entry["intensity"])

    def _wall_blocks_line(self, x1: float, y1: float, x2: float, y2: float, z: float) -> bool:
        if not self.trials.get("maze"):
            return False
        for w in self.trials["maze_walls"]:
            if z > w["h"]:
                continue
            ax, ay, bx, by = w["x1"], w["y1"], w["x2"], w["y2"]
            wx, wy = bx - ax, by - ay
            wlen = math.hypot(wx, wy)
            if wlen < 1e-9:
                continue
            wnx, wny = -wy / wlen, wx / wlen
            d1 = (x1 - ax) * wnx + (y1 - ay) * wny
            d2 = (x2 - ax) * wnx + (y2 - ay) * wny
            if d1 * d2 < 0.0:
                frac = abs(d1) / (abs(d1) + abs(d2) + 1e-9)
                ix = x1 + (x2 - x1) * frac
                iy = y1 + (y2 - y1) * frac
                u = ((ix - ax) * wx + (iy - ay) * wy) / (wlen * wlen)
                if 0.0 <= u <= 1.0:
                    return True
        return False

    def _compute_sensory(self, sp: FlySpecimen) -> dict:
        abl = getattr(self, "brain_exp", {}).get("ablate", set())
        fx, fy, fz = self.food["x"], self.food["y"], self.food["z"]
        wx, wy, wz = self.water["x"], self.water["y"], self.water["z"]
        dx_f, dy_f, dz_f = fx - sp.x, fy - sp.y, fz - sp.z
        dist_f = math.sqrt(dx_f * dx_f + dy_f * dy_f + dz_f * dz_f)
        dist_w = math.hypot(wx - sp.x, wy - sp.y)

        # Internal physiological hunger/thirst modulation of sensory gain (biological hysteresis, no scripted rush)
        gut = float(sp.organs.get("gut_fill", 0.5))
        treh = float(sp.organs.get("hemolymph_trehalose", 0.7))
        hyd = float(sp.organs.get("hydration", 0.75))
        hunger_gain = clamp((0.68 - treh) * 1.8 + (0.45 - gut) * 1.4, 0.0, 1.35)
        if gut > 0.62:
            hunger_gain *= 0.08
        thirst_gain = clamp((0.62 - hyd) * 2.2, 0.0, 1.35)

        # Stereo olfactory plume (attenuated by glass divider wall; routes around via open gap odor)
        food_blocked = self._wall_blocks_line(sp.x, sp.y, fx, fy, sp.z)
        if food_blocked and self.trials.get("maze"):
            gap = self.trials["maze_gap"]
            angle_f = math.atan2(gap["y"] - sp.y, gap["x"] - sp.x) - sp.yaw
            wall_atten = 0.55
        else:
            angle_f = math.atan2(dy_f, dx_f) - sp.yaw
            wall_atten = 1.0
        sin_f = math.sin(angle_f)
        food_scent = wall_atten * hunger_gain * (self.food["amount"] * 1.0 + self._active_stim("sugar_scent") * 0.8) / (1.0 + 3.5 * dist_f * dist_f)
        # Water vapor cue when thirsty
        angle_w = math.atan2(wy - sp.y, wx - sp.x) - sp.yaw
        water_scent = thirst_gain * self.water["amount"] / (1.0 + 4.0 * dist_w * dist_w)
        odor_l = clamp(food_scent * (0.55 + 0.65 * max(0.0, sin_f)) + water_scent * max(0.0, math.sin(angle_w)), 0.0, 1.8) * 55.0
        odor_r = clamp(food_scent * (0.55 + 0.65 * max(0.0, -sin_f)) + water_scent * max(0.0, -math.sin(angle_w)), 0.0, 1.8) * 55.0

        # Tarsal gustatory receptor neurons (GRNs) on physical contact with food/water dish
        sugar_hz = 0.0
        if "gng" not in abl and dist_f < 0.095 and sp.z <= fz + 0.025 and self.food["amount"] > 0.02 and hunger_gain > 0.12:
            sugar_hz = 115.0 * clamp(self.food["amount"], 0.25, 1.0) * clamp(hunger_gain, 0.2, 1.2)
        if "gng" not in abl and "sugar" in getattr(self, "brain_exp", {}).get("stim", {}):
            sugar_hz = max(sugar_hz, 125.0)
        water_hz = 0.0
        if "gng" not in abl and dist_w < 0.145 and sp.z <= wz + 0.025 and self.water["amount"] > 0.02 and thirst_gain > 0.15:
            water_hz = 95.0 * clamp(thirst_gain, 0.2, 1.2)

        # Stereo visual projection neurons: light + looming of outer glass rim & interior glass divider walls
        vis_l = 0.0
        vis_r = 0.0
        if "vision" not in abl:
            lx, ly, lz = self.light["x"], self.light["y"], self.light["z"]
            dx_l, dy_l, dz_l = lx - sp.x, ly - sp.y, lz - sp.z
            dist_l = math.sqrt(dx_l * dx_l + dy_l * dy_l + dz_l * dz_l)
            angle_l = math.atan2(dy_l, dx_l) - sp.yaw
            sin_l = math.sin(angle_l)
            light_val = (self.light["intensity"] + 0.65 * self._active_stim("light")) / (1.0 + 1.8 * dist_l * dist_l)
            vis_l = clamp(light_val * (0.55 + 0.55 * max(0.0, sin_l)), 0.0, 1.8) * 44.0
            vis_r = clamp(light_val * (0.55 + 0.55 * max(0.0, -sin_l)), 0.0, 1.8) * 44.0

            # Looming obstacle avoidance (outer cylindrical glass + interior glass divider panels)
            # Left-side looming excites vis_l_loom -> steers away to the right; right-side looming steers left
            loom_l = 0.0
            loom_r = 0.0
            rc = math.hypot(sp.x - 0.5, sp.y - 0.5)
            if rc > FLY_CENTER_LIMIT - 0.12 and rc > 1e-6:
                ang_out = math.atan2(sp.y - 0.5, sp.x - 0.5) - sp.yaw
                if math.cos(ang_out) > -0.2:
                    prox = clamp((rc - (FLY_CENTER_LIMIT - 0.12)) / 0.12, 0.0, 1.0)
                    if math.sin(ang_out) >= 0.0:
                        loom_l += prox * 65.0
                    else:
                        loom_r += prox * 65.0
            if self.trials.get("maze"):
                for w in self.trials["maze_walls"]:
                    if sp.z > w["h"] + 0.02:
                        continue
                    ax, ay, bx, by = w["x1"], w["y1"], w["x2"], w["y2"]
                    wxw, wyw = bx - ax, by - ay
                    l2 = wxw * wxw + wyw * wyw
                    if l2 < 1e-9:
                        continue
                    u = clamp(((sp.x - ax) * wxw + (sp.y - ay) * wyw) / l2, 0.0, 1.0)
                    qx, qy = ax + u * wxw, ay + u * wyw
                    dw = math.hypot(qx - sp.x, qy - sp.y)
                    if dw < 0.16:
                        ang_w = math.atan2(qy - sp.y, qx - sp.x) - sp.yaw
                        if math.cos(ang_w) > -0.2:
                            prox = clamp((0.16 - dw) / 0.10, 0.0, 1.0)
                            if math.sin(ang_w) >= 0.0:
                                loom_l += prox * 75.0
                            else:
                                loom_r += prox * 75.0
            vis_l += loom_l
            vis_r += loom_r

        # Natural social sensory signals (pheromones + same-side visual proximity, NEVER through glass walls!)
        pher_hz = 0.0
        for other in self.specimens.values():
            if other.id == sp.id or not other.alive or other.life_stage != "adult":
                continue
            if self._wall_blocks_line(sp.x, sp.y, other.x, other.y, sp.z):
                continue
            d = math.sqrt((other.x - sp.x)**2 + (other.y - sp.y)**2 + (other.z - sp.z)**2)
            if other.sex != sp.sex or self.swarm_enabled:
                pher_hz = max(pher_hz, 70.0 / (1.0 + 6.5 * d * d))
            # Close personal-space visual looming from same-side neighbor
            if "vision" not in abl and d < 0.15:
                ang_n = math.atan2(other.y - sp.y, other.x - sp.x) - sp.yaw
                if math.cos(ang_n) > 0.0:
                    rep = clamp((0.15 - d) / 0.10, 0.0, 1.0) * 45.0
                    if math.sin(ang_n) >= 0.0:
                        vis_l += rep
                    else:
                        vis_r += rep

        # Swarm social aggregation pheromone (cVA + food patch sharing via sensory channel, never through glass)
        if self.swarm_enabled and (hunger_gain > 0.18 or thirst_gain > 0.20):
            for other in self.specimens.values():
                if other.id == sp.id or not other.alive or other.life_stage != "adult":
                    continue
                if other.behavior in ("feeding", "drinking"):
                    tx_s, ty_s = other.x, other.y
                    if self._wall_blocks_line(sp.x, sp.y, tx_s, ty_s, sp.z) and self.trials.get("maze"):
                        gap = self.trials["maze_gap"]
                        ang_s = math.atan2(gap["y"] - sp.y, gap["x"] - sp.x) - sp.yaw
                        att_s = 0.50
                    else:
                        ang_s = math.atan2(ty_s - sp.y, tx_s - sp.x) - sp.yaw
                        att_s = 0.90
                    s_sin = math.sin(ang_s)
                    boost = att_s * 18.0
                    odor_l = clamp(odor_l + boost * max(0.0, s_sin), 0.0, 110.0)
                    odor_r = clamp(odor_r + boost * max(0.0, -s_sin), 0.0, 110.0)
                    break

        # Mechanosensation (touch / sound / cuticle dust)
        dust = getattr(sp, "_cuticle_dust", 0.0)
        mechano = 16.0 + 95.0 * self._active_stim("startle") + 65.0 * self._active_stim("groom") + 45.0 * dust
        if "groom" in getattr(self, "brain_exp", {}).get("stim", {}):
            mechano = max(mechano, 95.0)
        sp.last_sensory = {
            "sugar_hz": round(sugar_hz, 1), "water_hz": round(water_hz, 1),
            "odor_left_hz": round(odor_l, 1), "odor_right_hz": round(odor_r, 1),
            "visual_left_hz": round(vis_l, 1), "visual_right_hz": round(vis_r, 1),
            "mechano_hz": round(mechano, 1), "pheromone_hz": round(pher_hz, 1),
            "loom_left_hz": round(loom_l if "vision" not in abl else 0.0, 1),
            "loom_right_hz": round(loom_r if "vision" not in abl else 0.0, 1),
        }
        return sp.last_sensory

    def _step_courtship_and_repro(self, dt_real: float):
        """Real Drosophila courtship (P1 wing-song), copulation, gravid period & genetic offspring hatching."""
        new_offspring = []
        living = [s for s in self.specimens.values() if s.alive and s.life_stage == "adult"]
        males = [s for s in living if s.sex == "male"]
        females = [s for s in living if s.sex == "female"]

        for f in females:
            if f.repro["refractory_timer"] > 0:
                f.repro["refractory_timer"] = max(0.0, f.repro["refractory_timer"] - dt_real)
            if f.repro["mating_state"] == "gravid":
                f.repro["gravid_timer"] -= dt_real
                if f.repro["gravid_timer"] <= 0:
                    f.repro["mating_state"] = "idle"
                    f.repro["eggs_laid"] += 1
                    mate = self.specimens.get(f.repro["mate_id"])
                    if len(self.specimens) + len(new_offspring) < MAX_SPECIMENS:
                        new_offspring.append((f, mate))
                    f.repro["mate_id"] = ""

        for m in males:
            m.courtship_wing_ext = max(0.0, m.courtship_wing_ext - 2.0 * dt_real)
            if m.last_pharma_effects.get("sedation", 0.0) > 0.45 or m.organs["tracheal_atp"] < 0.25:
                continue

            if m.repro["mating_state"] == "mating":
                f = self.specimens.get(m.repro["mate_id"])
                if not f or not f.alive:
                    m.repro["mating_state"] = "idle"
                    m.repro["mate_id"] = ""
                    continue
                m.repro["mating_timer"] -= dt_real
                m.hormones["dopamine"] = clamp(m.hormones["dopamine"] + 0.12 * dt_real)
                f.hormones["dopamine"] = clamp(f.hormones["dopamine"] + 0.12 * dt_real)
                # Keep coupled together in 3D space
                m.x = clamp(f.x - 0.04 * math.cos(f.yaw), 0.08, 0.92)
                m.y = clamp(f.y - 0.04 * math.sin(f.yaw), 0.08, 0.92)
                m.z = f.z + 0.008
                m.yaw += math.atan2(math.sin(f.yaw - m.yaw), math.cos(f.yaw - m.yaw))
                m.behavior = "mating"
                f.behavior = "mating"
                m.wing_hz = 0.0
                f.wing_hz = 0.0
                if m.repro["mating_timer"] <= 0:
                    m.repro["mating_state"] = "idle"
                    m.repro["matings_count"] += 1
                    f.repro["mating_state"] = "gravid"
                    f.repro["gravid_timer"] = 10.0  # hatches offspring in ~10s!
                    f.repro["refractory_timer"] = 35.0
                    f.repro["matings_count"] += 1
                    self._log(f"Спаривание завершено! {f.name} оплодотворена (gravid) и скоро выведет потомство.")
                continue

            # Find nearest receptive female
            best_f = None
            best_d = 999.0
            for f in females:
                if f.repro["mating_state"] in ("mating", "gravid") or f.repro["refractory_timer"] > 0:
                    continue
                d = math.sqrt((f.x - m.x)**2 + (f.y - m.y)**2 + (f.z - m.z)**2)
                if d < best_d:
                    best_d = d
                    best_f = f

            if best_f and (best_d < 0.34 or m.repro["mating_state"] == "courting") and m.hormones["libido"] > 0.42:
                m.repro["mating_state"] = "courting"
                m.repro["mate_id"] = best_f.id
                m.repro["p1_courtship_drive"] = clamp(0.65 + 0.35 * m.hormones["libido"])
                m.courtship_wing_ext = 1.0  # Visible 3D one-wing courtship song!
                if best_d < 0.075 and m.z <= 0.035 and best_f.z <= 0.035 and best_f.repro["pc1_receptivity"] > 0.45:
                    m.repro["mating_state"] = "mating"
                    m.repro["mating_timer"] = 9.0
                    best_f.repro["mating_state"] = "mating"
                    best_f.repro["mate_id"] = m.id
                    self._log(f"Спаривание началось: {m.name} + {best_f.name} (выброс дофамина в обоих мозгах)!")
            else:
                if m.repro["mating_state"] == "courting":
                    m.repro["mating_state"] = "idle"
                    m.repro["mate_id"] = ""

        # Hatch offspring with blended genetics + small mutation!
        for mom, dad in new_offspring:
            num = self._next_num
            self._next_num += 1
            sid = f"fly_{num}"
            sex = random.choice(["female", "male"])
            dad_g = dad.genetics if dad else mom.genetics
            gen = max(mom.generation, dad.generation if dad else mom.generation) + 1
            blended = {}
            for gk in ("lifespan_factor", "metabolism_rate", "toxin_resistance", "dopamine_baseline"):
                avg = 0.5 * (mom.genetics[gk] + dad_g[gk])
                mut = random.uniform(-0.06, 0.06)
                blended[gk] = round(clamp(avg + mut, 0.25, 1.45), 3)
            parent_tiers = [mom.brain_tier] + ([dad.brain_tier] if dad else [])
            mode = "biology"
            for pt in ("hybrid_llm", "mega_5m", "sentient_1m"):
                if pt in parent_tiers:
                    mode = pt
                    break
            sex_ru = "Самец" if sex == "male" else "Самка"
            nm = f"{sex_ru} #{num} (F{gen})"
            child = FlySpecimen(
                sid, nm, mode=mode, sex=sex, generation=gen,
                parents=[mom.name, dad.name if dad else "неизвестен"],
                genetics=blended,
                pos=(clamp(self.food["x"] + random.uniform(-0.08, 0.08), 0.16, 0.84),
                     clamp(self.food["y"] + random.uniform(-0.08, 0.08), 0.16, 0.84), 0.0),
                start_stage="egg",
            )
            child.sync_stage_name()
            self.specimens[sid] = child
            self._enforce_maze_walls(child)
            self._log(f"Отложено яйцо поколения F{gen}: {child.name} рядом с кормушкой (родители: {mom.name} + {dad.name if dad else '?'}).")

    def _resolve_solid_collisions(self, sp: FlySpecimen, prev_z: float):
        """Enforce solid chamber walls, floor, ceiling, elevated platform disc/underside/pedestal, and dish rims."""
        px, py, pz = self.perch["x"], self.perch["y"], self.perch["z"]
        pr = self.perch["radius"]
        pt = self.perch["thickness"]
        ped_r = self.perch["pedestal_radius"]
        ch_r = self.room.get("radius", 0.56)
        ch_h = self.room.get("h", 0.56)

        # 1. Floor & ceiling bounds
        if sp.z < 0.0:
            sp.z = 0.0
            if sp.vz < 0.0:
                sp.vz = 0.0
        elif sp.z > ch_h - 0.03:
            sp.z = ch_h - 0.03
            if sp.vz > 0.0:
                sp.vz = 0.0

        # 2. Cylindrical glass chamber walls (centered at 0.5, 0.5)
        cx, cy = sp.x - 0.5, sp.y - 0.5
        rc = math.hypot(cx, cy)
        max_rc = FLY_CENTER_LIMIT
        if rc > max_rc and rc > 1e-6:
            nx, ny = cx / rc, cy / rc
            sp.x = 0.5 + nx * max_rc
            sp.y = 0.5 + ny * max_rc
            vn = sp.vx * nx + sp.vy * ny
            if vn > 0.0:
                sp.vx -= vn * nx
                sp.vy -= vn * ny

        # 3. Elevated perch removed: chamber contains only food and water dishes

        # 4b. Solid interior glass divider panels (only active when maze trial is enabled)
        self._enforce_maze_walls(sp)

        # 5. Water dish: solid rim exclusion so flies/larvae/pupae/eggs never overlap the water pool
        wx, wy, wz = self.water["x"], self.water["y"], self.water["z"]
        stg = getattr(sp, "life_stage", "adult")
        body_r = 0.052 if stg == "adult" else (0.036 if stg == "pupa" else (0.026 if stg == "larva" else 0.015))
        water_excl = 0.074 + body_r
        dxw, dyw = sp.x - wx, sp.y - wy
        dw = math.hypot(dxw, dyw)
        if dw < water_excl and sp.z < wz + 0.035:
            if dw < 1e-5:
                dxw, dyw, dw = 1.0, 0.0, 1.0
            nx, ny = dxw / dw, dyw / dw
            sp.x = wx + nx * (water_excl + 0.002)
            sp.y = wy + ny * (water_excl + 0.002)
            vn = sp.vx * nx + sp.vy * ny
            if vn < 0.0:
                sp.vx -= vn * nx
                sp.vy -= vn * ny

        # 5b. Food dish: larvae and feeding adults rest cleanly on agar surface; pupae stay on dry floor outside food
        fx, fy, fz = self.food["x"], self.food["y"], self.food["z"]
        dxf, dyf = sp.x - fx, sp.y - fy
        df = math.hypot(dxf, dyf)
        if stg == "pupa":
            food_pupa_excl = 0.118
            if df < food_pupa_excl:
                if df < 1e-5:
                    dxf, dyf, df = 1.0, 0.0, 1.0
                sp.x = fx + (dxf / df) * food_pupa_excl
                sp.y = fy + (dyf / df) * food_pupa_excl
        elif df < 0.074 and sp.z < fz:
            sp.z = fz
            if sp.vz < 0.0:
                sp.vz = 0.0

    def _stage_radius(self, s) -> float:
        stg = getattr(s, "life_stage", "adult")
        if stg == "egg":
            return 0.018
        if stg == "larva":
            dev = clamp((float(getattr(s, "age_days", 2.0)) - 1.0) / 4.0, 0.0, 1.0)
            return 0.024 + 0.026 * dev
        if stg == "pupa":
            return 0.052
        return 0.066

    def _pair_min_sep(self, a, b) -> float:
        if a.life_stage == "adult" and b.life_stage == "adult":
            ma = a.repro.get("mating_state")
            mb = b.repro.get("mating_state")
            if ma == "mating" and mb == "mating":
                return 0.042
            if "courting" in (ma, mb) or a.behavior == "courting" or b.behavior == "courting":
                return 0.068
        return self._stage_radius(a) + self._stage_radius(b)

    def _separate_flies(self):
        """Hard pairwise 3D body collision across ALL living stages (eggs, larvae, pupae, adults)
        so no two organisms visibly interpenetrate."""
        living = [s for s in self.specimens.values() if s.alive]
        wall_r = FLY_CENTER_LIMIT
        # 1. Soft physical repulsion for mobile organisms closing in
        for i in range(len(living)):
            for j in range(i + 1, len(living)):
                a, b = living[i], living[j]
                if a.life_stage in ("egg", "pupa") and b.life_stage in ("egg", "pupa"):
                    continue
                ms = self._pair_min_sep(a, b)
                dx, dy, dz = b.x - a.x, b.y - a.y, b.z - a.z
                d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
                if 1e-6 < d3 < 1.35 * ms:
                    if a.life_stage == "adult" and b.life_stage == "adult":
                        if a.repro.get("mating_state") == "mating" and b.repro.get("mating_state") == "mating":
                            continue
                    nx, ny = dx / d3, dy / d3
                    k = (1.35 * ms - d3) / (1.35 * ms)
                    if a.life_stage == "adult":
                        a.vx += (-nx * 0.04 - ny * 0.04) * k
                        a.vy += (-ny * 0.04 + nx * 0.04) * k
                    if b.life_stage == "adult":
                        b.vx += (nx * 0.04 + ny * 0.04) * k
                        b.vy += (ny * 0.04 - nx * 0.04) * k
        # 2. Hard positional projection across all life stages
        for _it in range(8):
            moved = False
            for i in range(len(living)):
                for j in range(i + 1, len(living)):
                    a, b = living[i], living[j]
                    ms = self._pair_min_sep(a, b)
                    dx, dy, dz = b.x - a.x, b.y - a.y, (b.z - a.z) * 0.85
                    d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if d3 >= ms:
                        continue
                    if a.life_stage == "adult" and b.life_stage == "adult":
                        if a.repro.get("mating_state") == "mating" and b.repro.get("mating_state") == "mating" and d3 >= 0.042:
                            continue
                    moved = True
                    dxy = math.hypot(dx, dy)
                    if dxy < 1e-5:
                        ang = (i * 1.7 + j * 2.3) % (2.0 * math.pi)
                        nx, ny = math.cos(ang), math.sin(ang)
                        dxy = 0.0
                    else:
                        nx, ny = dx / dxy, dy / dxy
                    need_xy = math.sqrt(max(0.0, ms * ms - dz * dz))
                    total_push = (need_xy - dxy) + 0.001
                    a_stat = a.life_stage in ("egg", "pupa")
                    b_stat = b.life_stage in ("egg", "pupa")
                    if a_stat and not b_stat:
                        wa, wb = 0.0, 1.0
                    elif b_stat and not a_stat:
                        wa, wb = 1.0, 0.0
                    else:
                        wa, wb = 0.5, 0.5
                    a.x -= nx * total_push * wa; a.y -= ny * total_push * wa
                    b.x += nx * total_push * wb; b.y += ny * total_push * wb
                    for s in (a, b):
                        rc = math.hypot(s.x - 0.5, s.y - 0.5)
                        if rc > wall_r and rc > 1e-6:
                            s.x = 0.5 + (s.x - 0.5) / rc * wall_r
                            s.y = 0.5 + (s.y - 0.5) / rc * wall_r
                        self._resolve_solid_collisions(s, s.z)
            if not moved:
                break

    def _step_excretion(self, dt_real: float):
        now = time.time()
        # Real Drosophila excretion (Malpighian tubules -> hindgut -> microscopic amber frass droplet)
        for sp in self.specimens.values():
            if not sp.alive:
                continue
            o = sp.organs
            diet_ex = {
                "reproduction": {"rate": 1.55, "thr": 0.38, "color": "#4a2a12", "size": (0.0090, 0.0135)},
                "balanced":     {"rate": 1.00, "thr": 0.45, "color": "#b8863f", "size": (0.0060, 0.0100)},
                "longevity":     {"rate": 0.62, "thr": 0.55, "color": "#dcc28c", "size": (0.0045, 0.0075)},
                "restriction":   {"rate": 0.22, "thr": 0.72, "color": "#e6d6ae", "size": (0.0032, 0.0055)},
            }.get(self.diet_id, {"rate": 1.00, "thr": 0.45, "color": "#b8863f", "size": (0.0060, 0.0100)})
            o["gut_waste"] = clamp(o.get("gut_waste", 0.0) + 0.008 * diet_ex["rate"] * dt_real, 0.0, 1.0)
            if o["gut_waste"] >= diet_ex["thr"] and sp.behavior in ("resting", "grooming", "feeding", "drinking"):
                o["gut_waste"] = 0.0
                o["excretion_count"] = int(o.get("excretion_count", 0)) + 1
                self._frass_seq += 1
                fx = clamp(sp.x - 0.024 * math.cos(sp.yaw), 0.08, 0.92)
                fy = clamp(sp.y - 0.024 * math.sin(sp.yaw), 0.08, 0.92)
                fz = sp.z
                self.frass.append({
                    "id": self._frass_seq,
                    "x": round(fx, 4),
                    "y": round(fy, 4),
                    "z": round(fz, 4),
                    "created_at": now,
                    "size": round(random.uniform(*diet_ex["size"]), 4),
                    "opacity": 0.92,
                    "color": diet_ex["color"],
                    "diet_id": self.diet_id,
                })
                if len(self.frass) > 12:
                    self.frass.pop(0)
                    self.total_cleaned += 1

        # Automatic chamber self-cleaning: fade out & remove droplets after ~15-22s or immediately when > 6
        if self.auto_clean and self.frass:
            while len(self.frass) > 6:
                self.frass.pop(0)
                self.total_cleaned += 1
            kept = []
            for d in self.frass:
                age = now - d["created_at"]
                if age >= 22.0:
                    self.total_cleaned += 1
                    continue
                if age > 15.0:
                    d["opacity"] = round(max(0.05, 0.92 * (1.0 - (age - 15.0) / 7.0)), 2)
                kept.append(d)
            self.frass = kept

    def _step_swarm(self, dt_real: float):
        if not self.swarm_enabled:
            self.swarm_state["enabled"] = False
            self.swarm_state["links"] = []
            self.swarm_state["coherence"] = 0.0
            self.swarm_state["goal"] = "Выключен"
            self.swarm_state["goal_key"] = "off"
            self.swarm_state["active_members"] = 0
            return

        members = [s for s in self.specimens.values() if s.alive and s.life_stage == "adult"]
        self.swarm_state["enabled"] = True
        self.swarm_state["active_members"] = len(members)
        if len(members) < 2:
            self.swarm_state["coherence"] = 0.0
            self.swarm_state["goal"] = "Ожидание роя (нужно 2+ особи)"
            self.swarm_state["goal_key"] = "waiting"
            self.swarm_state["links"] = []
            return

        # 1. Determine collective swarm goal from shared sensory/foraging/threat broadcasts
        any_toxic = any(s.organs["toxicity"] > 0.25 for s in members)
        any_hungry = any((s.organs["fat_body"] < 0.72 or s.organs["hemolymph_trehalose"] < 0.68 or s.behavior == "feeding") for s in members) and self.food["amount"] > 0.04
        any_thirsty = any((s.organs["hydration"] < 0.70 or s.behavior == "drinking") for s in members) and self.water["amount"] > 0.04

        if any_toxic:
            g_key, g_ru = "sensory_aversion", "Сенсорный уход от токсина"
        elif any_hungry or self._active_stim("sugar_scent") > 0.2:
            g_key, g_ru = "food_aggregation", "Агрегация у корма"
        elif any_thirsty:
            g_key, g_ru = "water_aggregation", "Агрегация у воды"
        else:
            g_key, g_ru = "emergent_social", "Свободная социальная активность"

        now = time.time()
        if g_key != self.swarm_state.get("goal_key") or (now - self._last_swarm_broadcast_ts > 4.0 and g_key != "emergent_social"):
            self._last_swarm_broadcast_ts = now
            self.swarm_state["broadcasts"] = int(self.swarm_state.get("broadcasts", 0)) + 1
        self.swarm_state["goal_key"] = g_key
        self.swarm_state["goal"] = g_ru

        # 2. Compute velocity alignment coherence & live synaptic/pheromone links
        vx_sum, vy_sum, vz_sum, n_vel = 0.0, 0.0, 0.0, 0
        for s in members:
            spd = math.sqrt(s.vx * s.vx + s.vy * s.vy + s.vz * s.vz)
            if spd > 0.015:
                vx_sum += s.vx / spd
                vy_sum += s.vy / spd
                vz_sum += s.vz / spd
                n_vel += 1
        if n_vel >= 2:
            raw_coh = math.sqrt(vx_sum * vx_sum + vy_sum * vy_sum + vz_sum * vz_sum) / n_vel
            self.swarm_state["coherence"] = round(clamp(raw_coh, 0.0, 1.0), 3)
        else:
            self.swarm_state["coherence"] = round(clamp(0.35 + 0.15 * len(members) / 6.0, 0.0, 0.95), 3)

        links = []
        sync_hit = False
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                d = math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
                if d < 0.36:
                    strength = round(clamp(1.0 - d / 0.36, 0.15, 1.0), 2)
                    links.append([a.id, b.id, strength])
                    # Shared social cohesion & STDP memory sync between sentient members
                    if a.mode == "sentient" and b.mode == "sentient":
                        sync_hit = True
                        mean_da = 0.5 * (a.hormones["dopamine"] + b.hormones["dopamine"])
                        a.hormones["dopamine"] = clamp(a.hormones["dopamine"] + (mean_da - a.hormones["dopamine"]) * 0.08 * dt_real)
                        b.hormones["dopamine"] = clamp(b.hormones["dopamine"] + (mean_da - b.hormones["dopamine"]) * 0.08 * dt_real)
        if sync_hit and random.random() < min(0.35, dt_real * 1.4):
            self.swarm_state["memory_syncs"] = int(self.swarm_state.get("memory_syncs", 0)) + 1
        self.swarm_state["links"] = []

    def _step_locomotion(self, sp: FlySpecimen, dt_real: float, rates: dict, ctx_scores: dict):
        G = 0.85  # Downward gravity (sim-units/s^2)
        prev_z = sp.z

        # Dead flies fall under real gravity onto the platform or floor and lie still!
        if not sp.alive:
            sp.wing_hz = 0.0
            sp.pitch *= 0.7
            sp.roll *= 0.7
            sp.vx *= 0.82
            sp.vy *= 0.82
            sp.vz -= G * dt_real
            sp.x += sp.vx * dt_real
            sp.y += sp.vy * dt_real
            sp.z += sp.vz * dt_real
            self._resolve_solid_collisions(sp, prev_z)
            if sp.z <= 0.002 or (abs(sp.z - self.perch["z"]) < 0.004 and math.hypot(sp.x - self.perch["x"], sp.y - self.perch["y"]) <= self.perch["radius"]):
                sp.vx = sp.vy = sp.vz = 0.0
            return

        if sp.repro["mating_state"] == "mating" and getattr(self.brain, "synaptic_transmission", True):
            return

        fx, fy, fz = self.food["x"], self.food["y"], self.food["z"]
        wx, wy, wz = self.water["x"], self.water["y"], self.water["z"]
        px, py, pz = self.perch["x"], self.perch["y"], self.perch["z"]
        safe_perch_r = self.perch["radius"] - 0.032

        # 4-Stage Metamorphosis locomotion rules (all grounded on floor z = 0.0):
        if sp.life_stage == "egg":
            sp.behavior = "egg"
            sp.wing_hz = 0.0
            sp.vx = sp.vy = sp.vz = 0.0
            sp.z = 0.0
            sp.pitch = sp.roll = 0.0
            return
        if sp.life_stage == "pupa":
            sp.behavior = "pupa"
            sp.wing_hz = 0.0
            sp.vx = sp.vy = sp.vz = 0.0
            sp.z = 0.0
            sp.pitch = sp.roll = 0.0
            return
        if sp.life_stage == "larva":
            sp.wing_hz = 0.0
            sp.z = 0.0
            sp.pitch = sp.roll = 0.0
            wandering = (sp.age_days >= 4.35)  # Real Drosophila wandering L3 leaves food to find dry pupation site
            dx, dy = fx - sp.x, fy - sp.y
            d = math.hypot(dx, dy)
            if wandering:
                # Wander away from food toward a dry floor spot
                if d < 0.22:
                    ang = math.atan2(sp.y - fy, sp.x - fx) + math.sin(time.time() * 0.8 + hash(sp.id) % 7) * 0.35
                else:
                    ang = sp.yaw + math.sin(time.time() * 0.6 + hash(sp.id) % 5) * 0.4 * dt_real
                sp.behavior = "crawling"
                spd = 0.032
                sp.vx = math.cos(ang) * spd
                sp.vy = math.sin(ang) * spd
                sp.x += sp.vx * dt_real
                sp.y += sp.vy * dt_real
                sp.yaw = math.atan2(sp.vy, sp.vx)
                self._resolve_solid_collisions(sp, 0.0)
                self._enforce_maze_walls(sp)
                sp.z = 0.0
            elif d > 0.075:
                sp.behavior = "crawling"
                spd = 0.024 + 0.014 * clamp((sp.age_days - 1.0) / 3.5, 0.0, 1.0)
                # Gentle natural peristaltic head-casting weave toward food
                ang = math.atan2(dy, dx) + math.sin(time.time() * 2.4 + hash(sp.id) % 9) * 0.18
                sp.vx = math.cos(ang) * spd
                sp.vy = math.sin(ang) * spd
                sp.x += sp.vx * dt_real
                sp.y += sp.vy * dt_real
                sp.yaw = math.atan2(sp.vy, sp.vx)
                self._resolve_solid_collisions(sp, 0.0)
                self._enforce_maze_walls(sp)
                sp.z = 0.0
            else:
                sp.behavior = "larva_feeding"
                sp.vx = sp.vy = 0.0
                sp.z = fz if d < 0.072 else 0.0
                if self.food["amount"] > 0.02:
                    eat = min(self.food["amount"], 0.03 * dt_real)
                    self.food["amount"] = clamp(self.food["amount"] - eat)
                    sp.organs["gut_fill"] = clamp(sp.organs["gut_fill"] + eat * 2.5)
                    sp.organs["hydration"] = clamp(sp.organs["hydration"] + eat * 1.6)
            return

        h = sp.hormones
        pe = sp.last_pharma_effects
        dist_f = math.hypot(fx - sp.x, fy - sp.y)
        dist_w = math.hypot(wx - sp.x, wy - sp.y)
        dist_p_xy = math.hypot(px - sp.x, py - sp.y)
        on_perch = False
        on_floor = (sp.z <= 0.020)

        # Real physiological aerodynamic lift capacity (in multiples of G):
        # Healthy young fly: ~2.1g (effortless flight); aged/fatigued/sedated fly: <1.0g (cannot climb, descends under gravity!)
        muscle_power = (
            sp.organs["tracheal_atp"]
            * (0.42 + 0.58 * sp.cells["mitochondrial_health"])
            * (0.38 + 0.62 * sp.cells["synaptic_integrity"])
        )
        sedation_pen = max(0.18, 1.0 - 0.72 * min(1.0, pe.get("sedation", 0.0)))
        arousal_boost = 1.0 + 0.35 * h["octopamine"] + 0.25 * max(0.0, pe.get("excitation", 0.0))
        o2_pct_l = float(getattr(self, "oxygen_pct", 21.0))
        if o2_pct_l < 8.0:
            o2_lift = max(0.15, o2_pct_l / 8.0)
        elif o2_pct_l < 21.0:
            o2_lift = 0.85 + 0.15 * (o2_pct_l - 8.0) / 13.0
        else:
            o2_lift = 1.0
        max_lift_g = 1.85 * muscle_power * sedation_pen * arousal_boost * o2_lift
        can_fly = max_lift_g > 1.03
        hypoxic_coma = o2_pct_l < 3.0

        # === 100% CONNECTOME-DRIVEN MOTOR CONTROL (ALL FLIES, ALL BRAIN TIERS) ===
        abl = getattr(self, "brain_exp", {}).get("ablate", set())
        syn_on = bool(getattr(self.brain, "synaptic_transmission", True))
        if sp.id == self.active_id:
            r = dict(self.brain.region_rates_hz)
        else:
            r = dict(getattr(sp, "brain_rates", {}) or {})

        fwd_hz = float(r.get("dn_forward", 0.0)) if (syn_on and "dn_forward" not in abl) else 0.0
        left_hz = float(r.get("dn_left", 0.0)) if syn_on else 0.0
        right_hz = float(r.get("dn_right", 0.0)) if syn_on else 0.0
        mn9_hz = float(r.get("mn9_proboscis", 0.0)) if (syn_on and "gng" not in abl) else 0.0
        groom_hz = float(r.get("groom_dn", 0.0)) if syn_on else 0.0
        desc_hz = float(r.get("region_descending", 0.0)) if syn_on else 0.0
        sug_grn_hz = float(r.get("sugar_grn", 0.0))

        sp.motor_out = {
            "dn_forward": round(fwd_hz, 2),
            "dn_left": round(left_hz, 2),
            "dn_right": round(right_hz, 2),
            "mn9_proboscis": round(mn9_hz, 2),
            "groom_dn": round(groom_hz, 2),
            "region_descending": round(desc_hz, 2),
            "synaptic_transmission": syn_on,
        }

        if hypoxic_coma or not syn_on:
            sp.behavior = "hypoxic_coma" if hypoxic_coma else "resting"
            sp.vx = sp.vy = 0.0
            sp.wing_hz = 0.0
            sp.pitch *= 0.7
            sp.roll *= 0.7
            sp.proboscis_ext = clamp(sp.proboscis_ext - 4.0 * dt_real)
            if sp.z > 0.002:
                sp.vz = max(-0.85, sp.vz - G * dt_real)
                sp.z = max(0.0, sp.z + sp.vz * dt_real)
                self._resolve_solid_collisions(sp, prev_z)
            else:
                sp.z = 0.0
                sp.vz = 0.0
            return

        # Biological sensory-motor baseline adaptation (Lulzx/fly-brain 12-motor.md):
        # turnAdaptTau = 4.0 s removes standing FlyWire v783 left-right asymmetry;
        # turnScale = 25 Hz normalizes steering; turnTau = 150 ms (walk) / 50 ms (flight) smooths Poisson shot noise.
        raw_lr = left_hz - right_hz
        if getattr(sp, "_turn_bias", None) is None:
            if desc_hz > 1.0 or fwd_hz > 1.0:
                sp._turn_bias = raw_lr
                sp._desc_base = desc_hz
                sp._fwd_base = fwd_hz
            else:
                sp._turn_bias = 0.0
                sp._desc_base = desc_hz
                sp._fwd_base = fwd_hz
            sp._turn_filt = 0.0
        else:
            sp._turn_bias = sp._turn_bias + (raw_lr - sp._turn_bias) * min(1.0, dt_real / 4.0)
            sp._desc_base = sp._desc_base + (desc_hz - sp._desc_base) * min(1.0, dt_real / 6.0)
            sp._fwd_base = sp._fwd_base + (fwd_hz - sp._fwd_base) * min(1.0, dt_real / 6.0)
        sp._cuticle_dust = clamp(getattr(sp, "_cuticle_dust", 0.1) + 0.008 * dt_real, 0.0, 1.0)
        adapted_lr = raw_lr - sp._turn_bias
        desc_burst = desc_hz - sp._desc_base
        raw_turn_norm = clamp(adapted_lr / 10.0, -1.0, 1.0)
        is_air_now = (sp.z > 0.015)
        turn_tau = 0.05 if is_air_now else 0.15
        prev_tf = float(getattr(sp, "_turn_filt", 0.0))
        tf = prev_tf + (raw_turn_norm - prev_tf) * min(1.0, dt_real / turn_tau)
        sp._turn_filt = tf
        # Lulzx/fly-brain saturating forward drive (fwdThreshold = 4 Hz, fwdScale = 12 Hz)
        fwd_drive_hz = max(0.0, fwd_hz - 4.0)
        fwd_norm = 1.0 - math.exp(-fwd_drive_hz / 12.0)
        # Biological steering deadzone (filters sub-0.6 Hz Poisson noise while preserving real sensory turns)
        dz_turn = 0.04 if is_air_now else (0.06 if fwd_norm > 0.08 else 0.18)
        if abs(tf) <= dz_turn:
            u_turn = 0.0
        else:
            u_turn = math.copysign((abs(tf) - dz_turn) / (1.0 - dz_turn), tf)
        max_omega = 0.95 if is_air_now else (0.68 if fwd_norm > 0.08 else 0.50)
        turn_rate = clamp(u_turn * max_omega, -max_omega, max_omega)

        # 1. Proboscis Extension Reflex (PER) feeding / drinking driven by mn9_proboscis & tarsal GRN synaptic drive
        at_food = (dist_f < 0.105 and self.food["amount"] > 0.02 and sp.organs.get("gut_fill", 0.5) < 0.88)
        at_water = (dist_w < 0.150 and self.water["amount"] > 0.02 and sp.organs.get("hydration", 0.7) < 0.90)
        water_grn_hz = float(sp.last_sensory.get("water_hz", 0.0)) if isinstance(getattr(sp, "last_sensory", None), dict) else 0.0
        per_active = (mn9_hz > 0.6) or (sug_grn_hz > 10.0 and desc_hz > 1.0 and "gng" not in abl) or (water_grn_hz > 12.0 and "gng" not in abl)
        if per_active and (at_food or at_water) and sp.z <= 0.035:
            is_water = at_water and (not at_food or dist_w < dist_f)
            sp.z = wz if is_water else fz
            sp.vx = sp.vy = sp.vz = 0.0
            sp.wing_hz = 0.0
            sp.pitch *= 0.7
            sp.roll *= 0.7
            sp._flight_fatigue = max(0.0, getattr(sp, "_flight_fatigue", 0.0) - 0.35 * dt_real)
            sp.behavior = "drinking" if is_water else "feeding"
            sp.proboscis_ext = clamp(max(mn9_hz / 22.0, sug_grn_hz / 65.0, water_grn_hz / 65.0), 0.30, 1.0)
            if is_water:
                sip = min(self.water["amount"], 0.045 * dt_real)
                self.water["amount"] = clamp(self.water["amount"] - sip)
                sp.organs["hydration"] = clamp(sp.organs["hydration"] + sip * 5.0, 0.0, 0.99)
            else:
                eat = min(self.food["amount"], 0.040 * dt_real)
                self.food["amount"] = clamp(self.food["amount"] - eat)
                sp.organs["gut_fill"] = clamp(sp.organs["gut_fill"] + eat * 2.8)
                sp.organs["hemolymph_trehalose"] = clamp(sp.organs["hemolymph_trehalose"] + eat * 2.6, 0.0, 0.99)
                sp.organs["fat_body"] = clamp(sp.organs["fat_body"] + eat * 0.9, 0.0, 0.99)
                sp.organs["hydration"] = clamp(sp.organs["hydration"] + eat * 1.4, 0.0, 0.99)
                h["dopamine"] = clamp(h["dopamine"] + 0.14 * dt_real)
            self._resolve_solid_collisions(sp, prev_z)
            return

        # 2. Anterior/posterior grooming driven by groom_dn when grounded
        if groom_hz > 1.2 and sp.z <= 0.025 and fwd_hz < 16.0:
            sp.behavior = "grooming"
            sp.vx = sp.vy = sp.vz = 0.0
            sp.wing_hz = 0.0
            sp.pitch *= 0.7
            sp.roll *= 0.7
            sp._flight_fatigue = max(0.0, getattr(sp, "_flight_fatigue", 0.0) - 0.35 * dt_real)
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
            sp._cuticle_dust = clamp(sp._cuticle_dust - 0.24 * dt_real, 0.0, 1.0)
            return

        # 3. Natural short flight & landing driven by phasic descending bursts + gravity (NO ceiling hover trap!)
        ff = float(getattr(sp, "_flight_fatigue", 0.0))
        airborne = (sp.z > 0.015) and not on_perch
        escape_stim = ("escape" in getattr(self, "brain_exp", {}).get("stim", {})) or (self._active_stim("startle") > 0.25)
        takeoff_trigger = (
            (not airborne)
            and can_fly
            and ("flight" not in abl)
            and ("dn_forward" not in abl)
            and ff < 0.15
            and ((desc_burst > 8.5 and fwd_hz > 25.0) or escape_stim)
        )

        if airborne or takeoff_trigger:
            if not can_fly or "flight" in abl:
                # Cannot sustain aerodynamic lift: smooth physical fall under gravity (no teleporting)
                sp.wing_hz = 0.0
                sp.behavior = "falling"
                sp.vx *= max(0.0, 1.0 - 2.5 * dt_real)
                sp.vy *= max(0.0, 1.0 - 2.5 * dt_real)
                sp.vz = max(-0.65, sp.vz - G * dt_real)
                sp.x += sp.vx * dt_real
                sp.y += sp.vy * dt_real
                sp.z += sp.vz * dt_real
                sp.pitch *= 0.8
                sp.roll *= 0.8
                self._resolve_solid_collisions(sp, prev_z)
                if sp.z <= 0.008 or (abs(sp.z - pz) < 0.012 and dist_p_xy <= safe_perch_r + 0.01):
                    sp.vz = 0.0
                    sp.behavior = "resting"
                return

            # Active connectome-driven flight with natural 2-4s bout fatigue & smooth landing descent
            sp._flight_fatigue = clamp(ff + 0.36 * dt_real, 0.0, 1.5)
            sp.yaw += turn_rate * dt_real
            fwd_spd = clamp(0.09 + fwd_hz * 0.0038, 0.09, 0.24)
            # Lift relative to gravity: climbs on takeoff burst, cruises at z=0.10..0.26, then descends smoothly to land
            near_resource = (dist_f < 0.18 and h["akh_hunger"] > 0.30) or (dist_w < 0.16 and sp.organs.get("hydration", 0.8) < 0.60)
            ceiling_damp = clamp((0.24 - sp.z) / 0.10, -0.85, 0.30)
            burst_lift = clamp(desc_burst * 0.035, -0.25, 0.45)
            lift_g = clamp(
                0.86 + burst_lift + ceiling_damp
                - 0.62 * sp._flight_fatigue - (0.35 if near_resource else 0.0)
                + (0.55 if takeoff_trigger else 0.0) + (0.35 if escape_stim else 0.0),
                0.30,
                min(1.45, max_lift_g),
            )
            az = (lift_g - 1.0) * G - sp.vz * 2.8
            sp.vx += (math.cos(sp.yaw) * fwd_spd - sp.vx) * min(1.0, dt_real * 4.5)
            sp.vy += (math.sin(sp.yaw) * fwd_spd - sp.vy) * min(1.0, dt_real * 4.5)
            sp.vz = clamp(sp.vz + az * dt_real, -0.26, 0.30)
            ox, oy = sp.x, sp.y
            sp.x += sp.vx * dt_real
            sp.y += sp.vy * dt_real
            sp.z += sp.vz * dt_real
            sp.behavior = "flying"
            sp.wing_hz = round(clamp(180.0 + 38.0 * lift_g + 22.0 * h["octopamine"], 165.0, 235.0), 1)
            sp.roll = clamp(-turn_rate * 0.18, -0.35, 0.35)
            sp.pitch = clamp(sp.vz * 1.15, -0.28, 0.28)
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
            self._resolve_solid_collisions(sp, prev_z)
            self._enforce_maze_walls(sp, ox, oy)
            # Clean touchdown onto floor, dish, or perch when descending
            landed_floor = (sp.z <= 0.008 and sp.vz <= 0.02 and not takeoff_trigger)
            landed_perch = False
            if landed_floor or landed_perch:
                sp.z = pz if landed_perch else 0.0
                sp.vz = 0.0
                sp.vx *= 0.35
                sp.vy *= 0.35
                sp.wing_hz = 0.0
                sp.pitch = 0.0
                sp.roll = 0.0
                sp.behavior = "walking"
            return

        # 4. Grounded walking & resting (80-90% of real Drosophila life) driven by dn_forward & dn_left/dn_right
        sp._flight_fatigue = max(0.0, ff - 0.18 * dt_real)
        sp.pitch *= 0.7
        sp.roll *= 0.7
        fwd_spd = clamp(fwd_norm * 0.095, 0.0, 0.095)
        if fwd_spd > 0.006 or (abs(turn_rate) > 0.12 and "dn_forward" not in abl):
            sp.yaw += turn_rate * dt_real
            ox, oy = sp.x, sp.y
            step_spd = max(fwd_spd, 0.014 if abs(turn_rate) > 0.12 else 0.0)
            sp.x += math.cos(sp.yaw) * step_spd * dt_real
            sp.y += math.sin(sp.yaw) * step_spd * dt_real
            self._resolve_solid_collisions(sp, prev_z)
            self._enforce_maze_walls(sp, ox, oy)
            sp.vx = (sp.x - ox) / max(dt_real, 1e-3)
            sp.vy = (sp.y - oy) / max(dt_real, 1e-3)
            sp.vz = 0.0
            sp.wing_hz = 0.0
            sp.behavior = "walking"
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
            sp.leg_phase = (sp.leg_phase + math.hypot(sp.vx, sp.vy) * dt_real * 60.0 + abs(turn_rate) * dt_real * 9.0) % (2.0 * math.pi)
            if self._support_kind(sp) != "wall":
                self._snap_ground_height(sp)
            return

        sp.vx = sp.vy = sp.vz = 0.0
        sp.wing_hz = 0.0
        sp.behavior = "resting"
        sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        if self._support_kind(sp) != "wall":
            self._snap_ground_height(sp)
        return

        if not grounded:
            # Smooth takeoff from platform before lateral flight so fly never slides off the edge!
            if on_perch and can_fly and (math.hypot(tx - px, ty - py) > safe_perch_r or tz > pz + 0.02):
                tz = max(tz, pz + 0.09)

            drag = 2.6
            # Horizontal aerodynamic thrust scaled by physiological muscle_power
            horiz_gain = (1.8 + 1.1 * h["octopamine"] + 0.7 * max(0.0, pe.get("excitation", 0.0))) * max(0.25, muscle_power) * sedation_pen
            ax = (tx - sp.x) * horiz_gain - sp.vx * drag
            ay = (ty - sp.y) * horiz_gain - sp.vy * drag

            # Vertical dynamics: real downward gravity G + physiology-capped upward aerodynamic lift!
            desired_vz = clamp((tz - sp.z) * 2.8, -0.35, 0.42)
            req_lift_accel = G + (desired_vz - sp.vz) * 4.5 + sp.vz * drag
            actual_lift_accel = clamp(req_lift_accel, 0.0, max_lift_g * G)
            az = actual_lift_accel - G - sp.vz * drag

            # Swarm Intelligence 3D Boids (Cohesion + Alignment + Separation)
            if self.swarm_enabled and active_goal in ("swarm_flight", "swarm_evade", "fly_to_food", "fly_to_water", "explore"):
                cx = cy = cz = avx = avy = avz = sepx = sepy = sepz = 0.0
                n_nb = 0
                for other in self.specimens.values():
                    if other.id == sp.id or not other.alive or other.life_stage != "adult":
                        continue
                    dx_o, dy_o, dz_o = other.x - sp.x, other.y - sp.y, other.z - sp.z
                    d_o = math.sqrt(dx_o * dx_o + dy_o * dy_o + dz_o * dz_o)
                    if d_o < 0.42:
                        cx += other.x; cy += other.y; cz += other.z
                        avx += other.vx; avy += other.vy; avz += other.vz
                        n_nb += 1
                    if 1e-4 < d_o < 0.125:
                        rep = (0.125 - d_o) / d_o
                        sepx -= dx_o * rep
                        sepy -= dy_o * rep
                        sepz -= dz_o * rep
                if n_nb > 0:
                    cx /= n_nb; cy /= n_nb; cz /= n_nb
                    avx /= n_nb; avy /= n_nb; avz /= n_nb
                    ax += (cx - sp.x) * 1.15 + (avx - sp.vx) * 1.55 + sepx * 2.8
                    ay += (cy - sp.y) * 1.15 + (avy - sp.vy) * 1.55 + sepy * 2.8
                    az += (cz - sp.z) * 0.65 + (avz - sp.vz) * 0.85 + sepz * 1.6

            # Ataxia / convulsions jitter from ethanol or insecticide
            jit = pe.get("ataxia", 0.0) * 0.6 + pe.get("convulsions", 0.0) * 1.8
            if jit > 0.05:
                ax += random.uniform(-jit, jit)
                ay += random.uniform(-jit, jit)
                az += random.uniform(-jit, jit)

            # Smooth continuous acceleration: limit jerk so velocity never reverses instantly
            acc = math.sqrt(ax * ax + ay * ay + az * az)
            max_acc = 1.35
            if acc > max_acc:
                k_acc = max_acc / acc
                ax *= k_acc; ay *= k_acc; az *= k_acc
            sp.vx += ax * dt_real
            sp.vy += ay * dt_real
            sp.vz += az * dt_real

            spd = math.sqrt(sp.vx**2 + sp.vy**2 + sp.vz**2)
            max_spd = max(0.08, (0.34 + 0.24 * h["octopamine"]) * max(0.28, muscle_power) * sedation_pen)
            if spd > max_spd:
                sc = max_spd / spd
                sp.vx *= sc; sp.vy *= sc; sp.vz *= sc

            sp.x += sp.vx * dt_real
            sp.y += sp.vy * dt_real
            sp.z += sp.vz * dt_real

            self._resolve_solid_collisions(sp, prev_z)
            # Cork stand is solid, but not a magnet: a fly that touched it while cruising takes off again
            if can_fly and active_goal not in ("rest", "groom") and not (active_goal == "land_spot" and getattr(sp, "_roam", None) and sp._roam.get("land") and sp._roam["land"][3] == "perch"):
                if abs(sp.z - pz) < 0.012 and math.hypot(sp.x - px, sp.y - py) <= self.perch["radius"] + 0.02:
                    sp.vz = max(sp.vz, 0.16)
                    sp.z = pz + 0.004

            # Check if gravity brought a fatigued/landing fly smoothly onto the platform or floor
            landed_perch = (math.hypot(sp.x - px, sp.y - py) <= safe_perch_r + 0.018) and (abs(sp.z - pz) < 0.014) and (sp.vz <= 0.02)
            landed_floor = (sp.z <= 0.003) and (sp.vz <= 0.01) and (not can_fly)
            if landed_perch and active_goal in ("rest", "groom"):
                sp.z = pz
                sp.vz = 0.0
                sp.wing_hz = 0.0
                sp.behavior = "grooming" if active_goal == "groom" else "resting"
                sp.pitch *= 0.6; sp.roll *= 0.6
            elif active_goal == "land_spot" and sp._roam and sp._roam.get("land") and sp.vz <= 0.02 and abs(sp.z - sp._roam["land"][2]) < 0.014 and math.hypot(sp.x - sp._roam["land"][0], sp.y - sp._roam["land"][1]) < 0.05:
                sp.z = sp._roam["land"][2]
                sp.vz = 0.0
                sp.wing_hz = 0.0
                sp.behavior = "resting"
                sp.pitch *= 0.6; sp.roll *= 0.6
            elif landed_floor:
                sp.z = 0.0
                sp.vz = 0.0
                sp.vx *= 0.3; sp.vy *= 0.3
                sp.wing_hz = 0.0
                sp.behavior = "resting"
                sp.pitch *= 0.6; sp.roll *= 0.6
            else:
                if spd > 0.012:
                    desired_yaw = math.atan2(sp.vy, sp.vx)
                    diff = (desired_yaw - sp.yaw + math.pi) % (2.0 * math.pi) - math.pi
                    # Banked saccade-like turns with bounded angular velocity (no instant yaw flips)
                    max_dyaw = 2.6 * dt_real
                    step_yaw = diff * min(1.0, 4.0 * dt_real)
                    sp.yaw += clamp(step_yaw, -max_dyaw, max_dyaw)
                    sp.roll = clamp(-diff * 0.60, -0.42, 0.42)
                    sp.pitch = clamp(sp.vz * 1.35, -0.32, 0.32)
                lift_ratio = clamp(actual_lift_accel / max(0.01, G), 0.3, 2.0)
                sp.wing_hz = round(max(40.0, (165.0 + 55.0 * lift_ratio + 35.0 * spd) * max(0.30, muscle_power)), 1)
        else:
            self._resolve_solid_collisions(sp, prev_z)
            sp.pitch *= 0.75
            sp.roll *= 0.75
            sp.leg_phase = (sp.leg_phase + dt_real * 8.0) % (2.0 * math.pi)

        sp.trail.append([round(sp.x, 3), round(sp.y, 3), round(sp.z, 3)])


    def _is_healthy_forager(self, sp) -> bool:
        if not sp.alive or sp.life_stage != "adult":
            return False
        sed = float(sp.last_pharma_effects.get("sedation", 0.0) or 0.0)
        if sed >= 0.75:
            return False
        if sp.cells.get("mitochondrial_health", 1.0) <= 0.12:
            return False
        if sp.organs.get("toxicity", 0.0) >= 0.85:
            return False
        return True

    def _continuous_forage(self, sp, dt_real: float):
        """At accelerated time scales (>= 100x) healthy flies feed and drink continuously from the
        abundant dishes, proportional to biological time, so they never falsely starve or dehydrate
        while food and water are present. If food/water is depleted, or the fly is sedated, paralyzed,
        poisoned or severely aged, normal starvation/dehydration still applies."""
        if self.aging_speed < 100.0 or not self._is_healthy_forager(sp):
            return
        o = sp.organs
        dt_days = (dt_real * self.aging_speed) / 86400.0
        # Biological days of supply: a fly needs to top up several times per day
        gain = min(1.0, 6.0 * dt_days + 0.02 * dt_real)
        if self.food["amount"] > 0.05 and (o["hemolymph_trehalose"] < 0.80 or o["fat_body"] < 0.70):
            o["gut_fill"] = clamp(o["gut_fill"] + 0.55 * gain)
            o["hemolymph_trehalose"] = clamp(o["hemolymph_trehalose"] + 0.60 * gain, 0.0, 0.99)
            o["fat_body"] = clamp(o["fat_body"] + 0.30 * gain, 0.0, 0.99)
            o["hydration"] = clamp(o["hydration"] + 0.25 * gain, 0.0, 0.99)
            o["gut_waste"] = clamp(o.get("gut_waste", 0.0) + 0.10 * gain, 0.0, 1.0)
            self.food["amount"] = clamp(self.food["amount"] - 0.002 * gain)
        if self.water["amount"] > 0.05 and o["hydration"] < 0.85:
            o["hydration"] = clamp(o["hydration"] + 0.70 * gain, 0.0, 0.99)
            self.water["amount"] = clamp(self.water["amount"] - 0.001 * gain)

    def _step_corpse_cleanup(self, now: float):
        """Auto-clean: remove dead corpses ~25 s real time after death, keeping the autopsy record.
        Never removes the very last specimen in the chamber."""
        if not self.auto_clean:
            return
        for sid, sp in list(self.specimens.items()):
            if sp.alive:
                continue
            t_dead = self._death_real_ts.get(sid)
            if t_dead is None:
                self._death_real_ts[sid] = now
                continue
            if now - t_dead < 25.0:
                continue
            if len(self.specimens) <= 1:
                continue
            del self.specimens[sid]
            self._death_real_ts.pop(sid, None)
            for rec in reversed(self.death_log):
                if rec["id"] == sid and not rec["removed_from_chamber"]:
                    rec["removed_from_chamber"] = True
                    break
            if self.active_id == sid or self.active_id not in self.specimens:
                living = [k for k, v in self.specimens.items() if v.alive]
                self.active_id = living[0] if living else next(iter(self.specimens))
            self._log(f"АВТОУБОРКА: тело {sp.name} убрано из камеры, запись аутопсии сохранена в журнале смертей.")


    def _pick_landing_spot(self, sp):
        """Diversified natural landing across the whole chamber.
        ~30% floor zones, ~18% glass walls, ~16% food dish rim, ~14% water dish rim,
        ~14% near dish surroundings, cork stand at most ~8% (never the default)."""
        u = random.random()
        px, py, pz = self.perch["x"], self.perch["y"], self.perch["z"]
        if u < 0.30:
            ang = random.uniform(0.0, 2.0 * math.pi)
            rad = random.uniform(0.05, 0.47)
            x = 0.5 + rad * math.cos(ang)
            y = 0.5 + rad * math.sin(ang)
            if math.hypot(x - px, y - py) < self.perch["radius"] + 0.04:
                x, y = 1.0 - x, 1.0 - y
            return (clamp(x, 0.05, 0.95), clamp(y, 0.05, 0.95), 0.0, "floor")
        if u < 0.48:
            ang = random.uniform(0.0, 2.0 * math.pi)
            rr = self.room.get("radius", 0.56) - 0.045
            return (clamp(0.5 + rr * math.cos(ang), 0.03, 0.97), clamp(0.5 + rr * math.sin(ang), 0.03, 0.97), random.choice((0.0, 0.10, 0.20, 0.30)), "wall")
        if u < 0.64:
            ang = random.uniform(0.0, 2.0 * math.pi)
            return (clamp(self.food["x"] + 0.066 * math.cos(ang)), clamp(self.food["y"] + 0.066 * math.sin(ang)), self.food["z"], "food_rim")
        if u < 0.78:
            ang = random.uniform(0.0, 2.0 * math.pi)
            return (clamp(self.water["x"] + 0.062 * math.cos(ang)), clamp(self.water["y"] + 0.062 * math.sin(ang)), self.water["z"], "water_rim")
        if u < 0.96:
            ang = random.uniform(0.0, 2.0 * math.pi)
            src = self.food if random.random() < 0.5 else self.water
            return (clamp(src["x"] + 0.13 * math.cos(ang), 0.05, 0.95), clamp(src["y"] + 0.13 * math.sin(ang), 0.05, 0.95), 0.0, "floor")
        ang = random.uniform(0.0, 2.0 * math.pi)
        rr = random.uniform(0.0, self.perch["radius"] - 0.04)
        return (px + rr * math.cos(ang), py + rr * math.sin(ang), pz, "perch")

    def _roam_goal(self, sp) -> str:
        now = time.time()
        rm = getattr(sp, "_roam", None)
        if rm is None:
            start_fly = random.random() < 0.38
            rm = {
                "mode": "fly" if start_fly else "land",
                "until": now + (random.uniform(4.5, 9.0) if start_fly else random.uniform(18.0, 34.0)),
                "phase": random.uniform(0.0, 2.0 * math.pi), "dir": random.choice((-1.0, 1.0)),
                "omega": random.uniform(0.32, 0.65), "rad": random.uniform(0.20, 0.45),
                "land": None if start_fly else self._pick_landing_spot(sp),
            }
            sp._roam = rm
        if now >= rm["until"]:
            if rm["mode"] == "fly":
                rm["mode"] = "land"
                rm["land"] = self._pick_landing_spot(sp)
                rm["until"] = now + random.uniform(18.0, 36.0)
                rm["landed_at"] = None
            else:
                rm["mode"] = "fly"
                rm["until"] = now + random.uniform(4.0, 9.0)
                rm["phase"] = random.uniform(0.0, 2.0 * math.pi)
                rm["dir"] = random.choice((-1.0, 1.0))
                rm["omega"] = random.uniform(0.35, 0.68)
                rm["rad"] = random.uniform(0.20, 0.45)
        return "free_flight" if rm["mode"] == "fly" else "land_spot"


    # ------------------------------------------------------------------
    # Support surfaces, gravity invariant, ground scurrying, trials
    # ------------------------------------------------------------------
    def is_on_solid_surface(self, sp) -> bool:
        """True when the fly physically touches a solid support: floor, cork platform top,
        food/water (or hidden nectar) dish surface, glass chamber wall or ceiling."""
        # Floor walkers stand at about z=0.015. Treat low flightless contact as floor
        # support so grounded flies are not forced back into flight.
        if sp.z <= 0.024 and sp.wing_hz < 60.0:
            return True
        if sp.z <= 0.008:
            return True
        px, py, pz = self.perch["x"], self.perch["y"], self.perch["z"]
        if abs(sp.z - pz) <= 0.012 and math.hypot(sp.x - px, sp.y - py) <= self.perch["radius"] + 0.004:
            return True
        dishes = [
            (self.food["x"], self.food["y"], self.food["z"], 0.072),
            (self.water["x"], self.water["y"], self.water["z"], 0.068),
        ]
        if self.trials.get("maze"):
            hn = self.trials["hidden_nectar"]
            dishes.append((hn["x"], hn["y"], hn["z"], 0.060))
        for dx, dy, dz, dr in dishes:
            if abs(sp.z - dz) <= 0.015 and math.hypot(sp.x - dx, sp.y - dy) <= dr + 0.02:
                return True
        if sp.x <= 0.03 or sp.x >= 0.97 or sp.y <= 0.03 or sp.y >= 0.97:
            return True
        # Cylindrical glass wall of the chamber (flies stand and walk on the glass)
        wall_r = FLY_CENTER_LIMIT
        if math.hypot(sp.x - 0.5, sp.y - 0.5) >= wall_r - 0.022:
            return True
        if sp.z >= self.room.get("h", 0.56) - 0.045:
            return True
        return False

    def _support_kind(self, sp) -> str:
        px, py, pz = self.perch["x"], self.perch["y"], self.perch["z"]
        if abs(sp.z - pz) <= 0.012 and math.hypot(sp.x - px, sp.y - py) <= self.perch["radius"] + 0.004 and sp.z > 0.02:
            return "perch"
        if abs(sp.z - self.food["z"]) <= 0.015 and math.hypot(sp.x - self.food["x"], sp.y - self.food["y"]) <= 0.092 and sp.z > 0.008:
            return "food"
        if abs(sp.z - self.water["z"]) <= 0.015 and math.hypot(sp.x - self.water["x"], sp.y - self.water["y"]) <= 0.088 and sp.z > 0.008:
            return "water"
        if sp.z <= 0.008:
            return "floor"
        wall_r = FLY_CENTER_LIMIT
        if math.hypot(sp.x - 0.5, sp.y - 0.5) >= wall_r - 0.022 or sp.x <= 0.03 or sp.x >= 0.97 or sp.y <= 0.03 or sp.y >= 0.97:
            return "wall"
        return "air"

    def _can_sustain_flight(self, sp) -> bool:
        if not sp.alive or sp.life_stage != "adult":
            return False
        pe = sp.last_pharma_effects or {}
        if float(pe.get("sedation", 0.0) or 0.0) >= 0.75:
            return False
        if sp.cells.get("mitochondrial_health", 1.0) <= 0.12:
            return False
        if sp.organs.get("toxicity", 0.0) >= 0.85:
            return False
        if float(getattr(self, "oxygen_pct", 21.0)) < 3.0:
            return False
        muscle = sp.organs["tracheal_atp"] * (0.42 + 0.58 * sp.cells["mitochondrial_health"]) * (0.38 + 0.62 * sp.cells["synaptic_integrity"])
        sed = max(0.18, 1.0 - 0.72 * min(1.0, float(pe.get("sedation", 0.0) or 0.0)))
        return 1.85 * muscle * sed > 1.03

    def _enforce_support_invariant(self, dt_real: float):
        if not getattr(self.brain, 'synaptic_transmission', True):
            return
        """Hard post-step invariant: a living adult fly off any solid surface can never be
        wing-stopped or in a grounded behaviour. It either flies (wings >= 180 Hz) or,
        if it cannot fly, falls under real gravity until it reaches a support."""
        G = 0.85
        grounded_beh = ("resting", "grooming", "feeding", "drinking", "walking", "mating")
        for sp in self.specimens.values():
            if not sp.alive or sp.life_stage != "adult":
                continue
            if self.is_on_solid_surface(sp):
                sp._falling = False
                continue
            if self._can_sustain_flight(sp):
                sp._falling = False
                if sp.wing_hz < 180.0:
                    sp.wing_hz = 190.0
                if sp.behavior in grounded_beh:
                    sp.behavior = "flying"
                    sp.proboscis_ext = 0.0
                    if sp.repro.get("mating_state") == "mating":
                        sp.repro["mating_state"] = "idle"
                # keep airborne flight clear of the floor only by flapping; nothing to snap
            else:
                sp._falling = True
                sp.wing_hz = 0.0
                if sp.behavior in grounded_beh or sp.behavior in ("flying", "foraging", "courting", "hovering_near_user"):
                    sp.behavior = "falling"
                prev_z = sp.z
                sp.vz = min(0.0, sp.vz) - G * dt_real
                sp.vz = max(sp.vz, -0.9)
                sp.z += sp.vz * dt_real
                sp.vx *= 0.9
                sp.vy *= 0.9
                self._resolve_solid_collisions(sp, prev_z)
                if sp.z <= 0.0:
                    sp.z = 0.0
                    sp.vz = 0.0

    def _snap_ground_height(self, sp):
        kind = self._support_kind(sp)
        if kind == "floor":
            sp.z = 0.0
        elif kind == "perch":
            sp.z = self.perch["z"]
        elif kind == "food":
            sp.z = self.food["z"]
        elif kind == "water":
            sp.z = self.water["z"]
        sp.vz = 0.0

    def _new_bout(self, sp, now, bout, prev):
        """Authentic Drosophila locomotor bouts: ~50% calm standing/resting/grooming (3-11s) punctuated by short walking bouts (0.5-1.9s) and crisp saccades."""
        heading = prev.get("heading", sp.yaw) if prev else sp.yaw
        if bout == "run":
            if prev is not None and prev.get("bout") == "saccade":
                heading = sp.yaw
            return {"bout": "run", "mode": "walk", "start": now, "until": now + random.uniform(0.5, 1.9),
                    "heading": heading, "curve": random.uniform(-0.75, 0.75),
                    "speed": random.uniform(0.08, 0.15)}
        if bout == "saccade":
            mag = math.radians(random.uniform(28.0, 85.0))
            turn = mag * random.choice((-1.0, 1.0))
            dur = clamp(abs(turn) / random.uniform(2.1, 2.7), 0.24, 0.75)
            return {"bout": "saccade", "mode": "walk", "start": now, "until": now + dur,
                    "heading": heading + turn, "yaw0": sp.yaw, "turn": turn, "speed": 0.018}
        return {"bout": "pause", "mode": "pause", "start": now, "until": now + random.uniform(3.2, 11.5),
                "heading": heading, "speed": 0.0,
                "kind": "grooming" if random.random() < 0.45 else "resting"}

    def _step_ground_scurry(self, dt_real: float):
        """Disabled scripted ground bouts: grounded walking, turning, grooming, feeding & resting are driven by descending neurons in _step_locomotion."""
        for sp in self.specimens.values():
            if sp.alive and sp.life_stage == "adult" and sp.wing_hz < 50.0 and self._support_kind(sp) != "wall":
                self._snap_ground_height(sp)
        return
        now = time.time()
        px, py, pz = self.perch["x"], self.perch["y"], self.perch["z"]
        safe_r = self.perch["radius"] - 0.03
        wall_r = FLY_CENTER_LIMIT
        for sp in self.specimens.values():
            if not sp.alive or sp.life_stage != "adult":
                continue
            if sp.repro.get("mating_state") == "mating":
                continue
            if self.is_on_solid_surface(sp) and sp.behavior == "foraging":
                # Landed but still labelled foraging with wings buzzing: fold wings and scurry.
                sp.wing_hz = 0.0
                sp.behavior = "walking"
                sp.proboscis_ext = 0.0
            if not self.is_on_solid_surface(sp) or sp.wing_hz >= 100.0:
                if sp.wing_hz >= 100.0:
                    sp._ground = None  # each landing begins with active walking
                continue
            beh = sp.behavior
            if beh in ("feeding", "drinking"):
                # brief feeding bouts, then walk away and explore, then come back if still hungry
                t0 = getattr(sp, "_feed_bout_start", None)
                if t0 is None:
                    sp._feed_bout_start = now
                elif (now - t0 > getattr(sp, "_feed_bout_len", 6.0)
                      or sp.organs.get("gut_fill", 0.0) > 0.55
                      or (sp.hormones.get("akh_hunger", 1.0) < 0.35 and sp.organs.get("gut_fill", 0.0) > 0.30)):
                    sp._feed_bout_start = None
                    sp._feed_locked_yaw = None
                    sp._feed_bout_len = random.uniform(4.0, 8.0)
                    sp._no_feed_until = now + random.uniform(14.0, 26.0)
                    sp._ground = None
                    self._leave_food_dish(sp, now)
                else:
                    sp.vx = 0.0
                    sp.vy = 0.0
                    if getattr(sp, "_feed_locked_yaw", None) is None:
                        sp._feed_locked_yaw = sp.yaw
                    else:
                        sp.yaw = sp._feed_locked_yaw
                    continue
            if beh not in ("resting", "grooming", "walking", "feeding", "drinking") and not (sp.wing_hz < 1.0 and beh not in ("dead",)):
                continue
            if now < getattr(sp, "_no_feed_until", 0.0) and beh in ("feeding", "drinking"):
                beh = "walking"
            g = getattr(sp, "_ground", None)
            if g is not None and "bout" not in g:
                g = None
            if g is None:
                init_b = "pause" if random.random() < 0.65 else "run"
                g = self._new_bout(sp, now, init_b, None)
                sp._ground = g
            elif now >= g["until"]:
                prev = g["bout"]
                if prev == "run":
                    nxt = "pause" if random.random() < 0.68 else "saccade"
                elif prev == "saccade":
                    nxt = "pause" if random.random() < 0.40 else "run"
                else:
                    nxt = "saccade" if random.random() < 0.45 else "run"
                g = self._new_bout(sp, now, nxt, g)
                sp._ground = g
            kind = self._support_kind(sp)
            if g["bout"] == "pause":
                sp.behavior = g["kind"]
                sp.wing_hz = 0.0
                sp.vx = 0.0
                sp.vy = 0.0
                if "px" not in g:
                    g["px"], g["py"], g["locked_yaw"] = sp.x, sp.y, sp.yaw
                else:
                    sp.x, sp.y = g["px"], g["py"]
                    sp.yaw = g.get("locked_yaw", sp.yaw)
                continue
            if g["bout"] == "saccade":
                u = clamp((now - g["start"]) / max(1e-3, g["until"] - g["start"]), 0.0, 1.0)
                e = u * u * (3.0 - 2.0 * u)
                prev_y = sp.yaw
                target_y = g["yaw0"] + g["turn"] * e
                dyaw = ((target_y - prev_y + math.pi) % (2.0 * math.pi)) - math.pi
                max_dy = 2.8 * dt_real
                dyaw = clamp(dyaw, -max_dy, max_dy)
                sp.yaw = prev_y + dyaw
                ox, oy = sp.x, sp.y
                arc_spd = g.get("speed", 0.018)
                nx = ox + math.cos(sp.yaw) * arc_spd * dt_real
                ny = oy + math.sin(sp.yaw) * arc_spd * dt_real
                if math.hypot(nx - 0.5, ny - 0.5) <= wall_r - 0.008:
                    nx, ny = self._maze_block(ox, oy, nx, ny, sp.z, sp)
                    sp.x, sp.y = nx, ny
                sp.vx = (sp.x - ox) / max(dt_real, 1e-3)
                sp.vy = (sp.y - oy) / max(dt_real, 1e-3)
                sp.behavior = "walking"
                sp.wing_hz = 0.0
                sp.leg_phase = (sp.leg_phase + (abs(dyaw) * 9.0 + math.hypot(sp.vx, sp.vy) * dt_real * 60.0)) % (2.0 * math.pi)
                if kind != "wall":
                    self._snap_ground_height(sp)
                continue
            # quick darting run: brisk straight or gently curved sprint
            g["heading"] += g["curve"] * dt_real
            steer = self._trial_steer(sp)
            if steer is not None:
                want, strength = steer
                diff = (want - g["heading"] + math.pi) % (2.0 * math.pi) - math.pi
                g["heading"] += diff * min(1.0, strength * dt_real * 3.0)
            h = g["heading"]
            spd = g["speed"] * max(0.35, min(1.2, sp.organs.get("tracheal_atp", 1.0) + 0.2))
            ox, oy = sp.x, sp.y
            nx = sp.x + math.cos(h) * spd * dt_real
            ny = sp.y + math.sin(h) * spd * dt_real
            if kind == "wall":
                # walk along the glass: keep on wall radius, allow slight vertical wandering
                pass
            if kind == "perch":
                dp = math.hypot(nx - px, ny - py)
                if dp > safe_r:
                    # turn back toward the platform centre instead of walking off the edge
                    g["heading"] = math.atan2(py - sp.y, px - sp.x) + random.uniform(-0.5, 0.5)
                    h = g["heading"]
                    nx = sp.x + math.cos(h) * spd * dt_real
                    ny = sp.y + math.sin(h) * spd * dt_real
            rc = math.hypot(nx - 0.5, ny - 0.5)
            if kind == "wall":
                ang = math.atan2(ny - 0.5, nx - 0.5)
                nx = 0.5 + math.cos(ang) * (wall_r - 0.004)
                ny = 0.5 + math.sin(ang) * (wall_r - 0.004)
                sp.z = clamp(sp.z + math.sin(now * 0.9 + hash(sp.id) % 5) * 0.025 * dt_real, 0.0, 0.40)
            elif rc > wall_r - 0.004:
                ang = math.atan2(ny - 0.5, nx - 0.5)
                nx = 0.5 + math.cos(ang) * (wall_r - 0.006)
                ny = 0.5 + math.sin(ang) * (wall_r - 0.006)
                g["heading"] = math.atan2(0.5 - ny, 0.5 - nx) + random.uniform(-0.8, 0.8)
            nx, ny = self._maze_block(ox, oy, nx, ny, sp.z, sp)
            sp.x, sp.y = nx, ny
            sp.vx = (nx - ox) / max(dt_real, 1e-3)
            sp.vy = (ny - oy) / max(dt_real, 1e-3)
            dyaw_run = 0.0
            if math.hypot(sp.vx, sp.vy) > 1e-4:
                want_y = math.atan2(sp.vy, sp.vx)
                diff_y = ((want_y - sp.yaw + math.pi) % (2.0 * math.pi)) - math.pi
                max_run_turn = 3.0 * dt_real
                dyaw_run = clamp(diff_y, -max_run_turn, max_run_turn)
                sp.yaw += dyaw_run
            sp.behavior = "walking"
            sp.wing_hz = 0.0
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
            sp.leg_phase = (sp.leg_phase + spd * dt_real * 60.0 + abs(dyaw_run) * 9.0) % (2.0 * math.pi)
            if kind != "wall":
                self._snap_ground_height(sp)
            # walked off a dish onto the floor: drop to floor height
            if kind in ("food", "water"):
                src = self.food if kind == "food" else self.water
                rr = 0.074 if kind == "food" else 0.070
                if math.hypot(sp.x - src["x"], sp.y - src["y"]) > rr:
                    sp.z = 0.0

    def _place_feeding_inside_dish(self):
        """Feeding/drinking flies stand cleanly around the dish surface without overlapping."""
        for sp in self.specimens.values():
            if not sp.alive or sp.life_stage != "adult":
                continue
            if sp.behavior not in ("feeding", "drinking"):
                continue
            src, rr = (self.food, 0.056) if sp.behavior == "feeding" else (self.water, 0.052)
            d = math.hypot(sp.x - src["x"], sp.y - src["y"])
            if d > rr and d > 1e-6:
                k = rr / d
                sp.x = src["x"] + (sp.x - src["x"]) * k
                sp.y = src["y"] + (sp.y - src["y"]) * k
            sp.z = src["z"]
            sp.wing_hz = 0.0


    # ------------------------------------------------------------------
    # Trials: maze, swarm roles, cultural transmission, operant learning
    # ------------------------------------------------------------------
    def _init_trials(self):
        self.paused = False
        self.trials = {
            "maze": False,
            "light_cue": False,
            "sound_cue": False,
            "danger": False,
            "reward_zone": "",
            "reward_until": 0.0,
            "maze_walls": [
                {"x1": 0.06, "y1": 0.56, "x2": 0.52, "y2": 0.56, "h": 0.46, "t": 0.018},
                {"x1": 0.72, "y1": 0.56, "x2": 0.94, "y2": 0.56, "h": 0.46, "t": 0.018},
            ],
            "maze_gap": {"x": 0.62, "y": 0.56},
            "hidden_nectar": {"x": 0.40, "y": 0.78, "z": 0.012, "amount": 1.0},
            "light_zone": {"x": 0.24, "y": 0.30, "r": 0.085},
            "sound_zone": {"x": 0.76, "y": 0.30, "r": 0.085},
            "danger_zone": {"x": 0.72, "y": 0.72, "r": 0.095},
            "maze_solves": 0,
            "avg_find_time_s": 0.0,
            "maze_started": 0.0,
            "operant_success": 0,
            "learning_pct": 0.0,
            "cultural_transmissions": 0,
            "f2_avoidance_rate": 0.0,
            "roles_enabled": False,
        }
        self._maze_find_times = []
        self._sound_pulse_ts = 0.0

    def set_trial(self, action: str, enabled=None) -> dict:
        t = self.trials
        now = time.time()
        if action == "maze":
            t["maze"] = (not t["maze"]) if enabled is None else bool(enabled)
            if t["maze"]:
                t["maze_started"] = now
                # Keep only 2 real dishes (food + water): move main food dish to the maze goal side
                self.food["x"] = 0.42
                self.food["y"] = 0.78
                t["hidden_nectar"]["x"] = self.food["x"]
                t["hidden_nectar"]["y"] = self.food["y"]
                t["hidden_nectar"]["z"] = self.food["z"]
                t["hidden_nectar"]["amount"] = 1.0
                for sp in self.specimens.values():
                    sp._maze_knows = False
                    self._enforce_maze_walls(sp)
            self._log("Испытание Лабиринт: " + ("преграды и скрытый нектар установлены." if t["maze"] else "убрано."))
        elif action == "light":
            t["light_cue"] = (not t["light_cue"]) if enabled is None else bool(enabled)
            self._log("Световой стимул: " + ("маяк включён." if t["light_cue"] else "выключен."))
        elif action == "sound":
            t["sound_cue"] = (not t["sound_cue"]) if enabled is None else bool(enabled)
            self._log("Звуковой сигнал: " + ("вибрационный сигнал включён." if t["sound_cue"] else "выключен."))
        elif action == "reward":
            zone = "light" if t["light_cue"] else ("sound" if t["sound_cue"] else "light")
            if zone == "light":
                t["light_cue"] = True
            else:
                t["sound_cue"] = True
            t["reward_zone"] = zone
            t["reward_until"] = now + 14.0
            for sp in self.specimens.values():
                if sp.alive and sp.life_stage == "adult":
                    z = t["light_zone"] if zone == "light" else t["sound_zone"]
                    if math.hypot(sp.x - z["x"], sp.y - z["y"]) < z["r"] + 0.03:
                        sp.hormones["dopamine"] = clamp(sp.hormones["dopamine"] + 0.35)
                        sp._cue_assoc = clamp(getattr(sp, "_cue_assoc", 0.0) + 0.34, 0.0, 1.0)
                        t["operant_success"] += 1
                    else:
                        sp._cue_assoc = clamp(getattr(sp, "_cue_assoc", 0.0) + 0.08, 0.0, 1.0)
            self._log("Награда нектаром у " + ("светового" if zone == "light" else "звукового") + " сигнала: дофамин закрепляет связь сигнал-награда.")
        elif action == "danger":
            t["danger"] = (not t["danger"]) if enabled is None else bool(enabled)
            self._log("Опасная зона: " + ("включена." if t["danger"] else "выключена."))
        elif action == "roles":
            t["roles_enabled"] = (not t["roles_enabled"]) if enabled is None else bool(enabled)
        elif action == "reset":
            for k in ("maze", "light_cue", "sound_cue", "danger"):
                t[k] = False
            t["reward_zone"] = ""
            t["reward_until"] = 0.0
            self._log("Испытания сброшены.")
        return self.trials_public()

    def trials_public(self) -> dict:
        t = self.trials
        roles = {"scout": 0, "forager": 0, "caretaker": 0}
        for sp in self.specimens.values():
            r = getattr(sp, "role", "")
            if r in roles and sp.alive and sp.life_stage == "adult":
                roles[r] += 1
        assoc = [getattr(sp, "_cue_assoc", 0.0) for sp in self.specimens.values() if sp.alive and sp.life_stage == "adult"]
        learn = 100.0 * (sum(assoc) / len(assoc)) if assoc else 0.0
        return {
            "maze": t["maze"], "light_cue": t["light_cue"], "sound_cue": t["sound_cue"], "danger": t["danger"],
            "reward_zone": t["reward_zone"] if time.time() < t["reward_until"] else "",
            "maze_walls": t["maze_walls"], "maze_gap": t["maze_gap"], "hidden_nectar": dict(t["hidden_nectar"]),
            "light_zone": t["light_zone"], "sound_zone": t["sound_zone"], "danger_zone": t["danger_zone"],
            "maze_solves": t["maze_solves"], "avg_find_time_s": round(t["avg_find_time_s"], 1),
            "operant_success": t["operant_success"], "learning_pct": round(learn, 1),
            "cultural_transmissions": t["cultural_transmissions"],
            "f2_avoidance_rate": round(t["f2_avoidance_rate"], 1),
            "roles": roles,
            "roles_enabled": bool(t["roles_enabled"] or self.swarm_enabled),
        }

    def _enforce_maze_walls(self, sp, prev_x=None, prev_y=None):
        """Inescapable 2D segment-capsule + swept-crossing collision resolution against interior glass divider panels."""
        if not self.trials.get("maze"):
            return
        ox = getattr(sp, "_prev_tick_x", sp.x) if prev_x is None else prev_x
        oy = getattr(sp, "_prev_tick_y", sp.y) if prev_y is None else prev_y
        for w in self.trials["maze_walls"]:
            if sp.z > w["h"] + 0.03:
                continue
            ax, ay = w["x1"], w["y1"]
            bx, by = w["x2"], w["y2"]
            wx, wy = bx - ax, by - ay
            wlen2 = wx * wx + wy * wy
            if wlen2 < 1e-9:
                continue
            wlen = math.sqrt(wlen2)
            tx, ty = wx / wlen, wy / wlen
            wnx, wny = -ty, tx
            half = w["t"] * 0.5 + max(MAZE_FLY_MARGIN, self._stage_radius(sp) + 0.020)

            d_prev = (ox - ax) * wnx + (oy - ay) * wny
            d_curr = (sp.x - ax) * wnx + (sp.y - ay) * wny
            if d_prev * d_curr < 0.0:
                denom = abs(d_prev) + abs(d_curr)
                frac = abs(d_prev) / denom if denom > 1e-9 else 0.5
                ix = ox + (sp.x - ox) * frac
                iy = oy + (sp.y - oy) * frac
                proj_i = ((ix - ax) * wx + (iy - ay) * wy) / wlen2
                pad_u = (half * 0.85) / wlen
                if -pad_u <= proj_i <= 1.0 + pad_u:
                    side = 1.0 if d_prev >= 0.0 else -1.0
                    sp.x = ix + wnx * side * (half + 0.002)
                    sp.y = iy + wny * side * (half + 0.002)
                    vn = sp.vx * (wnx * side) + sp.vy * (wny * side)
                    if vn < 0.0:
                        sp.vx -= vn * (wnx * side)
                        sp.vy -= vn * (wny * side)

            u = clamp(((sp.x - ax) * wx + (sp.y - ay) * wy) / wlen2, 0.0, 1.0)
            qx = ax + u * wx
            qy = ay + u * wy
            dx = sp.x - qx
            dy = sp.y - qy
            dist = math.hypot(dx, dy)
            if dist < half:
                if dist < 1e-6:
                    side = 1.0 if d_prev >= 0.0 else -1.0
                    nx, ny = wnx * side, wny * side
                else:
                    nx, ny = dx / dist, dy / dist
                    if abs(d_prev) > 0.004 and (nx * wnx + ny * wny) * d_prev < 0.0 and 0.0 < u < 1.0:
                        side = 1.0 if d_prev >= 0.0 else -1.0
                        nx, ny = wnx * side, wny * side
                sp.x = qx + nx * (half + 0.0015)
                sp.y = qy + ny * (half + 0.0015)
                vn = sp.vx * nx + sp.vy * ny
                if vn < 0.0:
                    sp.vx -= vn * nx
                    sp.vy -= vn * ny
                g = getattr(sp, "_ground", None)
                if isinstance(g, dict) and g.get("bout") == "run" and "heading" in g:
                    gap = self.trials["maze_gap"]
                    if getattr(sp, "_maze_knows", False) or getattr(sp, "role", "") == "scout":
                        want = math.atan2(gap["y"] - sp.y, gap["x"] - sp.x)
                    else:
                        t1 = math.atan2(ty, tx)
                        t2 = t1 + math.pi
                        d1 = abs(((t1 - g["heading"] + math.pi) % (2.0 * math.pi)) - math.pi)
                        d2 = abs(((t2 - g["heading"] + math.pi) % (2.0 * math.pi)) - math.pi)
                        want = t1 if d1 <= d2 else t2
                    g["heading"] = want

    def _maze_block(self, ox, oy, nx, ny, z, sp=None):
        if not self.trials.get("maze"):
            return nx, ny
        if sp is not None:
            sp.x, sp.y = nx, ny
            self._enforce_maze_walls(sp, ox, oy)
            return sp.x, sp.y
        return nx, ny

    def _assign_roles(self):
        adults = [s for s in self.specimens.values() if s.alive and s.life_stage == "adult"]
        if not (self.swarm_enabled or self.trials.get("roles_enabled") or self.trials.get("maze")):
            for s in adults:
                s.role = ""
            return
        order = ["scout", "forager", "forager", "caretaker"]
        for i, s in enumerate(sorted(adults, key=lambda q: q.id)):
            if not getattr(s, "role", ""):
                s.role = order[i % len(order)]
        # evolution of roles: a scout that found hidden nectar becomes a forager recruiter sometimes
        if len(adults) >= 3 and not any(getattr(s, "role", "") == "caretaker" for s in adults):
            adults[-1].role = "caretaker"

    def _trial_steer(self, sp):
        """Return (heading, strength) for grounded trial behaviour, or None."""
        t = self.trials
        now = time.time()
        if t["danger"]:
            dz = t["danger_zone"]
            d = math.hypot(sp.x - dz["x"], sp.y - dz["y"])
            if getattr(sp, "danger_memory", False) and d < dz["r"] + 0.07:
                return math.atan2(sp.y - dz["y"], sp.x - dz["x"]), 1.0
        if t["maze"] and sp.behavior == "walking":
            hn = t["hidden_nectar"]
            knows = getattr(sp, "_maze_knows", False)
            role = getattr(sp, "role", "")
            if knows or role == "forager" and self._swarm_knows_maze():
                gap = t["maze_gap"]
                south = sp.y < t["maze_walls"][0]["y1"]
                if south and abs(sp.x - gap["x"]) > 0.05:
                    return math.atan2(gap["y"] - 0.06 - sp.y, gap["x"] - sp.x), 0.9
                return math.atan2(hn["y"] - sp.y, hn["x"] - sp.x), 0.9
        if now < t["reward_until"] or getattr(sp, "_cue_assoc", 0.0) > 0.25:
            zone = t["reward_zone"] or ("light" if t["light_cue"] else ("sound" if t["sound_cue"] else ""))
            cue_on = (zone == "light" and t["light_cue"]) or (zone == "sound" and t["sound_cue"])
            if zone and cue_on:
                z = t["light_zone"] if zone == "light" else t["sound_zone"]
                smart = 1.0 if sp.brain_tier != "bio_138k" else 0.55
                strength = clamp(getattr(sp, "_cue_assoc", 0.0) * 1.2 * smart + (0.25 if now < t["reward_until"] else 0.0), 0.0, 1.0)
                if strength > 0.15:
                    return math.atan2(z["y"] - sp.y, z["x"] - sp.x), strength
        if getattr(sp, "role", "") == "caretaker":
            kids = [s for s in self.specimens.values() if s.life_stage in ("egg", "larva", "pupa")]
            if kids:
                k = kids[0]
                if math.hypot(sp.x - k.x, sp.y - k.y) > 0.08:
                    return math.atan2(k.y - sp.y, k.x - sp.x), 0.6
        return None

    def _swarm_knows_maze(self) -> bool:
        return any(getattr(s, "_maze_knows", False) for s in self.specimens.values())

    def _step_trials(self, dt_real: float):
        t = self.trials
        now = time.time()
        self._assign_roles()
        # airborne steering toward maze gap / cue is done by nudging velocity
        for sp in self.specimens.values():
            if not sp.alive or sp.life_stage != "adult":
                continue
            if t["maze"]:
                hn = t["hidden_nectar"]
                if math.hypot(sp.x - hn["x"], sp.y - hn["y"]) < 0.075 and sp.z < 0.05:
                    if not getattr(sp, "_maze_counted", False):
                        sp._maze_counted = True
                        t["maze_solves"] += 1
                        ft = now - (t["maze_started"] or now)
                        self._maze_find_times.append(ft)
                        t["avg_find_time_s"] = sum(self._maze_find_times) / len(self._maze_find_times)
                        sp._maze_knows = True
                        self._log(f"{sp.name} прошла лабиринт и нашла скрытый нектар за {ft:.1f} с.")
                        if self.swarm_enabled or getattr(sp, "role", "") in ("scout", "forager"):
                            for other in self.specimens.values():
                                if other.id != sp.id and other.alive and other.life_stage == "adult":
                                    other._maze_knows = True
                            self.swarm_state["broadcasts"] = int(self.swarm_state.get("broadcasts", 0)) + 1
                    hn["amount"] = clamp(hn["amount"] - 0.01 * dt_real)
                    sp.organs["gut_fill"] = clamp(sp.organs["gut_fill"] + 0.02 * dt_real)
                elif math.hypot(sp.x - hn["x"], sp.y - hn["y"]) > 0.16:
                    sp._maze_counted = False
                hn["x"] = self.food["x"]
                hn["y"] = self.food["y"]
                hn["z"] = self.food["z"]
                self._enforce_maze_walls(sp)
            if t["danger"]:
                dz = t["danger_zone"]
                d = math.hypot(sp.x - dz["x"], sp.y - dz["y"])
                if d < dz["r"]:
                    if not getattr(sp, "danger_memory", False):
                        sp.danger_memory = True
                        sp._danger_learned_self = True
                        self._log(f"{sp.name} попала в опасную зону и запомнила её (STDP избегание).")
                    sp.organs["toxicity"] = clamp(sp.organs.get("toxicity", 0.0) + 0.010 * dt_real)
                    # escape
                    away = math.atan2(sp.y - dz["y"], sp.x - dz["x"])
                    sp.vx += math.cos(away) * 0.35 * dt_real * 4.0
                    sp.vy += math.sin(away) * 0.35 * dt_real * 4.0
                    if sp.wing_hz < 100.0 and self._can_sustain_flight(sp):
                        sp.wing_hz = 200.0
                        sp.vz = max(sp.vz, 0.12)
                elif getattr(sp, "danger_memory", False) and d < dz["r"] + 0.06 and sp.wing_hz >= 100.0:
                    away = math.atan2(sp.y - dz["y"], sp.x - dz["x"])
                    sp.vx += math.cos(away) * 0.25
                    sp.vy += math.sin(away) * 0.25
            # operant approach success
            zone = t["reward_zone"]
            if zone and now < t["reward_until"]:
                z = t["light_zone"] if zone == "light" else t["sound_zone"]
                if math.hypot(sp.x - z["x"], sp.y - z["y"]) < z["r"]:
                    if not getattr(sp, "_reward_visit", False):
                        sp._reward_visit = True
                        sp.hormones["dopamine"] = clamp(sp.hormones["dopamine"] + 0.30)
                        sp._cue_assoc = clamp(getattr(sp, "_cue_assoc", 0.0) + 0.22, 0.0, 1.0)
                        t["operant_success"] += 1
                else:
                    sp._reward_visit = False
            # airborne cue attraction
            if sp.wing_hz >= 100.0 and getattr(sp, "_cue_assoc", 0.0) > 0.2:
                zone2 = "light" if t["light_cue"] else ("sound" if t["sound_cue"] else "")
                if zone2:
                    z = t["light_zone"] if zone2 == "light" else t["sound_zone"]
                    k = 0.35 * getattr(sp, "_cue_assoc", 0.0) * (1.0 if sp.brain_tier != "bio_138k" else 0.5)
                    sp.vx += (z["x"] - sp.x) * k * dt_real * 3.0
                    sp.vy += (z["y"] - sp.y) * k * dt_real * 3.0
            if sp.wing_hz >= 100.0 and t["maze"] and (getattr(sp, "_maze_knows", False)):
                hn = t["hidden_nectar"]
                sp.vx += (hn["x"] - sp.x) * 0.25 * dt_real * 2.0
                sp.vy += (hn["y"] - sp.y) * 0.25 * dt_real * 2.0

        # cultural transmission: offspring inherit parental danger memory; swarm shares it
        carriers = [s for s in self.specimens.values() if getattr(s, "danger_memory", False)]
        if carriers:
            names = {s.name for s in carriers}
            for sp in self.specimens.values():
                if getattr(sp, "danger_memory", False):
                    continue
                parents = sp.parents or []
                if any(p in names for p in parents):
                    sp.danger_memory = True
                    sp._danger_learned_self = False
                    t["cultural_transmissions"] += 1
                    self._log(f"Культурная передача: {sp.name} получила память об опасной зоне от родителей.")
                elif self.swarm_enabled and sp.alive and sp.life_stage == "adult":
                    near = any(math.hypot(c.x - sp.x, c.y - sp.y) < 0.25 for c in carriers if c.alive)
                    if near and random.random() < 0.08 * dt_real * 10.0:
                        sp.danger_memory = True
                        sp._danger_learned_self = False
                        t["cultural_transmissions"] += 1
        f2 = [s for s in self.specimens.values() if s.generation >= 2 and s.alive]
        if f2:
            dz = t["danger_zone"]
            good = 0
            for s in f2:
                outside = math.hypot(s.x - dz["x"], s.y - dz["y"]) >= dz["r"]
                if getattr(s, "danger_memory", False) and outside:
                    good += 1
                elif not t["danger"] and getattr(s, "danger_memory", False):
                    good += 1
            t["f2_avoidance_rate"] = 100.0 * good / len(f2)
        else:
            t["f2_avoidance_rate"] = 0.0

    def _smooth_wall_avoidance(self, dt_real: float):
        """GB196_WALL: anticipatory steering near the glass wall, ceiling and floor.
        Within margin 0.08 the outward velocity is blended into motion parallel to the
        wall (thigmotaxis) or a gentle inward turn. Position is eased back inside before
        a hard clamp, and yaw / velocity are rate limited so there is no bounce."""
        margin = 0.08
        ch_r = self.room.get("radius", 0.56)
        ch_h = self.room.get("h", 0.56)
        wall_r = FLY_CENTER_LIMIT
        dt = max(1e-3, dt_real)
        k_blend = 1.0 - math.exp(-6.0 * dt)
        max_turn = 1.6 * dt

        def adiff(a, b):
            return (a - b + math.pi) % (2.0 * math.pi) - math.pi

        for sp in self.specimens.values():
            if not sp.alive or sp.life_stage != "adult":
                continue
            prev_yaw = getattr(sp, "_smooth_yaw_prev", sp.yaw)
            is_stationary = (sp.wing_hz < 50.0 and (
                sp.behavior in ("resting", "grooming", "feeding", "drinking", "mating")
                or (math.hypot(sp.vx, sp.vy) < 0.004 and abs(((sp.yaw - prev_yaw + math.pi) % (2.0 * math.pi)) - math.pi) < 1e-4)
            ))
            cx, cy = sp.x - 0.5, sp.y - 0.5
            rc = math.hypot(cx, cy)
            if rc > wall_r - margin and rc > 1e-6:
                nx, ny = cx / rc, cy / rc
                closeness = min(1.0, max(0.0, (rc - (wall_r - margin)) / margin))
                vn = sp.vx * nx + sp.vy * ny
                tx, ty = -ny, nx
                vt = sp.vx * tx + sp.vy * ty
                if abs(vt) < 0.02:
                    side = 1.0 if math.cos(sp.yaw) * tx + math.sin(sp.yaw) * ty >= 0.0 else -1.0
                    vt = side * 0.05
                out = max(0.0, vn)
                new_vn = vn - out * closeness * k_blend
                if closeness > 0.55:
                    new_vn -= 0.03 * ((closeness - 0.55) / 0.45) * k_blend
                blend = min(1.0, 0.35 + 0.65 * closeness)
                sp.vx = sp.vx + ((new_vn * nx + vt * tx) - sp.vx) * blend
                sp.vy = sp.vy + ((new_vn * ny + vt * ty) - sp.vy) * blend
                tangent = math.atan2(ty, tx)
                other = tangent + math.pi
                want = tangent if abs(adiff(tangent, sp.yaw)) <= abs(adiff(other, sp.yaw)) else other
                if closeness > 0.72:
                    inward = math.atan2(-ny, -nx)
                    want = want + adiff(inward, want) * 0.35 * ((closeness - 0.72) / 0.28)
                if not is_stationary:
                    turn = adiff(want, sp.yaw) * closeness * min(1.0, 2.4 * dt)
                    sp.yaw += max(-max_turn, min(max_turn, turn))
                g = getattr(sp, "_ground", None)
                if isinstance(g, dict) and "heading" in g:
                    g["heading"] += max(-max_turn, min(max_turn, adiff(want, g["heading"]) * closeness * min(1.0, 2.4 * dt)))
                safe = wall_r - 0.010
                if rc > safe:
                    eased = rc + (safe - rc) * min(1.0, 8.0 * dt)
                    sp.x = 0.5 + nx * eased
                    sp.y = 0.5 + ny * eased
            ceil = ch_h - 0.03
            if sp.z > ceil - margin and sp.vz > 0.0:
                c = min(1.0, (sp.z - (ceil - margin)) / margin)
                sp.vz *= max(0.0, 1.0 - c * k_blend)
            if sp.z > ceil - 0.012:
                sp.z += ((ceil - 0.012) - sp.z) * min(1.0, 6.0 * dt)
                if sp.vz > 0.0:
                    sp.vz *= 0.5
            if sp.wing_hz >= 60.0 and 0.02 < sp.z < margin and sp.vz < 0.0 and sp.behavior in ("flying", "foraging", "courting", "hovering_near_user"):
                c = min(1.0, (margin - sp.z) / margin)
                sp.vz *= max(0.0, 1.0 - 0.45 * c * k_blend)
            dyaw = adiff(sp.yaw, prev_yaw)
            lim = 2.4 * dt
            if abs(dyaw) > lim:
                sp.yaw = prev_yaw + max(-lim, min(lim, dyaw))
            sp._smooth_yaw_prev = sp.yaw
            for attr, key in (("pitch", "_smooth_pitch_prev"), ("roll", "_smooth_roll_prev")):
                cur = float(getattr(sp, attr, 0.0) or 0.0)
                prev = getattr(sp, key, cur)
                blended = prev + (cur - prev) * min(1.0, 8.0 * dt)
                setattr(sp, attr, blended)
                setattr(sp, key, blended)
            pv = getattr(sp, "_prev_vel", None)
            if pv is not None:
                for ax in ("vx", "vy", "vz"):
                    cur = float(getattr(sp, ax, 0.0) or 0.0)
                    prev = float(pv.get(ax, cur))
                    mixed = prev + (cur - prev) * min(1.0, 10.0 * dt)
                    if prev * mixed < 0.0 and abs(prev) > 0.01:
                        mixed = prev * 0.45
                    setattr(sp, ax, mixed)
            sp._prev_vel = {"vx": sp.vx, "vy": sp.vy, "vz": getattr(sp, "vz", 0.0)}
            # Near the glass, drop the radial component so reported velocity cannot
            # flip in and out of the wall every tick.
            cx, cy = sp.x - 0.5, sp.y - 0.5
            rc = math.hypot(cx, cy)
            if rc > wall_r - margin and rc > 1e-6:
                nx, ny = cx / rc, cy / rc
                vn = sp.vx * nx + sp.vy * ny
                if vn > 0.0 or rc > wall_r - 0.02:
                    sp.vx -= vn * nx
                    sp.vy -= vn * ny

    def _block_feeding_bout(self, sp) -> bool:
        return time.time() < getattr(sp, "_no_feed_until", 0.0)

    # ------------------------------------------------------------------
    # GB196_BACKEND: satiety, dispersion, stimuli reactions, brain lab
    # ------------------------------------------------------------------
    def _is_sated(self, sp) -> bool:
        if time.time() < getattr(sp, "_no_feed_until", 0.0):
            return True
        if getattr(sp, "_force_feed_until", 0.0) > time.time():
            return False
        gut = float(sp.organs.get("gut_fill", 0.0) or 0.0)
        hunger = float(sp.hormones.get("akh_hunger", 0.5) or 0.0)
        return gut > 0.55 or (hunger < 0.35 and gut > 0.30)

    def _feeding_slots_free(self, sp) -> bool:
        if sp.behavior == "feeding":
            return True
        n = sum(1 for o in self.specimens.values() if o.id != sp.id and o.alive and o.behavior == "feeding")
        return n < 2

    def _leave_food_dish(self, sp, now):
        fx, fy = self.food["x"], self.food["y"]
        away = math.atan2(sp.y - fy, sp.x - fx) if math.hypot(sp.x - fx, sp.y - fy) > 1e-4 else random.uniform(0, 2 * math.pi)
        away += random.uniform(-0.7, 0.7)
        # Prefer heading toward the chamber wall (thigmotaxis) if the wall is roughly away from food
        wx, wy = sp.x - 0.5, sp.y - 0.5
        if math.hypot(wx, wy) > 0.05:
            wall_ang = math.atan2(wy, wx)
            diff = (wall_ang - away + math.pi) % (2 * math.pi) - math.pi
            if abs(diff) < 1.2:
                away += diff * 0.6
        sp._ground = {"bout": "run", "mode": "walk", "start": now, "until": now + random.uniform(1.4, 2.6),
                      "heading": away, "curve": random.uniform(-0.4, 0.4), "speed": random.uniform(0.11, 0.16)}
        sp.behavior = "walking"
        sp.proboscis_ext = 0.0
        sp.wing_hz = 0.0
        sp._disperse_until = now + random.uniform(6.0, 12.0)
        # Occasional short flight away from the dish after a meal
        if random.random() < 0.30 and self._can_sustain_flight(sp):
            sp._short_flight_until = now + random.uniform(1.2, 2.4)
            sp._short_flight_heading = away

    def move_dish(self, kind: str, x: float, y: float) -> dict:
        x = clamp(float(x), 0.08, 0.92)
        y = clamp(float(y), 0.08, 0.92)
        tgt = self.water if kind == "water" else self.food
        tgt["x"] = round(x, 4)
        tgt["y"] = round(y, 4)
        return {"food": dict(self.food), "water": dict(self.water)}

    def brain_experiment(self, action: str, target: str, on=None) -> dict:
        now = time.time()
        ex = self.brain_exp
        b = self.brain
        if action == "stimulate":
            dur = {"sugar": 9.0, "escape": 3.0, "walk": 6.0, "groom": 7.0, "dopamine": 8.0}.get(target, 6.0)
            ex["stim"][target] = now + dur
            b.lab_stim[target] = now + dur
            if target == "sugar":
                fly = self.get_active()
                if fly and fly.alive and fly.life_stage == "adult":
                    fly._force_feed_until = now + dur
                    fly._no_feed_until = 0.0
                    fly._feed_bout_start = None
            self._log("Оптогенетика: стимуляция " + {"sugar": "сахарных GRN и MN9 (хоботок)", "escape": "гигантского волокна GF (бегство)", "walk": "P9 / DNp09 (ходьба)", "groom": "aDN (чистка)", "dopamine": "PAM DAN (дофамин, награда)"}.get(target, target))
        elif action == "ablate":
            cur = target in ex["ablate"]
            want = (not cur) if on is None else bool(on)
            if want:
                ex["ablate"].add(target)
            else:
                ex["ablate"].discard(target)
            b.lab_ablate = set(ex["ablate"])
            self._log("Блокада " + target + (": включена" if want else ": снята"))
        elif action == "reset":
            ex["stim"].clear()
            ex["ablate"].clear()
            b.lab_stim.clear()
            b.lab_ablate = set()
            for sp in self.specimens.values():
                sp._force_feed_until = 0.0
            self._log("Сброс мозга: все стимуляции и блокады сняты.")
        return self.brain_exp_public()

    def brain_exp_public(self) -> dict:
        now = time.time()
        ex = getattr(self, "brain_exp", {"stim": {}, "ablate": set()})
        return {
            "stim": sorted([k for k, v in ex["stim"].items() if v > now]),
            "ablate": sorted(ex["ablate"]),
            "rates": {k: self.brain.region_rates_hz.get(k, 0.0) for k in ("sugar_grn", "mn9_proboscis", "region_descending", "dn_forward", "groom_dn", "nt_dopamine", "region_optic", "olfactory_left", "region_mushroom_body", "region_central_complex")},
        }

    def _gb196_post_step(self, dt_real: float):
        now = time.time()
        if not hasattr(self, "brain_exp"):
            self.brain_exp = {"stim": {}, "ablate": set()}
        ex = self.brain_exp
        for k in [k for k, v in ex["stim"].items() if v <= now]:
            ex["stim"].pop(k, None)
        stim_on = set(ex["stim"].keys())
        abl = ex["ablate"]
        t = self.trials

        # Sound cue onset: Johnston organ startle burst
        snd = bool(t.get("sound_cue"))
        if snd and not getattr(self, "_sound_prev", False):
            self._sound_startle_until = now + 1.6
            self._sound_pulse_started = now
        self._sound_prev = snd

        feeders = [s for s in self.specimens.values() if s.alive and s.life_stage == "adult" and s.behavior == "feeding"]
        if len(feeders) > 2:
            for s in feeders[2:]:
                s._no_feed_until = now + random.uniform(8.0, 14.0)
                s._feed_bout_start = None
                self._leave_food_dish(s, now)

        for sp in self.specimens.values():
            if not sp.alive or sp.life_stage != "adult":
                continue
            on_surface = self.is_on_solid_surface(sp)

            # Short post-meal flight
            if getattr(sp, "_short_flight_until", 0.0) > now and self._can_sustain_flight(sp) and "flight" not in abl:
                hdg = getattr(sp, "_short_flight_heading", sp.yaw)
                sp.behavior = "flying"
                sp.wing_hz = 205.0
                sp.z = max(sp.z, 0.0) + 0.10 * dt_real * 3.0
                sp.z = min(sp.z, 0.22)
                sp.x = clamp(sp.x + math.cos(hdg) * 0.22 * dt_real, 0.05, 0.95)
                sp.y = clamp(sp.y + math.sin(hdg) * 0.22 * dt_real, 0.05, 0.95)
                sp.yaw = hdg
                continue

            # Brain lab experiments on the active specimen (and visible on all for clarity)
            if "sugar" in stim_on and "gng" not in abl:
                sp._short_flight_until = 0.0
                fx, fy, fz = self.food["x"], self.food["y"], self.food["z"]
                d = math.hypot(fx - sp.x, fy - sp.y)
                if d > 0.085 and sp.z > fz + 0.025:
                    sp.z = max(fz + 0.02, sp.z - 0.32 * dt_real)
                    sp.vz = min(getattr(sp, "vz", 0.0), -0.04)
                if d > 0.085:
                    ang = math.atan2(fy - sp.y, fx - sp.x)
                    step = min(d - 0.04, 0.20 * dt_real)
                    sp.x += math.cos(ang) * step
                    sp.y += math.sin(ang) * step
                    sp.yaw = ang
                    if on_surface:
                        sp.behavior = "walking"
                        sp.wing_hz = 0.0
                else:
                    sp.z = fz
                    sp.behavior = "feeding"
                    sp.wing_hz = 0.0
                    sp.vz = 0.0
                    sp.proboscis_ext = clamp(sp.proboscis_ext + 4.0 * dt_real, 0.0, 1.0)
                    sp.vx = sp.vy = 0.0
                    sp._force_feed_until = max(getattr(sp, "_force_feed_until", 0.0), now + 2.0)
                on_surface = self.is_on_solid_surface(sp)
            if "escape" in stim_on and "flight" not in abl and self._can_sustain_flight(sp):
                sp.behavior = "flying"
                sp.wing_hz = 220.0
                sp.z = min(0.48, sp.z + 0.55 * dt_real)
                sp.x = clamp(sp.x + math.cos(sp.yaw) * 0.45 * dt_real, 0.05, 0.95)
                sp.y = clamp(sp.y + math.sin(sp.yaw) * 0.45 * dt_real, 0.05, 0.95)
                continue
            if "walk" in stim_on and on_surface:
                sp.behavior = "walking"
                sp.wing_hz = 0.0
                sp.x = clamp(sp.x + math.cos(sp.yaw) * 0.13 * dt_real, 0.05, 0.95)
                sp.y = clamp(sp.y + math.sin(sp.yaw) * 0.13 * dt_real, 0.05, 0.95)
                self._snap_ground_height(sp)
            if "groom" in stim_on and on_surface:
                sp.behavior = "grooming"
                sp.wing_hz = 0.0
                sp.vx = sp.vy = 0.0
            if "dopamine" in stim_on:
                sp.hormones["dopamine"] = clamp(sp.hormones["dopamine"] + 0.4 * dt_real)
            if "gng" in abl and sp.behavior in ("feeding", "drinking"):
                sp.behavior = "walking"
                sp.proboscis_ext = 0.0
                sp._no_feed_until = now + 2.0
            if "flight" in abl and not on_surface and sp.z > 0.03:
                sp.wing_hz = 0.0
                sp.behavior = "falling"
                sp.z = max(0.0, sp.z - 0.6 * dt_real)
                if sp.z <= 0.0:
                    sp.behavior = "walking"

            # Danger zone: nociceptive escape (Giant Fiber + PPL1) and avoidance memory
            if t.get("danger"):
                dz = t["danger_zone"]
                d = math.hypot(sp.x - dz["x"], sp.y - dz["y"])
                aware = dz["r"] + (0.16 if getattr(sp, "danger_memory", False) else 0.07)
                if d < dz["r"]:
                    sp.danger_memory = True
                if d < aware:
                    away = math.atan2(sp.y - dz["y"], sp.x - dz["x"]) if d > 1e-4 else random.uniform(0, 6.28)
                    sp._escape_flash_until = now + 0.6
                    if d < dz["r"] + 0.02 and self._can_sustain_flight(sp) and "flight" not in abl and random.random() < 0.9:
                        sp.behavior = "flying"
                        sp.wing_hz = 225.0
                        sp.z = min(0.46, max(sp.z, 0.02) + 0.42 * dt_real)
                        sp.x = clamp(sp.x + math.cos(away) * 0.55 * dt_real, 0.05, 0.95)
                        sp.y = clamp(sp.y + math.sin(away) * 0.55 * dt_real, 0.05, 0.95)
                    else:
                        sp.behavior = "walking"
                        sp.wing_hz = 0.0
                        sp.x = clamp(sp.x + math.cos(away) * 0.24 * dt_real, 0.05, 0.95)
                        sp.y = clamp(sp.y + math.sin(away) * 0.24 * dt_real, 0.05, 0.95)
                        if self.is_on_solid_surface(sp):
                            self._snap_ground_height(sp)
                    sp.yaw = away
                    sp._ground = None
                    on_surface = self.is_on_solid_surface(sp)

            # Sound / vibration: startle jump or freeze, then scatter away from the source
            if snd:
                sz = t["sound_zone"]
                away = math.atan2(sp.y - sz["y"], sp.x - sz["x"])
                if now < getattr(self, "_sound_startle_until", 0.0):
                    mode = hash(sp.id) % 3
                    if mode == 0 and self._can_sustain_flight(sp) and "flight" not in abl:
                        sp.behavior = "flying"
                        sp.wing_hz = 220.0
                        sp.z = min(0.42, sp.z + 0.5 * dt_real)
                    else:
                        sp.behavior = "resting"  # freezing
                        sp.wing_hz = 0.0
                        sp.vx = sp.vy = 0.0
                    sp._ground = None
                else:
                    sp.x = clamp(sp.x + math.cos(away) * 0.16 * dt_real, 0.05, 0.95)
                    sp.y = clamp(sp.y + math.sin(away) * 0.16 * dt_real, 0.05, 0.95)
                    sp.yaw = away
                    if sp.wing_hz < 100.0:
                        sp.behavior = "walking"
                        if self.is_on_solid_surface(sp):
                            self._snap_ground_height(sp)
                    sp._ground = None
                on_surface = self.is_on_solid_surface(sp)

            # Light: positive phototaxis toward the light zone (unless optic lobes silenced)
            if t.get("light_cue") and "vision" not in abl and not t.get("danger") and not snd:
                lz = t["light_zone"]
                d = math.hypot(lz["x"] - sp.x, lz["y"] - sp.y)
                if d > lz["r"] * 0.55:
                    ang = math.atan2(lz["y"] - sp.y, lz["x"] - sp.x)
                    if sp.wing_hz >= 100.0 or (d > 0.35 and self._can_sustain_flight(sp) and "flight" not in abl and sp.behavior != "feeding"):
                        sp.behavior = "flying"
                        sp.wing_hz = max(sp.wing_hz, 200.0)
                        sp.z = sp.z + (0.16 - sp.z) * min(1.0, 2.0 * dt_real)
                        sp.x += math.cos(ang) * 0.26 * dt_real
                        sp.y += math.sin(ang) * 0.26 * dt_real
                    elif sp.behavior not in ("feeding", "drinking"):
                        sp.behavior = "walking"
                        sp.wing_hz = 0.0
                        sp.x += math.cos(ang) * 0.12 * dt_real
                        sp.y += math.sin(ang) * 0.12 * dt_real
                        if self.is_on_solid_surface(sp):
                            self._snap_ground_height(sp)
                    sp.yaw = ang
                    sp._ground = None
                    on_surface = self.is_on_solid_surface(sp)

            # Ground invariant: a fly standing on a support has folded wings and uses its legs
            if on_surface and sp.behavior in ("foraging", "courting", "hovering_near_user"):
                if sp.behavior == "foraging":
                    sp.behavior = "walking"
                sp.wing_hz = 0.0
            if on_surface and sp.behavior in ("walking", "resting", "grooming", "feeding", "drinking", "mating", "courting"):
                sp.wing_hz = 0.0
            if on_surface and sp.behavior == "flying" and sp.z <= 0.03 and getattr(sp, "_short_flight_until", 0.0) <= now:
                sp.wing_hz = 0.0
                sp.behavior = "walking"

        # Sated flies that drifted onto the food dish walk off it
        for sp in self.specimens.values():
            if not sp.alive or sp.life_stage != "adult" or sp.behavior in ("feeding", "flying"):
                continue
            if self._is_sated(sp) and math.hypot(sp.x - self.food["x"], sp.y - self.food["y"]) < 0.075 and "sugar" not in stim_on:
                g = getattr(sp, "_ground", None)
                if g is None or g.get("bout") != "run" or now > getattr(sp, "_disperse_until", 0.0) - 4.0:
                    self._leave_food_dish(sp, now)



    def _clamp_inside_glass(self):
        """Final unbreakable hard guard: enforce interior glass divider walls, pedestal column, and outer glass rim."""
        lim = FLY_CENTER_LIMIT
        px, py, pz = self.perch["x"], self.perch["y"], self.perch["z"]
        ped_hit_r = self.perch["pedestal_radius"] + 0.048
        ped_top = pz - self.perch["thickness"]
        for sp in self.specimens.values():
            if not sp.alive or sp.life_stage != "adult":
                continue
            for _ in range(3):
                self._enforce_maze_walls(sp)
                if sp.z < ped_top:
                    dxp, dyp = sp.x - px, sp.y - py
                    dp = math.hypot(dxp, dyp)
                    if dp < ped_hit_r:
                        nx, ny = (1.0, 0.0) if dp < 1e-6 else (dxp / dp, dyp / dp)
                        sp.x = px + nx * (ped_hit_r + 0.002)
                        sp.y = py + ny * (ped_hit_r + 0.002)
                        vn = sp.vx * nx + sp.vy * ny
                        if vn < 0.0:
                            sp.vx -= vn * nx
                            sp.vy -= vn * ny
                cx, cy = sp.x - 0.5, sp.y - 0.5
                rc = math.hypot(cx, cy)
                if rc > lim and rc > 1e-9:
                    nx, ny = cx / rc, cy / rc
                    sp.x = 0.5 + nx * lim
                    sp.y = 0.5 + ny * lim
                    vn = sp.vx * nx + sp.vy * ny
                    if vn > 0.0:
                        sp.vx -= vn * nx
                        sp.vy -= vn * ny
                elif rc > lim - 0.012 and rc > 1e-9:
                    nx, ny = cx / rc, cy / rc
                    vn = sp.vx * nx + sp.vy * ny
                    if vn > 0.0:
                        sp.vx -= vn * nx
                        sp.vy -= vn * ny

    def tick(self):
        with self.lock:
            now = time.time()
            dt_real = min(0.35, max(0.02, now - self.last_tick_ts))
            self.last_tick_ts = now

            if self.auto_supply:
                if self.food["amount"] < 0.85:
                    self.food["amount"] = clamp(self.food["amount"] + 0.12 * dt_real, 0.0, 1.0)
                if self.water["amount"] < 0.85:
                    self.water["amount"] = clamp(self.water["amount"] + 0.12 * dt_real, 0.0, 1.0)

            for _sp in self.specimens.values():
                _sp._prev_tick_x = _sp.x
                _sp._prev_tick_y = _sp.y
            active = self.get_active()

            # 1. Spiking brain runs asynchronously in brain_worker (decoupled from body kinematics).
            #    Fallback: if the brain thread is not running, step it inline.
            if not getattr(self, "brain_async", False) and active.alive:
                sensory = self._compute_sensory(active)
                ai_mod = None
                if active.mode == "sentient" and active.ai_enabled:
                    ai_mod = {
                        "intention": active.ai_intention,
                        "strength": active.ai_strength,
                        "cortex_boost": active.ai_cortex_boost,
                        "dopamine_reward": active.ai_dopamine_reward,
                    }
                    # Decay one-shot dopamine reward pulse
                    active.ai_dopamine_reward *= 0.85
                # mega_5m: one full 5M-cortex spiking step per tick keeps the batch well under 250 ms on CPU
                res = self.brain.step_batch(
                    1 if active.brain_tier == "mega_5m" else 4, sensory, active.hormones, ai_mod,
                    biology_only=(active.brain_tier == "bio_138k"),
                    brain_tier=active.brain_tier,
                    synaptic_integrity=active.cells["synaptic_integrity"],
                    pharma_effects=active.last_pharma_effects,
                )
                active.summary_fw_spikes = res["fw_spikes"]
                active.summary_ctx_spikes = res["ctx_spikes"]
            elif not getattr(self, "brain_async", False):
                self.brain.flatline()
                active.summary_fw_spikes = 0
                active.summary_ctx_spikes = 0

            # 2. Step physiology, aging, PK/PD, death for ALL specimens in the room (pure biology, no scripted foraging)
            for sp in list(self.specimens.values()):
                was_alive = sp.alive
                rates = self.brain.region_rates_hz if sp.id == active.id else getattr(sp, "brain_rates", None)
                sp.oxygen_pct = self.oxygen_pct
                sp.step_physiology(dt_real, self.aging_speed, rates, diet_id=self.diet_id, metabolism=self.metabolism)
                if was_alive and not sp.alive:
                    self.death_count = getattr(self, "death_count", 0) + 1
                    self._log(f"{sp.name} умер{'ла' if sp.sex == 'female' else ''} ({sp.cause_of_death or 'причина не указана'}, {sp.death_age_days:.1f} дн.). Тело будет убрано автоуборкой, запись останется в журнале смертей.")
                    self._death_real_ts[sp.id] = now
                    self.death_log.append({
                        "id": sp.id,
                        "name": sp.name,
                        "sex": sp.sex,
                        "mode": sp.mode,
                        "n_neurons": TIER_NEURONS.get(getattr(sp, "brain_tier", "sentient_1m"), 1003639),
                        "generation": sp.generation,
                        "parents": list(sp.parents) if sp.parents else [],
                        "death_age_days": sp.death_age_days,
                        "cause_of_death": sp.cause_of_death,
                        "diet_id": self.diet_id,
                        "aging_speed": self.aging_speed,
                        "died_at": round(now, 2),
                        "organs": {k: round(float(v), 4) for k, v in sp.organs.items() if isinstance(v, (int, float))},
                        "cells": {k: round(float(v), 4) for k, v in sp.cells.items() if isinstance(v, (int, float))},
                        "removed_from_chamber": False,
                    })

            # 3. Step courtship, mating & offspring genetics + Swarm Intelligence
            self._step_courtship_and_repro(dt_real)
            self._step_swarm(dt_real)
            self._step_excretion(dt_real)
            self._step_corpse_cleanup(now)

            # 4. Step 3D locomotion for all specimens (100% brain-driven for adults; pure physical collisions only)
            for sp in self.specimens.values():
                r = self.brain.region_rates_hz if sp.id == active.id else (getattr(sp, "brain_rates", None) or {})
                c = self.brain.cortex_intent_scores if sp.id == active.id else {}
                self._step_locomotion(sp, dt_real, r, c)
            self._separate_flies()
            self._clamp_inside_glass()

    def step_brain_async(self):
        """Run one full spiking brain batch for the active specimen WITHOUT holding the world lock
        during the heavy compute, so body/flight kinematics keep integrating at a steady ~30 Hz."""
        with self.lock:
            active = self.get_active()
            aid = active.id
            active_alive = bool(active.alive)
            if not active_alive:
                self.brain.flatline()
                active.summary_fw_spikes = 0
                active.summary_ctx_spikes = 0
                active.brain_rates = {k: 0.0 for k in ("dn_forward", "dn_left", "dn_right", "mn9_proboscis", "groom_dn", "region_descending", "region_motor", "sugar_grn", "water_grn")}
            else:
                sensory = self._compute_sensory(active)
                ai_mod = None
                if active.mode == "sentient" and active.ai_enabled:
                    ai_mod = {
                        "intention": active.ai_intention,
                        "strength": active.ai_strength,
                        "cortex_boost": active.ai_cortex_boost,
                        "dopamine_reward": active.ai_dopamine_reward,
                    }
                    active.ai_dopamine_reward *= 0.85
                hormones = dict(active.hormones)
                tier = active.brain_tier
                syn = active.cells["synaptic_integrity"]
                pharma = dict(active.last_pharma_effects) if isinstance(active.last_pharma_effects, dict) else active.last_pharma_effects
        if active_alive:
            res = self.brain.step_batch(
                1 if tier == "mega_5m" else 4, sensory, hormones, ai_mod,
                biology_only=(tier == "bio_138k"),
                brain_tier=tier,
                synaptic_integrity=syn,
                pharma_effects=pharma,
            )
        with self.lock:
            if active_alive:
                sp = self.specimens.get(aid)
                if sp is not None and sp.alive:
                    sp.summary_fw_spikes = res["fw_spikes"]
                    sp.summary_ctx_spikes = res["ctx_spikes"]
                    sp.brain_rates = dict(self.brain.region_rates_hz)
            colony_jobs = []
            for idx_c, sp_c in enumerate(self.specimens.values()):
                if sp_c.id == aid or not sp_c.alive or sp_c.life_stage != "adult":
                    continue
                if getattr(sp_c, "_fw_state", None) is None:
                    sp_c._fw_state = self.brain.create_fly_state(seed=idx_c + 1)
                c_pharma = dict(sp_c.last_pharma_effects) if isinstance(sp_c.last_pharma_effects, dict) else {}
                colony_jobs.append((sp_c.id, sp_c._fw_state, self._compute_sensory(sp_c), dict(sp_c.hormones), float(sp_c.cells["synaptic_integrity"]), sp_c.brain_tier, c_pharma))
        colony_results = []
        for cid, cst, csen, chorm, cint, ctier, cph in colony_jobs:
            crates = self.brain.step_fly_connectome(cst, csen, chorm, n_steps=4, synaptic_integrity=cint, brain_tier=ctier, pharma_effects=cph)
            colony_results.append((cid, crates, int(cst.get("fw_spikes", 0)), int(cst.get("ctx_spikes", 0))))
        if colony_results:
            with self.lock:
                for cid, crates, cfw, cctx in colony_results:
                    sp_c = self.specimens.get(cid)
                    if sp_c is not None and sp_c.alive:
                        sp_c.brain_rates = crates
                        sp_c.summary_fw_spikes = cfw
                        sp_c.summary_ctx_spikes = cctx

    def save_snapshot(self, path: str):
        try:
            with self.lock:
                snap = {
                    "saved_at": round(time.time(), 2),
                    "active_id": self.active_id,
                    "swarm_enabled": bool(self.swarm_enabled),
                    "food": dict(self.food),
                    "water": dict(self.water),
                    "aging_speed": float(self.aging_speed),
                    "diet_id": self.diet_id,
                    "trials": {
                        "maze": bool(self.trials.get("maze", False)),
                        "light_cue": bool(self.trials.get("light_cue", False)),
                        "sound_cue": bool(self.trials.get("sound_cue", False)),
                        "danger": bool(self.trials.get("danger", False)),
                    },
                    "specimens": [],
                }
                for sp in self.specimens.values():
                    snap["specimens"].append({
                        "id": sp.id, "name": sp.name, "sex": sp.sex, "mode": sp.mode,
                        "brain_tier": sp.brain_tier, "generation": sp.generation,
                        "parents": list(sp.parents or []),
                        "age_days": round(float(sp.age_days), 4),
                        "alive": bool(sp.alive),
                        "x": round(float(sp.x), 4), "y": round(float(sp.y), 4), "z": round(float(sp.z), 4),
                        "yaw": round(float(sp.yaw), 4),
                        "behavior": sp.behavior,
                        "organs": {k: round(float(v), 4) for k, v in sp.organs.items() if isinstance(v, (int, float))},
                        "cells": {k: round(float(v), 4) for k, v in sp.cells.items() if isinstance(v, (int, float))},
                    })
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snap, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        except Exception as e:
            print("save_snapshot error:", e)

    def load_snapshot(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                snap = json.load(f)
            specs_in = snap.get("specimens") or []
            if not specs_in:
                return False
            with self.lock:
                self.specimens.clear()
                max_num = 0
                for d in specs_in:
                    sid = str(d.get("id", "fly_1"))
                    try:
                        max_num = max(max_num, int(sid.split("_")[-1]))
                    except Exception:
                        pass
                    age = float(d.get("age_days", 12.0))
                    st = "egg" if age < 1.0 else ("larva" if age < 5.0 else ("pupa" if age < 9.0 else "adult"))
                    sp = FlySpecimen(
                        sid, d.get("name", sid), d.get("mode", "sentient"), d.get("sex", "female"),
                        generation=int(d.get("generation", 1)),
                        parents=d.get("parents") or [],
                        start_stage=st,
                    )
                    sp.brain_tier = d.get("brain_tier", "sentient_1m")
                    sp.age_days = age
                    sp.life_stage = sp._calc_life_stage()
                    sp.alive = bool(d.get("alive", True))
                    sp.x = float(d.get("x", 0.5))
                    sp.y = float(d.get("y", 0.5))
                    sp.z = float(d.get("z", 0.0))
                    sp.yaw = float(d.get("yaw", 0.0))
                    sp.behavior = d.get("behavior", "walking" if sp.life_stage == "adult" else sp.life_stage)
                    if isinstance(d.get("organs"), dict):
                        sp.organs.update(d["organs"])
                    if isinstance(d.get("cells"), dict):
                        sp.cells.update(d["cells"])
                    self.specimens[sid] = sp
                self._next_num = max(len(self.specimens) + 1, max_num + 1)
                if snap.get("active_id") in self.specimens:
                    self.active_id = snap["active_id"]
                else:
                    self.active_id = next(iter(self.specimens.keys()))
                self.swarm_enabled = bool(snap.get("swarm_enabled", False))
                if isinstance(snap.get("food"), dict):
                    self.food.update(snap["food"])
                if isinstance(snap.get("water"), dict):
                    self.water.update(snap["water"])
                tr = snap.get("trials") or {}
                for k in ("maze", "light_cue", "sound_cue", "danger"):
                    if k in tr:
                        self.trials[k] = bool(tr[k])
                alive_cnt = sum(1 for sp in self.specimens.values() if sp.alive)
                if alive_cnt == 0:
                    return False
                for sp in self.specimens.values():
                    sp.sync_stage_name()
                    if sp.life_stage != "adult":
                        sp.z = 0.0
                self._clamp_inside_glass()
            return True
        except Exception as e:
            print("load_snapshot error:", e)
            return False

    def seed_observable_colony(self):
        """Ensure a rich 10-specimen colony with 6 adults (grounded, healthy) + egg + L1 larva + L3 larva + pupa."""
        with self.lock:
            for dead_id in [k for k, v in list(self.specimens.items()) if not v.alive]:
                self.specimens.pop(dead_id, None)
            if not self.specimens:
                self._next_num = 1
        self.spawn_swarm(6)
        with self.lock:
            living_adults = [s for s in self.specimens.values() if s.alive and s.life_stage == "adult"]
            if living_adults and (self.active_id not in self.specimens or not self.specimens[self.active_id].alive):
                self.active_id = living_adults[0].id
            # Place seeded adults cleanly on the floor away from glass walls & pedestal
            adult_spots = [(0.26, 0.44), (0.30, 0.60), (0.68, 0.36), (0.72, 0.58), (0.28, 0.28), (0.66, 0.72)]
            for idx_a, sp_a in enumerate(list(self.specimens.values())):
                if sp_a.life_stage == "adult":
                    ax, ay = adult_spots[idx_a % len(adult_spots)]
                    sp_a.x, sp_a.y, sp_a.z = ax, ay, 0.0
                    sp_a.vx = sp_a.vy = sp_a.vz = 0.0
                    sp_a.wing_hz = 0.0
                    sp_a.behavior = "walking"
            stages = [
                ("egg", "female", 0.12, 0.30, 0.72),
                ("larva", "male", 1.18, 0.36, 0.76),
                ("larva", "female", 3.55, 0.44, 0.80),
                ("pupa", "male", 5.80, 0.24, 0.68),
            ]
            for st, sx, age, lx, ly in stages:
                sid = f"fly_{self._next_num}"
                self._next_num += 1
                sp = FlySpecimen(sid, sid, "sentient", sx, generation=2, parents=["fly_1", "fly_2"], start_stage=st)
                sp.age_days = age
                sp.life_stage = sp._calc_life_stage()
                sp.sync_stage_name()
                sp.x, sp.y, sp.z = lx, ly, 0.0
                sp.yaw = random.uniform(-math.pi, math.pi)
                sp.behavior = "crawling" if st == "larva" else st
                self.specimens[sid] = sp
            self._clamp_inside_glass()

    def get_state(self) -> dict:
        with self.lock:
            active = self.get_active()
            return {
                "ts": round(time.time(), 2),
                "uptime_s": round(time.time() - self.started_at, 1),
                "aging_speed": self.aging_speed,
                "oxygen_pct": round(self.oxygen_pct, 1),
                "diet_id": self.diet_id,
                "diet": DIET_PRESETS.get(self.diet_id, DIET_PRESETS["balanced"]),
                "diet_presets": list(DIET_PRESETS.values()),
                "metabolism_model": self.metabolism.metadata(),
                "swarm": dict(self.swarm_state),
                "active_id": active.id,
                "room": self.room,
                "fly": active.to_dict(include_trail=True),
                "specimens": [s.to_dict(include_trail=False) for s in self.specimens.values()],
                "food": dict(self.food),
                "water": dict(self.water),
                "auto_supply": self.auto_supply,
                "auto_clean": self.auto_clean,
                "death_log": list(self.death_log[-40:]),
                "death_count": int(getattr(self, "death_count", len(self.death_log))),
                "total_cleaned": self.total_cleaned,
                "frass": [{"id": d["id"], "x": d["x"], "y": d["y"], "z": d["z"], "size": d["size"], "opacity": d["opacity"], "color": d.get("color", "#c4a468")} for d in self.frass],
                "light": dict(self.light),
                "perch": dict(self.perch),
                "user_pos": dict(self.user_pos),
                "paused": bool(self.paused),
                "trials": self.trials_public(),
                "brain_exp": self.brain_exp_public() if hasattr(self, "brain_exp") else {"stim": [], "ablate": []},
                "sound_startle": bool(time.time() < getattr(self, "_sound_startle_until", 0.0)),
                "hormones": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in active.hormones.items()},
                "sensory": dict(active.last_sensory),
                "brain": self.brain.get_summary(),
                "ai": active.to_dict()["ai"],
                "preset_substances": [
                    {"key": k, "label": v["label"]} for k, v in PRESET_SUBSTANCES.items()
                ],
                "events": list(self.event_log)[-18:],
            }
