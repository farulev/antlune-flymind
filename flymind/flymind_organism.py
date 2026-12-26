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

MAX_SPECIMENS = 10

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
        px, py, pz = pos if pos else (random.uniform(0.30, 0.70), random.uniform(0.30, 0.70), random.uniform(0.18, 0.36))
        self.x = px
        self.y = py
        self.z = pz
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.yaw = random.uniform(-math.pi, math.pi)
        self.pitch = 0.0
        self.roll = 0.0
        self.wing_hz = 210.0
        self.proboscis_ext = 0.0
        self.leg_phase = 0.0
        self.courtship_wing_ext = 0.0  # 0..1 sideways one-wing courtship song display!
        self.behavior = "flying"
        self.trail = deque(maxlen=70)

        # Life, 4-Stage Metamorphosis (egg 0-1d, larva 1-5d, pupa 5-9d, adult 9+d), Aging & Death
        self.alive = True
        if start_stage == "egg":
            self.age_days = 0.0
            self.z = 0.018
        elif start_stage == "larva":
            self.age_days = 1.5
            self.z = 0.022
        elif start_stage == "pupa":
            self.age_days = 5.5
            self.z = 0.024
        else:
            self.age_days = 12.0  # adult imago Drosophila (lifespan ~55-65 days)
        self.life_stage = self._calc_life_stage()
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
            return

        eff = self._step_pharmacology(dt_real)
        met = self.genetics["metabolism_rate"] * (1.0 + max(-0.5, eff["metabolism"]))
        is_flying = self.behavior in ("flying", "foraging", "hovering_near_user", "courting")

        # 1. Biological Age & 4-Stage Metamorphosis advancement
        dt_days = (dt_real * max(1.0, aging_speed)) / 86400.0
        self.age_days += dt_days
        self.life_stage = self._calc_life_stage()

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
            burn_base = (0.0046 if is_flying else 0.0014) * met * dt_real
            hyd_burn = (0.0016 if is_flying else 0.0005) * dt_real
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

    def _compute_sensory(self, sp: FlySpecimen) -> dict:
        fx, fy, fz = self.food["x"], self.food["y"], self.food["z"]
        dx_f, dy_f, dz_f = fx - sp.x, fy - sp.y, fz - sp.z
        dist_f = math.sqrt(dx_f * dx_f + dy_f * dy_f + dz_f * dz_f)
        angle_f = math.atan2(dy_f, dx_f) - sp.yaw
        sin_f = math.sin(angle_f)

        food_scent = (self.food["amount"] * 1.1 + self._active_stim("sugar_scent") * 0.7) / (1.0 + 3.8 * dist_f * dist_f)
        odor_l = clamp(food_scent * (0.65 + 0.55 * max(0.0, sin_f)), 0.0, 1.8) * 58.0
        odor_r = clamp(food_scent * (0.65 + 0.55 * max(0.0, -sin_f)), 0.0, 1.8) * 58.0

        sugar_hz = 120.0 * clamp(self.food["amount"], 0.25, 1.0) if (dist_f < 0.095 and self.food["amount"] > 0.02) else 0.0
        water_hz = 38.0 if sugar_hz > 0 else 0.0

        lx, ly, lz = self.light["x"], self.light["y"], self.light["z"]
        dx_l, dy_l, dz_l = lx - sp.x, ly - sp.y, lz - sp.z
        dist_l = math.sqrt(dx_l * dx_l + dy_l * dy_l + dz_l * dz_l)
        angle_l = math.atan2(dy_l, dx_l) - sp.yaw
        sin_l = math.sin(angle_l)
        light_val = (self.light["intensity"] + 0.55 * self._active_stim("light")) / (1.0 + 1.8 * dist_l * dist_l)
        vis_l = clamp(light_val * (0.6 + 0.5 * max(0.0, sin_l)), 0.0, 1.8) * 48.0
        vis_r = clamp(light_val * (0.6 + 0.5 * max(0.0, -sin_l)), 0.0, 1.8) * 48.0

        # Pheromone detection from opposite sex in the shared room!
        pher_hz = 0.0
        for other in self.specimens.values():
            if other.id != sp.id and other.alive and other.sex != sp.sex:
                d = math.sqrt((other.x - sp.x)**2 + (other.y - sp.y)**2 + (other.z - sp.z)**2)
                pher_hz = max(pher_hz, 75.0 / (1.0 + 6.0 * d * d))

        mechano = 22.0 + 95.0 * self._active_stim("startle") + 55.0 * self._active_stim("groom")
        sp.last_sensory = {
            "sugar_hz": round(sugar_hz, 1), "water_hz": round(water_hz, 1),
            "odor_left_hz": round(odor_l, 1), "odor_right_hz": round(odor_r, 1),
            "visual_left_hz": round(vis_l, 1), "visual_right_hz": round(vis_r, 1),
            "mechano_hz": round(mechano, 1), "pheromone_hz": round(pher_hz, 1),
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
                m.yaw = f.yaw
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
                if best_d < 0.075 and best_f.repro["pc1_receptivity"] > 0.45:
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
                pos=(clamp(self.food["x"] + random.uniform(-0.09, 0.09), 0.14, 0.86),
                     clamp(self.food["y"] + random.uniform(-0.09, 0.09), 0.14, 0.86), 0.018),
                start_stage="egg",
            )
            self.specimens[sid] = child
            self._log(f"Отложено яйцо поколения F{gen}: {nm} рядом с кормушкой (родители: {mom.name} + {dad.name if dad else '?'}).")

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
        max_rc = ch_r - 0.04
        if rc > max_rc and rc > 1e-6:
            nx, ny = cx / rc, cy / rc
            sp.x = 0.5 + nx * max_rc
            sp.y = 0.5 + ny * max_rc
            vn = sp.vx * nx + sp.vy * ny
            if vn > 0.0:
                sp.vx -= vn * nx
                sp.vy -= vn * ny

        # 3. Solid elevated platform disc (top, underside, and side rim)
        dxp, dyp = sp.x - px, sp.y - py
        dp = math.hypot(dxp, dyp)
        disc_hit_r = pr + 0.026
        underside_z = pz - pt - 0.024
        if dp < disc_hit_r:
            if prev_z >= pz - 0.015 and sp.z <= pz:
                # Landed cleanly on top surface of platform
                sp.z = pz
                if sp.vz < 0.0:
                    sp.vz = 0.0
            elif underside_z < sp.z < pz:
                if prev_z <= underside_z + 0.012:
                    # Hit underside of platform from below
                    sp.z = underside_z
                    if sp.vz > 0.0:
                        sp.vz = 0.0
                else:
                    # Deflect radially outside platform rim
                    if dp < 1e-5:
                        dxp, dyp, dp = 1.0, 0.0, 1.0
                    nx, ny = dxp / dp, dyp / dp
                    sp.x = px + nx * (disc_hit_r + 0.004)
                    sp.y = py + ny * (disc_hit_r + 0.004)
                    vn = sp.vx * nx + sp.vy * ny
                    if vn < 0.0:
                        sp.vx -= vn * nx
                        sp.vy -= vn * ny

        # 4. Solid central support pedestal under platform
        dxp, dyp = sp.x - px, sp.y - py
        dp = math.hypot(dxp, dyp)
        ped_hit_r = ped_r + 0.030
        if dp < ped_hit_r and sp.z < pz - pt:
            if dp < 1e-5:
                dxp, dyp, dp = 1.0, 0.0, 1.0
            nx, ny = dxp / dp, dyp / dp
            sp.x = px + nx * (ped_hit_r + 0.004)
            sp.y = py + ny * (ped_hit_r + 0.004)
            vn = sp.vx * nx + sp.vy * ny
            if vn < 0.0:
                sp.vx -= vn * nx
                sp.vy -= vn * ny

        # 5. Food & water petri dish surfaces (keep feet on rim/meniscus, never inside dish glass)
        for dish_x, dish_y, dish_z, dish_r in (
            (self.food["x"], self.food["y"], self.food["z"], 0.072),
            (self.water["x"], self.water["y"], self.water["z"], 0.068),
        ):
            dd = math.hypot(sp.x - dish_x, sp.y - dish_y)
            if dd < dish_r and sp.z < dish_z:
                sp.z = dish_z
                if sp.vz < 0.0:
                    sp.vz = 0.0

    def _pair_min_sep(self, a, b) -> float:
        ma = a.repro.get("mating_state")
        mb = b.repro.get("mating_state")
        if ma == "mating" and mb == "mating":
            return 0.040
        if "courting" in (ma, mb) or a.behavior == "courting" or b.behavior == "courting":
            return 0.060
        return 0.120

    def _separate_flies(self):
        """Hard pairwise 3D body collision: smooth avoidance steering inside 1.4 * min_sep,
        then hard positional projection so two living adult fly meshes never interpenetrate."""
        adults = [s for s in self.specimens.values() if s.alive and s.life_stage == "adult"]
        px, py, pz = self.perch["x"], self.perch["y"], self.perch["z"]
        safe_r = self.perch["radius"] - 0.032
        wall_r = self.room.get("radius", 0.56) - 0.04
        # 1. Anticipatory avoidance steering when closing in (within 1.4 * min_sep)
        for i in range(len(adults)):
            for j in range(i + 1, len(adults)):
                a, b = adults[i], adults[j]
                ms = self._pair_min_sep(a, b)
                dx, dy, dz = b.x - a.x, b.y - a.y, b.z - a.z
                d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
                if 1e-6 < d3 < 1.4 * ms:
                    nx, ny = dx / d3, dy / d3
                    k = (1.4 * ms - d3) / (1.4 * ms)
                    mating_pair = a.repro.get("mating_state") == "mating" and b.repro.get("mating_state") == "mating"
                    if mating_pair:
                        continue
                    # lateral dodge perpendicular to the line between them + small repulsion
                    a.vx += (-nx * 0.05 - ny * 0.06) * k
                    a.vy += (-ny * 0.05 + nx * 0.06) * k
                    b.vx += (nx * 0.05 + ny * 0.06) * k
                    b.vy += (ny * 0.05 - nx * 0.06) * k
                    for s, sgn in ((a, 1.0), (b, -1.0)):
                        g = getattr(s, "_ground", None)
                        if g is not None and g.get("mode") == "walk" and s.wing_hz < 100.0:
                            g["heading"] = g.get("heading", s.yaw) + sgn * 0.35 * k
        # 2. Hard positional projection, several iterations for multi-fly contacts
        for _it in range(6):
            moved = False
            for i in range(len(adults)):
                for j in range(i + 1, len(adults)):
                    a, b = adults[i], adults[j]
                    ms = self._pair_min_sep(a, b)
                    dx, dy, dz = b.x - a.x, b.y - a.y, (b.z - a.z) * 0.8
                    d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if d3 >= ms:
                        continue
                    moved = True
                    dxy = math.hypot(dx, dy)
                    if dxy < 1e-5:
                        ang = (i * 1.7 + j * 2.3) % (2.0 * math.pi)
                        nx, ny = math.cos(ang), math.sin(ang)
                        dxy = 0.0
                    else:
                        nx, ny = dx / dxy, dy / dxy
                    # horizontal push needed so that 3D distance reaches ms
                    need_xy = math.sqrt(max(0.0, ms * ms - dz * dz))
                    push = (need_xy - dxy) * 0.5 + 0.0005
                    mating_pair = a.repro.get("mating_state") == "mating" and b.repro.get("mating_state") == "mating"
                    if mating_pair and d3 >= 0.040:
                        # mounted pair stays coupled, but never fully inside each other
                        continue
                    a.x -= nx * push; a.y -= ny * push
                    b.x += nx * push; b.y += ny * push
                    for s in (a, b):
                        if abs(s.z - pz) < 0.008 and s.wing_hz < 1.0:
                            dp = math.hypot(s.x - px, s.y - py)
                            if dp > safe_r and dp > 1e-5:
                                s.x = px + (s.x - px) / dp * safe_r
                                s.y = py + (s.y - py) / dp * safe_r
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
            if not sp.alive or sp.life_stage != "adult":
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
            g_key, g_ru = "toxic_evasion", "Общий уход от токсина"
        elif any_hungry or self._active_stim("sugar_scent") > 0.2:
            g_key, g_ru = "forage_food", "Коллективный поиск нектара"
        elif any_thirsty:
            g_key, g_ru = "forage_water", "Коллективный водопой"
        else:
            g_key, g_ru = "coordinated_flight", "Координированный полёт роя"

        now = time.time()
        if g_key != self.swarm_state.get("goal_key") or (now - self._last_swarm_broadcast_ts > 4.0 and g_key != "coordinated_flight"):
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
        self.swarm_state["links"] = links[:28]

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

        if sp.repro["mating_state"] == "mating":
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
            dx, dy = fx - sp.x, fy - sp.y
            d = math.hypot(dx, dy)
            if d > 0.075:
                sp.behavior = "crawling"
                spd = 0.045
                sp.vx = (dx / d) * spd
                sp.vy = (dy / d) * spd
                sp.x += sp.vx * dt_real
                sp.y += sp.vy * dt_real
                sp.yaw = math.atan2(dy, dx)
                self._resolve_solid_collisions(sp, 0.0)
                sp.z = 0.0
            else:
                sp.behavior = "larva_feeding"
                sp.vx = sp.vy = 0.0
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
        on_perch = (dist_p_xy <= safe_perch_r + 0.012) and (abs(sp.z - pz) < 0.012)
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

        # Goal selection
        active_goal = ""
        _healthy = self._is_healthy_forager(sp)
        if _healthy and sp.organs["hydration"] < 0.50 and self.water["amount"] > 0.05:
            active_goal = "fly_to_water"
        elif _healthy and sp.organs["hemolymph_trehalose"] < 0.50 and self.food["amount"] > 0.05:
            active_goal = "fly_to_food"
        elif sp.repro["mating_state"] == "courting" and sp.repro["mate_id"] in self.specimens:
            active_goal = "courtship"
        elif sp.brain_tier == "hybrid_llm" and sp.llm_goal in LLM_GOALS and not hypoxic_coma_guard(sp):
            active_goal = {
                "explore": "explore",
                "feed": "fly_to_food",
                "drink": "fly_to_water",
                "court": "court_seek",
                "groom": "groom",
                "rest": "rest",
                "avoid_danger": "avoid_danger",
                "swarm_lead": "swarm_flight",
            }[sp.llm_goal]
            if active_goal == "court_seek" and sp.repro["mating_state"] == "courting" and sp.repro["mate_id"] in self.specimens:
                active_goal = "courtship"
        elif sp.mode == "sentient" and sp.ai_enabled and sp.ai_strength > 0.25 and (sp.ai_intention or sp.ai_waypoint):
            active_goal = sp.ai_intention or "waypoint"
        elif not can_fly or pe.get("sedation", 0.0) > 0.50 or h["sleep_pressure"] > 0.65:
            active_goal = "rest"
        elif sp.organs["hydration"] < 0.72 and self.water["amount"] > 0.03:
            active_goal = "fly_to_water"
        elif (sp.organs["fat_body"] < 0.75 or sp.organs["hemolymph_trehalose"] < 0.70 or self._active_stim("sugar_scent") > 0.2) and self.food["amount"] > 0.03:
            active_goal = "fly_to_food"
        elif self._active_stim("groom") > 0.2 or rates.get("groom_dn", 0.0) > 22.0:
            active_goal = "groom"
        elif self._active_stim("light") > 0.25:
            active_goal = "fly_to_light"
        elif self.swarm_enabled and can_fly:
            gk = self.swarm_state.get("goal_key", "coordinated_flight")
            if gk == "forage_food" and self.food["amount"] > 0.03:
                active_goal = "fly_to_food"
            elif gk == "forage_water" and self.water["amount"] > 0.03:
                active_goal = "fly_to_water"
            elif gk == "toxic_evasion":
                active_goal = "swarm_evade"
            else:
                active_goal = "swarm_flight"
        else:
            # Spontaneous free roaming: long free-flight cruises across the whole chamber,
            # then landing on a naturally diversified spot (floor, dishes, sometimes the cork platform)
            active_goal = self._roam_goal(sp)

        if hypoxic_coma:
            active_goal = "rest"
            sp.behavior = "hypoxic_coma"

        t_now = time.time() + (hash(sp.id) % 17) * 0.7
        grounded = False

        if active_goal == "courtship":
            mate = self.specimens.get(sp.repro["mate_id"])
            if mate and mate.alive:
                tx, ty, tz = mate.x, mate.y, mate.z
                sp.behavior = "courting"
            else:
                tx, ty, tz = 0.5, 0.5, 0.28
                sp.behavior = "flying"
        elif active_goal == "waypoint" and sp.ai_waypoint:
            tx, ty, tz = sp.ai_waypoint
            sp.behavior = "flying"
        elif active_goal == "fly_to_water" and self.water["amount"] > 0.02:
            ang_r = math.atan2(sp.y - wy, sp.x - wx) if math.hypot(sp.x - wx, sp.y - wy) > 0.01 else 0.0
            tx, ty, tz = wx + 0.052 * math.cos(ang_r), wy + 0.052 * math.sin(ang_r), wz
            if dist_w < 0.070 and sp.z <= wz + 0.015 and not self._block_feeding_bout(sp):
                grounded = True
                sp.z = wz
                sp.behavior = "drinking"
                sp.proboscis_ext = clamp(sp.proboscis_ext + 2.5 * dt_real)
                sip = min(self.water["amount"], 0.05 * dt_real)
                self.water["amount"] = clamp(self.water["amount"] - sip)
                sp.organs["hydration"] = clamp(sp.organs["hydration"] + sip * 4.5, 0.0, 0.99)
                sp.vx *= 0.2; sp.vy *= 0.2; sp.vz = 0.0
                sp.wing_hz = 0.0
            else:
                sp.behavior = "foraging"
                sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        elif active_goal == "fly_to_food" and self.food["amount"] > 0.02:
            ang_r = math.atan2(sp.y - fy, sp.x - fx) if math.hypot(sp.x - fx, sp.y - fy) > 0.01 else 0.0
            tx, ty, tz = fx + 0.056 * math.cos(ang_r), fy + 0.056 * math.sin(ang_r), fz
            if dist_f < 0.072 and sp.z <= fz + 0.015 and not self._block_feeding_bout(sp):
                grounded = True
                sp.z = fz
                sp.behavior = "feeding"
                sp.proboscis_ext = clamp(sp.proboscis_ext + 2.5 * dt_real)
                eat = min(self.food["amount"], 0.04 * dt_real)
                self.food["amount"] = clamp(self.food["amount"] - eat)
                sp.organs["gut_fill"] = clamp(sp.organs["gut_fill"] + eat * 2.4)
                sp.organs["hydration"] = clamp(sp.organs["hydration"] + eat * 1.5)
                h["dopamine"] = clamp(h["dopamine"] + 0.14 * dt_real)
                sp.vx *= 0.2; sp.vy *= 0.2; sp.vz = 0.0
                sp.wing_hz = 0.0
            else:
                sp.behavior = "foraging"
                sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        elif active_goal == "free_flight":
            rm = sp._roam
            tt = time.time()
            ang = rm["phase"] + rm["dir"] * tt * rm["omega"]
            rad = clamp(rm["rad"] + 0.16 * math.sin(tt * 0.23 + rm["phase"]), 0.06, 0.50)
            tx = clamp(0.5 + rad * math.cos(ang) + 0.04 * math.sin(tt * 1.7 + rm["phase"]), 0.04, 0.96)
            ty = clamp(0.5 + rad * math.sin(ang * 0.83 + rm["phase"] * 0.4) + 0.04 * math.cos(tt * 1.3 + rm["phase"]), 0.04, 0.96)
            # Full chamber volume: low cruising, mid loops and upper air near the ceiling
            tz = clamp(0.27 + 0.20 * math.sin(tt * 0.41 + rm["phase"] * 1.3), 0.05, 0.50)
            if math.hypot(tx - px, ty - py) < self.perch["radius"] + 0.03:
                tz = max(tz, pz + 0.08)
            sp.behavior = "flying"
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        elif active_goal == "land_spot":
            rm = sp._roam
            lx, ly, lz, kind = rm["land"]
            tx, ty = lx, ly
            d_l = math.hypot(lx - sp.x, ly - sp.y)
            on_spot_surface = abs(sp.z - lz) < 0.014
            if d_l < 0.040 and on_spot_surface:
                grounded = True
                sp.z = lz
                sp.vz = 0.0
                sp.wing_hz = 0.0
                sp.behavior = "grooming" if (int(time.time() * 0.2 + hash(sp.id)) % 3 == 0) else "resting"
                sp.vx = 0.0
                sp.vy = 0.0
            else:
                if d_l > 0.05:
                    tz = max(lz + 0.07, 0.20) if kind != "perch" else pz + 0.07
                    if kind != "perch" and math.hypot(sp.x - px, sp.y - py) < self.perch["radius"] + 0.03:
                        tz = max(tz, pz + 0.07)
                else:
                    tz = lz - 0.012
                sp.behavior = "flying"
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        elif active_goal in ("rest", "groom"):
            # Rest/groom on a diversified natural spot (floor, walls, dish rims, rarely the cork stand)
            spot = getattr(sp, "_rest_spot", None)
            if spot is None or time.time() > spot[4]:
                lx, ly, lz, kind = self._pick_landing_spot(sp)
                spot = (lx, ly, lz, kind, time.time() + random.uniform(14.0, 26.0))
                sp._rest_spot = spot
            lx, ly, lz, kind = spot[0], spot[1], spot[2], spot[3]
            tx, ty = lx, ly
            d_l = math.hypot(lx - sp.x, ly - sp.y)
            if d_l < 0.045 and abs(sp.z - lz) < 0.016:
                grounded = True
                sp.z = lz
                sp.vz = 0.0
                sp.vx *= 0.3; sp.vy *= 0.3
                sp.wing_hz = 0.0
                sp.behavior = "grooming" if active_goal == "groom" else "resting"
                sp.rest_surface = kind
            else:
                if d_l > 0.05:
                    tz = max(lz + 0.07, 0.18)
                else:
                    tz = lz + 0.004
                sp.behavior = "flying"
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        elif active_goal == "court_seek":
            mate = None
            best = 9.0
            for other in self.specimens.values():
                if other.id != sp.id and other.alive and other.life_stage == "adult" and other.sex != sp.sex:
                    d_o = math.hypot(other.x - sp.x, other.y - sp.y)
                    if d_o < best:
                        best, mate = d_o, other
            if mate is not None:
                tx, ty, tz = mate.x, mate.y, mate.z + 0.01
                sp.behavior = "courting" if best < 0.09 else "flying"
            else:
                tx, ty, tz = 0.5 + 0.25 * math.sin(t_now * 0.7), 0.5 + 0.25 * math.cos(t_now * 0.5), 0.30
                sp.behavior = "flying"
        elif active_goal == "avoid_danger":
            # Fly up and toward the far wall, away from the chamber centre and the cork stand
            ang_a = math.atan2(sp.y - 0.5, sp.x - 0.5) if math.hypot(sp.x - 0.5, sp.y - 0.5) > 0.02 else (hash(sp.id) % 7)
            tx = clamp(0.5 + 0.46 * math.cos(ang_a), 0.05, 0.95)
            ty = clamp(0.5 + 0.46 * math.sin(ang_a), 0.05, 0.95)
            tz = 0.46
            sp.behavior = "flying"
        elif active_goal == "hover_near_user":
            tx = self.user_pos["x"] + 0.09 * math.sin(t_now * 1.3)
            ty = self.user_pos["y"] + 0.14 + 0.05 * math.cos(t_now * 1.7)
            tz = self.user_pos["z"] + 0.04 * math.sin(t_now * 2.1)
            sp.behavior = "hovering_near_user"
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        elif active_goal == "fly_to_light":
            tx = self.light["x"] - 0.14 + 0.08 * math.cos(t_now * 1.6)
            ty = self.light["y"] + 0.12 * math.sin(t_now * 1.4)
            tz = self.light["z"] - 0.04 + 0.05 * math.sin(t_now * 2.0)
            sp.behavior = "flying"
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        elif active_goal == "swarm_flight":
            # Coordinated swirling swarm orbit around chamber center
            sw_t = time.time() * 0.72
            tx = 0.50 + 0.22 * math.cos(sw_t)
            ty = 0.50 + 0.22 * math.sin(sw_t)
            tz = 0.30 + 0.07 * math.sin(sw_t * 1.5)
            sp.behavior = "flying"
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        elif active_goal == "swarm_evade":
            sw_t = time.time() * 1.25
            tx = 0.50 + 0.32 * math.cos(sw_t)
            ty = 0.50 + 0.32 * math.sin(sw_t)
            tz = 0.42
            sp.behavior = "flying"
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
        else:
            tx = 0.52 + 0.24 * math.sin(t_now * 0.65)
            ty = 0.48 + 0.22 * math.sin(t_now * 1.15)
            tz = 0.28 + 0.10 * math.sin(t_now * 0.92 + 0.8)
            sp.behavior = "flying"
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)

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
        wall_r = self.room.get("radius", 0.56) - 0.04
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
        wall_r = self.room.get("radius", 0.56) - 0.04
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
            mag = math.radians(random.uniform(30.0, 105.0))
            turn = mag * random.choice((-1.0, 1.0))
            return {"bout": "saccade", "mode": "walk", "start": now, "until": now + random.uniform(0.16, 0.26),
                    "heading": heading + turn, "yaw0": sp.yaw, "turn": turn, "speed": 0.0}
        return {"bout": "pause", "mode": "pause", "start": now, "until": now + random.uniform(3.2, 11.5),
                "heading": heading, "speed": 0.0,
                "kind": "grooming" if random.random() < 0.45 else "resting"}

    def _step_ground_scurry(self, dt_real: float):
        """Grounded adults rarely stand frozen: ~80% of ground time they walk, scurry and dart
        with quick turns; pauses (rest / grooming) last only 1.5-3.5 s."""
        now = time.time()
        px, py, pz = self.perch["x"], self.perch["y"], self.perch["z"]
        safe_r = self.perch["radius"] - 0.03
        wall_r = self.room.get("radius", 0.56) - 0.04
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
                elif now - t0 > getattr(sp, "_feed_bout_len", 6.5):
                    sp._feed_bout_start = None
                    sp._feed_bout_len = random.uniform(4.5, 9.5)
                    sp._no_feed_until = now + random.uniform(6.0, 11.0)
                    sp._ground = None
                else:
                    # small sipping steps on the spot
                    sp.vx *= 0.5
                    sp.vy *= 0.5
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
                # brief natural micro-pause: crisp full stop (sometimes a quick front-leg rub)
                sp.behavior = g["kind"]
                sp.wing_hz = 0.0
                sp.vx = 0.0
                sp.vy = 0.0
                if "px" not in g:
                    g["px"], g["py"] = sp.x, sp.y
                else:
                    sp.x, sp.y = g["px"], g["py"]
                continue
            if g["bout"] == "saccade":
                # sharp body saccade: rapid pivot turn in place with tripod pivot stepping
                u = clamp((now - g["start"]) / max(1e-3, g["until"] - g["start"]), 0.0, 1.0)
                e = u * u * (3.0 - 2.0 * u)
                sp.yaw = g["yaw0"] + g["turn"] * e
                sp.vx = 0.0
                sp.vy = 0.0
                if "px" not in g:
                    g["px"], g["py"] = sp.x, sp.y
                else:
                    sp.x, sp.y = g["px"], g["py"]
                sp.behavior = "walking"
                sp.wing_hz = 0.0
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
            if math.hypot(sp.vx, sp.vy) > 1e-4:
                sp.yaw = math.atan2(sp.vy, sp.vx)
            sp.behavior = "walking"
            sp.wing_hz = 0.0
            sp.proboscis_ext = clamp(sp.proboscis_ext - 3.0 * dt_real)
            sp.leg_phase = (sp.leg_phase + spd * dt_real * 60.0) % (2.0 * math.pi)
            if kind != "wall":
                self._snap_ground_height(sp)
            # walked off a dish onto the floor: drop to floor height
            if kind in ("food", "water"):
                src = self.food if kind == "food" else self.water
                rr = 0.074 if kind == "food" else 0.070
                if math.hypot(sp.x - src["x"], sp.y - src["y"]) > rr:
                    sp.z = 0.0

    def _place_feeding_inside_dish(self):
        """Feeding/drinking flies stand directly on the nectar/water surface inside the dish."""
        now = time.time()
        for sp in self.specimens.values():
            if not sp.alive or sp.life_stage != "adult":
                continue
            if sp.behavior not in ("feeding", "drinking"):
                continue
            src, rr = (self.food, 0.050) if sp.behavior == "feeding" else (self.water, 0.046)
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
                {"x1": 0.14, "y1": 0.56, "x2": 0.60, "y2": 0.56, "h": 0.46, "t": 0.018},
                {"x1": 0.72, "y1": 0.56, "x2": 0.88, "y2": 0.56, "h": 0.46, "t": 0.018},
            ],
            "maze_gap": {"x": 0.66, "y": 0.56},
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
                t["hidden_nectar"]["amount"] = 1.0
                for sp in self.specimens.values():
                    sp._maze_knows = False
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

    def _maze_block(self, ox, oy, nx, ny, z, sp=None):
        if not self.trials.get("maze"):
            return nx, ny
        for w in self.trials["maze_walls"]:
            if z > w["h"]:
                continue
            y_w = w["y1"]
            half = w["t"] * 0.5 + 0.012
            xmin, xmax = min(w["x1"], w["x2"]), max(w["x1"], w["x2"])
            if not (xmin - 0.01 <= nx <= xmax + 0.01):
                continue
            if (oy - y_w) * (ny - y_w) < 0 or abs(ny - y_w) < half:
                side = 1.0 if oy >= y_w else -1.0
                if abs(oy - y_w) < half:
                    side = 1.0 if ny >= y_w else -1.0
                    side = -side
                ny = y_w + side * half
                if sp is not None:
                    g = getattr(sp, "_ground", None)
                    if g is not None and "heading" in g:
                        g["heading"] = random.choice((0.0, math.pi)) + random.uniform(-0.4, 0.4)
                        if getattr(sp, "_maze_knows", False) or getattr(sp, "role", "") == "scout":
                            gap = self.trials["maze_gap"]
                            g["heading"] = math.atan2(gap["y"] - ny, gap["x"] - nx)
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
                # flying flies cannot pass through maze walls
                if sp.wing_hz >= 100.0 and sp.z <= 0.46:
                    for w in t["maze_walls"]:
                        y_w = w["y1"]
                        xmin, xmax = min(w["x1"], w["x2"]), max(w["x1"], w["x2"])
                        if xmin <= sp.x <= xmax and abs(sp.y - y_w) < 0.022:
                            sp.y = y_w + (0.024 if sp.vy >= 0 and sp.y >= y_w else -0.024) if abs(sp.y - y_w) > 1e-6 else y_w - 0.024
                            sp.vy = -sp.vy * 0.4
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

    def _block_feeding_bout(self, sp) -> bool:
        return time.time() < getattr(sp, "_no_feed_until", 0.0)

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

            # 2. Step physiology, aging, PK/PD, death & locomotion for ALL specimens in the room!
            for sp in list(self.specimens.values()):
                was_alive = sp.alive
                self._continuous_forage(sp, dt_real)
                rates = self.brain.region_rates_hz if sp.id == active.id else None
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

            # 4. Step 3D locomotion for all specimens
            for sp in self.specimens.values():
                r = self.brain.region_rates_hz if sp.id == active.id else {}
                c = self.brain.cortex_intent_scores if sp.id == active.id else {}
                self._step_locomotion(sp, dt_real, r, c)
            self._separate_flies()
            self._step_trials(dt_real)
            self._place_feeding_inside_dish()
            self._step_ground_scurry(dt_real)
            self._enforce_support_invariant(dt_real)
            self._separate_flies()
            self._enforce_support_invariant(dt_real)

    def step_brain_async(self):
        """Run one full spiking brain batch for the active specimen WITHOUT holding the world lock
        during the heavy compute, so body/flight kinematics keep integrating at a steady ~30 Hz."""
        with self.lock:
            active = self.get_active()
            if not active.alive:
                self.brain.flatline()
                active.summary_fw_spikes = 0
                active.summary_ctx_spikes = 0
                return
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
            aid = active.id
        res = self.brain.step_batch(
            1 if tier == "mega_5m" else 4, sensory, hormones, ai_mod,
            biology_only=(tier == "bio_138k"),
            brain_tier=tier,
            synaptic_integrity=syn,
            pharma_effects=pharma,
        )
        with self.lock:
            sp = self.specimens.get(aid)
            if sp is not None:
                sp.summary_fw_spikes = res["fw_spikes"]
                sp.summary_ctx_spikes = res["ctx_spikes"]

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
                "hormones": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in active.hormones.items()},
                "sensory": dict(active.last_sensory),
                "brain": self.brain.get_summary(),
                "ai": active.to_dict()["ai"],
                "preset_substances": [
                    {"key": k, "label": v["label"]} for k, v in PRESET_SUBSTANCES.items()
                ],
                "events": list(self.event_log)[-18:],
            }
