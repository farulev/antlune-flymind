"""
Real Coupled Scientific Aging ODE Pathway for Drosophila melanogaster:
DILPs (Insulin-like peptides) -> InR -> PI3K -> pAkt -> pTSC2 -> mTORC1 -> pS6K
vs AMPK -> FOXO_active & Autophagy (cellular repair & longevity).
Includes Nutritional Geometric Framework (Lee et al., PNAS 2008) P:C diet presets.
"""

DIET_PRESETS = {
    "longevity": {
        "id": "longevity",
        "label": "Долголетие (1P:16C)",
        "pc_ratio": "1:16",
        "protein": 0.18,
        "carb": 0.92,
        "caloric_density": 0.85,
        "description": "Низкий белок, высокие углеводы: минимум mTORC1, максимум FOXO и аутофагии (макс. срок жизни).",
    },
    "balanced": {
        "id": "balanced",
        "label": "Баланс (1P:8C)",
        "pc_ratio": "1:8",
        "protein": 0.45,
        "carb": 0.78,
        "caloric_density": 1.0,
        "description": "Сбалансированный рацион: нормальный баланс энергии, роста и клеточного ремонта.",
    },
    "reproduction": {
        "id": "reproduction",
        "label": "Размножение (1P:2C)",
        "pc_ratio": "1:2",
        "protein": 0.95,
        "carb": 0.55,
        "caloric_density": 1.15,
        "description": "Богатая белком/дрожжами диета: сильная активация mTORC1/pS6K, быстрая кладка яиц, ускоренное старение.",
    },
    "restriction": {
        "id": "restriction",
        "label": "Ограничение (DR)",
        "pc_ratio": "DR 1:10",
        "protein": 0.14,
        "carb": 0.42,
        "caloric_density": 0.52,
        "description": "Диетическое ограничение (Dietary Restriction): сильная активация AMPK, FOXO и аутофагии.",
    },
}


def default_pathway_state() -> dict:
    return {
        "dilps": 0.48,       # Drosophila Insulin-like Peptides (DILP2/3/5)
        "inr_pi3k": 0.46,    # Insulin Receptor -> PI3K activity
        "p_akt": 0.45,       # Phosphorylated Akt
        "p_tsc2": 0.44,      # Inhibitory phosphorylation of TSC2
        "ampk": 0.42,        # Cellular energy sensor AMPK
        "mtorc1": 0.46,      # Active mTORC1 complex (inhibited by Rapamycin!)
        "p_s6k": 0.44,       # Ribosomal S6 Kinase (anabolic growth / egg production)
        "foxo": 0.54,        # Nuclear active dFOXO transcription factor (longevity!)
        "autophagy": 0.52,   # Atg1/Atg8 autophagic flux (damaged organelle clearance!)
    }


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def step_aging_ode(
    pathway: dict,
    dt_days: float,
    diet_id: str,
    gut_fill: float,
    trehalose: float,
    atp_level: float,
    rapamycin_conc: float = 0.0,
    resveratrol_conc: float = 0.0,
    metformin_conc: float = 0.0,
) -> dict:
    """
    Advance coupled Insulin/IGF/PI3K/Akt/TSC2/mTORC1/S6K/FOXO/Autophagy ODEs
    using stable semi-implicit substeps.
    """
    diet = DIET_PRESETS.get(diet_id, DIET_PRESETS["balanced"])
    nutr_avail = 0.30 + 0.70 * max(0.0, min(1.0, gut_fill))
    prot_sig = diet["protein"] * nutr_avail
    carb_sig = diet["carb"] * (0.35 + 0.65 * max(0.0, min(1.0, trehalose)))
    caloric_sig = diet["caloric_density"] * nutr_avail

    # Clamp effective ODE time step so 100,000x aging speed remains numerically rock-solid
    dt = min(0.8, max(0.015, dt_days * 4.5 + 0.04))
    n_sub = 4
    h = dt / n_sub

    s = pathway
    for _ in range(n_sub):
        # 1. DILPs driven by protein + carbohydrates + caloric density
        dilp_target = _clamp01(0.12 + 0.52 * prot_sig + 0.32 * carb_sig + 0.14 * caloric_sig)
        s["dilps"] = _clamp01(s["dilps"] + h * 1.8 * (dilp_target - s["dilps"]))

        # 2. InR / PI3K follows DILPs
        inr_target = _clamp01(0.08 + 0.88 * s["dilps"])
        s["inr_pi3k"] = _clamp01(s["inr_pi3k"] + h * 2.0 * (inr_target - s["inr_pi3k"]))

        # 3. pAkt driven by PI3K
        akt_target = _clamp01(0.06 + 0.90 * s["inr_pi3k"])
        s["p_akt"] = _clamp01(s["p_akt"] + h * 2.2 * (akt_target - s["p_akt"]))

        # 4. AMPK activated by low caloric density, low ATP, metformin, resveratrol
        ampk_target = _clamp01(
            0.20 + 0.45 * (1.0 - caloric_sig) + 0.35 * (1.0 - atp_level)
            + 0.42 * min(1.0, metformin_conc) + 0.25 * min(1.0, resveratrol_conc)
        )
        s["ampk"] = _clamp01(s["ampk"] + h * 1.9 * (ampk_target - s["ampk"]))

        # 5. pTSC2 (inhibited by pAkt, restored by AMPK)
        tsc2_target = _clamp01(0.82 * s["p_akt"] - 0.42 * s["ampk"] + 0.15)
        s["p_tsc2"] = _clamp01(s["p_tsc2"] + h * 2.1 * (tsc2_target - s["p_tsc2"]))

        # 6. mTORC1 driven by pTSC2 + dietary amino acids (protein), DIRECTLY INHIBITED by Rapamycin (FKBP12-rapamycin)!
        rapa_block = 1.0 / (1.0 + 3.8 * max(0.0, rapamycin_conc))
        mtor_raw = _clamp01(0.10 + 0.50 * s["p_tsc2"] + 0.48 * prot_sig - 0.28 * s["ampk"])
        mtor_target = _clamp01(mtor_raw * rapa_block)
        s["mtorc1"] = _clamp01(s["mtorc1"] + h * 2.3 * (mtor_target - s["mtorc1"]))

        # 7. pS6K downstream of mTORC1 (drives translation, egg laying, anabolic wear)
        s6k_target = _clamp01(0.05 + 0.92 * s["mtorc1"])
        s["p_s6k"] = _clamp01(s["p_s6k"] + h * 2.0 * (s6k_target - s["p_s6k"]))

        # 8. Nuclear dFOXO: repressed by pAkt, activated by AMPK & resveratrol/sirtuins
        foxo_target = _clamp01(
            0.88 - 0.72 * s["p_akt"] + 0.24 * s["ampk"] + 0.22 * min(1.0, resveratrol_conc)
        )
        s["foxo"] = _clamp01(s["foxo"] + h * 1.7 * (foxo_target - s["foxo"]))

        # 9. Autophagy (Atg1/ULK1): strongly inhibited by mTORC1, activated by AMPK & FOXO!
        auto_target = _clamp01(
            0.86 - 0.70 * s["mtorc1"] + 0.26 * s["ampk"] + 0.18 * s["foxo"]
        )
        s["autophagy"] = _clamp01(s["autophagy"] + h * 1.8 * (auto_target - s["autophagy"]))

    # Derived biological rates for organism integration:
    # High mTOR/pS6K accelerates aging wear & egg production; high FOXO/autophagy repairs mitochondria & extends lifespan!
    aging_rate_mult = max(0.32, min(1.85, 0.58 + 0.92 * s["mtorc1"] + 0.25 * s["p_s6k"] - 0.48 * s["foxo"] - 0.35 * s["autophagy"]))
    repair_boost = max(0.05, 0.55 * s["autophagy"] + 0.45 * s["foxo"])
    fecundity_mult = max(0.20, 0.35 + 1.25 * s["p_s6k"] * (0.4 + 0.6 * prot_sig))

    return {
        "aging_rate_mult": round(aging_rate_mult, 3),
        "repair_boost": round(repair_boost, 3),
        "fecundity_mult": round(fecundity_mult, 3),
        "diet_id": diet["id"],
        "diet_pc": diet["pc_ratio"],
    }
