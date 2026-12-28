"""Build full multi-dataset Drosophila CNS connectome caches for Antlune-FlyMind.

Primary structural scaffold: Janelia Male CNS v1.0 (165,122 traced neurons, CC-BY 4.0).
Cross-dataset neurotransmitter gap-filling (consensus cell-type matching, zero neuron duplication):
  1. Male CNS v1.0 body-neurotransmitters (predicted_nt / celltype_predicted_nt / ground_truth)
  2. FlyWire v783 (139,248 whole-brain neurons, CC-BY 4.0)
  3. MANC v1.2.1 (23,650 VNC neurons, CC-BY 4.0)
  4. BANC v888 (188,508 female whole-CNS neurons, CC-BY 4.0)
  5. Hemibrain v1.2.1 (21,739 central brain neurons, CC-BY 4.0)
Bilateral optic lobe: FlyVis (Lappalainen et al. 2024, 45,669 neurons x 2 eyes, MIT).
"""
import json, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.feather as pf

ROOT = Path("D:/FARULEV/Antlune-FlyMind")
DL = Path("H:/AI-Agents/fly-connectomes")
BASE_CACHE = ROOT / "native_cache_all"
PUB = ROOT / "fly_brain_app/public"

NTS = ["unknown", "acetylcholine", "gaba", "glutamate", "dopamine", "serotonin", "octopamine", "histamine"]
NT_TO_ID = {n: i for i, n in enumerate(NTS)}
EXC_SIGN = {
    "unknown": 0.0,
    "acetylcholine": 1.0,
    "gaba": -1.0,
    "glutamate": -1.0,
    "dopamine": 1.0,
    "serotonin": 1.0,
    "octopamine": 1.0,
    "histamine": -1.0,
}
NT_NORM = {
    "ach": "acetylcholine", "acetylcholine": "acetylcholine",
    "gaba": "gaba",
    "glut": "glutamate", "glutamate": "glutamate",
    "da": "dopamine", "dopamine": "dopamine",
    "ser": "serotonin", "5-ht": "serotonin", "serotonin": "serotonin",
    "oct": "octopamine", "oa": "octopamine", "octopamine": "octopamine",
    "his": "histamine", "histamine": "histamine",
}

def norm_nt(x):
    if not isinstance(x, str):
        return None
    return NT_NORM.get(x.strip().lower())

def build_type_nt_map(df, type_cols, nt_col, min_agreement=0.6):
    votes = {}
    if nt_col is None or nt_col not in df.columns:
        return votes
    nts = df[nt_col].map(norm_nt)
    for tc in type_cols:
        if tc not in df.columns:
            continue
        sub = pd.DataFrame({"t": df[tc], "nt": nts}).dropna()
        for t, grp in sub.groupby("t"):
            ts = str(t).strip()
            if not ts:
                continue
            c = Counter(grp["nt"])
            top_nt, top_cnt = c.most_common(1)[0]
            if top_cnt / len(grp) >= min_agreement:
                votes.setdefault(ts, top_nt)
    return votes

def main():
    t0 = time.perf_counter()
    base_summary = json.loads((BASE_CACHE / "summary.json").read_text(encoding="utf-8"))
    params = dict(base_summary["params"])
    N = int(base_summary["N"])
    wSyn = float(params["wSyn"])
    sizeAlpha = float(params["sizeAlpha"])
    maxSizeScale = float(params["maxSizeScale"])
    boostCap = float(params["boostCap"])

    body_ids = np.fromfile(DL / "malecns_165122_bodyids.i64", dtype=np.int64)
    assert len(body_ids) == N

    meta = json.loads((PUB / "data/meta.json").read_text(encoding="utf-8"))
    superclasses = meta["superclasses"]

    base_nt = np.fromfile(BASE_CACHE / "nt.u8", dtype=np.uint8)
    base_sign = np.fromfile(BASE_CACHE / "sign.f32", dtype=np.float32)
    base_sc = np.fromfile(BASE_CACHE / "superclass.u8", dtype=np.uint8)
    base_side = np.fromfile(BASE_CACHE / "side.u8", dtype=np.uint8)
    base_cls = np.fromfile(BASE_CACHE / "cls.u16", dtype=np.uint16)
    base_bias = np.fromfile(BASE_CACHE / "bias.f32", dtype=np.float32)
    base_thr = np.fromfile(BASE_CACHE / "thr.f32", dtype=np.float32)
    size_arr = np.fromfile(PUB / "data/neuron_size.bin", dtype=np.float32)
    raw_ntsign = np.fromfile(PUB / "data/ntsign.bin", dtype=np.float32)

    ann = pf.read_feather(DL / "body-annotations-male-cns-v1.0-minconf-0.5.feather")
    ann = ann.set_index("bodyId").reindex(body_ids).reset_index()
    nt_mc = pf.read_feather(DL / "body-neurotransmitters-male-cns-v1.0.feather")
    nt_mc = nt_mc.drop_duplicates("body").set_index("body").reindex(body_ids).reset_index()

    fw = pd.read_csv(DL / "flywire_v783_neuron_annotations.tsv", sep="\t", low_memory=False)
    fw_map = build_type_nt_map(fw, ["cell_type", "hemibrain_type"], "top_nt")

    manc = pf.read_feather(DL / "manc_121_meta.feather")
    manc_map = build_type_nt_map(manc, ["cell_type"], "neurotransmitter_predicted")

    banc = pf.read_feather(DL / "banc_888_meta.feather")
    banc_tcols = [c for c in ("cell_type", "flywire_cell_type", "manc_cell_type", "hemibrain_cell_type") if c in banc.columns]
    banc_map = build_type_nt_map(banc, banc_tcols, "neurotransmitter_predicted")

    hb = pf.read_feather(DL / "hemibrain_121_meta.feather")
    hb_map = build_type_nt_map(hb, ["cell_type", "type"], "neurotransmitter_predicted")

    new_nt = base_nt.copy()
    new_sign = base_sign.copy()
    nt_fill_counts = Counter()
    sign_fill_counts = Counter()

    oa_zeroed = (raw_ntsign != 0) & (base_sign == 0)

    for i in range(N):
        need_nt = (new_nt[i] == 0)
        need_sign = (new_sign[i] == 0.0) and (not oa_zeroed[i])
        if not need_nt and not need_sign:
            continue
        found_nt = None
        found_src = None
        mc_nt = (norm_nt(nt_mc.at[i, "ground_truth"])
                 or norm_nt(nt_mc.at[i, "celltype_predicted_nt"])
                 or norm_nt(nt_mc.at[i, "predicted_nt"]))
        if mc_nt:
            found_nt = mc_nt
            found_src = "malecns_v1.0_secondary_nt"
        else:
            cands = []
            for col in ("type", "flywireType", "mancType", "hemibrainType"):
                if col in ann.columns:
                    v = ann.at[i, col]
                    if isinstance(v, str) and v.strip():
                        cands.append(v.strip())
            for src, mp in (("flywire_v783", fw_map), ("manc_v1.2.1", manc_map),
                            ("banc_v888", banc_map), ("hemibrain_v1.2.1", hb_map)):
                for c in cands:
                    if c in mp:
                        found_nt = mp[c]
                        found_src = src
                        break
                if found_nt:
                    break
        if found_nt:
            if need_nt:
                new_nt[i] = NT_TO_ID[found_nt]
                nt_fill_counts[found_src] += 1
            if need_sign:
                sgn = EXC_SIGN[found_nt]
                if sgn != 0.0:
                    new_sign[i] = (wSyn if sgn > 0 else -wSyn)
                    sign_fill_counts[found_src] += 1

    pos_med = float(np.median(base_sign[base_sign > 0]))
    neg_med = float(np.median(base_sign[base_sign < 0]))
    print(f"Base sign medians: pos={pos_med:.4f}, neg={neg_med:.4f}, wSyn={wSyn:.4f}", flush=True)
    print(f"NT filled: {dict(nt_fill_counts)} (total {sum(nt_fill_counts.values())})", flush=True)
    print(f"Sign filled: {dict(sign_fill_counts)} (total {sum(sign_fill_counts.values())})", flush=True)

    region = np.ones(N, dtype=np.int32)
    sensory_mask = np.zeros(N, dtype=np.uint8)
    for i in range(N):
        sname = superclasses[base_sc[i]]
        if sname.startswith("ol_") or sname.startswith("visual_"):
            region[i] = 0
        elif sname.startswith("vnc_"):
            region[i] = 2
        if "sensory" in sname:
            sensory_mask[i] = 1

    fv_map = json.loads((PUB / "vision/flyvis_map.json").read_text(encoding="utf-8"))
    fv_driven_count = 0
    for sd in ("L", "R"):
        for pair in fv_map["eyes"][sd]["pairs"]:
            sensory_mask[int(pair[0])] = 1
            fv_driven_count += 1

    ref = np.ones(N, dtype=np.float32)
    for reg in (0, 1, 2):
        m = (region == reg) & (size_arr > 0)
        med = float(np.median(size_arr[m])) if np.any(m) else 1.0
        ref[region == reg] = med

    in_scale = np.ones(N, dtype=np.float32)
    pos_sz = size_arr > 0
    ratio = np.clip(size_arr[pos_sz] / ref[pos_sz], 1.0 / maxSizeScale, maxSizeScale)
    in_scale[pos_sz] = np.minimum(boostCap, np.power(ratio, -sizeAlpha))

    print("Loading full Male CNS v1.0 traced-only connectivity...", flush=True)
    tbl = pf.read_table(DL / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather",
                        columns=["body_pre", "body_post", "weight"])
    pre_b = tbl.column("body_pre").to_numpy()
    post_b = tbl.column("body_post").to_numpy()
    w_raw = tbl.column("weight").to_numpy()

    assert np.all(body_ids[:-1] < body_ids[1:]), "body_ids must be strictly sorted"
    pi = np.searchsorted(body_ids, pre_b)
    qi = np.searchsorted(body_ids, post_b)
    valid = (pi < N) & (qi < N)
    valid[valid] &= (body_ids[pi[valid]] == pre_b[valid]) & (body_ids[qi[valid]] == post_b[valid])
    pi = pi[valid].astype(np.int32)
    qi = qi[valid].astype(np.int32)
    w_raw = w_raw[valid].astype(np.float32)
    print(f"Mapped traced edges: {len(w_raw):,}, total synapses: {int(w_raw.sum()):,}", flush=True)

    keep_non_sensory = (sensory_mask[qi] == 0)
    pi_ns = pi[keep_non_sensory]
    qi_ns = qi[keep_non_sensory]
    w_ns = w_raw[keep_non_sensory]
    print(f"Non-sensory active edges (w>=1): {len(w_ns):,}, synapses: {int(w_ns.sum()):,}", flush=True)
    print(f"Sanity check w>=3 non-sensory edges: {int((w_ns >= 3).sum()):,} (native_cache_all had 8,433,630)", flush=True)

    for min_w, folder_name in ((2, "native_cache_full_w2"), (1, "native_cache_full_w1")):
        out_dir = ROOT / folder_name
        out_dir.mkdir(parents=True, exist_ok=True)
        m = (w_ns >= min_w)
        p_sub = pi_ns[m]
        q_sub = qi_ns[m]
        w_sub = w_ns[m]
        raw_total_at_minw = int((w_raw >= min_w).sum())
        syn_total_at_minw = int(w_raw[w_raw >= min_w].sum())
        syn_active = int(w_sub.sum())

        order = np.lexsort((q_sub, p_sub))
        p_sub = p_sub[order]
        q_sub = q_sub[order]
        w_sub = w_sub[order]

        w_scaled = (w_sub * in_scale[q_sub]).astype(np.float32)

        indptr = np.zeros(N + 1, dtype=np.int32)
        np.add.at(indptr, p_sub + 1, 1)
        np.cumsum(indptr, out=indptr)

        indptr.tofile(out_dir / "indptr.i32")
        q_sub.astype(np.int32).tofile(out_dir / "indices.i32")
        w_scaled.tofile(out_dir / "weights.f32")
        new_sign.tofile(out_dir / "sign.f32")
        base_thr.tofile(out_dir / "thr.f32")
        base_bias.tofile(out_dir / "bias.f32")
        base_side.tofile(out_dir / "side.u8")
        new_nt.tofile(out_dir / "nt.u8")
        base_cls.tofile(out_dir / "cls.u16")
        base_sc.tofile(out_dir / "superclass.u8")

        prov = {
            "primary_connectome": {
                "name": "Janelia Male CNS v1.0",
                "license": "CC-BY 4.0",
                "source": "gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/",
                "neurons": N,
                "min_synapse_weight": min_w,
                "raw_edges_at_min_weight": raw_total_at_minw,
                "raw_synapses_at_min_weight": syn_total_at_minw,
                "active_edges_after_sensory_mask": int(len(w_scaled)),
                "active_synapses_after_sensory_mask": syn_active,
                "duplicate_neurons_across_individuals": 0,
            },
            "optic_lobe_model": {
                "name": "FlyVis (Lappalainen et al. 2024)",
                "license": "MIT",
                "neurons_per_eye": 45669,
                "bilateral_neurons": 91338,
                "mapped_connectome_channels": fv_driven_count,
            },
            "cross_dataset_gap_filling": {
                "method": "Consensus cell-type neurotransmitter matching (>=60% within-type agreement). Zero neurons duplicated across individuals.",
                "nt_unknown_before": int((base_nt == 0).sum()),
                "nt_unknown_after": int((new_nt == 0).sum()),
                "nt_resolved_by_source": dict(nt_fill_counts),
                "zero_sign_recovered_by_source": dict(sign_fill_counts),
                "sources": [
                    {"name": "Male CNS v1.0 secondary NT predictions", "license": "CC-BY 4.0"},
                    {"name": "FlyWire v783 (139,248 whole-brain neurons)", "license": "CC-BY 4.0"},
                    {"name": "MANC v1.2.1 (23,650 VNC neurons)", "license": "CC-BY 4.0"},
                    {"name": "BANC v888 (188,508 female whole-CNS neurons)", "license": "CC-BY 4.0"},
                    {"name": "Hemibrain v1.2.1 (21,739 central brain neurons)", "license": "CC-BY 4.0"},
                ],
            },
        }
        (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

        new_summary = dict(base_summary)
        new_summary["E_raw"] = raw_total_at_minw
        new_summary["E_nz"] = int(len(w_scaled))
        new_summary["synapses_raw"] = syn_total_at_minw
        new_summary["synapses_active"] = syn_active
        new_summary["provenance_file"] = "provenance.json"
        (out_dir / "summary.json").write_text(json.dumps(new_summary, indent=2), encoding="utf-8")
        print(f"WROTE {folder_name}: E_raw={raw_total_at_minw:,}, E_nz={len(w_scaled):,}, syn_active={syn_active:,}, VRAM~{(len(w_scaled)*8)/1e6:.1f} MB", flush=True)

    print(f"All done in {time.perf_counter()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()

