# Antlune FlyMind & WormMind 3D

Open-source whole-brain connectome simulations for adult *Drosophila melanogaster* (**FlyMind 3D**) and *Caenorhabditis elegans* (**WormMind 3D**), connected to an **Embodied LLM Supermind** and unified inside the native Windows desktop application [Antlune](https://github.com/farulev/antlune-windows).

Created by **Rodion Farulev (FARULEV)** - [farulev.com](https://farulev.com)

---

## Live Screenshots

### 1. Antlune FlyMind 3D (Adult *Drosophila melanogaster*)

Biophysical FlyWire v783 whole-brain connectome (138,639 neurons, 54.49M synapses) driving a NeuroMechFly v2 micro-CT exoskeleton with tripod gait kinematics and tucked-leg flight biomechanics, plus live physiology, `iDrosophila1` metabolism, aging ODEs, behavioral trials, and embodied chat.

| Ground Tripod Stance (NeuroMechFly v2 Pose) | Low-Altitude Flight (Tucked Legs) |
|---|---|
| ![FlyMind Ground Stance](docs/screenshots/fly_v3_walk_side.png) | ![FlyMind Low Flight](docs/screenshots/fly_v3_low_flight.png) |

![FlyMind Telemetry, Aging ODE, Metabolism & Embodied Chat](docs/screenshots/latest_final_math_llm.png)

### 2. Antlune WormMind 3D v2 (*Caenorhabditis elegans*, full-detail OpenWorm anatomy)

Full OpenWorm `c302` / Cook et al. (2019) hermaphrodite connectome (302 neurons, 3,638 chemical synapses, 2,168 gap junctions, 95 body-wall muscles) driving agar resistive-force-theory (RFT) sinusoidal locomotion, omega-turns, chemotaxis, and 6 interactive behavioral trials.

WormMind 3D v2 renders the worm large and in full anatomical detail, using the real OpenWorm 3D morphology dataset (`wormmind/static/openworm_anatomy_3d.json`, built from 303 OpenWorm `c302` NeuroML2 cell morphologies): 303 somata and 1,738 neurite polylines (4,314 segments) placed in body-local coordinates, so the whole nervous system bends smoothly with crawling. The anatomy layers include a translucent cuticle with circumferential annuli, all 95 individual rhomboid body-wall muscle cells arranged in 4 quadrants and contracting live from connectome muscle activity, a two-bulb muscular pharynx with a pulsing three-part grinder, an intestine of 20 paired cells with lipid granules, and a U-shaped gonad with eggs and vulva. Macro camera presets (`Всё тело`, `Голова и глотка`, `Середина тела`, `Хвост`) and layer toggles (`Кутикула`, `Мышцы (95)`, `Нейроны (302)`, `Органы`, `Градиенты`, `Рентген 302`) let you inspect every region.

| Whole Body Overview (Macro Framing) | Head and Pharynx Macro |
|---|---|
| ![WormMind v2 Overview](docs/screenshots/wormmind_v2_overview.png) | ![WormMind v2 Head Macro](docs/screenshots/wormmind_v2_head_macro.png) |

| Midbody Macro (Muscles, Intestine, Gonad) | X-Ray View of the 302 Neurons |
|---|---|
| ![WormMind v2 Midbody Macro](docs/screenshots/wormmind_v2_midbody_macro.png) | ![WormMind v2 X-Ray 302](docs/screenshots/wormmind_v2_xray_302.png) |

### 3. Unified Antlune Desktop App & Embodied Organism Chat

All 9 artificial-life worlds and biological connectome simulations run inside [Antlune for Windows](https://github.com/farulev/antlune-windows) with automatic background pausing on tab switch and direct embodied chat from the `+` menu.

| Unified Organisms Hub (9 Worlds & Connectomes) | Embodied Drosophila Chat + Experience Consolidation |
|---|---|
| ![Unified Organisms Hub](docs/screenshots/01_organisms_unified.png) | ![Embodied Fly Chat](docs/screenshots/03_embodied_fly_chat.png) |

![Antlune Original C++/JAX Artificial Life Engines](docs/screenshots/organism_original_live.png)

---

## Architecture & Scientific Grounding

### 1. FlyMind 3D (`flymind/`)
- **Whole-Brain Connectome**: Real FlyWire v783 adult *Drosophila* connectome (**138,639 neurons**, **54,492,922 synapses**) modeled with leaky integrate-and-fire (LIF) dynamics following Shiu et al. (*Nature*, 2024).
- **Body & Biomechanics**: Micro-CT exoskeleton mesh (`nmf_fly.bin`) and tripod stance joint kinematics derived from **NeuroMechFly v2** (`NeLy-EPFL/flygym`), with natural rest/grooming/feeding cycles, surface-grounded tripod walking, and flight leg-tucking kinematics across all altitudes.
- **Metabolism & Aging**: Genome-scale metabolic network `iDrosophila1` (`models/iDrosophila1.json`) coupled with an Insulin/Akt/mTORC1/dFOXO ODE aging module (`flymind_aging_ode.py`).
- **Behavioral Trials & Telemetry**: Interactive trials (odor chemotaxis, optogenetic/sensory perturbation, feeding, stress, aging acceleration) served via HTTP/WebGL (`flymind_service.py`, `static/index.html`).

### 2. WormMind 3D (`wormmind/`)
- **Whole-Brain Connectome**: Real **OpenWorm `c302`** / Cook et al. (2019) *C. elegans* hermaphrodite connectome (`connectome/herm_full_edgelist.csv`, `owmeta_cache.json`, `Bentley_et_al_2016_expression.csv`) containing all **302 named neurons**, **3,638 chemical synapses**, **2,168 electrical gap junctions**, **95 body-wall muscles**, and **22 pharyngeal muscles**.
- **Agar Biomechanics**: Resistive-force-theory (RFT) sinusoidal undulation, forward/reverse wave propagation, omega-turn reorientations, and gradient chemotaxis.
- **6 Behavioral Trials**: Interactive sensory, touch, chemotaxis, and neuromodulatory trials (`wormmind_engine.py`, `wormmind_service.py`, `static/index.html`).
- **v2 Anatomical 3D Model**: Real OpenWorm `c302` NeuroML2 (VirtualWorm) 3D morphological reconstructions, exported as `static/openworm_anatomy_3d.json` (303 cell morphologies, 1,738 neurite polylines, 4,314 segments) and rendered in body-local coordinates that follow the crawling body. Anatomy layers: translucent cuticle with annuli, 95 individual 4-quadrant body-wall muscles driven by per-muscle activity from the engine, two-bulb pharynx with pulsing grinder, intestine with 20 paired cells and granules, U-shaped gonad with eggs and vulva, nerve ring, ventral and dorsal nerve cords, commissures, and amphid dendrites. Macro camera presets and layer toggles are built into the UI.

### 3. Native Fly Simulation and Fly Brain Arena (`flymind/native_sim_server.py`, `flymind/fly_brain_app/`)
- `native_sim_server.py` runs the MuJoCo fly body with flight control (`flymind_flight.py`) and a CUDA spiking network (`flymind_cuda.py`) built from full connectome caches.
- `flymind/fly_brain_app/` contains the fly brain arena, adapted from the MIT-licensed [Lulzx/fly-brain](https://github.com/Lulzx/fly-brain) project (license in `LICENSE_fly-brain.txt`). `flymind_service.py` serves its built pages from `fly_brain_app/dist/`.
- The generated native caches (`native_cache*/`) and the raw connectome downloads are not stored in this repository. Rebuild caches with `node flymind/build_native_cache.mjs` or `python flymind/build_full_connectome.py` after placing the source data.

### 4. AntMind 3D (`antmind/`)
- Ant connectome and 3D ant body view shown in the Ant tab of the Antlune desktop app. Includes the MIT license of the upstream ant model (`I2Bot-license.txt`).

### 5. WormMind Reference C. elegans Simulation (`wormmind/celegans_sim/`, `wormmind_celegans.py`)
- Reference worm body and nervous system simulation used by `wormmind_engine.py`, together with the worker pool (`wormmind_pool.py`), the fast engine (`wormmind_fast.py`) and the mega cortex (`wormmind_mega.py`).

### 6. Embodied LLM Supermind (`embodied_chat/`)
- Connects local or cloud language models (via Ollama) to live connectome telemetry (firing rates, active behavior state, energy, hunger, dopamine, octopamine, serotonin, physiological stress).
- Logs every interaction paired with physiological state transitions into an episodic memory store and structured LoRA JSONL dataset, with one-click local Ollama model consolidation.

### 7. Antlune Organism Integration
- Unified alongside original C++ and JAX artificial life engines (**Avida 2.14.0**, **Aevol 9.4.0**, **FlowLenia JAX**, **pymdp 1.0.5**, **Particle Life**, **Neural CA**) inside [farulev/antlune-windows](https://github.com/farulev/antlune-windows).

---

## Next Research Milestone: Neuromodulator-Driven Online LoRA Adaptation

Current embodied chat couples live connectome telemetry to an LLM through real-time state conditioning, episodic memory retrieval, and offline dataset consolidation.

The next core research milestone is **weight-level online LoRA adaptation** of an embodied LLM driven directly by biological neuromodulatory reward and pain signals (**dopamine**, **octopamine**, **serotonin**, and **physiological stress**) generated by the running whole-brain connectome simulations. Instead of relying solely on prompt context or episodic RAG, synaptic and homeostatic outcomes from the simulated organism will continuously modulate low-rank adapter weights, enabling genuine continuous experiential plasticity grounded in an embodied connectome.

---

## Quick Start

### WormMind 3D (ready out of the box)
All OpenWorm `c302` connectome files are included in `wormmind/connectome/`, and the v2 3D morphology dataset is included as `wormmind/static/openworm_anatomy_3d.json`.

```bash
cd wormmind
pip install numpy scipy
python wormmind_service.py
# Open http://127.0.0.1:18482
```

### FlyMind 3D
The `iDrosophila1` metabolic model, 3D brain visualization map, and NeuroMechFly v2 micro-CT exoskeleton mesh (`nmf_fly.bin`) are included. Because the full sparse FlyWire v783 synaptic weight matrix (`flywire_v783_csc.npz`) exceeds GitHub's file size limit, download the FlyWire v783 connectome data (Shiu et al. 2024 / FlyWire Codex) and place `flywire_v783_csc.npz` in your local FlyMind data directory before starting the service:

```bash
cd flymind
pip install numpy scipy
python flymind_service.py
# Open http://127.0.0.1:18481
```

---

## References & Data Sources
- Shiu, P. K. et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing*. Nature, 634, 210-219. (FlyWire v783 connectome)
- Wang-Chen, S. et al. (2024). *NeuroMechFly v2: simulating embodied sensorimotor control in adult Drosophila*. Nature Methods. (`NeLy-EPFL/flygym`)
- Cook, S. J. et al. (2019). *Whole-animal connectomes of both Caenorhabditis elegans sexes*. Nature, 571, 63-71. (OpenWorm `c302`)
- Bentley, B. et al. (2016). *The Multilayer Connectome of Caenorhabditis elegans*. PLOS Computational Biology.

## License
MIT License - Copyright (c) 2026 Rodion Farulev (FARULEV)
