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

### 2. Antlune WormMind 3D (*Caenorhabditis elegans*)

Full OpenWorm `c302` / Cook et al. (2019) hermaphrodite connectome (302 neurons, 3,638 chemical synapses, 2,168 gap junctions, 95 body-wall muscles) driving agar resistive-force-theory (RFT) sinusoidal locomotion, omega-turns, chemotaxis, and 6 interactive behavioral trials.

| WormMind 3D Overview & Trials | Agar Locomotion Close-Up |
|---|---|
| ![WormMind Overview](docs/screenshots/wormmind_overview.png) | ![WormMind Close-Up](docs/screenshots/wormmind_closeup.png) |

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

### 3. Embodied LLM Supermind (`embodied_chat/`)
- Connects local or cloud language models (via Ollama) to live connectome telemetry (firing rates, active behavior state, energy, hunger, dopamine, octopamine, serotonin, physiological stress).
- Logs every interaction paired with physiological state transitions into an episodic memory store and structured LoRA JSONL dataset, with one-click local Ollama model consolidation.

### 4. Antlune Organism Integration
- Unified alongside original C++ and JAX artificial life engines (**Avida 2.14.0**, **Aevol 9.4.0**, **FlowLenia JAX**, **pymdp 1.0.5**, **Particle Life**, **Neural CA**) inside [farulev/antlune-windows](https://github.com/farulev/antlune-windows).

---

## Next Research Milestone: Neuromodulator-Driven Online LoRA Adaptation

Current embodied chat couples live connectome telemetry to an LLM through real-time state conditioning, episodic memory retrieval, and offline dataset consolidation.

The next core research milestone is **weight-level online LoRA adaptation** of an embodied LLM driven directly by biological neuromodulatory reward and pain signals (**dopamine**, **octopamine**, **serotonin**, and **physiological stress**) generated by the running whole-brain connectome simulations. Instead of relying solely on prompt context or episodic RAG, synaptic and homeostatic outcomes from the simulated organism will continuously modulate low-rank adapter weights, enabling genuine continuous experiential plasticity grounded in an embodied connectome.

---

## Quick Start

### WormMind 3D (ready out of the box)
All OpenWorm `c302` connectome files are included in `wormmind/connectome/`.

```bash
cd wormmind
pip install numpy scipy
python wormmind_service.py
# Open http://127.0.0.1:18510
```

### FlyMind 3D
The `iDrosophila1` metabolic model, 3D brain visualization map, and NeuroMechFly v2 micro-CT exoskeleton mesh (`nmf_fly.bin`) are included. Because the full sparse FlyWire v783 synaptic weight matrix (`flywire_v783_csc.npz`) exceeds GitHub's file size limit, download the FlyWire v783 connectome data (Shiu et al. 2024 / FlyWire Codex) and place `flywire_v783_csc.npz` in your local FlyMind data directory before starting the service:

```bash
cd flymind
pip install numpy scipy
python flymind_service.py
# Open http://127.0.0.1:18500
```

---

## References & Data Sources
- Shiu, P. K. et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing*. Nature, 634, 210-219. (FlyWire v783 connectome)
- Wang-Chen, S. et al. (2024). *NeuroMechFly v2: simulating embodied sensorimotor control in adult Drosophila*. Nature Methods. (`NeLy-EPFL/flygym`)
- Cook, S. J. et al. (2019). *Whole-animal connectomes of both Caenorhabditis elegans sexes*. Nature, 571, 63-71. (OpenWorm `c302`)
- Bentley, B. et al. (2016). *The Multilayer Connectome of Caenorhabditis elegans*. PLOS Computational Biology.

## License
MIT License - Copyright (c) 2026 Rodion Farulev (FARULEV)
