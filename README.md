# HLSClaw

HLSClaw is a skill-based agentic HLS optimization framework for C/C++ kernels.
An LLM agent combines synthesis feedback, retrieved HLS knowledge, source
restructuring, differential C simulation, and pragma design space exploration
(DSE) to optimize a design toward a user-specified goal and target constraints.
The repository includes the LangGraph orchestration code, reusable skills, and
two small motivation examples under `motivations/`.

## Framework Overview

The framework follows the feedback-driven optimization loop illustrated in the
paper. Skills package executable scripts, domain references, and instructions
that the agent discovers at runtime.

```mermaid
flowchart LR
    Input["C/C++ or HLS design + user goal"] --> Plan["Analysis and planning"]
    Plan -->|"Optimization plan and bottleneck diagnosis"| Rewrite["Code restructuring"]
    Rewrite --> Verify{"Differential Vitis C-sim"}
    Verify -->|"Fail: diagnostics"| Rewrite
    Verify -->|"Pass"| DSE["Directive search and HLS synthesis"]
    DSE -->|"QoR reports and feedback"| Plan
    DSE -->|"Best candidate for next iteration"| Rewrite
    DSE -->|"Finish"| Output["Best design, pragmas, and QoR reports"]
```

The diagram summarizes the framework; the current implementation uses
conditional routing in `langgraph_agent.py`:

- **Analysis and planning:** `profiling` runs synthesis and analyzes bottlenecks;
  `kg-rag` retrieves relevant strategies from HLS documentation to guide hardware
  rewrites.
- **Code restructuring:** `rewrite` supports both plain C/C++ transformations
  and HLS-oriented restructuring. With `--input-mode plain_c`, a software rewrite
  and C-sim check precede KG-RAG and the hardware loop. With `hls_native`, the
  workflow enters the hardware loop after initial analysis.
- **Functional validation:** software and hardware rewrites are compared with
  the original design using identical deterministic inputs in Vitis C-sim.
  Only passing candidates advance. This is differential testing; coverage
  depends on the generated inputs and configured numerical tolerances.
- **Directive search:** `pragma-tuning` generates candidates and `pragma-dse`
  evaluates them with Vitis HLS. Failed synthesis, unproductive searches, and
  QoR feedback can trigger another KG-RAG/hardware-rewrite round within the
  configured iteration limit.

The paper's five skill roles map to these repository modules:

| Framework role | Repository skill | Purpose |
| --- | --- | --- |
| Profiling | [`profiling`](skills/profiling/SKILL.md) | Synthesis reports and bottleneck analysis |
| KG-RAG | [`kg-rag`](skills/kg-rag/SKILL.md) | Documentation-grounded strategy retrieval |
| Rewrite | [`rewrite`](skills/rewrite/SKILL.md) | Software and hardware source restructuring |
| Fuzzing / differential C-sim | [`csim-verification`](skills/csim-verification/SKILL.md) | Compare original and rewritten designs |
| DSE Engine | [`pragma-tuning`](skills/pragma-tuning/SKILL.md), [`pragma-dse`](skills/pragma-dse/SKILL.md) | Generate and evaluate directive configurations |

Context management supports the loop: **Top States** maintains orchestration
state and user specifications; **ScratchPad** carries analyses, commands, and
artifact paths; **Artifacts** preserves generated designs, scripts, and reports.
Rewrite references and self-updating lesson memory retain reusable optimization
experience. Persistent checkpoints support resuming a run.

## Repository Layout

- `run.py`: main command-line entry point for the end-to-end optimization flow.
- `agent.py`, `langgraph_agent.py`, `config.py`: agent runtime, state machine, and
  provider configuration.
- `skills/`: modular workflow stages for profiling, software rewrite,
  differential Vitis C-sim verification, knowledge retrieval, pragma tuning, and
  pragma DSE.
- `motivations/atax/` and `motivations/conv2d/`: example kernels and Vitis HLS
  TCL scripts.

## Requirements

The full workflow expects:

- Python 3.10 or newer.
- Python packages: `requests`, `langgraph`, and optionally `google-genai` if
  using the Gemini provider.
- AMD Vitis HLS in `PATH` for profiling, differential C-sim verification, and
  pragma DSE stages.
- An API key for one supported LLM provider, supplied through environment
  variables such as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`,
  `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, or `CUSTOM_API_KEY`.

Minimal Python setup:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install requests langgraph
```

For Gemini:

```bash
python -m pip install google-genai
```

## Quick Sanity Checks

Check that the CLI loads:

```bash
python run.py --help
```

Run one included Vitis HLS example directly:

```bash
cd motivations/atax
vitis_hls -f naive.tcl
```

The TCL scripts use paths relative to their own directories, so they can be run
after moving or unpacking the repository.

## Running the End-to-End Workflow

Set an LLM provider key first.  For example, define `OPENAI_API_KEY` in your
shell environment before launching the runner.

Then launch a run:

```bash
python run.py \
  --provider openai \
  --input-mode plain_c \
  --code motivations/atax/naive.cc \
  --req motivations/atax \
  --top dut
```

For HLS-native input code, use:

```bash
python run.py \
  --provider openai \
  --input-mode hls_native \
  --code motivations/atax/hls_rewrite.cc \
  --req motivations/atax \
  --top dut
```

Run outputs, checkpoints, logs, generated candidates, and HLS reports are written
under `runs/` by default.  This directory is intentionally ignored by git.
Local credentials and provider settings, generated retrieval libraries, and
paper camera-ready packages and audit directories are also excluded from git.

## Useful Options

- `--thread-id <id>`: choose a stable checkpoint thread ID.
- `--resume --thread-id <id>`: resume a saved workflow.
- `--list-threads`: list saved workflow threads.
- `--pragma-dse-jobs <n>`: set pragma-DSE parallelism.
- `--pragma-dse-candidate-timeout-sec <seconds>`: set per-candidate Vitis HLS
  timeout; use `0` to disable the timeout.

## Open-Source Model Evaluation on Huawei Ascend Server

In addition to commercial API backends, we evaluated deploying open-source LLMs
— specifically **Qwen2.5** and **openPangu** — on a Huawei Ascend server for
local inference and integration with HLSClaw.

### Ascend Environment

- **Hardware:** 8x Huawei Ascend 910B1 NPUs (64 GiB HBM each) and a 192-core
  Kunpeng 920 CPU.
- **Software stack:** CANN 8.5.2, PyTorch 2.7.1, TorchNPU 2.7.1.post2, and
  Hugging Face Transformers 4.53.3.
- **Precision:** BF16 across all evaluated models.

### NPU Inference Validation

We validated autoregressive inference on Huawei Ascend 910B1 NPUs across both
single-NPU and multi-NPU model sharding configurations:

| Model | NPUs | Generated Tokens | Time (s) | Throughput (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 1 | 93 | 4.57 | 20.35 |
| openPangu-Embedded-7B (`openPangu-7B`) | 1 | 92 | 7.18 | 12.81 |
| Qwen2.5-32B (layer-wise sharded) | 4 | 128 | 32.22 | 3.97 |

### HLSClaw Integration & Benchmark Summary

- **Serving setup:** `openPangu-Embedded-7B` was deployed on a single Ascend
  910B NPU behind a lightweight FastAPI server exposing OpenAI-compatible model
  discovery and chat completion endpoints. HLSClaw communicated with the remote
  Ascend inference server over an SSH tunnel using deterministic decoding
  (`temperature = 0`), a maximum generation length of `4096` tokens, and a
  `600 s` request timeout, without modifying the core agent workflow.
- **HLS optimization comparison:** Evaluated across five benchmarks (`Atax`,
  `BNN`, `GetTanh`, `Substring`, and `GEMM`) using cycle-based worst-case
  latency speedup (assigning `1x` to unsuccessful runs), HLSClaw with
  `openPangu-Embedded-7B` achieved a `2.34x` geometric-mean speedup (including
  `46.35x` on `Atax`, with `-0.30 ns` timing slack), compared with `1.51x` using
  `Qwen2.5-7B-Instruct` (`7.77x` on `Atax`).

### Reference

- Hanting Chen et al., *Pangu Embedded: An Efficient Dual-System LLM Reasoner
  with Metacognition*, arXiv:2505.22375, 2025.

## AI Technical Disclosure (Methodology, Data Governance & Limitations)

This section summarizes the AI working principle, data provenance/usage, and
technical boundaries of HLSClaw for project delivery and review.

### 1. AI Working Principle

- **Dataset, Knowledge Base, and Benchmark Construction:** HLSClaw is an
  **inference-only** agentic optimization framework and does **not** train or
  fine-tune AI model weights. Instead, it combines:
  1. an offline **KG-RAG knowledge library** constructed by parsing public AMD
     Vitis HLS vendor documentation (using MinerU) into a graph-structured
     retrieval store;
  2. a curated **rewrite template library** of 100+ public HLS C/C++
     optimization patterns categorized by bottleneck type, complemented by a
     local self-updating lesson memory (`skills/rewrite/references/`); and
  3. **public academic HLS evaluation benchmarks** (12 kernels from CHStone,
     PolyBench, MachSuite, and Rosetta, plus the 2 motivation kernels in
     `motivations/`).
- **Algorithm Selection:** HLSClaw uses a LangGraph-based closed-loop skill
  orchestrator (`langgraph_agent.py`) with three-layer context engineering
  (`Top States`, `ScratchPad`, `Artifacts`). It selects graph-structured
  retrieval (`kg-rag`) over flat retrieval for bottleneck-to-strategy
  reasoning, pairs LLM source restructuring (`rewrite`) with automated
  differential C simulation (`csim-verification`), and performs three-stage
  constraint-first, goal-aware Pragma DSE (`pragma-dse`: single-site sweep,
  beam expansion with rank-based Boltzmann sampling, and conflict-free
  multi-site search).
- **Data Testing and Validation:** Every rewritten candidate is validated
  against the original kernel via differential Vitis C-simulation using
  identical deterministic fixed-seed inputs (`seed=1`, `trials=8`; exact match
  for integer/fixed-point outputs, `atol=1e-5` / `rtol=1e-5` for floating-point
  outputs). Passing candidates are evaluated by AMD Vitis HLS 2025.2 synthesis
  (targeting AMD U250 at 200 MHz / 5 ns clock period) for cycle latency, timing
  slack, and weighted normalized resource utilization (`ResourceScore`).

### 2. Data Provenance, Compliance, and Usage

- **Compliance & Non-Export:** All evaluation benchmarks, rewrite templates,
  and vendor documentation are publicly available resources used in compliance
  with applicable laws and licenses. No proprietary or Huawei-internal datasets
  are exported or used.
- **Collection Scope, Period, Method, Precision, Responsibility, and Integrity:**
  - *Scope:* Public C/C++ HLS benchmark kernels, public AMD Vitis HLS
    documentation, and public HLS code templates.
  - *Collection period:* Assembled during the HLSClaw development cycle
    (2025–2026) from fixed public releases.
  - *Collection method:* Automated document parsing (MinerU) and manual
    curation from public repositories.
  - *Precision & verification:* Deterministic C-sim checks (`atol=1e-5`,
    `rtol=1e-5`), Vitis HLS 2025.2 synthesis reports, and BF16 precision for
    open-source Ascend NPU inference.
  - *Responsible maintainers:* HLSClaw project authors (HKUST ECE, Prof. Wei
    Zhang's research group).
  - *Authenticity & closed-set reproducibility:* Benchmark sources and
    knowledge libraries are preserved untampered in versioned repositories;
    each run archives its input code, generated candidates, synthesis reports,
    and full logs under `runs/`.
- **Model Usage Mode:** Pre-trained LLMs (including locally served
  `openPangu-Embedded-7B` and `Qwen2.5`) are used strictly for **inference**.
  No model training or fine-tuning is performed, so training-dataset retention,
  intermediate training-state registration, and training-process logging do not
  apply.

### 3. AI Technical Scope, Limitations, and Runtime Data Requirements

- **Intended Purpose:** Automated C/C++ source-to-source restructuring and
  pragma directive search for FPGA High-Level Synthesis (HLS) optimization.
- **Technical Limitations:**
  - LLM-generated rewrites may introduce functional errors or timing
    violations. Differential Vitis C-sim and synthesis gating reject invalid
    candidates, but differential testing coverage is bounded by generated fuzz
    inputs and configured numerical tolerances rather than formal equivalence
    proof.
  - Achievable speedup and timing closure depend on kernel structure, DSE
    budget, Vitis HLS version, and base model capability. Smaller open-source
    7B models (e.g., `openPangu-Embedded-7B`, `Qwen2.5-7B-Instruct`) yield
    lower overall speedups than larger commercial models and may occasionally
    produce negative timing slack (e.g., `-0.30 ns` on `Atax` for
    `openPangu-7B`).
  - Outputs are intended for HLS design exploration and require standard
    downstream RTL simulation and Vivado implementation sign-off before
    production deployment.
- **Runtime Data Requirements:**
  - A valid, C-simulatable C/C++ kernel source file (`--code`) and top-level
    function name (`--top`).
  - A valid JSON requirement file (`--req`, e.g., `requirement.json`)
    specifying `target_device`, `clock_frequency_mhz`, and
    `target_optimization`.
  - AMD Vitis HLS available in `PATH` and valid LLM API credentials or a
    reachable OpenAI-compatible inference endpoint.
