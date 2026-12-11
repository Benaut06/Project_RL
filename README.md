# Traffic-rl

Multi-agent reinforcement learning and baseline controllers for traffic signal control on a SUMO grid under dynamic road closures with automatic vehicle rerouting.

## Modeling Overview

- **Agents**: One agent per signalized intersection (`3x3` grid = 9 agents; signal phases within each intersection are coordinated via SUMO).
- **Graph Representation**: 9 nodes and 24 directed edges (12 bidirectional roads), expanded with reverse edges and a direction flag into `edge_index` of shape `(2, 48)` and `edge_attr` of shape `(48, 6)` (with node features `in_dim = 19` for the GNN-DQN model).
- **Virtual Capacity**: Defined per direction in `src/capacity.py` (`DEFAULT_CAP = 30`, with custom overrides in `CAP`). Used for graph observations and occupancy metrics (`0` when closed, scaled by open/total lanes on partial closures; SUMO does not physically enforce it).
- **Dynamic Closures**: Stochastic interior road closures drawn at each decision step (`delta_time = 10s`), configured in `src/config.py` (`P_CLOSE = 0.15`, `P_FULL = 0.9`, `DURATION = (60, 300)`, `MAX_CLOSED = 2`). Dynamic rerouting is enabled in SUMO so vehicles detour around blocked links.

## Project Structure

```text
RL/
├── README.md
├── requirements.txt
├── data/sumo/                  # generated SUMO network and route files
├── outputs/                    # evaluation CSVs, tripinfo XMLs, checkpoints, and plots
├── src/
│   ├── build_grid.py           # generates SUMO grid network and traffic routes
│   ├── capacity.py             # nominal directional road capacities
│   ├── closures.py             # full and partial road closure manager
│   ├── config.py               # closure parameters and SUMO CLI flags
│   ├── graph_obs.py            # directed TLS graph and edge feature builder
│   ├── env_graph.py            # environment wrapper returning graph tensors
│   ├── gnn_model.py            # GraphDQN architecture and batch topology helpers
│   ├── dqn.py                  # replay buffer, epsilon-greedy selection, and DQN updates
│   ├── evaluate.py             # unified benchmark and disruption-sweep runner
│   └── plot_map.py             # network, signals, and closure visualization
└── scripts/
    ├── common.py               # shared phase-to-lane mapping helper
    ├── check_net.py            # verifies signalized intersection count
    ├── run_random.py           # random baseline
    ├── run_fixed_time.py       # fixed-time baseline (fixed_k1, k2, k3, k5)
    ├── run_greedy.py           # greedy baseline (greedy_all, greedy_halt)
    ├── run_max_pressure.py     # max-pressure baseline (standard & closure-aware)
    ├── run_q_learning.py       # tabular Q-learning (standard & closure-aware)
    ├── select_q.py             # Q-table checkpoint selection
    ├── run_dqn.py              # GNN-DQN inference policy loader
    ├── inspect_pt.py           # inspects saved PyTorch checkpoints
    ├── watch.py                # visualizes any method in sumo-gui
    ├── test_graph.py           # tests graph construction under closures
    ├── test_env_graph.py       # tests graph environment wrapper
    ├── plot_snapshot.py        # renders network state snapshots
    └── plot_pclose.py          # plots sensitivity curves across sweep parameters
```

## Setup

1. Install **SUMO** (tested with `1.28.0`) and ensure `SUMO_HOME` and `sumo` are configured.
2. Create a Python `3.11` virtual environment and install dependencies:

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

   *Note*: `pettingzoo==1.24.3` is required for compatibility with `sumo-rl`. On Linux/macOS, activate `.venv/bin/activate` and replace `.exe` calls (`netgenerate.exe`, `netconvert.exe`) in `src/build_grid.py` if needed.

## Usage

Run all commands from the project root (`RL/`) with the virtual environment activated.

### 1. Build Network & Verify

```powershell
python src/build_grid.py
python scripts/check_net.py data/sumo/grid.net.xml
python scripts/test_graph.py
python scripts/test_env_graph.py
```

### 2. Watch a Policy in SUMO-GUI

```powershell
python scripts/watch.py --method greedy_all --closures 1
python scripts/watch.py --method dqn --seed 100 --num-seconds 900 --delay 150
```

### 3. Benchmark & Disruption Sweeps (`evaluate.py`)

Available methods: `random`, `fixed_k1`, `fixed_k2`, `fixed_k3`, `fixed_k5`, `greedy_all`, `greedy_halt`, `maxpressure`, `maxpressure_closure`, `q_learning`, `q_aware`, `dqn` (methods with missing checkpoints are automatically skipped).

```powershell
# Quick sanity check
python src/evaluate.py --methods fixed_k3 --seeds 100 --closures 0 --num-seconds 600

# Full benchmark (with and without closures across default test seeds 100..104)
python src/evaluate.py

# Parameter sweeps (cartesian product; outputs runs.csv, summary.csv, and tripinfo/)
python src/evaluate.py --p-close 0 0.05 0.1 0.15 --out outputs/eval_pclose
python src/evaluate.py --p-close 0.1 --p-full 0 0.5 1 --out outputs/eval_pfull
python src/evaluate.py --p-close 0.2 --max-closed 1 2 3 --out outputs/eval_maxclosed
python src/evaluate.py --methods dqn greedy_all --p-close 0.1 --default-cap 15 30 45 --out outputs/eval_cap
```

### 4. Generate Plots

```powershell
python scripts/plot_snapshot.py
python scripts/plot_comparaison.py
python scripts/plot_convergence.py

# Sensitivity curves from evaluate.py sweeps
python scripts/plot_pclose.py outputs/eval_pclose/runs.csv
python scripts/plot_pclose.py outputs/eval_pfull/runs.csv --x p_full
python scripts/plot_pclose.py outputs/eval_maxclosed/runs.csv --x max_closed
python scripts/plot_pclose.py outputs/eval_cap/runs.csv --x default_cap --metric trip_duration
```

## Key Parameters

| Parameter | Location |
|---|---|
| Grid dimensions, road length, speed limit, lanes, traffic demand | `src/build_grid.py` |
| Virtual directional capacities (`DEFAULT_CAP`, `CAP`) | `src/capacity.py` |
| Closure probability (`P_CLOSE`), full-closure share (`P_FULL`), `DURATION`, `MAX_CLOSED`, `SUMO_CMD` | `src/config.py` |
| Simulation horizon (`NUM_SECONDS = 3600`), step size (`DELTA_TIME = 10`), yellow/min-green times, checkpoint paths | `src/evaluate.py` |
