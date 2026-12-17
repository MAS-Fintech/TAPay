# External baselines

These ten implementations use TAPay's payment simulator, task format and scoring functions. Each method supplies its own agent workflow, role prompts and tool permissions. All three TAPay modules are disabled for these runs.

## Run

Use the [repository setup](../README.md) and run the commands from the repository root.

Check all ten methods on one task without an API key. The scripted replay uses the reference labels to exercise the workflow.

```bash
python -m baselines --method all --input datasets/hard_55.jsonl --output outputs/baseline-smoke --limit 1 --mock
```

For model inference, copy [llm.example.ini](../config/llm.example.ini) to `config/llm.ini`, select the model and endpoint, and set the API key in the configured environment variable. Run a single method on the shopping dataset with the following command.

```bash
python -m baselines --method react --input datasets/ecommerce-payment.jsonl --output outputs/react-shopping --rounds 5
```

Use a new output directory for each run. The default is one round on all rows of the input file. Use `--split`, `--limit` or repeated `--case-id` arguments to select tasks. Use `--config-llm` to select a different local connection file.

## Methods

| Method | Implementation | Payment workflow |
|---|---|---|
| IOC | [ioc](ioc.py) | Interpret the request, optimize the plan and control execution. |
| Arbiter | [arbiter](arbiter.py) | Generate a candidate, apply deterministic checks and review semantic alignment. |
| EconEvals | [econevals](econevals.py) | Require tool calls and reserve the last query for decision submission. |
| ReAct | [react](react.py) | Alternate reasoning, actions and observations in one agent. |
| HMASP | [hmasp](hmasp.py) | Route a request down a four-level hierarchy and return the result through the supervisor. |
| AgentPrune | [agentprune](agentprune.py) | Prune messages using fixed role weights and payload presence over at most two rounds. |
| MacNet | [macnet](macnet.py) | Connect three actors with two edge critics. |
| RTADev | [rtadev](rtadev.py) | Check alignment up to three times and send feedback to the generator. |
| AgentDropout | [agentdropout](agentdropout.py) | Remove duplicate information and drop roles with no new contribution before round two. |
| MetaGPT | [metagpt](metagpt.py) | Pass requirements and proposals through a shared message pool for validation. |

AgentPrune and AgentDropout use training-free payment adaptations. The [shopping adapter](shopping_adapter.py) gives roles with environment access the product search and product details tools.

## Configuration and outputs

[baseline_configs.json](baseline_configs.json) lists the experiment settings, tool permissions and method parameters. The runner reads the shared execution limits and release policy from this file. The local LLM configuration controls the active model and client settings. Each Python implementation defines its workflow and prompts. [role_prompts.json](role_prompts.json) contains the expanded static prompts for inspection.

The run directory contains `run.json` and one folder per method and round. Each folder holds `predictions.jsonl`, `metrics_per_case.jsonl` and `metrics_summary.json`. The [shared scorer](../model/scoring/rq2_metrics.py) uses the task's workflow reference when available and falls back to the method's [reference trajectories](workflow_refs/) for HF1 and ASR. See the [evaluation definitions](../README.md) for metric denominators and aggregation across rounds.
