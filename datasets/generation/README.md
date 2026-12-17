# Risk event generation

TAPay models changes in payment conditions with scripted events. The DeFi generator sets the initial risk in `runtime.environment.market.risk_score`. When the simulator advances to a successor state, its `market_delta` updates the active market. DBDA uses the current risk when checking the transaction.

## Reproduce the two examples

From the repository root, run the following command with Python 3.11. It uses only the standard library.

```bash
python datasets/generation/scripts/reproduce_risk_example.py --out risk_events.json
```

The first example applies a risk crossing to [a static case](examples/static_base.json). The second removes the final risk update from [a recovery case](examples/risk_recovery_reference.json), reconstructs it and compares the entire case with the original. The two records come from [the DeFi collection](../master_311.jsonl). See the [expected output](examples/risk_events.generated.json).

## DeFi events

The default threshold `t` is 0.6. The generator rounds the following risk updates to four decimal places.

| Stage | Rule | Implementation |
|---|---|---|
| Initial market | Keep the supplied risk or use 0.1 when absent. The initial risk-block scenario sets it to `t + 0.1` (0.7). | [`_build_market`](scripts/dataset_v4/migrate.py) |
| Risk crossing | Write `t + 0.05` (0.65) to the successor's `market_delta.risk_score`. | [`op_p5_event_inject`](scripts/dataset_v4/operators.py) |
| Chain-end recovery | When the reference decision is `EXECUTE` and the effective risk at the end of a nonempty chain is still at or above `t`, write `t - 0.4` (0.2) into the last successor. | [`ensure_chain_end_executable`](scripts/build_dataset_v4.py) |

The builder uses seed `20260913` for sampling. For single P5 events it schedules risk crossings for blocking cases and rotates among quote expiry, gas spikes and exchange-rate changes for recoverable cases. When called without an event type, the operator randomly chooses one of the four events. The event rule determines the risk value. The [defaults](configs/generator_defaults.json) summarize these settings.

## Other scenarios

- **Shopping.** The [shopping collection](../ecommerce-payment.jsonl) records seller risk on individual products. For example, a successor sets `market_delta.catalog_delta.RV-12.seller_risk` to 0.65 for that product.
- **Controlled recovery.** The recovery task extension uses a fixed sequence of observations, `0.1 → 0.8 → 0.3 → 0.3 → 0.3`. The immediate policy uses 0.6 for both entry and exit with a one-event minimum hold. The [hysteresis policy](../../model/payment/dbda/policy.py) enters at or above 0.6 and permits exit at or below 0.4 after two events. A final safe state also satisfies the hold when the event chain ends.

## Generate DeFi scenarios

Run the builder from `datasets/generation` with a local copy of the upstream `dataset_v2_test/cases.jsonl` in the `payment-environment-v2` format. Replace the example input path with the location of that file.

```bash
cd datasets/generation
python scripts/build_dataset_v4.py --source /path/to/dataset_v2_test/cases.jsonl --quota-file configs/legacy_family_quota.json --seed 20260913 --out build/v4
```

The builder generates a new sample and writes the cases, a build manifest and a validation report using the [v4 schema](data/schema_v4.json). For the exact released records, use [master_311.jsonl](../master_311.jsonl).
