# Benchmark 0.2 · first-episode-v2

[中文协议与任务验收表](verified.zh-CN.md) · [Environment API](environment-contract.md) · [Regression tests](../tests/test_verified_benchmark.py)

## Run and validate

From the source root, install requirements.txt using Python 3.10 and the appropriate PyTorch build. Run this CPU development check before allocating compute.

~~~bash
python -m pytest -q tests/test_verified_benchmark.py
python -m scripts.run_experiment --smoke
python -m scripts.aggregate_5seed --smoke
~~~

The smoke run uses seed 733 and eight test replicas. Its results live under results/verified/smoke. To run the formal protocol for one task, use the following commands.

~~~bash
python -m scripts.run_experiment --tasks docking --backend gpu
python -m scripts.aggregate_5seed --tasks docking
python -m scripts.benchmark_space
~~~

Omitting the task filter selects nine tasks, giving 135 training runs. The phase selector supports train, baselines and eval. Default parallelism is one worker. Historical reports use different dynamics, seeds and scoring.

## Comparison rules

- Compare scratch PPO, BC-initialized PPO and residual PPO to the default controller under the same nominal T0 configuration. The landing task pins version v1 and 40 Hz. The individual training entry points may have other defaults.
- Use train seeds 11, 22, 33, 44, 55. Evaluate final checkpoints on seeds 5011, 5022, 5033, 5044, 5055 with 1024 replicas each. Keep tuning and model selection separate. A set used for tuning must be retired from final scoring.
- Store the first complete episode per replica. The aggregator verifies checkpoint and configuration hashes, the initial policy observation hash, the seed matrix, training budget, replica order, returns and counts. Initial observation agreement alone cannot establish equality of hidden state or future disturbances.
- Average the five test scores within each training seed. Report the mean, sample standard deviation and worst training seed. Baseline SD measures variation across evaluation seeds. Paired wins and losses reuse scenarios across independent training runs. Avoid treating those pairs as independent training seeds.
- Report expert interactions and fitting costs separately from the fixed PPO interaction budget. The BC recipe requests a full horizon, 100 epochs, batch size 8192 and learning rate 0.001. These are starting values without a new tuning study.
- Residual PPO starts at zero deterministic correction. The nominal normalized span is two, so rho 0.05 yields a 0.10 channel limit before optional gates. The saved wrapper restores scaling and clipping. Use the eval flag --residual-off and baseline_eval flag --control with zero, scaled or noise for controls excluded from the formal score.

## What the tests cover

| Model | Reference and limits |
|---|---|
| Three waypoint tasks | Collision or exit takes precedence over waypoint credit. Fixed-wing terminal observations honor the sensor delay. Aerodynamics still need independent flight data. |
| Tracking | Visibility over a fixed mission window. Geometric visibility cannot establish detector accuracy. |
| Landing | Full-scale v1 uses pd_landing. Both versions score two consecutive seconds of stable contact with different thresholds. Asset inertia needs independent review. |
| Docking and rendezvous | Exact zero-order hold in the linear circular-orbit model. Optional resources add two features. Setting capture_half_angle_deg on docking appends three port-axis components and enforces an approach cone at capture. The angle is a user assumption. Translation alone cannot validate mechanical docking. |
| Attitude | RK4 with ten substeps per decision, shared stage geometry and 11+4N observations. Check inertial angular momentum and quaternion norm. Squared commanded rates are a proxy for effort. |
| Transfer | Double-precision two-body dynamics, analytic mass flow and terminal score above 1e-6. Validate coast drift and independent-axis mass loss. Higher-order gravity and environmental perturbations are outside this model. |

T1 enables default randomization with realistic aerodynamics where supported. T2 widens each base plant interval around its midpoint by a factor of 1.5 and retains realism-specific extras. The supports overlap.

The native policy and terminal observations use borrowed buffers. Clone before the next step. GymVectorAdapter defaults to snapshots. Read control_dt for the elapsed time per decision. Terminal rows carry the pre-reset observation. Use the time_outs mask for bootstrapping.

The throughput harness measures warm batched steps under zero actions and records graph counters and setup cost. Deployment latency and training throughput require separate measurements. FlashSAC can restore replay and optimizer state, with fresh simulator episodes on restart. Only load trusted artifacts. Hashes identify changed files and provide no publisher authentication.
