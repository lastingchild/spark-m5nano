# spark-m5nano — Working Guidelines

- **Language**: Write all repository documentation, session logs, plans, comments, and commit messages in **100% English** (keep Korean only inside benchmark/test prompt fixtures such as `tools/bench_m5nano.py`).
- **Benchmarking**: Always run engine tuning and modification benchmark comparisons with unlocked GPU and CPU clocks (`nvidia-smi -rgc` and full `cpuinfo_max_freq` / `performance` governor on `spark-head` and `spark-worker`), never capped clocks.
- **Logging**: Follow [docs/README.md](docs/README.md).
  - Add one session log per session under `docs/sessions/`.
  - Update `docs/kernel-map.md` whenever kernels change, and record rejected attempts in `docs/rejected.md`.
  - Never commit cluster hostnames, private LAN/RoCE IPs, local user home paths, or tokens; keep all node-specific values in gitignored `.env.local`.
