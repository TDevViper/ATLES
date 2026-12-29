# Module 7: Deterministic Explainer (`reports/explain_v1/`)

Template-based, deterministic explainer with **no LLM calls** and **no new heavy dependencies**.

## Metric Definitions

- **`revisit_count`**: total number of extra visits to cells already visited earlier in the episode (`sum(max(0, visits[cell] - 1))`). Note: optimal key/door routes through dead-end corridors naturally incur revisits.
- **`backtrack_count` ("immediate reversal")**: number of steps `t >= 1` where the agent moved to a different cell (`positions[t+1] != positions[t]`) that equals `positions[t-1]`. Does **not** count wall bumps (`positions[t+1] == positions[t]`) or multi-step cycles (e.g., 4-step loops produce `0` immediate reversals).
- **`bump_count` ("blocked move")**: number of movement actions (`UP`, `DOWN`, `LEFT`, `RIGHT`) where `positions[t+1] == positions[t]`.
- **`cycle_distinct_cells`**: on repeated visits to `most_visited_cell`, the number of distinct cells in the final span between consecutive visits `positions[idxs[-2]:idxs[-1]]`.
- **`path_length_ratio`**: `steps / astar_steps`, computed **only on successful episodes** (`outcome == "goal"`). Non-success episodes state `steps` and `astar_steps` separately with no ratio.
- **`ent_first10`**: mean predictive entropy of the frozen 5-member `bc_n1500` ensemble (`bc_n1500_ens5`) evaluated on **that episode's own first `min(10, T)` visited states**. **Rule for short episodes**: if an episode visits fewer than 10 states, `ent_first10` averages over all visited states and the explanation explicitly reports the exact count with `(fewer than 10 steps)`.
- **Suggestions**: failures and detours are phrased as options (`"One option is to ..."`), never as claims about internal model causes. Optimal successes state `"No follow-up is suggested for this run."`
- **Abstention sanity check label**: `"val, threshold chosen on val_b"` (diagnostic only, not used for tuning; threshold `0.2782882208004594` from `PROTOCOL.md`).
