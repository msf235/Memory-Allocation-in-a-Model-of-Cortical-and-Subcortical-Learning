trap "echo 'Interrupted'; exit 1" SIGINT
ALPHA=0.1
SSMALL=4000
SLARGE=40000
WORKERS=20

FIGPREFIX=""
ERROR="se"

uv run irr_task/run_three_stage_grid.py --K=400 --K-switch=200 --score-mode true-leaf --mem-capacity-list "4, 5, 6, 7, 8" --tree-depth-list "3" --r2=0.0 --ps=".7, .7, .7, .7, .7, .7" \
  --strat-list "dynamic-programming, maxreward_q_score_type_qvalue_use_vvalue_for_rewarded, maxempower_q_score_type_qvalue_use_vvalue_for_rewarded, model-free" \
  --fig-hue "strat" --pseudo-fail-weight 1.0 --alpha "$ALPHA" --fig-it-param-list "tree_depth, mem_capacity" \
  --workers "$WORKERS" --fig-type "rew_over_eps" --fig-label-rules --S "$SSMALL" --fig-yvar "G1, G8" --output-extra --fig-y-axis-label "$\langle r \rangle_{\pi}$" --fig-prefix "$FIGPREFIX" --fig-errorbar "$ERROR"

uv run irr_task/run_three_stage_grid.py --K=400 --K-switch=200 --score-mode true-leaf --mem-capacity-list "4, 5, 6, 7, 8" --tree-depth-list "2" --r2=0.0 --ps=".7, .7, .7, .7, .7, .7" \
  --strat-list "dynamic-programming, maxreward_q_score_type_qvalue_use_vvalue_for_rewarded, maxempower_q_score_type_qvalue_use_vvalue_for_rewarded, model-free" \
  --fig-hue "strat" --pseudo-fail-weight 1.0 --alpha "$ALPHA" --fig-it-param-list "tree_depth, mem_capacity" \
  --workers "$WORKERS" --fig-type "rew_over_eps" --fig-label-rules --S "$SSMALL" --fig-yvar "G1, G4" --output-extra --fig-y-axis-label "$\langle r \rangle_{\pi}$" --fig-prefix "$FIGPREFIX" --fig-errorbar "$ERROR"

uv run irr_task/run_three_stage_grid.py --K=400 --K-switch=200 --score-mode true-leaf --mem-capacity-list "4, 5, 6, 7, 8" --tree-depth-list "2" --r2=0.1 --ps=".7, 1.0, .7, .7, .7, .7" \
  --strat-list "dynamic-programming, maxreward_q_score_type_qvalue_use_vvalue_for_rewarded, maxempower_q_score_type_qvalue_use_vvalue_for_rewarded, model-free" \
  --fig-hue "strat" --pseudo-fail-weight 1.0 --alpha "$ALPHA" --fig-it-param-list "tree_depth, mem_capacity, r2" \
  --workers "$WORKERS" --fig-type "rew_over_eps" --fig-label-rules --S "$SSMALL" --fig-yvar "G1, G4" --output-extra --fig-y-axis-label "$\langle r \rangle_{\pi}$" --fig-prefix "$FIGPREFIX" --fig-errorbar "$ERROR"

uv run irr_task/run_three_stage_grid.py --K=400 --K-switch=200 --score-mode true-leaf --mem-capacity-list "4" --tree-depth-list "2" --r2=0 --ps=".7, .7, .7, .7, .7, .7" \
  --strat-list "dynamic-programming, maxreward_q_score_type_qvalue_use_vvalue_for_rewarded, maxempower_q_score_type_qvalue_use_vvalue_for_rewarded, model-free" \
  --fig-hue "strat" --pseudo-fail-weight 1.0 --alpha "$ALPHA" --fig-it-param-list "tree_depth, mem_capacity" \
  --workers "$WORKERS" --fig-type "rew_over_eps" --fig-label-rules --S $SLARGE --fig-yvar "rew" --fig-y-axis-label "\$r\$" --fig-prefix "$FIGPREFIX" --fig-errorbar "$ERROR"

uv run irr_task/run_three_stage_grid.py --K=400 --K-switch=200 --score-mode true-leaf --mem-capacity-list "4" --tree-depth-list "2" --r2=0.1 --ps=".7, 1.0, .7, .7, .7, .7" \
  --strat-list "dynamic-programming, maxreward_q_score_type_qvalue_use_vvalue_for_rewarded, maxempower_q_score_type_qvalue_use_vvalue_for_rewarded, model-free" \
  --fig-hue "strat" --pseudo-fail-weight 1.0 --alpha "$ALPHA" --fig-it-param-list "tree_depth, mem_capacity, r2" \
  --workers "$WORKERS" --fig-type "rew_over_eps" --fig-label-rules --S $SLARGE --fig-yvar "rew" --fig-y-axis-label "\$r\$" --fig-prefix "$FIGPREFIX" --fig-errorbar "$ERROR"

uv run irr_task/consistency_analysis.py --K=400 --K-switch=200 --score-mode true-leaf --mem-capacity-list "4" --tree-depth-list "2" --r2=0 --ps=".7, .7, .7, .7, .7, .7" \
  --strat-list "maxreward_q_score_type_qvalue_use_vvalue_for_rewarded, maxempower_q_score_type_qvalue_use_vvalue_for_rewarded" \
  --pseudo-fail-weight 1.0 --alpha "$ALPHA" --fig-hue "strat" --fig-it-param-list "tree_depth, mem_capacity" \
  --workers "$WORKERS" --fig-type "rew_over_eps" --fig-label-rules --fig-grid --S "$SSMALL" --fig-const-strat1 "maxreward_q_score_type_qvalue_use_vvalue_for_rewarded" \
  --fig-const-strat2 "maxempower_q_score_type_qvalue_use_vvalue_for_rewarded" --fig-prefix "$FIGPREFIX" --fig-errorbar "$ERROR"

