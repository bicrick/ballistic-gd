# Analyze Full-Batch Ballistic Shortfalls

The user suspects the "Ballistic" concept itself might have issues, particularly regarding "time in the air" (skipping gradient updates). We will pivot back to the Full-Batch implementation to isolate physics issues from stochastic noise.

## Analysis of Potential Shortfalls
1.  **Low Sample Efficiency (The "Air" Problem)**:
    *   In standard GD, every compute cycle updates parameters.
    *   In Ballistic GD, we compute gradients/loss during "flight" only to check for collisions, but we *discard* this information if no collision occurs. We only update velocity upon impact.
    *   **Result**: We might be doing $10\times$ the work for $1\times$ the updates.
2.  **Tunneling**: Even with a Newton solver, discrete `dt` steps can miss sharp peaks or narrow valleys in the loss landscape.
3.  **Energy Dissipation**: If `elasticity < 1`, the ball eventually stops. In a flat valley, it might stop *before* reaching the minimum if gravity isn't pulling it (flat floor).

## Plan Actions
1.  **Restore Missing Methods**: The `get_total_energy` and `get_kinetic_energy` methods were removed. Restore them to fix logging.
2.  **Enable "Flight" Logging**: Re-implement `evals_in_flight` to measure efficiency.
3.  **Run & Observe**: Execute the full-batch version (`python main.py --run Ballistic`) and analyze the logs.

## To-dos
1.  **Restore Energy Methods**: Add `get_total_energy` and `get_kinetic_energy` back to `BallisticOptimizer`.
2.  **Add Efficiency Metric**: Add `self.evals_in_flight` tracking to `step()` and log it on collision.
3.  **Run Experiment**: Execute `python main.py --run Ballistic`.
