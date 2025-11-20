# Stochastic Ballistic Tuning Plan v1

The current stochastic implementation is stagnating (loss ~2.3). This is likely due to energy injection from mini-batch noise ("Earthquakes") and high elasticity preventing the ball from settling.

## Tasks

1.  **Dampen Earthquake Response**:
    *   In `BallisticOptimizer.step()`: When `h < loss_val` (tunneling detected), instead of `v_h = abs(v_h) * elasticity`, set `v_h = 0` (or very small).
    *   This treats the noise as a "soft landing" rather than a trampoline, preventing the ball from gaining artificial vertical energy.

2.  **Tune Hyperparameters**:
    *   Update `StochasticBallisticOptimizer` defaults in `src/optimizers.py`:
        *   `elasticity`: Reduce from `0.5` to `0.1`. We want to lose kinetic energy quickly to traverse the noisy landscape.
        *   `gravity`: Increase from `50.0` to `100.0`. Force the ball down faster.

3.  **Run Experiment**:
    *   Execute `python main.py --run Stochastic_Ballistic` to verify improvement.

