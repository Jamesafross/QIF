# QIF

One population of quadratic integrate-and-fire neurons with synapses and gap
junctions (τ = 1), and its mean field.

    dvᵢ/dt = vᵢ² + ηᵢ + κ Uᵢ + κv (V − vᵢ)
    (1 + (1/α) d/dt)² Uᵢ = spikes of the other neurons (mean over them)

The ηᵢ are Lorentzian with centre η0 and half-width Δ, and V is the mean voltage.
There is no noise.

## Run it

    julia --project=. -e 'using Pkg; Pkg.instantiate()'    # first time only
    julia --project=. qif.jl                 # network and mean field
    julia --project=. compare_solvers.jl     # tan and threshold solvers on the same large networks (about 2 minutes)
    julia --project=. test/runtests.jl       # about 1 minute

The figures go to `plots/`. All parameters are in `src/qif_params.jl`.

## Solvers

| Function | Method | Use it for |
|---|---|---|
| `simulate` | exact tan/tanh step, spikes go to infinity | the default |
| `simulate_threshold` | Euler steps, spike at +100, reset to −100, hold | checking the tan solver, any N |
| `simulate_diffeq` | the same threshold model with DifferentialEquations.jl | an accurate reference for N up to about 2000 |
| `simulate_mean_field` | R, V, U, X equations | the limit of large N |

`simulate` and `simulate_threshold` store the voltage of every neuron by default, about
200 MB for N = 10000 and `t_end = 50`. If you only need R, V or the spikes, set
`save_neurons = 1:0` and a run needs a few MB. `save_neurons = 1:10:N` stores every 10th
neuron. This only changes what is stored, not the simulation.

Euler needs a small step: use `h = 0.0001`. At `h = 0.001` its mean voltage is too high.

## The finite threshold

A neuron that passes +100 is held for 2/100 time units, the time it would need to
reach infinity and come back up to −100. It spikes in the middle of the hold.

While held it still has to add something to V. Counting it as 0 weakens the gap-driven
rhythm, so it adds a straight line from about +300 to −300 (`held_voltage`). That line
has the same integral and first moment as the part of the spike that is skipped.

Peak of R in the rhythm (N = 10000, κv = 0.5, Δ = 0.1; mean field 2.81, tan solver 2.82):

| Threshold | held neurons count as 0 | `held_voltage` |
|---|---|---|
| 100 | 2.79 | 2.83 |
| 30 | 2.69 | 2.82 |
| 10 | 2.43 | 2.82 |
