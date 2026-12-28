using DifferentialEquations

"Mean field of one population. The state is [R, V, U, X]."
function mean_field!(dstate, state, p::Params, t)
    R, V, U, X = state
    dstate[1] = p.Δ / π + 2R * V - p.κv * R
    dstate[2] = V^2 + p.η0 + p.κ * U - (π * R)^2
    dstate[3] = p.α * (X - U)
    dstate[4] = p.α * (R - X)
end

"Simulate the mean field. Returns (times, R, V)."
function simulate_mean_field(p::Params; R_start = 1 / π, V_start = 0.0)
    start = [R_start, V_start, 0.0, 0.0]
    problem = ODEProblem(mean_field!, start, (0.0, p.t_end), p)
    solution = solve(problem, Tsit5(); reltol = 1e-8, abstol = 1e-8, saveat = 0.01)
    return solution.t, solution[1, :], solution[2, :]
end
