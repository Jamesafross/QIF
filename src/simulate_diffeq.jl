using DifferentialEquations
using DiffEqCallbacks: SavedValues, SavingCallback

"What the network needs besides its state: who is held, and what happens next."
struct NetworkEvents
    held::Vector{Bool}                       # neurons between +v_peak and -v_peak
    middle::Vector{Float64}                  # middle of each neuron's latest hold
    sends::Vector{Tuple{Float64, Int}}       # (time, neuron): spikes still to be sent
    releases::Vector{Tuple{Float64, Int}}    # (time, neuron): holds still to end
    spike_times::Vector{Vector{Float64}}
end

"Mean voltage of the network at time t; held neurons add `held_voltage`."
function mean_network_voltage(v, t, p, events)
    total = 0.0
    for i in eachindex(v)
        s = t - events.middle[i]        # time from the middle of the hold
        # Saving can ask for a time just before a hold that has already been marked
        total += events.held[i] && s >= -1 / p.v_peak ? held_voltage(s, p) : v[i]
    end
    return total / length(v)
end

"The network equations. The columns of the state are v, U and X."
function network!(dstate, state, (p, events), t)
    v, U, X = eachcol(state)
    dv, dU, dX = eachcol(dstate)
    V = mean_network_voltage(v, t, p, events)
    for i in eachindex(v)
        dv[i] = events.held[i] ? 0.0 : v[i]^2 + p.η[i] + p.κ * U[i] + p.κv * (V - v[i])
        dU[i] = p.α * (X[i] - U[i])
        dX[i] = -p.α * X[i]
    end
end

"""
The same model as `simulate_threshold` (threshold, reset, hold), solved with
DifferentialEquations.jl: adaptive steps, and every threshold crossing is found
exactly. The solver stops three times per spike, so this is a reference for
small N. Returns (save_times, voltages, spike_times, mean_voltage), with the
mean voltage at the save times.
"""
function simulate_diffeq(p::Params; v_start = lorentzian_start(p), tolerance = 1e-8)
    N = length(p.η)
    events = NetworkEvents(fill(false, N), zeros(N), [], [], [Float64[] for _ in 1:N])

    # 1. The highest voltage reaches the threshold: reset it, hold it, plan the rest.
    #    Neurons that arrive at almost the same moment are reset together, because
    #    one that is already past the threshold would never cross it again.
    distance_to_peak(state, t, integrator) = maximum(view(state, :, 1)) - p.v_peak
    function reset_neurons!(integrator)
        for i in 1:N
            integrator.u[i, 1] >= p.v_peak - 1e-6 || continue
            integrator.u[i, 1] = -p.v_peak
            events.held[i] = true
            events.middle[i] = integrator.t + 1 / p.v_peak
            push!(events.sends, (events.middle[i], i))
            push!(events.releases, (integrator.t + 2 / p.v_peak, i))
            # A stop after t_end would keep the solver running past the end
            for t_stop in (integrator.t + 1 / p.v_peak, integrator.t + 2 / p.v_peak)
                t_stop < p.t_end && add_tstop!(integrator, t_stop)
            end
        end
    end

    # 2. A planned time is reached. Every hold is equally long, so the first
    #    entry of each list is always the next one.
    due(list, t) = !isempty(list) && list[1][1] <= t
    something_due(state, t, integrator) = due(events.sends, t) || due(events.releases, t)
    function send_or_release!(integrator)
        while due(events.sends, integrator.t)
            _, i = popfirst!(events.sends)
            push!(events.spike_times[i], integrator.t)
            for j in 1:N
                j == i || (integrator.u[j, 3] += p.α / (N - 1))
            end
        end
        while due(events.releases, integrator.t)
            _, i = popfirst!(events.releases)
            events.held[i] = false
        end
    end

    # Store the voltages and their mean along the way
    save_times = 0:(p.h * p.save_every):p.t_end
    saved = SavedValues(Float64, Tuple{Vector{Float64}, Float64})
    save_state(state, t, integrator) =
        (state[p.save_neurons, 1], mean_network_voltage(view(state, :, 1), t, p, events))

    callbacks = CallbackSet(
        ContinuousCallback(distance_to_peak, reset_neurons!, nothing; save_positions = (false, false)),
        SavingCallback(save_state, saved; saveat = save_times),       # before any release
        DiscreteCallback(something_due, send_or_release!; save_positions = (false, false)))

    # Start just below the threshold at most, so that every spike is a crossing
    start = zeros(N, 3)
    start[:, 1] = clamp.(v_start, -p.v_peak, 0.999 * p.v_peak)
    problem = ODEProblem(network!, start, (0.0, p.t_end), (p, events))
    solve(problem, Tsit5(); reltol = tolerance, abstol = tolerance, callback = callbacks,
          save_everystep = false, maxiters = 10^9)

    voltages = reduce(hcat, first.(saved.saveval))
    return saved.t, voltages, events.spike_times, last.(saved.saveval)
end
