"""
Simulate the network with the exact tan/tanh step, so a spike really goes to
infinity and back. Returns (save_times, voltages, spike_times, mean_rate, mean_voltage).
The voltages are those of `save_neurons`; they take nearly all the memory for large N.
"""
function simulate(p::Params; v_start = lorentzian_start(p))
    N = length(p.η)
    n_steps = round(Int, p.t_end / p.h)

    # Starting state
    v = copy(v_start)            # voltages
    U = zeros(N)                 # synaptic input to each neuron
    X = zeros(N)                 # helper variable of each synapse
    input = zeros(N)             # total drive to each neuron during the step
    spiked = fill(false, N)      # who spiked in this step
    v_average = zeros(N)         # each neuron's average over the step
    V = 0.0                      # mean voltage of the population

    # Storage
    times = p.h .* (0:n_steps)
    save_times = times[1:p.save_every:end]
    voltages = zeros(length(p.save_neurons), length(save_times))
    voltages[:, 1] .= view(v, p.save_neurons)
    spike_times = [Float64[] for _ in 1:N]
    mean_rate = zeros(n_steps)
    mean_voltage = zeros(n_steps)

    for n in 1:n_steps
        # synapses and gaps, held constant during this step
        input .= p.η .+ p.κ .* U .+ p.κv * V .- p.κv^2 / 4

        for i in 1:N
            # w = v - κv/2 turns the gap term into the same QIF equation
            w, spiked[i], w_average = step_voltage(v[i] - p.κv / 2, input[i], p.h)
            v[i] = w + p.κv / 2
            v_average[i] = w_average + p.κv / 2
            spiked[i] && push!(spike_times[i], times[n + 1])
        end

        V = sum(v_average) / N        # used in the next step
        n_spikes = count(spiked)

        for i in 1:N
            U[i], X[i] = step_synapse(U[i], X[i], p)
            X[i] += p.α * (n_spikes - spiked[i]) / (N - 1)
        end

        if n % p.save_every == 0
            voltages[:, n ÷ p.save_every + 1] .= view(v, p.save_neurons)
        end
        mean_rate[n] = n_spikes / (N * p.h)
        mean_voltage[n] = V
    end
    return save_times, voltages, spike_times, mean_rate, mean_voltage
end
