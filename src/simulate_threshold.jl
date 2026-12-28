"""
Simulate the network with plain Euler steps and a finite threshold.

When a voltage passes +v_peak it is reset to -v_peak and held there for
2 / v_peak, the time a QIF neuron needs to go from +v_peak to infinity and back
up from -infinity to -v_peak. The spike is sent in the middle of the hold, when
the neuron would be at infinity.

A held neuron adds `held_voltage` to the mean voltage, which stands in for the
skipped part of its path. Counting it as 0 instead damps the gap-driven rhythm.

The errors grow with h * v_peak, so use a smaller step than for `simulate`:
h = 0.0001 with v_peak = 100. Returns the same things as `simulate`.
"""
function simulate_threshold(p::Params; v_start = lorentzian_start(p))
    N = length(p.η)
    n_steps = round(Int, p.t_end / p.h)
    half_hold = round(Int, 1 / (p.v_peak * p.h))   # steps from +v_peak to infinity
    half_hold >= 1 || error("h is too large for this v_peak: h * v_peak must be below 1")

    # Starting state
    v = clamp.(v_start, -p.v_peak, p.v_peak)
    U = zeros(N)                 # synaptic input to each neuron
    X = zeros(N)                 # helper variable of each synapse
    hold = zeros(Int, N)         # steps each neuron is still held for
    spiked = fill(false, N)      # who spiked in this step

    # Storage
    times = p.h .* (0:n_steps)
    save_times = times[1:p.save_every:end]
    voltages = zeros(length(p.save_neurons), length(save_times))
    voltages[:, 1] .= view(v, p.save_neurons)
    spike_times = [Float64[] for _ in 1:N]
    mean_rate = zeros(n_steps)
    mean_voltage = zeros(n_steps)

    for n in 1:n_steps
        # Mean voltage: v at the start of the step, or the step average of a held neuron
        V = 0.0
        @simd for i in 1:N
            s = (half_hold - hold[i] + 0.5) * p.h      # time from the middle of the hold
            V += ifelse(hold[i] == 0, v[i], held_voltage(s, p))
        end
        V /= N

        for i in 1:N
            spiked[i] = false
            if hold[i] > 0
                hold[i] -= 1
                if hold[i] == half_hold
                    spiked[i] = true
                    push!(spike_times[i], times[n + 1])
                end
            else
                v[i] += p.h * (v[i]^2 + p.η[i] + p.κ * U[i] + p.κv * (V - v[i]))
                if v[i] >= p.v_peak
                    v[i] = -p.v_peak
                    hold[i] = 2 * half_hold
                end
            end
        end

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
