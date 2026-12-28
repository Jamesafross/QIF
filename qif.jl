# First time only:  using Pkg; Pkg.add("Plots")
using Plots
using Random

include("qif_params.jl")       # first: the functions need Params
include("qif_functions.jl")
include("mean_field.jl")       # with the other includes


function simulate(p::Params; v_start = randn(Xoshiro(p.seed + 1), length(p.η)))
    N = length(p.η)
    n_steps = round(Int, p.t_end / p.h)

    # Starting state
    v = copy(v_start)            # voltages
    U = zeros(N)                 # synaptic input to each neuron
    X = zeros(N)                 # helper variable of each synapse
    spiked = fill(false, N)      # who spiked in this step
    v_average = zeros(N)         # each neuron's average over the step
    V = 0.0                      # mean voltage of the population

    # Storage
    times = p.h .* (0:n_steps)
    voltages = zeros(N, n_steps + 1)
    voltages[:, 1] = v
    spike_times = [Float64[] for _ in 1:N]
    mean_rate = zeros(n_steps)
    mean_voltage = zeros(n_steps)

    for n in 1:n_steps
        # synapses and gaps, held constant during this step
        input = p.η .+ p.κ .* U .+ p.κv * V .- p.κv^2 / 4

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

        voltages[:, n + 1] = v
        mean_rate[n] = n_spikes / (N * p.h)
        mean_voltage[n] = V
    end
    return times, voltages, spike_times, mean_rate, mean_voltage
end

"Average x over blocks of `width` steps."
block_mean(x, width) = [sum(x[i:i+width-1]) / width for i in 1:width:length(x)-width+1]

nseed = 2
p = Params(N = 10000, κv = 0.5, Δ = 0.1, seed = nseed)
# Same start as the mean field: Lorentzian voltages, centre 0 and half-width 1
v_start= tan.(π .* (rand(Xoshiro(p.seed + 1), p.N) .- 0.5))

times, voltages, spike_times, mean_rate, mean_voltage = simulate(p; v_start)
t_mf, R_mf, V_mf = simulate_mean_field(p)

println("Firing rate: ", sum(length, spike_times) / (p.N * p.t_end))

# Voltage of every neuron
every = 20                 # plot every 20th step, to keep it quick
voltage_map = heatmap(times[1:every:end], 1:p.N, voltages[:, 1:every:end];
                      clims = (-10, 10), color = :inferno, colorbar = false,
                      ylabel = "neuron")

# Mean rate and voltage
width = 100               
R = block_mean(mean_rate, width)
V = block_mean(mean_voltage, width)
t = ((1:length(R)) .- 0.5) .* width .* p.h

rate_plot = plot(t, R; ylabel = "R", label = "network")
plot!(rate_plot, t_mf, R_mf; label = "mean field", linewidth = 2)

voltage_plot = plot(t, V; ylabel = "V", xlabel = "t", label = "")
plot!(voltage_plot, t_mf, V_mf; label = "", linewidth = 2)

# Put the panels together last
plot(voltage_map, rate_plot, voltage_plot;
     layout = grid(3, 1, heights = [0.6, 0.2, 0.2]),
     xlims = (0, p.t_end), size = (900, 900), left_margin = 5Plots.mm)
savefig("/home/james/QIF/plots/qif_summary.png")