# One QIF population with synapses and gap junctions: network (tan solver) and mean field.
# Run with:  julia --project=. qif.jl
using Plots

include("src/qif_params.jl")       # first: the functions need Params
include("src/qif_functions.jl")
include("src/mean_field.jl")
include("src/simulate_tan.jl")

p = Params(N = 10000, κv = 0.5, Δ = 0.1, seed = 2)
# Same start as the mean field: Lorentzian voltages, centre 0 and half-width 1
v_start = lorentzian_start(p)

times, voltages, spike_times, mean_rate, mean_voltage = simulate(p; v_start)
t_mf, R_mf, V_mf = simulate_mean_field(p)

println("Firing rate: ", sum(length, spike_times) / (p.N * p.t_end))

# Voltage of every neuron. Drawing this takes most of the memory: add save_neurons = 1:10:10000
# to Params above to draw every 10th neuron instead (peak 1.3 GB instead of 3.4 GB)
voltage_map = heatmap(times, p.save_neurons, voltages;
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
savefig(joinpath(@__DIR__, "plots", "qif_summary.png"))
