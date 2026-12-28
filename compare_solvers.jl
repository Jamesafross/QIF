# The same network with every solver, against the mean field.
# Run with:  julia --project=. compare_solvers.jl
using Plots

include("src/qif_params.jl")
include("src/qif_functions.jl")
include("src/mean_field.jl")
include("src/simulate_tan.jl")
include("src/simulate_threshold.jl")
include("src/simulate_diffeq.jl")

bin = 0.1                                  # average R and V over this much time
in_bins(x, h) = block_mean(x, round(Int, bin / h))
bin_times(x) = ((1:length(x)) .- 0.5) .* bin

"Network rate in each time bin, from the spike times."
function rate_from_spikes(spike_times, p)
    counts = zeros(round(Int, p.t_end / bin))
    for t in Iterators.flatten(spike_times)
        counts[clamp(ceil(Int, t / bin), 1, length(counts))] += 1
    end
    return counts ./ (p.N * bin)
end

"R and V of the solvers and the mean field. DifferentialEquations.jl is for small N only."
function compare(; with_diffeq = false, h_threshold = 1e-4, settings...)
    p_tan = Params(; h = 1e-3, settings...)
    p_threshold = Params(; h = h_threshold, save_every = round(Int, 0.02 / h_threshold), settings...)

    seconds_tan = @elapsed (_, _, _, R_tan, V_tan) = simulate(p_tan)
    seconds_threshold = @elapsed (_, _, _, R_threshold, V_threshold) = simulate_threshold(p_threshold)
    println("N = ", p_tan.N, ", κv = ", p_tan.κv, ", Δ = ", p_tan.Δ)
    println("   tan        ", round(seconds_tan; digits = 1), " s")
    println("   threshold  ", round(seconds_threshold; digits = 1), " s")

    t_mf, R_mf, V_mf = simulate_mean_field(p_tan)
    curves = [("tan", in_bins(R_tan, p_tan.h), in_bins(V_tan, p_tan.h)),
              ("threshold", in_bins(R_threshold, p_threshold.h), in_bins(V_threshold, p_threshold.h))]
    if with_diffeq
        # Save often, so that V in a bin is a true average as for the others
        p_diffeq = Params(; h = 1e-3, save_every = 1, settings...)
        seconds = @elapsed (_, _, spike_times, V_saved) = simulate_diffeq(p_diffeq)
        println("   DiffEq     ", round(seconds; digits = 1), " s")
        V_diffeq = in_bins(V_saved, p_diffeq.h)
        push!(curves, ("DifferentialEquations.jl", rate_from_spikes(spike_times, p_diffeq), V_diffeq))
    end

    title = "N = $(p_tan.N), κv = $(p_tan.κv), Δ = $(p_tan.Δ)"
    rate_plot = plot(t_mf, R_mf; label = "mean field", color = :black, linewidth = 2, ylabel = "R", title)
    voltage_plot = plot(t_mf, V_mf; label = "", color = :black, linewidth = 2, ylabel = "V", xlabel = "t")
    styles = [:solid, :dash, :dot]
    for (i, (label, R, V)) in enumerate(curves)
        plot!(rate_plot, bin_times(R), R; label, color = i, linestyle = styles[i], linewidth = 1.5)
        plot!(voltage_plot, bin_times(V), V; label = "", color = i, linestyle = styles[i], linewidth = 1.5)
    end
    return plot(rate_plot, voltage_plot; layout = (2, 1), xlims = (0, p_tan.t_end),
                size = (900, 500), left_margin = 5Plots.mm)
end

# Run everything once on a tiny network, so that compiling is not in the times
compare(N = 10, t_end = 1.0, with_diffeq = true)
println("--- the lines above only warm up ---")

save(figure, name) = savefig(figure, joinpath(@__DIR__, "plots", name))
save(compare(N = 10000, Δ = 0.1, seed = 2), "compare_rhythm.png")
save(compare(N = 10000, Δ = 0.5, seed = 2), "compare_no_rhythm.png")
save(compare(N = 200, κv = 0.0, seed = 2, t_end = 15.0, with_diffeq = true), "compare_small_no_gaps.png")
save(compare(N = 200, κv = 0.5, seed = 2, t_end = 15.0, with_diffeq = true), "compare_small_gaps.png")
