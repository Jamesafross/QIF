# Run with:  julia --project=. test/runtests.jl
using Test

include("../src/qif_params.jl")
include("../src/qif_functions.jl")
include("../src/mean_field.jl")
include("../src/simulate_tan.jl")
include("../src/simulate_threshold.jl")
include("../src/simulate_diffeq.jl")

"Synaptic response at a time t after one spike."
alpha_function(t, alpha) = alpha^2 * t * exp(-alpha * t)

"Largest difference between step_synapse and the exact solution after one spike."
function test_synapse(p; t_test = 2.0)
    U, X = 0.0, p.α        # a spike has just arrived
    largest_error = 0.0
    for n in 1:round(Int, t_test / p.h)
        U, X = step_synapse(U, X, p)
        exact = alpha_function(n * p.h, p.α)
        largest_error = max(largest_error, abs(U - exact))
    end
    return largest_error
end

@testset "synapse step is exact, h = $h" for h in (0.1, 0.01, 0.001)
    @test test_synapse(Params(h = h)) < 1e-10
end

@testset "voltage step" begin
    @test step_voltage(50.0, 1.0, 0.03)[1] ≈ -99.97 atol = 0.01
    @test step_voltage(50.0, 1.0, 0.03)[2]
    @test step_voltage(0.5, -1.0, 0.1)[1] ≈ 0.4213 atol = 1e-4
    @test !step_voltage(0.5, -1.0, 0.1)[2]
    @test step_voltage(2.0, -1.0, 1.0)[1] ≈ -2.367 atol = 1e-3
    @test step_voltage(2.0, -1.0, 1.0)[2]
end

# The line that stands in for the skipped part of a spike: integral 2κv/P, first moment -2/P
@testset "held voltage" begin
    p = Params(κv = 0.5, v_peak = 100.0)
    n = 1000
    ds = 2 / p.v_peak / n
    s = [-1 / p.v_peak + (k - 0.5) * ds for k in 1:n]
    @test sum(held_voltage.(s, Ref(p))) * ds ≈ 2 * p.κv / p.v_peak rtol = 1e-4
    @test sum(s .* held_voltage.(s, Ref(p))) * ds ≈ -2 / p.v_peak rtol = 1e-4
end

# Two neurons without gaps: every solver should give the same spikes
@testset "two neurons, $solver" for (solver, h) in ((simulate, 1e-3), (simulate_threshold, 1e-4), (simulate_diffeq, 1e-3))
    p = Params(N = 2, η = [1.0, 1.2], κv = 0.0, h = h)
    spike_times = solver(p; v_start = [-1.0, 0.5])[3]
    @test length.(spike_times) == [15, 16]
    @test last.(spike_times) ≈ [48.78, 48.42] atol = 0.05
end

# Identical neurons reach the threshold together and must all be reset
@testset "simultaneous spikes" begin
    p = Params(N = 20, η = fill(1.0, 20), κv = 0.5, t_end = 20.0)
    counts = length.(simulate_diffeq(p; v_start = zeros(20))[3])
    @test all(==(counts[1]), counts)
    @test 1 <= counts[1] <= 10
end

# Holds planned near the end must not make the solver run on
@testset "DifferentialEquations.jl stops at t_end" begin
    spike_times = simulate_diffeq(Params(N = 500, t_end = 1.0))[3]
    @test maximum(Iterators.flatten(spike_times)) <= 1.0
end

# Storing fewer voltages must not change the simulation
@testset "save_neurons, $solver" for (solver, h) in ((simulate, 1e-3), (simulate_threshold, 1e-4), (simulate_diffeq, 1e-3))
    settings = (N = 50, κv = 0.5, h = h, t_end = 5.0)
    everyone = solver(Params(; settings...))
    @test size(everyone[2], 1) == 50
    for chosen in (1:0, 1:10:50)
        some = solver(Params(; settings..., save_neurons = chosen))
        @test some[2] == everyone[2][chosen, :]
        @test some[3:end] == everyone[3:end]        # spikes, and the rate and mean voltage
    end
end

# With gaps the finite threshold matters, so compare the two threshold solvers
@testset "threshold and DifferentialEquations.jl agree with gaps" begin
    p = Params(N = 50, κv = 0.5, h = 1e-5, save_every = 1000, t_end = 10.0)
    spikes_euler = simulate_threshold(p)[3]
    spikes_diffeq = simulate_diffeq(p)[3]
    same = length.(spikes_euler) .== length.(spikes_diffeq)
    @test count(same) >= 48        # a spike can fall just before or after t_end
    differences = [maximum(abs.(a .- b)) for (a, b) in zip(spikes_euler[same], spikes_diffeq[same]) if !isempty(a)]
    println("Euler against DifferentialEquations.jl, largest spike time difference: ", maximum(differences))
    @test maximum(differences) < 0.02

    # The mean voltage, averaged over the run
    V_euler = simulate_threshold(p)[5]
    V_diffeq = simulate_diffeq(Params(N = 50, κv = 0.5, h = 1e-4, save_every = 1, t_end = 10.0))[4]
    average(x) = sum(x) / length(x)
    println("Mean voltage: Euler ", average(V_euler), ", DifferentialEquations.jl ", average(V_diffeq))
    @test average(V_euler) ≈ average(V_diffeq) atol = 0.02
end

# κv = 0.5, Δ = 0.5: the mean field settles, so the network must not make a rhythm
@testset "no false rhythm, $solver" for (solver, h) in ((simulate, 1e-3), (simulate_threshold, 1e-4))
    p = Params(N = 5000, κv = 0.5, Δ = 0.5, seed = 2, h = h)
    _, _, _, mean_rate, mean_voltage = solver(p)
    _, R_mf, V_mf = simulate_mean_field(p)
    late(x) = x[length(x)÷2:end]
    rate = block_mean(late(mean_rate), round(Int, 0.1 / h))
    @test R_mf[end] ≈ 0.272 atol = 0.001
    @test V_mf[end] ≈ -0.043 atol = 0.001
    @test sum(rate) / length(rate) ≈ R_mf[end] atol = 0.015
    @test sum(late(mean_voltage)) / length(late(mean_voltage)) ≈ V_mf[end] atol = 0.06
    @test maximum(rate) < 0.5
end
