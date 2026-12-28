using Random

draw_lorentzian(N, η0, Δ, seed) = η0 .+ Δ .* tan.(π .* (rand(Xoshiro(seed), N) .- 0.5))

"Parameters of one QIF population (tau = 1)."
Base.@kwdef struct Params
    N::Int = 200                       # number of neurons
    η0::Float64 = 1.0                  # centre of the Lorentzian
    Δ::Float64 = 0.5                   # half-width of the Lorentzian
    seed::Int = 1                      # same seed, same neurons
    η::Vector{Float64} = draw_lorentzian(N, η0, Δ, seed)
    κ::Float64 = -1.0                  # synaptic strength (negative = inhibitory)
    κv::Float64 = 0.5                  # gap junction strength
    α::Float64 = 5.0                   # synaptic rate
    h::Float64 = 0.001                 # time step
    t_end::Float64 = 50.0
    v_peak::Float64 = 100.0            # spike at +v_peak, reset to -v_peak (not used by the tan solver)
    save_every::Int = 20               # store the voltages every this many steps
    save_neurons::StepRange{Int, Int} = 1:length(η)    # whose voltages to store: 1:0 for none, 1:10:N for every 10th
end

"Starting voltages that match the mean field from t = 0: Lorentzian, centre 0, half-width 1."
lorentzian_start(p::Params) = draw_lorentzian(p.N, 0.0, 1.0, p.seed + 1)
