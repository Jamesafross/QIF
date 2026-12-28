draw_lorentzian(N, η0, Δ, seed) = η0 .+ Δ .* tan.(π .* (rand(Xoshiro(seed), N) .- 0.5))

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
end