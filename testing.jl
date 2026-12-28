include("qif_functions.jl")

p = Params(N = 1) 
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

for h in (0.1, 0.01, 0.001)
    println("h = ", h, "   largest error = ", test_synapse(Params(h = h)))
end


println(step_voltage(50.0,  1.0, 0.03))   # about (-99.97, true)
println(step_voltage(0.5,  -1.0, 0.1))    # about (0.4213, false)
println(step_voltage(2.0,  -1.0, 1.0))    # about (-2.367, true)