# Parameters (tau = 1)
using Random



"Move one synapse forward by one time step."
function step_synapse(U, X, p::Params)
    decay = exp(-p.α * p.h)
    U_new = decay * (U + p.α * p.h * X)
    X_new = decay * X
    return U_new, X_new
end

"Move one voltage forward by one time step. Returns (v_new, spiked, v_average)."
function step_voltage(v, input, h)
    if input > 0
        root = sqrt(input)
        T = tan(root * h)
        denominator = root - v * T
        v_new = root * (v + root * T) / denominator
        v_average = -log(abs(cos(root * h) * denominator / root)) / h
    elseif input < 0
        root = sqrt(-input)
        T = tanh(root * h)
        denominator = root - v * T
        v_new = root * (v - root * T) / denominator
        v_average = -log(abs(cosh(root * h) * denominator / root)) / h
    else
        denominator = 1 - v * h
        v_new = v / denominator
        v_average = -log(abs(denominator)) / h
    end
    spiked = denominator < 0
    return v_new, spiked, v_average
end