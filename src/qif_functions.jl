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

"""
What a held neuron adds to the mean voltage, at a time s from the middle of its
hold (s = 0 is the spike). With a finite threshold P = v_peak, the trip from +P to
infinity and back to -P is skipped. Near a spike v = -1/s + κv/2, so the skipped
part has the integral 2κv/P and the first moment -2/P. This straight line, from
about +3P down to -3P, has the same two. It is not the real path of v.
"""
held_voltage(s, p::Params) = p.κv - 3 * p.v_peak^2 * s

"Average x over blocks of `width` steps."
block_mean(x, width) = [sum(x[i:i+width-1]) / width for i in 1:width:length(x)-width+1]
