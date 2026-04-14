import random
from filters import SignalFilter

def grad(errors: list, x_n: list, num_taps: int):
    gradients = [0]*num_taps

    for k in range(num_taps):
        grad_sum = 0
        for n in range(len(errors)):
            if n-k >= 0:
                grad_sum += -2 * errors[n] * x_n[n-k] # partial derivative of e_n**2 wrt w_k

        gradients[k] = grad_sum/len(errors)

    return gradients

def weights(mu, iter_no, taps, x_n, d_n):

# initialising the adaptive filter weights with random values
    init_values = [0]*taps

    adaptive_filter = SignalFilter(init_values)

    y_n = adaptive_filter.convolve(x_n)

    errors = [0] * len(x_n)

    for b in range(len(x_n)):
        errors[b] = d_n[b] - y_n[b]

# update equation

    next_values = [0] * taps

    gradients = grad(errors, x_n, taps)

    for a in range(taps):
        next_values[a] = init_values[a] - mu * (gradients[a])


    for j in range(iter_no):

        adaptive_filter_final = SignalFilter(next_values)
        y_n  = adaptive_filter_final.convolve(x_n)

        errors_new = [0] * len(x_n)
        for i in range(len(x_n)):
            errors_new[i] = d_n[i] - y_n[i]

        gradients_new = grad(errors_new, x_n, taps)

        for k in range(len(next_values)):
            next_values[k] = next_values[k] - mu * (gradients_new[k])

    return next_values
