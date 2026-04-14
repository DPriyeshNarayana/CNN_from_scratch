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

def relu(x):
    return max(0, x)

def relu_derivative(x):
    if x > 0:
        return 1
    else:
        return 0

def NN_weights(mu, iter_no, num_taps_w1, num_taps_w2, x_n, d_n):

    w1_taps = [0] * num_taps_w1
    w2_taps = [0] * num_taps_w2

    for i in range(num_taps_w1):
        w1_taps[i] = random.uniform(-0.5, 0.5)
    for i in range(num_taps_w2):
        w2_taps[i] = random.uniform(-0.5, 0.5)

    layer_1 = SignalFilter(w1_taps)
    layer_2 = SignalFilter(w2_taps)

    for a in range(iter_no):

        interim_n = layer_1.convolve(x_n)

        for i in range(len(interim_n)):
            interim_n[i] = relu(interim_n[i])

        y_n = layer_2.convolve(interim_n)

        output_error = [0] * len(y_n)
        for i in range(len(y_n)):
            output_error[i] = d_n[i] - y_n[i]

        backprop_thru_w2 = [0] * len(interim_n)
        for i in range(len(interim_n)):
            for j in range(num_taps_w2):
                if i+j < len(output_error):
                    backprop_thru_w2[i] += output_error[i+j] * w2_taps[j]

        backprop_error = [0] * len(interim_n)
        for i in range(len(interim_n)):
            backprop_error[i] = backprop_thru_w2[i] * relu_derivative(interim_n[i])

        grad_w1 = grad(backprop_error, x_n, num_taps_w1)
        grad_w2 = grad(output_error, interim_n, num_taps_w2)

        for i in range(len(w1_taps)):
            w1_taps[i] = w1_taps[i] - mu * grad_w1[i]
        for i in range(len(w2_taps)):
            w2_taps[i] = w2_taps[i] - mu * grad_w2[i]

        layer_1 = SignalFilter(w1_taps)
        layer_2 = SignalFilter(w2_taps)

    return w1_taps, w2_taps
