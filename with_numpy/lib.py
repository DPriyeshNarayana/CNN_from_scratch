import numpy as np

class SignalFilter():
    def __init__(self, h_n):
        self.h_n = np.array(h_n)

    def convolve(self, x_n):
        return np.convolve(x_n, self.h_n, mode='same')

def grad(errors, x_n, num_taps):

    gradients = np.zeros(num_taps)

    for k in range(num_taps):
        grad_sum = 0
        for n in range(len(errors)):
            if n-k >= 0:
                grad_sum += -2 * errors[n] * x_n[n-k]
        gradients[k] = grad_sum/len(errors)

    return gradients

def act_func_1(arr): # hyperbolic tan
    return np.tanh(arr)

def act_func_2(arr): # ReLU
    return np.maximum(arr, 0)

def act_func_1_der(arr):
    return (1 - np.tanh(arr)**2)

def act_func_2_der(arr):
    return np.where(arr > 0, 1, 0)

def weights(mu, iter_no, num_taps_1, num_taps_2, x_n, d_n):

    w1_taps = np.random.uniform(-0.5, 0.5, num_taps_1)
    w2_taps = np.random.uniform(-0.5, 0.5, num_taps_2)

    layer_1 = SignalFilter(w1_taps)
    layer_2 = SignalFilter(w2_taps)

    for i in range(iter_no):

        interim_n = layer_1.convolve(x_n)
        interim_n = act_func_1(interim_n)

        y_n = layer_2.convolve(interim_n)

        output_error = d_n - y_n

        backprop_thru_w2 = np.convolve(output_error, w2_taps[::-1], mode='same')

        backprop_error = backprop_thru_w2 * act_func_1_der(interim_n)

        grad_w1 = grad(backprop_error, x_n, num_taps_1)
        grad_w2 = grad(output_error, interim_n, num_taps_2)

        w1_taps = w1_taps - mu * grad_w1
        w2_taps = w2_taps - mu * grad_w2

        layer_1 = SignalFilter(w1_taps)
        layer_2 = SignalFilter(w2_taps)

    return w1_taps, w2_taps







