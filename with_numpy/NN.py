import lib
import numpy as np
from lib import SignalFilter

mu = 0.0001
iter_no = 1000

num_L1 = 12 # no. of weights in the first layer
num_L2 = 12 # no. of weights in the second layer

x_n = np.random.uniform(-5, 5, 100)

golden_weights_1 = np.random.uniform(-1, 1, num_L1)
golden_weights_2 = np.random.uniform(-1, 1, num_L2)

golden_layer_1 = SignalFilter(golden_weights_1)
golden_layer_2 = SignalFilter(golden_weights_2)

interim_golden = golden_layer_1.convolve(x_n)

d_n = golden_layer_2.convolve(lib.act_func_1(interim_golden)) # tanh

trained_weights_1, trained_weights_2 = lib.weights(mu, iter_no, num_L1, num_L2, x_n, d_n)

trained_layer_1  = SignalFilter(trained_weights_1)
trained_layer_2  = SignalFilter(trained_weights_2)

interim_trained = trained_layer_1.convolve(x_n)
y_n = trained_layer_2.convolve(lib.act_func_1(interim_trained)) # tanh

e_n = d_n - y_n

error = round(np.sqrt(np.sum(e_n**2)), 4)

print(f"error: {error}")
