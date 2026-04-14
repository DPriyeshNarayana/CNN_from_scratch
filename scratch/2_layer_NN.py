from filters import SignalFilter
import NN_weights
import random

def relu(x):
    return max(0, x)

mu = 0.0001
iter_no = 1000

num_L1 = 12 # no. of weights in 1st layer
num_L2 = 12 # no. of weights in 2nd layer

x_n = [0] * 100
for i in range(len(x_n)):
    x_n[i] = random.uniform(-0.5, 0.5)

golden_weights_1 = [0] * num_L1
for i in range(num_L1):
    golden_weights_1[i] = random.uniform(-1, 1)

golden_layer_1 = SignalFilter(golden_weights_1)

interim_golden_n = golden_layer_1.convolve(x_n) # o/p of the first layer

for i in range(len(interim_golden_n)):
    interim_golden_n[i] = relu(interim_golden_n[i])

golden_weights_2 = [0] * num_L2
for i in range(num_L2):
    golden_weights_2[i] = random.uniform(-1, 1)

golden_layer_2 = SignalFilter(golden_weights_2)

d_n = golden_layer_2.convolve(interim_golden_n)

layer_1_weights = [0] * num_L1
layer_2_weights = [0] * num_L2

layer_1_weights, layer_2_weights = NN_weights.NN_weights(mu, iter_no, num_L1, num_L2, x_n, d_n)

trained_layer_1 = SignalFilter(layer_1_weights)
trained_layer_2 = SignalFilter(layer_2_weights)

interim_trained_n = trained_layer_1.convolve(x_n)

for i in range(len(interim_trained_n)):
    interim_trained_n[i] = relu(interim_trained_n[i])

y_n = trained_layer_2.convolve(interim_trained_n)

error = 0

for i in range(len(d_n)):
    error += (d_n[i] - y_n[i])**2
error = error**0.5

print(f"error: {error}")
