from filters import SignalFilter
import weights
import random

mu = 0.01
iter_no = 800
golden_taps = 8

x_n = [0]*100
for i in range(len(x_n)):
    x_n[i] = random.uniform(-5,5)

golden_taps = [0] * golden_taps

for i in range(len(golden_taps)):
    golden_taps[i] = random.uniform(-5, 5)

for i in range(len(golden_taps)):
    golden_taps[i] = round(golden_taps[i], 4)

golden_filter = SignalFilter(golden_taps)

d_n = golden_filter.convolve(x_n)

trained_weights = weights.weights(mu, iter_no, len(golden_taps), x_n, d_n)

for i in range(len(trained_weights)):
    trained_weights[i] = round(trained_weights[i], 4)

error = 0
for i in range(len(golden_taps)):
    error += (golden_taps[i] - trained_weights[i])**2
error = error**0.5

error = round(error, 4)

print("All the values shown below are rounded to 4 decimal places")

print(f"golden_weights: {golden_taps}")
print(f"trained weights: {trained_weights}")

print(f"error: {error}")
