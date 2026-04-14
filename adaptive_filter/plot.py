import numpy as np
import matplotlib.pyplot as plt
import random
from filters import SignalFilter
import weights

# 1. Setup Fixed Environment
random.seed(42)
golden_taps = [2.4, 1.2, 3.14, 2.71, -1.5, 0.5, 4.2, -3.3]
num_samples = 100
x_n = [random.uniform(-5, 5) for _ in range(num_samples)]

golden_filter = SignalFilter(golden_taps)
d_n = golden_filter.convolve(x_n)

# 2. Define the NumPy Sweep
# 50 points gives a smooth curve without taking too long to compute
mu_values = np.linspace(0.0001, 0.1, 50) 
iterations_to_test = [100, 500, 1000]

plt.figure(figsize=(10, 6))

for iters in iterations_to_test:
    errors = []
    for mu in mu_values:
        try:
            trained = weights.weights(mu, iters, len(golden_taps), x_n, d_n)
            
            # Euclidean distance calculation
            dist = sum((gt - tw)**2 for gt, tw in zip(golden_taps, trained))**0.5
            
            # If the distance is physically impossible, it's diverging
            if dist > 100 or np.isnan(dist):
                errors.append(None) # Matplotlib will skip plotting these points
            else:
                errors.append(dist)
        except OverflowError:
            errors.append(None)

    plt.plot(mu_values, errors, label=f'{iters} Iters', marker='.')

# 3. The "Engineering" Plot Config
plt.yscale('log') # Log scale is vital to see the precision
plt.xlabel('Learning Rate (mu)')
plt.ylabel('Final RMS Error')
plt.title('Stability Analysis: mu vs Error')
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.show()
