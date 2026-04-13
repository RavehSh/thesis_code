import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import convolve1d, uniform_filter1d
from scipy.signal import savgol_filter

t = np.arange(0, 10*np.pi, np.pi/100)
dt = t[1] - t[0]

def numerical_derivative(signal):
    return convolve1d(signal, [1/(2*dt), 0, -1/(2*dt)],mode='wrap')

def running_average(signal, window_size: int):
    return convolve1d(signal, np.ones(window_size)/window_size, mode='wrap')


sin_signal = np.sin(t)
cos_signal = np.cos(t)
noise =np.random.randn(len(t))*1

noisy_signal = sin_signal + noise
smoothed7 = running_average(noisy_signal, window_size=7)
smoothed9 = running_average(noisy_signal, window_size=31)
smoothed_savgol7 = savgol_filter(noisy_signal,window_length=31,polyorder=3)

# plt.plot(t,smoothed7)
# plt.plot(t,smoothed9)
# plt.plot(t,smoothed_savgol7,'--')
# plt.show()

cos7 = numerical_derivative(smoothed7)
cos9 = numerical_derivative(smoothed9)
cos_savgol9 = savgol_filter(noisy_signal,window_length=31,polyorder=3,deriv=1)/dt
# plt.plot(t,cos_signal)
# plt.plot(t,cos9)
# plt.plot(t,cos_savgol9,color='red')
# # plt.plot(t,noisy_signal,'.')
#
# plt.show()

# 1. Create a signal with a sharp peak (where SG shines)
t = np.linspace(0, 10, 500)
dt = t[1] - t[0]

# A narrow Gaussian peak
true_signal = np.exp(-(t - 5)**2 / 0.1)
# The exact analytical derivative of our Gaussian
true_deriv = -2 * (t - 5) / 0.1 * true_signal

# Add noise
np.random.seed(42) # For reproducible results
noisy_signal = true_signal + np.random.normal(0, 0.05, len(t))

# 2. Setup Parameters
window_size = 31 # Large enough to clearly show the smoothing effect

# 3. Method A: Moving Average + Regular Derivative
# uniform_filter1d is a fast, clean way to do a moving average
smoothed_ma = uniform_filter1d(noisy_signal, size=window_size)
# np.gradient handles the edges and central difference perfectly
deriv_ma = np.gradient(smoothed_ma, dt)

# 4. Method B: Savitzky-Golay Filter
# Polyorder 3 allows the filter to model the "curve" of the peak
# Note: delta=dt automatically scales the derivative for us!
deriv_sg = savgol_filter(noisy_signal, window_length=window_size, polyorder=3, deriv=1, delta=dt)

# Just for the top plot comparison:
smoothed_sg = savgol_filter(noisy_signal, window_length=window_size, polyorder=3)

# 5. Plotting
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# --- Top Plot: The Smoothing ---
ax1.set_title("Smoothing Comparison: Notice how Moving Average squashes the peak")
ax1.plot(t, noisy_signal, '.', color='lightgray', label='Noisy Signal', markersize=4)
ax1.plot(t, true_signal, 'k--', label='True Signal', linewidth=2)
ax1.plot(t, smoothed_ma, color='blue', label=f'Moving Average (w={window_size})')
ax1.plot(t, smoothed_sg, color='red', label=f'Savitzky-Golay (w={window_size}, p=3)')
ax1.legend()

# --- Bottom Plot: The Derivative ---
ax2.set_title("Derivative Comparison: SG captures the true slope magnitude")
ax2.plot(t, true_deriv, 'k--', label='True Derivative', linewidth=2)
ax2.plot(t, deriv_ma, color='blue', label='Moving Avg + np.gradient')
ax2.plot(t, deriv_sg, color='red', label='Savitzky-Golay Derivative')
ax2.legend()

# --------- Window size Line ------------
# 1. Calculate the width in time units
window_width_time = window_size * dt
center_t = 5  # The middle of our time axis (and center of our peak)

x_start = center_t - (window_width_time / 2)
x_end = center_t + (window_width_time / 2)

# 2. Pick a Y-position near the bottom of the top plot
y_pos = -0.15

# 3. Draw the line on the top plot (ax1) with vertical end-caps ('|')
ax1.plot([x_start, x_end], [y_pos, y_pos], color='black', linewidth=2, marker='|', markersize=10)

# 4. Add a small text label right above the line
ax1.text(center_t, y_pos + 0.03, f'Window Size ({window_size} pts)',
         ha='center', va='bottom', fontsize=9, color='black')

plt.tight_layout()
plt.show()


