import numpy as np
import os

IMG_SIZE = 8
C_IN = 4
C_OUT = 8
KERNEL_SIZE = 3
PADDING = 1
EPSILON = 0.01

def to_q8_8(val):
    scaled = np.round(np.asarray(val, dtype=np.float64) * 256)
    return np.clip(scaled, -32768, 32767).astype(np.int16)

def to_hex(val):
    return f"{int(val) & 0xFFFF:04X}"

def save_mem(filename, array_float):
    q88_array = to_q8_8(array_float.flatten())
    with open(f"mem_files/{filename}", "w") as f:
        for val in q88_array:
            f.write(to_hex(val) + "\n")
    print(f"Saved {filename} ({len(q88_array)} lines)")
    return q88_array

np.random.seed(42)
X = np.random.uniform(-1.0, 1.0, (C_IN, IMG_SIZE, IMG_SIZE))
W = np.random.uniform(-1.0, 1.0, (C_OUT, C_IN, KERNEL_SIZE, KERNEL_SIZE))
b = np.random.uniform(-1.0, 1.0, (C_OUT))
gamma = np.random.uniform(0.5, 1.5, (C_OUT))
beta  = np.random.uniform(-0.5, 0.5, (C_OUT))
mu    = np.random.uniform(-0.5, 0.5, (C_OUT))
var   = np.random.uniform(0.5, 1.5, (C_OUT))

X_padded = np.pad(X, ((0, 0), (PADDING, PADDING), (PADDING, PADDING)), mode='constant')
conv_out = np.zeros((C_OUT, IMG_SIZE, IMG_SIZE))
for co in range(C_OUT):
    for h in range(IMG_SIZE):
        for w in range(IMG_SIZE):
            patch = X_padded[:, h:h+KERNEL_SIZE, w:w+KERNEL_SIZE]
            conv_out[co, h, w] = np.sum(patch * W[co]) + b[co]

bn_scale = gamma / np.sqrt(var + EPSILON)
bn_out_unfused = np.zeros_like(conv_out)
for co in range(C_OUT):
    bn_out_unfused[co] = bn_scale[co] * (conv_out[co] - mu[co]) + beta[co]
relu_unfused = np.maximum(0, bn_out_unfused)

W_prime = np.zeros_like(W)
b_prime = np.zeros_like(b)
for co in range(C_OUT):
    W_prime[co] = W[co] * bn_scale[co]
    b_prime[co] = (b[co] - mu[co]) * bn_scale[co] + beta[co]

conv_out_fused = np.zeros_like(conv_out)
for co in range(C_OUT):
    for h in range(IMG_SIZE):
        for w in range(IMG_SIZE):
            patch = X_padded[:, h:h+KERNEL_SIZE, w:w+KERNEL_SIZE]
            conv_out_fused[co, h, w] = np.sum(patch * W_prime[co]) + b_prime[co]
relu_fused = np.maximum(0, conv_out_fused)
assert np.allclose(relu_unfused, relu_fused, atol=1e-9)
print("Sanity check PASSED")

os.makedirs("mem_files", exist_ok=True)
save_mem("input_X.mem", X)
save_mem("weights_W.mem", W)
save_mem("bias_b.mem", b)
save_mem("gamma.mem", gamma)
save_mem("beta.mem", beta)
save_mem("mu.mem", mu)
save_mem("inv_std_dev.mem", 1.0 / np.sqrt(var + EPSILON))
save_mem("weights_W_prime.mem", W_prime)
save_mem("bias_b_prime.mem", b_prime)
expected = save_mem("expected_output.mem", relu_fused)
print("Max |conv_out_float|:", np.abs(conv_out).max(), " max |W'|:", np.abs(W_prime).max(), " max |b'|:", np.abs(b_prime).max())
print("Max expected out (Q8.8):", expected.max())
