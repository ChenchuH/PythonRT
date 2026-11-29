import numpy as np
from numba import cuda

@cuda.jit
def add_matrix(a, b, result):
    row, col = cuda.grid(2) # returrns two indices, one for each dimension of the matrix
    if row < result.shape[0] and col < result.shape[1]:
        result[row, col] = a[row, col] + b[row, col]

# 1. Sized to fit within standard GPU VRAM (~4.8 GB total for 3 matrices)
n_rows = 20_000
n_cols = 20_000

a = np.arange(n_rows * n_cols, dtype=np.float32).reshape(n_rows, n_cols)
b = np.arange(n_rows * n_cols, dtype=np.float32).reshape(n_rows, n_cols) * 10

d_a = cuda.to_device(a)
d_b = cuda.to_device(b)
d_result = cuda.device_array(a.shape, dtype=np.float32)

# 2. 16x16 = 256 threads per block (multiple of 32 warp size)
threads_per_block = (16, 16)

# 3. Match n_rows to dim 0 and n_cols to dim 1
blocks_per_grid = (
    (n_rows + threads_per_block[0] - 1) // threads_per_block[0],
    (n_cols + threads_per_block[1] - 1) // threads_per_block[1],
)

# 4. Warm-up run to trigger Numba JIT compilation before timing
add_matrix[blocks_per_grid, threads_per_block](d_a, d_b, d_result)
cuda.synchronize()

# Timed run
start = cuda.event()
end = cuda.event()

start.record()
add_matrix[blocks_per_grid, threads_per_block](d_a, d_b, d_result)
end.record()
end.synchronize()

print(f"Time taken for matrix addition on GPU: {cuda.event_elapsed_time(start, end):.4f} ms")

result = d_result.copy_to_host()
print(f"A + B:\n{result}")
