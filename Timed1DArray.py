from numba import cuda, njit, prange
import numpy as np
import time

@njit(parallel=True, fastmath=True)
def add_array_cpu_parallel(a, b, result):
    for i in prange(result.size):
        result[i] = a[i] + b[i]

#kernel to fill d_a and d_b directly in VRAM
@cuda.jit
def init_arrays(a, b):
    id = cuda.grid(1)
    if id < a.size:
        a[id] = np.float32(id)
        b[id] = np.float32(id) * np.float32(10.0)

@cuda.jit
def add_array(a, b, result):
    id = cuda.grid(1)
    if id < result.size:
        result[id] = a[id] + b[id]

n = 1_000_000_000
#You need 16GBs of Vram and 16GBs of RAM to run this code. If you don't have that much memory, reduce n to 1 million or so. 
iterations = 100

a = np.arange(n, dtype=np.float32)
b = np.arange(n, dtype=np.float32) * 10
cpu_result = np.empty_like(a, dtype=np.float32) #was initially np.zeros but that wastes 4GBs of mem allocatiion
#this allcocates the address without wasting time and mem by actually writing it out. 

#1. Single Core Numpy CPU Benchmark
np.add(a, b, out=cpu_result)  # Warmup
start_time = time.perf_counter()
for _ in range(iterations):
    np.add(a, b, out=cpu_result)
average_cpu_single = ((time.perf_counter() - start_time) * 1000) / iterations

# 2. Multi-Core CPU (Numba prange)
add_array_cpu_parallel(a, b, cpu_result)  #Warmup
start_time = time.perf_counter()
for _ in range(iterations):
    add_array_cpu_parallel(a, b, cpu_result)
average_cpu_multi = ((time.perf_counter() - start_time) * 1000) / iterations

# Free 12 GB of system RAM before allocating VRAM
del a, b, cpu_result
d_a = cuda.device_array(n, dtype=np.float32)
d_b = cuda.device_array(n, dtype=np.float32)
d_result = cuda.device_array(n, dtype=np.float32)

threads_per_block = 256
blocks_per_grid = (n + (threads_per_block - 1)) // threads_per_block

init_arrays[blocks_per_grid, threads_per_block](d_a, d_b)
add_array[blocks_per_grid, threads_per_block](d_a, d_b, d_result)  #Warmup + JIT compile
cuda.synchronize()

start = cuda.event()
end = cuda.event()

start.record()
for _ in range(iterations):
    add_array[blocks_per_grid, threads_per_block](d_a, d_b, d_result)
end.record()
end.synchronize()

average_gpu_time = cuda.event_elapsed_time(start, end) / iterations

# ANSI Color Codes
RESET = "\033[0m"
BOLD  = "\033[1m"
DIM   = "\033[2m"

print(f"{DIM}{'=' * 36}{RESET}")
print(f"{BOLD}Average time ({iterations} iterations){RESET}")
print(f"{DIM}{'-' * 36}{RESET}")
print(f"{'CPU (Single-Core):':<22}{RESET} {average_cpu_single:>10.2f} ms")
print(f"{'CPU (Multi-Core):':<22}{RESET} {average_cpu_multi:>10.2f} ms")
print(f"{'GPU (CUDA):':<22}{RESET} {average_gpu_time:>10.2f} ms")
print(f"{DIM}{'=' * 36}{RESET}")