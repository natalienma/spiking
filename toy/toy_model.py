import snntorch as snn
import torch
import numpy as np

time_total = 1.0
t_step = 0.1
n_steps = int(time_total/t_step)

# Layer 1 - Inputs - 5 Neurons
# Linear is not a neuron. it doesn't leak or fire. it's just a one-shot weighted sum
layer_1= torch.nn.Linear(5,3) 
layer_1.weight.data = torch.rand(3, 5)

# Layer 2 - 3 Neurons
lif = snn.Leaky(beta = 0.9) # one global beta for now
lif = snn.Leaky(beta = 0.9, reset_mechanism = "subtract") # one global beta for now, soft reset
mem = torch.zeros(3)
spk_out, mem_out = [[],[],[]], [[],[],[]]
input_history = []

# STDP traces - decaying values that track "how recently did this neuron spike"
beta_trace = 0.9
trace = torch.zeros(5)      # one per input (5)
trace_post = torch.zeros(3) # one per output neuron (3)
A_plus = 0.05  # strengthen: input spiked before output
A_minus = 0.05 # weaken: output spiked before input

# Run:
for t in range(n_steps):
    input = torch.tensor(np.random.rand(5) < 0.1, dtype=torch.float32) # 5 inputs (0 or 1) per timestep -- will fire 10% of the time
    input_history.append(input)
    layer_1_out = layer_1(input) # computes 3 weighted sums -> 3 outputs
    spk, mem = lif(layer_1_out, mem)

    trace = beta_trace * trace + input
    trace_post = beta_trace * trace_post # decay only. this step's output spikes get added at the end

    # Weaken: input j spiked now, but output i already spiked earlier -> j did not cause i
    # (3,1) * (1,5) -> (3,5), one update per weight
    layer_1.weight.data -= A_minus * trace_post.unsqueeze(1) * input.unsqueeze(0)

    for i in range(3):
        spk_out[i].append(spk[i].item())
        mem_out[i].append(mem[i].item())
        # Strengthen: output i spiked now, so reward the inputs that spiked recently
        if spk[i].item() == 1.0:
            delta_w = A_plus * trace
            layer_1.weight.data[i] += delta_w

    layer_1.weight.data.clamp_(min=0.0) # keep weights excitatory
    trace_post = trace_post + spk.detach()

print("final input trace:", trace)
print("final output trace:", trace_post)
print("final weights:\n", layer_1.weight.data)

# ---- printed table ----
print(f"{'t':>4} | {'in (sum)':>9} | {'V0':>7} {'V1':>7} {'V2':>7} | {'spk0':>5} {'spk1':>5} {'spk2':>5}")
print("-" * 60)
for t in range(n_steps):
    in_sum = input_history[t].sum().item()
    v0, v1, v2 = mem_out[0][t], mem_out[1][t], mem_out[2][t]
    s0, s1, s2 = spk_out[0][t], spk_out[1][t], spk_out[2][t]
    print(f"{t:>4} | {in_sum:>9.2f} | {v0:>7.2f} {v1:>7.2f} {v2:>7.2f} | {s0:>5.0f} {s1:>5.0f} {s2:>5.0f}")

# ---- plot ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 4))
for i in range(3):
    ax.plot(range(n_steps), mem_out[i], label=f"neuron {i} voltage")
    for t in range(n_steps):
        if spk_out[i][t] == 1:
            ax.axvline(t, color=f"C{i}", alpha=0.2)
ax.axhline(1.0, color="black", linestyle="--", label="threshold")
ax.set_xlabel("timestep")
ax.set_ylabel("membrane voltage")
ax.legend()
ax.set_title("3-neuron LIF layer")
plt.tight_layout()
plt.savefig("step2_plot.png", dpi=120)
