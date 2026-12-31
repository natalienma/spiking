# Spiking Neural Network Notebook
 
My notes from building a spiking neural network. SNN neurons build up voltage over time and only fire when they cross a threshold.
 
**What's in here:**
 
| Experiment | What it does | Result |
|---|---|---|
| [`toy/`](toy/) | A 3-neuron layer with a hand-written, trace-based STDP (spike-timing-dependent plasticity) rule: strengthens and weakens weights by spike timing | Weights go up when an input fires before the neuron, down when it fires after |
| [Soft vs. hard reset](mnist/mnist_lif_hard_soft.md) | Same network and starting weights on MNIST; only the reset after a spike changes | **91.0% vs. 33.7%** test accuracy (1 epoch, 1 seed) |
| [Dense vs. sparse tensors](sparse_tensor_report.md) | Energy use of each format on one spoken-digit sample | Sparse used **7.4% more** energy |
| [`boxmodel_SHD.py`](boxmodel_SHD.py) | Trains a 2-layer network on spoken digits (Spiking Heidelberg Digits) | Runs; accuracy not recorded yet |
 
Neurons come from [snnTorch](https://github.com/jeshraghian/snntorch). The MNIST and SHD networks train with surrogate gradients.
 
**Run the toy model:**
 
```bash
pip install snntorch torch numpy matplotlib
python toy/toy_model.py
```
 
**Notes:** [Equations](#equations) · [Hyperparameters](#hyperparameters-vs-trained-parameters) · [Questions](#questions) · [Learning rules](#learning-rules) · [Next steps](#next-steps)
 
---
 
# Notes
 
## Equations
 
### Spike times
 
$$s(t) = \sum_k \delta(t - t_k)$$
 
- list of moments the neuron spiked
- `t_k` = time of the k-th spike
- `δ`, delta = spike shaped function that is 0 everywhere except when fired
 
### Neuron's voltage activity (in continuous calculus)
 
$$\tau_m \frac{dV(t)}{dt} = -(V(t) - V_{rest}) + R\,I(t)$$
 
- `V` = voltage, activation
- `-(V(t) - Vrest)` = bring back to resting voltage
- `RI(t)` = incoming current pushing voltage up or down
- `tau_m` = how fast the neuron drains. bigger tau_m = slower draining neuron.
 
### Neuron's voltage activity (in discrete code)
 
$$V[t] = \beta V[t-1] + I[t] - S[t-1]\,V_{th}$$
 
- `V[t-1]` = voltage at previous time point
- `β`, beta = a number between 0 and 1, used to decay voltage at previous time
- `βV[t-1]` = take the previous voltage and shrink it a bit
- `I[t]` = the current coming in now
- `S[t-1] * Vth` = if the neuron just spiked, S[t-1] = 1. Subtract the threshold amount to reset so that it doesn't immediately spike again
 
> **NOTE:** on GPUs, the network has to calculate the activity of every neuron at every time step. On event-driven hardware/neuromorphic silicon like Loihi: neuron core only wakes up and computes when it receives a spike.
 
### Will this neuron fire? Is it above the threshold?
 
$$S[t] = \Theta(V[t] - V_{th})$$
 
- `Θ` is a function that decides if the voltage passed the threshold. 0 = no, 1 = yes.
 
### Total current into a neuron
 
$$I[t] = \sum_j w_j S_j[t]$$
 
- `j` = every upstream neuron
- `S_j[t]` = whether it spiked or not (1 or 0)
- multiply by that synapse's weight, `w_j`
 
---
 
## Hyperparameters vs. trained parameters
 
| Hyperparameters | Trained parameters |
|---|---|
| A+ and A- (strengthen/weaken amounts) | synapse weights |
| tau (usually fixed) | threshold (although usually fixed) |
 
---
 
## Questions
 
**1. Over time, if B often fires after A, we increase the weight `w` between the two. Isn't this artificially inflating the number of times B will fire? Why not let A naturally influence B?**
 
- `w` is randomly assigned at first. Updating it is just learning
 
**2. Why do we overwrite the entire weight matrix with new data every time? And why can we only overwrite 3%? If it was that easy, why haven't we been doing it before?**

 - 
 
**3. How can delta_t be negative when neuron B firing relies on neuron A to fire?**
 
- neuron B has many dendrites (inputs), so neuron A can be 0, and neuron B can still fire.
- an SNN does not look like a typical ANN, where there are rounds, passes, or feed-forward. A and B are their own neurons, like people in a room that shout whenever they hear enough. There are no sequential layers like in ANNs.
- so if B fires before A, delta_t is negative. this just says that A does not cause B.
 
**4. Do the edges/weights have direction?**
 
- Yes. Just because A does not cause B, does not mean B does not cause A. B can cause A if B happens before A and the spikes are close in time.
- for this reason there is `w_AB` and `w_BA`, which can have two different values and STDP calculations
 
**5. Infinite Firing Loop? A causes B, B causes A, repeat?**
 
- This recurrent excitation is called a seizure.
- Fix: inhibitory connections. Some synapses have negative weights that suppress.
 
**6. Why Trace?**
 
Tracing the input neurons' firing behavior is like a stripped down version of a LIF, without the sum.
 
You add a `trace[j]` value for each input neuron:
 
```python
trace[j] = beta_trace * trace[j] + (1 if input[j] spiked, else 0)
```
 
**7. Why SHD?**
 
- Like the MNIST dataset for classifying numbers, but through binary sound instead of images.
- bins: basically how much time is in one timestep
 
---
 
## Learning rules
 
### Surrogate gradients with backprop
 
After forward pass, how do we determine loss/accuracy?
 
**Spike Based Readout**
 
Let's say we are using the MNIST dataset, and the correct output is 3, so output neuron 3 should be most activated.
Regular NNs are sequential, so the activations will only "land" on the last/output layer once. But SNNs are recurrent and can be cyclical-- there is no clear "end."
 
So we count the number of times output neuron 3 spiked, and compare it to all the other output neurons. If neuron 3 spiked 40 times out of 100 timesteps, and neuron 7 spiked 50 times, then this is (confidently) wrong.
 
Cross entropy punishes this confident inaccuracy, so it's actually better to get the wrong answer by a small margin, with lots of noise.
 
**Final Timestep Readout**
 
Only counts the state of the final timestep
 
**Membrane potential readout**
 
The most common-- adds up all the voltage in the output neurons, built up over the entire sequence, then softmaxes that. Because voltage is continuous, it will be less noisy than spikes.
 
### STDP with Logistic Regression
 
Similar to surrogate gradients but you don't touch the hidden layers' weights. This way you don't have to deal with the non-differentiable dspk/dmem.
 
### R-STDP
 
STDP with global reward signals. Only adds delta_w if eligible/correct output. Still timing-based with pre-post synaptic delta_t, which is proportional to trace value.
 
---
 
## Next steps
 
**Done**
 
- [x] add trace behavior
- [x] add reset behavior
- [x] extend SNN
- [x] sparse tensor format
- [x] study supervised learning rules: surrogate gradients, R-STDP, STDP with logistic regression
- [x] use real datasets to test/validate: MNIST, SHD
 
**To do**
 
- [ ] different types of neurons
- [ ] tiling
- [ ] conditional kernels
- [ ] parallelism/parallel scan
- [ ] how do cochlear models work?
- [ ] test small, medium and large bins (table below)
- [ ] at what point do you stop/is the model competent enough
- [ ] variable beta for different neurons (heterogeneous time constants)
 
| Bin size | Time per bin | Timesteps per sample |
|---|---|---|
| Small (fine-grained) | ~1–5ms | ~200–1000 |
| Medium | ~10ms | ~100 |
| Big (coarse) | ~20–50ms | ~20–50 |
 
