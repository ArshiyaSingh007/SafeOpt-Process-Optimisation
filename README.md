# SafeOpt Process Optimization

**Bubble detection and safe parameter optimisation for sterile vial filling**

---

## Contents

- [The problem](#the-problem)
- [Our approach](#our-approach)
- [1. Bubble detection with YOLOv11](#1-bubble-detection-with-yolov11)
- [2. Safe parameter tuning with SafeOpt](#2-safe-parameter-tuning-with-safeopt)
- [Results](#results)
- [Why it matters](#why-it-matters)
- [Limitations and future work](#limitations-and-future-work)
- [Repository and links](#repository-and-links)
- [References](#references)

---

## The problem

In sterile vial filling, **air bubbles and foam** can form in the vial. They cause:

- **Wrong dose.** Air bubbles lead to an incorrect fill volume.
- **Broken sterility.** Foam stops the vial from sealing properly.
- **Rejected product.** These defects lead to waste and regulatory problems.

Bubbles and foam come mainly from two process parameters:

- **Nozzle height.** A nozzle placed too high makes the falling jet splash and trap air.
- **Fluid flow rate.** A high or sudden flow rate hits the liquid surface harder (a higher Weber number), which disturbs it and makes foam.

The bubbles look different depending on what caused them.

### The gap

Filling lines today run with **fixed, offline-tuned parameters** in an open loop, so they cannot correct themselves when bubbles start to form. A supervised ML model could suggest better settings, but two things stop that:

1. **There is no data.** Public datasets have vial images and bubble counts, but not the filling parameters that produced them. Generating that data with CFD took *days per data point*.
2. **Big jumps are risky.** A model may suggest settings far from what the line runs now. Jumping straight to them can make the process unstable and ruin a batch.

**What we need:** a closed loop that *detects* bubbles in real time and *moves the parameters gradually and safely* towards the best settings, without leaving known safe operating conditions.

---

## Our approach

We treat vial filling as an **online optimisation problem**. The line is observed, one small and safe parameter change is made, and the loop repeats. The bubble count measured by a vision model is the feedback signal.

<p align="center">
  <img src="assets/system_architecture.png" width="850" alt="System architecture"/>
</p>

| Stage | What happens |
|---|---|
| **Dataset** | Vial images of bubbles and foam collected from papers, open sources and Roboflow, then augmented |
| **YOLOv11 detection** | A CNN finds and counts bubbles and foam in each vial image |
| **CPP space** | The tunable parameters are nozzle height *h* and flow rate *v* |
| **SafeOpt loop** | A Gaussian Process models bubbles as a function of (*h*, *v*) and picks the next point to try that it is confident is safe |
| **Output** | The best low-bubble operating point and the region proven safe |

---

## 1. Bubble detection with YOLOv11

We chose **YOLOv11s** because it is a single-stage detector with low latency and a small memory footprint, so it can run on edge hardware such as a Jetson or Raspberry Pi. It detects two classes: **Bubble** and **Foam**.

| Setting | Value |
|---|---|
| Model | YOLOv11s |
| Input resolution | 1280 × 1280 |
| Dataset | 772 images (663 train / 56 val / 53 test) |
| Augmentation | Noise and blur (Roboflow) |
| Epochs / batch size | 100 / 16 |

<p align="center">
  <img src="assets/yolo_training_curves.png" width="850" alt="YOLOv11 training curves"/>
  <br><em>Training and validation loss and mAP curves</em>
</p>

---

## 2. Safe parameter tuning with SafeOpt

[SafeOpt](https://arxiv.org/abs/1509.01066) (Berkenkamp et al., 2016) is a Bayesian optimisation algorithm. It improves an unknown function while only ever testing points that are **safe with high probability**. It was first used to tune quadrotor controllers on real hardware. We map it directly onto vial filling:

| SafeOpt (quadrotor) | Vial filling |
|---|---|
| Controller gains (*k*₁, *k*₂) | Nozzle height *h*, flow rate *v* |
| Trajectory-tracking performance | −(bubble count) |
| Unsafe gains → unstable flight | Unsafe settings → foaming, turbulence, bad fills |
| Sensor feedback | YOLOv11 bubble count |
| Starts from a known safe controller | Starts from a known safe filling setting |

It also works much like **EVOP (Evolutionary Operation)**, a technique factories already use. Both make small changes during normal production that are too small to produce defective product but big enough to find better settings.

### Problem setup

| Item | Value |
|---|---|
| Parameter space | *h* ∈ [5, 25] mm, *v* ∈ [0.5, 5] mL/s (900-point grid) |
| Objective | maximise *J*(*a*) = −*b*(*a*), where *b* is the bubble count |
| Safety constraint | at most 10 bubbles |
| Surrogate model | Gaussian Process, RBF kernel with ARD (ℓ<sub>h</sub> = 4.0 mm, ℓ<sub>v</sub> = 0.9 mL/s) |
| Observation noise | σ<sub>ω</sub>² = 1 bubble² |
| Safe starting point | *h* = 15 mm, *v* = 2.0 mL/s |

The search space deliberately includes unsafe regions, so the test shows whether SafeOpt can avoid them.

### The algorithm

At each iteration *n*, the GP gives a mean μ<sub>n</sub> and standard deviation σ<sub>n</sub> for every candidate, which define a confidence band:

```
l_n(a) = μ_n(a) − √β_n · σ_n(a)     # worst plausible reward
u_n(a) = μ_n(a) + √β_n · σ_n(a)     # best plausible reward
```

1. **Safe set:** `S_n = { a : l_n(a) ≥ J_min }`. These points are certified safe even in the worst case.
2. **Potential maximisers:** `M_n = { a ∈ S_n : u_n(a) ≥ max l_n }`. These could beat the current best point.
3. **Expanders:** `G_n = { a ∈ S_n : g_n(a) > 0 }`. Testing these could certify new points as safe.
4. **Next point to test:** `a_n = argmax over G_n ∪ M_n of (u_n − l_n)`. This is the most uncertain point, so it teaches the model the most.
5. **Measure and update:** measure the bubble count at `a_n` and update the GP.

The loop stops when `G_n ∪ M_n` is empty, the experiment budget runs out, or the target quality holds over several iterations.

The method assumes that nearby settings give similar bubble counts and that quality changes at a bounded rate (Lipschitz). This is reasonable because the fluid dynamics are continuous.

---

## Results

### Bubble and foam detection

| Metric | Value |
|---|---|
| mAP@0.5 | **0.757** |
| mAP@0.5:0.95 | 0.419 |
| Precision | 0.748 |
| Recall | 0.723 |
| mAP@0.5 for Bubble / Foam | 0.817 / 0.941 |

<p align="center">
  <img src="assets/yolo_detections.png" width="600" alt="Bubbles and foam detected by YOLOv11"/>
  <br><em>Bubbles (top) and foam (bottom) detected on test images</em>
</p>

<p align="center">
  <img src="assets/yolo_bubble_counts.png" width="700" alt="Bubble counts per image"/>
  <br><em>Bubble count for each image. This count is the signal fed into SafeOpt.</em>
</p>

### SafeOpt

We tested SafeOpt on a synthetic, convex bubble-count surface with a known optimum at *h* = 15 mm, *v* = 2.5 mL/s, with Gaussian noise added to each measurement.

<p align="center">
  <img src="https://github.com/user-attachments/assets/7004f641-3f1d-4884-8fe2-7aab7754b348" width="420" alt="SafeOpt exploration animation"/>
  <br><em>SafeOpt exploring the parameter space in real time</em>
</p>

| Iteration 0 | Iteration 8 |
|---|---|
| <img src="assets/safeopt_iter_00.png" width="400"/> | <img src="assets/safeopt_iter_08.png" width="400"/> |
| **Iteration 16** | **Iteration 24** |
| <img src="assets/safeopt_iter_16.png" width="400"/> | <img src="assets/safeopt_iter_24.png" width="400"/> |

<p align="center">
  <img src="assets/safeopt_summary.png" width="900" alt="SafeOpt summary over 25 iterations"/>
  <br><em>Bubble count per iteration, growth of the safe set, and the full path of evaluated points</em>
</p>

| Outcome | Value |
|---|---|
| Total evaluations | 26 |
| Best setting found | *h* = 13.97 mm, *v* = 2.517 mL/s → **0 bubbles** (iteration 5) |
| True optimum | *h* = 15.00 mm, *v* = 2.500 mL/s |
| Distance to optimum | 1.035 (Euclidean, unnormalised) |
| Safe set growth | 17 → 419 of 900 grid points (iterations 1 to 20) |
| Safety violations | **None.** No point tested went past the 10-bubble limit. |

**What this shows:** SafeOpt found a near-optimal, bubble-free setting within 5 iterations. It grew the certified safe region steadily and never tested an unsafe setting.

---

## Why it matters

Reject rates in commercial vial filling run at 2–13%, and about 3% of all vials are rejected for wrong fill volume or a bad seal. Air bubbles and foam cause both. A rough estimate for a single line:

| Line output | Per minute | Per day (8 h) |
|---|---|---|
| Vials produced | 90 | ~43,000 |
| Value at ₹100/vial | ₹9,000 | ₹43,00,000 |
| Defects at 1% | 0.9 vials | 430 vials |
| **Loss from defects** | ₹90 | **₹43,000** |

Over 300 working days, that is **about ₹1.3 crore a year** lost to filling defects on one line.

### Deployment idea: SafeOpt with a digital twin

Changing process parameters many times during production is not practical, and it is hard to validate. Instead, SafeOpt can first run against a **digital twin** of the filling line:

```
1. Initialise SafeOpt at known safe operating conditions
2. Repeat until converged:
     choose the next safe parameters with SafeOpt
     simulate the fill in the digital twin and count bubbles
     update the GP and smooth the parameter path
3. Extract the steady-state low-bubble operating region
4. Validate it, then deploy it to the real line
```

---

## Limitations and future work

**Detection**
- The model looks at static vials after filling, not during filling.
- The training images come from mixed sources. They should be replaced with images that match industrial vials, lighting and orientation.
- Accuracy needs to improve through more data and tuning of epochs and resolution.
- A production setup needs a global-shutter machine-vision camera with a telecentric lens, which adds cost.

**SafeOpt**
- It assumes a safe set exists and a safe starting point is known in advance.
- It assumes the process is smooth (Lipschitz) and that *h* and *v* are enough to explain bubble formation.
- It was tested only on a synthetic convex surface. Validating it needs real process data.

**Next steps**
- Model the link between process parameters and foaming more rigorously.
- Improve the accuracy of the detection model.
- Build the SafeOpt + digital twin pipeline.
- Feed the model's suggestions to the filling machine's actuators for real-time correction.

---

## Repository and links

| Resource | Link |
|---|---|
| SafeOpt implementation | [`run_SafeOpt1.py`](run_SafeOpt1.py) |
| SafeOpt animation | [`SafeOpt_visualization.gif`](SafeOpt_visualization.gif) |
| YOLOv11 training notebook | [Google Colab](https://colab.research.google.com/drive/1ihErclg8B2OzgkElVpER57unmfNT1uDr?usp=sharing) |

The two parts run as separate Python programs. The YOLOv11 bubble count is passed to SafeOpt as its measurement input.

---

## References

1. F. Berkenkamp, A. P. Schoellig, A. Krause, "Safe controller optimization for quadrotors with Gaussian processes," *ICRA*, 2016. [arXiv:1509.01066](https://arxiv.org/abs/1509.01066)
2. V. Bello, E. Bodo, S. Merlo, "Optical multi-parameter measuring system for fluid and air bubble recognition," *Sensors*, 23(15), 2023. [Link](https://www.mdpi.com/1424-8220/23/15/6684)
3. D. L. Galata et al., "Applications of machine vision in pharmaceutical technology: A review," *Eur. J. Pharm. Sci.*, 159, 2021. [Link](https://www.sciencedirect.com/science/article/pii/S0928098721000191)
4. M. Jałowiecka, Ł. Makowski, "Computational fluid dynamics modelling of short time bottle filling process," *Chemical and Process Engineering*, 2020.
5. C. J. Matice, "Simulation of high speed filling," Stress Engineering Services Technical Report, 2010.
