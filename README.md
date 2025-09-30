# Exercise 1: Optical Flow

Author: Blaž Grilj

## Introduction

This project focuses on estimating optical flow between consecutive images by comparing **local** and **global** methods. Specifically, we implemented and analyzed the **Lucas-Kanade** [1] and **Horn-Schunck** [2] approaches.

The main challenge was to accurately capture motion details while ensuring a smooth flow field. To address this, we applied **Gaussian smoothing**, computed **image gradients**, and tuned regularization parameters for both methods.

---

## Experiments

### 1. Implemented Methods

* **Lucas-Kanade**: A local method that estimates flow using neighborhood gradients.
* **Horn-Schunck**: A global method that enforces smoothness constraints across the entire image.

### 2. Synthetic Data Test

We first tested both methods on a rotated random noise image.

* Lucas-Kanade captured local motion but produced noisier results.
* Horn-Schunck yielded smoother and more globally consistent results.

### 3. Real-World Images

We tested on real-life data, including provided datasets and movie frames:

* Vehicle and train sequences captured large foreground motion and background variations.
* Complex motion (e.g., smoke, walking people) introduced noise and artifacts.
* The Horn-Schunck method sometimes over-smoothed, while Lucas-Kanade preserved fine detail but introduced noise.

### 4. Reliability Check

To assess the reliability of Lucas-Kanade flow, we incorporated the **Harris response**:

* Low responses indicated unreliable regions.
* This reduced noise and eliminated spurious large vectors in static areas.

### 5. Parameter Tuning

* **Lucas-Kanade**: Smaller neighborhoods preserved fine details but increased noise; larger ones smoothed flow but lost detail.
* **Horn-Schunck**: Smaller λ preserved detail with more noise; larger λ smoothed flow excessively. Increasing iterations improved results but increased runtime.

### 6. Hybrid Acceleration

We improved Horn-Schunck by initializing flow with Lucas-Kanade output:

* Convergence was ~4× faster with the same number of iterations.
* Resulted in both improved accuracy and reduced computational time.

**Computation times (1000 iterations):**

| Method                           | Time [s] |
| -------------------------------- | -------- |
| Horn-Schunck (default)           | 1.54     |
| Horn-Schunck + Lucas-Kanade init | 0.41     |

---

## Conclusion

* Both methods perform well in **high-texture regions with clear motion**.
* **Lucas-Kanade** is better at capturing fine details but is sensitive to noise.
* **Horn-Schunck** produces smoother fields but may over-smooth complex motion.
* Hybrid initialization combines the strengths of both approaches, balancing accuracy and efficiency.

---

## References

[1] B. D. Lucas and T. Kanade, “An iterative image registration technique with an application to stereo vision,” *IJCAI’81: 7th International Joint Conference on Artificial Intelligence*, vol. 2, 1981, pp. 674–679.
[2] B. K. Horn and B. G. Schunck, “Determining optical flow,” *Artificial Intelligence*, vol. 17, no. 1–3, pp. 185–203, 1981.
