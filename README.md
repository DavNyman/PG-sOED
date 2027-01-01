# Policy Gradient Reinforcement Learning for Bayesian Sequential Optimal Experimental Design

This repository contains the Python implementation and numerical examples accompanying my master's thesis, *Policy Gradient Reinforcement Learning for Bayesian Sequential Optimal Experimental Design*.

The implementation combines Bayesian experimental design with deterministic policy gradient reinforcement learning to optimize sequences of experiments.

## Numerical examples

- **Example 1:** Linear observation model without experimental costs.
- **Example 2:** Linear observation model with design-dependent experimental costs.
- **Example 3:** Quadratic observation model with ten unknown parameters and fifteen sequential experiments.

## Installation

Clone the repository:

git clone https://github.com/DavNyman/PG-sOED.git
cd PG-sOED


Install the required Python packages:

pip install -r requirements.txt


## Running the examples

Execute the following commands from the repository root:

python -m examples.example_1
python -m examples.example_2
python -m examples.example_3

Each example trains and assesses a policy and generates the corresponding numerical results and figures.

## Reproducibility

The experimental configurations, network architectures and training parameters are specified in the individual example scripts.

Observation scaling is specified in `pg_soed.py` and should be adjusted according to the instructions for each example.

Numerical results may vary depending on random initialization, package versions and computational environment.

## Author

David Nyman

## Acknowledgements

This work was conducted within the Flexible Clean Propulsion Technologies (Flex-CPT) project.

This repository builds upon the sequential optimal
experimental design (sOED) framework developed by
Shen and Huan.

Original repository:
[wgshen/sOED](https://github.com/wgshen/sOED)

The original implementation was adapted and extended
as part of my master's thesis, *Policy Gradient
Reinforcement Learning for Bayesian Sequential
Optimal Experimental Design*, at Åbo Akademi University.

The modifications focus on experimental design criteria,
reward functions, policy training, numerical evaluation
and visualization of learned experimental designs.

## References

Shen, W. and Huan, X. (2023).
Bayesian sequential optimal experimental design for
nonlinear models using policy gradient reinforcement
learning.
*Computer Methods in Applied Mechanics and Engineering*,
416, 116304.

- [Published article](https://doi.org/10.1016/j.cma.2023.116304)
- [arXiv preprint](https://arxiv.org/abs/2110.15335)
- [Original source code](https://github.com/wgshen/sOED)

## License

This repository contains code derived from the original
sOED framework, which is distributed under the MIT License.
See the [LICENSE](LICENSE) file for details.
