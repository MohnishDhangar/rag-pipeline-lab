# Reference review before freezing

Read the original PDF pages. Confirm the full answer, not only the short quotation anchors.
No RAG answers are included. References are assistant drafts and may need correction.
For each item, edit decisions.json: set all three checks to true only after review.
If an answer needs correction, edit the candidate dataset, regenerate this packet into a new directory, and review the changed version.
Fill in reviewer and reviewed_at. The apply command refuses missing or rejected checks.

## np_fno_kernel

Explain how the Fourier neural operator (FNO) parameterizes its global integral kernel and combines it with local nonlinear transformations.

Draft reference: FNO learns a truncated Fourier-space kernel, applies it through Fourier transforms, and combines the resulting global operation with pointwise transformations and nonlinear activations.

- Fourier Neural Operator for Parametric Partial Differential Equations — PDF page 5; anchor: `Fourier space`.
  Local PDF: `data/papers/fno_2010.08895v3.pdf`. [Official version](https://arxiv.org/abs/2010.08895v3)
- Fourier Neural Operator for Parametric Partial Differential Equations — PDF page 3; anchor: `local activation functions`.
  Local PDF: `data/papers/fno_2010.08895v3.pdf`. [Official version](https://arxiv.org/abs/2010.08895v3)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_fno_resolution

In Figure 1 of the FNO paper, what training and evaluation grid sizes demonstrate zero-shot super-resolution, and what are their refinement factors?

Draft reference: The example trains at 64 by 64 by 20 and evaluates at 256 by 256 by 80: fourfold refinement in each dimension without resolution-specific retraining.

- Fourier Neural Operator for Parametric Partial Differential Equations — PDF page 2; anchor: `64 × 64 × 20`.
  Local PDF: `data/papers/fno_2010.08895v3.pdf`. [Official version](https://arxiv.org/abs/2010.08895v3)
- Fourier Neural Operator for Parametric Partial Differential Equations — PDF page 2; anchor: `256 × 256 × 80`.
  Local PDF: `data/papers/fno_2010.08895v3.pdf`. [Official version](https://arxiv.org/abs/2010.08895v3)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_deeponet_inputs

In DeepONet, what information enters the branch and trunk networks, and which sampling locations must remain consistent across input functions?

Draft reference: The branch receives input-function values at shared sensor locations; the trunk receives output evaluation coordinates. Input sensors are fixed across functions, while output locations may vary.

- DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators — PDF page 3; anchor: `sensor locations`.
  Local PDF: `data/papers/deeponet_1910.03193v3.pdf`. [Official version](https://arxiv.org/abs/1910.03193v3)
- DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators — PDF page 3; anchor: `output locations`.
  Local PDF: `data/papers/deeponet_1910.03193v3.pdf`. [Official version](https://arxiv.org/abs/1910.03193v3)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_deeponet_errors

Why does the DeepONet paper distinguish universal approximation from successful training and prediction on unseen functions?

Draft reference: Approximation capacity does not ensure optimization succeeds or predictions generalize. The paper separates approximation, optimization and generalization errors, motivating an architecture that addresses practical learning.

- DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators — PDF page 3; anchor: `optimization error`.
  Local PDF: `data/papers/deeponet_1910.03193v3.pdf`. [Official version](https://arxiv.org/abs/1910.03193v3)
- DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators — PDF page 3; anchor: `generalization error`.
  Local PDF: `data/papers/deeponet_1910.03193v3.pdf`. [Official version](https://arxiv.org/abs/1910.03193v3)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_pino_resolutions

How does PINO combine supervised examples and equation constraints when their discretization resolutions differ?

Draft reference: PINO combines coarse-resolution training examples with PDE constraints evaluated at higher resolution to learn an operator. Physics loss supplies information beyond the coarse observed grid.

- Physics-Informed Neural Operator for Learning Partial Differential Equations — PDF page 1; anchor: `coarse-resolution training data`.
  Local PDF: `data/papers/pino_2111.03794v4.pdf`. [Official version](https://arxiv.org/abs/2111.03794v4)
- Physics-Informed Neural Operator for Learning Partial Differential Equations — PDF page 1; anchor: `higher resolution`.
  Local PDF: `data/papers/pino_2111.03794v4.pdf`. [Official version](https://arxiv.org/abs/2111.03794v4)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_pino_finetune

What extra optimization does PINO perform at test time, and how does that differ from operator training across a family of PDE instances?

Draft reference: Operator training learns across instances using available data and equation losses. Test-time refinement fine-tunes the learned operator for one PDE instance using equation loss.

- Physics-Informed Neural Operator for Learning Partial Differential Equations — PDF page 2; anchor: `at test time`.
  Local PDF: `data/papers/pino_2111.03794v4.pdf`. [Official version](https://arxiv.org/abs/2111.03794v4)
- Physics-Informed Neural Operator for Learning Partial Differential Equations — PDF page 2; anchor: `equation loss`.
  Local PDF: `data/papers/pino_2111.03794v4.pdf`. [Official version](https://arxiv.org/abs/2111.03794v4)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_mp_pde_pushforward

In Message Passing Neural PDE Solvers, what distribution-shift problem motivates the pushforward trick, and through which unrolled step do gradients propagate?

Draft reference: Rollouts feed model-generated states back as inputs, unlike ground-truth training states. The reported two-step unroll backpropagates only through the final step to improve stability.

- Message Passing Neural PDE Solvers — PDF page 4; anchor: `distribution shift problem`.
  Local PDF: `data/papers/mp_pde_2202.03376v3.pdf`. [Official version](https://arxiv.org/abs/2202.03376v3)
- Message Passing Neural PDE Solvers — PDF page 4; anchor: `last unroll step`.
  Local PDF: `data/papers/mp_pde_2202.03376v3.pdf`. [Official version](https://arxiv.org/abs/2202.03376v3)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_mp_pde_bundling

How does temporal bundling in Message Passing Neural PDE Solvers reduce solver calls and opportunities for autoregressive distribution shift?

Draft reference: Each call predicts K future timesteps together, reducing calls by a factor of K and reducing how often predicted outputs are fed back into subsequent calls.

- Message Passing Neural PDE Solvers — PDF page 4; anchor: `factor of K`.
  Local PDF: `data/papers/mp_pde_2202.03376v3.pdf`. [Official version](https://arxiv.org/abs/2202.03376v3)
- Message Passing Neural PDE Solvers — PDF page 4; anchor: `temporal bundling trick`.
  Local PDF: `data/papers/mp_pde_2202.03376v3.pdf`. [Official version](https://arxiv.org/abs/2202.03376v3)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_pinn_grad_failure

According to Understanding and mitigating gradient pathologies in physics-informed neural networks, how does stiffness create a training failure across loss terms?

Draft reference: Stiff gradient-flow dynamics produce unequal backpropagated gradient magnitudes across loss terms. Optimizing the composite loss can therefore neglect constraints whose gradients are comparatively small.

- Understanding and mitigating gradient pathologies in physics-informed neural networks — PDF page 2; anchor: `gradient flow dynamics`.
  Local PDF: `data/papers/pinn_grad_2001.04536v1.pdf`. [Official version](https://arxiv.org/abs/2001.04536v1)
- Understanding and mitigating gradient pathologies in physics-informed neural networks — PDF page 2; anchor: `back-propagated gradients`.
  Local PDF: `data/papers/pinn_grad_2001.04536v1.pdf`. [Official version](https://arxiv.org/abs/2001.04536v1)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_pinn_grad_weighting

In Algorithm 1 of the gradient pathologies paper, which gradient statistics determine the adaptive loss weights and how are those weights smoothed?

Draft reference: The instantaneous weight compares the maximum PDE-residual gradient magnitude with the mean data-term gradient magnitude. A moving-average update smooths the weight before the parameter update.

- Understanding and mitigating gradient pathologies in physics-informed neural networks — PDF page 10; anchor: `moving average`.
  Local PDF: `data/papers/pinn_grad_2001.04536v1.pdf`. [Official version](https://arxiv.org/abs/2001.04536v1)
- Understanding and mitigating gradient pathologies in physics-informed neural networks — PDF page 10; anchor: `mean of`.
  Local PDF: `data/papers/pinn_grad_2001.04536v1.pdf`. [Official version](https://arxiv.org/abs/2001.04536v1)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_cross_operators

Compare FNO and DeepONet in how they represent an input function and produce evaluations of an output function.

Draft reference: FNO transforms discretized function features using learned Fourier kernels. DeepONet encodes sampled input values in a branch and combines them with trunk features of output coordinates.

- Fourier Neural Operator for Parametric Partial Differential Equations — PDF page 5; anchor: `Fourier space`.
  Local PDF: `data/papers/fno_2010.08895v3.pdf`. [Official version](https://arxiv.org/abs/2010.08895v3)
- DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators — PDF page 3; anchor: `branch net`.
  Local PDF: `data/papers/deeponet_1910.03193v3.pdf`. [Official version](https://arxiv.org/abs/1910.03193v3)
- DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators — PDF page 3; anchor: `trunk-net`.
  Local PDF: `data/papers/deeponet_1910.03193v3.pdf`. [Official version](https://arxiv.org/abs/1910.03193v3)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

## np_cross_optimization

Compare PINO test-time refinement with the adaptive loss weighting in the gradient pathologies paper: what is being adapted and from which information?

Draft reference: PINO refines a learned operator for one instance using equation loss. Gradient-pathology annealing balances composite PINN loss terms using statistics of their backpropagated parameter gradients.

- Physics-Informed Neural Operator for Learning Partial Differential Equations — PDF page 2; anchor: `fine-tune`.
  Local PDF: `data/papers/pino_2111.03794v4.pdf`. [Official version](https://arxiv.org/abs/2111.03794v4)
- Understanding and mitigating gradient pathologies in physics-informed neural networks — PDF page 10; anchor: `gradient statistics`.
  Local PDF: `data/papers/pinn_grad_2001.04536v1.pdf`. [Official version](https://arxiv.org/abs/2001.04536v1)

- [ ] Reference is scientifically correct and appropriately limited.
- [ ] Full cited passages support every substantive reference claim.
- [ ] Question is standalone and unambiguous.

