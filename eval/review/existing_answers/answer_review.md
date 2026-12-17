# Blinded answer review

Review this document before opening case_map.json. Strategy names and GPT judge scores are hidden.
This is a risk-enriched sample with random controls, not an unbiased estimate of overall accuracy.
Rate correctness, support and completeness from 0 to 1; judge whether abstention was appropriate.
A valid citation can still point to the wrong paper. Verify the original PDF when equations or numerical claims matter.

## case_001

For an elastic cloth folding onto itself, compare how GNS and MeshGraphNets construct physical interactions, and identify what extra structural information a mesh-based model can exploit that a particle-only neighbor graph may miss.

Answer:

For cloth folding onto itself, **GNS** connects nearby particles with a fixed-radius world-space graph and uses relative world-space positions as edge features. Because it lacks the cloth’s resting-state structure, its errors can accumulate and make rollouts unstable. [SOURCE meshgraphnets:ff2c42895ee0d8ca:pdfpage8]

**MeshGraphNets** uses both mesh edges, which carry relative mesh-space positions, and world edges, which connect nodes close in physical space even when they are far apart on the cloth surface. This lets it represent the cloth’s surface structure while also passing information across folds to model contact and self-collision. [SOURCE meshgraphnets:2676ec0cc313a715:pdfpage4] [SOURCE meshgraphnets:4a5f59c7f5787c82:pdfpage8]

Retrieved evidence:

Source meshgraphnets; PDF page 8; ID meshgraphnets:ff2c42895ee0d8ca

```text
ages at 20k nodes, an order of magnitude more than seen in training. This result shows the strength
of learning resolution and scale-independent models: we do not necessarily need to train on costly
high-resolution simulation data; we may be able to learn to simulate large systems that would be too
slow on conventional simulators, by training on smaller examples and scaling up at inference time.
A more in-depth analysis on scaling can be found in the appendix A.5.3.
Comparison to mesh-free GNS model We compared our method to the particle-based method
GNS [37] on the ﬁxed-mesh dataset F LAGSIMPLE to study the importance of mesh-space embed-
ding and message-passing. As in GNS, the encoder builds a graph with ﬁxed radius connectivity
(10-20 neighbors per node), and relative world-space position embedded as edge features. As GNS
lacks the notion of cloth’s resting state, error accumulates dramatically and the simulation becomes
unstable, with slight improvements if providing 5 steps of history (Figure 5b).
We also explored a hybrid method (GNS+mesh-pos) which adds a mesh-space relative position
feature uij to the GNS edges. This yields rollout errors on par with our method (ﬂattening after
50 steps due to decoherence in both cases), however, it tends to develop artifacts such as entangled
triangles, which indicate a lack of reliable understanding of the mesh surface (video). On irregularly
spaced meshes (F LAGSIMPLE ), GNS+mesh-pos was not able to produce stable rollouts at all. A
ﬁxed connectivity radius will always oversample high-res regions, and undersample low-res regions
of the mesh, leading to instabilities and high rollout errors (Figure 5b, right). We conclude that both
having access to mesh-space positions as well as passing messages along the mesh edges are crucial
for making predictions on irregularly spaced meshes.
Conversely, we found that passing message purely in mesh-space, without any world-space edges,
also produces substandard results. On F LAGDYNAMIC and S PHERE DYNAMIC we observe an in-
```

Source meshgraphnets; PDF page 8; ID meshgraphnets:4a5f59c7f5787c82

```text
for making predictions on irregularly spaced meshes.
Conversely, we found that passing message purely in mesh-space, without any world-space edges,
also produces substandard results. On F LAGDYNAMIC and S PHERE DYNAMIC we observe an in-
crease in rollout RMSE of 51% and 92% respectively, as (self-)collisions are harder to predict with-
out world edges. In the latter case this is particularly easy to see: the obstacle mesh and cloth mesh
are not connected, so without world edges, the model cannot compute their interaction at all.
Comparison to GCNs To study the role of the graph network architecture, we tested our model
against GCNs [21], which do not compute messages on edges. We adopted the GCN architecture
from Belbute-Peres et al. [5] (without the super-resolution component) and trained it in the same
setup as in our approach, including e.g. training noise and integration. We replicated results on the
aerodynamical steady-state prediction task it was designed for (see Section A.4.2). On the much
richer A IRFOIL task, however, GCN was unable to obtain stable rollouts. This is not simply a
question of capacity; we created a hybrid (GCN-MLP) with our model (linear layers replaced by
2-hidden-layer MLPs + LayerNorm; 15 GCN blocks instead of 6), but the rollout quality was still
poor (Figure 5a, video). We also ran an ablation of MESH GRAPH NETS without relative encoding in
edges, for which absolute positional values are used as node features. This version performed much
worse than our main model, yielding visual artifacts in the rollouts, and a rollout RMSE of 26.5 in
AIRFOIL . This is consistent with our hypothesis that the GCN performs worse due to the lack of
8
```

Source meshgraphnets; PDF page 9; ID meshgraphnets:d7a7ea90fd9ac1cc

```text
history (h=1 to estimate ˙x in cloth experiments, h=0 otherwise), with any extra history leading to
overﬁtting. This differs from GNS [37], which usedh∈ 2...5 for best performance.
6 C ONCLUSION
MESH GRAPH NETS are a general-purpose mesh-based method which can accurately and efﬁciently
model a wide range of physical systems, generalizes well, and can be scaled up at inference time.
Our method may allow more efﬁcient simulations than traditional simulators, and because it is dif-
ferentiable, it may be useful for design optimization or optimal control tasks. Variants tailored to
speciﬁc physical domains, with physics-based auxiliary loss terms, or energy-conserving integra-
tion schemes have the potential to increase the performance further. Finally, learning predictions on
meshes opens the door for further work on resolution-adaptivity. For example, instead of learning
adaptive meshing from ground truth data, we could learn a discretization which directly optimizes
for prediction accuracy, or even performance on a downstream task. This work represents an impor-
tant step forward in learnable simulation, and offers key advantages for modeling complex systems
in science and engineering.
ACKNOWLEDGMENTS
We would like to thank Danilo Rezende, Jonathan Godwin, Charlie Nash, Oriol Vinyals, Matt Hoff-
man, Kimberly Stachenfeld, Jessica Hamrick, Piotr Trochim, Emre Karagozler and our reviewers
for valuable discussions, implementation help and feedback on the work and manuscript.
REFERENCES
[1] MS Albergo, G Kanwar, and PE Shanahan. Flow-based generative models for markov chain
monte carlo in lattice ﬁeld theory. Physical Review D, 100(3):034515, 2019.
[2] Ferran Alet, Adarsh Keshav Jeewajee, Maria Bauza Villalonga, Alberto Rodriguez, Tomas
Lozano-Perez, and Leslie Kaelbling. Graph element networks: adaptive, structured computa-
tion and memory. In International Conference on Machine Learning, pp. 212–222, 2019.
```

Source meshgraphnets; PDF page 4; ID meshgraphnets:2676ec0cc313a715

```text
Published as a conference paper at ICLR 2021
(a)
world space x mesh space u regular mesh adaptive mesh
xi xj ui uj
(b)
Figure 3: Simulation of a cloth interacting with a sphere. (a) In red, we highlight two nodes which
are close in world-space but far in mesh-space, between which a world edge may be created. (b)
With the same number of nodes, adaptive remeshing enables signiﬁcantly more accurate simulations
than a regular mesh with the same number of nodes.
which are non-local in mesh-space. 1 World-space edges are created by spatial proximity: that is,
given a ﬁxed-radius rW on the order of the smallest mesh edge lengths, we add a world edge be-
tween nodesi andj if|xi− xj| < rW , excluding node pairs already connected in the mesh. This
encourages using world edges to pass information between nodes that are spatially close, but distant
in mesh space (Figure 3a).
Next, we encode features into graph nodes and edges. To achieve spatial equivariance, positional
features are provided as relative edge features. We encode the relative displacement vector in mesh
space uij = ui−uj and its norm|uij| into the mesh edgeseM
ij ∈EM . Then, we encode the relative
world-space displacement vector xij and its norm|xij| into both mesh edges eM
ij ∈EM and world
edges eW
ij ∈EW . All remaining dynamical features qi, as well as a one-hot vector indicating node
type, are provided as node features in vi.
Finally, the concatenated features above are encoded into a latent vector of size 128 at each node
and edge, using the encoder MLPs ϵM,ϵ W,ϵ V for mesh edges eM
ij , world edges eW
ij , and nodes vi
respectively. See sections 4 and A.1 for more details on input encoding.
Processor The processor consists ofL identical message passing blocks, which generalize Graph-
Net blocks [36] to multiple edge sets. Each block contains a separate set of network parameters, and
```

## case_002

A lab has unstructured-mesh dynamics, very limited oracle labels, and a known PDE. Contrast what would be gained from the active-learning PIGNN approach versus the finite-difference PIGNN approach, and identify which addresses labeling budget directly.

Answer:

The active-learning approach would use the known PDE as an unsupervised physics loss and query a FEM oracle for additional labels; its selector uses a physics-loss-based query strategy. [SOURCE pignn_al:246f78be05b51850:pdfpage2] [SOURCE pignn_al:a6ee0897a622012d:pdfpage2] It therefore addresses the limited-label problem directly, although the passages do not quantify label savings. [SOURCE pignn_al:246f78be05b51850:pdfpage2]

For unstructured meshes, the passages support using GNNs to handle irregular mesh topology, while noting that spatial gradients are harder to compute there. [SOURCE pignn_al:a6ee0897a622012d:pdfpage2] They do **not** describe a finite-difference PIGNN approach or its benefits, so that part of the contrast is unsupported.

Retrieved evidence:

Source pignn_al; PDF page 2; ID pignn_al:a6ee0897a622012d

```text
to compute spatial gradients [ 8]. In contrast, unstructured meshes provide the flexibility to handle
complex geometries and allow for adaptivity in regions requiring higher resolution. Graph Neural
Networks (GNNs) are ideal for solving PDEs on unstructured meshes because they adeptly handle
the complex, irregular topologies of these meshes by learning node relationships directly. However,
the computation of spatial gradients in unstructured meshes is more complex due to the irregular
neighborhoods of their triangular cells. The design of the mesh significantly affects the distribution
Figure 1: An active learning loop for training Physics-Informed Neural Networks (PINNs) utilizing a physics loss-
based query strategy, with FEM simulations as oracle. Highlighting the differences between the two scenarios:
Scenario U operates without ground-truth values and hence unsupervised in the initial training of the model,
contrasting to Scenario S, which follows a traditional supervised active learning approach.
Jens Decke et al. CEUR Workshop Proceedings 68–76
69
```

Source pignn_al; PDF page 2; ID pignn_al:246f78be05b51850

```text
approach to solving complex PDEs. In Fig. 1 an active learning (AL) cycle with a PINN as Model is
depicted. The queries from the Selector are directed towards an Oracle which is in our case a FEM
simulation. The AL cycle uses Eq. (1) where 𝐿𝑑𝑎𝑡𝑎 measures the mean squared error between a predicted
𝑢 and a true 𝑢𝑡𝑟𝑢𝑒 solution variable (for instance, the prediction of the electric potential), and is therefore
trained in a supervised manner. While the physics loss Eq. (3) 𝐿𝑝𝑑𝑒 corresponds to the residual 𝑅(𝑃 𝐷𝐸)
and ensures adherence to the PDE. This loss term operates solely unsupervised on the predicted solution
variable 𝑢. This integration allows PINNs to handle sparse data effectively, making them particularly
useful in real-world applications where data is limited [ 6].
We use this AL cycle to train the PINN starting from two different initial states. In Scenario U the
model is initially trained completely unsupervised, using the physics-informed loss (3) only, and then
data is provided by the oracle to continue the following iterations using 𝐿𝑡𝑜𝑡𝑎𝑙 on the additional data
to support the unsupervised training. In Scenario S, we use ground-truth data for supervised training
right from the start and therefore use 𝐿𝑡𝑜𝑡𝑎𝑙 as a loss function.
The choice of mesh plays a crucial role in the implementation of PINNs, as it defines the discretization
of the problem domain. Structured meshes, with their equidistantly distributed cells, offer computational
efficiency and simplicity by enabling straightforward application of automatic differentiation algorithm
to compute spatial gradients [ 8]. In contrast, unstructured meshes provide the flexibility to handle
complex geometries and allow for adaptivity in regions requiring higher resolution. Graph Neural
Networks (GNNs) are ideal for solving PDEs on unstructured meshes because they adeptly handle
```

Source pignn_al; PDF page 3; ID pignn_al:18061b709ef1aa79

```text
graph-based learning [ 2]. However, these methods lack information about the underlying physics of
the problems at hand.
Initial studies have demonstrated that combining GNNs and PINNs yields excellent results in various
scientific and engineering applications. GNNs excel at processing data represented as graphs, which
is particularly useful for handling complex relationships in unstructured meshes [ 9, 10]. To leverage
PINNs on unstructured meshes there is an existing package [ 11] which was initially developed for
TensorFlow. In that way, the capabilities of GNNs can be effectively utilized to design PINNs with the
ability to solve equations containing field gradients.
AL and PINNs: AL for regression tasks is highly effective in reducing the computational load
associated with simulating PDEs. By strategically selecting the most informative samples for extensive
simulation, AL can significantly enhance efficiency [ 12, 13]. However, for specific applications like
design optimization, where the goal is to systematically identify the optimal design parameters that
satisfy specified performance criteria, it is essential to customize the query strategies. This customization
ensures that iterative algorithms effectively find the best design with minimal PDE evaluations, aligning
the AL process with the optimization objectives and constraints of the physical system described by
PDEs [14].
The idea of combining PINNs with AL is gaining increasing attention. Recent works have taken
initial steps in this direction, employing uncertainty sampling via Monte Carlo dropout [ 15] to select
informative samples. Another study proposed an adaptive sampling strategy based on Christoffel
functions [ 16]. In contrast to these approaches, our work focuses exclusively on a score-sampling
strategy based on the physical loss.
Jens Decke et al. CEUR Workshop Proceedings 68–76
70
```

## case_003

A user applies SK-PINN near a boundary where smoothing-kernel supports are truncated and observes biased derivative estimates. Which general numerical issue is this highlighting, and why should one inspect kernel-gradient correction rather than claim a true PDE discontinuity?

Answer:

This highlights a **boundary-consistency error in numerical differentiation**: truncated supports leave too few neighboring points, making derivative estimates inaccurate; non-uniform point distributions can also introduce integral-to-discrete conversion errors. [SOURCE sk_pinn:e9ae2a3af1be5d58:pdfpage13] Kernel-gradient correction is worth inspecting because the passage proposes it to address these errors. [SOURCE sk_pinn:e9ae2a3af1be5d58:pdfpage13] The passages do **not** support a claim that the PDE solution has a true discontinuity.

Retrieved evidence:

Source sk_pinn; PDF page 13; ID sk_pinn:e9ae2a3af1be5d58

```text
encounter a lack of neighboring points (as depicted in Fig. 2), leading to  inaccuracies in 
derivative calculations. Additionally, the non-uniform distribution of points within the support 
domain can introduce errors from the integral-to-discrete conversion. To address these issues, 
several correction formulas are derived based on Taylor series expansions, and a regenerative 
kernel gradient correction technique is proposed.
```

Source sk_pinn; PDF page 4; ID sk_pinn:5356a4de4961245e

```text
4 
 
and others necessitate additional collocation points beyond the boundary. Developing a robust 
and efficient differentiation method that resolves these challenges remains a critical pursuit. 
The smoothing kernel is a crucial concept in smoothed particle hydrodynamics (SPH) [46] 
for charactering the interaction relationship of different particles. This kernel function can be 
regarded as a substitute for the Dirac function, facilitating “smooth” spatial interactions.  If 
regarding the collocation points of PINNs as the SPH particles, the derivative of PINNs can be 
replaced by an approximate derivative derived from the kernel differentiation formulas. These 
formulas are suitable for applications in domains with irregular geometries. Techniques derived 
by recovering particle consistency can approximate derivatives of any order without requiring 
virtual particles beyond the domain. 
This paper introduces SK-PINN, a novel approach using a smoothing kernel function for 
derivative computation in place of AD in PINNs. SK-PINN utilizes a multi-layer perceptron 
(MLP) network layer with random Fourier feature embedding [47] for feature extraction from 
input data . It computes derivatives of collocation point s through the smooth ing kernel 
differentiation method. To address gradient imbalance among loss components during 
backpropagation, we employ an adaptive learning rate annealing algorithm proposed by Wang 
et al.  [32] Additionally, we derive correction formulas for smooth ing kernel derivatives of 
various orders and introduce an RKGM formula for simultaneous computation of derivativ es 
of all orders. Compared to AD-PINN, SK-PINN demonstrates higher efficiency. We evaluate 
SK-PINN's performance by comparing it with AD-PINN and mAD-PINN (which only differs 
from SK-PINN in the derivatives) on inhomogeneous Poisson’s equations. By using the neural 
tangent kernel theory  [33, 48], we demonstrate that SK -PINN and AD-PINN have the same 
error convergence rate, but SK-PINN is more efficient. As the number of collocation points 
increases, the training cost ratio between AD-PINN and SK -PINN increases. Finally, we
```

Source sk_pinn; PDF page 19; ID sk_pinn:994380c51506d271

```text
19 
 
the derivative errors using the SPH, CSPH, KGC, FPM, and various orders of the RKGM 
formulas, respectively. The maximum absolute errors are summarized in Table 1.  
Notably, the SPH, CSPH, KGC, and FPM formulas require multiple steps to obtain 
second-order derivatives, whereas the RKGM formula can compute 
𝜕2𝑢
𝜕𝑥𝜕𝑦 directly in one step. 
Fig. 3b shows that the boundary derivatives obtained by the SPH formulation are significantly 
inaccurate. the CSPH, KGC and FPM formulations perform slightly better but still have errors 
at the boundary. 
In real-time particle position update scenarios, the CSPH, KGC, and FPM formulas have 
an advantage due to their non-modification of the smoothing kernel function. However, second-
order or higher-order RKGM formulas can lead to more accurate results in the SK-PINN. 
The RKGM formula was chosen as the method for calculating the derivatives of SK-PINN, 
given its ability to achieve arbitrary order accuracy and to compute different order derivatives 
in a single step. In general, it is used the second-order accuracy of the RKGM formula. 
 
4. SK-PINN 
This section outlines the solution procedure of SK-PINN for solving a general steady-state 
PDE, as illustrated in Algorithm 1. Time-dependent PDEs require careful consideration of 
causality [56, 61, 68]. The derivative formulas derived in Section 3 focus on spatial derivatives, 
so time-dependent terms are excluded in this paper.
```

## case_004

In a Raissi-style inverse PINN, a network minimizes the governing PDE residual but observational data are too sparse to distinguish two possible coefficients. Can a very small physics residual by itself prove that the recovered coefficient is unique?

Answer:

Insufficient retrieved evidence to answer this question.

Retrieved evidence:

No final evidence retained; inspect the source PDF before deciding whether abstention was necessary.

## case_005

A user applies SK-PINN near a boundary where smoothing-kernel supports are truncated and observes biased derivative estimates. Which general numerical issue is this highlighting, and why should one inspect kernel-gradient correction rather than claim a true PDE discontinuity?

Answer:

This highlights a **boundary-consistency error in the numerical derivative approximation**: a truncated kernel support can bias smoothing-kernel gradients near the boundary. The paper reports that uncorrected SPH boundary derivatives are “significantly inaccurate,” while correction formulations improve them, though some boundary error remains. [SOURCE sk_pinn:994380c51506d271:pdfpage19]

Inspecting kernel-gradient correction is therefore more warranted than declaring a true PDE discontinuity. The observed bias may come from how the derivative is computed at the boundary; the paper specifically describes consistency-recovery techniques that approximate derivatives without requiring points beyond the domain. [SOURCE sk_pinn:5356a4de4961245e:pdfpage4]

Retrieved evidence:

Source sk_pinn; PDF page 4; ID sk_pinn:5356a4de4961245e

```text
4 
 
and others necessitate additional collocation points beyond the boundary. Developing a robust 
and efficient differentiation method that resolves these challenges remains a critical pursuit. 
The smoothing kernel is a crucial concept in smoothed particle hydrodynamics (SPH) [46] 
for charactering the interaction relationship of different particles. This kernel function can be 
regarded as a substitute for the Dirac function, facilitating “smooth” spatial interactions.  If 
regarding the collocation points of PINNs as the SPH particles, the derivative of PINNs can be 
replaced by an approximate derivative derived from the kernel differentiation formulas. These 
formulas are suitable for applications in domains with irregular geometries. Techniques derived 
by recovering particle consistency can approximate derivatives of any order without requiring 
virtual particles beyond the domain. 
This paper introduces SK-PINN, a novel approach using a smoothing kernel function for 
derivative computation in place of AD in PINNs. SK-PINN utilizes a multi-layer perceptron 
(MLP) network layer with random Fourier feature embedding [47] for feature extraction from 
input data . It computes derivatives of collocation point s through the smooth ing kernel 
differentiation method. To address gradient imbalance among loss components during 
backpropagation, we employ an adaptive learning rate annealing algorithm proposed by Wang 
et al.  [32] Additionally, we derive correction formulas for smooth ing kernel derivatives of 
various orders and introduce an RKGM formula for simultaneous computation of derivativ es 
of all orders. Compared to AD-PINN, SK-PINN demonstrates higher efficiency. We evaluate 
SK-PINN's performance by comparing it with AD-PINN and mAD-PINN (which only differs 
from SK-PINN in the derivatives) on inhomogeneous Poisson’s equations. By using the neural 
tangent kernel theory  [33, 48], we demonstrate that SK -PINN and AD-PINN have the same 
error convergence rate, but SK-PINN is more efficient. As the number of collocation points 
increases, the training cost ratio between AD-PINN and SK -PINN increases. Finally, we
```

Source sk_pinn; PDF page 37; ID sk_pinn:29df0dd333752515

```text
37 
 
 
 
Fig. 19. Comparison of SK-PINN predicted material parameters and true material distribution 
 
6. Conclusions 
This paper presents the smoothing kernel-based physics-informed neural network (SK -
PINN) and its application in computational mechanics. The combination of smoothing kernel 
functions and traditional physics -informed neural networks eliminates the computational 
bottleneck of automatic differentiation in conventional PINNs. Some main ideas and prominent 
features of the proposed approach are shown as follows: 
• SK-PINN retains the advantages of meshless particle methods, allowing irregularly 
distributed collocation points. The strict mathematical convergence of derivative 
computation formulas allow s to choose the order of derivative approximation freely 
according to problems. 
• SK-PINN is efficient in large-scale collocation point problems, despite derivative 
approximation errors. Thus, a free combination of SK and AD derivatives accelerate s
```

Source sk_pinn; PDF page 19; ID sk_pinn:994380c51506d271

```text
19 
 
the derivative errors using the SPH, CSPH, KGC, FPM, and various orders of the RKGM 
formulas, respectively. The maximum absolute errors are summarized in Table 1.  
Notably, the SPH, CSPH, KGC, and FPM formulas require multiple steps to obtain 
second-order derivatives, whereas the RKGM formula can compute 
𝜕2𝑢
𝜕𝑥𝜕𝑦 directly in one step. 
Fig. 3b shows that the boundary derivatives obtained by the SPH formulation are significantly 
inaccurate. the CSPH, KGC and FPM formulations perform slightly better but still have errors 
at the boundary. 
In real-time particle position update scenarios, the CSPH, KGC, and FPM formulas have 
an advantage due to their non-modification of the smoothing kernel function. However, second-
order or higher-order RKGM formulas can lead to more accurate results in the SK-PINN. 
The RKGM formula was chosen as the method for calculating the derivatives of SK-PINN, 
given its ability to achieve arbitrary order accuracy and to compute different order derivatives 
in a single step. In general, it is used the second-order accuracy of the RKGM formula. 
 
4. SK-PINN 
This section outlines the solution procedure of SK-PINN for solving a general steady-state 
PDE, as illustrated in Algorithm 1. Time-dependent PDEs require careful consideration of 
causality [56, 61, 68]. The derivative formulas derived in Section 3 focus on spatial derivatives, 
so time-dependent terms are excluded in this paper.
```

Source sk_pinn; PDF page 1; ID sk_pinn:99adadee0e9795d6

```text
1 
 
SK-PINN: Accelerated physics-informed deep learning by smoothing kernel gradients 
Cunliang Pan1, Chengxuan Li1, Yu Liu1, Yonggang Zheng1,2, Hongfei Ye1,* 
1 State Key Laboratory of Structural Analysis, Optimization and CAE Software for Industrial Equipment, Department of 
Engineering Mechanics, School of Mechanics and Aerospace Engineering, Dalian University of Technology, Dalian 116024, 
PR China 
2 DUT-BSU Joint Institute, Dalian University of Technology, Dalian 116024, P. R. China 
 
Abstract 
The a utomatic differentiation (AD) in the v anilla physics-informed neural networks 
(PINNs) is the computational bottleneck for the high -efficiency analysis. T he concept of 
derivative discretization in smoothed particle hydrodynamics (SPH) can provide an accelerated 
training method for PINNs. In this paper, smoothing kernel physics-informed neural networks 
(SK-PINNs) are established, which solve differential equations using smoothing kernel 
discretization. It is a robust framework capable of solving problems in the computational 
mechanics of complex domains. When the number of collocation points gradually increases, 
the training speed of SK -PINNs significantly surpasses that of vanilla PINNs.  In cases 
involving large collocation point sets or higher -order problems, SK-PINN training can be up 
to tens of times faster than vanilla PINN. Additionally, analysis using neural tangent kernel 
(NTK) theory shows that the convergence rates of SK -PINNs are consistent wi th those of 
vanilla PINNs.  The superior performance of SK -PINNs is demonstrated through various 
examples, including regular and complex domains, as well as forward and inverse problems in 
fluid dynamics and solid mechanics. 
Keywords: Automatic differentiation; Physics-informed neural networks; Smoothed particle 
hydrodynamics; Neural tangent kernel theory 
 
* Corresponding author, email: yehf@dlut.edu.cn
```

## case_006

A lab has unstructured-mesh dynamics, very limited oracle labels, and a known PDE. Contrast what would be gained from the active-learning PIGNN approach versus the finite-difference PIGNN approach, and identify which addresses labeling budget directly.

Answer:

The active-learning PIGNN uses the known PDE to score predictions by their physical residual **without ground-truth labels**, then sends the highest-residual samples to an oracle for target values. That directly targets a limited labeling budget. [SOURCE pignn_al:02c67a97881e76c2:pdfpage5] [SOURCE pignn_al:17ebc699f0155d74:pdfpage5]

The mesh-gradient approach instead estimates field gradients on unstructured triangles so the model can calculate the Laplacian and its physics-informed loss. That helps enforce the PDE on the mesh, but the cited passages do not describe it as selecting which samples to label. [SOURCE pignn_al:02c67a97881e76c2:pdfpage5] [SOURCE pignn_al:ee6c9aedb3f0c73a:pdfpage3]

**For scarce oracle labels, active learning is the part that addresses the labeling budget directly.** The paper’s current validation is for Poisson’s equation on a circular triangular-mesh domain; more complex dynamics are proposed as future work. [SOURCE pignn_al:393d6e56c3677a58:pdfpage7]

Retrieved evidence:

Source pignn_al; PDF page 7; ID pignn_al:393d6e56c3677a58

```text
future work, we aim to apply our methodology and model to real-world problems and more complex
datasets from the field of fluid dynamics [ 20] and electrodynamics [ 4]. Further, we plan to investigate
other acquisition sizes, total budgets, and the initial selection of samples as well as optimization of
hyperparameters which is in general not trivial in deep AL.
Currently, our PIGNN is validated on a circular problem domain solving the Poisson equation on an
unstructured triangular mesh. In the future, we plan to employ this model for more complex geometries
and physical problems. For the above-mentioned datasets, we intend to solve the Maxwell equations on
an unstructured mesh for modeling an electric motor and address turbulent flow in a U-bend applying
the Navier-Stokes equations on a graded mesh. Another work compares methods from the fields of
computer vision and graph learning on these two datasets [ 2]. We aim to extend this comparison to
include PINNs. These advancements will help validate the robustness and versatility of our PIGNN
in solving a wider range of complex real-world problems. Furthermore, we want to contribute with
the help of AL to face the problems of data scarcity in the realm of solving computationally expensive
PDEs.
Jens Decke et al. CEUR Workshop Proceedings 68–76
74
```

Source pignn_al; PDF page 3; ID pignn_al:ee6c9aedb3f0c73a

```text
of data points, the precision of differential operator evaluations, and the enforcement of boundary
conditions. For this reason, we combine a GNN with a physics-informed loss function to develop a
Physics-Informed Graph Neural Network PIGNN. For that, we have to adapt an existing TensorFlow
library to enable the computation of field gradients on unstructured meshes in our PyTorch model.
In summary, PINNs represent a sophisticated method for solving PDEs by integrating neural networks
with physical laws. Enhancing these networks through AL by physical loss residuals, rather than explicit
uncertainty quantification, allows for a more straightforward yet effective refinement process. Strategic
mesh design further augments the model, making PIGNNs a versatile tool for a wide range of applications
in science and engineering.
Contributions
1. We adapt an existing TensorFlow implementation to calculate field gradients on two-
dimensional triangle meshes for our PyTorch model. We use this implementation to build a
physical loss function representing the Poisson equation with Dirichlet boundary conditions
on an unstructured mesh.
2. We propose a simple yet effective query strategy utilizing the physical loss function.
3. We develop and evaluate two distinct PINN-based active learning scenarios, initially unsu-
pervised and initially supervised, comparing our query strategy with random sampling.
The remainder of this article is structured as follows: in Section 2 we summarize the related work
before we introduce our methodology in Section 3. Our preliminary results are presented in Section 4.
The article concludes with a summary of our findings and an outlook for future work in Section 5.
2. Related Work
In this section, we propose related work to the topics of GNNs and PINNs as well as AL and PINNs.
GNNs and PINNs: Solving mesh-based PDEs with neural networks is an increasingly progressive
topic of research. Typical data-driven solution methods come from the fields of computer vision and
graph-based learning [ 2]. However, these methods lack information about the underlying physics of
the problems at hand.
Initial studies have demonstrated that combining GNNs and PINNs yields excellent results in various
scientific and engineering applications. GNNs excel at processing data represented as graphs, which
```

Source pignn_al; PDF page 5; ID pignn_al:17ebc699f0155d74

```text
a subset of 𝑆 containing the 𝑛 samples with the highest 𝐿𝑝𝑑𝑒 values. The subset 𝑇 is forwarded to the
Oracle for target value acquisition.
𝑇 = {𝑥 ∈ 𝑆 ∣ 𝐿 𝑝𝑑𝑒 (𝑥) ∈ Top𝑛(𝐿𝑝𝑑𝑒 )} (6)
In contrast to uncertainty sampling in AL, this strategy works by evaluating the physical residuals,
which quantify how well the predicted solution variable 𝑢 adheres to the governing physical laws; thus,
no additional uncertainty estimation method is required. By identifying samples where the model’s
predictions are less reliable, we can target specific areas for model improvement. The advantage of this
approach is that we can quantify the physical loss in an unsupervised manner, thereby eliminating the
need for costly epistemic uncertainty quantification methods [ 18].
This unsupervised quantification of physical loss simplifies the AL process, allowing the model to
autonomously identify and focus on regions with high residuals. These high-residual areas indicate
where the model’s predictions are most inaccurate, guiding the addition of new data points or retraining
efforts to these critical areas. This method not only streamlines the training process but also ensures
robust model enhancement by continuously refining the model based on its internal assessments of
physical law adherence. This approach is particularly valuable in scenarios where obtaining ground-
truth data is expensive or impractical, as it maximizes the use of available information to improve model
performance and reliability.
Oracle: Focusing on samples with high physical residuals, the Oracle generates additional data in
these regions, thereby improving the model’s performance. The Model uses its internal physics-based
evaluations to guide its learning process, leveraging both the supervised and unsupervised capabilities
of the PIGNN to ensure its predictions remain physically consistent. The Selector identifies high-residual
samples and the Oracle provides the corresponding true values, which are then included in the training
of the Model for fine-tuning. This active interaction between the Oracle and the Model allows for
```

Source pignn_al; PDF page 5; ID pignn_al:02c67a97881e76c2

```text
𝑘-hop convolutional operator aggregates information of vertices that are in a radius of 𝑘-hops from
the central vertex in contrast to the more popular 1-hop graph convolutional layers, which only take
into account directly connected nodes. Using a 𝑘-factor of six allows our model to recognize bigger
structures and helps to minimize the prediction error. To enhance the model’s capability in dealing with
complex mesh geometries, we integrate it with the MeshGradientPy package [ 11], which computes
field gradient estimates on every cell based on linear interpolation and then uses an averaging method
to obtain gradient values on vertices. This integration is crucial for accurately resolving the Laplacian,
as specified in Eq. (5). By doing so, we can effectively calculate the unsupervised physical loss 𝐿𝑃 𝐷𝐸,
ensuring that the model adheres to the underlying physical laws governing the problem domain. Since
the package is developed for Tensorflow, we adapted the implementation for integration with PyTorch.
Query Strategy: During inference, we can compute the physics residuals 𝑅(𝑃 𝐷𝐸) without needing
ground-truth values. These residuals are derived from the physical loss 𝐿𝑃 𝐷𝐸, highlighting samples of
the PIGNN’s predictions that deviate from expected physical behavior. To improve the performance of
our PIGNNs, we employ an innovative strategy that leverages the physical loss 𝐿𝑃 𝐷𝐸 during inference
to guide AL and retraining.
In Eq. (6) our query strategy is depicted. Let 𝑆 be the set of all samples 𝑥 that are inferred, and 𝑇 be
a subset of 𝑆 containing the 𝑛 samples with the highest 𝐿𝑝𝑑𝑒 values. The subset 𝑇 is forwarded to the
Oracle for target value acquisition.
```

## case_007

A team using the PINN-GNN PUE model sees that the data-fit loss improves rapidly while the thermal-physics loss barely falls. Explain what the NTK-PINN convergence analysis suggests as a diagnostic hypothesis, and which conclusion cannot be made without analyzing the PUE model itself.

Answer:

The PUE model trains with separate data-fit and thermal-physics losses, weighted by \(\lambda_2\), so the differing rates are a reason to inspect how those terms are balanced. The reported sensitivity analysis shows that the loss weights affect performance. [SOURCE pinn_gnn_pue:600fdce6b78e2ede:pdfpage7] [SOURCE pinn_gnn_pue:2579c5443a49e9ee:pdfpage16]

The supplied context contains **no NTK-PINN convergence analysis**, so it does not support a specific NTK diagnostic hypothesis. Nor can the observed loss curves alone establish that an NTK convergence mechanism causes the thermal loss to lag in this PUE model; that would require analysis of the model itself.

Retrieved evidence:

Source pinn_gnn_pue; PDF page 7; ID pinn_gnn_pue:600fdce6b78e2ede

```text
Mathematics 2026, 14, 2884 6 of 17
where η is the energy-heat conversion efﬁciency coefﬁcient, and I(·) is an indicator function
that maps each IT device to its nearest temperature sensor. For locations without direct IT
devices, Q(t)
k = 0.
This joint optimization framework enables the model to learn feature representations
that are simultaneously empirically accurate, physically consistent, and thermodynamically
plausible, thereby improving both prediction accuracy and generalization capability .
3. Problem and Algorithm Formulation
In this section, two prediction schemes are designed and compared to verify the
effectiveness and adaptability of the proposed PINN-GNN hybrid architecture. The ﬁrst
scheme adopts a physically decomposed mapping strategy , which explicitly predicts device-
level energy consumption before computing the PUE value through a ﬁxed physical
aggregation formula. The second scheme employs an end-to-end uniﬁed mapping strategy ,
which shares the same power prediction module but replaces the ﬁxed aggregation formula
with a learnable module that maps the power vector directly to PUE. By comparing the
two schemes, the optimal PUE prediction approach can be determined.
3.1. Loss Function with Physics-Informed Constraints
The training objective of the proposed PINN-GNN hybrid algorithm is to minimize a
composite loss function that balances data ﬁdelity with physical consistency . The total loss
is deﬁned as:
Ltotal =Ldata + λ1Lenergy + λ2Lthermal (8)
whereLdata is the data-driven loss,Lenergy is the energy balance constraint loss, Lthermal
is the thermal evolution constraint loss, and λ1, λ2 are positive hyperparameters with
real values that balance the contributions of the two physical constraints relative to the
data-driven loss.
The data-driven loss quantiﬁes the discrepancy between the predicted and ground-
truth PUE values. Given a batch of B samples, the MSE loss is employed:
Ldata = 1
B
B
∑
j=1
(
ε j− ˆε j
) 2 (9)
```

Source pinn_gnn_pue; PDF page 16; ID pinn_gnn_pue:2579c5443a49e9ee

```text
of λ1 = 0.1 and λ2 = 1.0, selected via grid search on the validation set, are within the stable
region and yield near-optimal performance.
T able 6.Sensitivity analysis of loss weights (PDPG, MSE ×10−3).
λ 1 MSE λ 2 MSE
0.01 1.24 0.1 1.42
0.05 0.92 0.5 0.96
0.10 0.81 1.0 0.81
0.50 0.88 2.0 0.85
1.00 1.15 5.0 1.38
From the above results, three main observations can be drawn. First, PDPG consis-
tently outperforms UEPG, suggesting that when the underlying physical relationship is
already well-deﬁned by a deterministic formula, embedding this knowledge as a ﬁxed ag-
gregation mechanism is more effective than learning it from data. Second, the performance
gap between the full model and the variants without physics constraints indicates that the
proposed PINN-GNN framework beneﬁts from the synergy between spatial dependency
modeling and physical consistency enforcement, rather than from either component alone.
Third, the model’s competitive performance under cross-site and cross-time settings con-
ﬁrms that the physics-informed constraints help capture transferable physical principles
instead of memorizing environment-speciﬁc patterns. These ﬁndings collectively demon-
strate the effectiveness and validity of the proposed PINN-GNN framework, suggesting
that incorporating domain knowledge into neural network design offers a practical pathway
toward accurate, physically consistent, and generalizable energy efﬁciency prediction.
5. Conclusions
In this paper, we address energy efﬁciency prediction as a fundamental computational
method for network optimization. The predicted PUE is intended to serve as input to
downstream decision-making modules. To overcome the limitations of existing approaches
https://doi.org/10.3390/math14162884
```

Source pinn_gnn_pue; PDF page 3; ID pinn_gnn_pue:115022f17cceee11

```text
complex chiller systems.
Despite the progress made by existing studies, two critical gaps remain in the cur-
rent landscape of energy efﬁciency prediction. First, purely data-driven methods treat
each device independently and fail to capture the spatial dependencies among heteroge-
neous devices, such as thermal coupling between heat sources and cooling units. Second,
existing hybrid approaches that incorporate physical constraints do not simultaneously
leverage the graph structure of device relationships. These limitations are particularly
pronounced in complex systems like data centers, but the underlying problem is general:
any multi-device system with spatial coupling and physical operating constraints would
beneﬁt from a prediction framework that jointly models device interactions and enforces
physical consistency .
To overcome these shortcomings, this paper proposes a high-precision PUE predic-
tion method based on a Physics-Informed Graph Neural Network (PINN-GNN) hybrid
architecture. The overarching goal of this work is to develop a PUE prediction method that
jointly models device-level spatial dependencies and enforces physical consistency , thereby
improving both prediction accuracy and generalization capability . To this end, the main
contributions are summarized as follows:
• A hybrid PINN-GNN framework is proposed for energy efﬁciency prediction, which
jointly leverages graph-based spatial modeling and physics-informed regularization.
A graph neural network-based prediction model is constructed to achieve nonlinear
mapping from non-energy monitoring features to device-level energy consumption
indicators. The framework integrates a Graph Attention Network encoder to capture
device-level spatial dependencies.
• Two complementary algorithmic variants are developed within this framework. The
Physically Decomposed PINN-GNN (PDPG) computes the ﬁnal prediction through a
ﬁxed physical aggregation formula, offering explicit interpretability at the device level.
The Uniﬁed End-to-End PINN-GNN (UEPG) replaces the ﬁxed aggregation with a
https://doi.org/10.3390/math14162884
```

Source pinn_gnn_pue; PDF page 15; ID pinn_gnn_pue:b2eae8e271ac3d27

```text
1.3
1.35
1.4
1.45
1.5
1.55
1.6
1.65PUE
(b) UEPG Ablation Study
Actual PUE
UEPG (Full)
UEPG (w/o Energy)
UEPG (w/o Thermal)
UEPG (w/o PINN)
Figure 5. Ablation analysis of the proposed PDPG and UEPG methods.
Removing the energy balance constraint or the thermal evolution constraint individ-
ually degrades prediction accuracy , with the thermal constraint showing a larger impact.
Removing both constraints yields a substantially larger performance drop, conﬁrming that
the physics-informed regularization contributes signiﬁcantly beyond the GNN architecture
alone. Replacing GAT with GCN leads to a clear increase in MSE, demonstrating the advan-
tage of the attention mechanism in capturing spatial dependencies. When the physics-based
adjacency matrix is replaced with a random graph structure, the MSE increases to a level
comparable to removing the PINN constraints, indicating that the graph construction based
on physical adjacency and thermal coupling is essential. The MLP baseline results in the
largest error among all variants, conﬁrming the necessity of graph-based spatial modeling.
The ablation results further explain the performance gains observed in Section 4.2.
Removing either the energy proportionality constraint or the thermal evolution constraint
leads to a noticeable increase in prediction error, indicating that the two physical constraints
provide complementary information. These ﬁndings conﬁrm that the superior performance
https://doi.org/10.3390/math14162884
```

## case_008

Both XPINN and the distributed flow-reconstruction PINN connect subdomain networks. Why could enforcing solution continuity at an interface still be insufficient to prevent inconsistent pressure baselines in the distributed incompressible-flow case?

Answer:

Insufficient retrieved evidence to answer this question.

Retrieved evidence:

No final evidence retained; inspect the source PDF before deciding whether abstention was necessary.

## case_009

Both XPINN and the distributed flow-reconstruction PINN connect subdomain networks. Why could enforcing solution continuity at an interface still be insufficient to prevent inconsistent pressure baselines in the distributed incompressible-flow case?

Answer:

Insufficient retrieved evidence to answer this question.

Retrieved evidence:

No final evidence retained; inspect the source PDF before deciding whether abstention was necessary.

## case_010

For inverse PDE coefficient estimation on an irregular mesh, explain how spatial derivatives enter the original continuous-time PINN formulation versus the finite-difference PIGNN, and why the choice affects the representation of geometry.

Answer:

In PINN, spatial derivatives in the PDE loss are computed by automatic differentiation. [SOURCE pignn_fd:0122248f527eb8e4:pdfpage10] PIGNN instead estimates gradients on an irregular mesh by fitting a linear system built from a first-order Taylor expansion using least squares; derivatives along coordinate axes cannot be calculated directly there as they can on a regular grid. [SOURCE pignn_fd:0122248f527eb8e4:pdfpage10] The passage says automatic differentiation is impractical for PIGNN because its iterative dependence on historical results creates memory and computational costs. [SOURCE pignn_fd:0122248f527eb8e4:pdfpage10]

Thus, the supported geometry distinction is that PIGNN’s derivative estimate must accommodate an irregular mesh rather than use regular-grid axis-aligned stencils. [SOURCE pignn_fd:0122248f527eb8e4:pdfpage10] How the **original continuous-time PINN formulation represents geometry**, and any specific implications for **inverse coefficient estimation**, are unsupported by the passage.

Retrieved evidence:

Source pignn_fd; PDF page 10; ID pignn_fd:0122248f527eb8e4

```text
10 PIGNN
show that, compared to explicit methods, implicit or semi-implicit methods provide
some stability for the outputs in admissible time steps, albeit at the expense of
increased computation cost. In this paper, we choose the implicit update rule to
calculate the time derivative.
To sum up, due to its simplicity and stability, we use the implicit/backward Euler
difference quotient to approximate the time-derivative, and the implicit/backward
Euler discretization of Eq. (1) is,
u(x,t + ∆t)− u(x,t )
∆t +F

u(x,t +∆t),∇xu(x,t +∆t),··· ;λ

= f(x,t +∆t). (10)
3.1.2. Gradient operator.
In PINN, spatial derivatives in the PDE loss are calculated by the automatic dif-
ferentiation technique, which utilizes the accumulated values during code execution
and the chain rule of differential calculus to compute derivatives. However, this
technique is not applicable to our framework due to computational complexity in
backpropagation. Our PIGNN proceeds in an iterative manner, and the gradient
of the solution function at each node depends on historical results up to the initial
time, which leads to memory resource pressure and computational complexity. On a
regular grid, the gradient of solution u at node xi is a vector whose components are
the derivatives of u at xi along the axes. Each partial derivative can be computed
by stencils of backward/forward/central finite difference. However, on an irregular
mesh, it is infeasible to directly calculate the derivative along the axis. On the basis
of least square method, we propose a simple gradient estimation method. Using the
first-order Taylor expansion, we can construct a linear system. An estimation of
the gradient is then obtained by learning the best fitting solution (least squares
solution) of the linear system.
Let xi = (x1
i,··· , xd
```

## case_011

A lab has unstructured-mesh dynamics, very limited oracle labels, and a known PDE. Contrast what would be gained from the active-learning PIGNN approach versus the finite-difference PIGNN approach, and identify which addresses labeling budget directly.

Answer:

The active-learning PIGNN uses a physics-informed loss on an unstructured mesh to select samples with the highest PDE residuals for oracle labeling, without needing ground-truth values to score candidates or a separate uncertainty estimator. That directly addresses a limited labeling budget. [SOURCE pignn_al:ee6c9aedb3f0c73a:pdfpage3] [SOURCE pignn_al:02c67a97881e76c2:pdfpage5] [SOURCE pignn_al:17ebc699f0155d74:pdfpage5]

The requested contrast with a **finite-difference PIGNN** is unsupported: the passages do not describe that approach or its benefits. They also report validation only for a Poisson problem on a circular, unstructured triangular mesh; applying the model to more complex physical problems is presented as future work, not an established gain for the lab’s dynamics. [SOURCE pignn_al:393d6e56c3677a58:pdfpage7]

Retrieved evidence:

Source pignn_al; PDF page 7; ID pignn_al:393d6e56c3677a58

```text
future work, we aim to apply our methodology and model to real-world problems and more complex
datasets from the field of fluid dynamics [ 20] and electrodynamics [ 4]. Further, we plan to investigate
other acquisition sizes, total budgets, and the initial selection of samples as well as optimization of
hyperparameters which is in general not trivial in deep AL.
Currently, our PIGNN is validated on a circular problem domain solving the Poisson equation on an
unstructured triangular mesh. In the future, we plan to employ this model for more complex geometries
and physical problems. For the above-mentioned datasets, we intend to solve the Maxwell equations on
an unstructured mesh for modeling an electric motor and address turbulent flow in a U-bend applying
the Navier-Stokes equations on a graded mesh. Another work compares methods from the fields of
computer vision and graph learning on these two datasets [ 2]. We aim to extend this comparison to
include PINNs. These advancements will help validate the robustness and versatility of our PIGNN
in solving a wider range of complex real-world problems. Furthermore, we want to contribute with
the help of AL to face the problems of data scarcity in the realm of solving computationally expensive
PDEs.
Jens Decke et al. CEUR Workshop Proceedings 68–76
74
```

Source pignn_al; PDF page 3; ID pignn_al:ee6c9aedb3f0c73a

```text
of data points, the precision of differential operator evaluations, and the enforcement of boundary
conditions. For this reason, we combine a GNN with a physics-informed loss function to develop a
Physics-Informed Graph Neural Network PIGNN. For that, we have to adapt an existing TensorFlow
library to enable the computation of field gradients on unstructured meshes in our PyTorch model.
In summary, PINNs represent a sophisticated method for solving PDEs by integrating neural networks
with physical laws. Enhancing these networks through AL by physical loss residuals, rather than explicit
uncertainty quantification, allows for a more straightforward yet effective refinement process. Strategic
mesh design further augments the model, making PIGNNs a versatile tool for a wide range of applications
in science and engineering.
Contributions
1. We adapt an existing TensorFlow implementation to calculate field gradients on two-
dimensional triangle meshes for our PyTorch model. We use this implementation to build a
physical loss function representing the Poisson equation with Dirichlet boundary conditions
on an unstructured mesh.
2. We propose a simple yet effective query strategy utilizing the physical loss function.
3. We develop and evaluate two distinct PINN-based active learning scenarios, initially unsu-
pervised and initially supervised, comparing our query strategy with random sampling.
The remainder of this article is structured as follows: in Section 2 we summarize the related work
before we introduce our methodology in Section 3. Our preliminary results are presented in Section 4.
The article concludes with a summary of our findings and an outlook for future work in Section 5.
2. Related Work
In this section, we propose related work to the topics of GNNs and PINNs as well as AL and PINNs.
GNNs and PINNs: Solving mesh-based PDEs with neural networks is an increasingly progressive
topic of research. Typical data-driven solution methods come from the fields of computer vision and
graph-based learning [ 2]. However, these methods lack information about the underlying physics of
the problems at hand.
Initial studies have demonstrated that combining GNNs and PINNs yields excellent results in various
scientific and engineering applications. GNNs excel at processing data represented as graphs, which
```

Source pignn_al; PDF page 5; ID pignn_al:17ebc699f0155d74

```text
a subset of 𝑆 containing the 𝑛 samples with the highest 𝐿𝑝𝑑𝑒 values. The subset 𝑇 is forwarded to the
Oracle for target value acquisition.
𝑇 = {𝑥 ∈ 𝑆 ∣ 𝐿 𝑝𝑑𝑒 (𝑥) ∈ Top𝑛(𝐿𝑝𝑑𝑒 )} (6)
In contrast to uncertainty sampling in AL, this strategy works by evaluating the physical residuals,
which quantify how well the predicted solution variable 𝑢 adheres to the governing physical laws; thus,
no additional uncertainty estimation method is required. By identifying samples where the model’s
predictions are less reliable, we can target specific areas for model improvement. The advantage of this
approach is that we can quantify the physical loss in an unsupervised manner, thereby eliminating the
need for costly epistemic uncertainty quantification methods [ 18].
This unsupervised quantification of physical loss simplifies the AL process, allowing the model to
autonomously identify and focus on regions with high residuals. These high-residual areas indicate
where the model’s predictions are most inaccurate, guiding the addition of new data points or retraining
efforts to these critical areas. This method not only streamlines the training process but also ensures
robust model enhancement by continuously refining the model based on its internal assessments of
physical law adherence. This approach is particularly valuable in scenarios where obtaining ground-
truth data is expensive or impractical, as it maximizes the use of available information to improve model
performance and reliability.
Oracle: Focusing on samples with high physical residuals, the Oracle generates additional data in
these regions, thereby improving the model’s performance. The Model uses its internal physics-based
evaluations to guide its learning process, leveraging both the supervised and unsupervised capabilities
of the PIGNN to ensure its predictions remain physically consistent. The Selector identifies high-residual
samples and the Oracle provides the corresponding true values, which are then included in the training
of the Model for fine-tuning. This active interaction between the Oracle and the Model allows for
```

Source pignn_al; PDF page 5; ID pignn_al:02c67a97881e76c2

```text
𝑘-hop convolutional operator aggregates information of vertices that are in a radius of 𝑘-hops from
the central vertex in contrast to the more popular 1-hop graph convolutional layers, which only take
into account directly connected nodes. Using a 𝑘-factor of six allows our model to recognize bigger
structures and helps to minimize the prediction error. To enhance the model’s capability in dealing with
complex mesh geometries, we integrate it with the MeshGradientPy package [ 11], which computes
field gradient estimates on every cell based on linear interpolation and then uses an averaging method
to obtain gradient values on vertices. This integration is crucial for accurately resolving the Laplacian,
as specified in Eq. (5). By doing so, we can effectively calculate the unsupervised physical loss 𝐿𝑃 𝐷𝐸,
ensuring that the model adheres to the underlying physical laws governing the problem domain. Since
the package is developed for Tensorflow, we adapted the implementation for integration with PyTorch.
Query Strategy: During inference, we can compute the physics residuals 𝑅(𝑃 𝐷𝐸) without needing
ground-truth values. These residuals are derived from the physical loss 𝐿𝑃 𝐷𝐸, highlighting samples of
the PIGNN’s predictions that deviate from expected physical behavior. To improve the performance of
our PIGNNs, we employ an innovative strategy that leverages the physical loss 𝐿𝑃 𝐷𝐸 during inference
to guide AL and retraining.
In Eq. (6) our query strategy is depicted. Let 𝑆 be the set of all samples 𝑥 that are inferred, and 𝑇 be
a subset of 𝑆 containing the 𝑛 samples with the highest 𝐿𝑝𝑑𝑒 values. The subset 𝑇 is forwarded to the
Oracle for target value acquisition.
```

## case_012

A lab has unstructured-mesh dynamics, very limited oracle labels, and a known PDE. Contrast what would be gained from the active-learning PIGNN approach versus the finite-difference PIGNN approach, and identify which addresses labeling budget directly.

Answer:

For this lab, the active-learning PIGNN approach offers a way to **spend scarce oracle labels selectively**: it queries a FEM simulation through an active-learning loop, uses a physics-loss-based selection strategy, and can start with physics-only, unsupervised training before adding oracle data. That is the approach in the context that directly addresses the labeling budget. [SOURCE pignn_al:a6ee0897a622012d:pdfpage2] [SOURCE pignn_al:246f78be05b51850:pdfpage2] [SOURCE pignn_al:18061b709ef1aa79:pdfpage3]

The supplied context does **not** describe a finite-difference PIGNN approach, so its specific gains cannot be established here. It does say that unstructured meshes accommodate complex geometry and adaptivity, while their irregular neighborhoods make spatial-gradient computation more complex; GNNs are suited to learning relationships on those meshes. [SOURCE pignn_al:a6ee0897a622012d:pdfpage2]

Retrieved evidence:

Source xpinn; PDF page 2; ID xpinn:ceb58fb5cf5b0f73

```text
A. D. Jagtap and G. E. Karniadakis / Commun. Comput. Phys., 28 (2020), pp. 2002-2041 2003
Key words : PINN, XPINN, domain decomposition, irregular domains, ma chine learning,
physics-informed learning.
1 Introduction
Recently deep neural networks (DNNs) have gained a lot of attention in the ﬁeld of scien-
tiﬁc machine learning (SciML). Thanks to their universal appr oximation properties, they
can be exploited to construct alternative approaches for so lving PDEs. In particular, they
offer nonlinear approximation through the composition of h idden layers, which does
not limit the approximation to the linear spaces. The traini ng of a DNN based model
(black-box surrogate model) usually requires a large amoun t of labeled data, which are
often unavailable in many scientiﬁc applications. However, when the governing PDEs
are known, their solutions can be learned in a physics-infor med fashion with relatively
small amounts of data. The physics-informed loss functions are constructed based on
PDE residuals and the DNN is trained by minimizing this loss f unction, which, in turn,
satisﬁes the governing physical laws. The notion of a neural n etwork to solve PDEs was
proposed in 90’s, see [1–4], and more recently in [5–7], whic h had rapid success due to
remarkable advances in the GPU hardware but also the stochas tic gradient descent al-
gorithms such as Adam [20]. More broadly , Owhadi [33] constru cted physics-informed
learning machines that made use of systematically structur ed prior information about
the solution. Brunton, et al. [34] proposed the SINDy framew ork for dictionary learn-
ing of dynamical systems. Ling et al. [39] uses DNN to model th e Reynolds stresses
in a Reynolds-averaged Navier-Stokes model. Wang et al. [29 ] proposed the physics-
informed machine learning approach for turbulence modelin g. Tompson et al. [40] used
```

Source pignn_al; PDF page 2; ID pignn_al:a6ee0897a622012d

```text
to compute spatial gradients [ 8]. In contrast, unstructured meshes provide the flexibility to handle
complex geometries and allow for adaptivity in regions requiring higher resolution. Graph Neural
Networks (GNNs) are ideal for solving PDEs on unstructured meshes because they adeptly handle
the complex, irregular topologies of these meshes by learning node relationships directly. However,
the computation of spatial gradients in unstructured meshes is more complex due to the irregular
neighborhoods of their triangular cells. The design of the mesh significantly affects the distribution
Figure 1: An active learning loop for training Physics-Informed Neural Networks (PINNs) utilizing a physics loss-
based query strategy, with FEM simulations as oracle. Highlighting the differences between the two scenarios:
Scenario U operates without ground-truth values and hence unsupervised in the initial training of the model,
contrasting to Scenario S, which follows a traditional supervised active learning approach.
Jens Decke et al. CEUR Workshop Proceedings 68–76
69
```

Source pignn_al; PDF page 2; ID pignn_al:246f78be05b51850

```text
approach to solving complex PDEs. In Fig. 1 an active learning (AL) cycle with a PINN as Model is
depicted. The queries from the Selector are directed towards an Oracle which is in our case a FEM
simulation. The AL cycle uses Eq. (1) where 𝐿𝑑𝑎𝑡𝑎 measures the mean squared error between a predicted
𝑢 and a true 𝑢𝑡𝑟𝑢𝑒 solution variable (for instance, the prediction of the electric potential), and is therefore
trained in a supervised manner. While the physics loss Eq. (3) 𝐿𝑝𝑑𝑒 corresponds to the residual 𝑅(𝑃 𝐷𝐸)
and ensures adherence to the PDE. This loss term operates solely unsupervised on the predicted solution
variable 𝑢. This integration allows PINNs to handle sparse data effectively, making them particularly
useful in real-world applications where data is limited [ 6].
We use this AL cycle to train the PINN starting from two different initial states. In Scenario U the
model is initially trained completely unsupervised, using the physics-informed loss (3) only, and then
data is provided by the oracle to continue the following iterations using 𝐿𝑡𝑜𝑡𝑎𝑙 on the additional data
to support the unsupervised training. In Scenario S, we use ground-truth data for supervised training
right from the start and therefore use 𝐿𝑡𝑜𝑡𝑎𝑙 as a loss function.
The choice of mesh plays a crucial role in the implementation of PINNs, as it defines the discretization
of the problem domain. Structured meshes, with their equidistantly distributed cells, offer computational
efficiency and simplicity by enabling straightforward application of automatic differentiation algorithm
to compute spatial gradients [ 8]. In contrast, unstructured meshes provide the flexibility to handle
complex geometries and allow for adaptivity in regions requiring higher resolution. Graph Neural
Networks (GNNs) are ideal for solving PDEs on unstructured meshes because they adeptly handle
```

Source pignn_al; PDF page 3; ID pignn_al:18061b709ef1aa79

```text
graph-based learning [ 2]. However, these methods lack information about the underlying physics of
the problems at hand.
Initial studies have demonstrated that combining GNNs and PINNs yields excellent results in various
scientific and engineering applications. GNNs excel at processing data represented as graphs, which
is particularly useful for handling complex relationships in unstructured meshes [ 9, 10]. To leverage
PINNs on unstructured meshes there is an existing package [ 11] which was initially developed for
TensorFlow. In that way, the capabilities of GNNs can be effectively utilized to design PINNs with the
ability to solve equations containing field gradients.
AL and PINNs: AL for regression tasks is highly effective in reducing the computational load
associated with simulating PDEs. By strategically selecting the most informative samples for extensive
simulation, AL can significantly enhance efficiency [ 12, 13]. However, for specific applications like
design optimization, where the goal is to systematically identify the optimal design parameters that
satisfy specified performance criteria, it is essential to customize the query strategies. This customization
ensures that iterative algorithms effectively find the best design with minimal PDE evaluations, aligning
the AL process with the optimization objectives and constraints of the physical system described by
PDEs [14].
The idea of combining PINNs with AL is gaining increasing attention. Recent works have taken
initial steps in this direction, employing uncertainty sampling via Monte Carlo dropout [ 15] to select
informative samples. Another study proposed an adaptive sampling strategy based on Christoffel
functions [ 16]. In contrast to these approaches, our work focuses exclusively on a score-sampling
strategy based on the physical loss.
Jens Decke et al. CEUR Workshop Proceedings 68–76
70
```

