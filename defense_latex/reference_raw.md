Lets add a related work section in the end. There are multiple dimensions we can add . (1) continued efforts to gnn since gsplit publications (2) hybrid approaches to solve communication bottleencks (3) resource consraining with rooflining. while research continued to address the sacalability challenge, it has not addressed graph specific properties in relation with hardwaer specif c chateecteristics. 

Category: 

 Related work gathering. 
FlashSparse: Minimizing Computation Redundancy for Fast Sparse Matrix Multiplications on Tensor Cores
Since our work, Increasing work has been published on redundant computation of gnn.
Redundat work with a GPU: FlashSparse: Minimizing Computation Redundancy for Fast Sparse Matrix Multiplications on Tensor Cores , Row-wise Inter-Phase Pipelining for Hardware-Efficient GCN Acceleration
Redundant communication with full graph training. CoLa: Towards Communication-efficient Distributed Sparse Matrix-Matrix Multiplication on GPUs
Communication reduction daHuff-GNN: A Convergency-aware Adaptive Huffman Compression for Communication Reduction in Distributed GNN Training 
Feature Cachine. however large gpu. not that iportant 
Deal: Distributed End-to-End GNN Inference for All Nodes . closes tGraph Neural Networks (GNNs) are a new research frontier with various applications and successes. The end-to-end inference for all nodes, is common for GNN embedding models, which are widely adopted in applications like recommendation and advertising. While sharing opportunities arise in GNN tasks (i.e., inference for a few nodes and training), the potential for sharing in full graph end-to-end inference is largely underutilized because traditional efforts fail to fully extract sharing benefits due to overwhelming overheads or excessive memory usage.
This paper introduces Deal, a distributed GNN inference system that is dedicated to end-to-end inference for all nodes for graphs with multi-billion edges. First, we unveil and exploit an untapped sharing opportunity during sampling, and maximize the benefits from sharing during subsequent GNN computation. Second, we introduce memory-saving and communication-efficient distributed primitives for lightweight 1-D graph and feature tensor collaborative partitioning-based distributed inference. Third, we introduce partitioned, pipelined communication and fusing feature preparation with the first GNN primitive for end-to-end inference. With Deal, the end-to-end inference time on real-world benchmark datasets is reduced up to 7.70 x and the graph construction time is reduced up to 21.05 x, compared to the state-of-the-art. closest to us but focussing on full batcdh training. 
PDGNN: Efficient Micro-batch GNN Training via Degree-Pruned Partitioning and Redundancy Elimination
Graph Neural Networks (GNNs) have become essential for graph-based applications. Existing GNN training frameworks primarily adopt sampling-based mini-batch approach, which samples vertex neighborhoods to construct subgraphs for training iteratively, but faces a memory-accuracy tradeoff. To address this, naive micro-batch training with gradients accumulation can be applied, yet introduces severe redundancy from repeated neighbor sampling. Recent micro-batch training methods overcome this by adopting batch-level graph partitioning strategies that partition full-batch subgraph sampled from all target vertices to generate micro-batches. Nevertheless, these approaches struggle to balance partitioning overhead with redundancy.
This article proposes PDGNN, a system designed for efficient micro-batch GNN training on single machine, reducing both training time and memory consumption. First, we propose a degree-pruning-based graph partitioning method that efficiently processes on simplified and sparsified multi-level bipartite graphs by removing high-degree vertices, significantly reducing partitioning overhead. Second, we propose a dependency-aware redundancy matching and elimination technique that maximizes inter-micro-batch redundancy matching, and eliminates redundant computation by embedding caching and reuse while maintaining model accuracy. Experiments on real-world datasets demonstrate that PDGNN substantially improves the efficiency of large-scale GNN training, achieving up to 3.5× speedup in epoch time, 46% lower peak GPU memory consumption, and 64% reduced peak CPU memory consumption compared to state-of-the-art batch-level training methods.
RESEARCH-ARTICLE
OPEN ACCESS
Share on
TAC: Cache-Based System for Accelerating Billion-Scale GNN Training on Multi-GPU Platform . pipelining sued.  
Adaptive Parallel Training for Graph Neural Networks. howeceer does bnot account for diverse interrconnetct
here are several strategies to parallelize graph neural net-work (GNN) training over multiple GPUs. We observe thatthere is no consistent winner (i.e., with the shortest runningtime), and the optimal strategy depends on the graph dataset,GNN model, training algorithm, and hardware configura-tions. As such, we design the APT system to automaticallyselect efficient parallelization strategies for GNN trainingtasks. To this end, we analyze the trade-offs of the strategiesand design simple yet effective cost models to compare theirexecution time and facilitate strategy selection. Moreover, wealso propose a general abstraction of the strategies, whichallows to implement a unified execution engine that canbe configured to run different strategies. Our experimentsshow that APT usually chooses the optimal or a close tooptimal strategy, and the training time can be reduced byover 2x compared with always using a single strategy. A
RAHP: A Redundancy-aware Accelerator for High-performance Hypergraph Neural Network focusses on fpga not multiroofline lik us 
FastGL: A GPU-Efficient Framework for AcceleratingSampling-Based GNN Training at Large Scale roofline  but uses classical  roofline not like us 

 Put in some raw dump basically use citations of dgl and gsplit which is us. Some themeses that I want to organize as.

 Work continued since our work in feture cache optimization, which is orthoganal to our hybrids. 
 Pipeline parallel is typically discussed at a full batch training. 
 redundancy was also explored at full batch or within a gpu. we are first ones to develop a hardware based roofline analysis. 
 Lets limit this to one paragraph. 

 Communication-free Sampling and 4D Hybrid Parallelism for Scalable Mini-batch GNN Training think this si coming close. 

---

## Organized by theme (added 2026-12-02; raw dump above kept as-is)

Written up in `sections/055_related_work/related.tex` (Section 1.5, before the conclusion).
BibTeX keys in `refs.bib`.

**Baselines (us)**
- DGL — `wang2019dgl`
- Gsplit (MLSys 2025) — `polisetty2025gsplit`

**1. Feature caching (orthogonal to hybrids; matters less with large GPU memory)**
- TAC (PPoPP 2026) — `liang2026tac` — also pipelines sampling with compute

**2. Pipelining (mostly full-batch / inference / inside one accelerator)**
- Deal (arXiv 2025) — `chen2025deal` — full-graph inference, pipelined communication; "closest but full-batch"
- Row-wise Inter-Phase Pipelining (CF 2026) — `rowwise2026gcn` — inside a GCN accelerator
- TAC — sampling/compute pipeline

**3. Redundancy (within a GPU, within one machine, or full-graph communication)**
- FlashSparse (PPoPP 2025) — `shi2025flashsparse` — within a GPU (tensor-core SpMM)
- RAHP (MICRO 2024) — `yu2024rahp` — FPGA hypergraph accelerator, not a multi-roofline
- PDGNN (TACO 2025) — `zhang2025pdgnn` — micro-batch redundancy, single machine
- CoLa (ICS 2025) — `zhang2025cola` — redundant communication in full-graph SpGEMM
- AdaHuff-GNN (DAC 2026) — `sun2026adahuff` — communication compression (dump says "daHuff"; published name is AdaHuff-GNN)

**4. Hybrid parallelism / strategy selection**
- APT (PPoPP 2025) — `ma2025apt` — cost models pick a strategy; no diverse interconnects
- ScaleGNN 4D hybrid (arXiv 2026) — `wei2026scalegnn` — "coming close"

**5. Roofline**
- FastGL (ASPLOS 2024) — `zhu2024fastgl` — classical roofline, not ours

**Unverified bib fields (TODO in refs.bib):** TAC full author list; AdaHuff-GNN first names;
Row-wise Inter-Phase Pipelining authors (not found); RAHP co-authors (`others`).
