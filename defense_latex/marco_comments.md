## Comments. 

1. from Tables 1.3 and 1.4, it seems like pipelining never pays off. please discuss why that’s the case
(Solution): computation in gnn is too sensitive to minibatch size. That is halfing minibatch size does not half the computation but might create 80% of the work in the original pipeline. We have verified this in our preliminary measurements. 
Thus if computation and communication do not scale down linearly. Overlapping them does not provide sufficient gains. This inline with general observation that large minibatches are generally efficient. Also considering fixed overheads of model synchronization. any marginal gains achieved do not suffice. 
[refine and add it. ]

2. please report the DGL results and speedups in Tables 1.3 and 1.4. That would help establish if using hybrids improves the results that you used in your motivation (Tables 1.1 and 1.2)

Table 1.3 and 1.4 show the best settings gains over both gsplit and dgl. 

3. Extend section 1.3.2 to clarify the point that you just discussed

GPU memeory is called HBM. remove reference to DRAM. we are refferring to DRAM random access. Check if why we need two rooflines is introduced first. 


4. In Table 1.7, report again the DGL results see if the cost model is sufficient to preserve the speedups you get from the sweep in Section 1.2.4
Our cost model actually indetntiefies cases where data parallleism is better given a settings. 
For ex. PCIe papers100M for shallow layers oru costomal indeed poitns out that D ata parallelism is better. and hybrid split is the optimal.
The rightinign will make this more clear. 


Also one overall note is that the results of performance with dgl look bad on purpose relative to what we published as we turned of the feature cache 
to completely focus on the overhwead. 


Craft an overall slack message based on this. 

---

## Slack message draft (to Marco)

Hi Marco, thanks for the comments. Here's where each one stands:

*1. Why pipelining never pays off*
Compute and shuffle costs don't scale down with the minibatch: halving the minibatch only cuts them to about 70% of the original. Pipelining also adds redundant work, because the micro-batches' sampled subgraphs overlap, so the total work often exceeds that of plain data parallelism. With the fixed cost of model synchronization on top, there is little left to gain from overlapping. This is in line with the general observation that larger minibatches are more efficient. I'll add this discussion to the section.

*2. Cost model vs. the sweep (Table 1.7)*
This is already covered. Data parallelism is one point in the cost model's search space (split = num_layers), so the model chooses between hybrid split and data parallelism. For example, on PCIe papers100M with shallow models it correctly picks data parallelism; in the other settings it picks hybrid split. I'll rewrite the section to make this clearer.

*3. Why the GSplit numbers look worse than in our paper*
This is deliberate, for two reasons. First, I turned off the feature cache. The hybrids aim to cut communication, so removing orthoganal gains allows us to focus only on the weakness. Second, these GPUs are faster than the V100s we used in the paper, which makes redundant work cheaper and so favors the alternatives to GSplit. I've added an explicit note on this to the text.

*4. DGL results in Tables 1.3/1.4*
I'm adding these now.

Happy to discuss any of these further.
