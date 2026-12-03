# Responses to comments on the hybrid-parallelism chapter

Thank you for the detailed comments. I've answered the main questions in detail below. The writing
and clarification comments are fixed in the text, and I list them after the main ones, grouped by
section. The numbers follow the order of your annotations in the PDF.

#### Final Slack Message
Hi Hui, thanks for the detailed comments! I've revised the chapter; here are the answers to the main questions.

*1. PCIe vs NVLink:* A100 systems come both with and without NVLink, and since I ran experiments across multiple cloud providers, I used the chance to evaluate both settings. Emulating PCIe on the NVLink node was just an implementation detail to run everything on one node, so I've removed it from the text. Interconnect bandwidth is a variable in the analytical model, and it explains how the trade-off shifts between the two.

*2. Why the results are less favourable than in the paper:* Mainly because I disabled the partition-aware feature cache, whose gains always benefit Gsplit, so the tables show only Gsplit's overhead. A100s are also likely faster at computation, which makes data parallelism's redundant work cheaper; our analytical model takes the GPU's measured compute throughput as an input, so it accounts for this difference. Disabling the cache was a deliberate choice: it keeps the focus on the overhead that the analytical model explains, and the trends don't depend on matching the older V100 results. I've added a note next to the tables.

*3. The roofline derivation:* A roofline needs the trade-off in the form min(peak, slope × ratio). I get there by dividing both sides of the comparison by the bytes Gsplit shuffles. The "savings" variable is simply what falls out of that step: redundant work avoided per byte shuffled, the counterpart of arithmetic intensity in a classical roofline. The confusion came from my defining it before deriving it; the text now derives it first.

*4. Why two rooflines:* There are really three resources. A GNN layer uses two of them, dense compute and sparse memory access, and the shuffle uses a third, interconnect bandwidth. I tried a single multi-resource roofline, but the math and diagrams got too complicated, so I built one roofline per layer resource, each against the interconnect. Since data parallelism pays the larger of its two redundant costs, it wins only when both are below the shuffle cost; splitting pays off as soon as either one exceeds it. The section now introduces the three resources and why there are two rooflines before the derivations. Comparing two strategies that spend different resources, and pricing redundancy on both dense and sparse work, are the model's two extensions over a classical roofline.

*5. Why the pipeline is slower:* Overlap would only match Gsplit if each micro-batch did exactly half the compute and half the shuffle. On graphs it doesn't: hub vertices appear in both micro-batches, so part of the computation and communication is done twice. The pipeline also adds a fixed cost every step to synchronize the gradients from both micro-batches. The overlap doesn't save enough to cover these.

*6. Split first, then data parallel:* It's a valid order, but I expect it to be worse. Suppose split is the better choice at some layer, i.e. its redundant computation costs more than the shuffle. Further from the seeds, redundant computation grows faster than communication, so split keeps winning at every layer beyond it. I've added this to the hybrids section. It is also what lets the algorithm find the split point with a single scan from the outermost layer, stopping at the first layer where data parallelism wins.

*7. Writing:* I addressed the remaining comments in the text: a short Gsplit background (where its gains and overhead come from) in the introduction, clearer table captions, a single Delta-only hybrid table, "inconsistent" used throughout, no forward references, and a rewritten conclusion.

---

## Main comments

- **1. Why emulate a PCIe-class interconnect? (Introduction)**

  > Need to remind readers why we don't want to use the nvlink? why do we emulate the PCI e class interconnect? is this because the approach only benefits when the interconnet is slow? should the interconnect speed be a variable in the analytical model as well?

  Short answer: we use both NVLink and PCIe, the approach is not limited to slow interconnects, and
  interconnect speed is already a variable in the analytical model.

  *Why both interconnects.* The earlier chapters used V100s, and multi-GPU V100 servers almost
  always came with NVLink. A100 servers come both ways: SXM boards with NVLink, and PCIe cards
  without it. In the cloud, the PCIe machines are often easier to get and cheaper. Someone training
  a GNN today could be on either kind of machine, so I wanted the chapter to cover both.

  *Why the interconnect matters for Gsplit.* The interconnect sets the price of Gsplit's shuffle.
  On a fast link the shuffle is cheap, so splitting is more likely to pay off. On a slower link the
  same shuffle costs more, and data parallelism becomes more competitive. Measuring both settings
  shows the trade-off moving, and it lets us check that the analytical model, where interconnect
  bandwidth appears as BW_net, predicts that shift.

  *Why emulation.* I ran the PCIe setting on the same NVLink machine by disabling NCCL's
  peer-to-peer transfers, which sends the shuffles over the slower path. This was a practical
  choice: it saved provisioning a second machine and loading the data onto it, and it kept
  everything else (GPUs, CPU, memory) identical, so the interconnect is the only difference. Since
  it is an implementation detail and not part of the argument, I removed it from the text. This also
  answers comment 4.

- **6. Results more negative than the Gsplit paper (Section 1.1)**

  > The result looks more negative than I remembered for GSplit vs DGL. If we were able to make GSPlit publishing, it means the results in the paper are mostly positive right? What changed to make the results in Table 1.1 and 2.2 so negative? Worthwhile to explain here.

  You're right that the published results were mostly positive. The difference is in what we
  measure here.

  *The main reason: the feature cache is off.* In the paper we compared complete systems, so Gsplit
  benefited from its partition-aware feature cache. Each GPU caches the features of the vertices it
  owns, and since each vertex is loaded by only one GPU, the GPUs do not cache the same features
  twice. The combined cache holds more distinct features and the hit rate is higher. That saving on
  feature loading was a large part of Gsplit's gains.

  In this chapter I turn the cache off in both systems, on purpose. The cache only ever helps
  Gsplit, while Gsplit's overhead, the shuffles, appears only in the forward and backward passes.
  To understand when splitting costs more than it saves, and to build a model that predicts it, I
  wanted to look at that overhead without the cache hiding it. So the tables are a stress test of
  Gsplit, not an end-to-end comparison. With the cache on, every Gsplit number would improve.

  *A smaller reason: newer hardware.* We moved from V100s to A100s. The A100s are likely faster at
  computation relative to communication, which makes data parallelism's redundant work cheaper and
  narrows Gsplit's margin. I have not isolated this effect, so I treat it as secondary.

  I added a note next to the tables saying that these results look worse than our published ones
  because the cache is deliberately disabled.

- **10. Split first, then data parallel? (Section 1.2)**

  > What if the layers 0 to k-1 use split while the k and k+ uses the data parallel? is this also a valid option in the search space? may comment in the writeup.

  Yes, it is a valid order, and I hadn't discussed it, so thank you. I added a short argument to
  Section 1.2 for why we expect it to be worse, which is why we leave it out of the search space.

  The intuition comes from how neighbour sampling grows the computation graph. Layer 0, nearest the
  seeds, has the fewest vertices; each layer further out multiplies them by the fanout (15 in our
  runs). The further out we go, the more the GPUs' sampled neighbourhoods overlap, so data
  parallelism computes more and more vertices redundantly. Split parallelism's cost, the shuffle,
  grows more slowly, because not every newly sampled vertex causes extra communication.

  In two lines:
  1. Once split beats data parallelism at some layer, it keeps beating it at every layer further
     from the seeds, because redundant computation grows faster than communication.
  2. Split first and then data parallel does the opposite: it runs data parallelism on the outer
     layers, exactly where redundancy is largest.

  This fits the measurements for the order we do use: the best split point puts split
  parallelism only on the outermost layer in 37 of the 40 configurations.

- **12. Why is the pipeline slower? (Section 1.2)**

  > Do we know why the pipeline is slower? if the shuffle is overlapped with the compute, then in the worst, it would be on par with the Gsplit right?

  Your intuition holds for an ideal pipeline: if the shuffle were completely hidden behind
  computation, the pipeline would be at worst on par with Gsplit. In practice, two things break
  that ideal.

  *The work does not split cleanly in half.* Each micro-batch samples its own neighbourhood, and
  hub vertices, the high-degree vertices that many seeds reach, show up in both. Those vertices are
  computed and shuffled twice, so the two micro-batches together do more work and communication
  than one full minibatch.

  *The pipeline adds fixed costs.* Running two micro-batches requires extra coordination, including
  an extra step to synchronize the model's gradients across GPUs in every iteration. Gsplit does not
  pay this, and the pipeline pays it whether or not the overlap saves anything.

  When the savings from overlap are smaller than these extra costs, which is what we see, the
  pipeline is slower than Gsplit. I did not profile each part separately, so the chapter gives these
  two reasons without saying how much each one contributes.

- **13 and 14. The roofline derivation (Section 1.3)**

  > I kinda follow the prior derivation is to provide a analytical model of the execution time for data parallel and for the split parallelism. But I am completely lost afterwards starting from here. Why "savings" here? What is the goal of the derivation after having the time_Opt^add?

  > Why do we have section 1.3.2? do we want to solve some limitations of the prior model? but shall we list the issues with the section 1.3.1?

  Sorry this part was hard to follow. The main problem was the order in which I presented things,
  and I've reorganized it.

  *What the derivation after time_add is for.* time_add is the extra time each strategy pays: data
  parallelism pays for redundant computation, and Gsplit pays for the shuffle. Comparing them gives
  the rule "use DGL if its redundant computation takes less time than Gsplit's shuffle." That rule
  is correct, but it mixes properties of the workload (how much redundant work, how many bytes to
  shuffle) with properties of the machine (TFLOPS, interconnect bandwidth), so it is hard to see
  what drives the decision.

  A roofline separates the two. To get there, I divide both sides by the shuffled bytes and
  rearrange, so the workload ends up on one side and the machine on the other:

      redundant FLOPs avoided / bytes shuffled  <  TFLOPS / BW_net

  The left side is what I call the *savings*: how much redundant computation splitting avoids for
  every byte it shuffles. It depends only on the model and the graph. The right side, the *ridge*,
  depends only on the machine. Below the ridge DGL wins; above it, splitting wins. This has the same
  shape as the classical roofline, which compares a kernel's arithmetic intensity with the machine's
  FLOPs-to-bandwidth ratio.

  In the earlier draft I defined the savings first and only showed the rule afterwards, so they
  looked like they came from nowhere. The text now derives the rule first and names the savings
  after.

  *Why Section 1.3.2.* Yes, it fixes a limitation of the first model, and I now state that
  limitation before the section. A GNN layer does two kinds of work: a dense part (multiplying by
  the weight matrix) and a sparse part (gathering each vertex's neighbour rows from memory, which is
  random access). Redundant vertices add to both. The first roofline only counts the dense part. For
  lightweight layers the dense part is small, so the first model underestimates how much data
  parallelism wastes and how much splitting saves. Section 1.3.2 adds a second roofline with the
  same structure, where redundant work is priced by memory bandwidth instead of FLOPs. Data
  parallelism pays whichever of its two redundant costs is larger, so splitting pays off if its
  savings beat the shuffle on either roofline.

  I tried a single roofline with all three resources (dense compute, memory access, interconnect),
  but the math and the figure became hard to read, so I kept one roofline per layer resource, each
  against the interconnect. The section now opens with a short paragraph explaining the three
  resources and why there are two rooflines, and I renamed 1.3.2 to "Sparse Memory Access: A Second
  Roofline".

  *What's new compared with a classical roofline.* A classical roofline compares implementations of
  one kernel that use the same resources. Ours makes two changes: it compares two strategies that
  spend different resources (data parallelism spends compute and memory, Gsplit spends interconnect),
  and it prices redundancy on both the dense and the sparse part of a layer. The section now
  highlights these as contributions.

---

## Writing and clarifications (addressed in the text)

### Introduction

- **2. Where do Gsplit's gains come from?** *"To make the chapter self-contained a little, can you
  remind the readers where are the gains of GSplit coming from? sounds like it comes from two
  sources: 1) the distributed feature cache; 2) a better graph split? if so, then this chapter is
  only characterizing the effects of graph split?"* — Clarified in the introduction: Gsplit's gains
  come from two sources, the feature cache and reduced redundant computation, but its overhead
  comes from one, the cross-GPU shuffles during training. The chapter focuses on that overhead, so I
  disable the cache, which only ever improves Gsplit's performance. Keeping the cache would also
  have required showing that the trends match our earlier V100 results.

### Section 1.1: Gsplit Weaknesses

- **3. Describe Gsplit before its weaknesses.** *"Before mentioning the GSplit weaknesses, it is
  better to have a paragraph or so to describe GSplit (to make this chapter relatively
  self-contained)"* — Added to the chapter introduction rather than to Section 1.1, so that the
  discussion of Gsplit's gains and overhead builds on it. It describes how split parallelism removes
  the redundancy of data parallelism and the shuffles it introduces.

- **4. Why "emulate PCIe" if the interconnect is modeled?** *"SO it does look like we are modeling
  the interconnect as well. Then why in the intro section before section 1.1, we mentions 'emulate
  the pcie speed'?"* — Emulation is only an experimental convenience: reusing the NVLink instance
  saved the setup and data-loading cost of a separate instance. I have removed it from the text
  (see also comment 1).

- **5. Forward reference to k.** *"Let's not do the reference of symbols defined in later sections.
  This is not helpful to readers to understand the content."* — Agreed. Section 1.1 now simply
  compares Gsplit against DGL; k is introduced in Section 1.2.

- **7. Table 1.1 title reads LLM-heavy.** *"The title of this table looks llm-heavy. It hinders
  understanding. Need some re-work."* — The caption now starts with a short title, followed by the
  settings, what each cell reports, and what Delta means. I also replaced "epoch time (FP + BP)"
  throughout the chapter with "performance": the epoch time, with the training time in parentheses.

- **8. "Survives a perfect feature cache".** *"Do not understand what does this sentence mean?
  survives a perfect feature cache? what is a perfect feature cache?"* — I meant that with a 100%
  cache hit rate, feature loading disappears and only the training time remains. The phrase was
  unclear, so I removed it; the caption now states directly what the training time measures.

- **9. "Non-uniform" vs "inconsistent".** *"inconsistent? or 'non-uniform'. It looks like the
  performance gain is inconsistent -- most times it is slower while occasionally it is faster."* —
  Agreed. The chapter now says "inconsistent" throughout: Gsplit is faster than DGL in 13 of the 40
  configurations and slower in 27.

### Section 1.2: Hybrids

- **11. Hybrid table hard to read.** *"This is hard to read. what does the numbers mean here? may
  consider split into multiple columns."* — Agreed. The quantity of interest is Delta, which shows
  that the hybrid improves on Gsplit and that the split point k matters. I replaced the two tables
  with a single table that shows only Delta and its k, with the interconnects as columns.

### Conclusion

- **15. "Its own two resources"?** *"What do you mean by 'its own two resources'? memory and the
  compute?"* — Yes: the classical roofline bounds a kernel by compute and memory bandwidth. Our
  model uses the same two kinds of resources for a GNN layer, dense computation and random memory
  access, but prices each by the overhead a strategy pays. The rewritten conclusion no longer uses
  the phrase.

- **16. Conclusion reads LLM-generated.** *"This is very llm-generated ish. Can you rephrase?"* —
  Agreed; it was one long paragraph without a clear story. It now follows one line: Gsplit's gain
  is inconsistent, so we extended the search space with hybrids and designed a roofline-inspired
  model that explains the trade-off and chooses the strategy.
