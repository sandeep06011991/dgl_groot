# Responses to Hui's comments (final_chapter_gsplit_hui.pdf)

Major issues are answered here; minor ones are fixed directly in the chapter
(red `\advisor{}` = her comment, blue `\response{}` = our change).

Status: **answered** · **draft** (rough answer, to revisit) · **open** (not started) ·
**in-text only** (minor, handled in the PDF)

| # | Comment | Status |
|---|---|---|
| 1 | Why emulate PCIe | answered |
| 2 | Where Gsplit's gains come from | answered |
| 3 | Describe Gsplit first | answered |
| 4 | Why "emulate PCIe" if modeled | draft |
| 5 | Forward reference to k | answered (minor) |
| 6 | Results more negative than the paper | answered |
| 7 | Table title LLM-heavy | answered (minor) |
| 8 | "Survives a perfect feature cache" | answered (minor) |
| 9 | Non-uniform vs inconsistent | answered |
| 10 | Split first, then data parallel | answered |
| 11 | Hybrid table hard to read | answered |
| 12 | Why the pipeline is slower | answered |
| 13 | Lost after time_opt^add | open |
| 14 | Why Section 1.3.2 | open |
| 15 | "Its own two resources" | open |
| 16 | Conclusion reads LLM-generated | open |

---

## Introduction (main.tex)

### 1. Why emulate a PCIe-class interconnect? — answered
> Need to remind readers why we don't want to use the nvlink? why do we emulate the PCI e class
> interconnect? is this because the approach only benefits when the interconnet is slow? should the
> interconnect speed be a variable in the analytical model as well?

We did not fall back to PCIe because NVLink was unavailable or did not work; we evaluated both
interconnects deliberately, to widen the range of settings on which the analytical model is tested.
Emulating the PCIe-class interconnect on the NVLink node is an implementation detail, so I have
removed it from the text. Unlike V100s, which
were almost always deployed with NVLink, A100 GPUs are available with both interconnects, and
availability/price varies. Evaluating both also makes the analytical model more useful: it explains how
the trade-off shifts between the two interconnects.


### 2. Where do Gsplit's gains come from? — answered
> To make the chapter self-contained a little, can you remind the readers where are the gains of
> GSplit coming from? sounds like it comes from two sources: 1) the distributed feature cache; 2) a
> better graph split? if so, then this chapter is only characterizing the effects of graph split?

I have clarified this in the text: Gsplit's performance gains come from two places (the feature
cache and reduced redundant computation), but its overhead comes from only one, the cross-GPU
shuffles during training. We chose the no-cache setting so that we can focus on this overhead
without the caching benefit, which only ever improves Gsplit's performance.
This was also a deliberate choice: with the cache enabled, we would additionally have to show that
the trends match our earlier V100 results, which may or may not hold.

---

## 1.1 Gsplit Weaknesses (limitations.tex)

### 3. Describe Gsplit before its weaknesses — answered
> Before mentioning the GSplit weaknesses, it is better to have a paragraph or so to describe GSplit
> (to make this chapter relatively self-contained)

I have added a description of Gsplit to the chapter introduction rather than to Section 1.1, so
that the introduction's discussion of Gsplit's gains and overhead builds on it. It explains how
split parallelism removes the redundant feature loading and computation of data parallelism, and
the shuffles it introduces in the forward and backward passes.

### 4. Why "emulate PCIe" if the interconnect is modeled? — draft
> SO it does look like we are modeling the interconnect as well. Then why in the intro section
> before section 1.1, we mentions "emulate the pcie speed"?

Emulating PCIe is an experimental detail. Instead of launching a separate cloud instance without
NVLink, I used the same NVLink instance, which saved setup and data-loading costs. I have removed
it from the text.

### 5. Forward reference to k — answered (minor, in text)
> Let's not do the reference of symbols defined in later sections. This is not helpful to readers
> to understand the content.

Agreed; k is not needed here. Section 1.1 now simply compares Gsplit against DGL, and k is
introduced only in Section 1.2.

### 6. Results more negative than the Gsplit paper — answered
> The result looks more negative than I remembered for GSplit vs DGL. If we were able to make GSPlit
> publishing, it means the results in the paper are mostly positive right? What changed to make the
> results in Table 1.1 and 2.2 so negative? Worthwhile to explain here.
The main difference is that caching is fully disabled here, so these tables show only Gsplit's
overhead, not its end-to-end performance. This was deliberate: it lets us focus on Gsplit's
inefficiency and examine how its overhead trends with each variable in isolation, instead of
comparing end-to-end performance against the baselines. I have added a note in the text that
these results differ from our published evaluation, which enabled the feature cache.

### 7. Table 1.1 title reads LLM-heavy — answered (minor, in text)
> The title of this table looks llm-heavy. It hinders understanding. Need some re-work.

Clarified. The caption had no title, only detail. It now has a short title followed by labelled
parts: "Performance of Gsplit vs. DGL on products. Settings: hidden size h and number of layers L.
Performance: epoch time (s), with the training time (forward and backward passes) in parentheses.
Delta: Gsplit's performance relative to DGL (positive: Gsplit is faster)." I have also replaced
"epoch time (FP + BP)" throughout the chapter with "performance": the epoch time, with the
training time in parentheses.

### 8. "Survives a perfect feature cache" — answered (minor, in text)
> Do not understand what does this sentence mean? survives a perfect feature cache? what is a perfect
> feature cache?
I meant that with a 100% cache hit rate, feature loading disappears and the FP + BP time is what
remains. The phrasing was unclear, so I have removed it; the caption now states directly that
FP + BP is the epoch time without sampling and feature loading.

### 9. "Non-uniform" vs "inconsistent" — answered
> inconsistent? or "non-uniform". It looks like the performance gain is inconsistent -- most times it
> is slower while occasionally it is faster.

Agreed. The text now says "inconsistent" throughout the chapter: Gsplit is faster than DGL in 13 of
the 40 configurations and slower in 27.

---

## 1.2 Hybrids (hybrids.tex)

### 10. Split first, then data parallel? — answered
> What if the layers 0 to k-1 use split while the k and k+ uses the data parallel? is this also a
> valid option in the search space? may comment in the writeup.

Yes, it is a valid execution order, and I now explain in the text why we expect it to be worse.
Suppose split parallelism is the better choice at some layer, i.e. its shuffle costs less than the
redundant computation data parallelism would add there. For the layers below it, redundant
computation grows faster than communication, because of neighbour sampling, so split remains the
better choice and its gains only increase.

### 11. Hybrid table hard to read — answered
> This is hard to read. what does the numbers mean here? may consider split into multiple columns.

Agreed. The main quantity of interest is Delta, which shows that the hybrid does improve on Gsplit
and that the choice of split point k matters. I have replaced the two tables with a single table
that shows only Delta and its k, with the interconnects as columns, which reduces the noise.

### 12. Why is the pipeline slower? — answered
> Do we know why the pipeline is slower? if the shuffle is overlapped with the compute, then in the
> worst, it would be on par with the Gsplit right?

That would hold only if the pipeline split computation and communication cleanly in half and
overlapped them. In practice it does not: hub vertices appear in both micro-batches, so some work
and communication is duplicated, and synchronizing gradients across the pipeline adds a fixed
overhead that the savings from overlap could not exceed.

---

## 1.3 Roofline (floorline.tex)

### 13. Lost after time_opt^add — open
> I kinda follow the prior derivation is to provide a analytical model of the execution time for
> data parallel and for the split parallelism. But I am completely lost afterwards starting from
> here. Why "savings" here? What is the goal of the derivation after having the time_Opt^add?

### 14. Why Section 1.3.2? — open
> Why do we have section 1.3.2? do we want to solve some limitations of the prior model? but shall we
> list the issues with the section 1.3.1?

---

## Conclusion (conclusion.tex)

### 15. "Its own two resources"? — open
> What do you mean by "its own two resources"? memory and the compute?

### 16. Conclusion reads LLM-generated — open
> This is very llm-generated ish. Can you rephrase?
