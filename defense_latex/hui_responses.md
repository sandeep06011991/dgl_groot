# Responses to Hui's comments (final_chapter_gsplit_hui.pdf)

Major issues are answered here; minor ones are fixed directly in the chapter
(red `\advisor{}` = her comment, blue `\response{}` = our change).

Status: **answered** · **open** · **in-text only** (minor, handled in the PDF)

---

## Introduction (main.tex)

### 1. Why emulate a PCIe-class interconnect? — answered
> Need to remind readers why we don't want to use the nvlink? why do we emulate the PCI e class
> interconnect? is this because the approach only benefits when the interconnet is slow? should the
> interconnect speed be a variable in the analytical model as well?

We evaluate on both NVLink and PCIe-class systems. Emulating the PCIe-class interconnect on the
NVLink node is an implementation detail, so I have removed it from the text. Unlike V100s, which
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

---

## 1.1 Gsplit Weaknesses (limitations.tex)

### 3. Describe Gsplit before its weaknesses — open
> Before mentioning the GSplit weaknesses, it is better to have a paragraph or so to describe GSplit
> (to make this chapter relatively self-contained)

### 4. Why "emulate PCIe" if the interconnect is modeled? — open
> SO it does look like we are modeling the interconnect as well. Then why in the intro section
> before section 1.1, we mentions "emulate the pcie speed"?

### 5. Forward reference to k — open
> Let's not do the reference of symbols defined in later sections. This is not helpful to readers
> to understand the content.

### 6. Results more negative than the Gsplit paper — open
> The result looks more negative than I remembered for GSplit vs DGL. If we were able to make GSPlit
> publishing, it means the results in the paper are mostly positive right? What changed to make the
> results in Table 1.1 and 2.2 so negative? Worthwhile to explain here.

### 7. Table 1.1 title reads LLM-heavy — open
> The title of this table looks llm-heavy. It hinders understanding. Need some re-work.

### 8. "Survives a perfect feature cache" — open
> Do not understand what does this sentence mean? survives a perfect feature cache? what is a perfect
> feature cache?

### 9. "Non-uniform" vs "inconsistent" — open
> inconsistent? or "non-uniform". It looks like the performance gain is inconsistent -- most times it
> is slower while occasionally it is faster.

---

## 1.2 Hybrids (hybrids.tex)

### 10. Split first, then data parallel? — open
> What if the layers 0 to k-1 use split while the k and k+ uses the data parallel? is this also a
> valid option in the search space? may comment in the writeup.

### 11. Hybrid table hard to read — open
> This is hard to read. what does the numbers mean here? may consider split into multiple columns.

### 12. Why is the pipeline slower? — open
> Do we know why the pipeline is slower? if the shuffle is overlapped with the compute, then in the
> worst, it would be on par with the Gsplit right?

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
