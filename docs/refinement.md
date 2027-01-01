# Refinement rules and work bounds

The entry point in [jpr.py](../jpr.py) is `run_jpr_pipeline`. It samples one greedy and $K-1$ stochastic complete covers, scores every tour and sorts them by cost. Ties retain rollout order. Only the cheapest tour enters the shared postprocessor, `refine_candidate`. Classical constructors can pass a scored cover directly to this function.

## What is optimized

For standard constant-rate collection, define $f=P(v)/v$ and $B(\pi)=\sum_i e_i(\pi)/b_i$. An edit from $\pi$ to $\pi'$ changes the score by

$$
E(\pi')-E(\pi)
=f\left(\ell(\pi')-\ell(\pi)\right)
+w\left(B(\pi')-B(\pi)\right).
$$

All bits are uploaded once, so total hover time cancels. In particular a longer route can improve the objective exactly when its weighted ground saving exceeds its extra cruise cost. Reassigning a member changes its own transmission, its old and new heads' reception and forwarding loads. The code recomputes all loads even if only one head changes. In the urban variant, hover time depends on assignments and link rates. All acceptances use the corresponding full simulated cost.

For a head at position $j$, write $\delta_j(x)=d(p,x)+d(x,q)-d(p,q)$ for insertion between the neighboring stops $p,q$, substituting the depot at either end. The screening rules use horizontal Euclidean distances. The battery terms in the rankings below are heuristics measured on the same numerical scale as the estimated flight cost. They do not replace a simulation. Let $\bar b_i=\max(b_i,0.1)$. Maintain coverage counts $c_i$ and update them after each accepted change. Nodes count as covering themselves.

## Sequence of operations

1. Try 2-opt on the initial order. Keep it if the full score does not increase.
2. **Prune.** A head $a$ is redundant if every sensor in its neighborhood has $c_i\ge 2$. Rank redundant heads by $f\delta_j(a)+200/\bar b_a$. Try up to four in descending order. Accept the best improving deletion, update counts and start a fresh pass. Stop on a failed pass, at one remaining head or after 36 edit scores.
3. **Merge.** While there are at least three heads, rank pairs $a,b$ at positions $j<k$ with $d(a,b)\le 1.6R$ by $f(\delta_j(a)+\delta_k(b)-d(a,b)/2)$. Inspect at most twelve pairs per pass. Let $T$ contain sensors that would lose coverage if both heads left. If $T$ is empty, try deleting $b$ alone. Otherwise consider active sensors outside the retained heads, including $a,b$, that cover all of $T$. Rank them by $250 b_x-f\,d(x,\operatorname{centroid}(T))$. Test at most two. Substitute the candidate at $j$ and delete position $k$. On the first improving pair, take its best qualifying trial and refresh counts and pair rankings. Stop if no pair improves, or at 24 edit scores.
4. **Swap.** Rank current heads once by $300/\bar b_a+f\delta_j(a)$. At each position, skip heads with no uniquely covered sensors. Consider active non-heads in range of $a$ covering all its uniquely covered sensors. Rank them by $250(b_x-b_a)-f(\delta_j(x)-\delta_j(a))$. Test at most two at this position, accept the first improving one and update counts. Stop after this pass or 24 edit scores.
5. Try a final 2-opt and keep it if the full cost does not increase.

Each head trial must improve the best available score by more than $10^{-6}$ J-eq. All selections above stop when the relevant budget is exhausted, even within a shortlist. The 2-opt code compares full horizontal path lengths with a $10^{-9}$ m tolerance for at most 20 sweeps per polish. In the urban case this is only a proposal mechanism. The final guard uses the complete obstacle-aware score. A changed order can also change tie assignments.

## Coverage and termination

An uncovered active sensor cannot have been selected and always has positive gain. A masked rollout therefore terminates in at most the number of active sensors. An edit removes service only from sensors whose coverage count drops to zero. The feasibility filters rule these out or require a replacement covering all of them. Candidate heads are distinct and active. Reversal preserves the head set. The score check and the coverage invariant are logically separate.

An accepted head edit strictly decreases the objective on the finite set of feasible ordered covers. The budgets give a direct termination bound even when no trial improves. No edit stage promises local optimality. A polish can keep an equal-cost permutation, so a strict decrease does not apply to every reordering.

### A lower bound from the winning proposal

Let $m_w$ count the stops in the winning tour before JPR. Both 2-opt passes preserve this count. Prune and Merge decrease it, and Swap preserves it. Consequently every returned tour belongs to the family of feasible covers with at most $m_w$ heads. The minimum score over this family bounds the output from below. This optimum is an analysis tool and is never evaluated during JPR. It can exceed the global optimum even if each accepted move is beneficial. The [small-instance verification](exact_gaps.md) evaluates both minima and the [insertion experiment](insertion.md) permits additional stops after JPR.

## Work and storage

Let $m$ be the maximum number of stops in any proposal or edited tour, $N$ the total sensor count and $D$ the hidden dimension. For an ordinary constant-rate instance the implementation builds a dense distance matrix. The main terms are as follows.

| Operation | Bound |
|---|---|
| Decode $K$ covers with fixed depth | $O(Km(N^2D+ND^2))$ plus $O(K\log K)$ sorting |
| Score complete plans | At most $K+B_p+B_m+B_s+3$ calls with $O(Nm)$ work each |
| Prune and merge ranking and filtering | At most $B_p+B_m+2$ passes costing $O(N^2+m^2\log(m+1))$ per pass |
| Swap filtering and ranking | At most $m$ positions, $O(N^2)$ each |
| Two polishes | At most 40 sweeps, each $O(m^3)$ with length recomputation |

The three extra scores are the first polished tour, the edit initializer and the final polished tour. The classical baseline can spend additional effort inside its own constructor. One complete standard evaluation computes nearest-head assignments on an $N$ by $m$ matrix. Disk graph preprocessing for urban paths is separate. At inference, batch size $b$ requires $O(b(N^2+ND))$ working storage for AeroGraph in addition to weights and retained outputs. Head screening uses $O(N^2)$ space. The standard candidate bank additionally retains the orders and scalar scores in $O(Km)$ space. These bounds do not describe training memory.
