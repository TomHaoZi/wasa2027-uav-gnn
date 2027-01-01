# Are too few stops limiting the solution?

The original 500-sensor study motivates a separate diagnostic. JPR can delete and replace heads, but cannot increase the cardinality of a cover. A low cruise cost can coexist with expensive member transmissions. Here we ask whether either constructor leaves profitable single-head insertions on the table. This is an internal analysis plan for new layouts. The motivation comes from earlier results. There is no external preregistration.

## Design fixed before the additional run

- Draw 50 new uniform deployments of 500 sensors from seeds 180000 through 180049. Use the default simulator with all sensors active, straight flights, constant upload rate, residual-charge weighting and the normal 220 m range.
- Use training or restart seeds 0 through 4. Each method gets 16 proposals and one ordinary JPR pass. Use the original AeroGraph checkpoints with the usual temperatures and the four-count KM grid. For layout seed i and policy seed s, use 2000000 + i + 1000 s for neural sampling and i + 50 (16 s + j) for classical proposal j, starting at zero. Both methods receive exactly the same insertion procedure after the original result has been recorded.
- In each pass consider every active non-head in every gap of the closed tour. Apply the move with the largest saving exceeding 0.000001 J-eq. Break identical computed scores by sensor index, then insertion position. Keep the order of the old stops. Continue to exhaustion without a new 2-opt pass, deletion, swap or change to the policy. Retain both orders, every accepted insertion, its measured cost and the best remaining change. Rescore each accepted edit in the simulator.
- The main diagnostic is the change in the paired cost gap, defined as (AeroGraph minus KM grid after insertions) minus (AeroGraph minus KM grid before insertions). It is negative if AeroGraph benefits more. Test this change together with the two between-method differences in one three-test Holm family. Use the same seed averaging, exact signed-rank test, bootstrap, sign check and one-seed omissions as in the [protocol](protocol.md). Each independent unit is a layout. Within-method cost decreases are guaranteed by construction and are descriptive only.
- Keep this experiment separate from the original tests and their runtime measurements. It describes a restricted local search in this model. It cannot establish global optimality, a unique cause of the original gap or physical savings in deployed aircraft.

## Exact change in cost

For bits originating at sensor i, charge member transmission to i, reception and forwarding to its head h. Write A for the per-bit electronics plus the air amplifier cost at the fixed altitude. Define a battery-weighted contribution before multiplication by w as follows.

- For a head sending its own bits, c(i,i) = B_i A / b_i.
- For a member, c(i,h) = B_i [(electronics + ground amplifier times squared distance) / b_i + (receive electronics + A) / b_h].

Summing these contributions by origin recovers the balanced radio term exactly, including the cost of forwarding aggregated traffic. Denominators use the same floor as the simulator. For a feasible tour and a new stop x, only sensors reassigned to x change this term. At a constant upload rate the total hover time is unchanged. For an insertion between stops p and q, including the depot, the change is

    P(v)/v [d(p,x) + d(x,q) - d(p,q)]
    + w sum over reassigned i of [c(i,x) - c(i,h_i)].

An added head preserves coverage. All existing stops keep their relative order. A sensor switches if x is closer, or if the distance ties and x precedes the previous nearest head. For each candidate, sum the strictly closer contributions once. For ties, accumulate the contributions by old stop index and use a reverse cumulative sum over gaps. This handles the simulator's first-in-tour convention even in a symmetric deployment.

For a sensors and m heads the distance and contribution matrices take quadratic space. One pass needs O(a² + am) work on active coordinates. There are at most a minus m accepted moves. At termination no single insertion preserving the current order reduces the score by more than the stated tolerance. The statement does not apply to combined moves or changes in visit order. Variable rates and obstacle detours require a different change formula.

The experiment script checks both endpoints and every accepted move. The tests compare the entire move matrix with independent evaluations for small examples including ties, heterogeneous battery fractions, failures and a nonzero depot.
