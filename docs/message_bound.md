# Concentration at the first decision

Proposition 1 in the paper separates a deterministic convexity argument from a sampling argument. This note supplies the details for the initial message used by the released network. The sampling argument must account for the dependence induced by counting shared neighbors.

## Scope

Consider one fixed fitted model and the first message of its first layer. All $a=N$ sensors are initially active, the aircraft is at the depot and there are no selected heads. Fix the position $x_i$ of one receiver in the deployment square $Q$. Draw the other $n=a-1$ sensors independently from the uniform law on $Q$, with independent bounded demands and residual fractions. The side length of $Q$ is $L-20$ m. Take $0<R<(L-20)/2$. The radio range, aircraft state and network parameters do not change with $a$. The proof treats distances and the network maps in real arithmetic.

Write $F_y(t)$ for the probability of a disk of radius $t$ centered at $y$, and $p(y)=F_y(R)$. Let $p_*$ be the maximum of $p$ on $Q$. It is attained throughout the interior square whose points are at least $R$ from every edge. This square has positive probability $q$. At the corners the intersection with the deployment square contains a quarter disk, so $p(y)\ge p_*/4>0$ everywhere.

For each sender $j\ne i$, define the population feature vector by retaining its position, demand, residual fraction, the shared size input and all other deterministic fields. Replace the following four entries of the initial node feature vector.

| Empirical entry | Population entry |
|---|---|
| $g_j/\max_k g_k$ | $p(x_j)/p_*$ |
| $g_j/a$ | $p(x_j)$ |
| $(g_j-1)/a$ | $p(x_j)$ |
| Mean in-range distance divided by $R$ | $1-\int_0^R F_{x_j}(t)\,dt/[R p(x_j)]$ |

Let $z_j$ and $z^0_j$ denote the projected messages from the actual and population features, respectively. They include the affine input map, GELU and the first layer's ground projection. Set $w_j=\exp(-d_{ij}/R)\mathbf1\{d_{ij}\le R\}$, $W=\sum_{j\ne i} w_j$, $\mu=\mathbb E[w_j\mid x_i]$ and

$$
m_a^0(x_i)=\frac{\mathbb E[w_j z^0_j\mid x_i]}{\mu}.
$$

This target depends on $a$ through the explicit log-size feature. The claim is $\mathbb E[\|m_i-m_a^0(x_i)\|^2\mid x_i]=O(a^{-1})$. There is no assertion that training on one size yields the same policy or tour cost at another size.

## Empirical versus population features

Let $\widehat F_y(t)$ be the empirical disk mass counting all $a$ points, including $i$, and put $\Delta=\sup_{y,t}|\widehat F_y(t)-F_y(t)|$. Disks form a fixed finite-VC class. The VC maximal inequality gives expected uniform deviation at most $C/\sqrt n$ for the $n$ independent points. Changing one point changes the supremum by at most $1/n$, so the variance is $O(1/n)$ by the bounded differences variance bound. Including the fixed point changes the supremum by at most $1/a$. Consequently $\mathbb E\Delta^2=O(1/a)$. See [Wainwright, *High-Dimensional Statistics*](https://doi.org/10.1017/9781108627771) for the empirical process bounds.

With probability at least $1-(1-q)^n$, some sampled sensor is in the interior square. On this event the sample maximum of $p(x_j)$ is exactly $p_*$ and $|\max_k g_k/a-p_*|\le\Delta$. The empirical distance entry equals

$$
1-\frac{\int_0^R \widehat F_{x_j}(t)\,dt}{R\,\widehat F_{x_j}(R)}.
$$

This follows by integrating each disk indicator, including the self term at distance zero. On the additional event $\Delta\le p_*/8$ all empirical denominators are at least $p_*/8$. The two ratios have uniform error at most $C_1\Delta$, and the count fractions have error at most $\Delta+1/a$. The complementary event has probability at most $(1-q)^n+64\mathbb E\Delta^2/p_*^2$. Each of the four entries lies in $[0,1]$ on that event as well.

The affine maps have fixed finite operator norms and GELU is globally Lipschitz. Even though the shared log-size coordinate grows, it has the same value in both vectors. It follows that

$$
\mathbb E\max_{j\ne i}\|z_j-z^0_j\|^2=O(a^{-1}).
$$

Keeping the weights fixed and using the nonnegative coefficients with sum at most one transfers this bound to the squared difference between the actual message and its version formed with $z^0_j$.

## Sampling the population features

The pairs $(w_j,z^0_j)$ are conditionally independent and identically distributed for fixed $a,x_i$. Let $b_a$ be the projection of a feature vector with only the log-size coordinate retained and all other entries zero. Then $\|b_a\|=O(1+\log a)$ and $\sup_j\|z_j^0-b_a\|\le M_0$ with a constant independent of $a$. Apply the finite-sample inequality of Proposition 1 to the centered features $z^0_j-b_a$. Here $\mu\ge e^{-1}p_*/4$ is fixed away from zero. Thus the centered message has mean squared error $O(a^{-1})$ relative to $m_a^0(x_i)-b_a$.

Whenever a neighbor exists, $W\ge e^{-1}>10^{-6}$ and the coefficients sum to one. Restoring $b_a$ changes the error only at an isolated receiver. Its additional squared contribution is bounded in expectation by $\|b_a\|^2(1-p(x_i))^n$, which decays faster than $1/a$. Combining the three errors with the triangle inequality in $L^2$ gives the claimed root mean square rate $O(a^{-1/2})$.

Later decisions depend on previous actions. With a shrinking communication radius, sparse neighborhoods or a clustered deployment, the probability and independence arguments above need separate justification. The deterministic convexity bound still holds at every layer and decision.

## Observable quantity

A fluctuation diagnostic is possible without numerical integration of the population target. For two independent sensor clouds at the same receiver, the expected half squared message distance equals the trace of the conditional covariance. This is at most the mean squared error about any deterministic target, including $m_a^0(x_i)$. The script `run_concentration.py` measures this variance and its square root. It cannot establish the rate empirically or measure the bias relative to $m_a^0$.

We generate 50 independent pairs of clouds with seeds 90000 through 90099. The first position is fixed at the center or a corner of $Q$. Each smaller size uses the corresponding prefix of the same cloud. Within a pair the two clouds are independent. Across sizes the common prefixes enable paired comparisons. The fixed positions also use the same pairs. The tests compare the half squared distances at 500 versus 50 sensors after averaging over the five frozen policies. Holm correction covers the two receiver positions.

## Measuring the error about the target

[The second diagnostic](../run_population.py) integrates the population message itself. It measures the error about this reference on exactly the same clouds as the fluctuation diagnostic. This quantity includes the effect of a systematic offset. It can be noticeably larger than the conditional standard deviation.

For the center and lower-left corner, use polar coordinates about the receiver and write $r=d/R$. In the normalized expectation defining $m_a^0$, the position density is proportional to $r\exp(-r)$ over $0\le r\le1$. The angle is uniform on the full circle at the center and the first quadrant at the corner. The demand and charge have their original uniform distributions. We integrate over these four variables using tensor Gauss–Legendre quadrature in float64, substituting $r=\sin u$ and splitting angles into quadrants. The two rules use respectively 10 and 20 nodes per angular quadrant and radial interval, and 4 and 8 per mark. The larger rule defines the reference. The difference between rules is a numerical stability check, without a rigorous discretization guarantee.

For a central receiver every possible sender is at least one radius from the boundary since $2R<(L-20)/2$. Its neighborhood is a full disk. Its population mean distance divided by $R$ is $2/3$. At the corner, express a sender's two offsets from the edges in units of $R$ as $x,y\ge0$, with $x^2+y^2\le1$. In these units its neighborhood is the intersection of a unit disk with the positive quadrant. Let $A$ denote its area and $J$ its integrated distance to the sender. Define

$$
b(t)=\sqrt{1-t^2},\qquad
H(t,s)=\frac{ts\sqrt{t^2+s^2}+t^3\operatorname{asinh}(s/t)}{2},
\qquad H(0,s)=0.
$$

The intact quadrant contributes $\pi/4$ to $A$ and $\pi/6$ to $J$. The quadrant directed toward both boundaries is a rectangle of sides $x,y$. Splitting it at the diagonal gives the integral of the cubed polar radius as $H(x,y)+H(y,x)$. In each remaining quadrant the polar radius is $\min(1,t/\cos\theta)$, with $t$ equal to the distance to the edge. Hence

$$
A=\frac{\pi}{4}+xy+\frac12\sum_{t=x,y}\bigl(\arcsin t+t b(t)\bigr),
$$

$$
J=\frac{\pi}{6}+\frac13\left[
H(x,y)+H(y,x)+\sum_{t=x,y}\bigl(\arcsin t+H(t,b(t))\bigr)
\right].
$$

The four replacement inputs in the proof therefore use $A R^2/(L-20)^2$ for both mass features, $A/\pi$ for the normalized gain and $J/A$ for the distance. All other coordinates follow the released encoder, including $\lambda$. The affine ground projection commutes with the weighted average after GELU. [Independent Cartesian quadrature tests](../tests/test_population.py) check both integrals, the normalized quadrature weights and the order of the network operations.

We compare each float32 first message with its own checkpoint, position and size specific reference in float64. The script retains all 60 reference vectors at both resolutions, the cloud errors, the sample means and the midpoint errors in [the observation file](../results/wasa_population.json). For estimates $u,v$ and reference $m$, the numerical audit verifies

$$
\frac{\|u-m\|^2+\|v-m\|^2}{2}
=\left\|\frac{u+v}{2}-m\right\|^2+\frac{\|u-v\|^2}{4}.
$$

The final term is half the fluctuation observation from the independent script. Plotted points use the square root of the mean squared error over all draws and seeds. Whiskers give the minimum and maximum of the five seed-specific root mean squared errors. We compare 500 against 50 sensors using pair-mean squared errors, with 50 independent cloud pairs for each receiver and two tests in the family. A decrease over these sizes does not establish an asymptotic exponent.


## Replicating the direct check

The initial diagnostic uses generator seeds 90000 through 90099. A cross-size audit identified training seed 3, which uses deployment seed 90042 at 40 sensors. In the diagnostic the receiver is replaced and the remaining prefix shares positions. We retain those measurements and omit the entire corresponding pair in the seed-exclusion check. The publication panel uses the same five-model experiment on 100 new clouds with seeds 10090000 through 10090099, beyond the possible training and validation seeds. The receiver positions, sizes, checkpoint files, quadrature orders, endpoints, test directions and family sizes remain fixed. Both the variance and mean squared error comparisons enter the study-wide adjustment in both runs. The new [variance observations](../results/wasa_concentration_disjoint.json) and [direct errors](../results/wasa_population_disjoint.json) retain the same pairing.
