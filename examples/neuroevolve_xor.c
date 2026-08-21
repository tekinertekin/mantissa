/* Gradient-free training: evolve the 2-4-1 XOR MLP's weights instead of
 * back-propagating them.  Build: `make evolve`.
 *
 * THIS IS A FEASIBILITY SPIKE, NOT A SUPPORTED TRAINING PATH. It exists to
 * answer one question with a number -- can a genetic algorithm reach the
 * gradient path's loss on a net this library already trains, and at what cost
 * -- and its result does not generalize.
 *
 * The caveat that matters, up front: XOR's MSE optimum sits at |w| -> infinity,
 * because driving the sigmoid to saturation is genuinely optimal on four
 * noiseless points. That rewards exactly the one thing a GA does which SGD
 * cannot (SGD's step is proportional to the vanishing sigmoid derivative, so it
 * crawls), and rewards nothing that a task with label noise or a held-out split
 * would want. Do not read a loss ratio from this file as evidence that
 * evolution optimizes better than gradients.
 *
 * The network is deliberately identical to examples/train_xor.c -- same shapes,
 * same activations, same loss, same seed and init spread -- so the two arms are
 * comparable. Pass `grad` to run the gradient arm from this same binary.
 *
 * The one part that is genuinely mantissa-shaped: the genome IS the parameter
 * vector in the configured storage type, so mutation writes back through
 * TK_FROM_FLOAT and there is no float32 master copy anywhere. The population
 * buffer is therefore 2 * POP parameter copies at the storage type's width,
 * which is what narrow storage cuts.
 *
 * Selection, crossover and mutation are all provisional placeholders chosen to
 * get a measurement, not because they are the right scheme. */
#include <stdio.h>
#include <string.h>
#include "ops.h"
#include "loss.h"
#include "backprop.h"

enum { IN = 2, H = 4, OUT = 1 };
enum { NW1 = H * IN, NB1 = H, NW2 = OUT * H, NB2 = OUT };
enum { NP = NW1 + NB1 + NW2 + NB2 };          /* genome length: 17 */

/* Provisional GA hyperparameters -- see the header note. */
enum { POP = 64, PARENTS = 16, ELITE = 1, GENS = 200 };
#define SIGMA 0.15f

static const float X[4][IN] = { {0,0}, {0,1}, {1,0}, {1,1} };
static const float T[4]     = {  0,     1,     1,     0    };   /* XOR */

/* A genome laid out [W1 | b1 | W2 | b2] so each slice can be handed to
 * tk_linear_forward directly -- no copy and no conversion on the hot path. */
#define G_W1(g) ((g))
#define G_B1(g) ((g) + NW1)
#define G_W2(g) ((g) + NW1 + NB1)
#define G_B2(g) ((g) + NW1 + NB1 + NW2)

/* Mean MSE over the four XOR points. This is the fitness function and also the
 * yardstick the gradient arm is scored with, so both arms are measured by the
 * same code rather than by two loops that might differ. */
static float eval_loss(const tk_scalar_t *g) {
    float total = 0.0f;
    for (int s = 0; s < 4; s++) {
        tk_scalar_t xq[IN], hq[H];
        float h[H], y[OUT], grad[OUT];
        tk_quantize(X[s], xq, IN);
        tk_linear_forward(G_W1(g), xq, G_B1(g), h, H, IN, TK_ACT_TANH);
        tk_quantize(h, hq, H);
        tk_linear_forward(G_W2(g), hq, G_B2(g), y, OUT, H, TK_ACT_SIGMOID);
        total += tk_loss(y, &T[s], grad, OUT, TK_LOSS_MSE);
    }
    return total / 4.0f;
}

/* Variance-matched uniform perturbation, deliberately libm-free.
 *
 * The first version of this used Box-Muller, which costs three libm calls per
 * GENE and measured 58% of total GA time at 17 parameters and 79% at 257 -- the
 * operators dominated the population evaluation, inverting the whole premise
 * that mutation is cheap. A uniform draw on [-s*sqrt(3), s*sqrt(3)] has
 * variance s^2, matching the Gaussian it replaces, and measured 1.6-1.7x per
 * generation with convergence unchanged (58-61 generations to target, vs
 * 47-51). Keep it libm-free. */
static inline float perturb(tk_rng *r, float s) {
    return (tk_rng_f01(r) * 2.0f - 1.0f) * (s * 1.7320508f);
}

static void ga(void) {
    tk_rng init = tk_rng_seed(12345);          /* same seed as train_xor.c */
    tk_rng op   = tk_rng_seed(0xC0FFEEull);    /* operators draw separately */

    static tk_scalar_t pop[POP][NP], next[POP][NP];
    static float fit[POP];
    static int idx[POP];

    for (int p = 0; p < POP; p++)
        for (int i = 0; i < NP; i++)
            pop[p][i] = TK_FROM_FLOAT(i < NW1 || (i >= NW1 + NB1 && i < NW1 + NB1 + NW2)
                                      ? (tk_rng_f01(&init) - 0.5f) * 2.0f   /* weights */
                                      : 0.0f);                              /* biases */

    printf("Neuroevolution on XOR  (dtype=%s, %d params, pop=%d)\n",
           tk_dtype_name(), NP, POP);
    printf("  genome bytes/individual: %zu   population: %zu\n",
           sizeof(tk_scalar_t) * NP, sizeof pop + sizeof next);

    for (int gen = 0; gen <= GENS; gen++) {
        for (int p = 0; p < POP; p++) { fit[p] = eval_loss(pop[p]); idx[p] = p; }

        /* Partial selection sort: only the top PARENTS need ordering. */
        for (int a = 0; a < PARENTS; a++)
            for (int b = a + 1; b < POP; b++)
                if (fit[idx[b]] < fit[idx[a]]) { int t = idx[a]; idx[a] = idx[b]; idx[b] = t; }

        if (gen % 50 == 0)
            printf("  gen %4d  best loss %.6e\n", gen, fit[idx[0]]);
        if (gen == GENS) break;

        for (int e = 0; e < ELITE; e++)                    /* elites carry over */
            memcpy(next[e], pop[idx[e]], sizeof(tk_scalar_t) * NP);

        for (int c = ELITE; c < POP; c++) {                /* uniform crossover */
            const tk_scalar_t *pa = pop[idx[tk_rng_u64(&op) % PARENTS]];
            const tk_scalar_t *pb = pop[idx[tk_rng_u64(&op) % PARENTS]];
            for (int i = 0; i < NP; i++) {
                const tk_scalar_t src = (tk_rng_u64(&op) & 1) ? pa[i] : pb[i];
                /* Mutate through the storage type: the genome never leaves it. */
                next[c][i] = TK_FROM_FLOAT(TK_TO_FLOAT(src) + perturb(&op, SIGMA));
            }
        }
        memcpy(pop, next, sizeof pop);
    }

    printf("final best loss %.6e\n", fit[idx[0]]);
}

/* The gradient arm, scored by the same eval_loss, for a like-for-like number. */
static void grad(void) {
    tk_rng rng = tk_rng_seed(12345);
    static tk_scalar_t g[NP];
    for (int i = 0; i < NP; i++)
        g[i] = TK_FROM_FLOAT(i < NW1 || (i >= NW1 + NB1 && i < NW1 + NB1 + NW2)
                             ? (tk_rng_f01(&rng) - 0.5f) * 2.0f : 0.0f);

    tk_optim opt = tk_optim_default(0.5f);
    opt.stochastic = 1;                        /* tiny updates vs narrow storage */

    printf("Gradient arm on XOR  (dtype=%s, %d params)\n", tk_dtype_name(), NP);
    for (int epoch = 0; epoch <= 4000; epoch++) {
        for (int s = 0; s < 4; s++) {
            tk_scalar_t xq[IN], hq[H];
            float z1[H], h[H], z2[OUT], y[OUT], dy[OUT], dh[H];
            float dW1[NW1], db1[NB1], dW2[NW2], db2[NB2];
            tk_quantize(X[s], xq, IN);
            /* IDENTITY yields the pre-activation z the backward pass needs. */
            tk_linear_forward(G_W1(g), xq, G_B1(g), z1, H, IN, TK_ACT_IDENTITY);
            memcpy(h, z1, sizeof h);
            tk_activate(h, H, TK_ACT_TANH);
            tk_quantize(h, hq, H);
            tk_linear_forward(G_W2(g), hq, G_B2(g), z2, OUT, H, TK_ACT_IDENTITY);
            memcpy(y, z2, sizeof y);
            tk_activate(y, OUT, TK_ACT_SIGMOID);
            tk_loss(y, &T[s], dy, OUT, TK_LOSS_MSE);
            tk_linear_backward(G_W2(g), hq, z2, dy, dW2, db2, dh, OUT, H, TK_ACT_SIGMOID);
            tk_linear_backward(G_W1(g), xq, z1, dh, dW1, db1, NULL, H, IN, TK_ACT_TANH);
            tk_sgd_step(G_W1(g), dW1, NW1, &opt, &rng);
            tk_sgd_step(G_B1(g), db1, NB1, &opt, &rng);
            tk_sgd_step(G_W2(g), dW2, NW2, &opt, &rng);
            tk_sgd_step(G_B2(g), db2, NB2, &opt, &rng);
        }
        if (epoch % 1000 == 0) printf("  epoch %4d  loss %.6e\n", epoch, eval_loss(g));
    }
    printf("final loss %.6e\n", eval_loss(g));
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "grad")) grad();
    else                                      ga();
    return 0;
}
