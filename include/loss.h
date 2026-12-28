#ifndef MANTISSA_LOSS_H
#define MANTISSA_LOSS_H

#include "tk_export.h"

typedef enum {
    TK_LOSS_MSE = 0,   /* mean squared error */
    TK_LOSS_BCE = 1    /* binary cross-entropy (expects sigmoid outputs;
                        * see tk_bce_logits for the stable form) */
} tk_loss_t;

/* Returns the scalar loss over the length-n vectors and writes the seed
 * gradient dL/dy into `grad` (length n) -- the start of back-propagation. */
TK_API float tk_loss(const float *y, const float *target,
                     float *grad, int n, tk_loss_t which);

/* Sigmoid and binary cross-entropy in one step, from the pre-activation z.
 * Prefer it to a sigmoid layer followed by TK_LOSS_BCE: once z passes ~16.6 the
 * sigmoid rounds to exactly 1 and its derivative to 0, so the separate form
 * gives a confidently wrong output no gradient at all.
 * Returns the mean loss; writes dL/dz = (sigmoid(z) - t) / n into `dz`, which
 * is already past the activation (feed it to an IDENTITY backward). */
TK_API float tk_bce_logits(const float *z, const float *target, float *dz, int n);

#endif /* MANTISSA_LOSS_H */
