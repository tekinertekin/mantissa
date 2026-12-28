#include "loss.h"
#include <math.h>

float tk_loss(const float *y, const float *target, float *grad, int n, tk_loss_t which) {
    if (n <= 0) return 0.0f;                 /* empty batch: 0, not 0/0 = NaN */
    const float inv = 1.0f / (float)n;
    double sum = 0.0;                        /* f32 stalls past 2^24 terms */

    if (which == TK_LOSS_BCE) {
        const float eps = 1e-7f;
        for (int i = 0; i < n; i++) {
            float p = y[i] < eps ? eps : (y[i] > 1.0f - eps ? 1.0f - eps : y[i]);
            sum    += -(target[i] * logf(p) + (1.0f - target[i]) * logf(1.0f - p));
            grad[i] = (p - target[i]) / (p * (1.0f - p)) * inv;   /* dL/dy */
        }
        return (float)(sum * inv);
    }

    /* MSE: L = mean((y - t)^2),  dL/dy = 2 (y - t) / n */
    for (int i = 0; i < n; i++) {
        float d  = y[i] - target[i];
        sum     += d * d;
        grad[i]  = 2.0f * d * inv;
    }
    return (float)(sum * inv);
}

float tk_bce_logits(const float *z, const float *target, float *dz, int n) {
    if (n <= 0) return 0.0f;
    const float inv = 1.0f / (float)n;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        const float t = target[i];
        /* log(1 + e^z) - t z, with e^-|z| so nothing overflows */
        const float e = expf(-fabsf(z[i]));
        sum += fmaxf(z[i], 0.0f) - z[i] * t + log1pf(e);
        const float p = z[i] >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
        dz[i] = (p - t) * inv;
    }
    return (float)(sum / n);
}
