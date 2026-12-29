#ifndef MANTISSA_INT8_H
#define MANTISSA_INT8_H

#include <stdint.h>
#include "tk_export.h"
#include "activations.h"

/* Dense layers with INT8 weights for inference, in every build whatever its storage
 * type: w = scale[row] * code, code in -127..127, the row's largest weight at 127
 * (symmetric per-channel quantization; Krishnamoorthi, 2018, arXiv:1806.08342). */

/* src: rows x n float32. dst: rows x n codes, scales: one per row. A row with a nan or
 * inf gets a nan scale, so that its output is nan. */
TK_API void tk_int8_quantize(const float *restrict src, int8_t *restrict dst,
                             float *restrict scales, int rows, int n);

/* y = act(W x + bias). x is quantized on the way in with one scale of its own, the sums
 * are exact integers. bias may be NULL. Returns 0 if there was no memory, else 1. */
TK_API int tk_int8_linear_forward(const int8_t *restrict W, const float *restrict scales,
                                  const float *restrict x, const float *restrict bias,
                                  float *restrict y, int out_dim, int in_dim,
                                  tk_activation_t act);

#endif
