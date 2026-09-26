/* Subject finder (sharp_subject_rgb): placeholder. The experiment branches (subj-*) replace this file
 * with a CPU subject finder; tools/subject/ holds the test set, the driver and the evaluation. */
#include "internal.h"

extern "C" SHARP_API int sharp_subject_rgb(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                           const int box[4], sharp_subject *out, uint8_t *mask) {
    if (!rgb || !box || !out || width <= 0 || height <= 0 || stride < 3 * (ptrdiff_t)width)
        return SHARP_E_ARG;
    *out = sharp_subject{};
    (void)mask;
    return SHARP_E_ARG;
}
