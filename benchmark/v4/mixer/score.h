#ifndef SQUISH_V4_SCORE_H
#define SQUISH_V4_SCORE_H
#include <stdint.h>

static inline uint32_t mixer_weight(int64_t score) {
    int64_t w = (score + 16) / 32;
    return w < 2 ? 2 : w > 3968 ? 3968 : (uint32_t)w;
}

static inline int64_t mixer_update(int64_t score, int32_t delta) {
    int64_t next = score + delta;
    return next < 0 ? 0 : next;
}
#endif
