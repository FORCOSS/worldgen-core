#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace {
constexpr float diagonal_inverse = 0.70710678118f;
constexpr std::array<int, 8> dy{-1, -1, -1, 0, 0, 1, 1, 1};
constexpr std::array<int, 8> dx{-1, 0, 1, -1, 1, -1, 0, 1};

template <typename Visit>
void neighbors(int i, int rows, int cols, Visit visit) {
    const int row = i / cols;
    const int col = i % cols;
    for (int d = 0; d < 8; ++d) {
        const int y = row + dy[d];
        const int x = col + dx[d];
        if (y >= 0 && y < rows && x >= 0 && x < cols) {
            visit(y * cols + x, dy[d] && dx[d] ? diagonal_inverse : 1.0f);
        }
    }
}

struct Front {
    float spill;
    int flat_distance;
    int cell;
};

struct Later {
    bool operator()(const Front& a, const Front& b) const {
        if (a.spill != b.spill) return a.spill > b.spill;
        if (a.flat_distance != b.flat_distance) return a.flat_distance > b.flat_distance;
        return a.cell > b.cell;
    }
};
}

extern "C" int drainage_solve(
    const float* height, int rows, int cols,
    const int32_t* stem, int stem_size,
    float* filled, int32_t* receiver, int32_t* order,
    int32_t* area, int32_t* outlet
) {
    try {
        const int count = rows * cols;
        std::fill_n(receiver, count, -2);
        std::fill_n(area, count, 1);
        std::vector<uint8_t> settled(count, 0);
        std::priority_queue<Front, std::vector<Front>, Later> front;
        int position = 0;

        auto push_root = [&](int i, int downstream) {
            filled[i] = height[i];
            receiver[i] = downstream;
            front.push({height[i], 0, i});
        };
        // Stem receivers are immutable. Treat each stem sample as a flood
        // seed, then put the directed reach before all tributaries in the DAG.
        for (int k = stem_size - 1; k >= 0; --k) {
            const int i = stem[k];
            push_root(i, k == stem_size - 1 ? -1 : stem[k + 1]);
            order[position++] = i;
            settled[i] = 2;
        }
        for (int i = 0; i < count; ++i) {
            if (i / cols != 0 && i / cols != rows - 1 &&
                i % cols != 0 && i % cols != cols - 1) continue;
            if (settled[i] != 2) push_root(i, -1);
        }
        while (!front.empty()) {
            const Front next = front.top();
            front.pop();
            const int i = next.cell;
            if (settled[i] != 2) {
                int best = receiver[i];
                float grade = 0.0f;
                float raw_grade = 0.0f;
                if (best >= 0) {
                    neighbors(i, rows, cols, [&](int j, float inverse_length) {
                        if (settled[j] != 1 && settled[j] != 3) return;
                        const float slope = (filled[i] - filled[j]) * inverse_length;
                        const float raw = (height[i] - height[j]) * inverse_length;
                        if (slope > grade || (slope == grade && raw > raw_grade)) {
                            best = j;
                            grade = slope;
                            raw_grade = raw;
                        }
                    });
                }
                receiver[i] = best;
                order[position++] = i;
                settled[i] = 1;
            } else {
                settled[i] = 3;
            }
            neighbors(i, rows, cols, [&](int j, float) {
                if (receiver[j] != -2) return;
                const float spill = std::max(height[j], filled[i]);
                const int flat = spill == filled[i] ? next.flat_distance + 1 : 0;
                receiver[j] = i;
                filled[j] = spill;
                front.push({spill, flat, j});
            });
        }
        if (position != count) return 1;

        for (int p = 0; p < count; ++p) {
            const int i = order[p];
            const int j = receiver[i];
            outlet[i] = j < 0 ? i : outlet[j];
        }
        for (int p = count - 1; p >= 0; --p) {
            const int i = order[p];
            const int j = receiver[i];
            if (j >= 0) area[j] += area[i];
        }
        return 0;
    } catch (...) {
        return 2;
    }
}

extern "C" void drainage_metrics(
    const float* height, const int32_t* receiver, const int32_t* order,
    const uint8_t* channel, int count, int cols, float spacing,
    float* distance, float* hand
) {
    for (int p = 0; p < count; ++p) {
        const int i = order[p];
        const int j = receiver[i];
        if (channel[i] > 0) {
            distance[i] = 0.0f;
            hand[i] = 0.0f;
        } else if (j < 0 || !std::isfinite(distance[j])) {
            distance[i] = std::numeric_limits<float>::infinity();
            hand[i] = std::numeric_limits<float>::infinity();
        } else {
            const bool diagonal = i / cols != j / cols && i % cols != j % cols;
            distance[i] = distance[j] + spacing / (diagonal ? diagonal_inverse : 1.0f);
            hand[i] = hand[j] + (height[i] - height[j]);
        }
    }
}

extern "C" double drainage_sediment(
    const float* height, const float* filled, const int32_t* receiver,
    const int32_t* order, const uint8_t* channel, const float* cut,
    const float* deposit_capacity, int rows, int cols, float* deposit
) {
    try {
        const int count = rows * cols;
        std::vector<double> load(count, 0.0);
        double exported = 0.0;
        for (int p = count - 1; p >= 0; --p) {
            const int i = order[p];
            const int j = receiver[i];
            double moving = load[i] + cut[i];
            if (moving <= 0.0) continue;

            // Deposit a bounded fraction beside a low-grade reach. The
            // bed and deeper ponding contours stay free of artificial sills.
            if (j >= 0 && channel[i] >= 2 && filled[i] - height[i] - cut[i] < 0.25f) {
                const bool diagonal = i / cols != j / cols && i % cols != j % cols;
                const float drop = (height[i] - height[j]) *
                    (diagonal ? diagonal_inverse : 1.0f);
                if (drop >= 0.0f && drop < 1.2f) {
                    constexpr int radius = 4;
                    double overbank = moving * 0.07 * (1.0 - drop / 1.2);
                    for (int dy = -radius; dy <= radius; ++dy) {
                        const int y = i / cols + dy;
                        if (y < 0 || y >= rows) continue;
                        for (int dx = -radius; dx <= radius; ++dx) {
                            const int x = i % cols + dx;
                            if (x < 0 || x >= cols || dx * dx + dy * dy > radius * radius) continue;
                            const int k = y * cols + x;
                            if (channel[k] || height[k] <= height[i] ||
                                height[k] > height[i] + 4.0f || cut[k] > 0.35f) continue;
                            const double space = deposit_capacity[k] - deposit[k];
                            if (space <= 0.0 || overbank <= 0.0) continue;
                            const double available = std::min(space, overbank);
                            const float top = height[k] + deposit[k];
                            float next = top + static_cast<float>(available);
                            if (next - top > available) next = std::nextafter(next, top);
                            overbank -= next - top;
                            moving -= next - top;
                            deposit[k] = next - height[k];
                        }
                    }
                }
            }

            if (j < 0) {
                exported += moving;
            } else {
                load[j] += moving;
            }
        }
        return exported;
    } catch (...) {
        return -1.0;
    }
}

extern "C" void drainage_profile(
    const float* height, const float* filled, const int32_t* receiver,
    const int32_t* order, const uint8_t* channel, const float* max_cut,
    int count, float* center_cut
) {
    for (int p = count - 1; p >= 0; --p) {
        const int i = order[p];
        const int j = receiver[i];
        if (j < 0 || !channel[i] || !channel[j] || max_cut[j] <= 0.0f ||
            filled[j] - height[j] > 0.75f) continue;
        const float needed = height[j] - height[i] + center_cut[i] + 0.006f;
        center_cut[j] = std::max(center_cut[j], std::min(max_cut[j], needed));
    }
}

extern "C" void drainage_ownership(
    const float* fill, const int32_t* receiver, const int32_t* order,
    const int32_t* stem, int stem_size, int count, float maximum_fill,
    int32_t* owner
) {
    std::fill_n(owner, count, -1);
    for (int i = 0; i < stem_size; ++i) owner[stem[i]] = i;
    for (int p = stem_size; p < count; ++p) {
        const int i = order[p];
        const int j = receiver[i];
        if (fill[i] > maximum_fill) {
            owner[i] = -2;
        } else if (j >= 0) {
            owner[i] = owner[j];
        }
    }
}
