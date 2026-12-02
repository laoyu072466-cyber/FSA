#include <cstddef>
#include <cstdint>
#include <vector>

// Weighted Mann–Whitney on fixed ordered scores. left/right bound the tied
// negative block for each positive. Question multiplicities weight both sides.
extern "C" void question_auc(const std::int16_t* weights, std::size_t draws,
    std::size_t n_questions, const std::int32_t* positive, std::size_t n_positive,
    const std::int32_t* negative, std::size_t n_negative, const std::int32_t* left,
    const std::int32_t* right, double* result) {
    std::vector<std::int32_t> cumulative(n_negative + 1, 0);
    for (std::size_t b = 0; b < draws; ++b) {
        const auto* w = weights + b * n_questions;
        for (std::size_t i = 0; i < n_negative; ++i) {
            cumulative[i + 1] = cumulative[i] + w[negative[i]];
        }
        std::int64_t twice_wins = 0;
        std::int64_t positives = 0;
        for (std::size_t i = 0; i < n_positive; ++i) {
            const auto count = w[positive[i]];
            positives += count;
            twice_wins += std::int64_t(count) * (cumulative[left[i]] + cumulative[right[i]]);
        }
        const auto total = 2 * positives * cumulative.back();
        result[b] = total == 0 ? __builtin_nan("") : double(twice_wins) / double(total);
    }
}
