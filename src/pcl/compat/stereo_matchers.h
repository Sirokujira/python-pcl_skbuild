// pcl::BlockBasedStereoMatching and pcl::AdaptiveCostSOStereoMatching with
// the filters that read outside the cost array corrected.
//
// doStereoRatioFilter looks for the second best cost with
// `std::min_element(acc, acc + dbest - 1)` and `(acc + dbest + 2, acc +
// maxdisp)`. When the best disparity is the first or one of the last two,
// one range ends before it starts and the search runs through memory until
// it crashes: ratio_filter=20 on a textured pair with max_disparity=10
// (1.11 through master). doStereoPeakFilter indexes with the -2 the ratio
// filter returns for a rejected pixel, and with neighbours that do not
// exist when there are fewer than 3 disparities. Both are inlined into a
// private virtual of each matcher, next to private members, so neither a
// subclass nor a specialisation can reach them; these are the two
// compute_impl()s copied onto pcl::GrayStereoMatching, with
//   - ratioFilter / peakFilter below in place of PCL's,
//   - the scanline pass started at `x_off + max_disp + 1`, the first
//     column with costs, where PCL starts it at `max_disp + 1`,
//   - std::vector for the arrays.
// Without those filters and with no x offset the maps are identical.
// PCL's licence follows.
/*
 * Software License Agreement (BSD License)
 *
 *  Point Cloud Library (PCL) - www.pointclouds.org
 *  Copyright (c) 2012-, Open Perception, Inc.
 *
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the copyright holder(s) nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 *
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <pcl/stereo/stereo_matching.h>

namespace pclcompat {

/// -2 when the best cost is not clearly below the best one that is not
/// its neighbour; `dbest` otherwise, or when there is no other.
template <typename T>
short ratioFilter(const std::vector<T>& acc, short dbest, T best, int ratio) {
    bool found = false;
    T second{};
    for (int d = 0; d < static_cast<int>(acc.size()); ++d) {
        if (std::abs(d - dbest) > 1 && (!found || acc[d] < second)) {
            second = acc[d];
            found = true;
        }
    }
    return found && best * 100 > (100 - ratio) * second ? short{-2} : dbest;
}

/// -4 when the costs two steps away rise by less than `peak` in all. A
/// side that does not exist counts as the other one, as in PCL.
template <typename T>
short peakFilter(const std::vector<T>& acc, short dbest, int peak) {
    const int n = static_cast<int>(acc.size());
    const int below = dbest - 2 >= 0 ? dbest - 2 : dbest + 2;
    const int above = dbest + 2 < n ? dbest + 2 : dbest - 2;
    if (dbest < 0 || below >= n || above < 0) {
        return dbest;
    }
    return (acc[below] - acc[dbest]) + (acc[above] - acc[dbest]) < peak ? short{-4} : dbest;
}

class GrayMatching : public pcl::GrayStereoMatching {
public:
    void setRadius(int radius) { radius_ = radius; }

    /// compute(), or throw when the window and the disparity range do not
    /// fit the image: PCL then writes past its arrays.
    void match(unsigned char* ref, unsigned char* trg, int width, int height) {
        const long long columns = 2LL * radius_ + 2 + max_disp_ + x_off_;
        const long long rows = 2LL * radius_ + 2;
        const long long least = is_pre_proc_ ? 10 : 1;  // its window is 9 x 9
        if (width < std::max(columns, least) || height < std::max(rows, least)) {
            throw std::invalid_argument(
                "the images are " + std::to_string(width) + " x " + std::to_string(height) +
                ", but this radius, max_disparity and x_offset need at least " +
                std::to_string(std::max(columns, least)) + " x " +
                std::to_string(std::max(rows, least)));
        }
        compute(ref, trg, width, height);
    }

protected:
    template <typename T>
    void store(int y, int x, const std::vector<T>& acc, short dbest, T best) {
        if (ratio_filter_ > 0) {
            dbest = ratioFilter(acc, dbest, best, ratio_filter_);
        }
        if (peak_filter_ > 0) {
            dbest = peakFilter(acc, dbest, peak_filter_);
        }
        disp_map_[y * width_ + x] = static_cast<short>(dbest * 16);
        if (dbest > 0 && dbest < max_disp_ - 1) {
            disp_map_[y * width_ + x] =
                computeStereoSubpixel(dbest, acc[dbest - 1], acc[dbest], acc[dbest + 1]);
        }
    }

    int radius_ = 1;
};

class BlockMatching : public GrayMatching {
protected:
    void compute_impl(unsigned char* ref, unsigned char* trg) override {
        const int n = radius_ * 2 + 1;
        const int first = max_disp_ + x_off_;
        std::vector<int> acc(max_disp_, 0);
        // v[x][d]: the cost of column x, summed over the window's rows
        std::vector<std::vector<int>> v(width_, std::vector<int>(max_disp_, 0));
        const auto cost = [&](int y, int x, int d) {
            return std::abs(ref[y * width_ + x] - trg[y * width_ + x - d - x_off_]);
        };

        for (int x = first; x < width_; ++x) {
            for (int d = 0; d < max_disp_; ++d) {
                for (int y = 0; y < n; ++y) {
                    v[x][d] += cost(y, x, d);
                }
            }
        }

        short dbest = 0;
        for (int y = radius_ + 1; y < height_ - radius_; ++y) {
            const auto slide = [&](int x, int d) {
                v[x][d] += cost(y + radius_, x, d) - cost(y - radius_ - 1, x, d);
            };
            for (int d = 0; d < max_disp_; ++d) {
                acc[d] = 0;
                for (int x = first; x < first + n; ++x) {
                    slide(x, d);
                    acc[d] += v[x][d];
                }
            }
            for (int x = first + radius_ + 1; x < width_ - radius_; ++x) {
                int best = std::numeric_limits<int>::max();
                for (int d = 0; d < max_disp_; ++d) {
                    slide(x + radius_, d);
                    acc[d] += v[x + radius_][d] - v[x - radius_ - 1][d];
                    if (acc[d] < best) {
                        best = acc[d];
                        dbest = static_cast<short>(d);
                    }
                }
                store(y, x, acc, dbest, best);
            }
        }
    }
};

class AdaptiveMatching : public GrayMatching {
public:
    void setGammaS(int gamma_s) { gamma_s_ = gamma_s; }
    void setGammaC(int gamma_c) { gamma_c_ = gamma_c; }
    void setSmoothWeak(int cost) { weak_ = static_cast<float>(cost); }
    void setSmoothStrong(int cost) { strong_ = static_cast<float>(cost); }

protected:
    using Costs = std::vector<std::vector<float>>;

    /// One scanline step: the path costs at `x` from those at `from`.
    void step(const Costs& acc, Costs& path, int x, int from) const {
        const std::vector<float>& prev = path[from];
        const float least = *std::min_element(prev.begin(), prev.end());
        for (int d = 0; d < max_disp_; ++d) {
            float cost = std::min(prev[d], least + strong_);
            if (d > 0) {
                cost = std::min(cost, prev[d - 1] + weak_);
            }
            if (d < max_disp_ - 1) {
                cost = std::min(cost, prev[d + 1] + weak_);
            }
            path[x][d] = acc[x][d] - least + cost;
        }
    }

    void compute_impl(unsigned char* ref, unsigned char* trg) override {
        const int first = x_off_ + max_disp_ + 1;
        Costs acc(width_, std::vector<float>(max_disp_, 0.f));
        Costs fwd = acc;
        Costs bck = acc;

        std::vector<float> ds(2 * radius_ + 1);
        for (int j = -radius_; j <= radius_; ++j) {
            ds[j + radius_] = static_cast<float>(std::exp(-std::abs(j) / gamma_s_));
        }
        float lut[256];
        for (int j = 0; j < 256; ++j) {
            lut[j] = static_cast<float>(std::exp(-j / gamma_c_));
        }
        std::vector<float> wl(2 * radius_ + 1);

        for (int y = radius_ + 1; y < height_ - radius_; ++y) {
            for (int x = first; x < width_; ++x) {
                for (int j = -radius_; j <= radius_; ++j) {
                    wl[j + radius_] =
                        lut[std::abs(ref[(y + j) * width_ + x] - ref[y * width_ + x])] *
                        ds[j + radius_];
                }
                for (int d = 0; d < max_disp_; ++d) {
                    float sumw = 0.f;
                    float num = 0.f;
                    const int u = x - d - x_off_;
                    for (int j = -radius_; j <= radius_; ++j) {
                        const float weight_r =
                            lut[std::abs(trg[(y + j) * width_ + u] - trg[y * width_ + u])] *
                            ds[j + radius_];
                        const int sad =
                            std::abs(ref[(y + j) * width_ + x] - trg[(y + j) * width_ + u]);
                        num += wl[j + radius_] * weight_r * static_cast<float>(sad);
                        sumw += wl[j + radius_] * weight_r;
                    }
                    acc[x][d] = num / sumw;
                }
            }

            fwd[first] = acc[first];
            for (int x = first + 1; x < width_; ++x) {
                step(acc, fwd, x, x - 1);
            }
            bck[width_ - 1] = acc[width_ - 1];
            for (int x = width_ - 2; x >= first; --x) {
                step(acc, bck, x, x + 1);
            }

            for (int x = first; x < width_; ++x) {
                float best = std::numeric_limits<float>::max();
                short dbest = 0;
                for (int d = 0; d < max_disp_; ++d) {
                    acc[x][d] = fwd[x][d] + bck[x][d];
                    if (acc[x][d] < best) {
                        best = acc[x][d];
                        dbest = static_cast<short>(d);
                    }
                }
                store(y, x, acc[x], dbest, best);
            }
        }
    }

private:
    double gamma_s_ = 15;
    double gamma_c_ = 25;
    float weak_ = 20;
    float strong_ = 100;
};

}  // namespace pclcompat
