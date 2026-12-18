// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>

#if defined(_WIN32) && !defined(_OPENMP)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#endif

namespace h3
{
struct Bf16PackLayout
{
    int n, k, sg_n, sg_k, wg_n;
};

inline bool bf16_pack_shape(int N, int K, const Bf16PackLayout& tile, int& width, int& height)
{
    if (N <= 0 || K <= 0 || tile.n <= 0 || tile.k <= 0 || tile.sg_n <= 0 || tile.sg_k <= 0 || tile.wg_n <= 0)
        return false;
    if (tile.n > INT_MAX / tile.sg_n / tile.wg_n)
        return false;

    const int block = tile.n * tile.sg_n * tile.wg_n;
    const int rows = 1 + (N - 1) / block;
    const int kk = 1 + (K - 1) / tile.k;
    // Keep the padded weight count representable by ncnn's int indices.
    if (kk > INT_MAX / rows / block / tile.k)
        return false;

    width = block * tile.k * kk;
    height = rows;
    return true;
}

namespace detail
{
inline void transpose_bf16_tile(const unsigned short* src, unsigned short* dst, int K, int n, int k)
{
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    if (n % 8 == 0 && k % 8 == 0)
    {
        for (int j = 0; j < n; j += 8)
        {
            for (int i = 0; i < k; i += 8)
            {
                // Interleave pairs, then groups of four and eight source rows.
                __m128i pairs[8], quads[8];
                for (int r = 0; r < 8; r += 2)
                {
                    const auto* p = src + (j + r) * K + i;
                    const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                    const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + K));
                    pairs[r] = _mm_unpacklo_epi16(a, b);
                    pairs[r + 1] = _mm_unpackhi_epi16(a, b);
                }
                for (int r = 0; r < 8; r += 4)
                {
                    quads[r] = _mm_unpacklo_epi32(pairs[r], pairs[r + 2]);
                    quads[r + 1] = _mm_unpackhi_epi32(pairs[r], pairs[r + 2]);
                    quads[r + 2] = _mm_unpacklo_epi32(pairs[r + 1], pairs[r + 3]);
                    quads[r + 3] = _mm_unpackhi_epi32(pairs[r + 1], pairs[r + 3]);
                }
                for (int r = 0; r < 4; ++r)
                {
                    auto* p = dst + (i + 2 * r) * n + j;
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm_unpacklo_epi64(quads[r], quads[r + 4]));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(p + n), _mm_unpackhi_epi64(quads[r], quads[r + 4]));
                }
            }
        }
        return;
    }
#endif
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < k; ++i)
            dst[i * n + j] = src[j * K + i];
}
}

inline void pack_bf16_rows(const unsigned short* data, unsigned short* dst, int N, int K, const Bf16PackLayout& tile,
    int width, int first, int last, int banks)
{
    const int block = tile.n * tile.sg_n * tile.wg_n;
    const int kk = 1 + (K - 1) / tile.k;
    for (int bn = first; bn < last; ++bn)
    {
        auto* out = dst + bn * width;
        for (int k = 0; k < kk;)
        {
            // gemm_cm walks leftover K tiles one at a time, even when several remain.
            const int group = kk - k >= tile.sg_k ? tile.sg_k : 1;
            for (int wn = 0; wn < tile.wg_n; ++wn)
            {
                for (int zk = 0; zk < group; ++zk)
                {
                    const int k0 = (k + zk) * tile.k;
                    // FFN interleaves its up and gate banks at each K step.
                    for (int bank = 0; bank < banks; ++bank)
                    {
                        const auto* src = data + size_t(bank) * N * K;
                        for (int zn = 0; zn < tile.sg_n; ++zn)
                        {
                            const int n0 = bn * block + (wn * tile.sg_n + zn) * tile.n;
                            if (n0 + tile.n <= N && k0 + tile.k <= K)
                                detail::transpose_bf16_tile(src + n0 * K + k0, out, K, tile.n, tile.k);
                            else
                            {
                                std::fill_n(out, tile.n * tile.k, 0);
                                for (int j = 0; j < tile.n && n0 + j < N; ++j)
                                    for (int i = 0; i < tile.k && k0 + i < K; ++i)
                                        out[i * tile.n + j] = src[(n0 + j) * K + k0 + i];
                            }
                            out += tile.n * tile.k;
                        }
                    }
                }
            }
            k += group;
        }
    }
}

// Keep whole output rows together. Avoid spawning a worker for less than 4 MiB of output.
inline void pack_bf16_transposed(const unsigned short* src, unsigned short* dst, int N, int K,
    const Bf16PackLayout& tile, int threads, int banks = 1)
{
    int width, height;
    if (!bf16_pack_shape(N, K, tile, width, height) || banks <= 0 || banks > INT_MAX / (width * height))
        return;
    width *= banks;
    const int chunks = width * height / (2 * 1024 * 1024);
    const int workers = std::max(1, std::min({ 4, threads, height, chunks }));
    if (workers == 1)
        return pack_bf16_rows(src, dst, N, K, tile, width, 0, height, banks);
    const auto pack = [&](int worker) {
        const int first = int(1LL * height * worker / workers);
        const int last = int(1LL * height * (worker + 1) / workers);
        pack_bf16_rows(src, dst, N, K, tile, width, first, last, banks);
    };
#if defined(_WIN32) && !defined(_OPENMP)
    // Use the system pool when the Windows build has no OpenMP runtime.
    struct Job
    {
        const decltype(pack)& run;
        LONG next = 0;
        static void CALLBACK submit(PTP_CALLBACK_INSTANCE, void* context, PTP_WORK)
        {
            auto& job = *static_cast<Job*>(context);
            job.run(InterlockedIncrement(&job.next));
        }
    } job { pack };
    PTP_WORK work = CreateThreadpoolWork(Job::submit, &job, nullptr);
    if (work)
    {
        for (int i = 1; i < workers; ++i)
            SubmitThreadpoolWork(work);
        pack(0);
        WaitForThreadpoolWorkCallbacks(work, FALSE);
        CloseThreadpoolWork(work);
        return;
    }
#endif
#if _OPENMP
#pragma omp parallel for num_threads(workers)
#endif
    for (int i = 0; i < workers; ++i)
        pack(i);
}
}
