// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <cpu.h>
#include <datareader.h>

#include <immintrin.h>
#include <io.h>
#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace h3
{
namespace
{
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
static bool
check_bf16_stream(const unsigned short* p, int count)
{
    // MOVNTDQA can read a write-combined mapping a cache line at a time.
    _mm_mfence();
    const __m256i zero = _mm256_setzero_si256();
    __m256i bad = zero;
    while (count >= 16)
    {
        const __m256i v = _mm256_stream_load_si256((__m256i*)p);
        const __m256i mag = _mm256_and_si256(v, _mm256_set1_epi16(0x7fff));
        const __m256i sub
            = _mm256_and_si256(_mm256_cmpgt_epi16(mag, zero), _mm256_cmpgt_epi16(_mm256_set1_epi16(128), mag));
        bad = _mm256_or_si256(bad, _mm256_or_si256(sub, _mm256_cmpgt_epi16(mag, _mm256_set1_epi16(0x7f7f))));
        p += 16;
        count -= 16;
    }

    if (!_mm256_testz_si256(bad, bad))
        return true;
    for (int i = 0; i < count; i++)
    {
        const unsigned mag = p[i] & 0x7fff;
        if ((mag > 0 && mag < 0x80) || mag >= 0x7f80)
            return true;
    }
    return false;
}

// Requests own neither the file cursor nor the destination. Always drain
// outstanding reads before releasing a buffer or retrying through stdio.
template <int depth> class WeightReadQueue
{
public:
    explicit WeightReadQueue(FILE* source)
    {
        HANDLE handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(source)));
        file_ = ReOpenFile(handle, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING);
        FILE_STORAGE_INFO storage;
        FILE_ALIGNMENT_INFO device;
        if (file_ == INVALID_HANDLE_VALUE
            || !GetFileInformationByHandleEx(file_, FileStorageInfo, &storage, sizeof(storage))
            || !GetFileInformationByHandleEx(file_, FileAlignmentInfo, &device, sizeof(device)))
            return;
        const DWORD size = std::max(storage.LogicalBytesPerSector, storage.PhysicalBytesPerSectorForPerformance);
        if (storage.LogicalBytesPerSector && size % storage.LogicalBytesPerSector == 0)
        {
            sector = size;
            alignment = device.AlignmentRequirement;
        }
    }

    WeightReadQueue(const WeightReadQueue&) = delete;
    WeightReadQueue& operator=(const WeightReadQueue&) = delete;

    ~WeightReadQueue()
    {
        drain();
        for (auto& request : requests_)
        {
            if (request.hEvent)
                CloseHandle(request.hEvent);
        }
        if (file_ != INVALID_HANDLE_VALUE)
            CloseHandle(file_);
    }

    void drain()
    {
        if (!pending())
            return;
        CancelIoEx(file_, nullptr);
        while (pending())
        {
            DWORD bytes;
            GetOverlappedResult(file_, &requests_[completed_++ % depth], &bytes, TRUE);
        }
    }

    int pending() const
    {
        return int(issued_ - completed_);
    }

    bool submit(uint64_t offset, void* dst, DWORD size)
    {
        if (pending() == depth || !sector || (reinterpret_cast<uintptr_t>(dst) & alignment) || offset % sector
            || size % sector)
            return false;
        OVERLAPPED& request = requests_[issued_ % depth];
        if (!request.hEvent)
            request.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!request.hEvent)
            return false;
        request.Offset = DWORD(offset);
        request.OffsetHigh = DWORD(offset >> 32);
        if (!ReadFile(file_, dst, size, nullptr, &request) && GetLastError() != ERROR_IO_PENDING)
            return false;
        issued_++;
        return true;
    }

    bool wait(DWORD expected)
    {
        DWORD bytes;
        if (!pending() || !GetOverlappedResult(file_, &requests_[completed_ % depth], &bytes, TRUE))
            return false;
        completed_++;
        return bytes == expected;
    }

    DWORD sector = 0;
    DWORD alignment = 0;

private:
    HANDLE file_;
    OVERLAPPED requests_[depth] {};
    uint64_t issued_ = 0;
    uint64_t completed_ = 0;
};

// Keep the next file blocks in flight while the current projection is
// being packed or uploaded. ModelBin and the BF16 reader share one cursor.
class Bf16ReadAhead final : public ncnn::DataReader
{
public:
    static constexpr int depth = 8;
    static constexpr DWORD block = 8 * 1024 * 1024;
    static constexpr size_t capacity = size_t(depth) * block;

    explicit Bf16ReadAhead(FILE* file)
        : file_(file)
        , queue_(file)
    {
        const int64_t size = _filelengthi64(_fileno(file));
        if (size <= 0 || !queue_.sector || block % queue_.sector)
            return;
        size_ = size;
        data_ = static_cast<unsigned char*>(VirtualAlloc(nullptr, capacity, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    }

    ~Bf16ReadAhead()
    {
        queue_.drain();
        if (data_)
            VirtualFree(data_, 0, MEM_RELEASE);
    }

    size_t read(void* dst, size_t size) const override
    {
        auto* out = static_cast<unsigned char*>(dst);
        if (!data_ || fallback_)
            return std::fread(out, 1, size, file_);

        size_t done = 0;
        while (done < size && pos_ < size_)
        {
            if (pos_ % block == 0 && !advance())
            {
                queue_.drain();
                if (_fseeki64(file_, int64_t(pos_), SEEK_SET))
                    return done;
                fallback_ = true;
                return done + std::fread(out + done, 1, size - done, file_);
            }
            const size_t n = std::min({ size - done, size_t(size_ - pos_), size_t(block - pos_ % block) });
            std::memcpy(out + done, data_ + pos_ % capacity, n);
            pos_ += n;
            done += n;
        }
        return done;
    }

private:
    bool advance() const
    {
        while (next_ < size_ && queue_.pending() < depth)
        {
            // Windows returns only the valid bytes for the final sector.
            if (!queue_.submit(next_, data_ + next_ % capacity, block))
                return false;
            next_ += block;
        }
        return queue_.wait(DWORD(std::min<uint64_t>(block, size_ - pos_)));
    }

    FILE* file_;
    mutable WeightReadQueue<depth> queue_;
    unsigned char* data_ = nullptr;
    uint64_t size_ = 0;
    mutable uint64_t next_ = 0;
    mutable uint64_t pos_ = 0;
    mutable bool fallback_ = false;
};

// The stdio cursor handles unaligned edges of a write-combined weight.
class Bf16Stream
{
public:
    explicit Bf16Stream(FILE* file)
        : source_(file)
        , queue_(file)
    {
    }

    // Zero leaves the stdio cursor at the payload for the portable reader.
    int read(unsigned short* dst, int count, bool& exceptional)
    {
        const int64_t offset = _ftelli64(source_);
        const DWORD sector = queue_.sector;
        if (offset < 0 || offset % 2 || !sector || sector % 32 || (block * 2) % sector)
            return 0;

        const int head = int((sector - offset % sector) % sector) / 2;
        const int unit = int(sector / 2);
        if (count < head + unit || (reinterpret_cast<uintptr_t>(dst + head) & queue_.alignment)
            || ((block * 2) & queue_.alignment))
            return 0;

        const int body = (count - head) / unit * unit;
        const int tail = count - head - body;
        if (head && std::fread(dst, 2, head, source_) != size_t(head))
            return -1;
        if (!read_blocks(offset + head * 2, dst, head, body, exceptional))
            return _fseeki64(source_, offset, SEEK_SET) ? -1 : 0;
        if (_fseeki64(source_, int64_t(body) * 2, SEEK_CUR)
            || (tail && std::fread(dst + head + body, 2, tail, source_) != size_t(tail)))
            return -1;
        exceptional |= check_bf16_stream(dst + body, head + tail);
        return 1;
    }

private:
    bool read_blocks(uint64_t offset, unsigned short* dst, int head, int count, bool& exceptional)
    {
        int next = 0;
        for (int pos = 0; pos < count;)
        {
            while (next < count && queue_.pending() < depth)
            {
                const int n = std::min(count - next, block);
                if (!queue_.submit(offset + uint64_t(next) * 2, dst + head + next, n * 2))
                    return false;
                next += n;
            }

            const int n = std::min(count - pos, block);
            if (!queue_.wait(n * 2))
                return false;
            // Check aligned vectors, lagging the file reads by head elements.
            // The last head elements are checked together with the tail.
            exceptional |= check_bf16_stream(dst + pos, n);
            pos += n;
        }
        return true;
    }

    static constexpr int block = 4 * 1024 * 1024 / sizeof(unsigned short);
    static constexpr int depth = 4;
    FILE* source_;
    WeightReadQueue<depth> queue_;
};
}
}
