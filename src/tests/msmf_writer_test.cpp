// SPDX-License-Identifier: Apache-2.0
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "mf_sink_writer.h"
#include "video_io.h"

#include <windows.h>
#include <atlbase.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>

#include <mat.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace
{
constexpr int kWidth = 384;
constexpr int kHeight = 256;
constexpr int kFrameRate = 24;
constexpr int kAudioRate = 32000;

struct TempDirectory
{
    std::filesystem::path path;
    bool preserve = false;

    explicit TempDirectory(const std::filesystem::path& output_root = {})
    {
        if (output_root.empty())
        {
            const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
            path = std::filesystem::temp_directory_path() / ("h3-msmf-test-" + std::to_string(nonce));
        }
        else
        {
            path = output_root;
            preserve = true;
        }
        std::error_code ec;
        std::filesystem::create_directories(path, ec);
        if (ec)
            path.clear();
    }

    ~TempDirectory()
    {
        if (!preserve && !path.empty())
        {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    }
};

bool make_frame(ncnn::Mat& frame, int index)
{
    frame = ncnn::Mat(kWidth, kHeight, (size_t)3, 3);
    if (frame.empty())
        return false;
    static constexpr uint8_t bars[8][3] = {
        {235, 40, 40}, {235, 210, 40}, {40, 210, 80}, {40, 210, 210},
        {40, 70, 235}, {210, 50, 210}, {235, 235, 235}, {35, 35, 35}
    };
    const int cx = (index * 9) % (kWidth - 70) + 35;
    const int cy = kHeight / 2 + static_cast<int>(42.0 * std::sin(index * 0.22));
    auto* pixels = static_cast<uint8_t*>(frame.data);
    for (int y = 0; y < kHeight; y++)
        for (int x = 0; x < kWidth; x++)
        {
            const size_t pos = (static_cast<size_t>(y) * kWidth + x) * 3;
            const int bar = x * 8 / kWidth;
            const bool stripe = ((x / 20 + y / 20 + index / 2) & 1) != 0;
            for (int c = 0; c < 3; c++)
                pixels[pos + c] = stripe ? static_cast<uint8_t>(bars[bar][c] * 3 / 4) : bars[bar][c];
            const int dx = x - cx, dy = y - cy;
            if (dx * dx + dy * dy < 34 * 34)
                pixels[pos] = pixels[pos + 1] = pixels[pos + 2] = 255;
            if (std::abs(y - ((index * 11) % kHeight)) <= 2)
                pixels[pos] = pixels[pos + 1] = pixels[pos + 2] = 0;
        }
    return true;
}

bool make_audio(int frames, float amplitude, std::array<ncnn::Mat, 2>& audio)
{
    const int samples = frames * kAudioRate / kFrameRate;
    if (samples <= 0)
        return false;
    for (int c = 0; c < 2; c++)
    {
        audio[c] = ncnn::Mat(samples);
        if (audio[c].empty())
            return false;
        auto* wave = static_cast<float*>(audio[c].data);
        for (int i = 0; i < samples; i++)
        {
            const double phase = 6.28318530717958647692 * 220.0 * i / kAudioRate;
            wave[i] = amplitude * static_cast<float>(std::sin(phase * (c ? 1.5 : 1.0)));
        }
    }
    return true;
}

uint32_t read_be32(const std::vector<uint8_t>& bytes, size_t offset)
{
    if (offset + 4 > bytes.size())
        return 0;
    return (uint32_t(bytes[offset]) << 24) | (uint32_t(bytes[offset + 1]) << 16)
        | (uint32_t(bytes[offset + 2]) << 8) | uint32_t(bytes[offset + 3]);
}

uint64_t read_be64(const std::vector<uint8_t>& bytes, size_t offset)
{
    return (uint64_t(read_be32(bytes, offset)) << 32) | read_be32(bytes, offset + 4);
}

size_t find_tag(const std::vector<uint8_t>& bytes, const char* tag)
{
    const std::string needle(tag);
    if (needle.size() != 4)
        return std::string::npos;
    for (size_t i = 0; i + 4 <= bytes.size(); i++)
        if (bytes[i] == uint8_t(needle[0]) && bytes[i + 1] == uint8_t(needle[1])
            && bytes[i + 2] == uint8_t(needle[2]) && bytes[i + 3] == uint8_t(needle[3]))
            return i;
    return std::string::npos;
}

bool contains_tag(const std::vector<uint8_t>& bytes, const char* tag)
{
    return find_tag(bytes, tag) != std::string::npos;
}

double movie_duration(const std::vector<uint8_t>& bytes)
{
    const size_t mvhd = find_tag(bytes, "mvhd");
    if (mvhd == std::string::npos || mvhd + 32 > bytes.size())
        return 0;
    const uint8_t version = bytes[mvhd + 4];
    const uint32_t timescale = read_be32(bytes, mvhd + (version == 1 ? 24 : 16));
    const uint64_t duration = version == 1 ? read_be64(bytes, mvhd + 28) : read_be32(bytes, mvhd + 20);
    return timescale ? double(duration) / timescale : 0;
}

int decoded_audio_peak(const std::filesystem::path& path)
{
    if (FAILED(MFStartup(MF_VERSION, MFSTARTUP_FULL)))
        return -1;

    int peak = -1;
    {
        CComPtr<IMFSourceReader> reader;
        CComPtr<IMFMediaType> type;
        if (SUCCEEDED(MFCreateSourceReaderFromURL(path.c_str(), nullptr, &reader))
            && SUCCEEDED(MFCreateMediaType(&type)))
        {
            type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
            type->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM);
            type->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, 48000);
            type->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, 2);
            type->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
            type->SetUINT32(MF_MT_AUDIO_BLOCK_ALIGNMENT, 4);
            type->SetUINT32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, 192000);
            if (SUCCEEDED(reader->SetCurrentMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_AUDIO_STREAM), nullptr, type)))
            {
                peak = 0;
                DWORD flags = 0;
                LONGLONG timestamp = 0;
                for (int i = 0; i < 20; i++)
                {
                    CComPtr<IMFSample> sample;
                    if (FAILED(reader->ReadSample(static_cast<DWORD>(MF_SOURCE_READER_FIRST_AUDIO_STREAM), 0, nullptr, &flags,
                            &timestamp, &sample))
                        || !sample)
                        break;
                    CComPtr<IMFMediaBuffer> buffer;
                    if (FAILED(sample->ConvertToContiguousBuffer(&buffer)) || !buffer)
                        break;
                    BYTE* bytes = nullptr;
                    DWORD length = 0;
                    if (FAILED(buffer->Lock(&bytes, nullptr, &length)) || !length)
                        break;
                    for (DWORD j = 0; j + 1 < length; j += 2)
                    {
                        const int value = static_cast<int16_t>(uint16_t(bytes[j]) | (uint16_t(bytes[j + 1]) << 8));
                        peak = std::max(peak, value < 0 ? -value : value);
                    }
                    buffer->Unlock();
                }
            }
        }
        reader.Release();
        type.Release();
    }
    MFShutdown();
    return peak;
}

bool check_output(const std::filesystem::path& path, int frames, bool require_h264)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
    {
        std::fprintf(stderr, "missing output: %s\n", path.string().c_str());
        return false;
    }
    const auto size = input.tellg();
    if (size < 1024)
    {
        std::fprintf(stderr, "output too small: %lld bytes\n", (long long)size);
        return false;
    }
    input.seekg(0);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    input.read(reinterpret_cast<char*>(bytes.data()), size);
    if (!input)
        return false;

    const bool hevc = contains_tag(bytes, "hvc1") || contains_tag(bytes, "hev1");
    const bool h264 = contains_tag(bytes, "avc1") || contains_tag(bytes, "avc3");
    const bool aac = contains_tag(bytes, "mp4a");
    if (!aac || (!hevc && !h264) || (require_h264 && !h264))
    {
        std::fprintf(stderr, "unexpected codec tags: hevc=%d h264=%d aac=%d\n", hevc, h264, aac);
        return false;
    }
    const double expected = double(frames) / kFrameRate;
    const double actual = movie_duration(bytes);
    if (std::fabs(actual - expected) > 0.08)
    {
        std::fprintf(stderr, "unexpected duration: expected %.6f actual %.6f\n", expected, actual);
        return false;
    }
    const int peak = decoded_audio_peak(path);
    if (peak <= 100)
    {
        std::fprintf(stderr, "decoded audio is silent: peak=%d\n", peak);
        return false;
    }
    std::printf("ok: %s, video=%s, audio=aac(peak=%d), duration=%.6f\n", path.filename().string().c_str(),
        hevc ? "hevc" : "h264", peak, actual);
    return true;
}

bool run_case(const char* name, h3::MsmfCodecMode codec, h3::MsmfEncoderMode encoder,
    const std::vector<int>& clips, bool require_h264, const std::filesystem::path& output_root = {})
{
    TempDirectory directory(output_root);
    if (directory.path.empty())
    {
        std::fprintf(stderr, "cannot create temporary directory\n");
        return false;
    }
    int frames = 0;
    for (int clip : clips)
        frames += clip;
    frames -= static_cast<int>(clips.size()) - 1;

    ncnn::Mat frame;
    if (!make_frame(frame, 0))
        return false;
    h3::Mp4VideoWriter writer;
    const auto path = directory.path / (std::string(name) + ".mp4");
    int status = writer.open(path, kWidth, kHeight, frames, 4000000, codec, encoder);
    if (status != h3::VideoOk)
    {
        std::fprintf(stderr, "%s: open failed: %d\n", name, status);
        return false;
    }

    int written = 0;
    for (size_t clip_index = 0; clip_index < clips.size(); clip_index++)
    {
        std::array<ncnn::Mat, 2> audio;
        if (!make_audio(clips[clip_index], clip_index ? 0.2f : 0.1f, audio))
            return false;
        status = writer.append_audio(audio, clips[clip_index]);
        if (status != h3::VideoOk)
        {
            std::fprintf(stderr, "%s: append_audio(%zu) failed: %d\n", name, clip_index, status);
            return false;
        }
        const int frames_to_write = clips[clip_index] - (clip_index ? 1 : 0);
        for (int i = 0; i < frames_to_write; i++, written++)
        {
            if (!make_frame(frame, written))
                return false;
            status = writer.write_video(frame);
            if (status != h3::VideoOk)
            {
                std::fprintf(stderr, "%s: write_video(%d) failed: %d\n", name, written, status);
                return false;
            }
        }
    }
    status = writer.finish();
    if (status != h3::VideoOk)
    {
        std::fprintf(stderr, "%s: finish failed: %d\n", name, status);
        return false;
    }
    return check_output(path, frames, require_h264);
}
}

int main(int argc, char** argv)
{
    std::filesystem::path output_root;
    for (int i = 1; i < argc; i++)
        if (std::string(argv[i]) == "--keep")
            output_root = std::filesystem::current_path() / "results" / "msmf-test";

    if (!run_case("auto", h3::MsmfCodecMode::Auto, h3::MsmfEncoderMode::Auto, { 13 }, false, output_root)
        || !run_case("h264", h3::MsmfCodecMode::H264, h3::MsmfEncoderMode::Auto, { 13 }, true, output_root)
        || !run_case("h264-software", h3::MsmfCodecMode::H264, h3::MsmfEncoderMode::Software, { 13 }, true, output_root)
        || !run_case("joined", h3::MsmfCodecMode::Auto, h3::MsmfEncoderMode::Auto, { 13, 10 }, false, output_root))
        return 1;
    if (!output_root.empty())
        std::printf("kept test videos in %s\n", output_root.string().c_str());
    std::printf("MSMF writer test passed\n");
    return 0;
}
