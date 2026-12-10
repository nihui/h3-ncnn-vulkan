// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "video_io.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3
{
class Mp4VideoWriter
{
public:
    Mp4VideoWriter();
    ~Mp4VideoWriter();

    Mp4VideoWriter(const Mp4VideoWriter&) = delete;
    Mp4VideoWriter& operator=(const Mp4VideoWriter&) = delete;

    int open(const std::filesystem::path& path, int width, int height, int frames,
        int bitrate, MsmfCodecMode codec, MsmfEncoderMode encoder);
    int append_audio(const std::array<ncnn::Mat, 2>& audio, int clip_frames);
    int write_video(const ncnn::Mat& rgb);
    int finish();

private:
    struct Candidate
    {
        bool hevc;
        bool hardware;
    };

    struct Impl;
    std::unique_ptr<Impl> impl_;

    int try_open(const Candidate& candidate);
    int write_audio(uint64_t stop);
    void close_writer();
    void release_runtime();
    void cleanup();
};
}
