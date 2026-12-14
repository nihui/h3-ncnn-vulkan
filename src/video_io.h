// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mat.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace h3
{
enum class VideoFormat
{
    Unknown,
    WebM,
    Matroska,
    MP4
};

enum class MsmfCodecMode
{
    Auto,
    H264,
    H265
};

enum class MsmfEncoderMode
{
    Auto,
    Software,
    Hardware
};

struct MediaWriterOptions
{
    int bitrate = 4000000;
    MsmfCodecMode codec = MsmfCodecMode::Auto;
    MsmfEncoderMode encoder = MsmfEncoderMode::Auto;
};

enum VideoStatus
{
    VideoOk = 0,
    VideoUnsupportedFormat = -1,
    VideoInvalidDimensions = -2,
    VideoInvalidAudio = -3,
    VideoInvalidFrame = -4,
    VideoClosed = -5,
    VideoIncomplete = -6,
    VideoAllocationFailed = -7,
    VideoFileError = -8,
    VideoEncodingFailed = -9,
    VideoAudioEncodingFailed = -10,
    VideoMuxingFailed = -11,
    VideoEncoderUnavailable = -12
};

VideoFormat video_output_format(const std::string& path);
const char* video_error_message(int status);

using PrepareVideoFrame = std::function<ncnn::Mat(std::string&, const ncnn::Mat&)>;
bool load_video_frames(std::string& error, const std::string& path, int max_frames, uint64_t ram_budget,
    const PrepareVideoFrame& prepare, std::vector<ncnn::Mat>& frames);

class WebmVideoWriter;
#if defined(_WIN32)
class Mp4VideoWriter;
#endif

class MediaWriter
{
public:
    MediaWriter();
    ~MediaWriter();

    int open(const std::string& path, int width, int height, int frames,
        const MediaWriterOptions& options = {});
    int append_audio(const std::array<ncnn::Mat, 2>& audio, int clip_frames);
    int write_video(const ncnn::Mat& rgb);
    int finish();

private:
    std::unique_ptr<WebmVideoWriter> writer_;
#if defined(_WIN32)
    std::unique_ptr<Mp4VideoWriter> mp4_writer_;
#endif
};
}
