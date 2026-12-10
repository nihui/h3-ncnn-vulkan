// SPDX-License-Identifier: Apache-2.0
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "mf_sink_writer.h"
#include "audio_io.h"
#include "h3_config.h"
#include "media_codec.h"


#include <windows.h>
#include <atlbase.h>
#include <codecapi.h>
#include <d3d11.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfobjects.h>
#include <mfreadwrite.h>
#include <mftransform.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>

namespace h3
{
namespace
{
std::mutex g_media_foundation_mutex;
int g_media_foundation_refs = 0;

HRESULT ensure_media_foundation()
{
    std::lock_guard<std::mutex> lock(g_media_foundation_mutex);
    if (g_media_foundation_refs > 0)
    {
        g_media_foundation_refs++;
        return S_OK;
    }
    const HRESULT hr = MFStartup(MF_VERSION, MFSTARTUP_FULL);
    if (SUCCEEDED(hr))
        g_media_foundation_refs = 1;
    return hr;
}

void release_media_foundation()
{
    std::lock_guard<std::mutex> lock(g_media_foundation_mutex);
    if (g_media_foundation_refs <= 0)
        return;
    if (--g_media_foundation_refs == 0)
        MFShutdown();
}

GUID encoder_subtype(bool hevc)
{
    return hevc ? MFVideoFormat_HEVC : MFVideoFormat_H264;
}

uint64_t media_hns(uint64_t index, int rate)
{
    constexpr uint64_t hns_per_second = 10000000;
    return index / rate * hns_per_second + index % rate * hns_per_second / rate;
}

bool has_video_encoder_mft(const GUID& subtype, bool hardware)
{
    MFT_REGISTER_TYPE_INFO input = { MFMediaType_Video, MFVideoFormat_NV12 };
    MFT_REGISTER_TYPE_INFO output = { MFMediaType_Video, subtype };
    const UINT32 flags = hardware
        ? MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_ASYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER
        : MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER;

    IMFActivate** activates = nullptr;
    UINT32 count = 0;
    if (FAILED(MFTEnumEx(MFT_CATEGORY_VIDEO_ENCODER, flags, &input, &output, &activates, &count)))
        return false;

    bool available = false;
    for (UINT32 i = 0; i < count && !available; i++)
    {
        if (!activates[i])
            continue;
        CComPtr<IMFTransform> transform;
        if (SUCCEEDED(activates[i]->ActivateObject(IID_PPV_ARGS(&transform))))
        {
            available = true;
            activates[i]->ShutdownObject();
        }
    }
    for (UINT32 i = 0; i < count; i++)
        if (activates[i])
            activates[i]->Release();
    CoTaskMemFree(activates);
    return available;
}

void fill_nv12(const uint8_t* rgb, int width, int height, uint8_t* nv12)
{
    const size_t plane = static_cast<size_t>(width) * height;
    for (int y = 0; y < height; y++)
    {
        const uint8_t* row = rgb + static_cast<size_t>(y) * width * 3;
        uint8_t* out = nv12 + static_cast<size_t>(y) * width;
        for (int x = 0; x < width; x++)
            out[x] = static_cast<uint8_t>(std::clamp(
                (47 * row[3 * x] + 157 * row[3 * x + 1] + 16 * row[3 * x + 2] + 128) / 256 + 16, 16, 235));
    }
    for (int y = 0; y < height; y += 2)
    {
        for (int x = 0; x < width; x += 2)
        {
            int r = 0, g = 0, b = 0;
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++)
                {
                    const auto pos = (static_cast<size_t>(y + dy) * width + x + dx) * 3;
                    r += rgb[pos];
                    g += rgb[pos + 1];
                    b += rgb[pos + 2];
                }
            const int u = std::clamp((128 * 1024 - 26 * r - 87 * g + 112 * b + 512) / 1024, 16, 240);
            const int v = std::clamp((128 * 1024 + 112 * r - 102 * g - 10 * b + 512) / 1024, 16, 240);
            uint8_t* out = nv12 + plane + static_cast<size_t>(y / 2) * width + x;
            out[0] = static_cast<uint8_t>(u);
            out[1] = static_cast<uint8_t>(v);
        }
    }
}

bool create_dxgid_device_manager(CComPtr<IMFDXGIDeviceManager>& manager)
{
    UINT reset_token = 0;
    CComPtr<IMFDXGIDeviceManager> created;
    if (FAILED(MFCreateDXGIDeviceManager(&reset_token, &created)))
        return false;

    CComPtr<ID3D11Device> device;
    D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
            D3D11_SDK_VERSION, &device, &level, nullptr)))
        return false;
    if (FAILED(created->ResetDevice(device.p, reset_token)))
        return false;
    manager = created;
    return true;
}

bool make_video_types(int width, int height, int bitrate, bool hevc,
    CComPtr<IMFMediaType>& input, CComPtr<IMFMediaType>& output, CComPtr<IMFAttributes>& config)
{
    if (FAILED(MFCreateMediaType(&input)) || FAILED(MFCreateMediaType(&output)))
        return false;

    if (FAILED(input->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video))
        || FAILED(input->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_NV12))
        || FAILED(MFSetAttributeSize(input.p, MF_MT_FRAME_SIZE, width, height))
        || FAILED(MFSetAttributeRatio(input.p, MF_MT_FRAME_RATE, kVideoFps, 1))
        || FAILED(MFSetAttributeRatio(input.p, MF_MT_PIXEL_ASPECT_RATIO, 1, 1))
        || FAILED(input->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive))
        || FAILED(input->SetUINT32(MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235))
        || FAILED(input->SetUINT32(MF_MT_YUV_MATRIX, MFVideoTransferMatrix_BT709)))
        return false;

    if (FAILED(output->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video))
        || FAILED(output->SetGUID(MF_MT_SUBTYPE, encoder_subtype(hevc)))
        || FAILED(MFSetAttributeSize(output.p, MF_MT_FRAME_SIZE, width, height))
        || FAILED(MFSetAttributeRatio(output.p, MF_MT_FRAME_RATE, kVideoFps, 1))
        || FAILED(MFSetAttributeRatio(output.p, MF_MT_PIXEL_ASPECT_RATIO, 1, 1))
        || FAILED(output->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive))
        || FAILED(output->SetUINT32(MF_MT_AVG_BITRATE, static_cast<UINT32>(bitrate)))
        || FAILED(output->SetUINT32(MF_MT_ALL_SAMPLES_INDEPENDENT, 0))
        || FAILED(output->SetUINT32(MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235))
        || FAILED(output->SetUINT32(MF_MT_YUV_MATRIX, MFVideoTransferMatrix_BT709)))
        return false;

    if (hevc)
    {
        if (FAILED(output->SetUINT32(MF_MT_VIDEO_PROFILE, eAVEncH265VProfile_Main_420_8)))
            return false;
    }
    else
    {
        if (FAILED(output->SetUINT32(MF_MT_VIDEO_PROFILE, eAVEncH264VProfile_Main))
            || FAILED(output->SetUINT32(MF_MT_MPEG2_PROFILE, eAVEncH264VProfile_Main)))
            return false;
    }

    if (FAILED(MFCreateAttributes(&config, 8)))
        return false;
    config->SetUINT32(CODECAPI_AVEncCommonMeanBitRate, static_cast<UINT32>(bitrate));
    config->SetUINT32(CODECAPI_AVEncCommonMaxBitRate, static_cast<UINT32>(bitrate));
    config->SetUINT32(CODECAPI_AVEncCommonRateControlMode, eAVEncCommonRateControlMode_UnconstrainedVBR);
    config->SetUINT32(CODECAPI_AVEncCommonLowLatency, 1);
    config->SetUINT32(CODECAPI_AVEncCommonRealTime, 1);
    config->SetUINT32(CODECAPI_AVEncMPVGOPSize, kVideoFps * 2);
    config->SetUINT32(CODECAPI_AVEncMPVDefaultBPictureCount, 0);
    input->SetUnknown(MF_SINK_WRITER_ENCODER_CONFIG, config.p);
    output->SetUnknown(MF_SINK_WRITER_ENCODER_CONFIG, config.p);
    return true;
}

bool make_audio_types(CComPtr<IMFMediaType>& input, CComPtr<IMFMediaType>& output, CComPtr<IMFAttributes>& config)
{
    constexpr UINT32 kRate = 48000;
    constexpr UINT32 kChannels = 2;
    constexpr UINT32 kBits = 16;
    constexpr UINT32 kBytesPerSecond = 128000 / 8;
    constexpr UINT32 kAacRawPayload = 0;
    constexpr UINT32 kAacLcProfileLevel = 0x29;

    if (FAILED(MFCreateMediaType(&input)) || FAILED(MFCreateMediaType(&output)))
        return false;

    if (FAILED(input->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio))
        || FAILED(input->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM))
        || FAILED(input->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, kRate))
        || FAILED(input->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, kChannels))
        || FAILED(input->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, kBits))
        || FAILED(input->SetUINT32(MF_MT_AUDIO_BLOCK_ALIGNMENT, kChannels * kBits / 8))
        || FAILED(input->SetUINT32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, kRate * kChannels * kBits / 8)))
        return false;

    if (FAILED(MFCreateAttributes(&config, 1)))
        return false;
    config->SetUINT32(CODECAPI_AVEncAudioMeanBitRate, 128000);
    if (FAILED(input->SetUnknown(MF_SINK_WRITER_ENCODER_CONFIG, config.p))
        || FAILED(output->SetUnknown(MF_SINK_WRITER_ENCODER_CONFIG, config.p)))
        return false;

    if (FAILED(output->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio))
        || FAILED(output->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_AAC))
        || FAILED(output->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, kRate))
        || FAILED(output->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, kChannels))
        || FAILED(output->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, kBits))
        || FAILED(output->SetUINT32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, kBytesPerSecond))
        || FAILED(output->SetUINT32(MF_MT_AAC_PAYLOAD_TYPE, kAacRawPayload))
        || FAILED(output->SetUINT32(MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, kAacLcProfileLevel)))
        return false;
    return true;
}

bool make_sample(const uint8_t* data, size_t size, uint64_t timestamp, uint64_t duration, CComPtr<IMFSample>& sample)
{
    CComPtr<IMFMediaBuffer> buffer;
    if (size > std::numeric_limits<DWORD>::max()
        || FAILED(MFCreateMemoryBuffer(static_cast<DWORD>(size), &buffer)))
        return false;

    uint8_t* target = nullptr;
    if (FAILED(buffer->Lock(&target, nullptr, nullptr)))
        return false;
    std::memcpy(target, data, size);
    buffer->Unlock();
    if (FAILED(buffer->SetCurrentLength(static_cast<DWORD>(size))))
        return false;

    CComPtr<IMFSample> created;
    if (FAILED(MFCreateSample(&created))
        || FAILED(created->AddBuffer(buffer.p))
        || FAILED(created->SetSampleTime(static_cast<LONGLONG>(timestamp)))
        || FAILED(created->SetSampleDuration(static_cast<LONGLONG>(duration))))
        return false;
    sample = created;
    return true;
}
}

struct Mp4VideoWriter::Impl
{
    CComPtr<IMFSinkWriter> writer;
    DWORD video_stream = 0;
    DWORD audio_stream = 0;
    std::filesystem::path output_file;
    std::filesystem::path destination;

    std::vector<uint8_t> nv12;
    std::array<std::vector<float>, 2> audio;
    size_t audio_pos = 0;
    size_t audio_offset = 0;
    int audio_frames = 0;
    int width = 0;
    int height = 0;
    int frames = 0;
    int bitrate = 4000000;
    int written = 0;
    bool com_initialized = false;
    bool mf_started = false;
};

Mp4VideoWriter::Mp4VideoWriter() : impl_(new Impl)
{
}

Mp4VideoWriter::~Mp4VideoWriter()
{
    cleanup();
}

int Mp4VideoWriter::open(const std::filesystem::path& path, int width, int height, int frames,
    int bitrate, MsmfCodecMode codec, MsmfEncoderMode encoder)
{
    if (width <= 0 || height <= 0 || width % 2 || height % 2 || frames <= 0 || bitrate <= 0)
        return VideoInvalidDimensions;

    cleanup();
    impl_->width = width;
    impl_->height = height;
    impl_->frames = frames;
    impl_->bitrate = bitrate;
    impl_->destination = path;

    std::error_code ec;
    if (!path.parent_path().empty())
        std::filesystem::create_directories(path.parent_path(), ec);
    if (ec)
        return VideoFileError;

    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    for (int attempt = 0; attempt < 8; attempt++)
    {
        auto directory = path;
        directory += ".tmp." + std::to_string(nonce) + "." + std::to_string(attempt);
        if (std::filesystem::create_directory(directory, ec))
        {
            impl_->output_file = directory / "video.mp4";
            break;
        }
        if (ec)
            return VideoFileError;
    }
    if (impl_->output_file.empty())
        return VideoFileError;

    const HRESULT com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(com) && com != RPC_E_CHANGED_MODE)
        return VideoEncoderUnavailable;
    impl_->com_initialized = com == S_OK;
    if (FAILED(ensure_media_foundation()))
    {
        release_runtime();
        return VideoEncoderUnavailable;
    }
    impl_->mf_started = true;

    impl_->nv12.resize(static_cast<size_t>(width) * height * 3 / 2);

    std::vector<Candidate> candidates;
    if (encoder != MsmfEncoderMode::Software)
    {
        if (codec != MsmfCodecMode::H264)
            candidates.push_back({ true, true });
        if (codec != MsmfCodecMode::H265)
            candidates.push_back({ false, true });
    }
    if (encoder != MsmfEncoderMode::Hardware)
    {
        if (codec != MsmfCodecMode::H264)
            candidates.push_back({ true, false });
        if (codec != MsmfCodecMode::H265)
            candidates.push_back({ false, false });
    }

    for (const auto& candidate : candidates)
    {
        close_writer();
        std::error_code remove_code;
        std::filesystem::remove(impl_->output_file, remove_code);
        const int status = try_open(candidate);
        if (status == VideoOk)
            return VideoOk;
    }
    release_runtime();
    return VideoEncoderUnavailable;
}

int Mp4VideoWriter::try_open(const Candidate& candidate)
{
    if (!has_video_encoder_mft(encoder_subtype(candidate.hevc), candidate.hardware))
        return VideoEncoderUnavailable;

    CComPtr<IMFDXGIDeviceManager> manager;
    if (candidate.hardware && !create_dxgid_device_manager(manager))
        return VideoEncoderUnavailable;

    CComPtr<IMFAttributes> attributes;
    if (FAILED(MFCreateAttributes(&attributes, 4)))
        return VideoEncoderUnavailable;
    attributes->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, candidate.hardware ? TRUE : FALSE);
    attributes->SetUINT32(MF_SINK_WRITER_DISABLE_THROTTLING, TRUE);
    if (candidate.hardware)
        attributes->SetUnknown(MF_SINK_WRITER_D3D_MANAGER, manager.p);

    CComPtr<IMFSinkWriter> writer;
    if (FAILED(MFCreateSinkWriterFromURL(impl_->output_file.c_str(), nullptr, attributes.p, &writer)))
        return VideoEncoderUnavailable;

    CComPtr<IMFMediaType> video_input, video_output, audio_input, audio_output;
    CComPtr<IMFAttributes> video_config, audio_config;
    if (!make_video_types(impl_->width, impl_->height, impl_->bitrate, candidate.hevc,
            video_input, video_output, video_config)
        || !make_audio_types(audio_input, audio_output, audio_config))
        return VideoEncoderUnavailable;

    DWORD video_stream = 0;
    DWORD audio_stream = 0;
    if (FAILED(writer->AddStream(video_output.p, &video_stream))
        || FAILED(writer->AddStream(audio_output.p, &audio_stream))
        || FAILED(writer->SetInputMediaType(video_stream, video_input.p, video_config.p))
        || FAILED(writer->SetInputMediaType(audio_stream, audio_input.p, audio_config.p))
        || FAILED(writer->BeginWriting()))
        return VideoEncoderUnavailable;

    impl_->writer = writer;
    impl_->video_stream = video_stream;
    impl_->audio_stream = audio_stream;
    return VideoOk;
}

int Mp4VideoWriter::append_audio(const std::array<ncnn::Mat, 2>& audio, int clip_frames)
{
    const bool skip_first = impl_->written != 0;
    if (impl_->audio_frames != impl_->written || clip_frames <= (skip_first ? 1 : 0)
        || clip_frames - skip_first > impl_->frames - impl_->written)
        return VideoInvalidFrame;
    if (audio[0].empty() || audio[1].empty() || audio[0].w != audio[1].w)
        return VideoInvalidAudio;

    constexpr int rate = 48000;
    const int end = impl_->written + (clip_frames - skip_first);
    const bool joined = skip_first || end != impl_->frames;
    const auto samples_between = [&](int sample_rate) -> size_t {
        return (uint64_t(end) * sample_rate / kVideoFps) - (uint64_t(impl_->written) * sample_rate / kVideoFps);
    };
    const size_t samples = samples_between(kAudioSampleRate);
    const size_t skip = skip_first ? kAudioSampleRate / kVideoFps : 0;
    if (static_cast<size_t>(audio[0].w) <= skip)
        return VideoInvalidAudio;
    const size_t available = std::min(samples, static_cast<size_t>(audio[0].w) - skip);
    for (const auto& channel : audio)
    {
        if (channel.dims != 1 || channel.elemsize != sizeof(float) || channel.elempack != 1)
            return VideoInvalidAudio;
        const auto* wave = static_cast<const float*>(channel.data) + skip;
        if (!std::all_of(wave, wave + available, [](float sample) { return std::isfinite(sample); }))
            return VideoInvalidAudio;
    }

    const size_t consumed = impl_->audio_pos - impl_->audio_offset;
    for (int c = 0; c < 2; c++)
    {
        const auto* wave = static_cast<const float*>(audio[c].data) + skip;
        std::vector<float> channel(wave, wave + available);
        if (joined)
        {
            const auto fade = std::min<size_t>(kAudioSampleRate / 200, available / 2);
            for (size_t i = 0; i < fade; i++)
            {
                const float gain = float(i) / fade;
                if (skip_first)
                    channel[i] *= gain;
                if (end != impl_->frames || available < samples)
                    channel[available - 1 - i] *= gain;
            }
            channel.resize(samples);
        }
        channel = resample_audio(channel, kAudioSampleRate, rate, std::numeric_limits<size_t>::max());
        if (joined)
            channel.resize(samples_between(rate));
        auto& queued = impl_->audio[c];
        queued.erase(queued.begin(), queued.begin() + consumed);
        queued.insert(queued.end(), channel.begin(), channel.end());
    }
    impl_->audio_offset = impl_->audio_pos;
    impl_->audio_frames = end;
    return write_audio(media_ns(impl_->written, kVideoFps));
}

int Mp4VideoWriter::write_audio(uint64_t stop)
{
    constexpr int rate = 48000;
    constexpr size_t chunk = 1024;
    const size_t end = impl_->audio_offset + impl_->audio[0].size();
    size_t stop_samples = end;
    if (stop != std::numeric_limits<uint64_t>::max())
    {
        const uint64_t limited = (stop / 10000000) * rate + (stop % 10000000) * rate / 10000000;
        stop_samples = static_cast<size_t>(std::min<uint64_t>(end, limited));
    }

    while (impl_->audio_pos < stop_samples && media_ns(impl_->audio_pos, rate) < stop)
    {
        const size_t count = std::min(chunk, stop_samples - impl_->audio_pos);
        if (!count)
            break;
        std::vector<uint8_t> bytes(count * 4);
        for (size_t i = 0; i < count; i++)
        {
            const size_t index = impl_->audio_pos - impl_->audio_offset + i;
            for (int c = 0; c < 2; c++)
            {
                const float value = impl_->audio[c][index];
                const float scaled = value < 0 ? value * 32768.f : value * 32767.f;
                const int sample = std::clamp(static_cast<int>(std::lround(scaled)), -32768, 32767);
                const uint16_t bits = static_cast<uint16_t>(static_cast<int16_t>(sample));
                bytes[i * 4 + c * 2] = static_cast<uint8_t>(bits);
                bytes[i * 4 + c * 2 + 1] = static_cast<uint8_t>(bits >> 8);
            }
        }
        CComPtr<IMFSample> sample;
        const uint64_t timestamp = media_hns(impl_->audio_pos, rate);
        const uint64_t duration = media_hns(impl_->audio_pos + count, rate) - timestamp;
        if (!make_sample(bytes.data(), bytes.size(), timestamp, duration, sample))
            return VideoAudioEncodingFailed;
        if (FAILED(impl_->writer->WriteSample(impl_->audio_stream, sample.p)))
            return VideoAudioEncodingFailed;
        impl_->audio_pos += count;
    }
    return VideoOk;
}

int Mp4VideoWriter::write_video(const ncnn::Mat& rgb)
{
    if (impl_->written >= impl_->audio_frames)
        return VideoInvalidFrame;
    if (rgb.dims != 2 || rgb.w != impl_->width || rgb.h != impl_->height || rgb.elemsize != 3
        || rgb.elempack != 3 || rgb.empty())
        return VideoInvalidFrame;

    fill_nv12(static_cast<const uint8_t*>(rgb.data), impl_->width, impl_->height, impl_->nv12.data());

    CComPtr<IMFSample> sample;
    const uint64_t timestamp = media_hns(impl_->written, kVideoFps);
    const uint64_t duration = media_hns(impl_->written + 1, kVideoFps) - timestamp;
    if (!make_sample(impl_->nv12.data(), impl_->nv12.size(), timestamp, duration, sample))
        return VideoAllocationFailed;
    if (FAILED(impl_->writer->WriteSample(impl_->video_stream, sample.p)))
        return VideoEncodingFailed;

    impl_->written++;
    return write_audio(media_ns(impl_->written, kVideoFps));
}

int Mp4VideoWriter::finish()
{
    if (impl_->written != impl_->frames)
        return VideoIncomplete;
    const int status = write_audio(std::numeric_limits<uint64_t>::max());
    if (status != VideoOk)
        return status;
    if (FAILED(impl_->writer->Finalize()))
        return VideoMuxingFailed;
    close_writer();

    std::error_code ec;
    std::filesystem::rename(impl_->output_file, impl_->destination, ec);
    return ec ? VideoFileError : VideoOk;
}

void Mp4VideoWriter::close_writer()
{
    impl_->writer.Release();
}

void Mp4VideoWriter::release_runtime()
{
    close_writer();
    if (impl_->mf_started)
    {
        release_media_foundation();
        impl_->mf_started = false;
    }
    if (impl_->com_initialized)
    {
        CoUninitialize();
        impl_->com_initialized = false;
    }
}

void Mp4VideoWriter::cleanup()
{
    release_runtime();
    if (!impl_->output_file.empty())
    {
        const auto directory = impl_->output_file.parent_path();
        if (directory.filename().string().find(".tmp.") != std::string::npos)
        {
            std::error_code ignored;
            std::filesystem::remove(impl_->output_file, ignored);
            std::filesystem::remove(directory, ignored);
        }
        impl_->output_file.clear();
    }
}
}
#endif
