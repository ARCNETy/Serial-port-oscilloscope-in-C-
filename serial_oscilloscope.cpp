/*
 * Serial Port Oscilloscope — C++
 * ================================
 * Real-time oscilloscope that reads data from an Arduino / any serial device
 * over USB and renders a live waveform + FFT spectrum using Dear ImGui +
 * ImPlot for rendering, and a cross-platform serial library.
 *
 * Features:
 *   • Multi-channel waveform display (up to 6 channels)
 *   • FFT spectrum analyser (Hann / Hamming / Blackman / Kaiser / Rectangular)
 *   • Rolling spectrogram (STFT heatmap)
 *   • Trigger (rising / falling edge, adjustable level)
 *   • Per-channel statistics (min, max, mean, RMS, std, dominant frequency)
 *   • XY / Lissajous mode (Ch1 vs Ch2)
 *   • CSV recording to disk
 *   • Simulation mode (no hardware needed)
 *   • Port / baud auto-detection
 *
 * Build dependencies (all header-only or single-file):
 *   - Dear ImGui       https://github.com/ocornut/imgui
 *   - ImPlot           https://github.com/epezent/implot
 *   - GLFW + OpenGL    (platform backend for ImGui)
 *   - serialib         https://github.com/imabot2/serialib   (single header)
 *   - KissFFT          https://github.com/mborgerding/kissfft (2 files)
 *
 * Quick-start build (Linux / macOS):
 *   g++ -std=c++17 -O2 -o oscilloscope serial_oscilloscope.cpp \
 *       imgui/*.cpp imgui/backends/imgui_impl_glfw.cpp          \
 *       imgui/backends/imgui_impl_opengl3.cpp                   \
 *       implot/implot.cpp implot/implot_items.cpp               \
 *       kiss_fft.c                                              \
 *       -lglfw -lGL -lpthread -ldl
 *
 * Windows (MSVC):
 *   See CMakeLists.txt in the repo for the full build recipe.
 *
 * Arduino sketch (paste onto your board):
 *   void setup() { Serial.begin(115200); }
 *   void loop()  {
 *       Serial.print(analogRead(A0)); Serial.print(',');
 *       Serial.print(analogRead(A1)); Serial.print(',');
 *       Serial.println(analogRead(A2));
 *       delayMicroseconds(500);   // ~2 kHz
 *   }
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// ── Third-party includes (adjust paths to match your project layout) ──────────
#include "imgui/imgui.h"
#include "imgui/backends/imgui_impl_glfw.h"
#include "imgui/backends/imgui_impl_opengl3.h"
#include "implot/implot.h"
#include "kiss_fft.h"

#ifdef _WIN32
#  include <windows.h>
#  include <setupapi.h>
#  define SERIAL_PLATFORM "Windows"
#else
#  include <dirent.h>
#  include <fcntl.h>
#  include <termios.h>
#  include <unistd.h>
#  define SERIAL_PLATFORM "POSIX"
#endif

#include <GLFW/glfw3.h>

// ─── Constants ────────────────────────────────────────────────────────────────

static constexpr int   MAX_CHANNELS  = 6;
static constexpr int   BUFFER_SIZE   = 8192;   // ring-buffer samples per channel
static constexpr int   FFT_SIZE      = 1024;
static constexpr int   SPECT_COLS    = 128;    // spectrogram time columns
static constexpr int   SPECT_ROWS    = FFT_SIZE / 2;
static constexpr float REF_VOLTAGE   = 5.0f;
static constexpr int   ADC_MAX       = 1023;

// ImGui colour helpers
static const ImVec4 CH_COLORS[MAX_CHANNELS] = {
    {0.298f, 0.686f, 0.510f, 1.0f},   // teal-green
    {0.216f, 0.541f, 0.871f, 1.0f},   // blue
    {0.961f, 0.651f, 0.137f, 1.0f},   // amber
    {0.886f, 0.294f, 0.290f, 1.0f},   // red
    {0.784f, 0.490f, 1.000f, 1.0f},   // violet
    {0.114f, 0.620f, 0.459f, 1.0f},   // dark teal
};

// ─── Ring buffer ──────────────────────────────────────────────────────────────

template <typename T>
class RingBuffer {
public:
    explicit RingBuffer(size_t cap) : _cap(cap), _buf(cap, T{}) {}

    void push(T val) {
        std::lock_guard<std::mutex> lk(_mtx);
        _buf[_head % _cap] = val;
        ++_head;
        if (_size < _cap) ++_size;
    }

    // Copy last `n` elements (oldest→newest) into `out`. Returns count copied.
    size_t get_last(T* out, size_t n) const {
        std::lock_guard<std::mutex> lk(_mtx);
        n = std::min(n, _size);
        for (size_t i = 0; i < n; ++i)
            out[i] = _buf[(_head - n + i) % _cap];
        return n;
    }

    size_t size() const { std::lock_guard<std::mutex> lk(_mtx); return _size; }

private:
    mutable std::mutex _mtx;
    size_t _cap, _head = 0, _size = 0;
    std::vector<T> _buf;
};

// ─── FFT helpers ──────────────────────────────────────────────────────────────

struct FftResult {
    std::vector<float> freqs;
    std::vector<float> magnitude_db;
};

enum class WindowType { Hann, Hamming, Blackman, Rectangular, Kaiser };

static std::vector<float> make_window(WindowType wt, int n, float beta = 8.6f) {
    std::vector<float> w(n);
    const double pi = M_PI;
    for (int i = 0; i < n; ++i) {
        double x = static_cast<double>(i) / (n - 1);
        switch (wt) {
        case WindowType::Hann:
            w[i] = static_cast<float>(0.5 * (1.0 - std::cos(2*pi*x)));
            break;
        case WindowType::Hamming:
            w[i] = static_cast<float>(0.54 - 0.46 * std::cos(2*pi*x));
            break;
        case WindowType::Blackman:
            w[i] = static_cast<float>(0.42 - 0.5*std::cos(2*pi*x)
                                           + 0.08*std::cos(4*pi*x));
            break;
        case WindowType::Kaiser: {
            // Approximate modified Bessel I0
            auto I0 = [](double z) {
                double s = 1.0, t = 1.0;
                for (int k = 1; k <= 25; ++k) {
                    t *= (z/2.0/k); t *= (z/2.0/k);
                    s += t;
                }
                return s;
            };
            double alpha = beta * std::sqrt(1.0 - (2*x-1)*(2*x-1));
            w[i] = static_cast<float>(I0(alpha) / I0(beta));
            break;
        }
        default: w[i] = 1.0f;
        }
    }
    return w;
}

static FftResult compute_fft(const float* data, int n, float fs,
                              WindowType wt = WindowType::Hann) {
    int N = FFT_SIZE;
    if (n < N) N = n;

    auto win   = make_window(wt, N);
    float cg   = 0.0f;
    for (float w : win) cg += w;
    if (cg < 1e-6f) cg = 1.0f;

    kiss_fft_cfg cfg = kiss_fft_alloc(N, 0, nullptr, nullptr);
    std::vector<kiss_fft_cpx> in_cpx(N), out_cpx(N);

    for (int i = 0; i < N; ++i) {
        in_cpx[i].r = data[n - N + i] * win[i];
        in_cpx[i].i = 0.0f;
    }
    kiss_fft(cfg, in_cpx.data(), out_cpx.data());
    kiss_fft_free(cfg);

    FftResult res;
    int half = N / 2;
    res.freqs.resize(half);
    res.magnitude_db.resize(half);

    for (int k = 0; k < half; ++k) {
        float re = out_cpx[k].r, im = out_cpx[k].i;
        float mag = 2.0f * std::sqrt(re*re + im*im) / cg;
        res.freqs[k]        = static_cast<float>(k) * fs / N;
        res.magnitude_db[k] = 20.0f * std::log10f(mag + 1e-12f);
    }
    return res;
}

// ─── Serial port abstraction ──────────────────────────────────────────────────

#ifdef _WIN32

struct SerialPort {
    HANDLE h = INVALID_HANDLE_VALUE;
    bool open(const std::string& port, int baud) {
        std::string full = "\\\\.\\" + port;
        h = CreateFileA(full.c_str(), GENERIC_READ | GENERIC_WRITE,
                        0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        DCB dcb{};
        dcb.DCBlength = sizeof(dcb);
        GetCommState(h, &dcb);
        dcb.BaudRate = baud;
        dcb.ByteSize = 8; dcb.StopBits = ONESTOPBIT; dcb.Parity = NOPARITY;
        if (!SetCommState(h, &dcb)) { CloseHandle(h); h = INVALID_HANDLE_VALUE; return false; }
        COMMTIMEOUTS to{};
        to.ReadIntervalTimeout         = 50;
        to.ReadTotalTimeoutConstant    = 50;
        to.ReadTotalTimeoutMultiplier  = 10;
        SetCommTimeouts(h, &to);
        return true;
    }
    bool is_open() const { return h != INVALID_HANDLE_VALUE; }
    void close() { if (is_open()) { CloseHandle(h); h = INVALID_HANDLE_VALUE; } }

    // Read one line (blocking up to timeout)
    std::optional<std::string> readline() {
        std::string line;
        char c;
        DWORD read;
        while (true) {
            if (!ReadFile(h, &c, 1, &read, nullptr) || read == 0) return std::nullopt;
            if (c == '\n') return line;
            if (c != '\r') line += c;
            if (line.size() > 256) return std::nullopt;
        }
    }

    static std::vector<std::string> list_ports() {
        std::vector<std::string> ports;
        char buf[1024];
        DWORD sz = QueryDosDeviceA(nullptr, buf, sizeof(buf));
        for (DWORD i = 0; i < sz; ) {
            std::string s(buf + i);
            if (s.substr(0,3) == "COM") ports.push_back(s);
            i += s.size() + 1;
        }
        std::sort(ports.begin(), ports.end());
        return ports;
    }
};

#else  // POSIX

struct SerialPort {
    int fd = -1;
    bool open(const std::string& port, int baud) {
        fd = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NDELAY);
        if (fd < 0) return false;
        fcntl(fd, F_SETFL, 0);
        struct termios tty{};
        tcgetattr(fd, &tty);

        auto set_baud = [&](speed_t sp){ cfsetispeed(&tty, sp); cfsetospeed(&tty, sp); };
        switch (baud) {
        case 9600:    set_baud(B9600);    break;
        case 19200:   set_baud(B19200);   break;
        case 38400:   set_baud(B38400);   break;
        case 57600:   set_baud(B57600);   break;
        case 115200:  set_baud(B115200);  break;
        case 230400:  set_baud(B230400);  break;
        default:      set_baud(B115200);  break;
        }
        tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
        tty.c_iflag &= ~IGNBRK;
        tty.c_lflag  = 0;
        tty.c_oflag  = 0;
        tty.c_cc[VMIN]  = 0;
        tty.c_cc[VTIME] = 5;   // 0.5 s read timeout
        tty.c_iflag &= ~(IXON | IXOFF | IXANY);
        tty.c_cflag |= (CLOCAL | CREAD);
        tty.c_cflag &= ~(PARENB | PARODD);
        tty.c_cflag &= ~CSTOPB;
        tty.c_cflag &= ~CRTSCTS;
        tcsetattr(fd, TCSANOW, &tty);
        return true;
    }
    bool is_open() const { return fd >= 0; }
    void close() { if (is_open()) { ::close(fd); fd = -1; } }

    std::optional<std::string> readline() {
        std::string line;
        char c;
        while (true) {
            int r = ::read(fd, &c, 1);
            if (r <= 0) return std::nullopt;
            if (c == '\n') return line;
            if (c != '\r') line += c;
            if (line.size() > 512) return std::nullopt;
        }
    }

    static std::vector<std::string> list_ports() {
        std::vector<std::string> ports;
        DIR* d = opendir("/dev");
        if (!d) return ports;
        struct dirent* e;
        while ((e = readdir(d))) {
            std::string n(e->d_name);
            if (n.rfind("ttyUSB",0)==0 || n.rfind("ttyACM",0)==0 ||
                n.rfind("ttyS",0)==0   || n.rfind("cu.usb",0)==0)
                ports.push_back("/dev/" + n);
        }
        closedir(d);
        std::sort(ports.begin(), ports.end());
        return ports;
    }
};
#endif

// ─── Line parser ──────────────────────────────────────────────────────────────

// Parses "512,301,128", "ch1:512,ch2:301", "3.14" → vector<float>
static std::vector<float> parse_line(const std::string& raw) {
    std::string line = raw;
    // Strip labels  "ch1:512" → "512"
    if (line.find(':') != std::string::npos) {
        std::string out;
        bool in_val = false;
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == ':') { in_val = true; continue; }
            if (line[i] == ',') { out += ','; in_val = false; continue; }
            if (in_val) out += line[i];
        }
        line = out;
    }
    // Replace semicolons
    for (char& c : line) if (c == ';') c = ',';

    std::vector<float> vals;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        try {
            float v = std::stof(tok);
            // If looks like raw ADC (0–1023), convert to volts
            if (v >= 0.0f && v <= static_cast<float>(ADC_MAX) &&
                tok.find('.') == std::string::npos)
                v = v * REF_VOLTAGE / ADC_MAX;
            vals.push_back(v);
        } catch (...) {}
    }
    return vals;
}

// ─── Simulator ────────────────────────────────────────────────────────────────

struct Simulator {
    double _t = 0.0;
    static constexpr double FS = 2000.0;
    static constexpr double DT = 1.0 / FS;

    std::string readline() {
        double t = _t; _t += DT;

        // ~500 µs sleep to pace output like real hardware
        std::this_thread::sleep_for(std::chrono::microseconds(480));

        float ch1 = 512 + 200*std::sin(2*M_PI*50*t)
                       +  60*std::sin(2*M_PI*150*t)
                       +  10*(float)rand()/RAND_MAX;
        float ch2 = 512 + 180*(0.6+0.4*std::sin(2*M_PI*0.5*t))
                             *std::sin(2*M_PI*120*t)
                       +   8*(float)rand()/RAND_MAX;
        // sawtooth approximation
        double phase = std::fmod(30*t, 1.0);
        float ch3 = 512 + 150*(2.0f*(float)phase - 1.0f)
                       +  15*(float)rand()/RAND_MAX;

        char buf[64];
        std::snprintf(buf, sizeof(buf), "%d,%d,%d",
            (int)std::clamp(ch1,0.f,1023.f),
            (int)std::clamp(ch2,0.f,1023.f),
            (int)std::clamp(ch3,0.f,1023.f));
        return std::string(buf) + "\n";
    }
};

// ─── Application state ────────────────────────────────────────────────────────

struct OscilloscopeApp {
    // Buffers
    std::array<RingBuffer<float>, MAX_CHANNELS> bufs{
        RingBuffer<float>(BUFFER_SIZE), RingBuffer<float>(BUFFER_SIZE),
        RingBuffer<float>(BUFFER_SIZE), RingBuffer<float>(BUFFER_SIZE),
        RingBuffer<float>(BUFFER_SIZE), RingBuffer<float>(BUFFER_SIZE)};

    // Serial
    SerialPort      serial_port;
    Simulator       simulator;
    bool            use_sim   = false;
    std::atomic_int n_channels{0};
    std::atomic<float> sample_rate{2000.0f};

    // Reader thread
    std::thread     reader_thread;
    std::atomic_bool stop_reader{false};

    // Oscilloscope params
    float timebase    = 0.05f;   // s/div
    float v_scale     = 5.0f;   // full scale V
    float trig_level  = 2.5f;   // V
    int   trig_edge   = 0;      // 0=Rising 1=Falling 2=Off
    bool  ch_enable[MAX_CHANNELS] = {true,false,false,false,false,false};
    WindowType win_type = WindowType::Hann;

    // Recording
    bool          recording = false;
    std::ofstream rec_file;
    std::mutex    rec_mtx;

    // Spectrogram
    float spect_buf[SPECT_ROWS][SPECT_COLS]{};
    int   spect_col = 0;

    // XY mode
    bool xy_mode = false;

    // Port UI
    std::vector<std::string> port_list;
    int   sel_port = 0;
    int   sel_baud = 4;   // index into BAUD_RATES
    static constexpr int BAUD_RATES[] = {9600,19200,38400,57600,115200,230400};
    char  status_msg[256] = "Not connected";

    // Display buffers (filled in render loop)
    float disp_t[BUFFER_SIZE]{};
    float disp_ch[MAX_CHANNELS][BUFFER_SIZE]{};
    int   disp_n[MAX_CHANNELS]{};

    // ── Serial reader thread ─────────────────────────────────────────────

    void start_reader() {
        stop_reader = false;
        reader_thread = std::thread([this] {
            // Rate estimation
            auto t_prev   = std::chrono::steady_clock::now();
            std::deque<float> rate_buf;

            while (!stop_reader) {
                std::string line;
                if (use_sim) {
                    line = simulator.readline();
                } else {
                    if (!serial_port.is_open()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        continue;
                    }
                    auto opt = serial_port.readline();
                    if (!opt) continue;
                    line = *opt;
                }

                auto vals = parse_line(line);
                if (vals.empty()) continue;

                // Update channel count
                int nc = std::min((int)vals.size(), MAX_CHANNELS);
                n_channels = std::max((int)n_channels, nc);
                for (int i = 0; i < nc; ++i)
                    bufs[i].push(vals[i]);

                // Estimate sample rate
                auto now = std::chrono::steady_clock::now();
                float dt = std::chrono::duration<float>(now - t_prev).count();
                t_prev   = now;
                if (dt > 0 && dt < 1.0f) {
                    rate_buf.push_back(1.0f / dt);
                    if (rate_buf.size() > 200) rate_buf.pop_front();
                    // Median
                    std::vector<float> tmp(rate_buf.begin(), rate_buf.end());
                    std::nth_element(tmp.begin(),
                                     tmp.begin() + tmp.size()/2, tmp.end());
                    sample_rate = tmp[tmp.size()/2];
                }

                // Record to CSV
                if (recording) {
                    std::lock_guard<std::mutex> lk(rec_mtx);
                    if (rec_file.is_open()) {
                        rec_file << std::fixed << std::setprecision(5);
                        auto epoch = std::chrono::duration<double>(
                            now.time_since_epoch()).count();
                        rec_file << epoch;
                        for (float v : vals) rec_file << ',' << v;
                        rec_file << '\n';
                    }
                }
            }
        });
    }

    void stop_reader_thread() {
        stop_reader = true;
        if (reader_thread.joinable()) reader_thread.join();
    }

    // ── Connection ────────────────────────────────────────────────────────

    void connect(const std::string& port, int baud) {
        stop_reader_thread();
        serial_port.close();
        use_sim = false;

        if (port.empty() || !serial_port.open(port, baud)) {
            std::snprintf(status_msg, sizeof(status_msg),
                "Failed to open %s — using simulation", port.c_str());
            use_sim = true;
            n_channels = 3;
            for (int i = 0; i < 3; ++i) ch_enable[i] = true;
        } else {
            std::snprintf(status_msg, sizeof(status_msg),
                "Connected: %s @ %d baud", port.c_str(), baud);
        }
        start_reader();
    }

    void start_simulation() {
        stop_reader_thread();
        serial_port.close();
        use_sim    = true;
        n_channels = 3;
        for (int i = 0; i < 3; ++i) ch_enable[i] = true;
        std::snprintf(status_msg, sizeof(status_msg), "Simulation mode");
        start_reader();
    }

    // ── Trigger ──────────────────────────────────────────────────────────

    // Returns index of first trigger crossing in `data[0..n)`, or 0.
    int find_trigger(const float* data, int n) const {
        if (trig_edge == 2 || n < 4) return 0;
        for (int i = 1; i < n - 1; ++i) {
            if (trig_edge == 0 && data[i-1] < trig_level && data[i] >= trig_level)
                return i;
            if (trig_edge == 1 && data[i-1] > trig_level && data[i] <= trig_level)
                return i;
        }
        return 0;
    }

    // ── Statistics ────────────────────────────────────────────────────────

    struct Stats {
        float mn, mx, mean, rms, std_dev, peak_freq;
    };
    Stats compute_stats(const float* data, int n, float fs) const {
        if (n == 0) return {};
        float sum = 0, sq = 0, mn = data[0], mx = data[0];
        for (int i = 0; i < n; ++i) {
            sum += data[i]; sq += data[i]*data[i];
            mn = std::min(mn, data[i]); mx = std::max(mx, data[i]);
        }
        float mean   = sum / n;
        float rms    = std::sqrt(sq / n);
        float var    = sq/n - mean*mean;
        float std_dv = var > 0 ? std::sqrt(var) : 0.0f;

        // Peak freq via FFT
        auto fft_res = compute_fft(data, n, fs, win_type);
        float pk_f = 0;
        float pk_m = -200;
        for (size_t k = 1; k < fft_res.freqs.size(); ++k) {
            if (fft_res.magnitude_db[k] > pk_m) {
                pk_m = fft_res.magnitude_db[k];
                pk_f = fft_res.freqs[k];
            }
        }
        return {mn, mx, mean, rms, std_dv, pk_f};
    }
};

// ─── Frequency formatter ──────────────────────────────────────────────────────

static std::string fmt_hz(float f) {
    char buf[32];
    if      (f >= 1e6f) std::snprintf(buf,sizeof(buf),"%.2f MHz", f/1e6f);
    else if (f >= 1e3f) std::snprintf(buf,sizeof(buf),"%.2f kHz", f/1e3f);
    else                std::snprintf(buf,sizeof(buf),"%.2f Hz",  f);
    return buf;
}

// ─── Spectrogram texture update ───────────────────────────────────────────────

// We store the spectrogram as a float[ROWS][COLS] and feed ImPlot a heatmap.

// ─── Main ─────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    // Parse args
    bool      arg_sim   = false;
    std::string arg_port;
    int       arg_baud  = 115200;

    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if      (a == "--simulate") arg_sim = true;
        else if (a == "--port" && i+1 < argc) arg_port = argv[++i];
        else if (a == "--baud" && i+1 < argc) arg_baud = std::atoi(argv[++i]);
        else if (a == "--list") {
            for (auto& p : SerialPort::list_ports())
                std::cout << p << '\n';
            return 0;
        }
        else if (a == "--sketch") {
            std::cout << R"(
// ── Arduino sketch ──────────────────────────────────────────────────
// Multi-channel (A0, A1, A2):
void setup() { Serial.begin(115200); }
void loop() {
    Serial.print(analogRead(A0)); Serial.print(',');
    Serial.print(analogRead(A1)); Serial.print(',');
    Serial.println(analogRead(A2));
    delayMicroseconds(500);  // ~2 kHz
}
)" << '\n';
            return 0;
        }
    }

    // ── Init GLFW + OpenGL ────────────────────────────────────────────────
    if (!glfwInit()) {
        std::cerr << "GLFW init failed\n";
        return 1;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif

    GLFWwindow* window = glfwCreateWindow(
        1400, 900, "Serial Oscilloscope — C++", nullptr, nullptr);
    if (!window) { glfwTerminate(); return 1; }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);   // vsync

    // ── Init ImGui ────────────────────────────────────────────────────────
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding  = 6.0f;
    style.FrameRounding   = 4.0f;
    style.GrabRounding    = 4.0f;
    style.Colors[ImGuiCol_WindowBg]     = ImVec4(0.07f,0.07f,0.10f,1.0f);
    style.Colors[ImGuiCol_FrameBg]      = ImVec4(0.10f,0.10f,0.14f,1.0f);
    style.Colors[ImGuiCol_PlotBg]       = ImVec4(0.05f,0.05f,0.08f,1.0f);
    style.Colors[ImGuiCol_SliderGrab]   = ImVec4(0.30f,0.68f,0.51f,1.0f);
    style.Colors[ImGuiCol_CheckMark]    = ImVec4(0.30f,0.68f,0.51f,1.0f);
    style.Colors[ImGuiCol_Button]       = ImVec4(0.14f,0.14f,0.20f,1.0f);
    style.Colors[ImGuiCol_ButtonHovered]= ImVec4(0.20f,0.20f,0.30f,1.0f);

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330 core");

    // ── App ───────────────────────────────────────────────────────────────
    OscilloscopeApp app;
    app.port_list = SerialPort::list_ports();

    if (arg_sim || arg_port.empty()) {
        app.start_simulation();
    } else {
        app.connect(arg_port, arg_baud);
    }

    // Working arrays
    static float disp_buf[MAX_CHANNELS][BUFFER_SIZE];
    static float fft_buf[BUFFER_SIZE];
    static float t_axis[BUFFER_SIZE];

    // ImPlot colourmap for spectrogram (magma-like)
    {
        ImVec4 magma[] = {
            {0.00f,0.00f,0.04f,1}, {0.17f,0.05f,0.28f,1},
            {0.42f,0.10f,0.42f,1}, {0.70f,0.15f,0.30f,1},
            {0.93f,0.38f,0.12f,1}, {0.99f,0.70f,0.38f,1},
            {1.00f,1.00f,0.90f,1},
        };
        ImPlot::AddColormap("Magma", magma, 7);
    }

    // ── Main loop ─────────────────────────────────────────────────────────
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        int win_w, win_h;
        glfwGetWindowSize(window, &win_w, &win_h);

        // ── Control panel (left sidebar) ───────────────────────────────
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize({280.0f, (float)win_h});
        ImGui::Begin("Controls", nullptr,
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse);

        // Port selection
        ImGui::SeparatorText("Serial Port");
        {
            std::vector<const char*> port_cstrs;
            for (auto& p : app.port_list) port_cstrs.push_back(p.c_str());
            if (!port_cstrs.empty())
                ImGui::Combo("Port", &app.sel_port,
                             port_cstrs.data(), (int)port_cstrs.size());

            static const char* baud_strs[] = {
                "9600","19200","38400","57600","115200","230400"};
            ImGui::Combo("Baud", &app.sel_baud, baud_strs, 6);

            if (ImGui::Button("Connect", {100,0}) && !app.port_list.empty()) {
                app.connect(app.port_list[app.sel_port],
                            OscilloscopeApp::BAUD_RATES[app.sel_baud]);
            }
            ImGui::SameLine();
            if (ImGui::Button("Simulate", {90,0}))
                app.start_simulation();

            if (ImGui::Button("Refresh ports", {120,0})) {
                app.port_list = SerialPort::list_ports();
                app.sel_port  = 0;
            }
        }
        ImGui::TextWrapped("%s", app.status_msg);

        // Oscilloscope settings
        ImGui::Spacing(); ImGui::SeparatorText("Oscilloscope");
        ImGui::SliderFloat("ms/div",    &app.timebase,  0.001f, 1.0f, "%.3f");
        ImGui::SliderFloat("V full",    &app.v_scale,   0.1f,   5.0f, "%.2f");
        ImGui::SliderFloat("Trig level",&app.trig_level, 0.0f,  5.0f, "%.2f");
        {
            static const char* edges[] = {"Rising","Falling","Off"};
            ImGui::Combo("Trig edge", &app.trig_edge, edges, 3);
        }

        // FFT window
        ImGui::Spacing(); ImGui::SeparatorText("FFT Window");
        {
            static const char* wins[] = {"Hann","Hamming","Blackman",
                                         "Rectangular","Kaiser"};
            int wt = (int)app.win_type;
            if (ImGui::Combo("Window", &wt, wins, 5))
                app.win_type = (WindowType)wt;
        }

        // Channel enable
        ImGui::Spacing(); ImGui::SeparatorText("Channels");
        int nc = app.n_channels;
        for (int i = 0; i < std::min(nc, MAX_CHANNELS); ++i) {
            char lbl[16];
            std::snprintf(lbl, sizeof(lbl), "Ch %d", i+1);
            ImGui::PushStyleColor(ImGuiCol_CheckMark,
                CH_COLORS[i % MAX_CHANNELS]);
            ImGui::Checkbox(lbl, &app.ch_enable[i]);
            ImGui::PopStyleColor();
            if (i < nc - 1) ImGui::SameLine();
        }

        // XY mode
        ImGui::Spacing(); ImGui::SeparatorText("Modes");
        ImGui::Checkbox("XY mode (Ch1 vs Ch2)", &app.xy_mode);

        // Recording
        ImGui::Spacing(); ImGui::SeparatorText("Recording");
        if (!app.recording) {
            if (ImGui::Button("⏺  Start recording", {180,0})) {
                auto now  = std::chrono::system_clock::now();
                auto tt   = std::chrono::system_clock::to_time_t(now);
                char fname[64];
                std::strftime(fname, sizeof(fname),
                              "serial_%Y%m%d_%H%M%S.csv", std::localtime(&tt));
                {
                    std::lock_guard<std::mutex> lk(app.rec_mtx);
                    app.rec_file.open(fname);
                    app.rec_file << "timestamp";
                    for (int i = 0; i < nc; ++i)
                        app.rec_file << ",ch" << (i+1);
                    app.rec_file << '\n';
                }
                app.recording = true;
                std::snprintf(app.status_msg, sizeof(app.status_msg),
                              "Recording → %s", fname);
            }
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button,{0.7f,0.1f,0.1f,1.0f});
            if (ImGui::Button("⏹  Stop recording", {180,0})) {
                app.recording = false;
                std::lock_guard<std::mutex> lk(app.rec_mtx);
                app.rec_file.close();
            }
            ImGui::PopStyleColor();
        }

        // Stats panel inside sidebar
        ImGui::Spacing(); ImGui::SeparatorText("Statistics");
        float fs = app.sample_rate;
        for (int ch = 0; ch < std::min(nc, MAX_CHANNELS); ++ch) {
            if (!app.ch_enable[ch]) continue;
            size_t n = app.bufs[ch].get_last(fft_buf, FFT_SIZE);
            if (n < 8) continue;
            auto st = app.compute_stats(fft_buf, (int)n, fs);
            ImGui::PushStyleColor(ImGuiCol_Text,
                CH_COLORS[ch % MAX_CHANNELS]);
            ImGui::Text("Ch%d  min=%.3f  max=%.3f", ch+1, st.mn, st.mx);
            ImGui::Text("     mean=%.3f  rms=%.3f  σ=%.3f",
                         st.mean, st.rms, st.std_dev);
            ImGui::Text("     peak=%s", fmt_hz(st.peak_freq).c_str());
            ImGui::PopStyleColor();
            ImGui::Separator();
        }
        ImGui::Text("fs ≈ %s  Nyq ≈ %s",
                    fmt_hz(fs).c_str(), fmt_hz(fs/2).c_str());

        ImGui::End();   // Controls

        // ── Right panel (plots) ────────────────────────────────────────
        float px = 285.0f, pw = (float)win_w - px - 5.0f;
        float ph = (float)win_h;

        // Prepare display data
        int    n_disp = (int)(app.timebase * 10 * fs);
        n_disp = std::max(8, std::min(n_disp, BUFFER_SIZE));
        for (int i = 0; i < n_disp; ++i)
            t_axis[i] = (float)i / fs;

        ImGui::SetNextWindowPos ({px, 0});
        ImGui::SetNextWindowSize({pw, ph * 0.42f});
        ImGui::Begin("Oscilloscope", nullptr,
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar);

        char scope_title[128];
        std::snprintf(scope_title, sizeof(scope_title),
            "Oscilloscope  %.1f ms/div  %.2f V full  trig %.2fV  fs≈%s",
            app.timebase*1000, app.v_scale, app.trig_level,
            fmt_hz(fs).c_str());

        ImPlot::SetNextAxesLimits(0, app.timebase*10,
                                   -app.v_scale/2, app.v_scale/2,
                                   ImGuiCond_Always);
        if (ImPlot::BeginPlot(scope_title, {-1, -1})) {
            ImPlot::SetupAxes("Time (s)", "Voltage (V)");

            int nc2 = app.n_channels;
            for (int ch = 0; ch < std::min(nc2, MAX_CHANNELS); ++ch) {
                if (!app.ch_enable[ch]) continue;
                size_t got = app.bufs[ch].get_last(disp_buf[ch], n_disp);
                if (got < 4) continue;

                // Trigger alignment on ch0
                int offset = 0;
                if (ch == 0) offset = app.find_trigger(disp_buf[ch], (int)got);

                int plot_n = (int)got - offset;
                if (plot_n < 2) continue;

                char lbl[16]; std::snprintf(lbl,sizeof(lbl),"Ch %d",ch+1);
                ImPlot::SetNextLineStyle(CH_COLORS[ch % MAX_CHANNELS], 1.5f);
                ImPlot::PlotLine(lbl,
                    t_axis, disp_buf[ch] + offset, plot_n);
            }
            // Trigger level annotation
            if (app.trig_edge < 2) {
                ImPlot::SetNextLineStyle({0.729f,0.502f,0.090f,0.8f}, 1.0f);
                float tx[2] = {0, app.timebase*10};
                float ty[2] = {app.trig_level, app.trig_level};
                ImPlot::PlotLine("Trigger", tx, ty, 2);
            }
            ImPlot::EndPlot();
        }
        ImGui::End();

        // FFT panel
        ImGui::SetNextWindowPos ({px, ph*0.42f});
        ImGui::SetNextWindowSize({pw*0.5f, ph*0.30f});
        ImGui::Begin("FFT", nullptr,
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar);

        if (ImPlot::BeginPlot("FFT Spectrum", {-1,-1})) {
            ImPlot::SetupAxes("Frequency (Hz)", "Magnitude (dB)");
            ImPlot::SetupAxisScale(ImAxis_X1, ImPlotScale_Log10);
            ImPlot::SetupAxesLimits(1, fs/2, -80, 20, ImGuiCond_Always);

            for (int ch = 0; ch < std::min(app.n_channels.load(), MAX_CHANNELS); ++ch) {
                if (!app.ch_enable[ch]) continue;
                size_t n = app.bufs[ch].get_last(fft_buf, FFT_SIZE);
                if (n < FFT_SIZE/2) continue;
                auto res = compute_fft(fft_buf, (int)n, fs, app.win_type);

                // Update spectrogram with ch0
                if (ch == 0) {
                    int col = app.spect_col % SPECT_COLS;
                    for (int r = 0; r < SPECT_ROWS && r < (int)res.magnitude_db.size(); ++r)
                        app.spect_buf[r][col] = res.magnitude_db[r];
                    app.spect_col++;
                }

                char lbl[16]; std::snprintf(lbl,sizeof(lbl),"Ch %d",ch+1);
                ImPlot::SetNextLineStyle(CH_COLORS[ch % MAX_CHANNELS], 1.0f);
                ImPlot::PlotLine(lbl,
                    res.freqs.data(), res.magnitude_db.data(),
                    (int)res.freqs.size());
            }
            ImPlot::EndPlot();
        }
        ImGui::End();

        // Spectrogram panel
        ImGui::SetNextWindowPos ({px + pw*0.5f, ph*0.42f});
        ImGui::SetNextWindowSize({pw*0.5f, ph*0.30f});
        ImGui::Begin("Spectrogram", nullptr,
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar);

        if (ImPlot::BeginPlot("Spectrogram (Ch 1)", {-1,-1})) {
            ImPlot::SetupAxes("Time →", "Frequency (Hz)");
            ImPlot::SetupAxesLimits(0, SPECT_COLS, 0, fs/2, ImGuiCond_Always);
            ImPlot::PushColormap("Magma");
            ImPlot::PlotHeatmap("##spect",
                &app.spect_buf[0][0], SPECT_ROWS, SPECT_COLS,
                -80.0, 0.0, nullptr,
                {0,0}, {(float)SPECT_COLS, fs/2});
            ImPlot::PopColormap();
            ImPlot::EndPlot();
        }
        ImGui::End();

        // XY / histogram panel
        ImGui::SetNextWindowPos ({px, ph*0.72f});
        ImGui::SetNextWindowSize({pw, ph*0.28f});
        ImGui::Begin("XY / Histogram", nullptr,
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar);

        if (app.xy_mode && app.n_channels >= 2) {
            // Lissajous
            static float xy1[BUFFER_SIZE], xy2[BUFFER_SIZE];
            size_t n1 = app.bufs[0].get_last(xy1, BUFFER_SIZE);
            size_t n2 = app.bufs[1].get_last(xy2, BUFFER_SIZE);
            int    nn = (int)std::min(n1, n2);
            if (ImPlot::BeginPlot("XY — Ch1 vs Ch2", {-1,-1})) {
                ImPlot::SetupAxes("Ch 1 (V)", "Ch 2 (V)");
                ImPlot::SetNextLineStyle(CH_COLORS[2], 1.0f);
                ImPlot::PlotScatter("Lissajous", xy1, xy2, nn);
                ImPlot::EndPlot();
            }
        } else {
            // Histogram of Ch1
            static float hist_buf[BUFFER_SIZE];
            size_t hn = app.bufs[0].get_last(hist_buf, BUFFER_SIZE);
            if (ImPlot::BeginPlot("Ch 1 Distribution", {-1,-1})) {
                ImPlot::SetupAxes("Voltage (V)", "Count");
                ImPlot::SetNextFillStyle(CH_COLORS[0], 0.6f);
                ImPlot::PlotHistogram("Ch1", hist_buf, (int)hn,
                                      60, 1.0, {-0.5, 5.5});
                ImPlot::EndPlot();
            }
        }
        ImGui::End();

        // ── Render ────────────────────────────────────────────────────
        ImGui::Render();
        int fb_w, fb_h;
        glfwGetFramebufferSize(window, &fb_w, &fb_h);
        glViewport(0, 0, fb_w, fb_h);
        glClearColor(0.05f, 0.05f, 0.08f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    // ── Cleanup ───────────────────────────────────────────────────────
    app.stop_reader_thread();
    app.serial_port.close();
    if (app.recording) {
        std::lock_guard<std::mutex> lk(app.rec_mtx);
        app.rec_file.close();
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
