#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#undef near
#undef far

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

using Mat = std::array<float, 16>;
using Vec = std::array<float, 3>;
using Pair = std::array<float, 2>;
using Quat = std::array<float, 4>;
using Range = std::array<int64_t, 2>;
using Tone = std::array<uint8_t, 4>;

constexpr float ZERO = 0.0f, HALF = 0.5f, ONE = 1.0f, TWO = 2.0f, UNIT = 0x1p-32f, WHITE = 255.0f;
constexpr float SIXTIETH = 1.0f / 60.0f, PI_F = 3.14159265358979f;
constexpr Mat IDENTITY{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
constexpr Vec ORIGIN{0, 0, 0}, WHOLE{1, 1, 1}, AXIS_X{1, 0, 0}, AXIS_Y{0, 1, 0};
const char* const AXES[] = {"x", "y", "z"};

struct Raised {};
struct Fault {
    const char* message;
};

using Unary = float(__cdecl*)(float);
using Binary = float(__cdecl*)(float, float);
Unary sine_of, cosine_of, log_of, arc_of, sinh_of, cosh_of, arcsine_of, log10_of, exp_of, arctan_of, exp2_of;
Binary power_of, remainder_of, arctangent_of;

float bits(uint32_t word) {
    float value;
    std::memcpy(&value, &word, sizeof value);
    return value;
}

uint32_t raw(float value) {
    uint32_t word;
    std::memcpy(&word, &value, sizeof word);
    return word;
}

const float NOTHING = bits(0x7fc00000u);

uint32_t half_of(float value, bool quiet = true) {
    const uint32_t word = raw(value), sign = word >> 16 & 0x8000, exponent = word >> 23 & 0xff,
                   mantissa = word & 0x7fffff;
    if (exponent < 0x71) return exponent < 0x66 ? 0 : (mantissa | 0x800000) >> (0x71 - exponent) >> 13 | sign;
    if (exponent == 0xff && mantissa) return mantissa >> 13 | sign | (uint32_t)(quiet && mantissa < 0x2000) | 0x7c00;
    if (exponent >= 0x8f) return sign | 0x7c00;
    return mantissa >> 13 | (exponent - 0x70) << 10 | sign;
}

class Ref {
public:
    explicit Ref(PyObject* held) : object(held) {
        if (!held) throw Raised{};
    }
    Ref(const Ref&) = delete;
    Ref& operator=(const Ref&) = delete;
    ~Ref() { Py_DECREF(object); }
    PyObject* object;
};

double checked(double value) {
    if (value == -1.0 && PyErr_Occurred()) throw Raised{};
    return value;
}

int64_t whole(PyObject* object) {
    const long long value = PyLong_AsLongLong(object);
    if (value == -1 && PyErr_Occurred()) throw Raised{};
    return value;
}

struct Values {
    PyObject* dict;

    bool present() const { return dict != Py_None; }
    PyObject* entry(const char* key) const {
        PyObject* held = PyDict_GetItemString(dict, key);
        if (!held) {
            PyErr_SetString(PyExc_KeyError, key);
            throw Raised{};
        }
        return held;
    }
    double number(const char* key, Py_ssize_t side = 0) const {
        const Ref item(PySequence_GetItem(entry(key), side));
        return checked(PyFloat_AsDouble(item.object));
    }
    float real(const char* key, Py_ssize_t side = 0) const { return (float)number(key, side); }
    int64_t integer(const char* key, Py_ssize_t side = 0) const {
        const Ref item(PySequence_GetItem(entry(key), side));
        return whole(item.object);
    }
    bool on(const char* key) const {
        const Ref item(PySequence_GetItem(entry(key), 0));
        const int truth = PyObject_IsTrue(item.object);
        if (truth < 0) throw Raised{};
        return truth;
    }
    Pair span(const char* key) const { return {real(key, 0), real(key, 1)}; }
    Vec vector(const char* key) const { return {real(key, 0), real(key, 1), real(key, 2)}; }
    Range range(const char* key) const { return {integer(key, 0), integer(key, 1)}; }
    Py_ssize_t size(const char* key) const {
        const Py_ssize_t out = PySequence_Size(entry(key));
        if (out < 0) throw Raised{};
        return out;
    }
    Tone tone(const char* key) const {
        const Ref item(PySequence_GetItem(entry(key), 0));
        Tone out;
        for (Py_ssize_t at = 0; at < 4; ++at) {
            const Ref part(PySequence_GetItem(item.object, at));
            out[at] = (uint8_t)whole(part.object);
        }
        return out;
    }
    std::string text(const char* key) const {
        const Ref item(PySequence_GetItem(entry(key), 0));
        if (item.object == Py_None) return {};
        const char* text = PyUnicode_AsUTF8(item.object);
        if (!text) throw Raised{};
        return text;
    }
    float constant(const char* key) const { return (float)checked(PyFloat_AsDouble(entry(key))); }
};

uint32_t xorshift(uint32_t value) {
    value ^= value << 13;
    value ^= value >> 17;
    return value ^ (value << 5);
}

struct Random {
    uint32_t state;
    uint32_t next() { return state = xorshift(state); }
};

Random salted(uint32_t salt, uint32_t seed, uint32_t state, uint32_t extra) {
    return {xorshift(seed + xorshift(state + salt + extra))};
}

float real(Random& random) { return (float)random.next() * UNIT; }
float spread(Random& random) { return (float)random.next() * UNIT * TWO - ONE; }
float within(Random& random, const Pair& pair) { return spread(random) * pair[1] + pair[0]; }

uint32_t ranged(uint32_t value, int64_t low, int64_t span) {
    const uint32_t size = (uint32_t)span;
    if (!size) throw Fault{"a range whose maximum is one below its minimum makes the game divide by zero"};
    return value % size + (uint32_t)low;
}

int64_t frames(Random& random, const Range& range) {
    return (int32_t)ranged(random.next(), range[0] - range[1], 2 * range[1] + 1);
}

float root(float value) { return value >= ZERO ? std::sqrt(value) : NOTHING; }
std::pair<float, float> turned(float angle) { return {sine_of(angle), cosine_of(angle)}; }
float length(float x, float y, float z) { return root(x * x + y * y + z * z); }

Vec normalized(float x, float y, float z, float least) {
    const float size = length(x, y, z);
    if (size < least) return {x, y, z};
    const float scale = ONE / size;
    return {scale * x, scale * y, scale * z};
}

Vec point(const Mat& m, float x, float y, float z) {
    return {y * m[4] + x * m[0] + z * m[8] + m[12], y * m[5] + x * m[1] + z * m[9] + m[13],
            y * m[6] + x * m[2] + z * m[10] + m[14]};
}

Mat product(const Mat& a, const Mat& b) {
    Mat out;
    for (int row = 0; row < 16; row += 4)
        for (int column = 0; column < 4; ++column)
            out[row + column] = b[12 + column] * a[row + 3] + b[8 + column] * a[row + 2]
                                + b[4 + column] * a[row + 1] + b[column] * a[row];
    return out;
}

Mat shifted(const Mat& a, const Mat& b) {
    Mat out;
    for (int row = 0; row < 12; row += 4)
        for (int column = 0; column < 4; ++column)
            out[row + column] = b[4 + column] * a[row + 1] + b[column] * a[row] + b[12 + column] * a[row + 3]
                                + b[8 + column] * a[row + 2];
    for (int column = 0; column < 4; ++column)
        out[12 + column] = a[15] * b[12 + column] + a[14] * b[8 + column] + a[12] * b[column] + a[13] * b[4 + column];
    return out;
}

Mat inverse(const Mat& m, float least) {
    const float c00 = m[10] * m[5] - m[9] * m[6], c01 = m[6] * m[8] - m[10] * m[4];
    const float c02 = m[9] * m[4] - m[8] * m[5];
    const float det = m[2] * c02 + (c00 * m[0] + m[1] * c01);
    if (least >= std::fabs(det)) return IDENTITY;
    const float scale = ONE / det;
    Mat out{c00 * scale, (m[9] * m[2] - m[1] * m[10]) * scale, (m[1] * m[6] - m[2] * m[5]) * scale, ZERO,
            c01 * scale, (m[10] * m[0] - m[2] * m[8]) * scale, (m[2] * m[4] - m[6] * m[0]) * scale, ZERO,
            c02 * scale, (m[1] * m[8] - m[9] * m[0]) * scale, (m[0] * m[5] - m[1] * m[4]) * scale, ZERO,
            ZERO, ZERO, ZERO, ONE};
    for (int lane = 0; lane < 3; ++lane)
        out[12 + lane] = -(m[14] * out[8 + lane] + (m[12] * out[lane] + m[13] * out[4 + lane]));
    return out;
}

Vec projected(const Mat& m, const Vec& p) {
    const float w = ((m[3] * p[0] + m[7] * p[1]) + m[11] * p[2]) + m[15];
    const float k = w != ZERO ? ONE / w : ZERO;
    Vec out;
    for (int lane = 0; lane < 3; ++lane)
        out[lane] = k * (((m[lane] * p[0] + m[4 + lane] * p[1]) + m[8 + lane] * p[2]) + m[12 + lane]);
    return out;
}

Mat cramer(const Mat& m) {
    const auto mul = [](const Quat& a, const Quat& b) {
        return Quat{a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]};
    };
    const auto add = [](const Quat& a, const Quat& b) {
        return Quat{a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]};
    };
    const auto sub = [](const Quat& a, const Quat& b) {
        return Quat{a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]};
    };
    const auto pairs = [](const Quat& a) { return Quat{a[1], a[0], a[3], a[2]}; };
    const auto halves = [](const Quat& a) { return Quat{a[2], a[3], a[0], a[1]}; };
    const Quat r0{m[0], m[4], m[8], m[12]}, r1{m[9], m[13], m[1], m[5]}, r2{m[2], m[6], m[10], m[14]};
    const Quat r3{m[11], m[15], m[3], m[7]}, r2h = halves(r2);
    Quat t = pairs(mul(r2, r3));
    Quat minor0 = sub(mul(r1, halves(t)), mul(r1, t)), minor1 = halves(sub(mul(r0, halves(t)), mul(r0, t)));
    t = pairs(mul(r1, r2));
    minor0 = sub(add(mul(r3, t), minor0), mul(r3, halves(t)));
    Quat minor3 = halves(sub(mul(r0, halves(t)), mul(r0, t)));
    t = pairs(mul(halves(r1), r3));
    minor0 = sub(add(mul(r2h, t), minor0), mul(r2h, halves(t)));
    Quat minor2 = halves(sub(mul(r0, halves(t)), mul(r0, t)));
    const Quat d = mul(r0, minor0);
    const float det = (d[0] + d[2]) + (d[1] + d[3]);
    if (det == ZERO) return IDENTITY;
    t = pairs(mul(r0, r1));
    minor2 = sub(mul(r3, halves(t)), add(mul(r3, t), minor2));
    minor3 = sub(sub(mul(r2h, t), minor3), mul(r2h, halves(t)));
    t = pairs(mul(r0, r3));
    minor1 = add(mul(r2h, halves(t)), sub(minor1, mul(r2h, t)));
    minor2 = sub(add(mul(r1, t), minor2), mul(r1, halves(t)));
    t = pairs(mul(r0, r2h));
    minor1 = sub(add(mul(r3, t), minor1), mul(r3, halves(t)));
    minor3 = add(mul(r1, halves(t)), sub(minor3, mul(r1, t)));
    const float s = ONE / det;
    Mat out;
    for (int lane = 0; lane < 4; ++lane) {
        out[lane] = s * minor0[lane];
        out[4 + lane] = s * minor1[lane];
        out[8 + lane] = minor2[lane] * s;
        out[12 + lane] = s * minor3[lane];
    }
    return out;
}

float row_scale(const Mat& m) {
    const float x = std::sqrt(m[2] * m[2] + (m[0] * m[0] + m[1] * m[1]));
    const float y = std::sqrt(m[6] * m[6] + (m[4] * m[4] + m[5] * m[5]));
    const float z = std::sqrt(m[10] * m[10] + (m[8] * m[8] + m[9] * m[9]));
    const float most = y > x ? y : x;
    return z > most ? z : most;
}

Mat joint_rows(const Mat& m, float least) {
    Mat out = m;
    for (int row = 0; row < 3; ++row) {
        const float* r = &m[row * 4];
        const float size = std::sqrt(r[3] * r[3] + (r[2] * r[2] + (r[0] * r[0] + r[1] * r[1])));
        const float k = size < least ? ONE : ONE / size;
        for (int lane = 0; lane < 3; ++lane) out[row * 4 + lane] = r[lane] * k;
        out[row * 4 + 3] = ZERO;
    }
    return out;
}

Mat placed(const Vec& scale, const Mat& rotation, const Vec& at) {
    const Mat sized{scale[0], 0, 0, 0, 0, scale[1], 0, 0, 0, 0, scale[2], 0, 0, 0, 0, 1};
    return shifted(product(sized, rotation), {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, at[0], at[1], at[2], 1});
}

std::array<float, 9> oriented(int64_t order, float sx, float sy, float sz, float cx, float cy, float cz) {
    switch (order) {
    case 0:
        return {cz * cy, sz * cy, -sy, cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx,
                cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx};
    case 1:
        return {cz * cy, cy * cx * sz + sy * sx, sz * cy * sx - sy * cx, -sz, cz * cx, cz * sx,
                cz * sy, sy * cx * sz - cy * sx, sy * sx * sz + cy * cx};
    case 2:
        return {sy * sx * sz + cz * cy, sz * cx, sz * sx * cy - cz * sy, cz * sx * sy - sz * cy, cz * cx,
                cy * sx * cz + sz * sy, sy * cx, -sx, cy * cx};
    case 3:
        return {cz * cy, cz * sy * sx + sz * cx, sz * sx - sy * (cz * cx), -sz * cy, cz * cx - sy * sx * sz,
                sy * cx * sz + cz * sx, sy, -sx * cy, cy * cx};
    case 4:
        return {cz * cy - sy * sx * sz, sy * sx * cz + sz * cy, -cx * sy, -cx * sz, cz * cx, sx,
                cy * sx * sz + cz * sy, sz * sy - cy * sx * cz, cy * cx};
    default:
        return {cz * cy, sz, -cz * sy, sy * sx - sz * cx * cy, cz * cx, sy * cx * sz + cy * sx,
                sz * sx * cy + sy * cx, -sx * cz, cy * cx - sy * sx * sz};
    }
}

Mat rotation_matrix(const Vec& angles, int64_t order) {
    if (order < 0 || order >= 6) return IDENTITY;
    const auto [sx, cx] = turned(angles[0]);
    const auto [sy, cy] = turned(angles[1]);
    const auto [sz, cz] = turned(angles[2]);
    const auto m = oriented(order, sx, sy, sz, cx, cy, cz);
    return {m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, 0, 0, 0, 1};
}

Vec unscaled(const Vec& vector, const Mat& m, float least) {
    Vec out;
    for (int row = 0; row < 3; ++row) {
        const float x = m[row * 4], y = m[row * 4 + 1], z = m[row * 4 + 2];
        const float size = length(x, y, z);
        const float scale = ONE / (least <= size ? size : least);
        out[row] = (vector[1] * (y * scale) + vector[0] * (x * scale) + vector[2] * (z * scale)) * scale;
    }
    return out;
}

Vec scale_part(const Mat& m) {
    Vec out;
    for (int row = 0; row < 3; ++row) {
        const int at = row * 4;
        out[row] = root(m[at] * m[at] + m[at + 1] * m[at + 1] + m[at + 2] * m[at + 2] + m[at + 3] * m[at + 3]);
    }
    return out;
}

Quat quaternion(const Mat& m) {
    const float trace = m[5] + m[0] + m[10];
    if (!(trace <= ZERO)) {
        const float size = root(trace + ONE);
        const float scale = HALF / size;
        return {(m[6] - m[9]) * scale, (m[8] - m[2]) * scale, (m[1] - m[4]) * scale, size * HALF};
    }
    int first = m[0] < m[5];
    if (m[first * 5] < m[10]) first = 2;
    const int second = (first + 1) % 3, third = (second + 1) % 3;
    const float size = root(m[first * 5] - m[second * 5] - m[third * 5] + ONE);
    const float scale = HALF / size;
    Quat out{};
    out[first] = size * HALF;
    out[3] = (m[third + second * 4] - m[third * 4 + second]) * scale;
    out[second] = (m[first * 4 + second] + m[first + second * 4]) * scale;
    out[third] = (m[third + first * 4] + m[first + third * 4]) * scale;
    return out;
}

using Row = std::array<float, 4>;
constexpr Row UP_ROW{0, 1, 0, 0}, LAST_ROW{0, 0, 0, 1};
constexpr float NEGATIVE = -0.0f;

Mat based(const Mat& m, const Row& a, const Row& b, const Row& c) {
    Mat out;
    for (int row = 0; row < 4; ++row)
        for (int lane = 0; lane < 4; ++lane)
            out[4 * row + lane] = (a[lane] * m[4 * row] + b[lane] * m[4 * row + 1]) +
                                  (c[lane] * m[4 * row + 2] + LAST_ROW[lane] * m[4 * row + 3]);
    return out;
}

Vec rotated(const Quat& q, const Vec& at) {
    const float x = at[0], y = at[1], z = at[2];
    const float cx = q[1] * z - y * q[2], cy = q[2] * x - z * q[0], cz = q[0] * y - x * q[1];
    const float tx = cx + cx, ty = cy + cy, tz = cz + cz;
    return {x + q[3] * tx + (q[1] * tz - ty * q[2]), y + q[3] * ty + (q[2] * tx - tz * q[0]),
            q[3] * tz + z + (ty * q[0] - tx * q[1])};
}

std::array<Row, 3> quaternion_rows(const Quat& q) {
    const Quat t{q[0] + q[0], q[1] + q[1], q[2] + q[2], q[3] + q[3]};
    const float xx = q[0] * t[0], yy = q[1] * t[1], zz = q[2] * t[2];
    const float xz = q[0] * t[2], xy = q[0] * t[1], yz = q[1] * t[2];
    const float wy = q[3] * t[1], wz = q[3] * t[2], wx = q[3] * t[0];
    return {Row{ONE - yy - zz, xy + wz, xz - wy, ZERO}, Row{xy - wz, ONE - xx - zz, yz + wx, ZERO},
            Row{xz + wy, yz - wx, ONE - xx - yy, ZERO}};
}

Quat slerp(const Quat& a, const Quat& b, float rate, float whole) {
    float dot = a[1] * b[1] + a[0] * b[0] + a[2] * b[2] + a[3] * b[3], sign = ONE, near, far;
    if (dot < ZERO) {
        dot = -dot;
        sign = -ONE;
    }
    if (whole <= dot) {
        near = ONE - rate;
        far = rate;
    } else {
        const float angle = arc_of(dot);
        const float scale = ONE / sine_of(angle);
        near = sine_of((ONE - rate) * angle) * scale;
        far = sine_of(angle * rate) * scale;
    }
    near = near * sign;
    return {a[0] * near + b[0] * far, a[1] * near + b[1] * far, a[2] * near + b[2] * far, a[3] * near + b[3] * far};
}

Mat spun(const Quat& q, float x, float y, float z) {
    const float z2 = q[2] * TWO, y2 = q[1] * TWO;
    const float xw = q[0] * TWO * q[3], xx = q[0] * TWO * q[0];
    return {ONE - y2 * q[1] - z2 * q[2], y2 * q[0] + z2 * q[3], z2 * q[0] - y2 * q[3], ZERO,
            y2 * q[0] - z2 * q[3], ONE - xx - z2 * q[2], z2 * q[1] + xw, ZERO,
            z2 * q[0] + y2 * q[3], z2 * q[1] - xw, ONE - xx - y2 * q[1], ZERO, x, y, z, ONE};
}

Mat unit_rows(const Mat& m, const Vec& sizes, float least, float most) {
    Mat out = m;
    for (int at = 0; at < 12; ++at) {
        const float size = sizes[at / 4];
        out[at] = m[at] * (size < least ? most : ONE / size);
    }
    return out;
}

Mat blend(const Mat& a, const Mat& b, float rate, float least, float most, float whole) {
    if (rate <= least) return a;
    if (!(rate < whole)) return b;
    const Vec near = scale_part(a), far = scale_part(b);
    const Mat low = unit_rows(a, near, least, most), high = unit_rows(b, far, least, most);
    Mat out = spun(slerp(quaternion(low), quaternion(high), rate, whole), (high[12] - low[12]) * rate + low[12],
                   (high[13] - low[13]) * rate + low[13], (high[14] - low[14]) * rate + low[14]);
    for (int at = 0; at < 12; ++at) out[at] = out[at] * ((far[at / 4] - near[at / 4]) * rate + near[at / 4]);
    return out;
}

Mat paired(const Mat& a, const Mat& b) {
    Mat out;
    for (int row = 0; row < 16; row += 4)
        for (int lane = 0; lane < 4; ++lane)
            out[row + lane] = (a[row] * b[lane] + a[row + 1] * b[4 + lane]) +
                              (a[row + 2] * b[8 + lane] + a[row + 3] * b[12 + lane]);
    return out;
}

Vec euler_of(const Mat& m, float quarter) {
    if (!(ONE > m[6])) return {quarter, -arctangent_of(-m[1], m[0]), ZERO};
    if (!(m[6] > -ONE)) return {-quarter, -arctangent_of(m[1], m[0]), ZERO};
    return {-arcsine_of(-m[6]), -arctangent_of(m[2], m[10]), -arctangent_of(m[4], m[5])};
}

Vec angles_of(const Mat& m, int64_t order, float quarter) {
    switch (order) {
    case 0:
        if (!(ONE > m[2])) return {-arctangent_of(m[4], m[5]), -quarter, ZERO};
        if (!(m[2] > -ONE)) return {arctangent_of(m[4], m[5]), quarter, ZERO};
        return {-arctangent_of(-m[6], m[10]), -arcsine_of(m[2]), -arctangent_of(-m[1], m[0])};
    case 1:
        if (!(ONE > m[4])) return {ZERO, -arctangent_of(m[9], m[10]), -quarter};
        if (!(m[4] > -ONE)) return {ZERO, arctangent_of(m[9], m[10]), quarter};
        return {-arctangent_of(-m[6], m[5]), -arctangent_of(-m[8], m[0]), -arcsine_of(m[4])};
    case 2:
        if (!(ONE > m[9])) return {-quarter, ZERO, -arctangent_of(m[2], m[0])};
        if (!(m[9] > -ONE)) return {quarter, ZERO, arctangent_of(m[2], m[0])};
        return {-arcsine_of(m[9]), -arctangent_of(-m[8], m[10]), -arctangent_of(-m[1], m[5])};
    case 3:
        if (!(ONE > m[8])) return {ZERO, quarter, -arctangent_of(-m[1], -m[2])};
        if (!(m[8] > -ONE)) return {ZERO, -quarter, arctangent_of(m[1], m[2])};
        return {-arctangent_of(m[9], m[10]), -arcsine_of(-m[8]), -arctangent_of(m[4], m[0])};
    case 4: return euler_of(m, quarter);
    case 5:
        if (!(ONE > m[1])) return {-arctangent_of(-m[8], m[10]), ZERO, quarter};
        if (!(m[1] > -ONE)) return {-arctangent_of(m[8], m[10]), ZERO, -quarter};
        return {-arctangent_of(m[9], m[5]), -arctangent_of(m[2], m[0]), -arcsine_of(-m[1])};
    default: return {ZERO, ZERO, ZERO};
    }
}

Quat turn_of(const Vec& a, int64_t order) {
    const auto [sx, cx] = turned(HALF * a[0]);
    const auto [sy, cy] = turned(HALF * a[1]);
    const auto [sz, cz] = turned(HALF * a[2]);
    switch (order) {
    case 0: return {cy * sx * cz - sz * (cx * sy), cy * sx * sz + cz * (cx * sy), cx * cy * sz - cz * (sx * sy),
                    sx * sy * sz + cz * (cx * cy)};
    case 1: return {cy * cz * sx - cx * (sy * sz), cz * sy * cx - sx * (cy * sz), cz * sy * sx + cx * (cy * sz),
                    sy * sz * sx + cx * (cy * cz)};
    case 2: return {cx * sz * sy + cy * (cz * sx), cx * cz * sy - cy * (sx * sz), cx * sz * cy - sy * (cz * sx),
                    sx * sz * sy + cy * (cx * cz)};
    case 3: return {cy * cz * sx + cx * (sy * sz), sy * cz * cx - sx * (cy * sz), cy * sz * cx + sx * (sy * cz),
                    cy * cz * cx - sx * (sy * sz)};
    case 4: return {cy * sx * cz - sz * (cx * sy), cx * sy * cz + cy * sx * sz, cx * cy * sz + sx * sy * cz,
                    cx * cy * cz - sz * (sx * sy)};
    case 5: return {cz * sx * cy + sy * (cx * sz), cx * cz * sy + cy * (sx * sz), cx * sz * cy - sy * (cz * sx),
                    cx * cz * cy - sy * (sx * sz)};
    default: return {ZERO, ZERO, ZERO, ONE};
    }
}

Quat unit_quaternion(const Mat& m, float least) {
    const Mat n = joint_rows(m, least);
    const float trace = (n[0] + n[5]) + n[10], quarter = HALF * HALF;
    if (trace > ZERO) {
        const float h = HALF / std::sqrt(trace + ONE);
        return {(n[6] - n[9]) * h, (n[8] - n[2]) * h, (n[1] - n[4]) * h, quarter / h};
    }
    if (n[5] < n[0] && n[10] < n[0]) {
        const float s = std::sqrt(((n[0] + ONE) - n[5]) - n[10]), d = s + s;
        return {d * quarter, (n[1] + n[4]) / d, (n[8] + n[2]) / d, (n[6] - n[9]) / d};
    }
    if (n[5] > n[10]) {
        const float s = std::sqrt(((n[5] + ONE) - n[0]) - n[10]), d = s + s;
        return {(n[1] + n[4]) / d, d * quarter, (n[6] + n[9]) / d, (n[8] - n[2]) / d};
    }
    const float s = std::sqrt(((n[10] + ONE) - n[0]) - n[5]), d = s + s;
    return {(n[8] + n[2]) / d, (n[6] + n[9]) / d, d * quarter, (n[1] - n[4]) / d};
}

Vec added(const Vec& a, const Vec& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec less(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

using Rows = std::array<Vec, 3>;

Vec applied(const Rows& rows, const Vec& v) {
    return {v[0] * rows[0][0] + v[1] * rows[1][0] + v[2] * rows[2][0],
            v[0] * rows[0][1] + v[1] * rows[1][1] + v[2] * rows[2][1],
            v[0] * rows[0][2] + v[1] * rows[1][2] + v[2] * rows[2][2]};
}

Rows turned_x(float angle) {
    const float s = sine_of(angle), c = cosine_of(angle);
    return {Vec{ONE, ZERO, ZERO}, Vec{ZERO, c, s}, Vec{ZERO, -s, c}};
}

Rows turned_y(float angle) {
    const float s = sine_of(angle), c = cosine_of(angle);
    return {Vec{c, ZERO, -s}, Vec{ZERO, ONE, ZERO}, Vec{s, ZERO, c}};
}

Rows turned_z(float angle) {
    const float s = sine_of(angle), c = cosine_of(angle);
    return {Vec{c, s, ZERO}, Vec{-s, c, ZERO}, Vec{ZERO, ZERO, ONE}};
}

void bounded(Vec& low, Vec& high, const Vec& axis, float range, Rows (*turned)(float)) {
    const auto take = [&](float angle) {
        const Vec at = applied(turned(angle), axis);
        for (int lane = 0; lane < 3; ++lane) {
            low[lane] = low[lane] < at[lane] ? low[lane] : at[lane];
            high[lane] = at[lane] > high[lane] ? at[lane] : high[lane];
        }
    };
    if (range > 90.0f) {
        take(bits(0x3fc90fdbu));
        take(bits(0xbfc90fdbu));
    }
    take(range * bits(0x3bb60b61u) * bits(0x40490fdbu));
    take(range * bits(0xbbb60b61u) * bits(0x40490fdbu));
}

Rows oriented_rows(int64_t order, float x, float y, float z) {
    if (order < 0 || order > 5) return {Vec{ONE, ZERO, ZERO}, Vec{ZERO, ONE, ZERO}, Vec{ZERO, ZERO, ONE}};
    const float sz = sine_of(z), sy = sine_of(y), sx = sine_of(x);
    const float cz = cosine_of(z), cy = cosine_of(y), cx = cosine_of(x);
    switch (order) {
    case 0:
        return {Vec{cz * cy, sz * cy, -sy}, Vec{sx * (sy * cz) - sz * cx, cz * cx + sx * (sz * sy), sx * cy},
                Vec{sz * sx + sy * cz * cx, sz * sy * cx - cz * sx, cy * cx}};
    case 1:
        return {Vec{cz * cy, sz * (cy * cx) + sy * sx, sx * (sz * cy) - sy * cx}, Vec{-sz, cz * cx, sx * cz},
                Vec{sy * cz, sz * (sy * cx) - sx * cy, sz * (sy * sx) + cy * cx}};
    case 2:
        return {Vec{cy * cz + sz * (sy * sx), sz * cx, cy * (sz * sx) - cz * sy},
                Vec{sy * (sx * cz) - cy * sz, cz * cx, sy * sz + cz * (sx * cy)}, Vec{sy * cx, -sx, cy * cx}};
    case 3:
        return {Vec{cz * cy, sz * cx + sx * (sy * cz), sx * sz - sy * (cz * cx)},
                Vec{cy * -sz, cz * cx - sz * (sy * sx), sx * cz + sz * (sy * cx)}, Vec{sy, cy * -sx, cy * cx}};
    case 4:
        return {Vec{cy * cz - sz * (sy * sx), cy * sz + cz * (sy * sx), sy * -cx}, Vec{sz * -cx, cz * cx, sx},
                Vec{cz * sy + sz * (sx * cy), sy * sz - cz * (sx * cy), cy * cx}};
    default:
        return {Vec{cz * cy, sz, sy * -cz}, Vec{sy * sx - cy * (sz * cx), cz * cx, sy * cx * sz + sx * cy},
                Vec{sx * sz * cy + sy * cx, cz * -sx, cy * cx - sy * sx * sz}};
    }
}

std::array<Pair, 3> direction_ranges(int64_t axis_type, int64_t order, const std::array<Pair, 3>& angles) {
    Vec axis{};
    if (axis_type >= 0 && axis_type < 6) axis[axis_type % 3] = axis_type < 3 ? ONE : -ONE;
    Vec low = axis, high = axis;
    bounded(low, high, axis, angles[0][1], turned_x);
    bounded(low, high, axis, angles[1][1], turned_y);
    bounded(low, high, axis, angles[2][1], turned_z);
    const float degree = bits(0x3c8efa35u);
    const Rows rows = oriented_rows(order, degree * angles[0][0], degree * angles[1][0], degree * angles[2][0]);
    const Vec near = applied(rows, low), far = applied(rows, high);
    const Vec span{far[0] - near[0], far[1] - near[1], far[2] - near[2]};
    std::array<Pair, 3> out;
    if (0.01 > (double)(span[2] * span[2] + (span[0] * span[0] + span[1] * span[1]))) {
        const Vec center = applied(rows, axis);
        for (int lane = 0; lane < 3; ++lane) out[lane] = {center[lane], ZERO};
        return out;
    }
    for (int lane = 0; lane < 3; ++lane) {
        const float half = span[lane] * HALF;
        out[lane] = {near[lane] + half, half};
    }
    return out;
}

struct Record {
    uint32_t spawnNo = 0;
    int64_t rotationOrder = 0;
    Tone color{};
    Pair sizeFix{};
    Mat transform{};
    bool start = false, freezePosition = false, freezeAnimation = false, usePositionOffset = false,
         useRotationOffset = false, useSizeMultiplier = false, useVelocityOffset = false,
         useVelocityWorldCoordinates = false, useLegacyVelocityWorldCoordinates = false, assignedPosition = false,
         assignedRotation = false, assignedVelocity = false, assignedColor = false, destinationRotation = false,
         reusePosition = false, terminateKeepHold = false;
    Vec prevPosition = ORIGIN, prevGlobal = ORIGIN, position = ORIGIN, positionOffset = ORIGIN,
        postTransformPositionOffset = ORIGIN, velocity = ORIGIN, velocityOffset = ORIGIN, size = ORIGIN,
        sizeMultiplier = ORIGIN, rotation = ORIGIN, rotationOffset = ORIGIN;
    int16_t hold = 0;
    int64_t phase = 0;
    uint32_t alpha = 0, normal = 0;
    uint8_t vanish = 0xff, look = 0;
    std::array<int8_t, 3> facing{};
    bool opaque = false, vanished = false, flipped = false, alive = true, held = false, projected = false;
    float alphaRate = ZERO, ratio = ZERO, frame = ZERO, velocityCoef = ZERO, gravity = ZERO, gravityAccume = ZERO,
          sizeScalar = ZERO, flowStrength = ZERO, flowPhase = ZERO;

    void reset() {
        start = freezePosition = freezeAnimation = projected = false;
        rotation = postTransformPositionOffset = ORIGIN;
        frame = ZERO;
        look = 0;
    }
    void begin(uint32_t serial, bool flat) {
        start = true;
        spawnNo = serial;
        vanish = flat ? vanish : 0xff;
        look = 0;
        freezePosition = freezeAnimation = false;
        postTransformPositionOffset = ORIGIN;
    }
    void save(float least) {
        Vec at = position;
        if (useVelocityWorldCoordinates) at = added(unscaled(postTransformPositionOffset, transform, least), at);
        if (usePositionOffset) at = added(positionOffset, at);
        prevPosition = at;
    }
    void clear() {
        usePositionOffset = useRotationOffset = useSizeMultiplier = useVelocityOffset = false;
        positionOffset = rotationOffset = velocityOffset = ORIGIN;
        sizeMultiplier = WHOLE;
        alphaRate = ONE;
    }
    Mat coordinated() const {
        if (!useVelocityWorldCoordinates) return transform;
        if (!useLegacyVelocityWorldCoordinates) {
            Mat out = transform;
            for (int at = 0; at < 3; ++at) out[12 + at] = transform[12 + at] + postTransformPositionOffset[at];
            return out;
        }
        return sized();
    }
    Mat sized() const {
        const Vec scale = scale_part(transform);
        return {scale[0], 0, 0, 0, 0, scale[1], 0, 0, 0, 0, scale[2], 0,
                transform[12], transform[13], transform[14], 1};
    }
    Vec global(const Vec& from) const {
        const Vec at = usePositionOffset ? added(from, positionOffset) : from;
        return point(coordinated(), at[0], at[1], at[2]);
    }
    Vec world() const { return global(position); }
    Vec lit(const std::array<float, 4>& offset) const {
        constexpr float EPSILON = 0x1p-23f, TINY = 9.99999997e-07f;
        Vec out{}, turned{};
        if (std::fabs(offset[3]) > EPSILON) {
            const Vec at = world();
            const float dx = at[0] - prevGlobal[0], dy = at[1] - prevGlobal[1], dz = at[2] - prevGlobal[2];
            const float size = dz * dz + (dx * dx + dy * dy);
            if (size > TINY) {
                const float inverse = ONE / root(size);
                out = {dx * inverse * offset[3], dy * inverse * offset[3], dz * inverse * offset[3]};
            }
        }
        if (!(offset[2] * offset[2] + (offset[0] * offset[0] + offset[1] * offset[1]) > TINY)) return out;
        const Mat m = coordinated();
        std::array<float, 3> inverse;
        for (int row = 0; row < 3; ++row) {
            const float x = m[row * 4], y = m[row * 4 + 1], z = m[row * 4 + 2], size = root(z * z + (x * x + y * y));
            inverse[row] = size < EPSILON ? ONE : ONE / size;
        }
        for (int lane = 0; lane < 3; ++lane)
            turned[lane] = offset[2] * (m[8 + lane] * inverse[2]) +
                           (offset[1] * (m[4 + lane] * inverse[1]) + offset[0] * (m[lane] * inverse[0]));
        return {out[0] + turned[0], out[1] + turned[1], out[2] + turned[2]};
    }
    Vec local(const Vec& at, float least, bool offset = true) const {
        const Mat m = inverse(coordinated(), least);
        Vec out;
        for (int lane = 0; lane < 3; ++lane)
            out[lane] = m[12 + lane] + (m[lane] * at[0] + m[4 + lane] * at[1] + m[8 + lane] * at[2]);
        if (offset && usePositionOffset)
            for (int lane = 0; lane < 3; ++lane) out[lane] = out[lane] - positionOffset[lane];
        return out;
    }
};

struct Constants {
    float rate, second, hour, gravity, epsilon, small, least, turn, whole, aligned, most, large, volume, amount,
        quarter, tiniest;
    double straight, tiny;
};

struct Context {
    float delta = ZERO;
    int64_t frames = 0, delays = 0, ahead = 0;
    bool full = false, first = false, ending = false, aheadSet = false, viewed = false, mirror = false;
    std::array<float, 9> wind{};
    Mat local = IDENTITY, owner = IDENTITY, world = IDENTITY, final = IDENTITY, camera = IDENTITY, view = IDENTITY;
    Vec scale = WHOLE, held = WHOLE;
    float volume = ONE, amount = ONE;
};

struct Solid {
    struct Node {
        Vec low, high;
        uint32_t first, count, next;
    };
    std::vector<Vec> corners;
    std::vector<uint32_t> order;
    std::vector<Node> nodes;

    explicit Solid(std::vector<Vec> points) : corners(std::move(points)), order(corners.size() / 3) {
        for (uint32_t at = 0; at < order.size(); ++at) order[at] = at;
        if (!order.empty()) built(0, (uint32_t)order.size());
    }
    static float dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    static Vec scaled(const Vec& a, float k) { return {a[0] * k, a[1] * k, a[2] * k}; }
    float centre(uint32_t triangle, int lane) const {
        return corners[3 * triangle][lane] + corners[3 * triangle + 1][lane] + corners[3 * triangle + 2][lane];
    }
    uint32_t built(uint32_t first, uint32_t count) {
        Node node{{INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}, first, count, 0};
        for (uint32_t at = first; at < first + count; ++at)
            for (int corner = 0; corner < 3; ++corner)
                for (int lane = 0; lane < 3; ++lane) {
                    const float value = corners[3 * order[at] + corner][lane];
                    node.low[lane] = std::min(node.low[lane], value);
                    node.high[lane] = std::max(node.high[lane], value);
                }
        const uint32_t at = (uint32_t)nodes.size();
        nodes.push_back(node);
        if (count <= 4) return at;
        const Vec span = less(node.high, node.low);
        const int lane = span[0] >= span[1] && span[0] >= span[2] ? 0 : span[1] >= span[2] ? 1 : 2;
        const auto start = order.begin() + first;
        std::nth_element(start, start + count / 2, start + count,
                         [&](uint32_t a, uint32_t b) { return centre(a, lane) < centre(b, lane); });
        const uint32_t left = built(first, count / 2), right = built(first + count / 2, count - count / 2);
        nodes[at].count = 0;
        nodes[at].first = left;
        nodes[at].next = right;
        return at;
    }
    static bool crossed(const Node& node, const Vec& from, const Vec& d, float radius, float best) {
        float low = ZERO, high = best;
        for (int lane = 0; lane < 3; ++lane) {
            const float a = node.low[lane] - radius, b = node.high[lane] + radius;
            if (d[lane] == ZERO) {
                if (from[lane] < a || from[lane] > b) return false;
                continue;
            }
            const float t0 = (a - from[lane]) / d[lane], t1 = (b - from[lane]) / d[lane];
            low = std::max(low, std::min(t0, t1));
            high = std::min(high, std::max(t0, t1));
            if (low > high) return false;
        }
        return true;
    }
    static bool kept(float t, float& best) {
        if (!(t >= ZERO) || !(t <= ONE) || !(t < best)) return false;
        best = t;
        return true;
    }
    static bool corner(const Vec& v, const Vec& from, const Vec& d, float radius, float& best, Vec& at,
                       Vec& normal) {
        const Vec w = less(from, v);
        const float a = dot(d, d), b = dot(w, d), c = dot(w, w) - radius * radius, rest = b * b - a * c;
        if (c < ZERO || !(a > ZERO) || rest < ZERO || !kept((-b - std::sqrt(rest)) / a, best)) return false;
        at = v;
        normal = scaled(added(w, scaled(d, best)), ONE / radius);
        return true;
    }
    static bool edge(const Vec& p, const Vec& q, const Vec& from, const Vec& d, float radius, float& best, Vec& at,
                     Vec& normal) {
        const Vec e = less(q, p), w = less(from, p);
        const float ee = dot(e, e), ed = dot(e, d), ew = dot(e, w);
        const float a = ee * dot(d, d) - ed * ed, b = ee * dot(w, d) - ed * ew;
        const float c = ee * (dot(w, w) - radius * radius) - ew * ew, rest = b * b - a * c;
        if (c < ZERO || !(a > ZERO) || rest < ZERO) return false;
        const float t = (-b - std::sqrt(rest)) / a, s = (ew + t * ed) / ee;
        if (s < ZERO || s > ONE || !kept(t, best)) return false;
        at = added(p, scaled(e, s));
        normal = scaled(less(added(from, scaled(d, t)), at), ONE / radius);
        return true;
    }
    bool touched(uint32_t triangle, const Vec& from, const Vec& d, float radius, float& best, Vec& at,
                 Vec& normal) const {
        const Vec &a = corners[3 * triangle], &b = corners[3 * triangle + 1], &c = corners[3 * triangle + 2];
        const Vec e1 = less(b, a), e2 = less(c, a);
        Vec n{e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const float size = std::sqrt(dot(n, n));
        if (!(size > ZERO)) return false;
        n = scaled(n, ONE / size);
        float s0 = dot(less(from, a), n), s1 = s0 + dot(d, n);
        if (s0 < ZERO) n = scaled(n, -ONE), s0 = -s0, s1 = -s1;
        if (s0 >= radius && s1 < radius) {
            const float t = (s0 - radius) / (s0 - s1);
            const Vec p = less(added(from, scaled(d, t)), scaled(n, radius)), w = less(p, a);
            const float d11 = dot(e1, e1), d12 = dot(e1, e2), d22 = dot(e2, e2), w1 = dot(w, e1), w2 = dot(w, e2);
            const float det = d11 * d22 - d12 * d12, u = (d22 * w1 - d12 * w2) / det, v = (d11 * w2 - d12 * w1) / det;
            if (u >= ZERO && v >= ZERO && u + v <= ONE && kept(t, best)) {
                at = p;
                normal = n;
                return true;
            }
        }
        if (!(radius > ZERO)) return false;
        bool found = false;
        for (int side = 0; side < 3; ++side) {
            found |= edge(corners[3 * triangle + side], corners[3 * triangle + (side + 1) % 3], from, d, radius, best,
                          at, normal);
            found |= corner(corners[3 * triangle + side], from, d, radius, best, at, normal);
        }
        return found;
    }
    bool cast(const Vec& from, const Vec& to, float radius, float& best, Vec& at, Vec& normal) const {
        if (nodes.empty()) return false;
        const Vec d = less(to, from);
        bool found = false;
        uint32_t stack[64];
        int top = 0;
        stack[top++] = 0;
        while (top) {
            const Node& node = nodes[stack[--top]];
            if (!crossed(node, from, d, radius, best)) continue;
            if (!node.count) {
                stack[top++] = node.first;
                stack[top++] = node.next;
                continue;
            }
            for (uint32_t entry = node.first; entry < node.first + node.count; ++entry)
                found |= touched(order[entry], from, d, radius, best, at, normal);
        }
        return found;
    }
};

struct World {
    bool ground = false;
    float height = ZERO;
    std::shared_ptr<const Solid> solid;

    bool cast(const Vec& from, const Vec& to, float radius, Vec& at, Vec& normal) const {
        const float top = from[1] - radius, bottom = to[1] - radius;
        const bool plane = ground && top >= height && bottom < height;
        float best = plane ? (top - height) / (top - bottom) : 2 * ONE;
        if (plane) {
            for (int lane = 0; lane < 3; ++lane) at[lane] = (to[lane] - from[lane]) * best + from[lane];
            at[1] = height;
            normal = AXIS_Y;
        }
        return (solid && solid->cast(from, to, radius, best, at, normal)) || plane;
    }
};

struct Engine;

struct Step {
    uint32_t salt = 0;
    Step() = default;
    Step(const Step&) = default;
    virtual ~Step() = default;
    size_t index = 0;
    virtual void link(Engine&) {}
    virtual void update(Engine&, Context&, PyObject*) {}
    virtual void particle(Engine&, Record&, size_t, Context&) {}
    virtual void after(Engine&, Record&, size_t, Context&) {}
    virtual void rest(Engine&, Record&, size_t, Context&) {}
    virtual std::vector<uint32_t> held(size_t) const { return {}; }
    virtual std::vector<std::pair<const char*, std::vector<float>>> instance() const { return {}; }
};

struct Engine {
    Constants constants{};
    Context context;
    World world;
    std::vector<Record> records;
    std::vector<std::unique_ptr<Step>> steps;
    std::vector<Step*> updates, early, late, after, opening, priming;
    Step *type = nullptr, *grouped = nullptr, *parent = nullptr, *launch = nullptr, *projection = nullptr;
    std::vector<Mat> joints;
    std::vector<char> jointed, named;
    std::vector<std::vector<Mat>> pins;
    std::vector<std::vector<char>> pinned;
    size_t composed = 0;
    uint32_t seed = 0, state = 0;
    int64_t spawned = 0;
    bool spawning = false, flat = false;
    bool cloud = false, cloud_local = false;

    Random random(const Step& step, uint32_t extra) const { return salted(step.salt, seed, state, extra); }
    float cloud_scale(const Record& r) const {
        if (!cloud_local) return ONE;
        const auto row = [&](size_t at) {
            return std::sqrt(r.transform[at + 2] * r.transform[at + 2] +
                             (r.transform[at] * r.transform[at] + r.transform[at + 1] * r.transform[at + 1]));
        };
        const float first = row(0), second = row(4), third = row(8), pair = second > first ? second : first;
        return third > pair ? third : pair;
    }
    void clouded(Record& r, float scale, bool loose) const {
        if (!cloud || loose) return;
        const float by = cloud_scale(r);
        r.sizeFix = {by * scale, by * scale};
    }
    bool ranged(float span) const { return constants.small < span || (double)span < -constants.tiny; }
    float drawn(Random& random, const Pair& pair) const { return ranged(pair[1]) ? within(random, pair) : pair[0]; }

    const Mat* joint(const Step& step) const { return jointed[step.index] ? &joints[step.index] : nullptr; }
    void own(PyObject* owner, PyObject* found, bool mirror) {
        for (int at = 0; at < 16; ++at)
            context.owner[at] = owner == Py_None ? IDENTITY[at]
                                                 : (float)checked(PyFloat_AsDouble(PyTuple_GET_ITEM(owner, at)));
        joints.resize(steps.size());
        jointed.assign(steps.size(), 0);
        named.assign(steps.size(), 0);
        pins.assign(steps.size(), {});
        pinned.assign(steps.size(), {});
        PyObject *key, *value;
        Py_ssize_t at = 0;
        while (PyDict_Next(found, &at, &key, &value)) {
            if (PyTuple_Check(key)) {
                pin(PyLong_AsSize_t(PyTuple_GET_ITEM(key, 0)), PyLong_AsSize_t(PyTuple_GET_ITEM(key, 1)), value);
                continue;
            }
            const size_t index = PyLong_AsSize_t(key);
            named[index] = 1;
            if (value == Py_None) continue;
            jointed[index] = 1;
            for (int lane = 0; lane < 16; ++lane)
                joints[index][lane] = (float)checked(PyFloat_AsDouble(PyTuple_GET_ITEM(value, lane)));
        }
        context.world = parent && jointed[parent->index] ? joints[parent->index] : context.owner;
        context.mirror = mirror;
    }
    void pin(size_t step, size_t point, PyObject* value) {
        if (pins[step].size() <= point) {
            pins[step].resize(point + 1);
            pinned[step].resize(point + 1, 0);
        }
        if (value == Py_None) return;
        pinned[step][point] = 1;
        for (int lane = 0; lane < 16; ++lane)
            pins[step][point][lane] = (float)checked(PyFloat_AsDouble(PyTuple_GET_ITEM(value, lane)));
    }
    void compose(bool first, int64_t frames, float delta, bool full, bool ending, PyObject* held, uint32_t held_seed,
                 uint32_t held_state, PyObject* camera, PyObject* owner, PyObject* found, bool mirror) {
        own(owner, found, mirror);
        seed = held_seed;
        state = held_state;
        context.delta = delta;
        context.frames = frames;
        context.delays = 0;
        context.full = full;
        context.first = first;
        context.ending = ending;
        context.viewed = camera != Py_None;
        if (context.viewed)
            for (int at = 0; at < 16; ++at) {
                PyObject *world = PyTuple_GET_ITEM(camera, 0), *view = PyTuple_GET_ITEM(camera, 1);
                context.camera[at] = (float)checked(PyFloat_AsDouble(PyTuple_GET_ITEM(world, at)));
                context.view[at] = (float)checked(PyFloat_AsDouble(PyTuple_GET_ITEM(view, at)));
            }
        stepped(held, 0, composed);
    }
    void update(PyObject* held) {
        stepped(held, composed, updates.size());
        if (context.first)
            for (Record& record : records) record.reset();
    }
    void stepped(PyObject* held, size_t from, size_t to) {
        for (size_t at = from; at < to; ++at)
            updates[at]->update(*this, context, PyList_GET_ITEM(held, (Py_ssize_t)updates[at]->index));
    }

    int run(size_t slot, uint32_t serial, bool start, bool first, int64_t frames, float delta, PyObject* ahead,
            Py_ssize_t halt, float ratio, int16_t hold, int64_t phase, uint32_t alpha, bool held, PyObject* aged) {
        Record& record = records[slot];
        if (start) record.begin(serial, flat);
        record.ratio = ratio;
        record.hold = hold;
        record.phase = phase;
        record.alpha = alpha;
        record.held = held;
        record.opaque = record.vanished = record.flipped = false;
        record.alive = true;
        if (!first && !flat) record.prevGlobal = record.world();
        context.frames = frames;
        context.delta = delta;
        context.aheadSet = ahead != Py_None;
        context.ahead = context.aheadSet ? whole(ahead) : 0;
        if (first) record.clear();
        for (Step* step : early) step->particle(*this, record, slot, context);
        if (!first) {
            if (start && !record.assignedRotation) record.rotation = ORIGIN;
            if (!flat) record.save(constants.least);
            record.clear();
            record.frame = delta * constants.rate + record.frame;
        }
        if (aged != Py_None) {
            context.frames = whole(aged);
            context.delta = (float)context.frames / constants.rate;
        }
        for (Step* step : late) {
            step->particle(*this, record, slot, context);
            if ((Py_ssize_t)step->index == halt) record.alive = false;
        }
        if (!grouped)
            for (Step* step : after) step->after(*this, record, slot, context);
        record.start = record.projected = false;
        return (int)record.opaque | (int)record.vanished << 1 | (int)!record.alive << 2 | (int)record.flipped << 3;
    }

    void prime(size_t slot, uint32_t serial, bool first, int64_t frames, float delta) {
        Record& record = records[slot];
        record.start = record.alive = true;
        record.spawnNo = serial;
        record.rotation = record.postTransformPositionOffset = ORIGIN;
        context.frames = frames;
        context.delta = delta;
        for (Step* step : first ? opening : priming) step->particle(*this, record, slot, context);
        record.start = record.alive = false;
        record.projected = true;
    }

    void rest(size_t slot, int64_t frames, float delta, bool pending) {
        Record& record = records[slot];
        record.projected = pending;
        if (!flat) record.prevGlobal = record.world();
        context.frames = frames;
        context.delta = delta;
        for (Step* step : early) step->rest(*this, record, slot, context);
    }
};

Vec composed(const Engine& engine, const Vec& angles, size_t slot);

struct Transform : Step {
    std::array<Vec, 3> items, base, current;
    std::array<bool, 9> found{};
    int64_t order;
    bool slow, builds;

    Transform(const Values& values, const Values& extras)
        : items{values.vector("position"), values.vector("rotation"), values.vector("scale")}, base(items),
          current(items), order(values.integer("order")), slow(extras.on("slow")), builds(extras.on("builds")) {
        for (int at = 0; at < 9; ++at) found[at] = extras.integer("found", at) != 0;
    }
    void build(const Engine& engine, Context& context, bool slowed) const {
        Vec turned = current[1];
        if (slowed)
            for (float& angle : turned) angle = std::fmod(angle, engine.constants.turn);
        context.scale = current[2];
        context.local = placed(current[2], rotation_matrix(turned, order), current[0]);
    }
    void update(Engine& engine, Context& context, PyObject*) override {
        if (!slow) {
            build(engine, context, false);
            return;
        }
        if (context.first) base = items;
        current = base;
        for (int at = 0; at < 9; ++at)
            if (found[at]) current[at / 3][at % 3] = items[at / 3][at % 3];
        context.scale = current[2];
        if (builds) build(engine, context, true);
    }
};

float combined(int64_t op, float base, float value) {
    switch (op) {
    case 0: return base + value;
    case 1: return base - value;
    case 2: return base * value;
    case 3: return base / value;
    case 4: return value;
    default: return ZERO;
    }
}

struct Reform : Step {
    static constexpr const char* SLOTS[9] = {"position_x", "position_y", "position_z", "rotation_x", "rotation_y",
                                             "rotation_z", "scale_x",    "scale_y",    "scale_z"};
    std::array<int64_t, 9> ops{};
    int64_t target;
    float turn, half, pi;
    Transform* transform = nullptr;

    Reform(const Values& values, const Values& extras)
        : target(extras.integer("transform")), turn(extras.real("degrees", 0)), half(extras.real("degrees", 1)),
          pi(extras.real("degrees", 2)) {
        for (int at = 0; at < 9; ++at) ops[at] = values.integer(SLOTS[at]);
    }
    void link(Engine& engine) override {
        transform = dynamic_cast<Transform*>(engine.steps[(size_t)target].get());
        if (!transform) {
            PyErr_SetString(PyExc_TypeError, "the transform expression's step is not a transform model");
            throw Raised{};
        }
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        const Values values{held};
        for (int at = 0; at < 9; ++at) {
            if (values.size(SLOTS[at]) < 2) continue;
            const float raw = values.real(SLOTS[at], 1);
            float& value = transform->current[at / 3][at % 3];
            value = at / 3 == 1 ? combined(ops[at], value * turn, raw) * half * pi : combined(ops[at], value, raw);
        }
        transform->build(engine, context, true);
    }
};

struct Modifier : Step {
    struct Group {
        bool moves, flips, drawn;
        std::array<Pair, 3> start, speed, coef;
    };
    std::array<Group, 3> groups;
    std::array<Vec, 3> speeds{}, coefs{};
    int64_t target;
    bool builds;
    Transform* transform = nullptr;

    Modifier(const Values& values, const Values& extras)
        : target(extras.integer("transform")), builds(extras.on("builds")) {
        static const char* const kinds[3] = {"translation", "rotation", "scale"};
        for (int at = 0; at < 3; ++at) {
            const std::string kind = kinds[at];
            Group& group = groups[at];
            group.moves = values.on((kind + "_moves").c_str());
            group.flips = values.on((kind + "_flips").c_str());
            group.drawn = values.on((kind + "_drawn").c_str());
            for (int lane = 0; lane < 3; ++lane) {
                const std::string axis = kind + "_" + AXES[lane];
                group.start[lane] = values.span(axis.c_str());
                group.speed[lane] = values.span((axis + "_add").c_str());
                group.coef[lane] = values.span((axis + "_coef").c_str());
            }
        }
    }
    void link(Engine& engine) override {
        transform = target < 0 ? nullptr : dynamic_cast<Transform*>(engine.steps[(size_t)target].get());
        if (!transform) {
            PyErr_SetString(PyExc_TypeError, "the modifier's transform step is not a transform model");
            throw Raised{};
        }
    }
    void begin(const Engine& engine) {
        Random random = engine.random(*this, 0);
        for (int at = 0; at < 3; ++at)
            if (groups[at].drawn) {
                for (int lane = 0; lane < 3; ++lane)
                    transform->base[at][lane] = within(random, groups[at].start[lane]);
                transform->current[at] = transform->base[at];
            }
        for (int at = 0; at < 3; ++at) {
            const Group& group = groups[at];
            if (!group.moves) continue;
            for (int lane = 0; lane < 3; ++lane) speeds[at][lane] = within(random, group.speed[lane]);
            for (int lane = 0; lane < 3; ++lane) coefs[at][lane] = within(random, group.coef[lane]);
            if (!group.flips) continue;
            for (int lane = 0; lane < 3; ++lane) {
                const int into = at == 2 && lane == 2 ? 1 : lane;
                if (!(random.next() & 1)) speeds[at][into] = -speeds[at][into];
            }
        }
    }
    void update(Engine& engine, Context& context, PyObject*) override {
        if (!(context.delays & 0x400)) {
            if (context.first || context.delays & 0x800) begin(engine);
            const float step = context.delta * engine.constants.rate;
            for (int at = 0; at < 3; ++at) {
                if (!groups[at].moves) continue;
                Vec& value = transform->base[at];
                for (int lane = 0; lane < 3; ++lane) value[lane] = step * speeds[at][lane] + value[lane];
                transform->current[at] = value;
                for (int lane = 0; lane < 3; ++lane)
                    speeds[at][lane] = power_of(coefs[at][lane], step) * speeds[at][lane];
            }
        }
        if (builds) transform->build(engine, context, true);
    }
};

struct Transform2D : Step {
    std::array<float, 5> items, value, work{}, base{};
    bool slow;

    Transform2D(const Values& values, const Values& extras)
        : items{values.real("position", 0), values.real("position", 1), values.real("rotation"),
                values.real("scale", 0), values.real("scale", 1)},
          value(items), slow(extras.on("slow")) {}
    void build(const Engine& engine, Context& context, bool refresh) {
        if (refresh) value = {work[0], work[1], std::fmod(work[2], engine.constants.turn), work[3], work[4]};
        const auto [s, c] = turned(value[2]);
        context.local[0] = value[3];
        context.local[5] = value[4];
        context.local = paired(paired(context.local, {c, s, ZERO, ZERO, -s, c, ZERO, ZERO, ZERO, ZERO, ONE, ZERO,
                                                      ZERO, ZERO, ZERO, ONE}),
                               {ONE, ZERO, ZERO, ZERO, ZERO, ONE, ZERO, ZERO, ZERO, ZERO, ONE, ZERO, value[0], value[1],
                                ZERO, ONE});
    }
    void update(Engine& engine, Context& context, PyObject*) override {
        context.local = IDENTITY;
        if (!slow) {
            build(engine, context, false);
            return;
        }
        if (context.first) base = value = items;
        work = base;
    }
};

struct Modifier2D : Step {
    struct Group {
        int first, lanes;
        bool moves, flips, drawn;
        std::array<Pair, 2> start, speed, coef;
    };
    std::array<Group, 3> groups;
    std::array<std::array<float, 2>, 3> speeds{}, coefs{};
    int64_t target;
    bool builds;
    Transform2D* transform = nullptr;

    Modifier2D(const Values& values, const Values& extras)
        : target(extras.integer("transform")), builds(extras.on("builds")) {
        static const char* const kinds[3] = {"translation", "rotation", "scale"};
        for (int at = 0; at < 3; ++at) {
            const std::string kind = kinds[at];
            Group& group = groups[at];
            group.first = at ? at + 1 : 0;
            group.lanes = at == 1 ? 1 : 2;
            group.moves = values.on((kind + "_moves").c_str());
            group.flips = values.on((kind + "_flips").c_str());
            group.drawn = values.on((kind + "_drawn").c_str());
            for (int lane = 0; lane < group.lanes; ++lane) {
                const std::string axis = group.lanes == 1 ? kind : kind + "_" + AXES[lane];
                group.start[lane] = values.span(axis.c_str());
                group.speed[lane] = values.span((axis + "_add").c_str());
                group.coef[lane] = values.span((axis + "_coef").c_str());
            }
        }
    }
    void link(Engine& engine) override {
        transform = dynamic_cast<Transform2D*>(engine.steps[(size_t)target].get());
        if (!transform) {
            PyErr_SetString(PyExc_TypeError, "the 2D modifier's transform step is not a 2D transform model");
            throw Raised{};
        }
    }
    void begin(const Engine& engine) {
        Random random = engine.random(*this, 0);
        for (const Group& group : groups)
            if (group.drawn)
                for (int lane = 0; lane < group.lanes; ++lane)
                    transform->work[group.first + lane] = transform->base[group.first + lane] =
                        within(random, group.start[lane]);
        for (int at = 0; at < 3; ++at) {
            const Group& group = groups[at];
            if (!group.moves) continue;
            for (int lane = 0; lane < group.lanes; ++lane) speeds[at][lane] = within(random, group.speed[lane]);
            for (int lane = 0; lane < group.lanes; ++lane) coefs[at][lane] = within(random, group.coef[lane]);
            if (group.flips)
                for (int lane = 0; lane < group.lanes; ++lane)
                    if (!(random.next() & 1)) speeds[at][lane] = -speeds[at][lane];
        }
    }
    void update(Engine& engine, Context& context, PyObject*) override {
        if (!(context.delays & 0x400)) {
            if (context.first || context.delays & 0x800) begin(engine);
            const float step = context.delta * engine.constants.rate;
            for (int at = 0; at < 3; ++at) {
                const Group& group = groups[at];
                if (!group.moves) continue;
                for (int lane = 0; lane < group.lanes; ++lane) {
                    float& value = transform->base[group.first + lane];
                    transform->work[group.first + lane] = value = step * speeds[at][lane] + value;
                }
                for (int lane = 0; lane < group.lanes; ++lane)
                    speeds[at][lane] = power_of(coefs[at][lane], step) * speeds[at][lane];
            }
        }
        if (builds) transform->build(engine, context, true);
    }
};

struct Reform2D : Step {
    static constexpr const char* SLOTS[5] = {"position_x", "position_y", "rotation", "scale_x", "scale_y"};
    std::array<int64_t, 5> ops{};
    int64_t target;
    float turn, half, pi;
    Transform2D* transform = nullptr;

    Reform2D(const Values& values, const Values& extras)
        : target(extras.integer("transform")), turn(extras.real("degrees", 0)), half(extras.real("degrees", 1)),
          pi(extras.real("degrees", 2)) {
        for (int at = 0; at < 5; ++at) ops[at] = values.integer(SLOTS[at]);
    }
    void link(Engine& engine) override {
        transform = dynamic_cast<Transform2D*>(engine.steps[(size_t)target].get());
        if (!transform) {
            PyErr_SetString(PyExc_TypeError, "the 2D transform expression's step is not a 2D transform model");
            throw Raised{};
        }
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        const Values values{held};
        for (int at = 0; at < 5; ++at) {
            if (values.size(SLOTS[at]) < 2) continue;
            const float raw = values.real(SLOTS[at], 1);
            float& value = transform->work[at];
            value = at == 2 ? combined(ops[at], value * turn, raw) * half * pi : combined(ops[at], value, raw);
        }
        transform->build(engine, context, true);
    }
};

struct Delay : Step {
    Range span;
    int64_t bit;
    int32_t rest = 0;

    Delay(const Values& values, const Values& extras) : span(values.range("frames")), bit(extras.integer("bit")) {}
    void update(Engine& engine, Context& context, PyObject*) override {
        bool ended = false;
        if (context.first) {
            Random random = engine.random(*this, 0);
            rest = (int32_t)frames(random, span);
        } else if (0 < rest) {
            rest -= (int32_t)context.frames;
            ended = rest < 1;
        }
        context.delays = (context.delays & ~(3LL << bit)) | (int64_t)ended << (bit + 1) | (int64_t)(0 < rest) << bit;
    }
    std::vector<uint32_t> held(size_t) const override { return {(uint32_t)rest}; }
};

struct Emission : Step {
    bool spread;
    float stride, carry = ZERO;
    Vec held = ORIGIN;
    int64_t fixed = 0;
    std::vector<float> shares;

    Emission(const Values& values, size_t count)
        : spread(values.on("spread")), stride(values.real("stride")), shares(count, ZERO) {}
    void update(Engine& engine, Context& context, PyObject*) override {
        const Vec position{context.final[12], context.final[13], context.final[14]};
        if (context.first) {
            held = position;
            carry = ZERO;
            fixed = 0;
        }
        if (engine.spawning && !context.ending) {
            if (spread) {
                const float total = length(position[0] - held[0], position[1] - held[1], position[2] - held[2]) + carry;
                const float paces = total / stride;
                const int64_t count = std::fabs(paces) < 0x1p63f ? (int64_t)(uint32_t)(int64_t)paces : 0;
                engine.spawned = std::max(engine.spawned, count);
                carry = total - (float)count * stride;
            }
            fixed = engine.spawned;
        }
        held = position;
    }
    void particle(Engine&, Record& record, size_t slot, Context& context) override {
        if (record.start && context.aheadSet)
            shares[slot] = spread && fixed ? ONE - (float)(uint32_t)(context.ahead - 1) / (float)(uint32_t)fixed : ONE;
    }
};

struct Parent : Step {
    struct Block {
        float rate = ZERO;
        int64_t wait = 0, fade = 0, length = 0;
    };
    bool local, endless = false, started;
    Pair rate{};
    float release = ZERO;
    Range wait{}, fade{}, infinite;
    int64_t spawn;
    Emission* emission = nullptr;
    std::vector<Block> blocks;
    Mat previous = IDENTITY;
    std::array<int64_t, 9> relations{};
    std::array<Vec, 3> kept{};

    Parent(const Values& values, const Values& extras, size_t count)
        : local(values.on("local")), started(extras.on("started")), infinite(extras.range("infinite")),
          spawn(extras.integer("spawn")), blocks(count) {
        for (int at = 0; at < 9; ++at) relations[at] = values.integer(Reform::SLOTS[at]) & 3;
        if (relations[0] == 3 || relations[1] == 3 || relations[2] == 3)
            throw Fault{"a ParentOptions position relation of ForceWord makes the game place the emitter at a value "
                        "it never set"};
        read(values);
    }
    void read(const Values& values) {
        rate = values.span("rate");
        release = values.real("release");
        wait = values.range("wait");
        fade = values.range("fade");
        endless = wait == infinite && fade == infinite;
    }
    void link(Engine& engine) override {
        engine.parent = this;
        if (spawn < 0) return;
        emission = dynamic_cast<Emission*>(engine.steps[(size_t)spawn].get());
        if (!emission) {
            PyErr_SetString(PyExc_TypeError, "the parent step's spawn step is not a spawn model");
            throw Raised{};
        }
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        if (held != Py_None) read(Values{held});
        previous = context.final;
        context.final = composed(engine, context, context.local,
                                 constrained(engine.constants, context.world, context.first, false));
        context.held = kept[0];
        if (context.first) previous = context.final;
    }
    void start(const Engine& engine, Context& context) {
        context.final = previous = composed(engine, context, IDENTITY,
                                            constrained(engine.constants, context.world, true, true));
        context.held = kept[0];
    }
    Mat composed(const Engine& engine, const Context& context, const Mat& local, Mat parent) const {
        if (!context.mirror) return paired(local, parent);
        if (!started || engine.jointed[index]) return paired(mirrored(local), parent);
        for (int row = 0; row < 12; row += 4) parent[row] = -parent[row];
        return paired(local, parent);
    }
    std::vector<std::pair<const char*, std::vector<float>>> instance() const override {
        return {{"previous", {previous.begin(), previous.end()}}};
    }
    Mat constrained(const Constants& constants, const Mat& w, bool first, bool strict) {
        const Vec sizes = scale_part(w);
        Mat unit = w;
        for (int at = 0; at < 12; ++at) {
            const float size = std::fabs(sizes[at / 4]);
            const bool usable = at / 4 == 2 && strict ? constants.tiniest < size : constants.tiniest <= size;
            unit[at] = w[at] * (usable ? ONE / sizes[at / 4] : ZERO);
        }
        const Vec turns = euler_of(unit, constants.quarter);
        for (int lane = 0; lane < 3; ++lane) {
            const int64_t place = relations[lane], turn = relations[3 + lane], size = relations[6 + lane];
            kept[2][lane] = place == 1 || (place == 2 && first) ? w[12 + lane] : first ? ZERO : kept[2][lane];
            kept[1][lane] = turn == 1 || (turn == 2 && first) ? turns[lane] : turn == 2 ? kept[1][lane] : ZERO;
            kept[0][lane] = size == 0 ? ONE : size == 2 && !first ? kept[0][lane] : sizes[lane];
        }
        const Vec &s = kept[0], &r = kept[1], &t = kept[2];
        const float sz = sine_of(r[2]), sy = sine_of(r[1]), sx = sine_of(r[0]);
        const float cz = cosine_of(r[2]), cy = cosine_of(r[1]), cx = cosine_of(r[0]);
        const float yx = sy * sx, xy = sx * cy, nx = -cx;
        const Mat rotation{cz * cy - sz * yx, sz * cy + cz * yx, sy * nx, ZERO, sz * nx, cz * cx, sx, ZERO,
                           cz * sy + sz * xy, sy * sz - cz * xy, cy * cx, ZERO, ZERO, ZERO, ZERO, ONE};
        const Mat sized{s[0], ZERO, ZERO, ZERO, ZERO, s[1], ZERO, ZERO, ZERO, ZERO, s[2], ZERO, ZERO, ZERO, ZERO, ONE};
        return paired(paired(sized, rotation),
                      {ONE, ZERO, ZERO, ZERO, ZERO, ONE, ZERO, ZERO, ZERO, ZERO, ONE, ZERO, t[0], t[1], t[2], ONE});
    }
    static int64_t held(Random& random, const Range& range) {
        return std::max<int64_t>((int32_t)ranged(random.next(), range[0], range[1] + 1), 0);
    }
    static Mat mirrored(Mat m) {
        for (int row = 0; row < 16; row += 4) m[row] = -m[row];
        return m;
    }
    float inherited(size_t slot) const {
        const Block& block = blocks[slot];
        if (!local || endless || block.wait >= 1) return block.rate;
        return !block.length ? release : (float)block.fade / (float)block.length * (block.rate - release) + release;
    }
    static Mat blended(const Engine& engine, const Mat& near, const Mat& far, float by) {
        return blend(near, far, by, engine.constants.epsilon, engine.constants.most, engine.constants.whole);
    }
    void begin(const Engine& engine, Record& record, size_t slot, Block& block, Random& random,
               const Context& context) {
        if (local) {
            const float drawn = within(random, rate);
            block.rate = drawn < ZERO ? ZERO : drawn < ONE ? drawn : ONE;
        } else {
            block.rate = ZERO;
        }
        if (local && !endless) {
            block.wait = held(random, wait);
            block.fade = block.length = held(random, fade);
        } else {
            block.wait = block.fade = block.length = 0;
        }
        record.transform = context.final;
        if (emission && emission->spread)
            record.transform = blended(engine, previous, record.transform, emission->shares[slot]);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (record.start) {
            Random random = engine.random(*this, (uint32_t)slot);
            begin(engine, record, slot, blocks[slot], random, context);
            return;
        }
        rest(engine, record, slot, context);
    }
    void rest(Engine& engine, Record& record, size_t slot, Context& context) override {
        Block& block = blocks[slot];
        if (!local) return;
        if (!endless) {
            block.wait -= context.frames;
            if (block.wait < 0) {
                const int64_t left = block.wait + block.fade;
                block.wait = 0;
                block.fade = std::max<int64_t>(left, 0);
            }
        }
        const float by = inherited(slot);
        record.transform = context.mirror
                               ? mirrored(blended(engine, mirrored(record.transform), mirrored(context.final), by))
                               : blended(engine, record.transform, context.final, by);
    }
};

Quat faced(const Constants& constants, const Mat& turned, const Context& context) {
    const Mat& v = context.view;
    const float shared = ZERO * v[6];
    float x = v[10] - shared, y = v[2] * ZERO + v[10] * NEGATIVE, z = shared - v[2];
    const float squared = z * z + (x * x + y * y);
    if (!(squared > constants.small)) return quaternion(turned);
    const float span = root(squared), scale = span < constants.epsilon ? ONE : ONE / span;
    x = x * scale;
    y = y * scale;
    z = z * scale;
    const float tilt = y * ZERO, a = tilt - z, b = x * NEGATIVE + z * ZERO, c = x - tilt;
    const float reach = root(c * c + (a * a + b * b)), shrink = reach < constants.epsilon ? ONE : ONE / reach;
    return quaternion(based(turned, {x, y, z, ZERO}, UP_ROW, {a * shrink, b * shrink, c * shrink, ZERO}));
}

Quat upright(const Constants& constants, const Mat& turned, const Vec& at, const Context& context) {
    const Mat& w = context.camera;
    const float dz = w[14] - at[2], dx = w[12] - at[0], dy = w[13] - at[1];
    const float a = dx * ZERO + dz * NEGATIVE, b = dy * ZERO - dx, c = dz + dy * NEGATIVE;
    const float squared = b * b + (c * c + a * a);
    if (!(squared > constants.small)) return quaternion(turned);
    const float span = root(squared), scale = span < constants.epsilon ? ONE : ONE / span;
    const float x = c * scale, y = a * scale, z = b * scale;
    return quaternion(based(turned, {x, y, z, ZERO}, UP_ROW, {y * ZERO - z, z * ZERO + x * NEGATIVE,
                                                              x + y * NEGATIVE, ZERO}));
}

Quat sighted(const Constants& constants, const Mat& turned, const Vec& at, const Context& context) {
    const Mat& w = context.camera;
    const float dy = w[13] - at[1], dz = w[14] - at[2], dx = w[12] - at[0];
    Vec up;
    for (int lane = 0; lane < 3; ++lane) up[lane] = (ZERO * w[lane] + w[4 + lane]) + ZERO * w[8 + lane];
    const float k0 = up[1] * dz - dy * up[2], k1 = up[2] * dx - dz * up[0], k2 = up[0] * dy - dx * up[1];
    const float side = k2 * k2 + (k0 * k0 + k1 * k1);
    if (!(side > constants.small)) return quaternion(turned);
    const float span = root(dz * dz + (dx * dx + dy * dy)), reach = root(side);
    const float across = reach < constants.epsilon ? ONE : ONE / reach;
    const float along = span < constants.epsilon ? ONE : ONE / span;
    const float a = k0 * across, b = k1 * across, c = k2 * across, nx = dx * along, ny = dy * along, nz = dz * along;
    return quaternion(based(turned, {a, b, c, ZERO}, {ny * c - b * nz, nz * a - c * nx, nx * b - a * ny, ZERO},
                            {nx, ny, nz, ZERO}));
}

Quat corrected(const Constants& constants, const Mat& turned, int64_t mode, bool placed, const Vec& at,
               const Context& context) {
    if (!context.viewed) return quaternion(turned);
    const Mat& v = context.view;
    if (mode == 1)
        return quaternion(based(turned, {v[0], v[4], v[8], ZERO}, {v[1], v[5], v[9], ZERO}, {v[2], v[6], v[10], ZERO}));
    if (mode == 2) return faced(constants, turned, context);
    if (placed && mode == 4) return upright(constants, turned, at, context);
    if (placed && mode == 3) return sighted(constants, turned, at, context);
    return quaternion(turned);
}

struct Shape : Step {
    enum Kind { NONE, BOX, SPHERE, CYLINDER };
    bool present, extended = false, equidistant = false, outer = false, recalc = false, inner_due = false,
                  outer_due = false;
    Kind kind = NONE;
    Vec low{}, high{}, turn{};
    int64_t axis = 0, seek = 0, order = 0, correct = 0;
    std::array<int64_t, 3> counts{};
    Quat spin{};
    Pair first{}, second{};
    uint32_t entries = 0, steps = 0;
    std::vector<float> table, last;

    Shape(const Values& values, const Values& extras) : present(values.present()) {
        if (!present) return;
        const std::string shape = extras.text("shape");
        kind = shape == "box" ? BOX : shape == "sphere" ? SPHERE : shape == "cylinder" ? CYLINDER : NONE;
        read(values);
        axis = values.integer("axis");
        extended = values.on("extended");
        turn = values.vector("rotation");
        order = values.integer("order");
        correct = values.integer("correct");
        spin = quaternion(rotation_matrix(turn, order));
        if (kind != NONE) {
            first = extras.span("first");
            second = extras.span("second");
        }
        equidistant = values.on("equidistant");
        outer = values.on("outer");
        recalc = values.on("recalc");
        if (!equidistant) return;
        const uint32_t around = (uint32_t)counts[1], most = (uint32_t)extras.integer("most");
        const uint32_t capped = around < most ? around : most, least = (uint32_t)extras.integer("least");
        entries = capped > least ? capped : least;
        steps = (uint32_t)extras.integer("steps");
        table.assign((size_t)entries * (outer ? 2 : 1), ZERO);
        inner_due = true;
        outer_due = outer;
    }
    void read(const Values& values) {
        for (int at = 0; at < 3; ++at) {
            const Pair range = values.span(AXES[at]);
            low[at] = range[0];
            high[at] = range[1];
        }
        counts = {values.integer("count"), values.integer("around"), values.integer("along")};
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        if (held != Py_None) read(Values{held});
        last = table;
        if (correct)
            spin = corrected(engine.constants, rotation_matrix(turn, order), correct, true,
                             {context.final[12], context.final[13], context.final[14]}, context);
        if (inner_due)
            build(table.data(), outer ? low[0] : (low[0] + high[0]) * HALF, outer ? low[2] : (low[2] + high[2]) * HALF,
                  context.final);
        if (outer_due) build(table.data() + entries, high[0], high[2], context.final);
        inner_due = equidistant && recalc;
        outer_due = inner_due && outer;
    }
    std::vector<std::pair<const char*, std::vector<float>>> instance() const override {
        const Mat turned = spun(spin, ZERO, ZERO, ZERO);
        return {{"table", last},
                {"entries", {(float)entries}},
                {"spin", {spin.begin(), spin.end()}},
                {"spun", {turned.begin(), turned.end()}},
                {"range", {low[0], high[0], low[1], high[1], low[2], high[2]}},
                {"extension", {first[0], first[1], second[0], second[1]}},
                {"counts", {(float)counts[0], (float)counts[1], (float)counts[2]}},
                {"axis", {(float)axis}}};
    }
    Mat placing(const Mat& e) const {
        const float x = spin[0], y = spin[1], z = spin[2], w = spin[3];
        const float x2 = x + x, y2 = y + y, z2 = z + z;
        const float xx = x * x2, yy = y * y2, zz = z * z2;
        const float p0 = x * z2, p1 = x * y2, p2 = y * z2, r0 = w * y2, r1 = w * z2, r2 = w * x2;
        const std::array<float, 9> c = {ONE - yy - zz, p1 + r1, p0 - r0, p1 - r1, ONE - xx - zz,
                                        p2 + r2, p0 + r0, p2 - r2, ONE - xx - yy};
        const float none = ZERO * ZERO;
        Mat m;
        for (int lane = 0; lane < 4; ++lane) {
            const float e0 = e[lane], e1 = e[4 + lane], e2 = e[8 + lane], e3 = e[12 + lane];
            m[lane] = (c[2] * e2 + none * e3) + (c[1] * e1 + c[0] * e0);
            m[4 + lane] = (c[5] * e2 + none * e3) + (c[4] * e1 + c[3] * e0);
            m[8 + lane] = (c[6] * e0 + c[7] * e1) + (none * e3 + c[8] * e2);
            m[12 + lane] = (e0 * ZERO + e1 * ZERO) + (e2 * ZERO + e3);
        }
        return m;
    }
    Vec traced(const Mat& m, float t, float rx, float rz) const {
        const float a = t * first[1] + first[0], s = sine_of(a), x = cosine_of(a) * rx, z = s * rz;
        const float w = (z * m[11] + (x * m[3] + ZERO * m[7])) + m[15];
        const float inverse = w != ZERO ? ONE / w : ZERO;
        Vec out;
        for (int lane = 0; lane < 3; ++lane)
            out[lane] = inverse * ((z * m[8 + lane] + (x * m[lane] + ZERO * m[4 + lane])) + m[12 + lane]);
        return out;
    }
    float along(const std::vector<float>& lengths, float at) const {
        const uint32_t index = (uint32_t)(int64_t)std::floor(at);
        if (index == entries - 1) return lengths[entries - 1];
        const float part = at - (float)(int64_t)index;
        return (ONE - part) * lengths[index] + part * lengths[index + 1];
    }
    void build(float* out, float rx, float rz, const Mat& placed) const {
        const Mat m = placing(placed);
        const float least = rx < rz ? rx : rz, scale = least > ONE ? least : ONE;
        rx = rx / scale;
        rz = rz / scale;
        const float span = extended ? ONE : HALF, last = (float)(int64_t)(entries - 1);
        std::vector<float> lengths(entries, ZERO);
        Vec before = traced(m, ZERO, rx, rz);
        for (uint32_t at = 1; at < entries; ++at) {
            const Vec now = traced(m, span * ((float)(int64_t)at / last), rx, rz);
            const float dx = now[0] - before[0], dy = now[1] - before[1], dz = now[2] - before[2];
            lengths[at] = std::sqrt(dz * dz + (dx * dx + dy * dy)) + lengths[at - 1];
            before = now;
        }
        const float total = lengths[entries - 1] / last;
        float low_at = ZERO;
        for (uint32_t at = 0; at < entries; ++at) {
            const float goal = total * (float)(int64_t)at;
            float high_at = last;
            for (uint32_t step = 0; step < steps; ++step) {
                const float middle = (high_at + low_at) * HALF;
                const float product = (goal - along(lengths, low_at)) * (goal - along(lengths, middle));
                if (product > ZERO)
                    low_at = middle;
                else
                    high_at = middle;
            }
            low_at = (low_at + high_at) * HALF;
            out[at] = span * (low_at / last);
        }
    }
    float mapped(const float* values, float t) const {
        const float last = (float)(int64_t)(entries - 1);
        const bool upper = !extended && t > HALF;
        const float at = extended ? last * t : upper ? ((t + -HALF) + (t + -HALF)) * last : (t + t) * last;
        const uint32_t index = (uint32_t)(int64_t)std::floor(at);
        float value;
        if (index == entries - 1)
            value = values[entries - 1];
        else {
            const float part = at - (float)(int64_t)index;
            value = (ONE - part) * values[index] + part * values[index + 1];
        }
        return upper ? value + HALF : value;
    }
    Vec spaced(const float* values, float angle, float height, float rx, float y, float rz) const {
        const float a = mapped(values, angle) * first[1] + first[0];
        float x = rx * cosine_of(a), z = rz * sine_of(a);
        if (extended) {
            const float scale = height * second[1] + second[0];
            x = x * scale;
            z = z * scale;
        }
        return {x, y, z};
    }
    Vec even(const Engine& engine, Random& random, const Context& context) {
        auto [angle, height] = cut(engine, context);
        seek = (int64_t)(uint32_t)(seek + 1);
        if (angle == -ONE) angle = real(random);
        if (height == -ONE) height = real(random);
        const float reach = real(random), y = height * (high[1] - low[1]) + low[1];
        if (outer) {
            const Vec near = spaced(table.data(), angle, height, low[0], y, low[2]);
            const Vec far = spaced(table.data() + entries, angle, height, high[0], y, high[2]);
            return {(far[0] - near[0]) * reach + near[0], far[1], (far[2] - near[2]) * reach + near[2]};
        }
        return spaced(table.data(), angle, height, (high[0] - low[0]) * reach + low[0], y,
                      (high[2] - low[2]) * reach + low[2]);
    }
    static int64_t divided(int64_t count, const Context& context) {
        if (!count) return 0;
        const float scaled = (float)count * context.volume * context.amount;
        return (int64_t)(scaled <= ONE ? ONE : scaled);
    }
    Vec box(Random& random, const Context& context) {
        const int64_t count = divided(counts[0], context);
        const bool free = !count;
        const int64_t along = free ? random.next() % 3 : axis;
        if (along < 0 || along > 2)
            throw Fault{"a box divided along an axis other than X, Y or Z makes the game read past its three axes"};
        Vec out;
        for (int at = 0; at < 3; ++at)
            out[at] = along != at || free ? spread(random)
                      : count == 1        ? ZERO
                                          : (float)seek / (float)(count - 1) * TWO - ONE;
        if (!free) seek = seek < count - 1 ? seek + 1 : 0;
        out[along] = high[along] * out[along];
        bool inside = std::fabs(out[along]) <= low[along];
        for (const int64_t at : {(along + 1) % 3, (along + 2) % 3}) {
            float value = out[at];
            if (inside) {
                const float sign = value == ZERO ? ZERO : ZERO < value ? ONE : -ONE;
                value = (high[at] - low[at]) * value + low[at] * sign;
                inside = std::fabs(value) <= low[at];
            } else {
                value = value * high[at];
            }
            out[at] = value;
        }
        if (extended) {
            const float rate = ZERO < high[1] ? (high[1] + out[1]) * HALF / high[1] : ZERO;
            out[0] = (rate * first[1] + first[0]) * out[0];
            out[2] = (rate * second[1] + second[0]) * out[2];
        }
        return out;
    }
    Pair cut(const Engine& engine, const Context& context) const {
        const int64_t along = divided(counts[2], context), around = divided(counts[1], context);
        const int64_t by = along ? along : 1;
        const int64_t left = seek % by, step = (seek / by + left) % (around ? around : 1);
        float angle;
        if (!around)
            angle = -ONE;
        else if (first[1] != engine.constants.turn)
            angle = around < 2 ? HALF : (float)step / (float)(around - 1);
        else
            angle = (float)step / (float)around;
        const float height = !along ? -ONE : along < 2 ? HALF : (float)left / (float)(along - 1);
        return {angle, height};
    }
    Pair ring(const Engine& engine, Random& random, float angle) const {
        if (angle == -ONE && !extended) {
            const float a = spread(random);
            const float b = spread(random);
            if (!(engine.constants.small <= b * b + a * a)) return {ONE, ZERO};
            const float size = root(b * b + a * a);
            if (engine.constants.epsilon <= size) {
                const float scale = ONE / size;
                return {scale * a, scale * b};
            }
            return {a, b};
        }
        if (angle == -ONE) angle = real(random);
        const auto [sine, cosine] = turned(angle * first[1] + first[0]);
        return {cosine, sine};
    }
    Vec cylinder(const Engine& engine, Random& random, const Context& context) {
        auto [angle, height] = cut(engine, context);
        seek = (int64_t)(uint32_t)(seek + 1);
        const auto [cosine, sine] = ring(engine, random, angle);
        const float reach = (float)random.next() * UNIT;
        if (height == -ONE) height = real(random);
        float x = ((high[0] - low[0]) * reach + low[0]) * cosine;
        float z = ((high[2] - low[2]) * reach + low[2]) * sine;
        const float y = (high[1] - low[1]) * height + low[1];
        if (extended) {
            const float scale = height * second[1] + second[0];
            x = x * scale;
            z = z * scale;
        }
        return {x, y, z};
    }
    Vec ball(const Engine& engine, Random& random, float angle, float height) const {
        if (angle == -ONE && height == -ONE && !extended) {
            const float x = spread(random);
            const float y = spread(random);
            const float z = spread(random);
            if (!(engine.constants.small <= x * x + y * y + z * z)) return {ONE, ZERO, ZERO};
            const float size = root(x * x + y * y + z * z);
            if (engine.constants.epsilon <= size) {
                const float scale = ONE / size;
                return {scale * x, scale * y, scale * z};
            }
            return {x, y, z};
        }
        if (angle == -ONE) angle = real(random);
        if (height == -ONE) height = real(random);
        const auto [rise, flat] = turned(height * second[1] + second[0]);
        const auto [sine, cosine] = turned(angle * first[1] + first[0]);
        return {cosine * flat, rise, sine * flat};
    }
    Vec sphere(const Engine& engine, Random& random, const Context& context) {
        const auto [angle, height] = cut(engine, context);
        seek = (int64_t)(uint32_t)(seek + 1);
        const Vec at = ball(engine, random, angle, height);
        const float reach = (float)random.next() * UNIT;
        return {((high[0] - low[0]) * reach + low[0]) * at[0], ((high[1] - low[1]) * reach + low[1]) * at[1],
                ((high[2] - low[2]) * reach + low[2]) * at[2]};
    }
    Vec made(const Engine& engine, Random& random, const Context& context) {
        const Vec at = kind == BOX      ? box(random, context)
                       : kind == SPHERE ? sphere(engine, random, context)
                       : kind == CYLINDER && equidistant ? even(engine, random, context)
                       : kind == CYLINDER ? cylinder(engine, random, context)
                                          : ORIGIN;
        return rotated(spin, at);
    }
    void particle(Engine& engine, Record& record, size_t, Context& context) override {
        if (!record.start || record.reusePosition || record.projected) return;
        Vec at = ORIGIN;
        if (present) {
            Random random = engine.random(*this, record.spawnNo);
            at = made(engine, random, context);
        }
        record.position = record.assignedPosition ? added(at, record.position) : at;
        record.save(engine.constants.least);
        if (context.first) record.prevGlobal = record.world();
    }
};

struct Shape2D : Step {
    bool present;
    float units;
    Pair x{}, y{};
    int64_t kind = 0;
    uint32_t count = 0, seek = 0, axis = 0;
    std::array<float, 4> rows{ONE, ZERO, ZERO, ONE};

    Shape2D(const Values& values, const Values& extras) : present(values.present()), units(extras.real("units")) {
        if (!present) return;
        read(values);
        kind = values.integer("kind");
        axis = (uint32_t)values.integer("axis");
        const auto [s, c] = turned(values.real("rotation"));
        rows = {c, s, -s, c};
    }
    void read(const Values& values) {
        x = values.span("x");
        y = values.span("y");
        count = (uint32_t)values.integer("count");
    }
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) read(Values{held});
    }
    uint32_t divisions(const Context& context) const {
        const float scaled = context.volume * context.amount * (float)count;
        return (uint32_t)_mm_cvttss_si64(_mm_max_ss(_mm_set_ss(scaled), _mm_set_ss(ONE)));
    }
    Pair placed(float px, float py) const {
        px = px * units;
        py = py * units;
        return {(rows[0] * px + py * rows[2]) + ZERO, (rows[1] * px + py * rows[3]) + ZERO};
    }
    Pair circle(const Engine& engine, Random& random, const Context& context) {
        const uint32_t steps = count ? divisions(context) : 0;
        float px, py;
        if (steps) {
            const float angle = (float)seek / (float)steps * engine.constants.turn;
            px = cosine_of(angle);
            py = sine_of(angle);
            seek = seek < steps - 1 ? seek + 1 : 0;
        } else {
            px = spread(random);
            py = spread(random);
        }
        const float t = real(random), xd = py == ZERO && px == ZERO ? ONE : px;
        const float size = std::sqrt(xd * xd + py * py), inverse = size < engine.constants.epsilon ? ONE : ONE / size;
        return placed(xd * inverse * ((x[1] - x[0]) * t + x[0]), py * inverse * ((y[1] - y[0]) * t + y[0]));
    }
    Pair box(Random& random, const Context& context) {
        const float span_x = x[1] - x[0], span_y = y[1] - y[0];
        uint32_t steps = count ? divisions(context) : 0;
        const bool free = !steps;
        float first = ZERO, second = ZERO, a, b;
        if (free) {
            first = real(random);
            second = real(random);
            a = first;
            b = second;
        } else if (axis == 0) {
            a = steps < 2 ? ZERO : (float)seek / (float)(steps - 1);
            steps = steps < 2 ? 1 : steps;
            b = second = real(random);
        } else {
            a = first = real(random);
            b = axis == 1 ? steps < 2 ? ZERO : (float)seek / (float)(steps - 1) : (second = real(random));
        }
        a = (a + a) + -ONE;
        b = (b + b) + -ONE;
        float px = a * x[1], py = b * y[1];
        const bool inside = x[0] >= std::fabs(px) && !(y[0] < std::fabs(py));
        if (inside && free && !(random.next() & 1)) {
            const float moved = span_x * first + x[0];
            px = first < HALF ? -moved : moved;
            py = b * (span_y * first + y[0]);
        } else if (inside && free) {
            const float moved = span_y * second + y[0];
            py = second < HALF ? -moved : moved;
            px = a * (span_x * second + x[0]);
        } else if (inside && axis == 1) {
            px = x[0] + span_x * first;
            if (HALF > first) px = -px;
        } else if (inside && axis == 0) {
            py = y[0] + span_y * second;
            if (HALF > second) py = -py;
        }
        if (!free) seek = seek < steps - 1 ? seek + 1 : 0;
        return placed(px, py);
    }
    Pair made(const Engine& engine, Random& random, const Context& context) {
        return kind == 1 ? circle(engine, random, context) : kind == 0 ? box(random, context) : Pair{ZERO, ZERO};
    }
    void particle(Engine& engine, Record& record, size_t, Context& context) override {
        if (!record.start) return;
        Random random = engine.random(*this, record.spawnNo);
        const Pair at = present ? made(engine, random, context) : Pair{ZERO, ZERO};
        const Vec& p = record.position;
        record.position =
            record.assignedPosition ? Vec{at[0] + p[0], at[1] + p[1], ZERO + p[2]} : Vec{at[0], at[1], ZERO};
    }
    std::vector<uint32_t> held(size_t) const override { return {seek}; }
};

Quat arc(const Vec& a, const Vec& b, const Constants& constants) {
    if (a[0] == b[0] && a[1] == b[1] && a[2] == b[2]) return {ZERO, ZERO, ZERO, ONE};
    const float dot = a[1] * b[1] + a[0] * b[0] + a[2] * b[2];
    float x, y, z;
    if (dot < -constants.aligned || constants.aligned < dot) {
        const Vec& axis = b[1] < -constants.aligned || constants.aligned < b[1] ? AXIS_X : AXIS_Y;
        x = axis[2] * b[1] - axis[1] * b[2];
        y = axis[0] * b[2] - axis[2] * b[0];
        z = axis[1] * b[0] - axis[0] * b[1];
    } else {
        x = a[2] * b[1] - a[1] * b[2];
        y = b[2] * a[0] - a[2] * b[0];
        z = a[1] * b[0] - b[1] * a[0];
    }
    const float size = length(x, y, z);
    const float scale = size < constants.epsilon ? ONE : ONE / size, near = ONE + dot, far = ONE - dot;
    const float sine = root(far < ZERO ? ZERO : far * HALF);
    return {x * scale * sine, y * scale * sine, z * scale * sine, root(near < ZERO ? ZERO : near * HALF)};
}

Vec scattered(Random& random, const Vec& base, const Pair& spread, const Constants& constants) {
    const float least = constants.epsilon;
    const Vec n = normalized(base[0], base[1], base[2], least);
    const float low = spread[0], high = spread[1];
    if (low == ZERO && high == ZERO) return n;
    const float half = ((high + low - low) * (float)random.next() * UNIT + low) * HALF;
    const float angle = real(random) * constants.turn + ZERO;
    const auto [sine, cosine] = turned(half);
    const auto [side, forward] = turned(angle);
    const float x = cosine, y = sine * forward, z = side * sine;
    const float along = n[0] * AXIS_X[0] + n[1] * AXIS_X[1] + n[2] * AXIS_X[2];
    if (constants.straight <= (double)std::fabs(along)) return normalized(along < ZERO ? -x : x, y, z, least);
    const Quat q = arc(n, AXIS_X, constants);
    const float tx = (z * q[1] - y * q[2]) * TWO, ty = (q[2] * x - z * q[0]) * TWO, tz = (q[0] * y - x * q[1]) * TWO;
    return normalized(q[3] * tx + x + (q[1] * tz - ty * q[2]), q[2] * tx - tz * q[0] + (q[3] * ty + y),
                      z + q[3] * tz + (q[0] * ty - tx * q[1]), least);
}

struct Velocity : Step {
    struct Block {
        int64_t launch = 0, weigh = 0;
        bool inherited = false;
    };
    bool present, world = false, legacy = false, launches = false, weighs = false, inherit = false, tracked = false,
         local = false;
    bool condition, unturned;
    std::array<Pair, 3> direction{};
    Pair speed{}, drag{}, fall{}, spread{}, share{}, reach{};
    Vec offset{}, size{}, last{}, moved{};
    int64_t kind = 0, shaped;
    Range launch{}, weigh{};
    std::vector<Block> blocks;
    const Shape* shape = nullptr;

    Velocity(const Values& values, const Values& extras, size_t count)
        : present(values.present()), condition(extras.on("condition")), unturned(extras.on("unturned")),
          shaped(extras.integer("shape")) {
        if (!present) return;
        read(values);
        world = values.on("world");
        legacy = world && values.on("legacy");
        launches = values.on("launch_delayed");
        weighs = values.on("weigh_delayed");
        if (launches) launch = values.range("launch");
        if (weighs) weigh = values.range("weigh");
        inherit = values.on("inherit");
        local = values.on("local");
        share = values.span("share");
        reach = values.span("reach");
        blocks.resize(count);
    }
    void read(const Values& values) {
        for (int at = 0; at < 3; ++at) direction[at] = values.span(AXES[at]);
        speed = values.span("speed");
        drag = values.span("drag");
        fall = values.span("fall");
        kind = values.integer("kind");
        spread = values.span("spread");
        offset = values.vector("offset");
        size = values.vector("size");
    }
    void link(Engine& engine) override {
        shape = dynamic_cast<const Shape*>(engine.steps[(size_t)shaped].get());
        if (!shape) {
            PyErr_SetString(PyExc_TypeError, "the velocity step's shape step is not a shape model");
            throw Raised{};
        }
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        if (held != Py_None) read(Values{held});
        if (!inherit) return;
        Vec at{context.final[12], context.final[13], context.final[14]};
        const Mat& from = tracked ? context.owner : context.world;
        if (local)
            for (int lane = 0; lane < 3; ++lane) at[lane] = at[lane] - from[12 + lane];
        if (tracked) {
            const float x = at[0] - last[0], y = at[1] - last[1], z = at[2] - last[2];
            const float span = root(z * z + (x * x + y * y));
            moved = ORIGIN;
            if (span > engine.constants.epsilon) {
                const float kept = span < reach[0] ? reach[0] : span < reach[1] ? span : reach[1];
                const float inverse = ONE / span;
                moved = {x * inverse * kept, y * inverse * kept, z * inverse * kept};
            }
        }
        tracked = true;
        last = at;
    }
    static Vec unturn(const Mat& m, const Vec& v, float least) {
        Vec out;
        for (int row = 0; row < 3; ++row) {
            const float a = m[4 * row], b = m[4 * row + 1], c = m[4 * row + 2];
            const float span = root(c * c + (a * a + b * b));
            const float scale = span < least ? ONE : ONE / span;
            out[row] = (v[0] * (a * scale) + v[1] * (b * scale)) + v[2] * (c * scale);
        }
        return out;
    }
    void inherited(const Engine& engine, Record& record, Random& random) const {
        const float rate = within(random, share), second = engine.constants.second;
        const Vec pushed{moved[0] * rate * second, moved[1] * rate * second, rate * moved[2] * second};
        const bool plain = unturned || record.useVelocityWorldCoordinates;
        record.velocity = added(plain ? pushed : unturn(record.transform, pushed, engine.constants.epsilon),
                                record.velocity);
    }
    Vec normal(const Engine& engine, Record& record) const {
        const Quat& q = shape->spin;
        Vec along = offset;
        if (size[0] != ONE || size[1] != ONE || size[2] != ONE) {
            const Vec at = shape->present ? rotated({-q[0], -q[1], -q[2], q[3]}, record.position) : record.position;
            along = {size[0] * at[0] + offset[0] - at[0], size[1] * at[1] + offset[1] - at[1],
                     at[2] * size[2] + offset[2] - at[2]};
        }
        const float reach = length(along[0], along[1], along[2]);
        const float scale = reach < engine.constants.epsilon ? ONE : ONE / reach;
        along = {along[0] * scale, along[1] * scale, along[2] * scale};
        record.useVelocityWorldCoordinates = world;
        return shape->present && !world ? rotated(q, along) : along;
    }
    static bool waited(int64_t& block, bool delayed, const Range& range, bool begin, Random& random,
                       const Context& context) {
        if (!delayed) return begin;
        if (begin)
            block = frames(random, range);
        else if (block > 0)
            block -= context.frames;
        else
            return false;
        return block < 1;
    }
    Vec aim(const Engine& engine, Record& record, Random& random) const {
        const float least = engine.constants.epsilon;
        if (kind == 2) {
            const Vec& at = record.position;
            const float reach = length(at[0], at[1], at[2]);
            const float scale = reach < least ? ONE : ONE / reach;
            return {at[0] * scale, at[1] * scale, at[2] * scale};
        }
        if (kind == 3) {
            const Vec base = record.assignedVelocity ? record.velocity
                                                     : Vec{direction[0][0], direction[1][0], direction[2][0]};
            return scattered(random, base, spread, engine.constants);
        }
        if (kind == 1 && (!condition || shape->present)) return normal(engine, record);
        if (shape->present && kind != 0)
            throw Fault{"a velocity type outside 0 to 3 with an emitter shape makes the game aim along a leftover "
                        "register"};
        const float x = within(random, direction[0]);
        const float y = within(random, direction[1]);
        const float z = within(random, direction[2]);
        record.useVelocityWorldCoordinates = world;
        record.useLegacyVelocityWorldCoordinates = legacy;
        return normalized(x, y, z, least);
    }
    static void stopped(Record& record) {
        record.velocity = ORIGIN;
        record.velocityCoef = ONE;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive || record.projected) return;
        const bool start = record.start;
        if (!present || context.delays & 1) {
            if (start) {
                stopped(record);
                record.gravity = record.gravityAccume = ZERO;
            }
            return;
        }
        Block& block = blocks[slot];
        Random random = engine.random(*this, record.spawnNo);
        const bool begin = start || context.delays & 2;
        const bool launched = waited(block.launch, launches, launch, begin, random, context);
        const bool weighed = waited(block.weigh, weighs, weigh, begin, random, context);
        const Constants& constants = engine.constants;
        if (launched) {
            const Vec aimed = aim(engine, record, random);
            float pace = std::fabs(speed[1]) <= constants.epsilon ? speed[0] : within(random, speed);
            pace = pace * constants.second;
            const Vec moved{aimed[0] * pace, aimed[1] * pace, aimed[2] * pace};
            if (start) {
                record.velocity = moved;
                record.postTransformPositionOffset = ORIGIN;
            } else {
                record.velocity = added(moved, record.velocity);
            }
        } else if (start) {
            stopped(record);
        }
        if (!weighed) {
            if (start) record.gravity = record.gravityAccume = ZERO;
        } else if (fall[0] == ZERO && fall[1] == ZERO) {
            record.gravity = record.gravityAccume = ZERO;
        } else {
            record.gravityAccume = ZERO;
            record.gravity = within(random, fall) * constants.hour * constants.gravity;
        }
        if (launched) record.velocityCoef = within(random, drag);
        if (!inherit || block.inherited == !launched) return;
        block.inherited = !launched;
        if (!launched) inherited(engine, record, random);
    }
};

struct Velocity2D : Step {
    struct Block {
        int64_t launch = 0, weigh = 0;
    };
    bool present, launches = false, weighs = false;
    Pair angle{}, speed{}, drag{}, fall{}, offset{}, size{};
    int64_t kind = 0, shaped;
    Range launch{}, weigh{};
    float units, gravity;
    std::vector<Block> blocks;
    const Shape2D* shape = nullptr;

    Velocity2D(const Values& values, const Values& extras, size_t count)
        : present(values.present()), shaped(extras.integer("shape")), units(extras.real("units")),
          gravity(extras.real("gravity")), blocks(count) {
        if (!present) return;
        read(values);
        launches = values.on("launch_delayed");
        weighs = values.on("weigh_delayed");
        launch = values.range("launch");
        weigh = values.range("weigh");
    }
    void read(const Values& values) {
        angle = values.span("angle");
        speed = values.span("speed");
        drag = values.span("drag");
        fall = values.span("fall");
        offset = values.span("offset");
        size = values.span("size");
        kind = values.integer("kind");
    }
    void link(Engine& engine) override {
        shape = dynamic_cast<const Shape2D*>(engine.steps[(size_t)shaped].get());
        if (!shape) {
            PyErr_SetString(PyExc_TypeError, "the 2D velocity step's shape step is not a 2D shape model");
            throw Raised{};
        }
    }
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) read(Values{held});
    }
    static Pair normal(float x, float y, float least) {
        const float reach = std::sqrt(x * x + y * y);
        if (least > reach) return {x, y};
        const float inverse = ONE / reach;
        return {x * inverse, y * inverse};
    }
    Pair aim(const Engine& engine, const Record& record, Random& random) const {
        const float least = engine.constants.epsilon, px = record.position[0], py = record.position[1];
        if (kind == 2) return normal(px, py, least);
        if (kind == 1 && shape->present && size[0] == ONE && size[1] == ONE) return normal(offset[0], offset[1], least);
        if (kind == 1 && shape->present)
            return normal((px * size[0] + offset[0] * units) - px, (py * size[1] + offset[1] * units) - py, least);
        if (shape->present && kind != 0)
            throw Fault{"a Velocity2D velocityType outside 0 to 2 with an EmitterShape2D makes the game aim along a "
                        "leftover register"};
        const float turn = within(random, angle);
        return {cosine_of(turn), sine_of(turn)};
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        const bool start = record.start;
        if (!present || context.delays & 1) {
            if (start) record.velocity[0] = record.velocity[1] = record.gravityAccume = record.velocityCoef =
                           record.gravity = ZERO;
            return;
        }
        Random random = engine.random(*this, record.spawnNo);
        Block& block = blocks[slot];
        const bool draw = start || context.delays & 2;
        const bool launched = Velocity::waited(block.launch, launches, launch, draw, random, context);
        const bool weighed = Velocity::waited(block.weigh, weighs, weigh, draw, random, context);
        const Constants& constants = engine.constants;
        if (launched) {
            const Pair aimed = aim(engine, record, random);
            float pace = speed[0];
            if (pace > constants.small || (double)speed[1] < -constants.tiny) pace = speed[1] * spread(random) + pace;
            pace = pace * constants.second;
            const float vx = aimed[0] * pace, vy = aimed[1] * pace;
            record.velocity[0] = start ? vx : vx + record.velocity[0];
            record.velocity[1] = start ? vy : vy + record.velocity[1];
            if (!weighed && start) record.gravity = record.gravityAccume = ZERO;
        } else if (start) {
            record.velocity = ORIGIN;
            record.velocityCoef = ONE;
            if (!weighed) {
                record.gravity = record.gravityAccume = ZERO;
                return;
            }
        } else if (!weighed) {
            return;
        }
        if (weighed && !(fall[0] == ZERO && fall[1] == ZERO)) {
            record.gravity = (fall[1] * spread(random) + fall[0]) * constants.hour * gravity;
            record.gravityAccume = ZERO;
        }
        if (launched) record.velocityCoef = within(random, drag);
    }
    std::vector<uint32_t> held(size_t slot) const override {
        return {(uint32_t)blocks[slot].launch, (uint32_t)blocks[slot].weigh};
    }
};

struct Wind : Step {
    struct Block {
        float coef = ZERO, scale = ZERO, rate = ZERO, ramp = ZERO;
        Vec velocity{};
    };
    bool present, drawn = false;
    Pair rate{}, coef{};
    Range frames{};
    float strength = ZERO, pull = ZERO, radius = ZERO;
    Vec push{}, source{};
    std::vector<Block> blocks;

    Wind(const Values& values, size_t count) : present(values.present()), blocks(count) {
        if (!present) return;
        rate = values.span("rate");
        coef = values.span("coef");
        frames = values.range("frames");
    }
    void update(Engine& engine, Context& context, PyObject*) override {
        if (!present) return;
        if (context.first) {
            drawn = false;
        } else if (drawn) {
            const auto& wind = context.wind;
            push = {wind[0] * wind[3], wind[1] * wind[3], wind[3] * wind[2]};
            source = {wind[4], wind[5], wind[6]};
            pull = wind[7];
            radius = wind[8];
            return;
        }
        Random random = engine.random(*this, 0);
        strength = within(random, rate);
        drawn = true;
    }
    std::vector<std::pair<const char*, std::vector<float>>> instance() const override {
        return {{"strength", {strength}}};
    }
    void gust(Block& block, const Vec& at) const {
        const float dx = at[0] - source[0], dy = at[1] - source[1], dz = at[2] - source[2];
        const float reach = root(dz * dz + (dx * dx + dy * dy));
        if (!(reach < radius)) return;
        const float fall = (ONE - reach / radius) * pull, least = bits(0x00800000u);
        Vec toward = AXIS_Y;
        if (!(least > reach)) {
            const float inverse = ONE / reach;
            toward = {dx * inverse, dy * inverse, dz * inverse};
        }
        const Vec& v = block.velocity;
        const float speed = root(v[2] * v[2] + (v[0] * v[0] + v[1] * v[1]));
        Vec unit = ORIGIN;
        if (!(least > speed)) {
            const float inverse = ONE / speed;
            unit = {inverse * v[0], v[1] * inverse, v[2] * inverse};
        }
        const float share = fall / (fall + speed), most = fall > speed ? fall : speed;
        for (int lane = 0; lane < 3; ++lane)
            block.velocity[lane] = most * (unit[lane] + share * (toward[lane] - unit[lane]));
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive || !present || context.delays & 0x100) return;
        Block& block = blocks[slot];
        if (record.start || context.delays & 0x200) {
            Random random = engine.random(*this, record.spawnNo);
            block.scale = ONE;
            block.coef = within(random, coef);
            block.velocity = ORIGIN;
            const auto count = (int32_t)ranged(random.next(), frames[0] - frames[1], 2 * frames[1] + 1);
            block.rate = ONE / (float)(count < 2 ? 1 : count);
            block.ramp = ZERO;
            return;
        }
        if (ZERO < radius) gust(block, record.world());
        const float step = context.delta * engine.constants.rate;
        if ((!std::isnan(block.coef) && block.coef != ZERO) || ZERO < step) {
            const float kept = power_of(block.coef, step);
            block.scale = kept * block.scale;
            for (float& value : block.velocity) value = kept * value;
        }
        const float ramp = step * block.rate + block.ramp;
        block.ramp = ramp < ONE ? ramp : ONE;
    }
};

struct Orbit : Step {
    struct Block {
        float radius = ZERO, grow = ZERO;
        Vec delta{}, offset{}, base{}, axis{};
        float angle = ZERO, speed = ZERO;
    };
    Pair radius, grow;
    std::array<Pair, 3> axes, turns;
    float grow_coef, turn_coef, wrap_scale, wrap_turn;
    int64_t order;
    bool reverse_radius, reverse_turn, relative, local, hides, skipped;
    std::vector<Block> blocks;

    Orbit(const Values& values, const Values& extras, size_t count)
        : radius(values.span("radius")), grow(values.span("grow")), grow_coef(values.real("grow_coef")),
          turn_coef(values.real("turn_coef")), wrap_scale(extras.real("wrap", 0)), wrap_turn(extras.real("wrap", 1)),
          order(values.integer("order")), reverse_radius(values.on("reverse_radius")),
          reverse_turn(values.on("reverse_turn")), relative(values.on("relative")), local(values.on("local")),
          hides(extras.on("hides")), skipped(extras.on("skipped")), blocks(count) {
        const char* const axis_names[] = {"axis_x", "axis_y", "axis_z"};
        const char* const turn_names[] = {"turn_x", "turn_y", "turn_z"};
        for (int at = 0; at < 3; ++at) {
            axes[at] = values.span(axis_names[at]);
            turns[at] = values.span(turn_names[at]);
        }
    }
    static bool damps(float coef, float frames) {
        return !(ZERO == coef || coef != coef) && coef != ONE && frames > ZERO;
    }
    static float inverse(float size, float epsilon) { return size < epsilon ? ONE : ONE / size; }
    void place(const Engine& engine, Block& b, bool moving) const {
        const Vec old = b.offset;
        const float a = b.axis[0], c1 = b.axis[1], c2 = b.axis[2], r = b.radius;
        Vec out;
        if (c2 * c2 + (a * a + c1 * c1) <= engine.constants.small) {
            out = !moving ? old : relative ? ORIGIN : Vec{b.base[0] * r, b.base[1] * r, r * b.base[2]};
        } else {
            const float half = b.angle * HALF, s = sine_of(half), w = cosine_of(half);
            const float A = a * s, B = c1 * s, C = c2 * s;
            const float px = b.base[0] * r, py = b.base[1] * r, pz = r * b.base[2];
            const float sz = A * py - px * B, sx = pz * B - C * py, sy = px * C - A * pz;
            const float tx = sx + sx, ty = sy + sy, tz = sz + sz;
            out = {(px + w * tx) + (B * tz - C * ty) - (relative ? px : ZERO),
                   (py + w * ty) + (C * tx - A * tz) - (relative ? py : ZERO),
                   (w * tz + pz) + (ty * A - tx * B) - (relative ? pz : ZERO)};
        }
        b.offset = out;
        for (int at = 0; at < 3; ++at) b.delta[at] = out[at] - old[at];
    }
    void aim(const Engine& engine, Block& b, const Vec& angles, const Vec& turn, float sign, bool reset) const {
        const float epsilon = engine.constants.epsilon;
        const Mat frame = rotation_matrix(angles, order), turned_frame = rotation_matrix(turn, order);
        const float size = root(turn[2] * turn[2] + (turn[0] * turn[0] + turn[1] * turn[1]));
        const float scale = inverse(size, epsilon);
        const float along = ZERO * (turn[2] * scale) + (turn[0] * scale + ZERO * (turn[1] * scale));
        const bool parallel = (double)epsilon > 1.0 - (double)std::fabs(along);
        const float first = parallel ? ZERO : ONE, second = parallel ? ONE : ZERO;
        std::array<std::array<float, 4>, 3> rows;
        for (int row = 0; row < 3; ++row) {
            const float* q = &frame[(size_t)row * 4];
            const float length_ = root(q[3] * q[3] + (q[2] * q[2] + (q[0] * q[0] + q[1] * q[1])));
            const float into = ONE / length_;
            for (int lane = 0; lane < 4; ++lane) rows[row][lane] = length_ < epsilon ? q[lane] : into * q[lane];
        }
        std::array<float, 4> v, u, a;
        for (int lane = 0; lane < 4; ++lane) {
            v[lane] = (first * rows[0][lane] + second * rows[1][lane]) + ZERO * rows[2][lane];
            u[lane] = (first * turned_frame[lane] + second * turned_frame[4 + lane]) + ZERO * turned_frame[8 + lane];
        }
        for (int lane = 0; lane < 4; ++lane)
            a[lane] = (u[0] * rows[0][lane] + u[1] * rows[1][lane]) + u[2] * rows[2][lane];
        const float dot = u[2] * ZERO + (first * u[0] + second * u[1]);
        const float angle = arc_of(dot < -ONE ? -ONE : dot < ONE ? dot : ONE);
        const float vs = inverse(root(v[2] * v[2] + (v[0] * v[0] + v[1] * v[1])), epsilon);
        const float nx = v[0] * vs, ny = v[1] * vs, nz = v[2] * vs;
        const float cz = nx * a[1] - a[0] * ny, cy = nz * a[0] - a[2] * nx, cx = ny * a[2] - a[1] * nz;
        const float cs = inverse(root(cz * cz + (cx * cx + cy * cy)), epsilon);
        b.axis = {cx * cs, cy * cs, cz * cs};
        b.speed = angle * sign;
        if (!reset) return;
        b.angle = ZERO;
        b.base = {v[0], v[1], v[2]};
        b.offset = relative ? ORIGIN : Vec{v[0] * b.radius, v[1] * b.radius, v[2] * b.radius};
    }
    struct Drawn {
        Vec angles, turns;
        float stretch, sign;
    };
    Drawn begin(Engine& engine, const Record& record, Block& b, const Vec& added) const {
        Random random = engine.random(*this, record.spawnNo);
        b.radius = within(random, radius);
        b.grow = within(random, grow);
        Drawn d{};
        d.stretch = reverse_radius ? (random.next() & 1 ? ONE : -ONE) : ONE;
        b.grow = d.stretch * engine.constants.second * b.grow;
        for (int at = 2; at >= 0; --at) d.angles[at] = within(random, axes[at]);
        for (int at = 2; at >= 0; --at) d.turns[at] = within(random, turns[at]);
        d.sign = reverse_turn ? (random.next() & 1 ? ONE : -ONE) : ONE;
        aim(engine, b, d.angles, {added[0] + d.turns[0], added[1] + d.turns[1], d.turns[2] + added[2]}, d.sign, true);
        if (hides) {
            const float angle = b.angle, held = b.radius;
            b.angle = angle - b.speed;
            b.radius = held - b.grow;
            place(engine, b, true);
            b.angle = angle;
            b.radius = held;
        }
        place(engine, b, true);
        return d;
    }
    static void placed(Record& record, const Block& b) {
        for (int at = 0; at < 3; ++at) {
            record.position[at] = b.offset[at] + record.position[at];
            record.prevPosition[at] = record.prevPosition[at] + (b.offset[at] - b.delta[at]);
        }
    }
    void advance(const Engine& engine, Block& b, float frames, float rate, float grown, float& turning,
                 float& growing, bool moving) const {
        const float angle = b.speed * rate * frames + b.angle;
        b.angle = angle + std::floor(angle * wrap_scale) * wrap_turn;
        if (damps(turn_coef, frames)) {
            const float kept = power_of(turn_coef, frames);
            b.speed = kept * b.speed;
            turning = kept * turning;
        }
        b.radius = grown * frames + b.radius;
        if (damps(grow_coef, frames)) {
            const float kept = power_of(grow_coef, frames);
            b.grow = kept * b.grow;
            growing = kept * growing;
        }
        place(engine, b, moving);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive || skipped) return;
        Block& b = blocks[slot];
        if (record.start) {
            begin(engine, record, b, ORIGIN);
            if (!local) placed(record, b);
            return;
        }
        if (context.delays & 0x40) return;
        float unused = ONE;
        advance(engine, b, context.delta * engine.constants.rate, ONE, b.grow, unused, unused, true);
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        std::vector<uint32_t> out{raw(b.radius), raw(b.grow)};
        for (const Vec* lane : {&b.delta, &b.offset, &b.base, &b.axis})
            for (const float word : *lane) out.push_back(raw(word));
        out.push_back(raw(b.angle));
        out.push_back(raw(b.speed));
        return out;
    }
};

struct PtOrbit : Step {
    struct Block {
        Vec angles{}, turns{}, previous{};
        float turning = ONE, growing = ONE;
        bool turn_negative = false, grow_negative = false;
    };
    bool use_axis = false;
    Vec axis{};
    float grow = ZERO, grow_coef = ZERO, rate = ZERO, rate_coef = ZERO;
    int64_t orbit_index;
    Orbit* orbit = nullptr;
    std::vector<Block> blocks;

    PtOrbit(const Values& values, const Values& extras, size_t count)
        : orbit_index(extras.integer("orbit")), blocks(count) {
        read(values);
    }
    void read(const Values& values) {
        use_axis = values.on("use_axis");
        axis = {values.real("axis_x"), values.real("axis_y"), values.real("axis_z")};
        grow = values.real("grow");
        grow_coef = values.real("grow_coef");
        rate = values.real("rate");
        rate_coef = values.real("rate_coef");
    }
    void link(Engine& engine) override {
        if (orbit_index < 0) return;
        orbit = dynamic_cast<Orbit*>(engine.steps[(size_t)orbit_index].get());
        if (!orbit) {
            PyErr_SetString(PyExc_TypeError, "the particle orbit step's orbit step is not an orbit model");
            throw Raised{};
        }
    }
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) read(Values{held});
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (orbit == nullptr || !record.alive) return;
        Orbit::Block& b = orbit->blocks[slot];
        Block& p = blocks[slot];
        if (record.start) {
            const Orbit::Drawn d = orbit->begin(engine, record, b, use_axis ? axis : ORIGIN);
            p = {d.angles, d.turns, p.previous, ONE, ONE, ZERO > d.sign, ZERO > d.stretch};
            if (!orbit->local) Orbit::placed(record, b);
            p.previous = b.axis;
            return;
        }
        if (context.delays & 0x40) return;
        if (use_axis) {
            const Vec turned{axis[0] + p.turns[0], axis[1] + p.turns[1], axis[2] + p.turns[2]};
            orbit->aim(engine, b, p.angles, turned, p.turn_negative ? -ONE : ONE, false);
            b.speed = p.turning * b.speed;
            if (!(b.axis[0] == ZERO && b.axis[1] == ZERO && b.axis[2] == ZERO)) {
                const float dot = b.axis[2] * p.previous[2] + (b.axis[0] * p.previous[0] + b.axis[1] * p.previous[1]);
                if (ZERO > dot) b.angle = -b.angle;
                p.previous = b.axis;
            }
        }
        const float grown = grow * engine.constants.second * p.growing * (p.grow_negative ? -ONE : ONE) + b.grow;
        const float frames = context.delta * engine.constants.rate;
        orbit->advance(engine, b, frames, rate, grown, p.turning, p.growing, !use_axis);
        if (Orbit::damps(rate_coef, frames)) {
            const float kept = power_of(rate_coef, frames);
            b.speed = kept * b.speed;
            p.turning = kept * p.turning;
        }
        if (Orbit::damps(grow_coef, frames)) {
            const float kept = power_of(grow_coef, frames);
            b.grow = kept * b.grow;
            p.growing = kept * p.growing;
        }
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& p = blocks[slot];
        std::vector<uint32_t> out;
        for (const Vec* lane : {&p.angles, &p.turns, &p.previous})
            for (const float word : *lane) out.push_back(raw(word));
        out.push_back(raw(p.turning));
        out.push_back(raw(p.growing));
        out.push_back((uint32_t)p.turn_negative | (uint32_t)p.grow_negative << 8);
        return out;
    }
};

struct Orbit2D : Step {
    struct Block {
        Pair move{}, point{};
        float radius = ZERO, grow = ZERO, tilt = ZERO, angle = ZERO, speed = ZERO;
        Pair scale{};
    };
    Pair radius, grow, tilt, scale_x, scale_y, speed;
    float grow_coef, speed_coef, wrap_scale, wrap_turn;
    bool reverse_grow, reverse_speed;
    std::vector<Block> blocks;
    bool skipped = false;

    Orbit2D(const Values& values, const Values& extras, size_t count)
        : radius(values.span("radius")), grow(values.span("grow")), tilt(values.span("tilt")),
          scale_x(values.span("scale_x")), scale_y(values.span("scale_y")), speed(values.span("speed")),
          grow_coef(values.real("grow_coef")), speed_coef(values.real("speed_coef")),
          wrap_scale(extras.real("wrap", 0)), wrap_turn(extras.real("wrap", 1)),
          reverse_grow(values.on("reverse_grow")), reverse_speed(values.on("reverse_speed")), blocks(count) {}
    static float flipped(Random& random, bool flips) { return !flips || random.next() & 1 ? ONE : -ONE; }
    Pair begin(Engine& engine, const Record& record, Block& b, const Pair& rates) const {
        Random random = engine.random(*this, record.spawnNo);
        b.radius = within(random, radius);
        const float grown = within(random, grow) * engine.constants.second, grow_flip = flipped(random, reverse_grow);
        b.grow = grow_flip * grown;
        b.tilt = within(random, tilt);
        b.angle = ZERO;
        b.scale = {within(random, scale_x), within(random, scale_y)};
        const float turning = within(random, speed), speed_flip = flipped(random, reverse_speed);
        b.speed = speed_flip * turning;
        const float c = cosine_of(ZERO), s = sine_of(ZERO), sr = s * b.radius, cr = c * b.radius;
        const float x = cr * cosine_of(b.tilt) - sine_of(b.tilt) * sr;
        const float y = cr * sine_of(b.tilt) + sr * cosine_of(b.tilt);
        b.point = {x * (b.scale[0] * rates[0]), y * (b.scale[1] * rates[1])};
        return {grow_flip, speed_flip};
    }
    static void placed(Record& record, Block& b) {
        record.position[0] = b.point[0] + record.position[0];
        record.position[1] = b.point[1] + record.position[1];
        b.move = {ZERO, ZERO};
    }
    void advance(Block& b, float step, const Pair& sc, float turning, float grown, float* speed_rate,
                 float* grow_rate) const {
        const float sr = sine_of(b.angle) * b.radius, cr = cosine_of(b.angle) * b.radius;
        const float x = sc[0] * (cr * cosine_of(b.tilt) - sr * sine_of(b.tilt));
        const float y = (cr * sine_of(b.tilt) + sr * cosine_of(b.tilt)) * sc[1];
        b.move = {x - b.point[0], y - b.point[1]};
        b.point = {x, y};
        b.radius = step * grown + b.radius;
        if (Orbit::damps(grow_coef, step)) {
            const float kept = power_of(grow_coef, step);
            b.grow = kept * b.grow;
            if (grow_rate) *grow_rate = kept * *grow_rate;
        }
        const float angle = turning * step + b.angle;
        b.angle = angle + std::floor(angle * wrap_scale) * wrap_turn;
        if (Orbit::damps(speed_coef, step)) {
            const float kept = power_of(speed_coef, step);
            b.speed = kept * b.speed;
            if (speed_rate) *speed_rate = kept * *speed_rate;
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive || skipped) return;
        Block& b = blocks[slot];
        if (record.start) {
            begin(engine, record, b, {ONE, ONE});
            placed(record, b);
            return;
        }
        if (context.delays & 0x40) return;
        advance(b, context.delta * engine.constants.rate, b.scale, b.speed, b.grow, nullptr, nullptr);
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        return {raw(b.move[0]), raw(b.move[1]), raw(b.point[0]), raw(b.point[1]), raw(b.radius), raw(b.grow),
                raw(b.tilt), raw(b.angle), raw(b.speed), raw(b.scale[0]), raw(b.scale[1])};
    }
};

struct PtOrbit2D : Step {
    struct Block {
        float speed_rate = ONE, grow_rate = ONE;
        bool speed_flipped = false, grow_flipped = false;
    };
    float rate_x = ZERO, rate_y = ZERO, grow = ZERO, grow_coef = ZERO, speed = ZERO, speed_coef = ZERO;
    int64_t orbit_index;
    Orbit2D* orbit = nullptr;
    std::vector<Block> blocks;

    PtOrbit2D(const Values& values, const Values& extras, size_t count)
        : orbit_index(extras.integer("orbit")), blocks(count) {
        read(values);
    }
    void read(const Values& values) {
        rate_x = values.real("rate_x");
        rate_y = values.real("rate_y");
        grow = values.real("grow");
        grow_coef = values.real("grow_coef");
        speed = values.real("speed");
        speed_coef = values.real("speed_coef");
    }
    void link(Engine& engine) override {
        if (orbit_index < 0) return;
        orbit = dynamic_cast<Orbit2D*>(engine.steps[(size_t)orbit_index].get());
        if (!orbit) {
            PyErr_SetString(PyExc_TypeError, "the 2D particle orbit step's orbit step is not a 2D orbit model");
            throw Raised{};
        }
        orbit->skipped = true;
    }
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) read(Values{held});
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive || !orbit) return;
        Orbit2D::Block& b = orbit->blocks[slot];
        Block& q = blocks[slot];
        if (record.start) {
            const Pair flips = orbit->begin(engine, record, b, {rate_x, rate_y});
            q = {ONE, ONE, ZERO > flips[1], ZERO > flips[0]};
            Orbit2D::placed(record, b);
            return;
        }
        if (context.delays & 0x40) return;
        const float step = context.delta * engine.constants.rate;
        const float grown = grow * engine.constants.second * q.grow_rate * (q.grow_flipped ? -ONE : ONE) + b.grow;
        const float turning = speed * q.speed_rate * (q.speed_flipped ? -ONE : ONE) + b.speed;
        orbit->advance(b, step, {b.scale[0] * rate_x, b.scale[1] * rate_y}, turning, grown, &q.speed_rate,
                       &q.grow_rate);
        const auto decay = [step](float coef, float& target, float& rate) {
            if (!Orbit::damps(coef, step)) return;
            const float kept = power_of(coef, step);
            target = kept * target;
            rate = kept * rate;
        };
        decay(grow_coef, b.grow, q.grow_rate);
        decay(speed_coef, b.speed, q.speed_rate);
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& q = blocks[slot];
        return {raw(q.speed_rate), raw(q.grow_rate), (uint32_t)q.speed_flipped | (uint32_t)q.grow_flipped << 8};
    }
};

Quat multiplied(const Quat& a, const Quat& b) {
    return {-b[2] * a[1] + (b[1] * a[2] + (b[3] * a[0] + a[3] * b[0])),
            -b[0] * a[2] + (b[2] * a[0] + (b[3] * a[1] + a[3] * b[1])),
            -b[1] * a[0] + (b[0] * a[1] + (b[3] * a[2] + a[3] * b[2])),
            -b[2] * a[2] + (-b[1] * a[1] + (b[3] * a[3] + a[0] * -b[0]))};
}

Vec facing(const Quat& q, int64_t axis) {
    const float x2 = q[0] + q[0], y2 = q[1] + q[1], z2 = q[2] + q[2];
    if (axis == 0) return {(ONE - q[1] * y2) - q[2] * z2, q[0] * y2 + q[3] * z2, q[0] * z2 - q[3] * y2};
    if (axis == 1) return {q[0] * y2 - q[3] * z2, (ONE - q[0] * x2) - q[2] * z2, q[1] * z2 + q[3] * x2};
    return {q[0] * z2 + q[3] * y2, q[1] * z2 - q[3] * x2, (ONE - q[0] * x2) - q[1] * y2};
}

Quat swing(const Constants& constants, const Vec& f, const Vec& n, float opposite, float half_turn) {
    const float dot = f[2] * n[2] + (f[0] * n[0] + f[1] * n[1]);
    if (opposite > dot) {
        float a0 = ONE, a1 = ZERO, a2 = ZERO;
        if (!(constants.least > std::fabs(f[0]))) {
            a0 = ZERO;
            if (constants.least > std::fabs(f[1])) a1 = ONE;
            else a2 = ONE;
        }
        const float cz = f[0] * a1 - a0 * f[1], cy = a0 * f[2] - f[0] * a2, cx = f[1] * a2 - a1 * f[2];
        const float size = std::sqrt(cz * cz + (cx * cx + cy * cy));
        const float scale = size < constants.epsilon ? ONE : ONE / size;
        return {cx * scale, cy * scale, cz * scale, half_turn};
    }
    const float s = std::sqrt((dot + ONE) + (dot + ONE)), into = ONE / s;
    return {(f[1] * n[2] - n[1] * f[2]) * into, (n[0] * f[2] - f[0] * n[2]) * into, (f[0] * n[1] - n[0] * f[1]) * into,
            s * HALF};
}

Quat swung(const Constants& constants, const Vec& f, const Vec& n, float opposite, float half_turn) {
    const Quat r = swing(constants, f, n, opposite, half_turn);
    const float k = ONE / std::sqrt(r[3] * r[3] + (r[2] * r[2] + (r[0] * r[0] + r[1] * r[1])));
    return {r[0] * k, r[1] * k, r[2] * k, r[3] * k};
}

Vec slid(const Constants& c, const Vec& a, const Vec& b, float t, float opposite, float half_turn) {
    const float la = std::sqrt(a[2] * a[2] + (a[0] * a[0] + a[1] * a[1]));
    const float lb = std::sqrt(b[2] * b[2] + (b[0] * b[0] + b[1] * b[1]));
    if (!(c.epsilon < la && c.epsilon < lb))
        return {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])};
    const float ia = ONE / la, ib = ONE / lb;
    const Vec an{ia * a[0], ia * a[1], ia * a[2]};
    const Quat q = swing(c, an, {ib * b[0], ib * b[1], ib * b[2]}, opposite, half_turn);
    const float d = q[3] + (q[2] * ZERO + (q[0] * ZERO + q[1] * ZERO)), ad = -d > d ? -d : d;
    float near = ONE - t, far = t;
    if (c.whole > ad) {
        const float angle = arc_of(ad), k = ONE / sine_of(angle);
        near = k * sine_of(angle * (ONE - t));
        far = k * sine_of(angle * t);
    }
    if (d < ZERO) near = -near;
    const Vec v = rotated({ZERO * near + far * q[0], ZERO * near + far * q[1], ZERO * near + far * q[2],
                           ONE * near + far * q[3]}, an);
    const float span = (lb - la) * t + la;
    return {span * v[0], span * v[1], span * v[2]};
}

Quat aimed(const Constants& constants, const Quat& q, const Vec& d, float opposite, float half_turn, int64_t axis) {
    const float size = d[2] * d[2] + (d[0] * d[0] + d[1] * d[1]);
    if (!(size > constants.epsilon)) return q;
    const float into = ONE / std::sqrt(size);
    const Quat r = swung(constants, facing(q, axis), {d[0] * into, d[1] * into, d[2] * into}, opposite, half_turn);
    const float k = ONE / std::sqrt(q[3] * q[3] + (q[2] * q[2] + (q[0] * q[0] + q[1] * q[1])));
    return multiplied({q[0] * k, q[1] * k, q[2] * k, q[3] * k}, r);
}

Quat planed(const Quat& q, const Vec& p, int64_t axis, float least, float twist) {
    if (p[0] == ZERO && p[1] == ZERO && p[2] == ZERO) return q;
    const Vec a = facing(q, (axis + 2) % 3), b = facing(q, (axis + 1) % 3), f = facing(q, axis);
    const float along = a[2] * p[2] + (a[0] * p[0] + a[1] * p[1]), across = b[2] * p[2] + (b[0] * p[0] + b[1] * p[1]);
    const float half = least > along * along ? twist : arctan_of(-across / along) * HALF;
    const float s = sine_of(half), w = cosine_of(half);
    const Quat r = multiplied(q, {f[0] * s, f[1] * s, f[2] * s, w});
    const float k = ONE / std::sqrt(r[3] * r[3] + (r[2] * r[2] + (r[0] * r[0] + r[1] * r[1])));
    return {r[0] * k, r[1] * k, r[2] * k, r[3] * k};
}

struct Path : Step {
    struct Point {
        Vec position, handle;
        float distance;
    };
    struct Block {
        float speed = ZERO, coef = ZERO, distance = ZERO, start = ZERO;
        int32_t segment = 0;
        Vec previous{}, point{}, velocity{};
        Quat turn{};
    };
    int64_t type;
    float length, handle, flat, opposite, half_turn;
    Pair speed, coef, start;
    Vec up;
    std::array<Vec, 4> rows{};
    Point before{};
    std::vector<Point> points;
    bool hides, adjusts, joined;
    std::vector<Block> blocks;

    Path(const Values& values, const Values& extras, size_t count)
        : type(values.integer("type")), length(values.real("length")), handle(extras.real("handle")),
          flat(extras.real("flat")), opposite(extras.real("opposite")), half_turn(extras.real("half_turn")),
          speed(values.span("speed")), coef(values.span("coef")), start(values.span("start")),
          up(extras.vector("up")), hides(extras.on("hides")), adjusts(values.on("adjusts")),
          joined(values.integer("placing") == 1), blocks(count) {
        for (Py_ssize_t at = 0; at < extras.size("points"); at += 7)
            points.push_back({{extras.real("points", at), extras.real("points", at + 1), extras.real("points", at + 2)},
                              {extras.real("points", at + 4), extras.real("points", at + 5),
                               extras.real("points", at + 6)},
                              extras.real("points", at + 3)});
        if (joined) measure();
        if (length != ZERO && points.size() < 2)
            throw Fault{"a path with fewer than two points makes the game read outside its point table"};
        build(values.vector("position"), values.vector("rotation"), values.vector("scale"));
    }
    void build(const Vec& at, const Vec& turn, const Vec& scale) {
        const float hx = HALF * turn[0], hy = HALF * turn[1], hz = HALF * turn[2];
        const float cx = cosine_of(hx), sx = sine_of(hx), cy = cosine_of(hy), sy = sine_of(hy);
        const float cz = cosine_of(hz), sz = sine_of(hz);
        const float x = (sz * cx) * sy + cy * (cz * sx), y = (cz * cx) * sy + cy * -(sz * sx);
        const float z = (sz * cx) * cy + sy * -(cz * sx), w = (sz * sx) * sy + cy * (cz * cx);
        const float x2 = x + x, y2 = y + y, z2 = z + z, xx = x * x2, yy = y * y2, zz = z * z2;
        const float xy = x * y2, xz = x * z2, yz = y * z2, wx = w * x2, wy = w * y2, wz = w * z2;
        rows[0] = {scale[0] * ((ONE - yy) - zz), scale[0] * (xy + wz), scale[0] * (xz - wy)};
        rows[1] = {scale[1] * (xy - wz), scale[1] * ((ONE - xx) - zz), scale[1] * (yz + wx)};
        rows[2] = {scale[2] * (xz + wy), scale[2] * (yz - wx), scale[2] * ((ONE - xx) - yy)};
        rows[3] = at;
        before = {{rows[2][2], at[0], at[1]}, up, at[2]};
    }
    void measure() {
        float total = ZERO;
        for (size_t at = 1; at < points.size(); ++at) {
            const Vec &p = points[at].position, &q = points[at - 1].position;
            const float dz = p[2] - q[2], dy = p[1] - q[1], dx = p[0] - q[0];
            points[at].distance = total = total + std::sqrt(dz * dz + (dx * dx + dy * dy));
        }
        length = points.size() < 2 ? ZERO : total;
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        if (held != Py_None) {
            const Values values{held};
            speed = values.span("speed");
            coef = values.span("coef");
        }
        if (!joined) return;
        const Mat undo = cramer(context.final);
        for (size_t at = 0; at < engine.pinned[index].size() && at < points.size(); ++at)
            if (engine.pinned[index][at]) {
                const Mat& j = engine.pins[index][at];
                points[at].position = projected(undo, {j[12], j[13], j[14]});
                points[at].handle = ORIGIN;
            }
        measure();
    }
    const Point& entry(int32_t index) const { return index < 0 ? before : points[(size_t)index]; }
    Vec tangent(const Point& near, const Point& far, const Vec& by) const {
        const float x = handle * by[0], y = by[1] * handle, z = by[2] * handle;
        if (flat > (x * x + y * y) + z * z)
            return {far.position[0] - near.position[0], far.position[1] - near.position[1],
                    far.position[2] - near.position[2]};
        return {x, y, z};
    }
    Vec hermite(const Point& near, const Point& far, float t) const {
        const Vec into = tangent(near, far, near.handle), out = tangent(near, far, far.handle);
        const float squared = t * t, cubed = t * squared, twice = cubed + cubed, thrice = squared * 3.0f;
        const float h00 = (twice - thrice) + ONE, h01 = thrice - twice, h10 = (cubed - (squared + squared)) + t;
        const float h11 = cubed - squared;
        Vec at;
        for (int lane = 0; lane < 3; ++lane)
            at[lane] = h11 * out[lane] + ((h10 * into[lane] + h00 * near.position[lane]) + h01 * far.position[lane]);
        return at;
    }
    Vec placed(const Vec& p) const {
        const float w = ((p[0] * ZERO + p[1] * ZERO) + p[2] * ZERO) + ONE;
        const float inverse = w != ZERO ? ONE / w : ZERO;
        Vec out;
        for (int lane = 0; lane < 3; ++lane)
            out[lane] = inverse * (((p[0] * rows[0][lane] + p[1] * rows[1][lane]) + p[2] * rows[2][lane]) +
                                   rows[3][lane]);
        return out;
    }
    void turn(const Constants& constants, Block& b, const Vec& out) const {
        const Vec back = placed(b.point);
        const float dz = out[2] - back[2], dy = out[1] - back[1], dx = out[0] - back[0];
        const float size = dz * dz + (dx * dx + dy * dy);
        if (!(size > constants.small)) return;
        const Vec f = facing(b.turn, 2);
        const float span = std::sqrt(size), scale = span < constants.epsilon ? ONE : ONE / span;
        const float nx = dx * scale, ny = dy * scale, nz = dz * scale;
        const float flip = ZERO <= nz * f[2] + (f[0] * nx + f[1] * ny) ? ONE : -ONE;
        b.turn = multiplied(b.turn, swung(constants, f, {nx * flip, ny * flip, nz * flip}, opposite, half_turn));
    }
    Vec evaluate(const Constants& constants, Block& b, bool turning, bool clamped) const {
        const float s = b.speed, u = b.distance / length + -ONE;
        const float sign = s == ZERO ? ZERO : ZERO < s ? ONE : -ONE, v = ZERO <= sign ? -u : u;
        const float e = (ONE - std::fabs(u)) * length;
        const int32_t from = b.segment >= 2 ? b.segment : 1, count = (int32_t)points.size();
        if (v < ZERO || v != v) {
            for (int32_t at = from; at > 0;)
                if (!(points[(size_t)--at].distance > e)) {
                    b.segment = at + 1;
                    break;
                }
        } else {
            for (int32_t at = from; at < count; ++at)
                if (!(e > points[(size_t)at].distance)) {
                    b.segment = at;
                    break;
                }
        }
        const Point &near = entry(b.segment - 1), &far = entry(b.segment);
        const float span = far.distance - near.distance;
        float t = ZERO < span ? (e - near.distance) / span : ZERO;
        if (clamped) {
            const float most = t < ONE ? t : ONE;
            t = t < ZERO ? ZERO : most;
        }
        const Vec p = hermite(near, far, t), out = placed(p);
        if (turning) turn(constants, b, out);
        b.point = p;
        return out;
    }
    void ended(Block& b, float second, float d) const {
        const float clamped = d < ZERO ? ZERO : d < length ? d : length;
        const Point &near = entry(b.segment - 1), &far = entry(b.segment);
        const float span = far.distance - near.distance;
        float t = ZERO < span ? ((clamped + b.speed * -second) - near.distance) / span : ZERO;
        const float most = t < ONE ? t : ONE;
        t = t < ZERO ? ZERO : most;
        const Vec at = hermite(near, far, t);
        const float vx = far.position[0] - at[0], vy = far.position[1] - at[1], vz = far.position[2] - at[2];
        for (int lane = 0; lane < 3; ++lane)
            b.velocity[lane] = (vx * rows[0][lane] + vy * rows[1][lane]) + vz * rows[2][lane];
        b.segment = -1;
    }
    void advance(const Constants& constants, Block& b, const Context& context) const {
        if (b.segment == -1 || ZERO >= context.delta) return;
        b.speed = power_of(b.coef, context.delta * constants.rate) * b.speed;
        const float d = b.speed * context.delta + b.distance;
        const int32_t last = (int32_t)points.size() - 1;
        b.distance = d;
        const bool out = d >= length || ZERO >= d;
        float wrap = length;
        if (type == 0 && out) {
            b.segment = ZERO >= d ? last : 0;
            b.point = points[(size_t)b.segment].position;
        } else if ((type == 3 || type == 5) && out) {
            return ended(b, constants.second, d);
        } else if ((type == 1 || type == 4 || type == 6) && out) {
            b.point = points[ZERO >= d ? 0 : (size_t)last].position;
            b.segment = -1;
            return;
        } else if (type == 2) {
            wrap = length + length;
        }
        const float rest = std::fmod(d, wrap);
        b.distance = rest + (rest < ZERO ? wrap : -ZERO);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (length == ZERO) return;
        if (!record.start) return step(engine.constants, record, blocks[slot], context);
        const Constants& constants = engine.constants;
        Block& b = blocks[slot];
        Random random = engine.random(*this, (uint32_t)slot);
        b.speed = within(random, speed);
        b.coef = within(random, coef);
        b.segment = b.speed < ZERO || b.speed != b.speed ? (int32_t)points.size() - 1 : 0;
        b.previous = ORIGIN;
        b.point = entry(b.segment).position;
        b.turn = {ZERO, ZERO, ZERO, ONE};
        const float from = length * ((start[1] - start[0]) * real(random) + start[0]);
        if (hides) {
            b.distance = b.start = from + b.speed * -constants.second;
            const Vec back = evaluate(constants, b, false, false);
            for (int lane = 0; lane < 3; ++lane) record.prevPosition[lane] = back[lane] + record.prevPosition[lane];
        }
        b.distance = b.start = from;
        moved(record, b, evaluate(constants, b, hides, true));
    }
    void step(const Constants& constants, Record& record, Block& b, const Context& context) const {
        advance(constants, b, context);
        const Vec out = b.segment == -1 ? placed(b.point) : evaluate(constants, b, true, true);
        if (b.segment == -1) finish(constants, record, b, context);
        moved(record, b, out);
    }
    static void moved(Record& record, Block& b, const Vec& out) {
        for (int lane = 0; lane < 3; ++lane)
            record.position[lane] = (out[lane] - b.previous[lane]) + record.position[lane];
        b.previous = out;
    }
    void finish(const Constants& constants, Record& record, Block& b, const Context& context) const {
        if (type != 3 && type != 5) return;
        record.useVelocityOffset = true;
        for (int lane = 0; lane < 3; ++lane)
            record.velocityOffset[lane] = b.velocity[lane] + record.velocityOffset[lane];
        const float kept = power_of(b.coef, context.delta * constants.rate);
        for (float& lane : b.velocity) lane = kept * lane;
    }
    Quat adjusted(const Constants& c, size_t slot, float delta, const Vec& n, const Quat& q, int64_t axis) const {
        if (!adjusts) return q;
        const Block& b = blocks[slot];
        const float x = (b.distance / length + ONE) - b.start / length, f = x - std::floor(x);
        if (!(f >= ZERO) || b.segment == -1) return q;
        const float k = delta * c.rate, t = f * (k < ONE ? k : ONE);
        const Vec r = facing(q, axis == 1 ? 2 : 1), &u = before.handle;
        const float w = t * (ONE - std::fabs(u[2] * n[2] + (u[0] * n[0] + u[1] * n[1])));
        const Vec m = slid(c, r, u, w, opposite, half_turn);
        const float along = m[2] * n[2] + (m[0] * n[0] + m[1] * n[1]);
        const Vec p{m[0] - n[0] * along, m[1] - n[1] * along, m[2] - n[2] * along};
        const float size = std::sqrt(p[2] * p[2] + (p[0] * p[0] + p[1] * p[1]));
        const float scale = size < c.epsilon ? ONE : ONE / size;
        const Quat s = swung(c, r, {p[0] * scale, p[1] * scale, p[2] * scale}, opposite, half_turn);
        const float into = ONE / std::sqrt(q[3] * q[3] + (q[2] * q[2] + (q[0] * q[0] + q[1] * q[1])));
        return multiplied({q[0] * into, q[1] * into, q[2] * into, q[3] * into}, s);
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        std::vector<uint32_t> out{raw(b.speed), raw(b.coef), raw(b.distance), raw(b.start), (uint32_t)b.segment};
        for (const Vec* lane : {&b.previous, &b.point, &b.velocity})
            for (const float word : *lane) out.push_back(raw(word));
        for (const float word : b.turn) out.push_back(raw(word));
        return out;
    }
};

struct LocalOrbit : Step {
    int64_t orbit_index, path_index;
    bool hides;
    const Orbit* orbit = nullptr;
    const Path* path = nullptr;

    explicit LocalOrbit(const Values& extras)
        : orbit_index(extras.integer("orbit")), path_index(extras.integer("path")), hides(extras.on("hides")) {}
    void link(Engine& engine) override {
        if (orbit_index >= 0) orbit = dynamic_cast<const Orbit*>(engine.steps[(size_t)orbit_index].get());
        if (path_index >= 0) path = dynamic_cast<const Path*>(engine.steps[(size_t)path_index].get());
        if (orbit_index >= 0 && !orbit || path_index >= 0 && !path) {
            PyErr_SetString(PyExc_TypeError, "the local orbit's orbit or path step has another model");
            throw Raised{};
        }
    }
    static void turned(Vec& into, const std::array<Row, 3>& r, const Vec& v) {
        for (int lane = 0; lane < 3; ++lane)
            into[lane] = v[2] * r[2][lane] + (v[0] * r[0][lane] + v[1] * r[1][lane]) + into[lane];
    }
    void particle(Engine&, Record& record, size_t slot, Context&) override {
        if (!orbit || !path || !orbit->local) return;
        const Orbit::Block& b = orbit->blocks[slot];
        const std::array<Row, 3> r = quaternion_rows(path->blocks[slot].turn);
        turned(record.positionOffset, r, b.offset);
        record.usePositionOffset = true;
        if (!record.start || !hides) return;
        turned(record.prevPosition, r, {b.offset[0] - b.delta[0], b.offset[1] - b.delta[1], b.offset[2] - b.delta[2]});
    }
};

struct Attractor : Step {
    struct Block {
        Vec offset{};
        float force = ZERO, distance = ZERO, reversal = ZERO, delay = ZERO, base = ZERO, time = ZERO;
    };
    int64_t type = 0, kind = 0, routed;
    bool inherit = false, clamped = false, joint, lagged;
    Vec position{}, offset{}, rotation{}, base{};
    float force = ZERO, force_range = ZERO, reversal = ZERO, reversal_range = ZERO, distance = ZERO,
          distance_range = ZERO, resist = ZERO, radius = ZERO, inner = ZERO, scale = ONE, small, epsilon;
    Pair rate{}, delay{};
    std::array<Pair, 3> sizes{};
    Mat turned = IDENTITY, aim = IDENTITY;
    const Path* path = nullptr;
    std::vector<Block> blocks;

    Attractor(const Values& values, const Values& extras, size_t count)
        : routed(extras.integer("path")), joint(extras.on("joint")), lagged(extras.on("lagged")), blocks(count) {
        read(values);
    }
    void read(const Values& values) {
        type = values.integer("type");
        kind = values.integer("shape");
        inherit = values.on("inherit");
        clamped = values.on("clamped");
        position = values.vector("position");
        offset = values.vector("offset");
        rotation = values.vector("rotation");
        force = values.real("force");
        force_range = values.real("force_range");
        reversal = values.real("reversal");
        reversal_range = values.real("reversal_range");
        distance = values.real("distance");
        distance_range = values.real("distance_range");
        resist = values.real("resist");
        radius = values.real("radius");
        inner = values.real("inner");
        rate = values.span("rate");
        delay = values.span("delay");
        sizes = {values.span("size_x"), values.span("size_y"), values.span("size_z")};
    }
    void link(Engine& engine) override {
        small = engine.constants.small;
        epsilon = engine.constants.epsilon;
        if (routed >= 0) path = dynamic_cast<const Path*>(engine.steps[(size_t)routed].get());
        if (routed >= 0 && !path) {
            PyErr_SetString(PyExc_TypeError, "the attractor's path step has another model");
            throw Raised{};
        }
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        if (held != Py_None && !lagged) read(Values{held});
        const Mat* j = type == 2 ? nullptr : engine.joint(*this);
        if (type != 2 && engine.named[index] && !j)
            throw Fault{"an Attractor whose joint the owner lacks makes the game aim at a target it never set"};
        aim = j ? joint_rows(*j, epsilon) : context.final;
        if (type != 2) scale = row_scale(aim);
        aimed(aim, base, turned);
        if (type == 2 && context.mirror) base[0] = -base[0];
        if (held != Py_None && lagged) read(Values{held});
    }
    void aimed(const Mat& m, Vec& out, Mat& t) const {
        std::array<Vec, 3> a{Vec{m[0], m[1], m[2]}, Vec{m[4], m[5], m[6]}, Vec{m[8], m[9], m[10]}};
        if (kind == 0 && joint) a = {AXIS_X, AXIS_Y, Vec{0, 0, 1}};
        const Mat turn = rotation_matrix(rotation, 2);
        out = type == 2 ? position : Vec{m[12], m[13], m[14]};
        for (int lane = 0; lane < 3; ++lane) {
            for (int row = 0; row < 3; ++row) out[lane] = out[lane] + offset[row] * a[row][lane];
            for (int row = 0; row < 3; ++row) {
                const float* r = &turn[row * 4];
                t[row * 4 + lane] = kind != 0 && inherit ? (r[0] * a[0][lane] + r[1] * a[1][lane]) + r[2] * a[2][lane]
                                                         : r[lane];
            }
        }
    }
    float lerped(int axis, float t) const {
        const Pair& size = sizes[(size_t)axis];
        return ((size[0] + size[1]) - size[0]) * t + size[0];
    }
    Vec boxed(Random& random) const {
        const uint32_t face = random.next() % 3, next = (face + 1) % 3, last = (face + 2) % 3;
        Vec at;
        for (float& lane : at) lane = spread(random);
        const auto high = [&](uint32_t axis) { return sizes[axis][0] + sizes[axis][1]; };
        const auto shell = [&](uint32_t axis) {
            const float sign = at[axis] == ZERO ? ZERO : ZERO < at[axis] ? ONE : -ONE;
            at[axis] = at[axis] * (high(axis) - sizes[axis][0]) + sizes[axis][0] * sign;
        };
        at[face] = high(face) * at[face];
        if (sizes[face][0] >= std::fabs(at[face])) {
            shell(next);
            if (!(sizes[next][0] >= std::fabs(at[next]))) at[last] = high(last) * at[last];
            else shell(last);
        } else {
            at[next] = high(next) * at[next];
            at[last] = high(last) * at[last];
        }
        return at;
    }
    Vec sphered(Random& random) const {
        Vec at;
        for (float& lane : at) lane = spread(random);
        const float size = at[2] * at[2] + (at[0] * at[0] + at[1] * at[1]);
        if (small > size) {
            at = AXIS_X;
        } else if (const float span = std::sqrt(size); !(epsilon > span)) {
            const float inverse = ONE / span;
            at = {at[0] * inverse, at[1] * inverse, at[2] * inverse};
        }
        const float t = real(random);
        return {at[0] * lerped(0, t), at[1] * lerped(1, t), at[2] * lerped(2, t)};
    }
    Vec rolled(Random& random) const {
        float x = spread(random), z = spread(random);
        const float size = x * x + z * z;
        if (small > size) {
            x = ONE;
            z = ZERO;
        } else {
            const float span = std::sqrt(size), unit = span < epsilon ? ONE : ONE / span;
            x = unit * x;
            z = unit * z;
        }
        const float t = real(random), u = real(random);
        return {x * lerped(0, t), lerped(1, u), z * lerped(2, t)};
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        Block& b = blocks[slot];
        if (!record.start) {
            if (b.delay > ZERO) b.delay = b.delay - (float)(uint32_t)context.frames;
            return;
        }
        Random random = engine.random(*this, (uint32_t)slot);
        if (type == 3) {
            const Vec at = point(record.coordinated(), record.position[0], record.position[1], record.position[2]);
            b.offset = point(cramer(context.final), at[0], at[1], at[2]);
        } else {
            b.offset = kind == 1 ? boxed(random) : kind == 2 ? sphered(random) : kind == 3 ? rolled(random) : ORIGIN;
        }
        b.force = spread(random) * force_range + ZERO;
        b.distance = spread(random) * distance_range + ZERO;
        b.reversal = spread(random) * reversal_range + ZERO;
        b.base = within(random, rate);
        b.time = ZERO;
        b.delay = within(random, delay);
    }
    Vec target(const Context& context, const Block& b, size_t slot) const {
        if (type == 3) {
            const Vec at = point(context.final, b.offset[0], b.offset[1], b.offset[2]);
            return path ? added(at, path->blocks[slot].previous) : at;
        }
        Vec out;
        Mat t = IDENTITY;
        aimed(aim, out, t);
        for (int lane = 0; lane < 3; ++lane)
            for (int row = 0; row < 3; ++row) out[lane] = out[lane] + b.offset[row] * t[row * 4 + lane];
        if (type == 2 && context.mirror) out[0] = -out[0];
        return out;
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        return {raw(b.offset[0]), raw(b.offset[1]), raw(b.offset[2]), raw(b.force), raw(b.distance),
                raw(b.reversal), raw(b.delay), raw(b.base), raw(b.time)};
    }
    std::vector<std::pair<const char*, std::vector<float>>> instance() const override {
        return {{"base", {base.begin(), base.end()}}, {"scale", {scale}}, {"turned", {turned.begin(), turned.end()}},
                {"force", {force}}, {"force_range", {force_range}}, {"reversal", {reversal}}, {"distance", {distance}},
                {"resist", {resist}}, {"radius", {radius}}};
    }
};

struct Vanish : Step {
    struct Block {
        uint32_t flags = 0;
        float timer = ZERO, total = ZERO;
    };
    int64_t area = 0, placed = 0;
    bool inverted = false, sudden = false, lagged, joined;
    Vec position{}, offset{}, scale{}, angle{}, center{};
    Pair frames{};
    Mat undo = IDENTITY;
    float small = ZERO;
    std::vector<Block> blocks;

    Vanish(const Values& values, const Values& extras, size_t count)
        : lagged(extras.on("lagged")), joined(extras.on("joint")), blocks(count) {
        read(values);
    }
    void read(const Values& values) {
        area = values.integer("area");
        placed = values.integer("placed");
        inverted = values.on("inverted");
        sudden = values.on("sudden");
        position = values.vector("position");
        offset = values.vector("offset");
        scale = values.vector("scale");
        angle = values.vector("angle");
        frames = values.span("frames");
    }
    void link(Engine& engine) override { small = engine.constants.small; }
    void update(Engine& engine, Context& context, PyObject* held) override {
        if (held != Py_None && !lagged) read(Values{held});
        place(context.final, engine.joint(*this), context.mirror);
        if (held != Py_None && lagged) read(Values{held});
    }
    void place(const Mat& m, const Mat* joint, bool mirror) {
        Mat turn = rotation_matrix(angle, 2);
        if (mirror)
            for (int row = 0; row < 12; row += 4) turn[row] = -turn[row];
        const bool held = joined && placed != 2;
        const Mat& basis = held ? IDENTITY : m;
        const std::array<Vec, 3> e{Vec{basis[0], basis[1], basis[2]}, Vec{basis[4], basis[5], basis[6]},
                                   Vec{basis[8], basis[9], basis[10]}};
        center = placed == 2 ? position
                 : held      ? joint ? Vec{(*joint)[12], (*joint)[13], (*joint)[14]} : center
                             : Vec{m[12], m[13], m[14]};
        for (int lane = 0; lane < 3 && placed != 2; ++lane)
            for (int row = 0; row < 3; ++row) center[lane] = center[lane] + offset[row] * e[row][lane];
        Mat sized = IDENTITY;
        for (int row = 0; row < 3; ++row) {
            const float size = std::fabs(scale[row]), kept = size > small ? size : small;
            const float* r = &turn[row * 4];
            for (int lane = 0; lane < 3; ++lane)
                sized[row * 4 + lane] = (placed == 2 ? r[lane]
                                                     : (e[0][lane] * r[0] + e[1][lane] * r[1]) + e[2][lane] * r[2])
                                        * kept;
        }
        undo = cramer(sized);
    }
    bool inside(const Record& record) const {
        const Vec p = record.world();
        const float dx = p[0] - center[0], dy = p[1] - center[1], dz = p[2] - center[2];
        Vec at;
        for (int lane = 0; lane < 3; ++lane) at[lane] = (undo[lane] * dx + undo[4 + lane] * dy) + undo[8 + lane] * dz;
        if (area == 0) return std::fabs(at[0]) <= ONE && std::fabs(at[1]) <= ONE && ONE >= std::fabs(at[2]);
        if (area == 1) return ONE >= at[2] * at[2] + (at[0] * at[0] + at[1] * at[1]);
        return area == 2 && ONE >= at[0] * at[0] + at[2] * at[2] && ONE >= std::fabs(at[1]);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        Block& b = blocks[slot];
        if (record.start) {
            Random random = engine.random(*this, record.spawnNo);
            b = {0, ZERO, ZERO};
            b.timer = b.total = within(random, frames);
            record.vanish = 0xff;
        }
        if (!(b.flags & 1)) {
            if (inside(record) == inverted) return;
            b.flags |= 1;
            if (sudden && record.start) {
                b.timer = ZERO;
                record.vanish = 0;
            }
        }
        b.timer = b.timer - (float)(uint32_t)context.frames;
        if (!(ZERO >= b.timer)) record.vanish = (uint8_t)_mm_cvttss_si32(_mm_set_ss(b.timer / b.total * WHITE));
        else if (!record.held) {
            record.vanished = true;
            record.alive = false;
        }
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        return {b.flags, raw(b.timer), raw(b.total)};
    }
    std::vector<std::pair<const char*, std::vector<float>>> instance() const override {
        return {{"center", {center.begin(), center.end()}}, {"undo", {undo.begin(), undo.end()}}};
    }
};

struct Repeat : Step {
    struct Block {
        Vec moved{}, shift{};
    };
    std::array<bool, 3> off{};
    Vec size{}, at{}, lengths{};
    float start = ZERO;
    Quat turn{ZERO, ZERO, ZERO, ONE};
    std::vector<Block> blocks;

    Repeat(const Values& values, size_t count) : blocks(count) { read(values); }
    void read(const Values& values) {
        off = {values.on("x"), values.on("y"), values.on("z")};
        size = values.vector("size");
        start = values.real("start");
    }
    void update(Engine&, Context& context, PyObject* held) override {
        if (held != Py_None) read(Values{held});
        const Mat& m = context.final;
        std::array<Quat, 3> r{};
        for (int row = 0; row < 3; ++row) {
            const float* e = &m[row * 4];
            lengths[row] = std::sqrt(e[3] * e[3] + (e[2] * e[2] + (e[0] * e[0] + e[1] * e[1])));
            const float scale = lengths[row] < 0x1p-126f ? 0x1p126f : ONE / lengths[row];
            for (int lane = 0; lane < 4; ++lane) r[row][lane] = e[lane] * scale;
        }
        const float trace = (r[0][0] + r[1][1]) + r[2][2];
        if (trace > ZERO) {
            const float s = std::sqrt(trace + ONE), h = HALF / s;
            turn = {h * (r[1][2] - r[2][1]), h * (r[2][0] - r[0][2]), h * (r[0][1] - r[1][0]), s * HALF};
        } else {
            constexpr int NEXT[3] = {1, 2, 0};
            int i = r[1][1] > r[0][0] ? 1 : 0;
            if (r[2][2] > r[i][i]) i = 2;
            const int j = NEXT[i], k = NEXT[j];
            const float s = std::sqrt(((r[i][i] - r[j][j]) - r[k][k]) + ONE), h = HALF / s;
            turn[i] = s * HALF;
            turn[3] = h * (r[j][k] - r[k][j]);
            turn[j] = h * (r[i][j] + r[j][i]);
            turn[k] = h * (r[i][k] + r[k][i]);
        }
        at = {m[12], m[13], m[14]};
    }
    Quat wrapped(const Vec& g) const {
        const float qx = turn[0], qy = turn[1], qz = turn[2], qw = turn[3];
        const float dx = g[0] - at[0], dy = g[1] - at[1], dz = g[2] - at[2];
        float tx = -qy * dz + dy * qz, ty = -qz * dx + dz * qx, tz = -qx * dy + dx * qy;
        tx = tx + tx;
        ty = ty + ty;
        tz = tz + tz;
        const float lx = (tx * qw + dx) + (-qy * tz + qz * ty), ly = (dy + ty * qw) + (-qz * tx + qx * tz);
        const float lz = (dz + tz * qw) + (ty * -qx + tx * qy);
        const Vec extent{size[0] * lengths[0], size[1] * lengths[1], size[2] * lengths[2]};
        const Vec w{(lx / extent[0] + ONE) * HALF, (ly / extent[1] + ONE) * HALF, (lz / extent[2] + ONE) * HALF};
        Vec a;
        for (int lane = 0; lane < 3; ++lane) {
            const float f = w[lane] - (off[lane] ? ZERO : std::floor(w[lane]));
            a[lane] = (f + f) + -ONE;
        }
        float most = ZERO;
        for (int lane = 0; lane < 3; ++lane) {
            const float size = std::fabs(a[lane]);
            if (!off[lane]) most = size > most ? size : most;
        }
        const float edge = ONE - start, r = (most - start) / (1e-6f > edge ? 1e-6f : edge);
        const float fade = r < ZERO ? ONE : r < ONE ? ONE - r : ZERO;
        const float px = a[0] * extent[0], py = a[1] * extent[1], pz = a[2] * extent[2];
        float sx = py * -qz + qy * pz, sy = pz * -qx + qz * px, sz = py * qx + px * -qy;
        sx = sx + sx;
        sy = sy + sy;
        sz = sz + sz;
        return {at[0] + ((px + qw * sx) + (qy * sz + sy * -qz)), at[1] + ((py + qw * sy) + (qz * sx + sz * -qx)),
                at[2] + ((sz * qw + pz) + (qx * sy + sx * -qy)), fade};
    }
    void particle(Engine& engine, Record& record, size_t slot, Context&) override {
        if (!record.alive) return;
        Block& b = blocks[slot];
        const Vec g = point(record.coordinated(), record.position[0], record.position[1], record.position[2]);
        const Quat w = wrapped(g);
        const float dx = w[0] - g[0], dy = w[1] - g[1], dz = w[2] - g[2];
        if (!(dz * dz + (dx * dx + dy * dy) > 1e-6f)) {
            b = {};
        } else {
            const Vec p = record.local({w[0], w[1], w[2]}, engine.constants.epsilon, false);
            b = {{dx, dy, dz}, {p[0] - record.position[0], p[1] - record.position[1], p[2] - record.position[2]}};
            record.position = p;
        }
        record.alphaRate = w[3] * record.alphaRate;
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        return {raw(b.moved[0]), raw(b.moved[1]), raw(b.moved[2]), raw(b.shift[0]), raw(b.shift[1]), raw(b.shift[2])};
    }
    std::vector<std::pair<const char*, std::vector<float>>> instance() const override {
        return {{"turn", {turn.begin(), turn.end()}}, {"at", {at.begin(), at.end()}},
                {"lengths", {lengths.begin(), lengths.end()}}};
    }
};

struct Mechanics : Step {
    bool launched, hides, regist;
    int64_t blowing, orbiting, attracting;
    const Wind* wind = nullptr;
    const Orbit* orbit = nullptr;
    Attractor* attractor = nullptr;

    explicit Mechanics(const Values& extras)
        : launched(extras.on("launched")), hides(extras.on("hides")), regist(extras.on("regist")),
          blowing(extras.integer("wind")), orbiting(extras.integer("orbit")), attracting(extras.integer("attractor")) {}
    void link(Engine& engine) override {
        wind = dynamic_cast<const Wind*>(engine.steps[(size_t)blowing].get());
        if (orbiting >= 0) orbit = dynamic_cast<const Orbit*>(engine.steps[(size_t)orbiting].get());
        if (attracting >= 0) attractor = dynamic_cast<Attractor*>(engine.steps[(size_t)attracting].get());
        if (!wind || orbiting >= 0 && !orbit || attracting >= 0 && !attractor) {
            PyErr_SetString(PyExc_TypeError, "the mechanics' wind, orbit or attractor step has another model");
            throw Raised{};
        }
    }
    void attracted(const Engine& engine, Record& record, size_t slot, const Vec& at, Vec& moved, float step,
                   const Context& context) const {
        Attractor::Block& b = attractor->blocks[slot];
        if (!(b.delay <= ZERO)) return;
        const Vec p = record.global(at), q = attractor->target(context, b, slot);
        const float dz = q[2] - p[2], dx = q[0] - p[0], dy = q[1] - p[1];
        const float span = std::sqrt(dz * dz + (dx * dx + dy * dy)), radius = attractor->radius;
        if (!(radius < ZERO || span <= radius)) return;
        const Mat& m = record.transform;
        Vec n;
        for (int lane = 0; lane < 3; ++lane) n[lane] = (dx * m[4 * lane] + dy * m[4 * lane + 1]) + dz * m[4 * lane + 2];
        const float size = std::sqrt(n[2] * n[2] + (n[0] * n[0] + n[1] * n[1]));
        const float unit = size < engine.constants.epsilon ? ONE : ONE / size;
        const float reach = (attractor->distance + b.distance) * attractor->scale;
        const float reverse = span - reach <= ZERO ? -(attractor->reversal + b.reversal) : ONE;
        float base = ONE;
        if (attractor->inner > span) {
            b.time = step + b.time;
            base = b.base;
        } else {
            const float less = b.time - step;
            b.time = less > ZERO ? less : ZERO;
        }
        const float pull = (attractor->force + b.force) * reverse * context.delta * engine.constants.second;
        const float kept = power_of(base, b.time);
        const Vec a{kept * (n[0] * unit * pull), kept * (n[1] * unit * pull), n[2] * unit * pull * kept};
        for (int lane = 0; lane < 3; ++lane) moved[lane] = moved[lane] + a[lane];
        const float length = std::sqrt(moved[2] * moved[2] + (moved[0] * moved[0] + moved[1] * moved[1]));
        const float inverse = length < engine.constants.epsilon ? ONE : ONE / length;
        const float half = attractor->resist * HALF;
        const bool clamps = attractor->clamped && !regist;
        const float most = step < ONE ? step : ONE, share = ONE < step ? ONE / step : ONE;
        for (int lane = 0; lane < 3; ++lane) {
            const float drag = moved[lane] * moved[lane] * (moved[lane] * inverse) * half;
            const float pulled = clamps ? share * (a[lane] - most * drag) : a[lane] - step * drag;
            record.velocity[lane] = base * (pulled + record.velocity[lane]);
        }
    }
    void blown(const Engine& engine, Record& record, size_t slot, float step) const {
        const Wind::Block& block = wind->blocks[slot];
        const float share = wind->strength * block.ramp, scale = block.scale, second = engine.constants.second;
        Vec at = record.world();
        for (int lane = 0; lane < 3; ++lane)
            at[lane] = step * (share * (scale * wind->push[lane] + block.velocity[lane])) * second + at[lane];
        record.position = record.local(at, engine.constants.epsilon);
    }
    static Vec down(const Engine& engine, const Record& record) {
        if (record.useVelocityWorldCoordinates) return AXIS_Y;
        const Mat& m = record.transform;
        return normalized(m[1], m[5], m[9], engine.constants.epsilon);
    }
    static void hide(const Engine& engine, Record& record, const Context& context) {
        Vec moved = record.velocity;
        if (record.useVelocityOffset) moved = added(moved, record.velocityOffset);
        if (record.useVelocityWorldCoordinates) moved = unscaled(moved, context.final, engine.constants.least);
        for (int at = 0; at < 3; ++at) record.prevPosition[at] = record.prevPosition[at] - moved[at];
        record.prevGlobal = record.global(record.prevPosition);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (record.freezePosition) return;
        if (record.start && hides) hide(engine, record, context);
        if ((record.start && !context.full) || context.delta <= ZERO) return;
        const float step = context.delta * engine.constants.rate;
        const Vec down_ = down(engine, record);
        const float fallen = step * record.gravity + record.gravityAccume;
        record.gravityAccume = fallen;
        if (wind->present && !(context.delays & 0x100)) blown(engine, record, slot, step);
        const Vec speed = record.useVelocityOffset ? added(record.velocity, record.velocityOffset) : record.velocity;
        const Vec pull{down_[0] * fallen, down_[1] * fallen, down_[2] * fallen};
        Vec at = record.position, moved;
        const float drag = record.velocityCoef;
        if (!context.full) {
            moved = added(speed, pull);
        } else {
            moved = ZERO < drag ? speed : ORIGIN;
            if (ZERO < drag && drag != ONE) {
                const float coasted = (power_of(drag, step) - ONE) * (ONE / log_of(drag));
                for (int axis = 0; axis < 3; ++axis) at[axis] = coasted * speed[axis] + at[axis];
                moved = ORIGIN;
            }
            for (int axis = 0; axis < 3; ++axis) at[axis] = pull[axis] * HALF * step + at[axis];
        }
        if (attractor) attracted(engine, record, slot, at, moved, step, context);
        if (!record.useVelocityWorldCoordinates || (launched && record.useLegacyVelocityWorldCoordinates)) {
            for (int axis = 0; axis < 3; ++axis) at[axis] = moved[axis] * step + at[axis];
        } else if (launched) {
            Vec& offset = record.postTransformPositionOffset;
            for (int axis = 0; axis < 3; ++axis) offset[axis] = moved[axis] * step + offset[axis];
        }
        record.position = at;
        if (drag != ZERO || ZERO < step) {
            const float kept = power_of(drag, step);
            for (float& value : record.velocity) value = kept * value;
        }
        if (orbit && !(context.delays & 0x40) && !orbit->local)
            for (int axis = 0; axis < 3; ++axis)
                record.position[axis] = orbit->blocks[slot].delta[axis] + record.position[axis];
    }
};

struct Mechanics2D : Step {
    float units;
    int64_t orbiting;
    const Orbit2D* orbit = nullptr;

    explicit Mechanics2D(const Values& extras) : units(extras.real("units")), orbiting(extras.integer("orbit")) {}
    void link(Engine& engine) override {
        if (orbiting < 0) return;
        orbit = dynamic_cast<const Orbit2D*>(engine.steps[(size_t)orbiting].get());
        if (!orbit) {
            PyErr_SetString(PyExc_TypeError, "the 2D mechanics' orbit step is not a 2D orbit model");
            throw Raised{};
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if ((record.start && !context.full) || ZERO >= context.delta) return;
        const float step = context.delta * engine.constants.rate;
        const float fallen = step * record.gravity + record.gravityAccume, fall = fallen * ZERO;
        record.gravityAccume = fallen;
        float vx = record.velocity[0], vy = record.velocity[1], wx = ZERO, wy = ZERO;
        if (record.useVelocityOffset) {
            vx = vx + record.velocityOffset[0];
            vy = vy + record.velocityOffset[1];
        }
        float px = record.position[0], py = record.position[1];
        const float drag = record.velocityCoef;
        if (!context.full) {
            wx = vx + fall;
            wy = vy + fallen;
        } else {
            if (!(ZERO >= drag) && drag == ONE) {
                wx = vx;
                wy = vy;
            } else if (!(ZERO >= drag)) {
                const float coasted = (power_of(drag, step) + -ONE) * (ONE / log_of(drag));
                px = vx * coasted * units + px;
                py = vy * coasted * units + py;
            }
            px = step * (fall * HALF) * units + px;
            py = step * (fallen * HALF) * units + py;
        }
        px = wx * step * units + px;
        py = wy * step * units + py;
        if (step > ZERO || drag != ZERO) {
            const float kept = power_of(drag, step);
            record.velocity[0] = kept * record.velocity[0];
            record.velocity[1] = kept * record.velocity[1];
        }
        if (orbit) {
            px = units * orbit->blocks[slot].move[0] + px;
            py = units * orbit->blocks[slot].move[1] + py;
        }
        record.position[0] = px;
        record.position[1] = py;
    }
};

struct Noise : Step {
    using Block = std::array<float, 17>;
    std::array<Pair, 8> pairs{};
    bool present, hides;
    std::vector<Block> blocks;

    Noise(const Values& values, const Values& extras, size_t count)
        : present(values.present()), hides(extras.on("hides")), blocks(count) {
        if (present) read(values);
    }
    void read(const Values& values) {
        static const char* const names[8] = {"low", "low_coef", "low_width", "low_width_coef",
                                             "high", "high_coef", "high_width", "high_width_coef"};
        for (int at = 0; at < 8; ++at) pairs[at] = values.span(names[at]);
    }
    static float turned(float angle, float turn) {
        const float rest = std::fmod(angle, turn);
        return ZERO <= rest ? rest : turn - rest;
    }
    Vec offset(const Block& p, float low, float high) const {
        const float wide = (pairs[2][1] * p[6] + pairs[2][0]) * p[11];
        const float tall = (pairs[6][1] * p[2] + pairs[6][0]) * p[9];
        const float x = cosine_of(low) * wide + tall * cosine_of(high);
        const float y = sine_of(low) * wide + tall * sine_of(high);
        return {x * p[15], x * p[16], y};
    }
    void begin(const Engine& engine, Block& p, size_t slot) const {
        Random random = engine.random(*this, (uint32_t)slot);
        const float turn = engine.constants.turn;
        p[12] = real(random) * turn;
        p[13] = real(random) * turn;
        for (const int at : {4, 0, 6, 2}) p[at] = spread(random);
        for (int at = 8; at < 12; ++at) p[at] = ONE;
        const float a = spread(random), b = spread(random);
        const float reach = root(a * a + b * b), inverse = ONE / reach;
        p[15] = reach < engine.constants.small ? ONE : inverse * a;
        p[16] = engine.constants.small > reach ? ZERO : inverse * b;
        for (const int at : {5, 1, 7, 3}) p[at] = spread(random);
    }
    static float bounded(float value) { return std::isinf(value) ? bits(0x7f7fffffu) : value; }
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) read(Values{held});
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive || !present) return;
        Block& p = blocks[slot];
        if (record.start) begin(engine, p, slot);
        const Vec moved = offset(p, ZERO + p[13], ZERO + p[12]);
        for (int at = 0; at < 3; ++at) record.positionOffset[at] = moved[at] + record.positionOffset[at];
        record.usePositionOffset = true;
        const float turn = engine.constants.turn, cycle = context.delta * turn;
        const float high = turned(bounded((pairs[4][1] * p[0] + pairs[4][0]) * cycle * p[8]), turn);
        const float low = turned(bounded((pairs[0][1] * p[4] + pairs[0][0]) * cycle * p[10]), turn);
        if (record.start && hides) {
            const Vec back = offset(p, p[13] + -low, p[12] + -high);
            for (int at = 0; at < 3; ++at) record.prevPosition[at] = back[at] + record.prevPosition[at];
        }
        if (record.freezeAnimation) return;
        p[12] = turned(high + p[12], turn);
        p[13] = turned(low + p[13], turn);
        const float step = context.delta * engine.constants.rate;
        static const int decays[4][3] = {{1, 5, 10}, {5, 1, 8}, {3, 7, 11}, {7, 3, 9}};
        for (const auto& [coef, side, at] : decays) {
            const float rate = pairs[coef][1] * p[side] + pairs[coef][0];
            p[at] = (rate == ONE ? ONE : power_of(rate, step)) * p[at];
        }
    }
};

bool passing(int64_t& wait, float& began, const Record& record, const Context& context) {
    if (wait < 1) return false;
    wait -= context.frames;
    if (wait < 1) began = record.frame;
    return true;
}

struct Scale : Step {
    struct Block {
        std::array<float, 4> adds{}, coefs{}, starts{};
        int64_t wait = 0;
        float began = ZERO;
    };
    std::array<Pair, 4> adds, coefs;
    Range wait;
    bool legacy;
    std::vector<Block> blocks;

    Scale(const Values& values, const Values& extras, size_t count)
        : wait(values.range("wait")), legacy(extras.on("legacy")), blocks(count) {
        read(values);
    }
    void read(const Values& values) {
        const char* const names[] = {"scalar", "x", "y", "z"};
        const char* const coefficients[] = {"scalar_coef", "x_coef", "y_coef", "z_coef"};
        for (int at = 0; at < 4; ++at) {
            adds[at] = values.span(names[at]);
            coefs[at] = values.span(coefficients[at]);
        }
    }
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) read(Values{held});
    }
    void begin(const Engine& engine, const Record& record, Block& block, Random& random) const {
        for (int at = 0; at < 4; ++at) {
            block.adds[at] = engine.drawn(random, adds[at]);
            block.coefs[at] = engine.drawn(random, coefs[at]);
            if (!at) block.began = record.frame;
        }
        if (legacy)
            for (int at = 0; at < 4; ++at)
                block.adds[at] = (ZERO < block.coefs[at] ? ONE / block.coefs[at] : ZERO) * block.adds[at];
        block.wait = frames(random, wait);
    }
    static float grown(float passed, float start, float add, float coef) {
        if (coef == ONE) return passed * add + start;
        return add * coef * (ONE - power_of(coef, passed)) / (ONE - coef) + start;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (record.freezeAnimation || context.delays & 0x10) return;
        Block& block = blocks[slot];
        if (record.start || context.delays & 0x20) {
            Random random = engine.random(*this, record.spawnNo);
            begin(engine, record, block, random);
            return;
        }
        if (!record.alive || passing(block.wait, block.began, record, context)) return;
        const float passed = record.frame - block.began;
        std::array<float, 4> sizes;
        for (int at = 0; at < 4; ++at) {
            const float size = grown(passed, block.starts[at], block.adds[at], block.coefs[at]);
            sizes[at] = size < ZERO ? ZERO : size;
        }
        record.sizeScalar = sizes[0];
        record.size = {sizes[1], sizes[2], sizes[3]};
    }
    void after(Engine&, Record& record, size_t slot, Context& context) override {
        if (!record.freezeAnimation && !(context.delays & 0x10) && (record.start || context.delays & 0x20))
            blocks[slot].starts = {record.sizeScalar, record.size[0], record.size[1], record.size[2]};
    }
};

struct Rotate : Step {
    struct Block {
        Vec base{}, speed{}, coef{};
        int64_t wait = 0;
        float began = ZERO;
    };
    std::array<Pair, 3> adds, coefs;
    Range wait;
    bool reverse;
    std::vector<Block> blocks;

    Rotate(const Values& values, size_t count)
        : wait(values.range("wait")), reverse(values.on("reverse")), blocks(count) {
        read(values);
    }
    void read(const Values& values) {
        const char* const coefficients[] = {"x_coef", "y_coef", "z_coef"};
        for (int at = 0; at < 3; ++at) {
            adds[at] = values.span(AXES[at]);
            coefs[at] = values.span(coefficients[at]);
        }
    }
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) read(Values{held});
    }
    void begin(const Record& record, Block& block, Random& random) const {
        for (int at = 0; at < 3; ++at) {
            float turn = within(random, adds[at]);
            block.coef[at] = within(random, coefs[at]);
            if (reverse && !(random.next() & 1)) turn = turn * -ONE;
            block.base[at] = block.speed[at] = turn;
        }
        block.began = record.frame;
        block.wait = frames(random, wait);
    }
    static float wrapped(float angle, float turn) {
        if (angle <= turn) return angle < ZERO ? std::ceil(angle / -turn) * turn + angle : angle;
        return angle - std::floor(angle / turn) * turn;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (record.freezeAnimation || context.delays & 4) return;
        Block& block = blocks[slot];
        if (record.start || context.delays & 8) {
            Random random = engine.random(*this, record.spawnNo);
            begin(record, block, random);
            return;
        }
        if (!record.alive || passing(block.wait, block.began, record, context)) return;
        const float step = context.delta * engine.constants.rate, passed = record.frame - block.began;
        for (int at = 0; at < 3; ++at) {
            const float angle = step * block.speed[at] + record.rotation[at];
            record.rotation[at] = record.destinationRotation ? angle : wrapped(angle, engine.constants.turn);
        }
        for (int at = 0; at < 3; ++at)
            if (block.coef[at] != ZERO && block.coef[at] != ONE)
                block.speed[at] = power_of(block.coef[at], passed) * block.base[at];
    }
};

struct Normal : Step {
    int64_t mode;
    const Shape* shape = nullptr;

    explicit Normal(const Values& values) : mode(values.integer("mode")) {}
    void link(Engine& engine) override {
        for (const auto& step : engine.steps)
            if (const auto* found = dynamic_cast<const Shape*>(step.get()); found != nullptr && found->present)
                shape = found;
    }
    void particle(Engine&, Record& r, size_t, Context& context) override {
        if (mode == 0) r.normal = 0;
        if (shape == nullptr || mode < 1 || mode > 4 || (mode % 2 == 0 && !r.start)) return;
        const Mat& m = context.final;
        const float x = r.position[0], y = r.position[1], z = r.position[2];
        const float w = ((x * ZERO + y * ZERO) + z * ZERO) + ONE, scale = w != ZERO ? ONE / w : ZERO;
        Vec v{};
        for (int at = 0; at < 3; ++at) {
            v[at] = (x * m[at] + y * m[4 + at]) + z * m[8 + at];
            if (mode > 2) v[at] = (v[at] + ZERO) * scale;
        }
        const float length = root(v[2] * v[2] + (v[0] * v[0] + v[1] * v[1]));
        const float inverse = length < 0x1p-23f ? ONE : ONE / length;
        Vec out = {v[0] * inverse, v[1] * inverse, v[2] * inverse};
        if (mode > 2) {
            const float qx = shape->spin[0], qy = shape->spin[1], qz = shape->spin[2], qw = shape->spin[3];
            const float x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
            const float xx = qx * x2, zz = qz * z2, p1 = qx * y2, p2 = qy * z2, r1 = qw * z2, r2 = qw * x2;
            const Vec a = {p1 - r1, ONE - xx - zz, p2 + r2};
            const float d = (a[0] * out[0] + a[1] * out[1]) + a[2] * out[2];
            if (d == ONE) {
                out = a;
            } else {
                const float t = (out[2] * v[2] + (out[1] * v[1] + out[0] * v[0])) * d;
                out = {v[0] - a[0] * t, v[1] - a[1] * t, v[2] - a[2] * t};
                const float side = root(out[2] * out[2] + (out[0] * out[0] + out[1] * out[1]));
                const float reach = ONE / side;
                if (!(0x1p-23f > side)) out = {out[0] * reach, out[1] * reach, out[2] * reach};
            }
        }
        const uint32_t hx = half_of(out[0], false), hy = half_of(out[1], false), hz = half_of(out[2], false);
        r.normal = hx >> 5 | (hy << 6 & 0x3ff800) | (hz & 0xffc0) << 16;
    }
};

struct Blink : Step {
    float low, high;
    int64_t curve;
    std::array<Pair, 4> spans;
    std::vector<std::array<float, 5>> states;

    Blink(const Values& values, size_t count)
        : low(values.real("low")), high(values.real("high")), curve(values.integer("curve")), states(count) {
        const char* const names[] = {"speed", "wide", "fast", "width"};
        for (int at = 0; at < 4; ++at) spans[at] = values.span(names[at]);
    }
    void begin(std::array<float, 5>& state, Random& random) {
        const float speed = within(random, spans[0]);
        const float near = within(random, spans[1]);
        const float fast = within(random, spans[2]);
        const float far = within(random, spans[3]);
        state = {real(random), speed, near + near, fast, far + far};
        if (curve != 1) return;
        const float total = std::fabs(far) + std::fabs(near);
        if (total != ZERO) {
            const float width = high - low;
            state[2] = near / total * width;
            state[4] = far / total * width;
            state[2] = state[2] + state[2];
            state[4] = state[4] + state[4];
        }
        const float first = state[2], second = state[4];
        if (ZERO > near) low = std::fabs(first) * HALF + low;
        if (ZERO > far) low = std::fabs(second) * HALF + low;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        auto& state = states[slot];
        if (record.start) {
            Random random = engine.random(*this, record.spawnNo);
            begin(state, random);
        }
        float phase = state[1] * context.delta + state[0];
        phase = phase - std::floor(phase);
        state[0] = phase;
        float held = phase * state[2];
        float wave = phase <= HALF ? held : state[2] - held;
        if (state[3] != ZERO) {
            float part = phase * state[3];
            part = part - std::floor(part);
            held = part * state[4];
            wave = HALF >= part ? held + wave : wave + (state[4] - held);
        }
        const float rate = curve == 1 ? wave + low : wave < low ? low : wave < high ? wave : high;
        record.alphaRate = rate * record.alphaRate;
    }
};

Tone mixed(const Tone& low, const Tone& high, float rate) {
    Tone out;
    for (int at = 0; at < 4; ++at) {
        const float a = (float)low[at], value = ((float)high[at] - a) * rate + a;
        out[at] = !(value <= WHITE) ? 255 : ZERO <= value ? (uint8_t)((int64_t)value & 0xFF) : 0;
    }
    return out;
}

struct Tinted : Step {
    Tone color, reach;
    bool ranged, keep_assigned = true;

    explicit Tinted(const Values& values)
        : color(values.tone("color")), reach(values.tone("range")), ranged(values.on("ranged")) {}
    void update(Engine&, Context&, PyObject* held) override {
        const Values values{held};
        color = values.tone("color");
        reach = values.tone("range");
    }
    void tint(Record& record, Random& random) const {
        if (record.assignedColor && keep_assigned) return;
        if (!ranged)
            record.color = color;
        else if (record.start)
            record.color = mixed(color, reach, real(random));
    }
};

uint32_t packed(const Tone& c) {
    return c[0] | (uint32_t)c[1] << 8 | (uint32_t)c[2] << 16 | (uint32_t)c[3] << 24;
}

uint32_t placed_colour(float x, const std::array<uint32_t, 3>& c, uint32_t a, uint32_t b) {
    if (x == ZERO) return c[0];
    float t = ZERO;
    uint32_t lo = c[0], hi = c[1];
    if (x <= (float)a) {
        if (a) t = x / (float)a;
    } else if ((float)b < x) {
        return c[2];
    } else {
        if (b - a) t = (x - (float)a) / (float)(b - a);
        lo = c[1];
        hi = c[2];
    }
    uint32_t out = 0;
    for (int ch = 0; ch < 4; ++ch) {
        const float l = (float)(lo >> 8 * ch & 0xff), h = (float)(hi >> 8 * ch & 0xff);
        out |= ((uint32_t)_mm_cvttss_si64(_mm_set_ss(l + t * (h - l))) & 0xff) << 8 * ch;
    }
    return out;
}

struct Trail : Tinted {
    struct Entry {
        Vec position{}, direction{};
    };
    struct Point {
        Vec position{};
        float u = ZERO, v = ZERO;
        uint32_t color = 0;
        Vec tangent{}, normal{};
    };
    struct Slot {
        float scalar = ZERO;
        uint32_t count = 0, counter = 0, sections = 0;
        std::vector<Entry> entries;
        std::vector<Point> points;
    };
    Pair length, ratios;
    float least, tiny, widest = ONE, distance;
    uint32_t interval, cap, side, spline, rows;
    int64_t axis;
    bool placed, stretch;
    std::array<uint32_t, 3> places;
    std::vector<Slot> slots;

    Trail(const Values& values, const Values& extras, size_t count)
        : Tinted(values), length(values.span("length")), ratios{values.real("ratio1"), values.real("ratio2")},
          least(extras.real("least")), tiny(extras.real("tiny")), distance(values.real("distance")),
          interval((uint32_t)values.integer("interval")), cap((uint32_t)values.integer("divisions") + 2),
          side((uint32_t)values.integer("vertical") + 2), spline((uint32_t)values.integer("spline")),
          axis(values.integer("axis")), placed(values.integer("placed") != 0), stretch(values.on("stretch")),
          places{packed(values.tone("head")), packed(values.tone("place1")), packed(values.tone("place2"))},
          slots(count) {
        if (!interval) throw Fault{"a polygon trail whose intervalFrame is 0 makes the game divide by zero"};
        const int64_t divisions = values.integer("divisions");
        rows = (uint32_t)(divisions + std::max<int64_t>(divisions + 1, 0) * (int64_t)spline + 2);
        for (Slot& s : slots) {
            s.entries.resize(cap);
            s.points.resize((size_t)rows * side);
        }
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        length = Values{held}.span("length");
        const Mat& m = context.final;
        std::array<float, 3> lens{};
        for (int row = 0; row < 3; ++row) {
            const float x = m[4 * row], y = m[4 * row + 1], z = m[4 * row + 2];
            lens[row] = std::sqrt(z * z + (x * x + y * y));
        }
        const float pair = lens[0] > lens[1] ? lens[0] : lens[1];
        widest = lens[2] > pair ? lens[2] : pair;
    }
    Vec normal(const Vec& v) const {
        const float len = std::sqrt(v[2] * v[2] + (v[0] * v[0] + v[1] * v[1]));
        const float k = len < least ? ONE : ONE / len;
        return {v[0] * k, v[1] * k, v[2] * k};
    }
    virtual Entry head(const Record& record) const {
        if (record.useVelocityWorldCoordinates && (axis < 0 || axis > 5))
            throw Fault{"a polygon trail in world coordinates whose axis is outside 0-5 makes the game aim along an "
                        "unset buffer"};
        const Mat t = record.useVelocityWorldCoordinates ? record.sized() : record.transform;
        const Vec at = record.usePositionOffset ? added(record.position, record.positionOffset) : record.position;
        std::array<Vec, 3> rows;
        for (int row = 0; row < 3; ++row) {
            const float* r = &t[4 * row];
            const float len = std::sqrt(r[3] * r[3] + (r[2] * r[2] + (r[0] * r[0] + r[1] * r[1])));
            const float k = len < least ? ONE : ONE / len;
            rows[row] = {r[0] * k, r[1] * k, r[2] * k};
        }
        Entry out;
        for (int lane = 0; lane < 3; ++lane)
            out.position[lane] =
                t[12 + lane] + ((at[1] * rows[1][lane] + at[0] * rows[0][lane]) + at[2] * rows[2][lane]);
        const int64_t row = axis == 0 || axis == 3 ? 0 : axis == 2 || axis == 5 ? 2 : 1;
        Vec dir{t[4 * row], t[4 * row + 1], t[4 * row + 2]};
        if (axis >= 3 && axis <= 5) dir = {-dir[0], -dir[1], -dir[2]};
        out.direction = normal(dir);
        return out;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Random random = engine.random(*this, record.spawnNo);
        if (!record.assignedColor || !keep_assigned) {
            if (placed)
                record.color = {0xff, 0xff, 0xff, 0xff};
            else
                tint(record, random);
        }
        Slot& s = slots[slot];
        if (record.start) {
            s.scalar = tiny < length[1] || length[1] < -tiny ? within(random, length) : length[0];
            record.sizeScalar = s.scalar * widest;
            record.sizeFix = {ONE, ONE};
            record.size[0] = context.mirror ? -ONE : ONE;
            record.size[1] = ONE;
            s.entries[0] = head(record);
            s.entries[1] = s.entries[cap - 1] = s.entries[0];
            s.count = 1;
            return;
        }
        s.counter += (uint32_t)context.frames;
        const bool shift = s.counter >= interval;
        record.sizeScalar = widest * s.scalar;
        if (stretch)
            stretched(record, s);
        else {
            uint32_t n = s.count;
            if (shift) {
                n = n + 1 < cap ? n + 1 : cap;
                for (uint32_t at = n - 1; at > 0; --at) s.entries[at] = s.entries[at - 1];
            }
            s.entries[0] = head(record);
            for (uint32_t at = 0; at < n; ++at) s.entries[at].direction = normal(s.entries[at].direction);
            s.count = n;
        }
        rasterize(record.sizeScalar, s);
        s.counter %= interval;
    }
    void rasterize(float width, Slot& s) const {
        const uint32_t n = s.count, v_count = side;
        const float k = ONE / (float)(v_count - 1);
        std::vector<Point>& p = s.points;
        s.sections = (n - 1) * spline + n;
        if ((size_t)s.sections * v_count > p.size()) throw Fault{"a polygon trail holds more points than its grid"};
        const auto row = [&](uint32_t at, const Entry& e) {
            for (uint32_t v = 0; v < v_count; ++v) {
                const float t = k * (float)v;
                for (int lane = 0; lane < 3; ++lane)
                    p[(size_t)at * v_count + v].position[lane] = t * (width * e.direction[lane]) + e.position[lane];
            }
        };
        if (!spline) {
            for (uint32_t i = 0; i < n; ++i) row(i, s.entries[i]);
        } else {
            const float steps = (float)(int32_t)(spline + 1);
            const uint32_t per = spline + 1 > 1 ? spline + 1 : 1;
            for (uint32_t seg = 0; seg + 1 < n; ++seg) {
                std::array<Vec, 4> base{}, tip{};
                for (int j = 0; j < 4; ++j) {
                    const int64_t at = std::clamp<int64_t>((int64_t)seg + j - 1, 0, (int64_t)n - 1);
                    const Entry& e = s.entries[(size_t)at];
                    base[j] = e.position;
                    for (int lane = 0; lane < 3; ++lane) tip[j][lane] = e.direction[lane] * width + e.position[lane];
                }
                for (uint32_t r = 0; r < per; ++r) {
                    const float t = (float)(int32_t)r / steps, t2 = t * t, t3 = t2 * t;
                    const float w0 = t2 + t2 - t3 - t, w1 = t3 * 3.0f + t2 * -5.0f + TWO;
                    const float w2 = t3 * -3.0f + t2 * 4.0f + t, w3 = t3 - t2;
                    Vec a{}, d{};
                    for (int lane = 0; lane < 3; ++lane) {
                        a[lane] = (((w0 * base[0][lane] + w1 * base[1][lane]) + w2 * base[2][lane]) +
                                   w3 * base[3][lane]) * HALF;
                        d[lane] = (((w0 * tip[0][lane] + w1 * tip[1][lane]) + w2 * tip[2][lane]) +
                                   w3 * tip[3][lane]) * HALF - a[lane];
                    }
                    const size_t first = ((size_t)seg * per + r) * v_count;
                    for (uint32_t v = 0; v < v_count; ++v)
                        for (int lane = 0; lane < 3; ++lane)
                            p[first + v].position[lane] = a[lane] + d[lane] * (k * (float)v);
                }
            }
            row(s.sections - 1, s.entries[n - 1]);
        }
        const float across = (float)(v_count - 1);
        for (uint32_t v = 0; v < v_count; ++v) {
            p[v].v = ZERO;
            float total = ZERO;
            for (uint32_t r = 1; r < s.sections; ++r) {
                const Vec &a = p[(size_t)(r - 1) * v_count + v].position, &b = p[(size_t)r * v_count + v].position;
                const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
                total = total + std::sqrt(dz * dz + (dx * dx + dy * dy));
                p[(size_t)r * v_count + v].v = total;
            }
            const float scale = ZERO < total ? ONE / total : ZERO;
            for (uint32_t r = 0; r < s.sections; ++r) {
                Point& q = p[(size_t)r * v_count + v];
                q.v = scale * q.v;
                q.u = (float)v / across;
            }
        }
        const uint32_t a = (uint32_t)_mm_cvttss_si64(_mm_set_ss((float)rows * ratios[0]));
        const uint32_t b = (uint32_t)_mm_cvttss_si64(_mm_set_ss((float)rows * ratios[1]));
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t c = placed ? placed_colour((float)r, places, a, b) : 0xffffffffu;
            for (uint32_t v = 0; v < v_count; ++v) p[(size_t)r * v_count + v].color = c;
        }
    }
    static Vec tip(const Entry& e) {
        return {e.position[0] + e.direction[0], e.position[1] + e.direction[1], e.position[2] + e.direction[2]};
    }
    static float apart(const Vec& a, const Vec& b) {
        const float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
        return z * z + (x * x + y * y);
    }
    void stretched(const Record& record, Slot& s) const {
        const Entry h = head(record);
        std::vector<Entry>& e = s.entries;
        if (h.position == e[0].position && h.direction == e[0].direction) return;
        const uint32_t n = s.count + 1 < cap ? s.count + 1 : cap;
        s.count = n;
        std::vector<Entry> t(cap);
        t[0] = {h.position, normal(h.direction)};
        uint32_t out = 1;
        const float spacing = n < 2 ? ZERO : distance * record.sizeScalar / (float)n;
        float carried = ZERO;
        for (uint32_t i = 0, last = n - 1; n >= 2 && i < n && out < n; ++i) {
            const Entry& a = i == 0 ? h : e[i - 1];
            const Entry& b = e[i < last ? i : last];
            const Vec at = tip(a), bt = tip(b);
            const float near = apart(a.position, b.position), far = apart(at, bt);
            const float seg = std::sqrt(far > near ? far : near);
            if (spacing - carried > seg || tiny > std::fabs(seg)) {
                carried = carried + seg;
                continue;
            }
            const Entry& p0 = i < 2 ? h : e[i - 2];
            const Entry& p3 = e[i + 1 < last ? i + 1 : last];
            const Vec p0t = tip(p0), p3t = tip(p3);
            uint32_t k = 1;
            float d = spacing * (float)k - carried;
            for (;;) {
                const float u = d / seg, u2 = u * u, u3 = u * u2;
                const float w0 = u2 + u2 - u3 - u, w1 = u3 * 3.0f + u2 * -5.0f + TWO;
                const float w2 = u + (u3 * -3.0f + u2 * 4.0f), w3 = u3 - u2;
                Entry& o = t[out + k - 1];
                Vec ahead;
                for (int lane = 0; lane < 3; ++lane) {
                    o.position[lane] = (((a.position[lane] * w1 + w0 * p0.position[lane]) + w2 * b.position[lane]) +
                                        w3 * p3.position[lane]) * HALF;
                    ahead[lane] = (((at[lane] * w1 + w0 * p0t[lane]) + w2 * bt[lane]) + w3 * p3t[lane]) * HALF;
                }
                o.direction = normal({ahead[0] - o.position[0], ahead[1] - o.position[1], ahead[2] - o.position[2]});
                if (out + k >= n || !(seg >= spacing * (float)(k + 1) - carried)) break;
                d = spacing * (float)++k - carried;
            }
            carried = seg - d;
            out += k;
        }
        std::copy(t.begin(), t.begin() + out, e.begin());
        const uint32_t m = n + 1 < cap ? n + 1 : cap;
        for (uint32_t at = out; at < m; ++at) e[at] = e[cap - 1];
    }
};

struct MaterialTrail : Trail {
    MaterialTrail(const Values& values, const Values& extras, size_t count) : Trail(values, extras, count) {
        if (axis < 0 || axis > 5) throw Fault{"a material polygon trail whose axis is outside 0-5 leaves the game's "
                                              "direction unset"};
        keep_assigned = false;
    }
    Entry head(const Record& record) const override {
        const Mat t = record.coordinated();
        const int64_t row = axis % 3;
        Vec dir{t[4 * row], t[4 * row + 1], t[4 * row + 2]};
        if (axis >= 3) dir = {-dir[0], -dir[1], -dir[2]};
        return {record.world(), normal(dir)};
    }
};

struct Billboard : Tinted {
    Pair turn, scalar, x, y;
    bool loose;
    float fix = ONE;

    explicit Billboard(const Values& values)
        : Tinted(values), turn(values.span("turn")), scalar(values.span("scalar")), x(values.span("x")),
          y(values.span("y")), loose(values.on("loose")) {}
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        const Values values{held};
        scalar = values.span("scalar");
        x = values.span("x");
        y = values.span("y");
        fix = loose ? ONE : ZERO;
        if (!loose)
            for (int at = 0; at < 3; ++at) {
                const float scaled = context.scale[at] * context.held[at];
                fix = scaled > fix ? scaled : fix;
            }
    }
    void particle(Engine& engine, Record& record, size_t, Context&) override {
        if (!record.alive) return;
        Random random = engine.random(*this, record.spawnNo);
        tint(record, random);
        if (record.start) {
            record.sizeScalar = engine.drawn(random, scalar);
            const float wide = engine.drawn(random, x);
            const float tall = engine.drawn(random, y);
            record.size = {wide, tall, record.size[2]};
            float angle = turn[0];
            if (engine.ranged(turn[1])) angle = angle + spread(random) * turn[1];
            if (record.assignedRotation) angle = angle + record.rotation[0];
            record.rotation[0] = angle;
        }
        const float cloud = engine.cloud_scale(record);
        record.sizeFix = {fix * cloud, fix * cloud};
        record.rotationOrder = 2;
    }
};

struct Billboard2D : Tinted {
    Pair turn, scalar, x, y;
    int64_t target;
    const Transform2D* transform = nullptr;
    Pair fix{};
    float roll = ZERO;

    Billboard2D(const Values& values, const Values& extras)
        : Tinted(values), turn(values.span("turn")), scalar(values.span("scalar")), x(values.span("x")),
          y(values.span("y")), target(extras.integer("transform")) {}
    void link(Engine& engine) override {
        if (target >= 0) transform = dynamic_cast<const Transform2D*>(engine.steps[(size_t)target].get());
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        const Values values{held};
        scalar = values.span("scalar");
        x = values.span("x");
        y = values.span("y");
        if (!transform)
            throw Fault{"a TypeBillboard2D without Transform2D makes the game read a transform instance nothing set"};
        fix = {transform->value[3], transform->value[4]};
        roll = transform->value[2];
    }
    void particle(Engine& engine, Record& record, size_t slot, Context&) override {
        if (!record.alive) return;
        Random random = engine.random(*this, record.spawnNo);
        if (record.start) {
            tint(record, random);
            record.sizeScalar = engine.drawn(random, scalar);
            record.size[0] = engine.drawn(random, x);
            const double tall = y[1];
            record.size[1] = tall > engine.constants.tiny || tall < -engine.constants.tiny ? within(random, y) : y[0];
            const float angle = engine.drawn(random, turn);
            record.rotation[0] = record.assignedRotation ? angle + record.rotation[0] : angle;
            record.rotation[1] = roll;
            record.sizeFix = fix;
            return;
        }
        if (!engine.parent)
            throw Fault{"a living TypeBillboard2D particle without ParentOptions makes the game read its inherit rate "
                        "at address 0"};
        const float rate = static_cast<const Parent*>(engine.parent)->inherited(slot);
        if (!(rate > ZERO)) return;
        record.rotation[1] = (roll - record.rotation[1]) * rate + record.rotation[1];
        record.sizeFix = {(fix[0] - record.sizeFix[0]) * rate + record.sizeFix[0],
                          (fix[1] - record.sizeFix[1]) * rate + record.sizeFix[1]};
    }
};

struct PointCloud : Step {
    bool local;
    PointCloud(const Values& values, const Values& extras) : local(values.on("local") && !extras.on("legacy")) {}
    void link(Engine& engine) override {
        engine.cloud = true;
        engine.cloud_local = local;
    }
};

struct NoDraw : Tinted {
    std::array<Pair, 3> turns, sizes;
    Pair scalar;
    int64_t order;

    explicit NoDraw(const Values& values) : Tinted(values), order(values.integer("order") & 7) { read(values); }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
    }
    void read(const Values& values) {
        const char* const names[] = {"turn_x", "turn_y", "turn_z"};
        for (int at = 0; at < 3; ++at) {
            turns[at] = values.span(names[at]);
            sizes[at] = values.span(AXES[at]);
        }
        scalar = values.span("scalar");
    }
    void posed(Record& record, Random& random) const {
        Vec rotation, size;
        for (int at = 0; at < 3; ++at) {
            const float angle = within(random, turns[at]);
            rotation[at] = record.assignedRotation ? angle + record.rotation[at] : angle;
            size[at] = within(random, sizes[at]);
        }
        record.rotation = rotation;
        record.size = size;
        record.rotationOrder = order;
    }
    void particle(Engine& engine, Record& record, size_t, Context&) override {
        if (!record.alive) return;
        Random random = engine.random(*this, record.spawnNo);
        tint(record, random);
        if (record.start) {
            posed(record, random);
            record.sizeScalar = within(random, scalar);
            record.sizeFix = {ONE, ONE};
        }
    }
};

Vec moved(const Record& r, const Mat& m, float least) {
    Vec v{r.position[0] - r.prevPosition[0], r.position[1] - r.prevPosition[1], r.position[2] - r.prevPosition[2]};
    if (r.usePositionOffset) v = added(v, r.positionOffset);
    if (r.useVelocityWorldCoordinates) v = added(v, unscaled(r.postTransformPositionOffset, m, least));
    return v;
}

Vec upright(int64_t type, const Vec& n, float parallel) {
    Vec a{};
    a[(uint32_t)type > 2 ? 1 : type] = ONE;
    if (!(parallel > std::fabs(n[2] * a[2] + (a[0] * n[0] + a[1] * n[1])))) {
        a = {};
        a[((uint32_t)type + 1) % 3] = ONE;
    }
    const float cz = a[0] * n[1] - n[0] * a[1], cy = a[2] * n[0] - n[2] * a[0], cx = a[1] * n[2] - n[1] * a[2];
    const float k = ONE / std::sqrt(cz * cz + (cx * cx + cy * cy));
    return {cx * k, cy * k, cz * k};
}

Vec crossed(const Vec& n, const Vec& r, float epsilon) {
    const float ux = n[1] * r[2] - r[1] * n[2], uy = n[2] * r[0] - r[2] * n[0], uz = n[0] * r[1] - r[0] * n[1];
    const float size = std::sqrt(uz * uz + (ux * ux + uy * uy));
    const float k = size < epsilon ? ONE : ONE / size;
    return {ux * k, uy * k, uz * k};
}

Quat based(const Vec& n, const Vec& r, const Vec& w) {
    return quaternion({r[0], r[1], r[2], ZERO, w[0], w[1], w[2], ZERO, n[0], n[1], n[2], ZERO, ZERO, ZERO, ZERO, ONE});
}

struct Polygon : Tinted {
    struct State {
        uint32_t flags = 0;
        Vec scale{};
        Quat turn{};
    };
    std::array<Pair, 3> turns;
    Pair scalar, x, y;
    int64_t order, up, orbit_index, path_index;
    bool loose, adds, every, bases, follows, ignoring, aims, once, local_aim, constrains, ignore;
    float opposite, half_turn, parallel, twist;
    Vec scale{};
    const Orbit* orbit = nullptr;
    Path* path = nullptr;
    std::vector<State> states;

    Polygon(const Values& values, const Values& extras, size_t count)
        : Tinted(values), order(values.integer("order")), up(extras.on("bases") ? values.integer("up") : 0),
          orbit_index(extras.integer("orbit")), path_index(extras.integer("path")), loose(values.on("loose")),
          adds(extras.on("adds")),
          every(extras.on("every")), bases(extras.on("bases")), follows(extras.on("local") && !extras.on("legacy")),
          ignoring(extras.on("ignoring")), aims(values.on("aims")), once(values.on("once")),
          local_aim(!bases || values.on("local_aim")), constrains(extras.on("constrains")), ignore(values.on("ignore")),
          opposite(extras.real("opposite")), half_turn(extras.real("half_turn")), parallel(extras.real("parallel")),
          twist(extras.real("twist")), states(count) {
        read(values);
    }
    void link(Engine& engine) override {
        if (path_index >= 0) path = dynamic_cast<Path*>(engine.steps[(size_t)path_index].get());
        if (path_index >= 0 && !path) {
            PyErr_SetString(PyExc_TypeError, "the polygon's path step is not a path model");
            throw Raised{};
        }
        if (orbit_index < 0) return;
        orbit = dynamic_cast<const Orbit*>(engine.steps[(size_t)orbit_index].get());
        if (!orbit) {
            PyErr_SetString(PyExc_TypeError, "the polygon's orbit step is not an orbit model");
            throw Raised{};
        }
    }
    void read(const Values& values) {
        const char* const names[] = {"turn_x", "turn_y", "turn_z"};
        for (int at = 0; at < 3; ++at) turns[at] = values.span(names[at]);
        scalar = values.span("scalar");
        x = values.span("x");
        y = values.span("y");
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
        const Mat& m = context.final;
        for (int row = 0; row < 3; ++row) {
            const float* r = &m[(size_t)row * 4];
            scale[row] = std::sqrt(r[2] * r[2] + (r[0] * r[0] + r[1] * r[1]));
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Random random = engine.random(*this, record.spawnNo);
        tint(record, random);
        State& state = states[slot];
        if (record.start) {
            state = {0, loose ? WHOLE : scale, {ZERO, ZERO, ZERO, ONE}};
            record.sizeScalar = engine.drawn(random, scalar);
            record.size[0] = engine.drawn(random, x);
            record.size[1] = engine.drawn(random, y);
            for (int at = 0; at < 3; ++at) {
                const float angle = engine.drawn(random, turns[at]);
                record.rotation[at] = adds && record.assignedRotation ? angle + record.rotation[at] : angle;
            }
        } else if (follows) {
            state.scale = loose && !ignoring ? WHOLE : scale;
        }
        if (record.start || every) {
            record.sizeFix = {ONE, ONE};
            record.rotationOrder = order & 7;
        }
        if (aims) steer(engine.constants, record, state, slot, context.delta);
    }
    Quat placed(const Engine& engine, const Record& record, size_t slot, bool mirror) const {
        const Vec& a = record.rotation;
        const Vec& o = record.rotationOffset;
        const Vec angles = composed(engine, record.useRotationOffset ? Vec{a[0] + o[0], a[1] + o[1], a[2] + o[2]} : a,
                                    slot);
        Mat m = paired(rotation_matrix(angles, order), spun(states[slot].turn, ZERO, ZERO, ZERO));
        if (!ignore) {
            Mat rows = IDENTITY;
            for (int row = 0; row < 3; ++row) {
                const float* r = &record.transform[(size_t)row * 4];
                const float size = std::sqrt(r[2] * r[2] + (r[0] * r[0] + r[1] * r[1]));
                const float k = size < engine.constants.epsilon ? ONE : ONE / size;
                rows[(size_t)row * 4] = mirror ? -(k * r[0]) : k * r[0];
                rows[(size_t)row * 4 + 1] = k * r[1];
                rows[(size_t)row * 4 + 2] = k * r[2];
            }
            m = paired(m, rows);
        }
        const Quat q = quaternion(m);
        return mirror ? Quat{q[0], -q[1], -q[2], q[3]} : q;
    }
    Vec course(const Constants& constants, const Record& record) const {
        if (local_aim) return moved(record, record.coordinated(), constants.least);
        return less(record.position, record.local(record.prevGlobal, constants.epsilon));
    }
    void steer(const Constants& constants, const Record& record, State& state, size_t slot, float delta) const {
        if (!bases || (!record.start && state.flags & 1)) {
            if (once && !record.start) return;
            const Vec d = course(constants, record);
            state.turn = aimed(constants, state.turn, d, opposite, half_turn, 2);
            const float size = d[2] * d[2] + (d[0] * d[0] + d[1] * d[1]);
            if (path && size > constants.epsilon) {
                const float into = ONE / std::sqrt(size);
                state.turn = path->adjusted(constants, slot, delta, {d[0] * into, d[1] * into, d[2] * into},
                                            state.turn, 2);
            }
            if (constrains)
                state.turn = planed(state.turn, orbit ? orbit->blocks[slot].axis : ORIGIN, 2, constants.least, twist);
            return;
        }
        const Vec d = course(constants, record);
        const float size = d[2] * d[2] + (d[0] * d[0] + d[1] * d[1]);
        if (!(size > constants.epsilon)) return;
        const float into = ONE / std::sqrt(size);
        const Vec n{d[0] * into, d[1] * into, d[2] * into}, r = upright(up, n, parallel);
        const Vec w = crossed(n, r, constants.epsilon);
        state.turn = based(n, r, w);
        if (path) path->before.handle = w;
        state.flags |= 1;
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const State& state = states[slot];
        return {state.flags,         raw(state.scale[0]), raw(state.scale[1]), raw(state.scale[2]),
                raw(state.turn[0]), raw(state.turn[1]),  raw(state.turn[2]),  raw(state.turn[3])};
    }
};

struct Mesh : NoDraw {
    struct State {
        uint32_t flags = 0;
        Quat turn{};
    };
    bool fronts, once, local_aim, constrains;
    int64_t axis, up, orbit_index, path_index;
    float smooth, opposite, half_turn, parallel, twist;
    const Orbit* orbit = nullptr;
    Path* path = nullptr;
    std::vector<State> states;

    Mesh(const Values& values, const Values& extras, size_t count)
        : NoDraw(values), fronts(values.on("fronts")), once(values.on("once")), local_aim(values.on("local_aim")),
          constrains(values.on("constrains")), axis(values.integer("axis")), up(values.integer("up")),
          orbit_index(extras.integer("orbit")), path_index(extras.integer("path")), smooth(values.real("smooth")),
          opposite(extras.real("opposite")), half_turn(extras.real("half_turn")), parallel(extras.real("parallel")),
          twist(extras.real("twist")), states(count) {
        if (fronts && (uint64_t)axis > 2)
            throw Fault{"a frontAxis outside 0 to 2 makes the game build the mesh's start turn from leftover values"};
    }
    void link(Engine& engine) override {
        if (path_index >= 0) path = dynamic_cast<Path*>(engine.steps[(size_t)path_index].get());
        if (path_index >= 0 && !path) {
            PyErr_SetString(PyExc_TypeError, "the mesh's path step is not a path model");
            throw Raised{};
        }
        if (orbit_index < 0) return;
        orbit = dynamic_cast<const Orbit*>(engine.steps[(size_t)orbit_index].get());
        if (!orbit) {
            PyErr_SetString(PyExc_TypeError, "the mesh's orbit step is not an orbit model");
            throw Raised{};
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context&) override {
        if (!record.alive) return;
        State& s = states[slot];
        if (!record.freezeAnimation && record.start) {
            Random random = engine.random(*this, record.spawnNo);
            tint(record, random);
            posed(record, random);
            record.sizeScalar = within(random, scalar);
            s = {0, {ZERO, ZERO, ZERO, ONE}};
        }
        s.flags = (s.flags & ~4u) | (record.start ? 4u : 0u);
    }
    void after(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (fronts && record.alive && !record.freezeAnimation)
            front(engine.constants, record, slot, context.delta, context.mirror);
    }
    void front(const Constants& c, const Record& record, size_t slot, float delta, bool mirror) {
        State& s = states[slot];
        const bool fresh = record.start || !(s.flags & 2);
        if (!fresh && once) return;
        const Vec d = local_aim ? moved(record, record.coordinated(), c.least)
                                : less(record.position, record.local(record.prevGlobal, c.epsilon));
        const float size = d[2] * d[2] + (d[0] * d[0] + d[1] * d[1]);
        if (!(size > c.epsilon)) return;
        const float into = ONE / std::sqrt(size);
        const Vec n{mirror ? -(d[0] * into) : d[0] * into, d[1] * into, d[2] * into};
        if (!fresh) {
            Quat aim = aimed(c, s.turn, n, opposite, half_turn, axis);
            if (path) aim = path->adjusted(c, slot, delta, n, aim, axis);
            const float t = smooth < ZERO ? ZERO : smooth < ONE ? smooth : ONE;
            s.turn = slerp(s.turn, constrains ? planed(aim, orbit ? orbit->blocks[slot].axis : ORIGIN, axis, c.least,
                                                       twist) : aim, t, c.whole);
            return;
        }
        const Vec plain = upright(up, n, parallel), r = orbit ? orbited(c, orbit->blocks[slot], n, s, plain) : plain;
        const float sign = s.flags & 1 ? -ONE : ONE;
        Vec w;
        if (axis == 2) {
            const Vec a{r[0] * sign, r[1] * sign, r[2] * sign};
            w = crossed(n, a, c.epsilon);
            s.turn = based(n, a, w);
        } else {
            const Vec& turned = axis ? r : n;
            const Vec a{turned[0] * sign, turned[1] * sign, turned[2] * sign}, b = axis ? n : r;
            const Vec u = axis ? Vec{b[2] * a[1] - a[2] * b[1], a[2] * b[0] - b[2] * a[0], a[0] * b[1] - b[0] * a[1]}
                               : Vec{b[2] * a[1] - a[2] * b[1], a[2] * b[0] - b[2] * a[0], b[1] * a[0] - b[0] * a[1]};
            const float span = std::sqrt(u[2] * u[2] + (u[0] * u[0] + u[1] * u[1]));
            const float k = c.epsilon > span ? ONE : ONE / span;
            w = {u[0] * k, u[1] * k, u[2] * k};
            s.turn = axis ? quaternion({a[0], a[1], a[2], ZERO, n[0], n[1], n[2], ZERO, w[0], w[1], w[2], ZERO, ZERO,
                                        ZERO, ZERO, ONE})
                          : quaternion({a[0], a[1], a[2], ZERO, w[0], w[1], w[2], ZERO, -r[0], -r[1], -r[2], ZERO, ZERO,
                                        ZERO, ZERO, ONE});
        }
        if (path) path->before.handle = w;
        s.flags |= 2;
    }
    Vec orbited(const Constants& c, const Orbit::Block& b, const Vec& n, State& s, const Vec& r) const {
        if (b.delta[0] == ZERO || b.delta[1] == ZERO || b.delta[2] == ZERO) return r;
        const bool rising = b.axis[1] > ZERO || (b.axis[1] == ZERO && (b.axis[0] > ZERO || b.axis[2] > ZERO));
        s.flags = (s.flags & ~1u) | (uint32_t)((ZERO > b.speed) != rising);
        const float reach = std::sqrt(b.delta[2] * b.delta[2] + (b.delta[0] * b.delta[0] + b.delta[1] * b.delta[1]));
        const Vec& o = b.offset;
        const float span = std::sqrt(o[2] * o[2] + (o[0] * o[0] + o[1] * o[1]));
        const float dk = reach < c.epsilon ? ONE : ONE / reach, ok = span < c.epsilon ? ONE : ONE / span;
        return rotated(swing(c, {b.delta[0] * dk, b.delta[1] * dk, b.delta[2] * dk}, n, opposite, half_turn),
                       {o[0] * ok, o[1] * ok, o[2] * ok});
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const State& s = states[slot];
        return {raw(s.turn[0]), raw(s.turn[1]), raw(s.turn[2]), raw(s.turn[3]), s.flags};
    }
};

struct Launch : Step {
    struct Block {
        Mat matrix = IDENTITY, turn = IDENTITY;
        Vec scale = WHOLE, at = ORIGIN;
    };
    bool position, rotation, scale, deep, inherits;
    const Mesh* mesh = nullptr;
    std::vector<Block> blocks;

    Launch(const Values& values, const Values& extras, size_t count)
        : position(values.on("position")), rotation(values.on("rotation")), scale(values.on("scale")),
          deep(extras.on("deep")), inherits(values.on("inherit") && extras.on("oriented")), blocks(count) {}
    void link(Engine& engine) override {
        engine.launch = this;
        if (inherits) mesh = dynamic_cast<const Mesh*>(engine.type);
        if (inherits && !mesh) {
            PyErr_SetString(PyExc_TypeError, "a PtLife inheriting its mesh's turn needs the mesh model");
            throw Raised{};
        }
    }
    Mat turned(const Engine& engine, const Record& record, size_t slot) const {
        const Vec& a = record.rotation;
        const Vec& o = record.rotationOffset;
        const Mat r = rotation_matrix(composed(engine, {a[0] + o[0], a[1] + o[1], a[2] + o[2]}, slot),
                                      record.rotationOrder);
        return inherits ? paired(r, spun(mesh->states[slot].turn, ZERO, ZERO, ZERO)) : r;
    }
    Mat world(const Engine& engine, const Record& record, const Block& b, size_t slot, bool placed, bool turning,
              bool sizing, bool mirror) const {
        const float depth = deep ? record.size[2] : ONE;
        const Vec s = sizing ? Vec{record.size[0] * record.sizeScalar * record.sizeMultiplier[0],
                                   record.size[1] * record.sizeScalar * record.sizeMultiplier[1],
                                   depth * record.sizeScalar * record.sizeMultiplier[2]}
                             : b.scale;
        const Mat sized{s[0], ZERO, ZERO, ZERO, ZERO, s[1], ZERO, ZERO, ZERO, ZERO, s[2], ZERO, ZERO, ZERO, ZERO, ONE};
        Mat out = paired(paired(paired(IDENTITY, sized), turning ? turned(engine, record, slot) : b.turn),
                         mirror ? Parent::mirrored(record.transform) : record.transform);
        const Vec at = placed ? record.world() : b.at;
        for (int lane = 0; lane < 3; ++lane) out[12 + lane] = at[lane];
        out[15] = ONE;
        return out;
    }
    const Mat& start(const Engine& engine, const Record& record, size_t slot, bool mirror) {
        Block& b = blocks[slot];
        b = {IDENTITY, turned(engine, record, slot), WHOLE, record.world()};
        return b.matrix = world(engine, record, b, slot, false, false, false, mirror);
    }
    const Mat& follow(const Engine& engine, const Record& record, size_t slot, bool mirror) {
        Block& b = blocks[slot];
        if (record.alive) b.matrix = world(engine, record, b, slot, position, rotation, scale, mirror);
        return b.matrix;
    }
};

uint32_t word_of(const Tone& tone) {
    return (uint32_t)tone[0] | (uint32_t)tone[1] << 8 | (uint32_t)tone[2] << 16 | (uint32_t)tone[3] << 24;
}

uint32_t place_color(float spot, const std::array<Tone, 3>& table, uint32_t first, uint32_t second) {
    const float near = (float)first;
    if (spot == ZERO) return word_of(table[0]);
    float rate = ZERO;
    int low = 0;
    if (near >= spot) {
        if (first) rate = spot / near;
    } else {
        if ((float)second < spot) return word_of(table[2]);
        if (second != first) rate = (spot - near) / (float)(second - first);
        low = 1;
    }
    Tone out;
    for (int lane = 0; lane < 4; ++lane) {
        const float a = (float)table[low][lane], b = (float)table[low + 1][lane];
        out[lane] = (uint8_t)((int64_t)(rate * (b - a) + a) & 0xff);
    }
    return word_of(out);
}

float place_scale(uint32_t at, const std::array<float, 3>& table, uint32_t first, uint32_t second) {
    if (!at) return table[0];
    if (at <= first) return (table[1] - table[0]) * ((float)at / (float)first) + table[0];
    if (at > second) return table[2];
    return (table[2] - table[1]) * ((float)(at - first) / (float)(second - first)) + table[1];
}

uint32_t place_index(uint32_t last, float ratio) { return (uint32_t)(int64_t)((float)last * ratio); }

Vec heading(Random& random, const std::array<Pair, 3>& axes, float least) {
    const float x = within(random, axes[0]), y = within(random, axes[1]);
    const float z = within(random, axes[2]);
    const float reach = std::sqrt(z * z + (x * x + y * y));
    const float k = reach < least ? ONE : ONE / reach;
    return {x * k, y * k, z * k};
}

Vec placed_point(const Mat& m, const Record& record, const Vec& v) {
    if (!record.useVelocityWorldCoordinates) return point(m, v[0], v[1], v[2]);
    const Vec size = scale_part(m);
    Vec out;
    for (int j = 0; j < 3; ++j) {
        const float x = v[0] * (size[0] * (j == 0 ? ONE : ZERO)), y = v[1] * (size[1] * (j == 1 ? ONE : ZERO));
        out[j] = m[12 + j] + (v[2] * (size[2] * (j == 2 ? ONE : ZERO)) + (x + y));
    }
    return out;
}

struct Mapping {
    bool uv, local;
    int64_t base;
    float repeat;

    std::pair<float, float> operator()(float length, float scalar, float moved, float last) const {
        float stretched = ZERO < length ? ONE / length : ZERO, shift = ZERO;
        if (uv) {
            const float per = local ? ONE / scalar : ONE;
            stretched = per;
            shift = (base & 5) == 1 ? -length : ZERO;
            shift = shift + (base == 2 ? moved : ZERO);
            shift = (shift - (base == 3 ? moved : ZERO)) * per;
        }
        if (repeat != ZERO) {
            stretched = repeat * stretched;
            shift = repeat * shift;
        }
        shift = shift + (uv && (base & 6) == 2 ? last : ZERO);
        return {stretched, shift - std::floor(shift)};
    }
};

uint32_t color_at(float rate, const std::array<Tone, 3>& table, float first, float second) {
    if (rate == ZERO) return word_of(table[0]);
    int low = 0;
    float t;
    if (first >= rate) {
        t = first == ZERO ? ZERO : rate / first;
    } else if (second >= rate) {
        const float span = second - first;
        t = span == ZERO ? ZERO : (rate - first) / span;
        low = 1;
    } else {
        return word_of(table[2]);
    }
    Tone out;
    for (int lane = 0; lane < 4; ++lane) {
        const float a = (float)table[low][lane], b = (float)table[low + 1][lane];
        out[lane] = (uint8_t)((int64_t)(a + t * (b - a)) & 0xff);
    }
    return word_of(out);
}

struct Ribbon : Tinted {
    struct Joint {
        Vec position{}, local{}, tangent{}, direction{};
        float u = ZERO, scale = ZERO;
        uint32_t color = 0;
    };
    struct Slot {
        uint32_t attribute = 0, count = 0, flags = 0;
        float basing = ZERO, length = ZERO, release = ZERO, inverse = ZERO, ghost = ZERO;
        Vec offset{}, spawned{}, direction{};
        bool oriented = false;
        std::vector<Joint> joints;
    };
    Pair scalar{}, width{}, length{}, basing, releases, ghost, color_ratios, scale_ratios;
    std::array<Pair, 3> directions;
    std::array<Tone, 3> colors{};
    std::array<float, 3> scales;
    uint32_t count;
    int64_t order, placed, scaled, base;
    float repeat, scale = ONE;
    bool front, loose, fixed, uv, uv_local, orient, once, local, fix_end, to_world;
    std::vector<Slot> slots;

    Ribbon(const Values& values, size_t total)
        : Tinted(values), basing(values.span("basing")), releases(values.span("release")),
          ghost(values.span("ghost")), color_ratios{values.real("color_ratio_1"), values.real("color_ratio_2")},
          scale_ratios{values.real("scale_ratio_1"), values.real("scale_ratio_2")},
          directions{values.span("dir_x"), values.span("dir_y"), values.span("dir_z")},
          scales{values.real("scale_head"), values.real("scale_1"), values.real("scale_2")},
          count((uint32_t)values.integer("count")), order(values.integer("order") & 7),
          placed(values.integer("placed")), scaled(values.integer("scaled")), base(values.integer("uv_base")),
          repeat(values.on("repeated") ? values.real("repeat") : ZERO), front(values.on("front")),
          loose(values.on("loose")), fixed(values.on("fixed")), uv(values.on("length_uv")),
          uv_local(values.on("uv_local")), orient(values.on("orient")), once(values.on("orient_once")),
          local(values.on("local")), fix_end(values.on("fix_end")), to_world(values.on("to_world")), slots(total) {
        if (!count) throw Fault{"a ribbon without control points makes the game write before its buffer"};
        read(values);
        for (Slot& slot : slots) slot.joints.resize(count);
    }
    void read(const Values& values) {
        scalar = values.span("scalar");
        width = values.span("width");
        length = values.span("length");
        const char* const names[] = {"color_head", "color_1", "color_2"};
        for (int at = 0; at < 3; ++at) colors[at] = values.tone(names[at]);
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
        scale = loose ? ONE : row_scale(context.final);
    }
    void lay(Slot& s) const {
        const uint32_t last = count - 1;
        const float whole = (float)last, tiles = repeat == ZERO ? ONE : repeat;
        for (uint32_t at = 0; at < count; ++at) s.joints[at].u = tiles * ((float)(last - at) / whole);
        const uint32_t c1 = place_index(last, color_ratios[0]), c2 = place_index(last, color_ratios[1]);
        const uint32_t s1 = place_index(last, scale_ratios[0]), s2 = place_index(last, scale_ratios[1]);
        for (uint32_t at = 0; at < count; ++at) {
            s.joints[last - at].color = placed ? place_color((float)at, colors, c1, c2) : 0xffffffffu;
            s.joints[last - at].scale = scaled ? place_scale(at, scales, s1, s2) : ONE;
        }
    }
    void place(const Record& record, Slot& s, const Vec& at, const Vec& dir) const {
        Joint &first = s.joints.front(), &last = s.joints[count - 1];
        first.direction = last.direction = dir;
        s.length = record.size[1] * record.sizeScalar;
        if (record.useSizeMultiplier) s.length = s.length * record.sizeMultiplier[1];
        const float near = s.length * (ONE - basing[1]), far = (ZERO + basing[1]) * s.length;
        for (int lane = 0; lane < 3; ++lane) {
            first.local[lane] = at[lane] - dir[lane] * near;
            last.local[lane] = at[lane] + dir[lane] * far;
        }
    }
    void begin(const Engine& engine, Record& record, Slot& s, Random& random) const {
        s.attribute = front;
        s.count = 0;
        record.size[0] = within(random, width);
        record.size[1] = ONE;
        record.sizeScalar = within(random, scalar);
        record.sizeFix = {scale, scale};
        engine.clouded(record, scale, loose);
        record.size[1] = within(random, length);
        s.length = record.size[1] * record.sizeScalar * record.sizeFix[1];
        lay(s);
        s.flags &= ~2u;
        s.release = within(random, releases);
        s.count = count;
        record.rotationOrder = order;
        Vec dir = orient ? ORIGIN : heading(random, directions, engine.constants.epsilon);
        if (record.assignedRotation) {
            const Mat r = rotation_matrix(record.rotation, record.rotationOrder);
            dir = {(dir[0] * r[0] + dir[1] * r[4]) + dir[2] * r[8], (dir[0] * r[1] + dir[1] * r[5]) + dir[2] * r[9],
                   (dir[0] * r[2] + dir[1] * r[6]) + dir[2] * r[10]};
        }
        s.direction = dir;
        s.spawned = record.usePositionOffset ? added(record.position, record.positionOffset) : record.position;
        place(record, s, s.spawned, dir);
        s.attribute |= 2;
        s.basing = basing[0];
        s.offset = ORIGIN;
    }
    void release(const Engine& engine, const Context& context, Record& record, Slot& s, const Mat& m) const {
        Joint &first = s.joints.front(), &last = s.joints[count - 1];
        first.local = s.spawned;
        if (!to_world) {
            const Mat inv = inverse(m, engine.constants.epsilon);
            const Mat& f = context.final;
            for (int lane = 0; lane < 3; ++lane)
                first.local[lane] = s.spawned[lane] + ((f[12] * inv[lane] + f[13] * inv[4 + lane])
                                                       + (f[14] * inv[8 + lane] + f[15] * inv[12 + lane]));
        }
        const Vec d{last.local[0] - first.local[0], last.local[1] - first.local[1], last.local[2] - first.local[2]};
        const float reach = std::sqrt(d[2] * d[2] + (d[0] * d[0] + d[1] * d[1]));
        const float k = reach < engine.constants.epsilon ? ONE : ONE / reach;
        last.direction = {d[0] * k, d[1] * k, d[2] * k};
        first.direction = last.direction;
        const float span = reach * scale;
        if (!(span >= s.release) || (releases[0] == ZERO && releases[1] == ZERO)) return;
        if (releases[1] != ZERO) {
            s.flags |= 2;
            const float near = span * (ONE - basing[1]);
            s.direction = first.direction;
            for (int lane = 0; lane < 3; ++lane) record.position[lane] = near * s.direction[lane] + first.local[lane];
            const float size = span / (record.sizeScalar * record.sizeFix[1]);
            const float multiplier = record.sizeMultiplier[1];
            record.size[1] = !record.useSizeMultiplier ? size : ZERO < multiplier ? size / multiplier : ZERO;
        }
        record.terminateKeepHold = true;
    }
    void follow(const Engine& engine, const Context& context, Record& record, Slot& s, const Mat& m) const {
        const Vec at = record.usePositionOffset ? added(record.position, record.positionOffset) : record.position;
        if (record.start) s.oriented = false;
        if (orient && !(once && s.oriented)) {
            Vec v;
            if (!local && !record.start) {
                const Vec now = record.world();
                const Vec& was = record.prevGlobal;
                v = unscaled({now[0] - was[0], now[1] - was[1], now[2] - was[2]}, m, engine.constants.least);
            } else {
                v = moved(record, m, engine.constants.least);
            }
            const float size = v[2] * v[2] + (v[0] * v[0] + v[1] * v[1]);
            if (size > engine.constants.small) {
                const float reach = std::sqrt(size), k = reach < engine.constants.epsilon ? ONE : ONE / reach;
                s.direction = {v[0] * k, v[1] * k, v[2] * k};
                s.oriented = true;
            }
        }
        place(record, s, at, s.direction);
        if (fix_end && !(s.flags & 2)) release(engine, context, record, s, m);
    }
    Rows rows_of(const Engine& engine, const Mat& m) const {
        if (!loose && !fixed) return {Vec{m[0], m[1], m[2]}, Vec{m[4], m[5], m[6]}, Vec{m[8], m[9], m[10]}};
        if (!loose) {
            const float x = std::sqrt((m[2] * m[2] + (m[0] * m[0] + m[1] * m[1])) + m[3] * m[3]);
            const float y = std::sqrt(m[7] * m[7] + (m[6] * m[6] + (m[4] * m[4] + m[5] * m[5])));
            const float z = std::sqrt(m[11] * m[11] + (m[10] * m[10] + (m[8] * m[8] + m[9] * m[9])));
            return {Vec{engine.context.mirror ? -x : x, ZERO, ZERO}, Vec{ZERO, y, ZERO}, Vec{ZERO, ZERO, z}};
        }
        if (fixed)
            return {Vec{engine.context.mirror ? -ONE : ONE, ZERO, ZERO}, Vec{ZERO, ONE, ZERO}, Vec{ZERO, ZERO, ONE}};
        Rows out;
        for (int row = 0; row < 3; ++row) {
            const float* r = &m[row * 4];
            const float reach = std::sqrt(r[2] * r[2] + (r[0] * r[0] + r[1] * r[1]));
            const float k = reach < engine.constants.epsilon ? ONE : ONE / reach;
            out[row] = {r[0] * k, r[1] * k, r[2] * k};
        }
        return out;
    }
    void raster(const Engine& engine, const Mat& m, Slot& s) const {
        if (s.count >= 3) {
            const uint32_t last = s.count - 1;
            const Vec a = s.joints[0].local, b = s.joints[last].local;
            const float dz = b[2] - a[2], dx = b[0] - a[0], dy = b[1] - a[1];
            const float reach = std::sqrt(dz * dz + (dx * dx + dy * dy));
            const float k = reach < engine.constants.epsilon ? ONE : ONE / reach, whole = (float)last;
            for (uint32_t at = 1; at < last; ++at) {
                const float rate = (float)at / whole;
                s.joints[at].local = {dx * rate + a[0], dy * rate + a[1], dz * rate + a[2]};
                s.joints[at].direction = {dx * k, dy * k, dz * k};
            }
        }
        if (!s.count) return;
        const Rows rows = rows_of(engine, m);
        const Joint& f = s.joints[0];
        const float back = ONE - basing[1];
        Vec t;
        for (int lane = 0; lane < 3; ++lane) t[lane] = back * f.direction[lane] * s.length;
        Vec base;
        for (int j = 0; j < 3; ++j) {
            const float origin = m[12 + j] + (m[8 + j] * (t[2] + f.local[2])
                                             + (m[4 + j] * (t[1] + f.local[1]) + m[j] * (t[0] + f.local[0])));
            base[j] = origin - (rows[2][j] * t[2] + (rows[0][j] * t[0] + rows[1][j] * t[1]));
        }
        for (uint32_t at = 0; at < s.count; ++at) {
            Joint& joint = s.joints[at];
            const Vec d{joint.local[0] - f.local[0], joint.local[1] - f.local[1], joint.local[2] - f.local[2]};
            const Vec& h = joint.direction;
            for (int j = 0; j < 3; ++j) {
                joint.position[j] = base[j] + (rows[2][j] * d[2] + (rows[1][j] * d[1] + rows[0][j] * d[0]));
                joint.tangent[j] = rows[2][j] * h[2] + (rows[1][j] * h[1] + rows[0][j] * h[0]);
            }
        }
    }
    void measure(const Record& record, Slot& s) const {
        const uint32_t last = count - 1;
        const Vec &a = s.joints[0].position, &b = s.joints[last].position;
        const float dz = b[2] - a[2], dy = b[1] - a[1], dx = b[0] - a[0];
        const float reach = std::sqrt(dz * dz + (dx * dx + dy * dy));
        const float inverse = ONE / (record.sizeScalar * record.sizeFix[1]), unit = uv_local ? inverse : ONE;
        float stretch = unit, shift = (((base & 5) == 1 ? -reach : ZERO) + ZERO - ZERO) * unit;
        if (repeat != ZERO) {
            stretch = repeat * stretch;
            shift = repeat * shift;
        }
        shift = shift + ZERO;
        shift = shift - std::floor(shift);
        const float whole = (float)last;
        for (uint32_t at = 0; at < count; ++at)
            s.joints[at].u = reach * stretch * ((float)(last - at) / whole) + shift;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Slot& s = slots[slot];
        Random random = engine.random(*this, record.spawnNo);
        const Mat m = record.coordinated();
        if (placed)
            record.color = {255, 255, 255, 255};
        else
            tint(record, random);
        if (record.start) begin(engine, record, s, random);
        engine.clouded(record, scale, loose);
        follow(engine, context, record, s, m);
        raster(engine, m, s);
        if (uv) measure(record, s);
        if (record.start) s.ghost = ((ghost[0] + ghost[1]) - ghost[0]) * real(random) + ghost[0];
        const float wide = record.size[0] * record.sizeScalar * record.sizeFix[0], least = engine.constants.small;
        const float stretched = s.ghost < least ? engine.constants.large : ONE / s.ghost;
        s.inverse = s.length / (least > wide ? least : wide) * stretched;
    }
};

struct Lightweight : Tinted {
    struct Joint {
        Vec position{}, direction{};
        float length = ZERO, along = ZERO, scale = ZERO;
        uint32_t color = 0;
    };
    struct Slot {
        uint32_t attribute = 0, count = 0;
        std::vector<Joint> joints;
    };
    Pair scalar{}, width{};
    float scale = ONE;
    uint32_t cap;
    std::vector<Slot> slots;

    Lightweight(const Values& values, size_t count)
        : Tinted(values), cap((uint32_t)values.integer("count")), slots(count) {
        if (!cap) throw Fault{"a lightweight ribbon without divisions makes the game write past its joints"};
        read(values);
        for (Slot& s : slots) s.joints.resize(cap);
    }
    void read(const Values& values) {
        scalar = values.span("scalar");
        width = values.span("width");
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
        scale = row_scale(context.final);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context&) override {
        if (!record.alive) return;
        Random random = engine.random(*this, record.spawnNo);
        tint(record, random);
        Slot& s = slots[slot];
        std::vector<Joint>& j = s.joints;
        const Vec at = record.world();
        if (record.start) {
            record.size[0] = within(random, width);
            record.size[1] = ONE;
            record.sizeScalar = within(random, scalar);
            const float by = engine.cloud_scale(record);
            record.sizeFix = {by * scale, by * scale};
            s.count = 1;
            s.attribute = 2;
            for (Joint& joint : j) {
                joint.position = at;
                joint.color = 0xffffffffu;
                joint.scale = ONE;
            }
            return;
        }
        if (engine.cloud) {
            const float by = engine.cloud_scale(record);
            record.sizeFix = {by * scale, by * scale};
        }
        const float dx = at[0] - j[0].position[0], dy = at[1] - j[0].position[1], dz = at[2] - j[0].position[2];
        const float reach = std::sqrt(dz * dz + (dx * dx + dy * dy));
        j[0].length = reach;
        const uint32_t last = (cap < s.count + 1 ? cap : s.count + 1) - 1;
        float along = ZERO;
        for (uint32_t k = last; k-- > 0;) {
            j[k + 1].position = j[k].position;
            j[k + 1].direction = j[k].direction;
            j[k + 1].length = j[k].length;
            along = along + j[k].length;
            j[k].along = along;
        }
        j[0].position = at;
        const float inverse = reach < engine.constants.epsilon ? ONE : ONE / reach;
        j[0].direction = {dx * inverse, dy * inverse, dz * inverse};
        if (cap > s.count) j[s.count].direction = j[s.count - 1].direction;
        s.count = last + 1;
        if (last >= 2) {
            const float rate = ZERO < along ? ONE / along : ZERO;
            for (uint32_t k = 1; k < last; ++k) j[k].along = ONE - rate * j[k].along;
        }
        j[0].along = ZERO;
        j[last].along = ONE;
    }
};

float apart(const Vec& a, const Vec& b) {
    const float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return z * z + (x * x + y * y);
}

Vec catmull(float t, const Vec& q0, const Vec& q1, const Vec& q2, const Vec& q3) {
    const float t2 = t * t, t3 = t * t2;
    const float b1 = (t3 * 3.0f + t2 * -5.0f) + 2.0f, b2 = t + (t2 * 4.0f + t3 * -3.0f);
    const float b0 = ((t2 + t2) - t3) - t, b3 = t3 - t2;
    Vec out;
    for (int j = 0; j < 3; ++j) out[j] = (b3 * q3[j] + (q2[j] * b2 + (b0 * q0[j] + q1[j] * b1))) * HALF;
    return out;
}

Vec mirrored(const Vec& from, const Vec& away, const Vec& base_at, const Vec& normal) {
    const Vec v{from[0] - away[0], from[1] - away[1], from[2] - away[2]};
    const float dot = v[2] * normal[2] + (v[0] * normal[0] + v[1] * normal[1]), two = dot + dot;
    return {base_at[0] - (v[0] - normal[0] * two), base_at[1] - (v[1] - normal[1] * two),
            base_at[2] - (v[2] - normal[2] * two)};
}

struct Follow : Tinted {
    using Joint = Ribbon::Joint;
    struct Slot {
        uint32_t attribute = 0, active = 0, count = 0, counter = 0, splines = 0;
        float reach = ZERO, inverse = ZERO, ghost = ZERO;
        const Vec* shift = nullptr;
        std::vector<Joint> joints;
    };
    Pair scalar{}, width{}, reach, ghost, color_ratios, scale_ratios;
    std::array<Tone, 3> colors{};
    std::array<float, 3> scales;
    uint32_t count, division, interval, render, controls;
    int64_t placed, scaled;
    float floor, straight, scale = ONE, unit = ONE;
    bool front, loose, stretch, local, uv_raw, replace;
    Mapping mapped;
    std::vector<Vec> points;
    std::vector<Slot> slots;

    Follow(const Values& values, const Values& extras, size_t total)
        : Tinted(values), reach(values.span("reach")), ghost(values.span("ghost")),
          color_ratios{values.real("color_ratio_1"), values.real("color_ratio_2")},
          scale_ratios{values.real("scale_ratio_1"), values.real("scale_ratio_2")},
          scales{values.real("scale_head"), values.real("scale_1"), values.real("scale_2")},
          count((uint32_t)values.integer("count")), division((uint32_t)values.integer("division")),
          interval((uint32_t)values.integer("interval")), render((count - 1) * division + count),
          controls(division ? render : 0), placed(values.integer("placed")), scaled(values.integer("scaled")),
          floor(extras.real("floor")), straight(extras.real("straight")), front(values.on("front")),
          loose(values.on("loose")), stretch(values.on("stretch")), local(values.on("local")),
          uv_raw(values.on("uv_raw")), replace(values.on("replace")),
          mapped{values.on("length_uv"), values.on("uv_local"), values.integer("uv_base"),
                 values.on("repeated") ? values.real("repeat") : ZERO},
          points(count), slots(total) {
        if (values.integer("count") < 2)
            throw Fault{"a follow ribbon of fewer than two joints makes the game read past its joints"};
        read(values);
        for (Slot& slot : slots) slot.joints.resize((size_t)controls + count);
    }
    void read(const Values& values) {
        scalar = values.span("scalar");
        width = values.span("width");
        const char* const names[] = {"color_head", "color_1", "color_2"};
        for (int at = 0; at < 3; ++at) colors[at] = values.tone(names[at]);
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
        const float most = row_scale(context.final);
        scale = loose ? ONE : most;
        unit = local && loose ? ONE / most : ONE;
    }
    Joint& control(Slot& s, uint32_t at) const { return s.joints[(size_t)controls + at]; }
    Vec& lane(Joint& joint) const { return local ? joint.local : joint.position; }
    static Vec at(const Record& record) {
        return record.usePositionOffset ? added(record.position, record.positionOffset) : record.position;
    }
    void begin(const Mat& m, Record& record, Slot& s, Random& random) {
        s.attribute = front;
        s.active = 0;
        record.size[0] = within(random, width);
        record.size[1] = ONE;
        record.sizeScalar = within(random, scalar);
        record.sizeFix = {scale, scale};
        const float drawn = within(random, reach);
        s.reach = drawn > floor ? drawn : floor;
        s.count = s.counter = s.splines = 0;
        s.attribute |= 2;
        const Vec start = at(record), spot = point(m, start[0], start[1], start[2]);
        for (uint32_t i = 0; i < count; ++i) {
            if (local)
                control(s, i).local = start;
            else
                control(s, i).position = spot;
        }
        const uint32_t c1 = place_index(render, color_ratios[0]), c2 = place_index(render, color_ratios[1]);
        const uint32_t s1 = place_index(render, scale_ratios[0]), s2 = place_index(render, scale_ratios[1]);
        for (uint32_t i = 0; i < render; ++i) {
            s.joints[i].color = placed ? place_color((float)i, colors, c1, c2) : 0xffffffffu;
            s.joints[i].scale = scaled ? place_scale(i, scales, s1, s2) : ONE;
        }
        s.count = 1;
        Joint &first = control(s, 0), &last = control(s, count - 1);
        last.position = first.position;
        last.local = first.local;
    }
    void shift(Slot& s, const Vec& head) {
        const bool due = s.counter >= interval;
        const uint32_t n = count < s.count + due ? count : s.count + due;
        if (due && n >= 2)
            for (uint32_t i = n - 1; i-- > 0;) lane(control(s, i + 1)) = lane(control(s, i));
        lane(control(s, 0)) = head;
        s.count = n;
        s.splines = (division + 1) * (n - 1);
    }
    void resample(const Engine& engine, Slot& s, const Vec& head) {
        if (engine.constants.epsilon >= apart(lane(control(s, 0)), head)) return;
        const uint32_t n = s.count + 1 >= count ? count : s.count + 1;
        s.count = n;
        points[0] = head;
        uint32_t k = 1;
        const float spacing = s.reach * unit / (float)(n - 1);
        float carry = ZERO;
        for (uint32_t i = 0; n >= 2 && i < n && k < n; ++i) {
            const Vec a = i ? lane(control(s, i - 1)) : head, b = lane(control(s, i));
            const float seg = std::sqrt(apart(a, b));
            if (spacing - carry > seg || floor > std::fabs(seg)) {
                carry = carry + seg;
                continue;
            }
            const float back = -carry;
            const Vec d{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
            const uint32_t limit = k + 1 > n ? k + 1 : n;
            float t;
            for (uint32_t j = 1;; ++j) {
                t = (float)j * spacing + back;
                const float rate = t / seg;
                points[k] = {d[0] * rate + a[0], d[1] * rate + a[1], d[2] * rate + a[2]};
                if (k + 1 >= n) {
                    k = limit;
                    break;
                }
                ++k;
                if (!(seg >= (float)(j + 1) * spacing + back)) break;
            }
            carry = seg - t;
        }
        for (uint32_t i = 0; i < k; ++i) lane(control(s, i)) = points[i];
        const uint32_t fill = n + 1 >= count ? count : n + 1;
        for (uint32_t i = k; i < fill; ++i) lane(control(s, i)) = lane(control(s, count - 1));
        s.splines = (k - 1) * division + k;
    }
    void subdivide(const Engine& engine, Slot& s, uint32_t n) {
        const uint32_t last = n - 1, steps = division + 1;
        s.joints[(size_t)(steps * last)].position = control(s, last).position;
        if ((int32_t)last <= 0) return;
        const float whole = (float)(int32_t)steps, epsilon = engine.constants.epsilon;
        const int32_t inner = (int32_t)steps >= 2 ? (int32_t)steps : 1;
        for (uint32_t i = 0, first = 0; i < last; ++i, first += steps) {
            const Vec q1 = control(s, i).position, q2 = control(s, i + 1).position;
            Vec q0 = control(s, i ? i - 1 : 0).position, q3 = control(s, i + 2 < last ? i + 2 : last).position;
            const float d01 = apart(q1, q0), d23 = apart(q3, q2), most = d23 > d01 ? d23 : d01;
            bool line = epsilon >= most;
            if (!line) {
                const float d12 = apart(q1, q2);
                line = most * straight >= d12;
                const float reach = std::sqrt(d12), k = reach < epsilon ? ONE : ONE / reach;
                const Vec d{q1[0] - q2[0], q1[1] - q2[1], q1[2] - q2[2]};
                if (!line && epsilon >= d01) q0 = mirrored(q1, q3, q2, {k * -d[0], k * -d[1], k * -d[2]});
                if (!line && epsilon >= d23) q3 = mirrored(q2, q0, q1, {d[0] * k, d[1] * k, d[2] * k});
            }
            if (division > 0x7ffffffeu) continue;
            for (int32_t j = 0; j < inner; ++j) {
                const float t = (float)j / whole;
                Vec& out = s.joints[(size_t)(first + (uint32_t)j)].position;
                if (line)
                    out = {t * (q2[0] - q1[0]) + q1[0], t * (q2[1] - q1[1]) + q1[1], t * (q2[2] - q1[2]) + q1[2]};
                else
                    out = catmull(t, q0, q1, q2, q3);
            }
        }
    }
    float measure(const Engine& engine, Slot& s, uint32_t total) const {
        Joint* const j = s.joints.data();
        const float epsilon = engine.constants.epsilon;
        j[0].tangent = ORIGIN;
        float sum = ZERO;
        for (uint32_t i = 1; i < total; ++i) {
            const Vec &p = j[i - 1].position, &q = j[i].position;
            const Vec &e = s.shift ? s.shift[i - 1] : ORIGIN, &f = s.shift ? s.shift[i] : ORIGIN;
            const Vec a{e[0] + p[0], e[1] + p[1], e[2] + p[2]}, b{f[0] + q[0], f[1] + q[1], f[2] + q[2]};
            const Vec d{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
            const float reach = std::sqrt(apart(a, b));
            if (epsilon >= reach * reach) {
                j[i].tangent = j[i - 1].tangent;
            } else {
                const float k = ONE / reach;
                j[i].tangent = {d[0] * k, d[1] * k, d[2] * k};
            }
            sum = sum + reach;
            j[i].u = sum;
        }
        const Vec t = j[1].tangent;
        const float size = std::sqrt(apart(t, ORIGIN)), k = size < epsilon ? ONE : ONE / size;
        j[0].tangent = {t[0] * k, t[1] * k, t[2] * k};
        if (!uv_raw) return sum;
        sum = ZERO;
        for (uint32_t i = 1; i < render; ++i) {
            sum = sum + std::sqrt(apart(j[i - 1].position, j[i].position));
            j[i].u = sum;
        }
        return sum;
    }
    void recolor(Slot& s, uint32_t n, float length) const {
        if (stretch) {
            const uint32_t limit = s.splines + division + 1;
            n = limit < n ? limit : n;
        }
        const float whole = (float)(n == 1 ? 1u : n - 1);
        float sum = ZERO;
        for (uint32_t i = 0; i < n; ++i) {
            if (!stretch) {
                s.joints[i].color = color_at((float)i / whole, colors, color_ratios[0], color_ratios[1]);
                continue;
            }
            s.joints[i].color = color_at(sum / length, colors, color_ratios[0], color_ratios[1]);
            sum = sum + std::sqrt(apart(s.joints[i].position, s.joints[n - 1 < i + 1 ? n - 1 : i + 1].position));
        }
    }
    void spline(const Engine& engine, const Record& record, Slot& s, const Vec& tail, float last) {
        const uint32_t n = s.count;
        s.active = division * (n - 1) + n;
        const uint32_t total = s.active;
        if (division) subdivide(engine, s, n);
        const float length = measure(engine, s, total);
        s.joints[0].u = ZERO;
        const float moved = std::sqrt(apart(s.joints[s.active - 1].position, tail));
        const auto [stretched, shift] = mapped(length, record.sizeScalar * unit * record.sizeFix[1], moved, last);
        for (uint32_t i = 0; i < total; ++i) s.joints[i].u = s.joints[i].u * stretched + shift;
        if (placed && replace) {
            const uint32_t limit = s.splines + division + 1;
            recolor(s, stretch ? total : limit < total ? limit : total, length);
        }
    }
    void advance(const Engine& engine, const Context& context, const Mat& m, const Record& record, Slot& s) {
        s.counter += (uint32_t)context.frames;
        const bool reads = mapped.uv && (mapped.base & 6) == 2;
        const float last = reads && s.active ? s.joints[s.active - 1].u : ZERO;
        const Vec tail = reads ? control(s, s.count ? s.count - 1 : 0).position : ORIGIN;
        const Vec head = local ? at(record) : placed_point(m, record, at(record));
        if (stretch)
            resample(engine, s, head);
        else
            shift(s, head);
        if (local)
            for (uint32_t i = 0; i < s.count; ++i)
                control(s, i).position = placed_point(m, record, control(s, i).local);
        spline(engine, record, s, tail, last);
        s.counter = interval ? s.counter % interval : 0;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Slot& s = slots[slot];
        Random random = engine.random(*this, record.spawnNo);
        const Mat m = record.coordinated();
        if (placed)
            record.color = {255, 255, 255, 255};
        else
            tint(record, random);
        if (record.start) {
            begin(m, record, s, random);
            engine.clouded(record, scale, loose);
        } else {
            engine.clouded(record, scale, loose);
            advance(engine, context, m, record, s);
        }
        if (record.start) s.ghost = ((ghost[0] + ghost[1]) - ghost[0]) * real(random) + ghost[0];
        const float wide = record.size[0] * record.sizeScalar * record.sizeFix[0], least = engine.constants.small;
        const float stretched = s.ghost < least ? engine.constants.large : ONE / s.ghost;
        s.inverse = s.reach * unit / (least > wide ? least : wide) * stretched;
    }
};

struct Grouped : Tinted {
    struct Joint {
        Vec position{}, tangent{};
        float u = ZERO, scale = ZERO;
        uint32_t color = 0, normal = 0;
    };
    struct Segment {
        float time = ZERO, alpha = ZERO, length = ZERO;
    };
    struct Slot {
        uint32_t attribute = 0, count = 0, active = 0, stamp = 0;
        std::vector<Joint> joints;
    };
    Pair scalar{}, width{}, color_ratios, scale_ratios;
    std::array<Tone, 3> colors;
    std::array<float, 3> scales;
    uint32_t count, division, render, controls, interval, appear, keep, vanish;
    int64_t base;
    float scale = ONE, appearing, vanishing, packed;
    bool placed, scaled, loose, front, replace, ring, faded, segmented, headed;
    Mapping mapped;
    size_t size = 1;
    std::vector<Slot> slots;
    std::vector<Segment> segments;

    Grouped(const Values& values, const Values& extras)
        : Tinted(values), color_ratios{values.real("color_ratio_1"), values.real("color_ratio_2")},
          scale_ratios{values.real("scale_ratio_1"), values.real("scale_ratio_2")},
          colors{values.tone("color_head"), values.tone("color_1"), values.tone("color_2")},
          scales{values.real("scale_head"), values.real("scale_1"), values.real("scale_2")},
          count(std::max((uint32_t)extras.integer("fewest"),
                         std::min((uint32_t)values.integer("count"), (uint32_t)extras.integer("most")))),
          division((uint32_t)values.integer("division")), render((count - 1) * division + count),
          controls(division ? render : 0), interval((uint32_t)values.integer("interval")),
          appear((uint32_t)values.integer("appear")), keep((uint32_t)values.integer("keep")),
          vanish((uint32_t)values.integer("vanish")), base(values.integer("uv_base")),
          appearing(ONE / (float)appear), vanishing(ONE / (float)vanish), packed(extras.real("packed")),
          placed(values.integer("placed") != 0), scaled(values.integer("scaled") != 0), loose(values.on("loose")),
          front(values.on("front")), replace(values.on("replace")), ring(values.on("ring")),
          faded(values.on("faded")), segmented(values.on("segmented")), headed(extras.on("headed")),
          mapped{values.on("length_uv"), values.on("uv_local"), base,
                 values.on("repeated") ? values.real("repeat") : ZERO} {
        read(values);
    }
    void read(const Values& values) {
        scalar = values.span("scalar");
        width = values.span("width");
    }
    void link(Engine& engine) override { engine.grouped = this; }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
        scale = loose ? ONE : row_scale(context.final);
    }
    void particle(Engine& engine, Record& record, size_t, Context&) override {
        Random random = engine.random(*this, record.spawnNo);
        if (placed)
            record.color = {255, 255, 255, 255};
        else
            tint(record, random);
    }
    void group(Engine& engine, size_t held, const std::vector<int64_t>& states, const std::vector<int64_t>& sums,
               const std::vector<int64_t>& rings) {
        size = held;
        const size_t groups = engine.records.size() / size;
        slots.resize(groups);
        segments.resize(segmented ? groups * count : 0);
        for (size_t g = 0; g < groups; ++g) {
            const size_t head = g * size;
            if (!(states[head] & 1)) continue;
            Record& h = engine.records[head];
            Slot& s = slots[g];
            const bool starting = states[head] >> 1 == 2;
            if (starting) {
                Random random = engine.random(*this, h.spawnNo);
                if (!placed && ranged) random.next();
                h.size[0] = within(random, width);
                h.size[1] = ONE;
                h.sizeScalar = within(random, scalar);
                h.sizeFix = {scale, scale};
                engine.clouded(h, scale, loose);
                start(engine, s, head);
            }
            engine.clouded(h, scale, loose);
            for (size_t at = head; at < head + size; ++at) {
                const bool fresh = states[at] >> 1 == 2;
                if (!fresh && !(states[at] & 1)) continue;
                segment(engine, g, (uint32_t)(at - head) - (uint32_t)ring, fresh, starting);
                Record& record = engine.records[at];
                record.start = fresh;
                for (Step* step : engine.after) step->after(engine, record, at, engine.context);
                record.start = false;
            }
            if (starting) continue;
            const bool first = base == 2;
            const float last = s.active ? s.joints[first ? 0 : s.active - 1].u : ZERO;
            const Vec tail = control(s, first || !s.count ? 0 : s.count - 1).position;
            joints(engine, s, head, states, (uint32_t)sums[head], (uint32_t)rings[head]);
            spline(engine, g, h, s, tail, last, (uint32_t)rings[head]);
        }
    }
    Joint& control(Slot& s, uint32_t at) const { return s.joints[(size_t)controls + at]; }
    size_t index(size_t slot) const { return headed ? slot : slot / size; }
    static Vec member(const Record& r) {
        const Vec at = r.usePositionOffset ? added(r.position, r.positionOffset) : r.position;
        return point(r.transform, at[0], at[1], at[2]);
    }
    static uint32_t facing(const Record& r) {
        return (uint32_t)(uint8_t)r.facing[0] | (uint32_t)(uint8_t)r.facing[1] << 8 |
               (uint32_t)(uint8_t)r.facing[2] << 16 | (uint32_t)r.look << 24;
    }
    void place(Slot& s, uint32_t n) const {
        const uint32_t c1 = place_index(n - 1, color_ratios[0]), c2 = place_index(n - 1, color_ratios[1]);
        const uint32_t s1 = place_index(n - 1, scale_ratios[0]), s2 = place_index(n - 1, scale_ratios[1]);
        for (uint32_t i = 0; i < n; ++i) {
            s.joints[i].color = placed ? place_color((float)i, colors, c1, c2) : 0xffffffffu;
            s.joints[i].scale = scaled ? place_scale(i, scales, s1, s2) : ONE;
        }
    }
    void start(const Engine& engine, Slot& s, size_t head) const {
        if (head + count > engine.records.size())
            throw Fault{"a ribbon particle group's control points run past the particles"};
        s.attribute = (uint32_t)front | 2u;
        s.active = s.count = s.stamp = 0;
        s.joints.resize((size_t)controls + count);
        for (uint32_t j = 0; j < count; ++j) {
            control(s, j).position = member(engine.records[head + j]);
            control(s, j).normal = facing(engine.records[head + j]);
        }
        place(s, render);
        s.count = 1;
    }
    void segment(const Engine& engine, size_t g, uint32_t at, bool fresh, bool starting) {
        if (!segmented || at >= count) return;
        Segment& e = segments[g * count + at];
        if (faded) {
            const float t = fresh ? ZERO : engine.context.delta * engine.constants.rate + e.time;
            const float end = (float)(appear + keep), fading = ONE - (t - end) * vanishing;
            e.time = t;
            e.alpha = (float)appear > t                   ? t * appearing
                      : end > t || (!keep && !vanish) ? ONE
                      : ZERO > fading                 ? ZERO
                                                      : fading;
        }
        if (fresh && base == 4) e.length = at || !starting ? INFINITY : ZERO;
    }
    Segment& seg(size_t g, uint32_t at) {
        const size_t i = g * count + at;
        if (i >= segments.size()) throw Fault{"a ring-buffer ribbon particle group reads past its segment instances"};
        return segments[i];
    }
    void joints(const Engine& engine, Slot& s, size_t head, const std::vector<int64_t>& states, uint32_t sum,
                uint32_t rung) {
        uint32_t n = std::min(s.count + 1, count);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t next = i + rung + 1, at = !ring ? i : next < size ? next : i + 2 + (rung - (uint32_t)size);
            if (head + at >= engine.records.size())
                throw Fault{"a ribbon particle group's control points run past the particles"};
            if (!(states[head + at] & 1)) {
                n = i;
                break;
            }
            control(s, i).position = member(engine.records[head + at]);
            control(s, i).normal = facing(engine.records[head + at]);
        }
        for (uint32_t i = 1; i < n; ++i) {
            const Vec &a = control(s, i - 1).position, &b = control(s, i).position;
            control(s, i).tangent = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        }
        if (s.stamp != sum) {
            if (!interval) throw Fault{"a ribbon particle group of interval 0 makes the game divide by zero"};
            const uint32_t k = sum / interval, m = count > k ? count - k : 1;
            place(s, (m - 1) * division + m);
            s.stamp = sum;
        }
        s.count = n;
    }
    Vec unpacked(uint32_t normal) const {
        const float k = ONE / packed;
        return {(float)(int8_t)(normal & 0xff) * k, (float)(int8_t)(normal >> 8 & 0xff) * k,
                (float)(int8_t)(normal >> 16 & 0xff) * k};
    }
    uint32_t packed_byte(float v) const {
        const float scaled_ = v < ONE ? packed * v : packed;
        return (uint32_t)_mm_cvttss_si32(_mm_set_ss(v < -ONE ? -packed : scaled_)) & 0xff;
    }
    void subdivide(const Engine& engine, Slot& s, uint32_t n) {
        const uint32_t last = n - 1, steps = division + 1;
        Joint* const j = s.joints.data();
        j[0].tangent = control(s, 0).tangent;
        j[(size_t)(steps * last)].position = control(s, last).position;
        const float whole = (float)(int32_t)steps, epsilon = engine.constants.epsilon;
        const int32_t inner = (int32_t)steps >= 2 ? (int32_t)steps : 1;
        for (uint32_t i = 0, first = 0; (int32_t)i < (int32_t)last; ++i, first += steps) {
            const Vec q1 = control(s, i).position, q2 = control(s, i + 1).position;
            Vec q0 = control(s, i ? i - 1 : 0).position, q3 = control(s, i + 2 < last ? i + 2 : last).position;
            const float d01 = apart(q1, q0), d23 = apart(q3, q2), most = d23 > d01 ? d23 : d01;
            const bool line = epsilon >= most;
            if (!line) {
                const Vec d{q1[0] - q2[0], q1[1] - q2[1], q1[2] - q2[2]};
                const float reach = std::sqrt(apart(q1, q2)), k = reach < epsilon ? ONE : ONE / reach;
                if (epsilon >= d01) q0 = mirrored(q1, q3, q2, {k * -d[0], k * -d[1], k * -d[2]});
                if (epsilon >= d23) q3 = mirrored(q2, q0, q1, {d[0] * k, d[1] * k, d[2] * k});
            }
            if (division > 0x7ffffffeu) continue;
            for (int32_t at = 0; at < inner; ++at) {
                const float t = (float)at / whole;
                Vec& out = j[(size_t)(first + (uint32_t)at)].position;
                if (line)
                    out = {t * (q2[0] - q1[0]) + q1[0], t * (q2[1] - q1[1]) + q1[1], t * (q2[2] - q1[2]) + q1[2]};
                else
                    out = catmull(t, q0, q1, q2, q3);
            }
        }
        for (uint32_t i = 0; (int32_t)i < (int32_t)last; ++i) {
            const uint32_t from = control(s, i).normal, to = control(s, i + 1).normal;
            Joint* const row = j + (size_t)i * steps;
            row[0].normal = from;
            const bool flat = !(from >> 24) || !(to >> 24);
            const Vec n0 = unpacked(from), n1 = unpacked(to), d{n1[0] - n0[0], n1[1] - n0[1], n1[2] - n0[2]};
            for (uint32_t at = 1; (int32_t)steps >= 2 && at < steps; ++at) {
                if (flat) {
                    row[at].normal &= 0xffffffu;
                    continue;
                }
                const float t = (float)(int32_t)at / whole;
                const Vec v{n0[0] + d[0] * t, n0[1] + d[1] * t, n0[2] + d[2] * t};
                const float size_ = std::sqrt(v[2] * v[2] + (v[0] * v[0] + v[1] * v[1]));
                const float k = size_ < epsilon ? ONE : ONE / size_;
                row[at].normal = packed_byte(k * v[0]) | packed_byte(k * v[1]) << 8 | packed_byte(v[2] * k) << 16 |
                                 (from & 0xff000000u);
            }
        }
        j[(size_t)(steps * last)].normal = control(s, last).normal;
        for (uint32_t i = 0; (int32_t)i < (int32_t)last && division <= 0x7ffffffeu; ++i)
            for (uint32_t at = i * steps + 1; at <= i * steps + steps; ++at) {
                const Vec &a = j[at - 1].position, &b = j[at].position;
                j[at].tangent = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
            }
    }
    void spline(const Engine& engine, size_t g, const Record& head, Slot& s, const Vec& tail, float last,
                uint32_t rung) {
        const uint32_t n = s.count;
        if (n < 2) {
            s.active = 0;
            return;
        }
        s.active = division * (n - 1) + n;
        const uint32_t total = s.active;
        if (division) subdivide(engine, s, n);
        Joint* const j = s.joints.data();
        const float epsilon = engine.constants.epsilon;
        const Vec t = j[1].tangent;
        const float size_ = std::sqrt(t[2] * t[2] + (t[0] * t[0] + t[1] * t[1]));
        const float k = size_ < epsilon ? ONE : ONE / size_;
        j[0].tangent = {t[0] * k, t[1] * k, t[2] * k};
        float sum = ZERO;
        for (uint32_t i = 0; i + 1 < total; ++i) {
            const float reach = std::sqrt(apart(j[i].position, j[i + 1].position));
            if (epsilon >= reach * reach) {
                j[i + 1].tangent = j[i].tangent;
            } else {
                const Vec v = j[i + 1].tangent;
                const float inverse = ONE / std::sqrt(v[2] * v[2] + (v[0] * v[0] + v[1] * v[1]));
                j[i + 1].tangent = {v[0] * inverse, v[1] * inverse, v[2] * inverse};
            }
            sum = sum + reach;
            j[i + 1].u = sum;
        }
        j[0].u = ZERO;
        const float moved = std::sqrt(apart(j[base == 2 ? 0 : total - 1].position, tail));
        const auto [stretched, shift] = mapped(sum, head.sizeScalar * ONE * head.sizeFix[1], moved, last);
        if (mapped.uv && base == 4)
            lengths(g, s, total, rung, stretched);
        else
            for (uint32_t i = 0; i < total; ++i) j[i].u = j[i].u * stretched + shift;
        const float whole = (float)((total - 1) + (uint32_t)(total == 1));
        for (uint32_t i = 0; placed && (replace || faded) && i < total; ++i)
            j[i].color = color_at((float)i / whole, colors, color_ratios[0], color_ratios[1]);
        fade(g, s, total, rung);
    }
    void lengths(size_t g, Slot& s, uint32_t total, uint32_t rung, float stretch) {
        if (!segmented) return;
        Joint* const j = s.joints.data();
        const uint32_t n = count, steps = division + 1;
        const auto wrapped = [&](uint32_t at) { return at - (at < n ? 0 : n); };
        Segment& head = seg(g, wrapped(rung));
        if (INFINITY <= head.length) {
            const uint32_t prev = (uint64_t)n + (rung - 1u) > 0xffffffffu ? n + (rung - 1u) : rung - 1u;
            const Vec& p = j[0].position;
            const float x = p[0] - p[0], y = p[1] - p[1], z = p[2] - p[2];
            head.length = std::sqrt(z * z + (x * x + y * y)) * stretch + seg(g, prev).length;
        }
        for (uint32_t i = 0; i + 2 <= n; ++i) {
            Segment& e = seg(g, wrapped(i + rung + 1));
            if (!(INFINITY <= e.length)) continue;
            e.length = std::sqrt(apart(j[(size_t)steps * (i + 1)].position, j[(size_t)steps * i].position)) * stretch +
                       seg(g, wrapped(rung + i)).length;
        }
        const float low = std::floor(seg(g, wrapped(rung)).length);
        for (uint32_t i = 0; low != ZERO && i < n; ++i) {
            Segment& e = seg(g, wrapped(rung + i));
            e.length = e.length - low;
        }
        for (uint32_t i = 0; i < total; ++i) {
            if (!division) {
                j[i].u = seg(g, wrapped(rung + i)).length;
                continue;
            }
            const float f = (float)i / (float)steps;
            const uint32_t at = (uint32_t)(int64_t)std::floor(f);
            const float c0 = seg(g, wrapped(at + rung)).length;
            j[i].u = (seg(g, wrapped(at + rung + 1)).length - c0) * (f - (float)at) + c0;
        }
    }
    void fade(size_t g, Slot& s, uint32_t total, uint32_t rung) {
        if (!total || !faded) return;
        if (!segmented)
            throw Fault{"a ribbon particle with segment alpha and no segment instances makes the game read null"};
        const auto alpha = [&](uint32_t at) { return seg(g, at - (at < count ? 0 : count)).alpha; };
        for (uint32_t i = 0; i < total; ++i) {
            float a = ZERO;
            if (!division) {
                a = alpha(rung + i);
            } else {
                const float f = (float)i / (float)(division + 1);
                const uint32_t at = (uint32_t)(int64_t)std::floor(f);
                const float a0 = alpha(at + rung);
                a = (alpha(at + rung + 1) - a0) * (f - (float)at) + a0;
            }
            uint32_t& c = s.joints[i].color;
            c = placed ? (c & 0xffffffu) | ((uint32_t)_mm_cvttss_si32(_mm_set_ss((float)(c >> 24) * a)) & 0xff) << 24
                       : (uint32_t)_mm_cvttss_si32(_mm_set_ss(WHITE * a)) << 24 | 0xffffffu;
        }
    }
};

float clamped(float value) {
    const float most = value < ONE ? value : ONE;
    return value < ZERO ? ZERO : most;
}

Rows basis(const Mat& m) { return {Vec{m[0], m[1], m[2]}, Vec{m[4], m[5], m[6]}, Vec{m[8], m[9], m[10]}}; }

float reach_of(const Vec& v) { return std::sqrt(v[2] * v[2] + (v[0] * v[0] + v[1] * v[1])); }

Vec gusted(const std::array<float, 9>& wind, const Vec& at, float least) {
    Vec out{wind[0] * wind[3], wind[3] * wind[1], wind[3] * wind[2]};
    if (!(wind[8] > ZERO)) return out;
    const Vec d{at[0] - wind[4], at[1] - wind[5], at[2] - wind[6]};
    const float reach = reach_of(d), k = reach < least ? ONE : ONE / reach;
    const Vec n{k * d[0], k * d[1], d[2] * k};
    const float t = (d[2] * n[2] + (n[1] * d[1] + n[0] * d[0])) / wind[8];
    const float fall = t < ZERO ? ONE : t < ONE ? ONE - t : ZERO;
    for (int lane = 0; lane < 3; ++lane) out[lane] = out[lane] + wind[7] * (n[lane] * fall);
    return out;
}

struct Chain : Tinted {
    struct Joint {
        Vec position{}, local{}, tangent{}, velocity{};
        float u = ZERO, scale = ZERO, blend = ZERO;
        uint32_t color = 0;
    };
    using Grid = std::array<float, 12>;
    static constexpr Grid SQUARE{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    struct Slot {
        uint32_t attribute = 0, count = 0;
        float basing = ZERO, accel = ZERO, frame = ZERO, vertex = ZERO, axis = ZERO, time = ZERO;
        Vec offset{}, direction{}, blend{};
        Grid turn{}, raw{}, undo{};
        bool seen = false;
        Vec last{};
        float rate = ZERO, curve = ZERO;
        std::vector<Joint> joints;
    };
    struct Frame {
        Vec size, inverse;
        Rows normal;
    };
    struct Ends {
        Vec head, tail, last;
    };
    Pair scalar{}, width{}, length, accel, frame, vertex, basing, axis, wind_rate, wind_curve, color_ratios,
        scale_ratios, blend_ratios;
    std::array<Pair, 3> directions, blends;
    std::array<Tone, 3> colors{};
    std::array<float, 3> scales, blend_places;
    uint32_t count;
    int64_t order, placed, scaled, blended, orient;
    float wind_scale, least_wind, most_wind, limit, floor, fixed_rate, half_turn, calm_base, calm_range, scale = ONE;
    bool front, loose, fixed, blend_axis, fix_end, tail, initial, locally, mirror = false;
    Mapping mapped;
    std::vector<Slot> slots;

    Chain(const Values& values, const Values& extras, size_t total)
        : Tinted(values), length(values.span("length")), accel(values.span("acceleration")),
          frame(values.span("frame")), vertex(values.span("vertex")), basing(values.span("basing")),
          axis(values.span("axis")), wind_rate(values.span("wind_rate")), wind_curve(values.span("wind_curve")),
          color_ratios{values.real("color_ratio_1"), values.real("color_ratio_2")},
          scale_ratios{values.real("scale_ratio_1"), values.real("scale_ratio_2")},
          blend_ratios{values.real("blend_ratio_1"), values.real("blend_ratio_2")},
          directions{values.span("dir_x"), values.span("dir_y"), values.span("dir_z")},
          blends{values.span("blend_x"), values.span("blend_y"), values.span("blend_z")},
          scales{values.real("scale_head"), values.real("scale_1"), values.real("scale_2")},
          blend_places{values.real("blend_head"), values.real("blend_1"), values.real("blend_2")},
          count((uint32_t)values.integer("count")), order(values.integer("order") & 7),
          placed(values.integer("placed")), scaled(values.integer("scaled")), blended(values.integer("blended")),
          orient(values.integer("orient")), wind_scale(values.real("wind_scale")),
          least_wind(values.real("least_wind")), most_wind(values.real("most_wind")), limit(values.real("limit")),
          floor(extras.real("floor")),
          fixed_rate(extras.real("fixed_rate")), half_turn(extras.real("half_turn")),
          calm_base(extras.real("calm_base")), calm_range(extras.real("calm_range")), front(values.on("front")),
          loose(values.on("loose")), fixed(values.on("fixed")), blend_axis(values.on("blend_axis")),
          fix_end(values.on("fix_end")), tail(values.on("tail")), initial(values.on("initial")),
          locally(values.on("local")), mapped{values.on("length_uv"), values.on("uv_local"), values.integer("uv_base"),
                 values.on("repeated") ? values.real("repeat") : ZERO},
          slots(total) {
        if (values.integer("count") < 2)
            throw Fault{"a chain ribbon of fewer than two joints makes the game read before its joints"};
        read(values);
        for (Slot& slot : slots) slot.joints.resize(count);
    }
    void read(const Values& values) {
        scalar = values.span("scalar");
        width = values.span("width");
        const char* const names[] = {"color_head", "color_1", "color_2"};
        for (int at = 0; at < 3; ++at) colors[at] = values.tone(names[at]);
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
        scale = loose ? ONE : row_scale(context.final);
        mirror = context.mirror;
    }
    Frame framed(const Mat& m) const {
        Frame out{scale_part(m), {}, {}};
        for (int row = 0; row < 3; ++row) {
            const float inverse = floor <= out.size[row] ? ONE / out.size[row] : ZERO;
            out.inverse[row] = inverse;
            out.normal[row] = {m[row * 4] * inverse, m[row * 4 + 1] * inverse, m[row * 4 + 2] * inverse};
        }
        return out;
    }
    void track(const Record& record, Slot& s, const Mat& m, float least) const {
        if (!fix_end) {
            s.turn = s.raw = s.undo = SQUARE;
            return;
        }
        Grid was = s.raw;
        Vec w{};
        for (int row = 0; row < 3; ++row)
            for (int lane = 0; lane < 3; ++lane) s.raw[row * 3 + lane] = m[row * 4 + lane];
        if (record.start) {
            was = s.raw;
            w = {m[3], m[7], m[11]};
        }
        const Mat inv = inverse(m, least);
        for (int lane = 0; lane < 3; ++lane) {
            s.raw[9 + lane] = s.turn[9 + lane] = m[12 + lane];
            for (int row = 0; row < 4; ++row) s.undo[row * 3 + lane] = inv[row * 4 + lane];
        }
        for (int row = 0; row < 3; ++row) {
            const float* p = &was[row * 3];
            const float size = std::sqrt(w[row] * w[row] + (p[2] * p[2] + (p[0] * p[0] + p[1] * p[1])));
            const float k = size < least ? ONE : ONE / size;
            for (int lane = 0; lane < 3; ++lane) s.turn[row * 3 + lane] = p[lane] * k;
        }
    }
    static Mat framed_grid(const Grid& g, const Vec& scale) {
        Mat out{};
        for (int row = 0; row < 3; ++row)
            for (int lane = 0; lane < 3; ++lane) out[row * 4 + lane] = scale[row] * g[row * 3 + lane];
        for (int lane = 0; lane < 3; ++lane) out[12 + lane] = g[9 + lane];
        out[15] = ONE;
        return out;
    }
    Vec aim(const Slot& s, const Frame& f, const Mat& m, const Ends& ends) const {
        const Vec d{ends.tail[0] - ends.head[0], ends.tail[1] - ends.head[1], ends.tail[2] - ends.head[2]};
        if (fixed) {
            const Rows turn{Vec{s.turn[0], s.turn[1], s.turn[2]}, Vec{s.turn[3], s.turn[4], s.turn[5]},
                            Vec{s.turn[6], s.turn[7], s.turn[8]}};
            const Vec base = applied(turn, ends.head);
            return {(s.turn[9] + base[0]) + (mirror ? -d[0] : d[0]), (s.turn[10] + base[1]) + d[1],
                    (s.turn[11] + base[2]) + d[2]};
        }
        const Vec base = applied(f.normal, ends.head), shift = applied(f.normal, d);
        return {(base[0] + m[12]) + shift[0], (base[1] + m[13]) + shift[1], (base[2] + m[14]) + shift[2]};
    }
    void pin(const Record& record, Slot& s, const Mat& m, const Frame& f, const Ends& ends, const Vec& end) const {
        Joint& head = s.joints[0];
        if (locally) {
            const Vec at = Follow::at(record);
            for (int lane = 0; lane < 3; ++lane) head.local[lane] = at[lane] * f.size[lane];
        }
        if (!fix_end || locally) {
            head.position = placed_point(m, record, Follow::at(record));
        } else {
            const Vec q = placed_point(framed_grid(s.turn, f.size), record, Follow::at(record));
            for (int lane = 0; lane < 3; ++lane) {
                const float delta = end[lane] - ends.last[lane];
                head.position[lane] = q[lane] - (delta + delta);
            }
        }
        head.velocity = ORIGIN;
        head.u = ZERO;
    }
    void fasten(Record& record, Slot& s, const Frame& f, const Ends& ends, const Vec& end) const {
        Joint &head = s.joints[0], &tail = s.joints[s.count - 1];
        const Vec delta{tail.position[0] - end[0], tail.position[1] - end[1], tail.position[2] - end[2]};
        for (uint32_t i = 0; i + 1 < s.count; ++i)
            for (int lane = 0; lane < 3; ++lane) s.joints[i].position[lane] = s.joints[i].position[lane] - delta[lane];
        tail.position = end;
        const Vec local = placed_point(framed_grid(s.undo, WHOLE), record, head.position);
        record.position = local;
        if (record.usePositionOffset)
            for (int lane = 0; lane < 3; ++lane) record.position[lane] = local[lane] - record.positionOffset[lane];
        for (int lane = 0; lane < 3; ++lane) head.local[lane] = local[lane] * f.size[lane];
        Vec target = ends.tail;
        if (fixed)
            for (int lane = 0; lane < 3; ++lane)
                target[lane] = (head.local[lane] + tail.position[lane]) - head.position[lane];
        if (fixed && mirror) target[0] = -((-head.local[0] + tail.position[0]) - head.position[0]);
        if (locally)
            for (uint32_t i = 1; i + 1 < s.count; ++i)
                for (int lane = 0; lane < 3; ++lane)
                    s.joints[i].local[lane] = s.joints[i].local[lane] - (tail.local[lane] - target[lane]);
        tail.local = target;
    }
    void place(const Record& record, Slot& s, const Frame& f, const Mat& m, const Vec& start, const Vec& dir) const {
        const float reach = record.size[1] * record.sizeScalar * record.sizeFix[1], whole = (float)(count - 1);
        Joint &head = s.joints[0], &tail = s.joints[count - 1];
        if (locally) {
            for (uint32_t i = 0; i < count; ++i)
                for (int lane = 0; lane < 3; ++lane)
                    s.joints[i].local[lane] = f.size[lane] * start[lane] + reach * ((float)i / whole) * dir[lane];
            if (!fix_end) return;
            const Vec base = applied(f.normal, head.local), d = less(tail.local, head.local);
            const Vec turned = fixed ? d : applied(f.normal, d);
            for (int lane = 0; lane < 3; ++lane) tail.position[lane] = (base[lane] + m[12 + lane]) + turned[lane];
            return;
        }
        const Vec tangent = applied(f.normal, dir), base = point(m, start[0], start[1], start[2]);
        for (uint32_t i = 0; i < count; ++i) {
            const float t = (float)i / whole, k = reach * t;
            Joint& joint = s.joints[i];
            if (fixed)
                joint.position = {base[0] + k * dir[0], base[1] + k * dir[1], base[2] + k * dir[2]};
            else
                joint.position = point(m, reach * f.inverse[0] * t * dir[0] + start[0],
                                       reach * f.inverse[1] * t * dir[1] + start[1],
                                       reach * f.inverse[2] * t * dir[2] + start[2]);
            joint.tangent = tangent;
        }
        for (int lane = 0; lane < 3; ++lane) {
            head.local[lane] = f.size[lane] * start[lane];
            tail.local[lane] = reach * (mirror && !lane ? -dir[lane] : dir[lane]) + f.size[lane] * start[lane];
        }
    }
    void begin(const Engine& engine, Record& record, Slot& s, const Mat& m, const Frame& f, Random& random) const {
        s.attribute = front;
        s.count = 0;
        record.size[0] = within(random, width);
        record.size[1] = ONE;
        record.sizeScalar = within(random, scalar);
        record.sizeFix = {scale, scale};
        engine.clouded(record, scale, loose);
        record.rotationOrder = order;
        record.size[1] = within(random, length);
        s.count = count;
        s.basing = basing[0];
        s.offset = ORIGIN;
        s.time = ZERO;
        s.accel = within(random, accel);
        s.frame = clamped(within(random, frame));
        s.vertex = clamped(within(random, vertex));
        s.attribute |= 2;
        const float least = engine.constants.epsilon;
        if (orient) {
            s.direction = s.blend = ORIGIN;
            s.axis = ZERO;
        } else {
            s.direction = heading(random, directions, least);
            s.blend = heading(random, blends, least);
            if (record.assignedRotation)
                s.direction = applied(basis(rotation_matrix(record.rotation, record.rotationOrder)), s.direction);
            if (mirror && (fix_end || fixed) && !locally) {
                s.direction[0] = -s.direction[0];
                s.blend[0] = -s.blend[0];
            }
            if (blend_axis) s.axis = real(random) * axis[1] + axis[0];
        }
        Vec start = Follow::at(record);
        if (tail) {
            const float reach = record.size[1] * record.sizeScalar * record.sizeFix[1];
            const Rows& n = f.normal;
            const Mat inv = inverse({n[0][0], n[0][1], n[0][2], ZERO, n[1][0], n[1][1], n[1][2], ZERO, n[2][0], n[2][1],
                                     n[2][2], ZERO, ZERO, ZERO, ZERO, ONE}, engine.constants.epsilon);
            const Vec d = fixed ? applied({Vec{inv[0], inv[1], inv[2]}, Vec{inv[4], inv[5], inv[6]},
                                           Vec{inv[8], inv[9], inv[10]}}, s.direction)
                                : s.direction;
            for (int lane = 0; lane < 3; ++lane) {
                const float off = reach * f.inverse[lane] * d[lane];
                start[lane] -= off;
                record.position[lane] -= off;
            }
        }
        s.seen = false;
        s.last = locally ? start : record.world();
        const bool calm = wind_rate[0] == calm_base && wind_rate[1] == calm_range;
        s.rate = calm ? ZERO : spread(random);
        s.curve = calm ? ZERO : spread(random);
        place(record, s, f, m, start, s.direction);
        const uint32_t last = count - 1;
        const uint32_t c1 = place_index(last, color_ratios[0]), c2 = place_index(last, color_ratios[1]);
        const uint32_t s1 = place_index(last, scale_ratios[0]), s2 = place_index(last, scale_ratios[1]);
        const uint32_t b1 = place_index(last, blend_ratios[0]), b2 = place_index(last, blend_ratios[1]);
        for (uint32_t i = 0; i < count; ++i) {
            Joint& joint = s.joints[i];
            joint.velocity = ORIGIN;
            joint.color = placed ? place_color((float)i, colors, c1, c2) : 0xffffffffu;
            joint.scale = scaled ? place_scale(i, scales, s1, s2) : ONE;
            joint.blend = blended ? place_scale(i, blend_places, b1, b2) : s.axis;
        }
    }
    float arc(const Vec& a, const Vec& b, float least) const {
        const float both = reach_of(a) * reach_of(b);
        if (!(both > least)) return ZERO;
        const float cosine = (a[2] * b[2] + (a[0] * b[0] + a[1] * b[1])) / both;
        if (cosine >= ONE) return ZERO;
        if (-ONE >= cosine) return half_turn;
        return arc_of(cosine);
    }
    Vec limited(const Vec& d, const Vec& w, float size, float least) const {
        const Vec c{d[1] * w[2] - w[1] * d[2], d[2] * w[0] - w[2] * d[0], d[0] * w[1] - w[0] * d[1]};
        const float reach = reach_of(c), k = reach < least ? ONE : ONE / reach, half = limit * HALF;
        const float s = sine_of(half), w2 = -cosine_of(half);
        const float x = s * (c[0] * k), y = s * (c[1] * k), z = s * (c[2] * k);
        const float xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z;
        const float xw = x * w2, yw = y * w2, zw = z * w2;
        const Rows r{Vec{ONE - ((yy + zz) + (yy + zz)), (xy - zw) + (xy - zw), (yw + xz) + (yw + xz)},
                     Vec{(xy + zw) + (xy + zw), ONE - ((xx + zz) + (xx + zz)), (yz - xw) + (yz - xw)},
                     Vec{(xz - yw) + (xz - yw), (yz + xw) + (yz + xw), ONE - ((xx + yy) + (xx + yy))}};
        const Vec turned = applied(r, d);
        return {size * turned[0], size * turned[1], size * turned[2]};
    }
    float pace(const Vec& target) const {
        if (!(most_wind >= ZERO)) return ONE;
        const float speed = reach_of(target);
        if (least_wind == most_wind) return most_wind > speed ? ONE : wind_scale;
        const float t = clamped((speed - least_wind) / (most_wind - least_wind));
        return (wind_scale + -ONE) * ((t * t) * (3.0f - (t + t))) + ONE;
    }
    void pull(const Constants& c, const Record& record, Slot& s, const Vec& g, const Vec& blend, const Vec& target,
              float rate, float curve, float dt) const {
        const uint32_t n = s.count;
        if (n < 2) return;
        const float whole = (float)(n - 1), keep = power_of(s.frame, dt * c.rate);
        const float seg = pace(target) * (std::fabs(record.sizeScalar * record.sizeFix[1]) * record.size[1]) / whole;
        const float step = ONE / whole, inverse = ONE / dt;
        const bool bent = g[0] != blend[0] || g[1] != blend[1] || g[2] != blend[2];
        Vec Joint::*const field = locally ? &Joint::local : &Joint::position;
        for (uint32_t i = 1; i < n; ++i) {
            const Vec& q = s.joints[i - 1].*field;
            Joint& p = s.joints[i];
            Vec& here = p.*field;
            const float at = (float)i * step;
            Vec gi = g;
            if (bent) {
                const float k = clamped((at + s.axis) * p.blend);
                for (int lane = 0; lane < 3; ++lane) gi[lane] = g[lane] + (blend[lane] - g[lane]) * k;
                const float reach = reach_of(gi);
                if (!(c.epsilon > reach)) gi = {gi[0] * (ONE / reach), gi[1] * (ONE / reach), gi[2] * (ONE / reach)};
            }
            for (int lane = 0; lane < 3; ++lane) p.velocity[lane] = p.velocity[lane] + dt * (gi[lane] * s.accel);
            if (rate > ZERO) {
                const float k = rate * (curve >= ZERO ? power_of(at, curve) : power_of(ONE - at, -curve));
                for (int lane = 0; lane < 3; ++lane)
                    p.velocity[lane] = p.velocity[lane] + k * (target[lane] - p.velocity[lane]);
            }
            for (int lane = 0; lane < 3; ++lane) here[lane] = here[lane] + dt * p.velocity[lane];
            const Vec d{here[0] - q[0], here[1] - q[1], here[2] - q[2]};
            const float reach = reach_of(d);
            if (reach > seg) {
                const float k = seg / reach;
                const Vec near{k * d[0] + q[0], k * d[1] + q[1], k * d[2] + q[2]};
                if (dt > ZERO) {
                    const float rated = dt < c.second ? fixed_rate : inverse;
                    for (int lane = 0; lane < 3; ++lane)
                        p.velocity[lane] = p.velocity[lane] + s.vertex * (rated * (near[lane] - here[lane]));
                }
                here = near;
            }
            for (float& lane : p.velocity) lane = keep * lane;
        }
    }
    void steer(const Constants& c, const Record& record, Slot& s, const Frame& f, const Mat& m) const {
        Vec d;
        if (locally) {
            const Vec at = Follow::at(record);
            d = less(at, s.last);
            s.last = at;
        } else {
            const Vec w = record.world(), e = less(w, s.last);
            const Mat& t = record.transform;
            for (int k = 0; k < 3; ++k) d[k] = t[k * 4 + 2] * e[2] + (t[k * 4 + 1] * e[1] + t[k * 4] * e[0]);
            s.last = w;
        }
        if (orient == 2) d = {-d[0], -d[1], -d[2]};
        const float size = d[2] * d[2] + (d[0] * d[0] + d[1] * d[1]);
        if (!(size > c.small)) return;
        const float span = std::sqrt(size), k = span < c.epsilon ? ONE : ONE / span;
        s.direction = {d[0] * k, d[1] * k, d[2] * k};
        if (!s.seen) place(record, s, f, m, Follow::at(record), s.direction);
        s.seen = true;
    }
    void solve(const Constants& c, const Context& context, const Record& record, Slot& s, const Mat& m,
               const Frame& f, Random& random, float dt) const {
        if (orient && !(initial && s.seen)) steer(c, record, s, f, m);
        const Rows axes = basis(m);
        const bool raw = fixed || locally;
        Vec g = raw ? s.direction : applied(axes, s.direction);
        if (loose) {
            const float reach = reach_of(g), k = reach < c.epsilon ? ONE : ONE / reach;
            g = {g[0] * k, g[1] * k, g[2] * k};
        }
        const Vec blend = !blend_axis || orient ? g : raw ? s.blend : applied(axes, s.blend);
        float rate = clamped(wind_rate[1] * s.rate + wind_rate[0]);
        const float curve = wind_curve[1] * s.curve + wind_curve[0];
        Vec target = g;
        if (rate > ZERO) {
            const Vec wind = gusted(context.wind, record.world(), c.epsilon);
            const float kept = power_of(ONE - rate, dt * c.rate);
            const Vec d = applied(axes, heading(random, directions, c.epsilon));
            const float size = reach_of(wind), k = c.epsilon > size ? ONE : ONE / size;
            const Vec unit{wind[0] * k, wind[1] * k, wind[2] * k};
            target = arc(d, unit, c.epsilon) > limit ? limited(d, unit, size, c.epsilon) : wind;
            rate = ONE - kept;
        }
        pull(c, record, s, g, blend, target, rate, curve, dt);
        if (!locally) return;
        const Joint& head = s.joints[0];
        for (uint32_t i = 1; i < s.count; ++i) {
            Joint& p = s.joints[i];
            const Vec d = less(p.local, head.local), turned = fixed ? d : applied(f.normal, d);
            for (int lane = 0; lane < 3; ++lane) p.position[lane] = head.position[lane] + turned[lane];
        }
    }
    void finish(const Engine& engine, const Record& record, Slot& s, const Frame& f) const {
        const uint32_t n = s.count;
        float sum = ZERO;
        for (uint32_t i = 0; i + 1 < n; ++i) {
            Joint &a = s.joints[i], &b = s.joints[i + 1];
            a.u = sum;
            const Vec d{a.position[0] - b.position[0], a.position[1] - b.position[1], a.position[2] - b.position[2]};
            const float reach = reach_of(d), k = reach < engine.constants.epsilon ? ONE : ONE / reach;
            a.tangent = {d[0] * k, d[1] * k, d[2] * k};
            sum = sum + reach;
        }
        s.joints[n - 1].u = sum;
        s.joints[n - 1].tangent = s.joints[n - 2].tangent;
        const auto [stretch, shift] = mapped(sum, record.sizeScalar * record.sizeFix[1], ZERO, ZERO);
        for (uint32_t i = 0; i < n; ++i) s.joints[i].u = s.joints[i].u * stretch + shift;
        if (basing[1] != ZERO) {
            const float reach = record.size[1] * record.sizeScalar * record.sizeFix[1], by = -basing[1];
            const Vec& dir = s.direction;
            s.offset = applied(f.normal, {reach * dir[0] * by, reach * dir[1] * by, reach * dir[2] * by});
        } else if (s.offset[0] != ZERO || s.offset[1] != ZERO || s.offset[2] != ZERO) {
            s.offset = ORIGIN;
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Slot& s = slots[slot];
        Random random = engine.random(*this, record.spawnNo);
        const Mat m = record.coordinated();
        const Frame f = framed(m);
        track(record, s, m, engine.constants.epsilon);
        if (placed)
            record.color = {255, 255, 255, 255};
        else
            tint(record, random);
        if (record.start) begin(engine, record, s, m, f, random);
        engine.clouded(record, scale, loose);
        s.time = s.time + context.delta;
        const float dt = s.time;
        s.time = dt - dt;
        s.basing = basing[0];
        const Ends ends{s.joints[0].local, s.joints[s.count - 1].local, s.joints[s.count - 1].position};
        const Vec end = fix_end ? aim(s, f, m, ends) : ORIGIN;
        pin(record, s, m, f, ends, end);
        solve(engine.constants, context, record, s, m, f, random, dt);
        if (fix_end) fasten(record, s, f, ends, end);
        finish(engine, record, s, f);
    }
};


Mat normal_rows(const Mat& m, float least) {
    const Vec sizes = scale_part(m);
    Mat out = m;
    for (int row = 0; row < 3; ++row)
        if (!(least > sizes[row]))
            for (int lane = 0; lane < 4; ++lane) out[row * 4 + lane] = ONE / sizes[row] * m[row * 4 + lane];
    return out;
}

Quat toward_y(const Vec& v, float flip, float flip_w) {
    const float d = ZERO * v[2] + (ZERO * v[0] + v[1]);
    if (flip > d) return {ZERO, ZERO, -ONE, flip_w};
    const float s = std::sqrt((d + ONE) + (d + ONE)), k = ONE / s;
    return {k * (v[2] + v[1] * -ZERO), k * (v[0] * ZERO + v[2] * -ZERO), k * (v[1] * ZERO + -v[0]), s * HALF};
}

struct Project : Step {
    struct Block {
        uint32_t flag = 0;
        Quat turn{};
        Vec at{}, normal{};
        bool hit = false, asked = false;
    };
    int64_t velocity, rotation, order;
    float offset, reach, facing, flip;
    Pair correct;
    bool writes, legacy;
    std::vector<Block> blocks;

    Project(const Values& values, const Values& extras, size_t count)
        : velocity(values.integer("velocity")), rotation(values.integer("rotation")),
          order(values.integer("order")), offset(values.real("offset")), reach(values.real("reach")),
          facing(extras.real("facing")), flip(extras.real("flip")), correct(values.span("correct")),
          writes(extras.on("writes")), legacy(extras.on("legacy")), blocks(count) {}
    void link(Engine& engine) override { engine.projection = this; }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        Block& b = blocks[slot];
        if (record.start) b.flag = 0;
        const Mat& m = context.final;
        const Vec w = point(m, record.position[0], record.position[1], record.position[2]);
        const Vec u = normalized(m[4], m[5], m[6], engine.constants.epsilon);
        const Vec o{offset * m[4] + m[12], offset * m[5] + m[13], offset * m[6] + m[14]};
        const float d = (u[0] * (w[0] - o[0]) + u[1] * (w[1] - o[1])) + u[2] * (w[2] - o[2]);
        const Vec from{w[0] - u[0] * d, w[1] - u[1] * d, w[2] - u[2] * d};
        b.hit = engine.world.cast(from, {from[0] - m[4] * reach, from[1] - m[5] * reach, from[2] - m[6] * reach},
                                  ZERO, b.at, b.normal);
        b.asked = true;
    }
    int read(Engine& engine, Record& record, size_t slot, uint32_t counter) {
        Block& b = blocks[slot];
        if (!b.asked) return 2;
        b.asked = false;
        if (!b.hit) return 0;
        const Constants& c = engine.constants;
        const Mat& m = engine.context.final;
        const Mat n = joint_rows(m, c.epsilon), undo = cramer(m);
        Mat back{n[0], n[4], n[8], ZERO, n[1], n[5], n[9], ZERO, n[2], n[6], n[10], ZERO, ZERO, ZERO, ZERO, ONE};
        for (int row = 0; row < 3; ++row)
            back[12 + row] = -((m[12] * n[4 * row] + m[13] * n[4 * row + 1]) + m[14] * n[4 * row + 2]);
        Random random = engine.random(*this, counter);
        const float extra = ((correct[0] + correct[1]) - correct[0]) * real(random) + correct[0];
        const Vec &h = b.normal, at = point(undo, b.at[0] + ZERO, b.at[1] + ZERO, b.at[2] + ZERO);
        for (int lane = 0; lane < 3; ++lane)
            record.position[lane] =
                at[lane] + extra * ((undo[lane] * h[0] + undo[4 + lane] * h[1]) + undo[8 + lane] * h[2]);
        const Vec v = record.velocity, up{n[4], n[5], n[6]};
        Mat steer = back;
        if (velocity == 2) {
            const float d = (up[0] * h[0] + up[1] * h[1]) + up[2] * h[2];
            const bool x = c.least > std::fabs(up[0]), y = !x && c.least > std::fabs(up[1]);
            const Vec a{x ? ONE : ZERO, y ? ONE : ZERO, x || y ? ZERO : ONE}, &t = -facing > d ? a : h;
            Vec r{up[1] * t[2] - up[2] * t[1], up[2] * t[0] - up[0] * t[2], up[0] * t[1] - up[1] * t[0]};
            const float s = std::sqrt((d + ONE) + (d + ONE)), k = ONE / s;
            r = -facing > d ? normalized(r[0], r[1], r[2], c.epsilon) : Vec{r[0] * k, r[1] * k, r[2] * k};
            steer = spun({r[0], r[1], r[2], -facing > d ? flip : s * HALF}, ZERO, ZERO, ZERO);
        }
        if (velocity == 1 || velocity == 2)
            for (int lane = 0; lane < 3; ++lane)
                record.velocity[lane] = (v[0] * steer[lane] + v[1] * steer[4 + lane]) + v[2] * steer[8 + lane];
        const Mat turning = rotation_matrix(record.rotation, order);
        Vec e = record.rotation;
        if (rotation == 1) {
            e = angles_of(paired(turning, back), order, c.quarter);
            b.turn = turn_of(e, order);
        }
        const bool turned = rotation == 2 && facing > ZERO * h[2] + (ZERO * h[0] + h[1]);
        if (turned) {
            const Mat a = paired(spun(toward_y(h, -facing, flip), ZERO, ZERO, ZERO), back);
            b.turn = unit_quaternion(a, c.epsilon);
            e = angles_of(paired(turning, a), order, c.quarter);
        }
        b.flag |= rotation == 1 || turned;
        if (writes) record.rotation = e;
        record.assignedRotation |= writes;
        return 1;
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        return {b.flag, raw(b.turn[0]), raw(b.turn[1]), raw(b.turn[2]), raw(b.turn[3])};
    }
};

Vec composed(const Engine& engine, const Vec& angles, size_t slot) {
    const Project* p = static_cast<const Project*>(engine.projection);
    if (!p || p->legacy || !(p->blocks[slot].flag & 1)) return angles;
    const Quat q = multiplied(turn_of(angles, p->order), p->blocks[slot].turn);
    return angles_of(spun(q, ZERO, ZERO, ZERO), p->order, engine.constants.quarter);
}

struct Collide : Step {
    struct Block {
        int32_t id = -1, bounces = 0, delay = 0;
        float radius = ZERO, rate = ZERO;
        Vec previous{}, at{}, normal{};
        bool ready = false, hit = false;
    };
    bool sphere, freeze, look, correct;
    int64_t finish, kind;
    Pair radius, bounces, rates;
    float vertical, horizontal, offset, opposite, half_turn, packing;
    Range delay;
    const Polygon* polygon = nullptr;
    std::vector<Block> blocks;

    Collide(const Values& values, const Values& extras, size_t count)
        : sphere(values.on("sphere")), freeze(values.on("freeze")), look(values.on("look")),
          correct(values.on("correct")), finish(values.integer("finish")),
          kind(extras.integer("kind")), radius(values.span("radius")),
          bounces{(float)(int32_t)values.integer("bounces", 0), (float)(int32_t)values.integer("bounces", 1)},
          rates(values.span("rates")), vertical(values.real("vertical")), horizontal(values.real("horizontal")),
          offset(values.real("offset")), opposite(extras.real("opposite")), half_turn(extras.real("half_turn")),
          packing(extras.real("packed")), delay(values.range("delay")), blocks(count) {}
    void link(Engine& engine) override { polygon = dynamic_cast<const Polygon*>(engine.type); }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        const Vec now = record.world();
        for (const float lane : now)
            if (!std::isfinite(lane)) return;
        Random random = engine.random(*this, record.spawnNo);
        Block& b = blocks[slot];
        if (record.start) {
            b.delay = (int32_t)frames(random, delay);
            b.ready = false;
        }
        if ((float)b.delay > record.frame) return;
        if (record.start || !b.ready) {
            b.id = -1;
            b.previous = now;
            b.radius = sphere ? (radius[1] - radius[0]) * real(random) + radius[0] : ZERO;
            b.bounces = (int32_t)_mm_cvttss_si64(_mm_set_ss((bounces[1] - bounces[0]) * real(random) + bounces[0]));
            b.rate = (rates[1] - rates[0]) * real(random) + rates[0];
            b.ready = true;
            return;
        }
        if (!b.bounces) return;
        if (b.id >= 0 && b.hit) return bounced(engine, record, slot, b, context);
        b.hit = engine.world.cast(b.id < 0 ? now : b.previous, now, b.radius, b.at, b.normal);
        b.id = 0;
        b.previous = now;
    }
    void stopped(Record& record) const {
        if (finish == 2) record.freezePosition = true;
        if (finish == 1) record.vanished = true;
        else if (freeze) record.freezeAnimation = true;
    }
    void bounced(Engine& engine, Record& record, size_t slot, Block& b, const Context& context) const {
        b.id = -1;
        b.bounces -= 1;
        if (engine.parent) static_cast<Parent*>(engine.parent)->blocks[slot].rate = ZERO;
        if (!b.bounces) return finished(engine, record, slot, b, context);
        const Vec v = record.useVelocityOffset ? added(record.velocity, record.velocityOffset) : record.velocity;
        const float fall = record.gravityAccume + record.gravity;
        const Mat& m = record.transform;
        const float up = ONE / std::sqrt((m[1] * m[1] + m[5] * m[5]) + m[9] * m[9]);
        const Vec s{fall * (m[1] * up) + v[0], fall * (m[5] * up) + v[1], fall * (m[9] * up) + v[2]};
        const Mat r = normal_rows(m, engine.constants.epsilon);
        Vec w;
        for (int lane = 0; lane < 3; ++lane)
            w[lane] = ((s[0] * r[lane] + s[1] * r[4 + lane]) + s[2] * r[8 + lane]) + ZERO;
        const float squared = w[2] * w[2] + (w[0] * w[0] + w[1] * w[1]);
        if (engine.constants.least > squared) {
            stopped(record);
            b.bounces = 0;
            return;
        }
        const Vec& raw = b.normal;
        const float unit = ONE / std::sqrt(raw[2] * raw[2] + (raw[0] * raw[0] + raw[1] * raw[1]));
        const Vec n{raw[0] * unit, raw[1] * unit, raw[2] * unit};
        const float speed = std::sqrt(squared), inverse = ONE / speed;
        const Vec u{w[0] * inverse, w[1] * inverse, w[2] * inverse};
        const float d = u[2] * n[2] + (u[0] * n[0] + n[1] * u[1]);
        const Vec q{u[0] - (n[0] * d + n[0] * d), u[1] - (n[1] * d + n[1] * d), u[2] - (n[2] * d + n[2] * d)};
        const float shrink = ONE / std::sqrt(q[2] * q[2] + (q[0] * q[0] + q[1] * q[1]));
        Vec at = b.at;
        if (sphere)
            for (int lane = 0; lane < 3; ++lane) at[lane] = at[lane] + n[lane] * b.radius;
        for (float& lane : at) lane = lane + ZERO;
        b.previous = at;
        record.position = record.local(at, engine.constants.least);
        const float side = b.rate * horizontal, rise = b.rate * vertical;
        const Vec out{speed * (q[0] * shrink) * side, speed * (q[1] * shrink) * rise, speed * (q[2] * shrink) * side};
        for (int lane = 0; lane < 3; ++lane)
            record.velocity[lane] =
                ((out[0] * r[lane * 4] + out[1] * r[lane * 4 + 1]) + out[2] * r[lane * 4 + 2]) + ZERO;
        record.gravityAccume = ZERO;
    }
    void finished(const Engine& engine, Record& record, size_t slot, const Block& b, const Context& context) const {
        stopped(record);
        if (finish != 2) return;
        if (offset != ZERO || correct) {
            const Vec base = correct ? b.at : record.world();
            const Vec p{base[0] + offset * b.normal[0], base[1] + offset * b.normal[1],
                        offset * b.normal[2] + base[2]};
            record.position = record.local(p, engine.constants.least);
        }
        record.look = look ? 0x7f : 0;
        const Vec& n = b.normal;
        if (!look) return;
        const Constants& c = engine.constants;
        if (kind == 10) turned(c, record, polygon->placed(engine, record, slot, context.mirror), n);
        if (kind == 2) packed(record, ZERO > n[2] + (n[0] * ZERO + n[1] * ZERO) ? Vec{-n[0], -n[1], -n[2]} : n);
        if (kind == 34) packed(record, n);
    }
    void packed(Record& record, const Vec& n) const {
        for (size_t lane = 0; lane < 3; ++lane)
            record.facing[lane] =
                (int8_t)(int32_t)(n[lane] < -ONE ? -packing : n[lane] < ONE ? n[lane] * packing : packing);
    }
    void turned(const Constants& c, Record& record, const Quat& q, const Vec& n) const {
        const float fz = ZERO * q[0] + q[1] * NEGATIVE, fy = ZERO * q[2] - q[0], fx = q[1] - ZERO * q[2];
        const float tz = fz + fz, ty = fy + fy, tx = fx + fx;
        Vec r{(tx * q[3] + ZERO) + (tz * q[1] - ty * q[2]), (ty * q[3] + ZERO) + (q[2] * tx - tz * q[0]),
              (ty * q[0] - tx * q[1]) + (tz * q[3] + ONE)};
        if (ZERO > n[2] * r[2] + (r[0] * n[0] + n[1] * r[1])) {
            const float bz = NEGATIVE * q[0] + ZERO * q[1], by = NEGATIVE * q[2] + q[0], bx = ZERO * q[2] - q[1];
            const float uz = bz + bz, uy = by + by, ux = bx + bx;
            r = {ux * q[3] + (uz * q[1] + uy * -q[2]), uy * q[3] + (q[2] * ux + uz * -q[0]),
                 (uz * q[3] + -ONE) + (uy * q[0] + ux * -q[1])};
        }
        const Quat t = multiplied(q, swing(c, r, n, opposite, half_turn));
        record.rotation = angles_of(spun(t, ZERO, ZERO, ZERO), record.rotationOrder, c.quarter);
        packed(record, n);
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        return {raw(b.radius), raw(b.previous[0]), raw(b.previous[1]), raw(b.previous[2]), (uint32_t)b.bounces,
                raw(b.rate)};
    }
};

struct Collider : Step {
    struct Block {
        int32_t id = -1, delay = 0;
        uint32_t calls = 0;
        float radius = ZERO;
        Vec previous{}, at{}, normal{};
        bool waiting = false, hit = false;
    };
    bool kill, sphere, capped;
    uint32_t most;
    int64_t turn;
    Pair radius;
    Range delay;
    float least, aligned;
    const Mesh* mesh = nullptr;
    std::vector<Block> blocks;
    std::vector<Mat> hits;

    Collider(const Values& values, const Values& extras, size_t count)
        : kill(values.on("kill")), sphere(values.on("sphere")), capped(values.on("capped")),
          most((uint32_t)values.integer("most")), turn(values.integer("turn")),
          radius(values.span("radius")), delay(values.range("delay")), least(extras.real("least")),
          aligned(extras.real("aligned")), blocks(count) {
        if ((uint64_t)turn > 3) throw Fault{"an actionRotationType above 3 does not fit the two bits it is kept in"};
    }
    void link(Engine& engine) override { mesh = dynamic_cast<const Mesh*>(engine.type); }
    void update(Engine&, Context&, PyObject*) override { hits.clear(); }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Block& b = blocks[slot];
        if (record.start) {
            Random random = engine.random(*this, record.spawnNo);
            b.id = -1;
            b.previous = record.world();
            b.radius = sphere ? (radius[1] - radius[0]) * real(random) + radius[0] : ZERO;
            b.calls = 0;
            b.delay = (int32_t)frames(random, delay);
            b.waiting = b.delay != 0;
            return;
        }
        if ((capped && b.calls >= most) || (float)b.delay > record.frame) return;
        if (b.waiting) b.previous = record.world();
        b.waiting = false;
        if (b.id >= 0 && b.hit) struck(engine, record, slot, context, b);
        const Vec now = record.world();
        b.hit = engine.world.cast(b.previous, now, b.radius, b.at, b.normal);
        b.id = 0;
        b.previous = now;
    }
    static void aimed(const Vec& r, const Vec& n, float s, bool mirror, Mat& out) {
        const float cz = n[0] * r[1] - r[0] * n[1], cy = n[2] * r[0] - r[2] * n[0], cx = r[2] * n[1] - r[1] * n[2];
        const float k = ONE / std::sqrt(cz * cz + (cx * cx + cy * cy));
        const float ax = k * cx, ay = k * cy, az = k * cz;
        float bx = ay * n[2] - n[1] * az, by = az * n[0] - n[2] * ax, bz = ax * n[1] - n[0] * ay;
        if (ZERO > r[2] * bz + (r[0] * bx + r[1] * by)) bx = -bx, by = -by, bz = -bz;
        if (mirror) bx = -bx;
        out[0] = ax * s, out[1] = ay * s, out[2] = az * s, out[8] = bx * s, out[9] = by * s, out[10] = bz * s;
    }
    Mat spanned(const Vec& n, float s, bool mirror) const {
        const Vec t = mirror ? Vec{n[1] * -ZERO + n[2], n[2] * -ZERO + n[0] * ZERO, n[1] * ZERO - n[0]}
                             : Vec{ZERO * n[1] - n[2], ZERO * n[2] + n[0] * -ZERO, n[0] - n[1] * ZERO};
        const float k = ONE / std::sqrt(t[2] * t[2] + (t[0] * t[0] + t[1] * t[1]));
        const float tx = t[0] * k, ty = t[1] * k, tz = t[2] * k;
        const float bx = n[1] * tz + ty * -n[2], by = n[2] * tx - n[0] * tz, bz = n[0] * ty - tx * n[1];
        const float j = ONE / std::sqrt(bz * bz + (bx * bx + by * by));
        return {s * (bx * j), s * (by * j), s * (bz * j), ZERO, n[0] * s, s * n[1], s * n[2], ZERO,
                s * tx, s * ty, s * tz, ZERO, ZERO, ZERO, ZERO, ONE};
    }
    void struck(const Engine& engine, Record& record, size_t slot, const Context& context, Block& b) {
        const Mat& m = record.transform;
        const float s0 = m[2] * m[2] + (m[0] * m[0] + m[1] * m[1]), s1 = m[6] * m[6] + (m[4] * m[4] + m[5] * m[5]);
        const float s2 = m[10] * m[10] + (m[8] * m[8] + m[9] * m[9]), wide = s1 > s0 ? s1 : s0;
        const float s = std::sqrt(s2 > wide ? s2 : wide);
        const Vec& raw = b.normal;
        const float k = ONE / std::sqrt(raw[2] * raw[2] + (raw[0] * raw[0] + raw[1] * raw[1]));
        const bool mirror = context.mirror;
        const Vec n{mirror ? -(k * raw[0]) : k * raw[0], k * raw[1], k * raw[2]};
        Mat out{ONE, ZERO, ZERO, ZERO, n[0] * s, s * n[1], s * n[2], ZERO, ZERO, ZERO, ONE, ZERO, ZERO, ZERO, ZERO,
                ONE};
        if (turn == 0 && !(ONE - std::fabs(n[2] * ZERO + (n[0] * ZERO + n[1])) > least)) {
            out = {std::sqrt(m[3] * m[3] + s0), ZERO, ZERO, ZERO, ZERO, std::sqrt(m[7] * m[7] + s1), ZERO, ZERO,
                   ZERO, ZERO, std::sqrt(m[11] * m[11] + s2), ZERO, ZERO, ZERO, ZERO, ONE};
            if (mirror) out = Parent::mirrored(out);
        } else if (turn == 0) {
            out = spanned(n, s, mirror);
        } else if (turn == 1) {
            const Mat& f = context.final;
            const bool along = std::fabs(n[2] * f[10] + (n[0] * f[8] + n[1] * f[9])) > aligned;
            aimed(along ? Vec{f[4], f[5], f[6]} : Vec{f[8], f[9], f[10]}, n, s, mirror, out);
        } else if (turn == 2) {
            const Vec& a = record.rotation;
            const Vec& o = record.rotationOffset;
            const Vec angles = record.useRotationOffset ? Vec{a[0] + o[0], a[1] + o[1], a[2] + o[2]} : a;
            const Mat r = rotation_matrix(composed(engine, angles, slot), record.rotationOrder);
            const bool fronted = mesh && mesh->fronts;
            const Mat e = paired(fronted ? paired(r, spun(mesh->states[slot].turn, ZERO, ZERO, ZERO)) : r,
                                 context.final);
            const bool along = std::fabs(n[2] * e[10] + (n[0] * e[8] + e[9] * n[1])) > aligned;
            aimed(along ? Vec{e[4], e[5], e[6]} : Vec{e[8], e[9], e[10]}, n, s, mirror, out);
            if (fronted && mirror)
                for (const int lane : {0, 1, 2, 3, 8, 9, 10, 11}) out[lane] = -out[lane];
        }
        for (int lane = 0; lane < 3; ++lane) out[12 + lane] = b.at[lane];
        b.calls += 1;
        hits.push_back(out);
        if (kill) record.vanished = true;
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        return {raw(b.previous[0]), raw(b.previous[1]), raw(b.previous[2]), raw(b.radius)};
    }
};

uint8_t byte_of(float value) { return std::fabs(value) < 0x1p63f ? (uint8_t)(int64_t)value : 0; }

uint32_t divided(Random& random, const Range& range) {
    return ranged(random.next(), range[0], range[1] - range[0] + 1) + 1;
}

Mat turned(const Mat& r, const Mat& m) {
    Mat out;
    for (int row = 0; row < 16; row += 4)
        for (int lane = 0; lane < 4; ++lane)
            out[row + lane] = (r[row] * m[lane] + r[row + 1] * m[4 + lane])
                              + (r[row + 2] * m[8 + lane] + r[row + 3] * m[12 + lane]);
    return out;
}

Vec across(const Vec& p, const Vec& base, const Vec& n, float least) {
    const Vec o = less(p, base);
    const float along = n[2] * o[2] + (o[0] * n[0] + o[1] * n[1]);
    const Vec w = less(p, {base[0] + n[0] * along, base[1] + n[1] * along, base[2] + n[2] * along});
    const float size = reach_of(w), k = size < least ? ONE : ONE / size;
    return {w[0] * k, w[1] * k, w[2] * k};
}

Vec jitter(Random& random, float seg, const Quat& q, const std::array<Pair, 3>& scales, bool scaled, float least) {
    const float a = within(random, scales[0]), b = within(random, scales[1]), c = within(random, scales[2]);
    float x = spread(random) + ZERO;
    const float mid = spread(random);
    float y = spread(random) + ZERO, z = ZERO;
    const float reach = std::sqrt(y * y + (x * x + ZERO));
    if (!(least > reach)) {
        const float k = ONE / reach;
        y = y * k;
        x = x * k;
        z = ZERO * k * ZERO;
    }
    const float half = seg * HALF;
    if (!scaled) return rotated(q, {b * x + ZERO, c * (mid * half + ZERO) + z, a * y + ZERO});
    const float far = half * real(random) + ZERO;
    return rotated(q, {x * b * far + ZERO, c * (half * mid + ZERO) + z * far, y * a * far + ZERO});
}

struct FixEnd : Tinted {
    using Joint = Ribbon::Joint;
    struct Slot {
        uint32_t attribute = 0, count = 0, flags = 0, most = 0;
        int32_t release = 0;
        float basing = ZERO, rate = ZERO;
        Vec spawned{};
        const Vec* shift = nullptr;
        std::vector<Joint> joints;
        std::vector<Vec> near, far;
    };
    Pair scalar{}, width{}, basing{}, color_ratios{}, scale_ratios{};
    Range frames;
    std::array<Tone, 3> colors{};
    std::array<float, 3> scales{};
    uint32_t count;
    int64_t placed, scaled;
    float interpolation = ZERO, scale = ONE, stock = ZERO;
    bool front, loose, hold, recolor, marked;
    Mapping mapped;
    std::vector<Slot> slots;

    FixEnd(const Values& values, const Values& extras, size_t total)
        : Tinted(values), frames(values.range("frames")), count((uint32_t)values.integer("count")),
          placed(values.integer("placed")), scaled(values.integer("scaled")), front(values.on("front")),
          loose(values.on("loose")), hold(values.on("hold")), recolor(values.on("recolor")),
          marked(extras.on("marked")),
          mapped{values.on("length_uv"), values.on("uv_local"), values.integer("uv_base"),
                 values.on("repeated") ? values.real("repeat") : ZERO},
          slots(total) {
        if (values.integer("count") < 2)
            throw Fault{"a fix-end ribbon of fewer than two joints makes the game read past its joints"};
        read(values);
        for (Slot& s : slots) {
            s.joints.resize(count);
            s.near.resize(count);
            s.far.resize(count);
        }
    }
    void read(const Values& values) {
        scalar = values.span("scalar");
        width = values.span("width");
        basing = values.span("basing");
        color_ratios = {values.real("color_ratio_1"), values.real("color_ratio_2")};
        scale_ratios = {values.real("scale_ratio_1"), values.real("scale_ratio_2")};
        scales = {values.real("scale_head"), values.real("scale_1"), values.real("scale_2")};
        interpolation = values.real("interpolation");
        const char* const names[] = {"color_head", "color_1", "color_2"};
        for (int at = 0; at < 3; ++at) colors[at] = values.tone(names[at]);
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
        scale = loose ? ONE : row_scale(context.final);
    }
    void begin(Record& record, Slot& s, Random& random) {
        s.attribute = front;
        s.count = 0;
        record.size[0] = within(random, width);
        record.size[1] = ONE;
        record.sizeScalar = within(random, scalar);
        record.sizeFix = {scale, scale};
        stock = ZERO;
        s.release = (int32_t)(real(random) * (float)(int32_t)(frames[1] - frames[0])) + (int32_t)frames[0];
        s.flags = s.release ? 0 : 2;
        s.attribute |= 2;
        s.most = count;
        s.basing = basing[0];
        s.rate = ZERO;
        const Vec p = record.usePositionOffset ? added(record.position, record.positionOffset) : record.position;
        s.joints[0].u = ZERO;
        s.joints[0].local = s.spawned = p;
        std::fill(s.near.begin(), s.near.end(), p);
        std::fill(s.far.begin(), s.far.end(), p);
        const uint32_t last = count - 1;
        const uint32_t c1 = place_index(last, color_ratios[0]), c2 = place_index(last, color_ratios[1]);
        const uint32_t s1 = place_index(last, scale_ratios[0]), s2 = place_index(last, scale_ratios[1]);
        for (uint32_t at = 0; at < count; ++at) {
            s.joints[at].color = placed ? place_color((float)at, colors, c1, c2) : 0xffffffffu;
            s.joints[at].scale = scaled ? place_scale(at, scales, s1, s2) : ONE;
        }
        s.count += 1;
        s.release += 1;
    }
    void trail(const Constants& c, const Context& context, const Record& record, Slot& s) const {
        const uint32_t n = s.count;
        if (ONE > s.rate) {
            if (s.flags & 1) {
                const float rate = s.rate + interpolation * c.second;
                s.rate = ONE < rate ? ONE : rate;
                for (uint32_t j = 0; j < n; ++j) {
                    Vec& b = s.far[n - 1 - j];
                    for (int lane = 0; lane < 3; ++lane) b[lane] = b[lane] + s.rate * (s.near[j][lane] - b[lane]);
                }
            } else {
                const Vec w = point(context.final, s.spawned[0], s.spawned[1], s.spawned[2]);
                s.far[0] = point(inverse(record.transform, c.epsilon), w[0], w[1], w[2]);
            }
            const float step = -ONE / (float)(n - 1);
            for (uint32_t j = 0; j < n; ++j) {
                const float t = step * (float)j + ONE;
                const Vec &a = s.near[j], &b = s.far[n - 1 - j];
                for (int lane = 0; lane < 3; ++lane) s.joints[j].local[lane] = b[lane] + t * (a[lane] - b[lane]);
            }
        } else {
            for (uint32_t j = 0; j < n; ++j) s.joints[j].local = s.near[j];
        }
        const Mat m = record.useVelocityWorldCoordinates ? record.sized() : record.transform;
        for (uint32_t j = 0; j < n; ++j) {
            const Vec& at = s.joints[j].local;
            s.joints[j].position = point(m, at[0], at[1], at[2]);
        }
    }
    void advance(const Constants& c, const Context& context, Record& record, Slot& s) {
        if (hold && s.flags & 1) return;
        record.flipped = marked;
        stock = stock + context.delta;
        s.count = s.count + 1 >= s.most ? s.most : s.count + 1;
        const Vec p = record.usePositionOffset ? added(record.position, record.positionOffset) : record.position;
        const float whole = std::floor(stock * c.rate);
        stock = stock + whole * -c.second;
        for (uint32_t at = s.count - 1; at-- > 0;) {
            s.near[at + 1] = s.near[at];
            if (!(s.flags & 1)) s.far[at + 1] = s.far[at];
        }
        s.near[0] = p;
        trail(c, context, record, s);
        if (s.flags & 3) return;
        const int32_t left = s.release - (int32_t)(int64_t)whole;
        s.release = left > 0 ? left : 0;
        if (left > 0) return;
        s.flags |= 1;
        if (hold) record.freezePosition = true;
    }
    void finish(const Constants& c, const Record& record, Slot& s) const {
        const uint32_t n = s.count;
        const Mat m = record.useVelocityWorldCoordinates ? record.sized() : record.transform;
        float sum = ZERO;
        for (uint32_t at = 0; at + 1 < n; ++at) {
            const Vec &a = s.joints[at].local, &b = s.joints[at + 1].local;
            const Vec &e = s.shift ? s.shift[at] : ORIGIN, &f = s.shift ? s.shift[at + 1] : ORIGIN;
            const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
            Vec v;
            for (int lane = 0; lane < 3; ++lane)
                v[lane] = (e[lane] - f[lane]) + ((dx * m[lane] + dy * m[4 + lane]) + dz * m[8 + lane]);
            const float reach = std::sqrt(v[2] * v[2] + (v[0] * v[0] + v[1] * v[1]));
            const float k = c.least < reach ? ONE / reach : ZERO;
            sum = sum + reach;
            s.joints[at + 1].tangent = {v[0] * k, v[1] * k, v[2] * k};
            s.joints[at + 1].u = sum;
        }
        s.joints[0].tangent = s.joints[1].tangent;
        s.joints[0].u = ZERO;
        const auto [stretch, shift] = mapped(sum, record.sizeScalar * record.sizeFix[1], ZERO, ZERO);
        for (uint32_t at = 0; at < n; ++at) s.joints[at].u = s.joints[at].u * stretch + shift;
        if (!placed || !recolor) return;
        const float whole = (float)(n - 1 < 1 ? 1 : n - 1);
        for (uint32_t at = 0; at < n; ++at)
            s.joints[at].color = color_at((float)at / whole, colors, color_ratios[0], color_ratios[1]);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Slot& s = slots[slot];
        Random random = engine.random(*this, record.spawnNo);
        if (placed)
            record.color = {0xff, 0xff, 0xff, 0xff};
        else
            tint(record, random);
        if (record.start) {
            begin(record, s, random);
            engine.clouded(record, scale, loose);
            return;
        }
        engine.clouded(record, scale, loose);
        advance(engine.constants, context, record, s);
        finish(engine.constants, record, s);
    }
};

struct Jointed : Step {
    struct Block {
        float coef = ZERO;
        int32_t wait = 0;
        std::vector<Vec> offsets, speeds;
    };
    std::array<Pair, 3> reach, speed;
    Pair coef;
    Range wait;
    std::array<float, 3> places;
    Pair ratios;
    bool placed;
    uint32_t count = 0;
    Follow* follow = nullptr;
    FixEnd* end = nullptr;
    std::vector<Block> blocks;

    Jointed(const Values& values, size_t total)
        : reach{values.span("offset_x"), values.span("offset_y"), values.span("offset_z")},
          speed{values.span("velocity_x"), values.span("velocity_y"), values.span("velocity_z")},
          coef(values.span("coef")), wait(values.range("wait")),
          places{values.real("place_head"), values.real("place_1"), values.real("place_2")},
          ratios{values.real("place_ratio_1"), values.real("place_ratio_2")}, placed(values.on("placed")),
          blocks(total) {
        if (!((uint32_t)wait[1] * 2u + 1u))
            throw Fault{"a joint velocity delay range of 0x7fffffff makes the game divide by zero"};
    }
    void link(Engine& engine) override {
        follow = dynamic_cast<Follow*>(engine.type);
        end = dynamic_cast<FixEnd*>(engine.type);
        if (!follow && !end)
            throw Fault{"a RibbonJointOffsetVelocity without a follow or fix-end ribbon makes the game walk joints its "
                        "block does not hold"};
        count = follow ? follow->render : end->count;
        for (Block& b : blocks) {
            b.offsets.resize(count);
            b.speeds.resize(count);
        }
    }
    void begin(Engine& engine, const Record& record, size_t slot) {
        Block& b = blocks[slot];
        Random random = engine.random(*this, (uint32_t)slot);
        b.coef = within(random, coef);
        b.wait = (int32_t)((uint32_t)wait[0] - (uint32_t)wait[1] + random.next() % ((uint32_t)wait[1] * 2u + 1u));
        const Mat m = record.coordinated();
        for (uint32_t j = 0; j < count; ++j) {
            const float z = real(random) * reach[2][1] + reach[2][0], y = real(random) * reach[1][1] + reach[1][0];
            const float x = real(random) * reach[0][1] + reach[0][0];
            for (int lane = 0; lane < 3; ++lane)
                b.offsets[j][lane] = z * m[8 + lane] + (y * m[4 + lane] + x * m[lane]);
            for (int lane = 0; lane < 3; ++lane) b.speeds[j][lane] = real(random) * speed[lane][1] + speed[lane][0];
        }
        if (placed) {
            const uint32_t first = place_index(count, ratios[0]), second = place_index(count, ratios[1]);
            for (uint32_t j = 0; j < count; ++j) {
                const float k = place_scale(j, places, first, second);
                b.speeds[j] = {k * b.speeds[j][0], k * b.speeds[j][1], k * b.speeds[j][2]};
            }
        }
        (follow ? follow->slots[slot].shift : end->slots[slot].shift) = b.offsets.data();
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        if (record.start) return begin(engine, record, slot);
        Block& b = blocks[slot];
        if (!(record.frame >= (float)b.wait)) return;
        const float rate = power_of(b.coef, context.delta * engine.constants.rate);
        const uint32_t n = follow ? follow->slots[slot].splines : end->slots[slot].count;
        for (uint32_t j = 0; j < n; ++j) {
            Vec &o = b.offsets[j], &v = b.speeds[j];
            o = {context.delta * v[0] + o[0], context.delta * v[1] + o[1], context.delta * v[2] + o[2]};
            v = {rate * v[0], rate * v[1], rate * v[2]};
        }
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        std::vector<uint32_t> out{raw(b.coef), (uint32_t)b.wait};
        for (const std::vector<Vec>* list : {&b.offsets, &b.speeds})
            for (const Vec& v : *list)
                for (const float word : v) out.push_back(raw(word));
        return out;
    }
};

struct RibbonTrail : Tinted {
    struct Joint {
        Vec position{}, tangent{};
        float length = ZERO, u = ZERO;
        uint32_t color = 0;
        float scale = ZERO;
    };
    struct Slot {
        uint32_t counter = 0, count = 0;
        float scalar = ZERO;
        std::vector<Joint> joints;
    };
    Pair width;
    uint32_t division, interval;
    float widest = ONE;
    bool skipping = false;
    std::vector<Slot> slots;

    RibbonTrail(const Values& values, size_t count)
        : Tinted(values), width(values.span("width")), division((uint32_t)values.integer("division")),
          interval((uint32_t)values.integer("interval")), slots(count) {
        if (!interval) throw Fault{"a ribbon trail whose intervalFrame is 0 makes the game divide by zero"};
        for (Slot& s : slots) s.joints.resize((size_t)division + 1);
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        width = Values{held}.span("width");
        if (context.first)
            skipping = false;
        else if (context.full)
            skipping = true;
        const Mat& m = context.world;
        std::array<float, 3> lens{};
        for (int row = 0; row < 3; ++row) {
            const float x = m[4 * row], y = m[4 * row + 1], z = m[4 * row + 2];
            lens[row] = std::sqrt(z * z + (x * x + y * y));
        }
        const float pair = lens[0] > lens[1] ? lens[0] : lens[1];
        widest = lens[2] > pair ? lens[2] : pair;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive || skipping) return;
        Random random = engine.random(*this, record.spawnNo);
        tint(record, random);
        Slot& s = slots[slot];
        if (record.start) {
            s.counter = 0;
            s.count = 1;
            s.scalar = engine.drawn(random, width);
            record.sizeScalar = s.scalar * widest;
            record.size[0] = record.size[1] = ONE;
            record.sizeFix = {ONE, ONE};
            Joint& head = s.joints[0];
            head.position = record.world();
            head.color = 0xffffffffu;
            head.scale = ONE;
            return;
        }
        const uint32_t passed = (uint32_t)context.frames + s.counter;
        if (passed >= interval) shift(engine.constants, record, s);
        s.counter = passed % interval;
    }
    void shift(const Constants& c, const Record& record, Slot& s) const {
        const Vec p = record.world();
        for (uint32_t at = s.count < division + 1 ? s.count : division; at > 0; --at) s.joints[at] = s.joints[at - 1];
        Joint& head = s.joints[0];
        const float dx = head.position[0] - p[0], dy = head.position[1] - p[1], dz = head.position[2] - p[2];
        const float size = std::sqrt(dz * dz + (dx * dx + dy * dy)), inverse = size < c.epsilon ? ONE : ONE / size;
        head = {p, {dx * inverse, dy * inverse, dz * inverse}, size, head.u, 0xffffffffu, ONE};
        if (s.count + 1 <= division + 1) ++s.count;
        float total = ZERO;
        for (uint32_t at = 1; at < s.count; ++at) {
            Joint &j = s.joints[at], &before = s.joints[at - 1];
            const float ex = j.position[0] - before.position[0], ey = j.position[1] - before.position[1],
                        ez = j.position[2] - before.position[2];
            const float length = std::sqrt(ez * ez + (ex * ex + ey * ey)), k = ONE / length;
            const bool kept = c.small < length;
            j.tangent = kept ? Vec{k * ex, k * ey, k * ez} : ORIGIN;
            j.length = kept ? length : ZERO;
            total = total + j.length;
            j.color = 0xffffffffu;
            j.scale = ONE;
        }
        head.u = ZERO;
        float running = head.length + ZERO;
        for (uint32_t at = 1; at < s.count; ++at) {
            s.joints[at].u = total < c.small ? ZERO : running / total;
            running = running + s.joints[at].length;
        }
    }
};

struct Layout : Step {
    struct Saved {
        Vec position{}, local{}, tangent{}, direction{};
        float length = ZERO;
    };
    uint32_t count, most;
    bool rotated, scaled, moving, weighted, lived, keeps, ribboned;
    std::string family;
    std::vector<float> times, positions, rotations, scales, velocities, gravities, lives, points;
    std::vector<uint32_t> counts;
    Follow* follow = nullptr;
    Chain* chain = nullptr;
    Lightweight* light = nullptr;

    static std::vector<float> rows(const Values& extras, const char* key) {
        std::vector<float> out((size_t)extras.size(key));
        for (size_t at = 0; at < out.size(); ++at) out[at] = extras.real(key, (Py_ssize_t)at);
        return out;
    }
    static Vec row(const std::vector<float>& held, size_t at, size_t stride) {
        return {held[stride * at], held[stride * at + 1], held[stride * at + 2]};
    }
    Layout(const Values& values, const Values& extras)
        : count((uint32_t)values.integer("count")), most((uint32_t)values.integer("most")),
          rotated(values.on("rotation")), scaled(values.on("scale")), moving(values.on("velocity")),
          weighted(values.on("gravity")), lived(values.on("life")), keeps(extras.on("keeps")),
          ribboned(values.on("ribbon")), family(extras.text("family")), times(rows(extras, "times")),
          positions(rows(extras, "positions")), rotations(rows(extras, "rotations")), scales(rows(extras, "scales")),
          velocities(rows(extras, "velocities")), gravities(rows(extras, "gravities")), lives(rows(extras, "lives")),
          points(rows(extras, "points")), counts((size_t)extras.size("counts")) {
        for (size_t at = 0; at < counts.size(); ++at) counts[at] = (uint32_t)extras.integer("counts", (Py_ssize_t)at);
    }
    void link(Engine& engine) override {
        if (!ribboned || family.empty()) return;
        follow = family == "follow" ? dynamic_cast<Follow*>(engine.type) : nullptr;
        chain = family == "chain" ? dynamic_cast<Chain*>(engine.type) : nullptr;
        light = family == "lightweight" ? dynamic_cast<Lightweight*>(engine.type) : nullptr;
        if (!follow && !chain && !light)
            throw Fault{"a Layout's saved ribbon points go to a ribbon family whose slots the emitter's type lacks"};
        for (const uint32_t c : counts) {
            if (follow && c > follow->count)
                throw Fault{"a Layout saving more ribbon points than its follow ribbon's joints makes the game read "
                            "past them"};
            if (follow && c == follow->count && follow->division && follow->mapped.uv
                && (follow->mapped.base & 6) == 2)
                throw Fault{"a Layout saving a full follow ribbon with spline divisions makes the game's length UV "
                            "read past the slot's joints"};
            if (chain && c < 2)
                throw Fault{"a Layout saving fewer than two ribbon points for a chain ribbon makes the game read "
                            "before its joints"};
            if (light && (light->cap < 2 || !c))
                throw Fault{"a Layout saving no ribbon points, or onto a one-joint lightweight ribbon, makes the game "
                            "read outside its joints"};
        }
    }
    void particle(Engine&, Record& record, size_t slot, Context& context) override {
        if (context.first && record.start && slot < count) record.position = row(positions, slot, 3);
    }
    std::vector<Saved> saved(const Engine& engine, const Record& record, size_t slot, uint32_t n) const {
        n = n < most ? n : most;
        const Mat m = record.coordinated();
        std::vector<Saved> out(n);
        for (uint32_t i = 0; i < n; ++i) {
            out[i].local = row(points, most * (uint32_t)slot + i, 3);
            out[i].position = point(m, out[i].local[0], out[i].local[1], out[i].local[2]);
        }
        const float least = engine.constants.epsilon;
        for (uint32_t i = 1; i < n; ++i) {
            const Vec &p = out[i - 1].position, &q = out[i].position, &a = out[i - 1].local, &b = out[i].local;
            const float far = std::sqrt(apart(p, q)), near = std::sqrt(apart(a, b));
            const float k = far < least ? ONE : ONE / far, l = near < least ? ONE : ONE / near;
            out[i].length = far;
            out[i].tangent = {(p[0] - q[0]) * k, (p[1] - q[1]) * k, (p[2] - q[2]) * k};
            out[i].direction = {(a[0] - b[0]) * l, (a[1] - b[1]) * l, (a[2] - b[2]) * l};
        }
        return out;
    }
    void ribbon(Engine& engine, Record& record, size_t slot, Context& context) {
        const uint32_t c = counts[slot];
        if (follow) {
            Follow::Slot& s = follow->slots[slot];
            const uint32_t steps = follow->division + 1, full = follow->count * steps;
            s.count = c;
            s.active = c * steps < full ? c * steps : full;
            const std::vector<Saved> w = saved(engine, record, slot, c);
            for (uint32_t i = 0; i < w.size(); ++i) {
                Follow::Joint& j = follow->control(s, i);
                j.position = w[i].position;
                j.local = w[i].local;
                if (i) j.tangent = w[i].tangent, j.direction = w[i].direction;
            }
            follow->control(s, 0).tangent = follow->control(s, 1).tangent;
            follow->control(s, 0).direction = follow->control(s, 1).direction;
        } else if (chain) {
            Chain::Slot& s = chain->slots[slot];
            s.count = c < s.count ? c : s.count;
            const std::vector<Saved> w = saved(engine, record, slot, s.count);
            for (uint32_t i = 0; i < w.size(); ++i) {
                s.joints[i].position = w[i].position;
                s.joints[i].local = w[i].local;
                if (i) s.joints[i].tangent = w[i].tangent;
            }
            s.joints[0].tangent = s.joints[1].tangent;
        } else {
            Lightweight::Slot& s = light->slots[slot];
            s.count = c < light->cap ? c : light->cap;
            const std::vector<Saved> w = saved(engine, record, slot, s.count);
            for (uint32_t i = 0; i < w.size(); ++i) {
                s.joints[i].position = w[i].position;
                if (i) s.joints[i].direction = w[i].tangent, s.joints[i].length = w[i].length;
            }
            s.joints[0].direction = s.joints[1].direction;
        }
        record.start = false;
        engine.type->particle(engine, record, slot, context);
        record.start = true;
    }
    void after(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!context.first || !record.alive || !record.start || slot >= count) return;
        record.frame = times[slot];
        if (follow || chain || light) ribbon(engine, record, slot, context);
        if (rotated) record.rotation = row(rotations, slot, 3);
        if (scaled) {
            record.size = row(scales, slot, 4);
            record.sizeScalar = scales[4 * slot + 3];
        }
        if (lived) {
            const float life = lives[3 * slot], most = lives[3 * slot + 1], state = lives[3 * slot + 2];
            if (state == ZERO || state == 3.0f)
                record.alpha = (uint32_t)_mm_cvttss_si32(_mm_set_ss(life / most * WHITE)) & 0xff;
            else if (state == ONE || (state == TWO && keeps))
                record.alpha = 0xff;
        }
        if (moving) record.velocity = row(velocities, slot, 3);
        if (weighted) record.gravityAccume = record.gravity * gravities[slot] * engine.constants.rate;
    }
};

struct FluidParticles : Step {
    float columns, rows;
    std::string family;
    int64_t order;
    bool unturned, roll, seen = false;

    FluidParticles(const Values& values, const Values& extras)
        : columns((float)(uint32_t)values.integer("columns")), rows((float)(uint32_t)values.integer("rows")),
          family(extras.text("family")), order(extras.integer("order")), unturned(extras.on("unturned")),
          roll(extras.on("roll")) {
        if (extras.on("targets"))
            throw Fault{"a FluidParticle2DSimulator with a render target shares it with the game's other fluid "
                        "effects, which REasy does not run"};
        if (values.real("threshold") != ZERO)
            throw Fault{"FluidParticle2DSimulator's motion blur scale over motionBlurThresholdUVSpeed takes the "
                        "simulation's movement, which REasy does not run"};
        if ((uint32_t)values.integer("iterations") > 1)
            throw Fault{"a FluidParticle2DSimulator over one motionBlurIteration draws the simulation's velocity, "
                        "which REasy does not run"};
    }
    void update(Engine&, Context& context, PyObject*) override {
        if (context.first) seen = false;
    }
    std::array<Vec, 3> frame(const Engine& engine, const Record& record, const Context& context) const {
        if (family == "polygon") {
            Mat m = rotation_matrix(record.useRotationOffset ? added(record.rotation, record.rotationOffset)
                                                             : record.rotation, order);
            if (!unturned) {
                Mat t = record.transform;
                t[12] = t[13] = t[14] = ZERO;
                m = paired(m, t);
            }
            const Quat q = quaternion(m);
            const float x2 = q[0] + q[0], y2 = q[1] + q[1], z2 = q[2] + q[2];
            const float xx = q[0] * x2, yy = q[1] * y2, zz = q[2] * z2;
            return {Vec{(ONE - yy) - zz, q[0] * y2 + q[3] * z2, q[0] * z2 - q[3] * y2},
                    Vec{q[0] * y2 - q[3] * z2, (ONE - xx) - zz, q[1] * z2 + q[3] * x2},
                    Vec{q[0] * z2 + q[3] * y2, q[1] * z2 - q[3] * x2, (ONE - xx) - yy}};
        }
        if (!context.viewed) return {Vec{ONE, ZERO, ZERO}, Vec{ZERO, ONE, ZERO}, Vec{ZERO, ZERO, ONE}};
        const Vec e = angles_of(context.camera, 2, engine.constants.quarter);
        const float z = roll ? e[2] : ZERO, sz = sine_of(z), sy = sine_of(e[1]), sx = sine_of(e[0]);
        const float cz = cosine_of(z), cy = cosine_of(e[1]), cx = cosine_of(e[0]);
        const float b = cz * cx, f = sy * cx, k = cy * cx;
        const float m1 = sy * (cz * sx) - cy * sz, n1 = sy * sz + cz * (cy * sx);
        return {Vec{k * b + n1 * sx, n1 * f - k * m1, m1 * -sx - f * b}, Vec{m1, b, n1}, Vec{f, -sx, k}};
    }
    void particle(Engine& engine, Record& record, size_t, Context& context) override {
        if (!record.alive || family.empty()) return;
        const auto [r0, r1, r2] = frame(engine, record, context);
        float wide = record.sizeScalar * record.size[0] * record.sizeFix[0];
        float high = record.size[1] * record.sizeScalar * record.sizeFix[1];
        if (record.useSizeMultiplier) {
            wide = wide * record.sizeMultiplier[0];
            high = high * record.sizeMultiplier[1];
        }
        const float across = wide / columns, down = high / rows, least = engine.constants.epsilon;
        const Vec p = record.world(), l = record.local(p, least, true);
        const float a = p[2] * r0[2] + (p[0] * r0[0] + r0[1] * p[1]);
        const float b = r1[2] * p[2] + (p[0] * r1[0] + r1[1] * p[1]);
        const float n = r2[2] * p[2] + (p[0] * r2[0] + r2[1] * p[1]);
        const float u = across * std::trunc(a / across), v = down * std::trunc(b / down);
        const Vec w = record.local({r2[0] * n + (r1[0] * v + r0[0] * u), r2[1] * n + (r0[1] * u + r1[1] * v),
                                    r2[2] * n + (r0[2] * u + r1[2] * v)}, least, true);
        if (seen) {
            for (int lane = 0; lane < 2; ++lane)
                record.positionOffset[lane] = record.positionOffset[lane] + (w[lane] - l[lane]);
            record.positionOffset[2] = (w[2] - l[2]) + record.positionOffset[2];
            record.usePositionOffset = true;
        }
        seen = true;
    }
};

struct Flow : Step {
    struct Block {
        float coef = ZERO, speed = ZERO, rate = ZERO;
    };
    Pair strength, coef, speed, rate;
    float percent;
    std::vector<Block> blocks;

    Flow(const Values& values, const Values& extras, size_t count)
        : strength(values.span("strength")), coef(values.span("coef")), speed(values.span("speed")),
          rate(values.span("rate")), percent(extras.real("percent")), blocks(count) {}
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Block& b = blocks[slot];
        if (record.start) {
            Random random = engine.random(*this, (uint32_t)slot);
            record.flowStrength = within(random, strength);
            b.coef = within(random, coef);
            b.speed = within(random, speed) * percent;
            b.rate = within(random, rate);
            record.flowPhase = ZERO;
            return;
        }
        const float s = context.delta * engine.constants.rate, phase = s * b.speed + record.flowPhase;
        record.flowPhase = phase - std::floor(phase);
        record.flowStrength = power_of(b.coef, s) * record.flowStrength;
        b.speed = power_of(b.rate, s) * b.speed;
    }
};

struct JointScale : Step {
    struct Block {
        float coef = ZERO;
        int32_t wait = 0;
        std::vector<float> speeds, scales, starts;
    };
    Pair scale, add, coef;
    Range wait;
    uint32_t count = 0;
    Follow* follow = nullptr;
    FixEnd* end = nullptr;
    std::vector<Block> blocks;

    JointScale(const Values& values, size_t total)
        : scale(values.span("scale")), add(values.span("add")), coef(values.span("coef")), wait(values.range("wait")),
          blocks(total) {
        if (!((uint32_t)wait[1] * 2u + 1u))
            throw Fault{"a joint scale delay range of 0x7fffffff makes the game divide by zero"};
    }
    void link(Engine& engine) override {
        follow = dynamic_cast<Follow*>(engine.type);
        end = dynamic_cast<FixEnd*>(engine.type);
        if (!follow && !end)
            throw Fault{"a RibbonJointScale without a follow or fix-end ribbon makes the game walk joints its block "
                        "does not hold"};
        count = follow ? follow->render : end->count;
        for (Block& b : blocks) {
            b.speeds.resize(count);
            b.scales.resize(count);
            b.starts.resize(count);
        }
    }
    float& scaled(size_t slot, uint32_t j) const {
        return follow ? follow->slots[slot].joints[j].scale : end->slots[slot].joints[j].scale;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context&) override {
        if (!record.alive) return;
        Block& b = blocks[slot];
        if (record.start) {
            Random random = engine.random(*this, (uint32_t)slot);
            b.coef = within(random, coef);
            b.wait = (int32_t)((uint32_t)wait[0] - (uint32_t)wait[1] + random.next() % ((uint32_t)wait[1] * 2u + 1u));
            for (uint32_t j = 0; j < count; ++j) {
                b.speeds[j] = within(random, add);
                float& s = scaled(slot, j);
                s = (real(random) * scale[1] + scale[0]) * s;
                b.scales[j] = s;
                b.starts[j] = -ONE;
            }
            return;
        }
        if (!(record.frame >= (float)b.wait)) return;
        const uint32_t n = follow ? follow->slots[slot].splines : end->slots[slot].count;
        for (uint32_t j = 0; j < n; ++j) {
            if (b.starts[j] == -ONE) b.starts[j] = record.frame;
            const float t = record.frame - b.starts[j], v = b.speeds[j], c = b.coef;
            scaled(slot, j) =
                c == ONE ? t * v + b.scales[j] : ((v * c) * (ONE - power_of(c, t))) / (ONE - c) + b.scales[j];
        }
    }
};

float drawn_span(Random& random, const Pair& pair) {
    const float span = (pair[0] + pair[1]) - pair[0];
    return span * real(random) + pair[0];
}

struct Strain : Tinted {
    struct Joint {
        Vec position{}, tangent{};
        float length = ZERO, u = ZERO, scale = ZERO;
        uint32_t color = 0;
    };
    struct Point {
        Vec at{}, speed{};
    };
    using Line = std::array<Point, 3>;
    struct Slot {
        uint32_t count = 0, flags = 0, held = 0, endure = 0;
        float turn = ZERO, reach = ZERO, ratio = ZERO, coef = ZERO, smooth = ZERO, gravity = ZERO;
        Vec shape{}, terminal{};
        std::array<uint32_t, 2> parts{};
        std::array<Line, 2> lines{};
        std::vector<Joint> joints;
    };
    struct Frame {
        Vec base{}, wide{};
        float start = ZERO, end = ZERO;
    };
    struct Catenary {
        float a = ZERO, x0 = ZERO, y0 = ZERO, wide = ZERO, end = ZERO, start = ZERO, rope = ZERO, rise = ZERO;
    };
    Pair width{}, length{}, turn{}, reach{}, ratio{}, gravity{}, coef{}, smooth{}, color_ratios{}, scale_ratios{};
    Range endure{};
    Vec initial{}, terminal{}, fall{};
    std::array<Tone, 3> colors{};
    std::array<float, 3> scales{};
    std::array<Vec, 6> axes{};
    uint32_t division;
    int64_t axis = 0, placed, scaled, uv_base;
    float repeat = ONE, scale = ONE, per_degree, half_turn, mid, three, flat, coarse;
    bool front, repeated, shaped, world, fixed, cutoff, uv, uv_local, squared;
    Shape shape;
    uint32_t shape_salt;
    std::vector<Slot> slots;

    Strain(const Values& values, const Values& extras, size_t total)
        : Tinted(values), division((uint32_t)values.integer("count")), placed(values.integer("placed")),
          scaled(values.integer("scaled")), uv_base(values.integer("uv_base")),
          per_degree(extras.real("per_degree")), half_turn(extras.real("half_turn")), mid(extras.real("mid")),
          three(extras.real("three")), flat(extras.real("flat")), coarse(extras.real("coarse")),
          front(values.integer("front") & 1), repeated(values.on("repeated")), shaped(values.on("shaped")),
          world(values.on("world")), fixed(values.on("fixed")), cutoff(values.on("cutoff")),
          uv(values.on("length_uv")), uv_local(values.on("uv_local")), squared(extras.on("squared")),
          shape(Values{extras.entry("initial")}, extras), shape_salt((uint32_t)extras.integer("initial_salt")),
          slots(total) {
        for (int at = 0; at < 6; ++at)
            axes[at] = {extras.real("axes", 3 * at), extras.real("axes", 3 * at + 1), extras.real("axes", 3 * at + 2)};
        fall = {extras.real("fall", 0), extras.real("fall", 1), extras.real("fall", 2)};
        read(values);
        for (Slot& s : slots) s.joints.resize(division + 1);
    }
    void read(const Values& values) {
        width = values.span("width");
        length = values.span("length");
        turn = values.span("turn");
        reach = values.span("reach");
        ratio = values.span("ratio");
        gravity = values.span("gravity");
        coef = values.span("coef");
        smooth = values.span("smooth");
        endure = values.range("endure");
        initial = values.vector("initial");
        terminal = values.vector("terminal");
        axis = values.integer("axis");
        repeat = values.real("repeat");
        color_ratios = {values.real("color_ratio_1"), values.real("color_ratio_2")};
        scale_ratios = {values.real("scale_ratio_1"), values.real("scale_ratio_2")};
        scales = {values.real("scale_head"), values.real("scale_1"), values.real("scale_2")};
        const char* const names[] = {"color_head", "color_1", "color_2"};
        for (int at = 0; at < 3; ++at) colors[at] = values.tone(names[at]);
        if (axis < 0 || axis > 5) throw Fault{"a catenary axis past the game's six axes makes it read past its table"};
        if ((uint32_t)endure[1] + 1u == 0)
            throw Fault{"a cutoff frame range of 0xffffffff makes the game divide by zero"};
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
        scale = row_scale(context.final);
    }
    float unit(const Record& record) const {
        return uv_local ? ONE / (record.sizeScalar * record.sizeFix[1]) : ONE;
    }
    static Line line3(const Vec& a, const Vec& b) {
        Line out{};
        for (int j = 0; j < 3; ++j) {
            const float h = (b[j] - a[j]) * HALF;
            out[0].at[j] = h * ZERO + a[j];
            out[1].at[j] = h + a[j];
            out[2].at[j] = (h + h) + a[j];
        }
        return out;
    }
    static void spread_u(const Constants& c, Joint* joints, uint32_t n, float first, float last) {
        if (!n) return;
        const float far = joints[n - 1].length, k = far < c.small ? c.large : ONE / far, span = last - first;
        for (uint32_t at = 0; at < n; ++at) joints[at].u = span * (k * joints[at].length) + first;
    }
    void bend(const Constants& c, Joint* joints, uint32_t n, float s, const Line& line) const {
        if (!n) return;
        const Vec &p0 = line[0].at, &p1 = line[1].at, &p2 = line[2].at;
        const Vec m{mid * (p2[0] + p0[0]) + p1[0], mid * (p2[1] + p0[1]) + p1[1], mid * (p2[2] + p0[2]) + p1[2]};
        const Vec d = less(p2, p0);
        if (c.tiny > (double)(m[2] * m[2] + (m[0] * m[0] + m[1] * m[1]))) {
            const float reach = reach_of(d), k = reach < c.epsilon ? ONE : ONE / reach;
            const float step = reach / (float)(n - 1);
            for (uint32_t at = 0; at < n; ++at) {
                const float fi = (float)at;
                for (int j = 0; j < 3; ++j) joints[at].position[j] = p0[j] + step * (d[j] * k * fi);
            }
        } else {
            const Vec plus{m[0] * s, m[1] * s, m[2] * s}, minus{-m[0] * s, -m[1] * s, -m[2] * s};
            const Vec chord{s * d[0], s * d[1], s * d[2]};
            for (uint32_t at = 0; at < n; ++at) {
                const float t = (float)at / (float)(n - 1);
                const bool early = HALF > t;
                const float u = early ? t + t : (t + t) + -ONE, u2 = u * u, u3 = u * u2;
                const float h00 = ((u3 + u3) - three * u2) + ONE, h01 = three * u2 - (u3 + u3);
                const float h10 = (u3 - (u2 + u2)) + u, h11 = u3 - u2;
                const Vec &a = early ? p0 : p1, &b = early ? p1 : p2;
                const Vec &tc = early ? plus : chord, &td = early ? chord : minus;
                for (int j = 0; j < 3; ++j)
                    joints[at].position[j] = td[j] * h11 + (h01 * b[j] + (tc[j] * h10 + h00 * a[j]));
            }
        }
        joints[0].length = ZERO;
        float sum = ZERO;
        for (uint32_t at = 1; at < n; ++at) {
            const Vec v = less(joints[at].position, joints[at - 1].position);
            const float reach = reach_of(v), k = ONE / reach;
            const bool apart = reach > c.small;
            const Vec t = apart ? Vec{v[0] * k, v[1] * k, v[2] * k} : ORIGIN;
            joints[at - 1].tangent = joints[at].tangent = t;
            sum = (apart ? reach : ZERO) + sum;
            joints[at].length = sum;
        }
    }
    static Frame framed(const Constants& c, const Vec& s, const Vec& t, const Vec& a) {
        const Vec q{(s[0] + a[0]) - s[0], (s[1] + a[1]) - s[1], (s[2] + a[2]) - s[2]}, d = less(s, t);
        const Vec cross{d[1] * q[2] - q[1] * d[2], d[2] * q[0] - d[0] * q[2], d[0] * q[1] - q[0] * d[1]};
        const float lc = reach_of(cross), la = reach_of(a);
        const float ka = la < c.epsilon ? ONE : ONE / la, kc = lc < c.epsilon ? ONE : ONE / lc;
        const Vec n{ka * a[0], ka * a[1], ka * a[2]}, e{kc * cross[0], cross[1] * kc, cross[2] * kc};
        const Vec f{e[1] * a[2] - e[2] * a[1], e[2] * a[0] - a[2] * e[0], e[0] * a[1] - e[1] * a[0]};
        const float lf = reach_of(f), kf = lf < c.epsilon ? ONE : ONE / lf;
        const Vec g{f[0] * kf, f[1] * kf, f[2] * kf};
        Frame out;
        out.start = (s[0] * -n[0] - s[1] * n[1]) - s[2] * n[2];
        out.end = (t[0] * -n[0] - t[1] * n[1]) - t[2] * n[2];
        for (int j = 0; j < 3; ++j) out.base[j] = n[j] * out.start + s[j];
        const Vec r = less(t, s);
        const float w = g[2] * r[2] + (r[0] * g[0] + g[1] * r[1]);
        out.wide = {g[0] * w, g[1] * w, g[2] * w};
        return out;
    }
    float sagged(const Constants& c, float h, float half) const {
        const float most = (half > ONE ? half : ONE) * half;
        float a = most / (h < ONE ? (h <= half ? h : ONE) : ONE);
        float v = cosh_of(half / a), r = ONE + h / a;
        if (!(std::fabs(r - v) > c.least) || !(std::fabs(a) > c.small)) return a;
        float step = a;
        do {
            const bool over = v > r;
            const float next = over ? a + step * HALF : a + step * mid;
            step = over ? next - a : a - next;
            a = next;
            v = cosh_of(half / a);
            r = ONE + h / a;
        } while (std::fabs(r - v) > c.least && std::fabs(step) > c.small);
        return a;
    }
    static void placed_at(Catenary& k, float rope) {
        const float x0 = (k.a * log_of((k.rise + rope) / (rope - k.rise)) - k.wide) * HALF;
        k.x0 = x0;
        k.y0 = k.start - k.a * cosh_of(x0 / k.a);
    }
    float halved(const Constants& c, Catenary& k, float h) const {
        k.a = sagged(c, h, HALF * k.wide);
        k.rope = k.a * sinh_of((HALF * k.wide) / k.a);
        placed_at(k, k.rope + k.rope);
        return k.rope;
    }
    void solved(const Constants& c, Catenary& k, float rope) const {
        k.rope = rope;
        const float wide = k.wide, target = std::sqrt(rope * rope - k.rise * k.rise);
        float z = wide * (wide > ONE ? wide : ONE), v = sinh_of(wide / z);
        if (std::fabs(z) > c.small) {
            v = z * v;
            if (std::fabs(v - target) > c.least) {
                float step = z;
                do {
                    const bool over = v > target;
                    const float next = over ? z + step * HALF : z + step * mid;
                    step = over ? next - z : z - next;
                    z = next;
                    v = z * sinh_of(wide / z);
                } while (std::fabs(v - target) > c.least && std::fabs(step) > c.small);
            }
        }
        k.a = z * HALF;
        placed_at(k, rope);
    }
    float rope_of(const Constants& c, Catenary& k, float rope) const {
        if (rope == ZERO) return rope;
        if (fixed && k.start == k.end) {
            const float half = halved(c, k, rope);
            return half + half;
        }
        if (fixed) {
            const float low = (k.end < k.start ? k.end : k.start) - rope;
            const float ds = std::fabs(k.start - low), rise = k.end - low, dt = std::fabs(rise);
            const float xs = (k.wide * ds) / (dt + ds), xt = k.wide - xs;
            Catenary near{ZERO, ZERO, ZERO, xs + xs, low, k.start, ZERO, low - k.start};
            Catenary far{ZERO, ZERO, ZERO, xt + xt, k.end, low, ZERO, rise};
            const float first = halved(c, near, ds);
            rope = first + halved(c, far, dt);
        }
        solved(c, k, rope);
        return rope;
    }
    void hang(const Constants& c, const Record& record, Slot& s, const Frame& f, const Vec& a, float rope,
              const Vec& start, const Vec& end) const {
        Catenary k{ZERO, ZERO, ZERO, reach_of(f.wide), f.end, f.start, ZERO, f.end - f.start};
        rope = rope_of(c, k, rope);
        const float half = HALF * s.turn, sn = sine_of(half), w = -cosine_of(half);
        const Vec d = less(end, start);
        const float reach = reach_of(d), kd = reach < c.epsilon ? ONE : ONE / reach;
        const Vec centre{start[0] + d[0] * HALF, start[1] + d[1] * HALF, start[2] + HALF * d[2]};
        const Vec q{sn * (d[0] * kd), sn * (d[1] * kd), sn * (d[2] * kd)};
        const float xx = q[0] * q[0], yy = q[1] * q[1], zz = q[2] * q[2], xy = q[0] * q[1], xz = q[0] * q[2];
        const float yz = q[1] * q[2], xw = q[0] * w, yw = q[1] * w, zw = q[2] * w;
        const float a00 = yy + zz, a11 = xx + zz, a22 = xx + yy, a01 = xy - zw, a02 = xz + yw, a10 = xy + zw;
        const float a12 = yz - xw, a20 = xz + -yw, a21 = yz + xw;
        const Rows rows{Vec{ONE - (a00 + a00), a01 + a01, a02 + a02}, Vec{a10 + a10, ONE - (a11 + a11), a12 + a12},
                        Vec{a20 + a20, a21 + a21, ONE - (a22 + a22)}};
        const uint32_t count = division + 1;
        const float per = ONE / (float)division, step = per * k.wide;
        for (uint32_t at = 0; at < count; ++at) {
            const float fi = (float)at;
            float y = ZERO;
            if (k.a != ZERO) {
                const float x = step * fi, low = ZERO > x ? ZERO : x, held = k.wide < low ? k.wide : low;
                y = k.y0 + k.a * cosh_of((held + k.x0) / k.a);
            }
            Vec v;
            for (int j = 0; j < 3; ++j) v[j] = ((fi * (per * f.wide[j]) + f.base[j]) - y * a[j]) - centre[j];
            for (int j = 0; j < 3; ++j)
                s.joints[at].position[j] = centre[j] + (rows[2][j] * v[2] + (v[1] * rows[1][j] + v[0] * rows[0][j]));
        }
        float sum = ZERO;
        const float split = rope == ZERO ? ONE : uv ? ONE : rope;
        for (uint32_t at = 1; at <= division; ++at) {
            Joint& joint = s.joints[at - 1];
            const Vec v = less(s.joints[at].position, joint.position);
            const float reach = reach_of(v), kk = reach < c.epsilon ? ONE : ONE / reach;
            joint.tangent = {v[0] * kk, v[1] * kk, kk * v[2]};
            joint.length = reach;
            joint.u = repeated ? (float)(at - 1) : sum;
            sum = sum + reach / split;
        }
        Joint& last = s.joints[division];
        last.tangent = s.joints[division - 1].tangent;
        last.u = uv ? sum : repeated ? (float)division : ONE;
        last.length = ZERO;
        if (uv) {
            const float u = unit(record), base = uv_base == 1 ? u * -sum : ZERO, stretch = repeat * u;
            const float shift = repeat * base;
            for (Joint& joint : s.joints) joint.u = stretch * joint.u + shift;
        }
        s.count = count;
    }
    void sag(const Record& record, Slot& s, const Frame& f, const Vec& a, float rope, const Vec& start,
             const Vec& end) const {
        Vec m;
        float total = rope;
        if (!fixed) {
            const float h = (rope - reach_of(less(end, start))) * HALF;
            m = {start[0] + a[0] * h, start[1] + a[1] * h, start[2] + h * a[2]};
        } else {
            const Vec& low = f.start > f.end ? end : start;
            m = {low[0] + a[0] * rope, low[1] + a[1] * rope, low[2] + rope * a[2]};
            total = reach_of(less(m, start)) + reach_of(less(end, m));
        }
        const float first = reach_of(less(m, start)), second = reach_of(less(end, m));
        Joint* j = s.joints.data();
        j[0].position = start;
        j[0].length = first;
        j[1].position = m;
        j[1].length = second;
        j[2].position = end;
        j[2].length = ZERO;
        float stretch = ONE, u = ZERO;
        if (uv) {
            const float k = unit(record);
            stretch = repeat * k;
            u = repeat * (uv_base == 1 ? k * -ZERO : ZERO);
        }
        const float div = (float)division;
        const float u1 = uv ? first * stretch + u : u + first / total;
        const float u2 = uv ? second * stretch + u1 : u1 + second / total;
        const float us[] = {u, u1, u2};
        for (int at = 0; at < 3; ++at) {
            j[at].tangent = a;
            j[at].u = repeated ? us[at] * div : us[at];
        }
        s.count = 3;
    }
    void recolored(Joint* joints, uint32_t n, float first, float share, const Constants& c) const {
        if (!n || !placed) return;
        const float div = (float)division, far = joints[n - 1].length, k = far < c.small ? c.large : ONE / far;
        const uint32_t c1 = place_index(division, color_ratios[0]), c2 = place_index(division, color_ratios[1]);
        for (uint32_t at = 0; at < n; ++at)
            joints[at].color = place_color(((share - first) * (k * joints[at].length) + first) * div, colors, c1, c2);
    }
    void sever(const Constants& c, const Record& record, Slot& s, const Vec& start, const Vec& end,
               Random& random) const {
        s.flags |= 2;
        s.gravity = drawn_span(random, gravity);
        s.coef = drawn_span(random, coef);
        s.smooth = drawn_span(random, smooth);
        float share = drawn_span(random, ratio);
        const uint32_t count = division + 1;
        if (count < 5) {
            share = share > HALF ? ONE : ZERO;
            s.parts = share == ONE ? std::array<uint32_t, 2>{count, 0} : std::array<uint32_t, 2>{0, count};
        } else {
            const uint32_t t = (uint32_t)(int64_t)(share * (float)count), most = division - 1;
            const uint32_t first = t < 2 ? 2 : t < most ? t : most;
            s.parts = {first, count - first};
        }
        s.ratio = share;
        s.count = 0;
        const Vec d = less(end, start);
        const float reach = reach_of(d), k = reach < c.epsilon ? ONE : ONE / reach;
        const Vec n{k * d[0], k * d[1], k * d[2]};
        const float proj = n[2] * d[2] + (n[1] * d[1] + n[0] * d[0]), rest = ONE - share;
        Vec a, b;
        for (int j = 0; j < 3; ++j) {
            const float along = n[j] * proj;
            a[j] = share * along + start[j];
            b[j] = end[j] - rest * along;
        }
        s.lines = {line3(start, a), line3(end, b)};
        Joint* first = s.joints.data();
        Joint* second = first + s.parts[0];
        bend(c, first, s.parts[0], s.smooth, s.lines[0]);
        bend(c, second, s.parts[1], s.smooth, s.lines[1]);
        float u0 = ZERO, u1 = ONE;
        if (repeated) {
            u1 = (float)division;
        } else if (uv) {
            const float u = unit(record);
            u0 = repeat * (uv_base == 1 ? u * -proj : ZERO);
            u1 = proj * (repeat * u) + u0;
        }
        const float middle = (u1 - u0) * share + u0;
        spread_u(c, first, s.parts[0], u0, middle);
        spread_u(c, second, s.parts[1], u1, middle);
        recolored(first, s.parts[0], ZERO, share, c);
        recolored(second, s.parts[1], ONE, share, c);
    }
    static void pulled_in(const Constants& c, const Vec& a, Vec& b, float rest) {
        const Vec v = less(b, a);
        const float reach = reach_of(v), k = ONE / reach, over = reach - rest, e = ZERO > over ? ZERO : over;
        const Vec dir = reach > c.small ? Vec{v[0] * k, v[1] * k, v[2] * k} : ORIGIN;
        b = {b[0] - dir[0] * e, b[1] - dir[1] * e, b[2] - dir[2] * e};
    }
    void stepped(const Constants& c, Line& line, const Slot& s, float rest, float dt) const {
        const float damp = s.coef * (squared ? s.coef : ONE);
        const Vec old1 = line[1].at, old2 = line[2].at;
        for (int at = 1; at < 3; ++at) {
            Point& p = line[at];
            for (int j = 0; j < 3; ++j) {
                p.speed[j] = damp * p.speed[j] + dt * (s.gravity * fall[j]);
                p.at[j] = p.at[j] + dt * p.speed[j];
            }
        }
        pulled_in(c, line[0].at, line[1].at, rest * HALF);
        pulled_in(c, line[1].at, line[2].at, rest * HALF);
        const float inverse = ONE / dt;
        for (int j = 0; j < 3; ++j) {
            line[1].speed[j] = inverse * (line[1].at[j] - old1[j]);
            line[2].speed[j] = inverse * (line[2].at[j] - old2[j]);
        }
    }
    void fell(const Constants& c, const Context& context, const Record& record, Slot& s, const Vec& start,
              const Vec& end) const {
        const float rope = record.size[1] * record.sizeFix[1];
        const Vec anchors[] = {start, end};
        const float shares[] = {s.ratio, ONE - s.ratio};
        for (int h = 0; h < 2; ++h) {
            Line& line = s.lines[h];
            line[0] = {anchors[h], ORIGIN};
            const float rest = rope * shares[h];
            if (coarse > context.delta)
                stepped(c, line, s, rest, context.delta);
            else
                for (int64_t at = 0; at < context.frames; ++at) stepped(c, line, s, rest, c.second);
            Joint* joints = s.joints.data() + (h ? s.parts[0] : 0);
            const uint32_t n = s.parts[h];
            bend(c, joints, n, s.smooth, line);
            if (uv && n) {
                const float x = unit(record) * repeat;
                joints[n - 1].u = (h ? -x : x) * joints[n - 1].length + joints[0].u;
            }
            if (n) spread_u(c, joints, n, joints[0].u, joints[n - 1].u);
            recolored(joints, n, (float)h, s.ratio, c);
        }
    }
    void begin(Record& record, Slot& s, Random& random) const {
        s.flags = front;
        record.sizeScalar = ONE;
        record.size[0] = within(random, width);
        record.size[1] = within(random, length);
        record.rotation = ORIGIN;
        s.count = s.held = 0;
        s.parts = {0, 0};
        s.endure = 0;
        s.reach = ZERO;
        if (cutoff) {
            s.endure = random.next() % ((uint32_t)endure[1] + 1u) + (uint32_t)endure[0];
            s.reach = drawn_span(random, reach);
        }
        s.turn = within(random, turn) * per_degree * half_turn;
        const uint32_t c1 = place_index(division, color_ratios[0]), c2 = place_index(division, color_ratios[1]);
        const uint32_t s1 = place_index(division, scale_ratios[0]), s2 = place_index(division, scale_ratios[1]);
        for (uint32_t at = 0; at <= division; ++at) {
            Joint& joint = s.joints[at];
            joint = Joint{};
            joint.color = placed ? place_color((float)at, colors, c1, c2) : 0xffffffffu;
            joint.scale = scaled ? place_scale(at, scales, s1, s2) : ONE;
        }
    }
    void pulled(const Constants& c, const Context& context, const Record& record, Slot& s, const Vec& start,
                Random& random) const {
        const Vec& end = s.terminal;
        const uint32_t count = division + 1;
        const float reach = reach_of(less(end, start)), rope = record.size[1] * record.sizeFix[1];
        if (fixed ? count > 2 : count >= 3 && !(reach >= rope)) {
            const Vec& a = axes[(size_t)axis];
            const Frame f = framed(c, start, end, a);
            if (flat > f.wide[2] * f.wide[2] + (f.wide[0] * f.wide[0] + f.wide[1] * f.wide[1]))
                sag(record, s, f, a, rope, start, end);
            else
                hang(c, record, s, f, a, rope, start, end);
            s.held = 0;
            return;
        }
        if (cutoff) s.held = reach >= rope + s.reach ? s.held + (uint32_t)context.frames : 0;
        if (s.held > s.endure) {
            sever(c, record, s, start, end, random);
            return;
        }
        s.lines[0] = line3(start, end);
        s.count = count;
        bend(c, s.joints.data(), count, s.smooth, s.lines[0]);
        float u0 = ZERO, u1 = ONE;
        if (repeated) {
            u1 = (float)division;
        } else if (uv) {
            const float u = unit(record);
            u0 = repeat * (uv_base == 1 ? u * -reach : ZERO);
            u1 = reach * (repeat * u) + u0;
        }
        spread_u(c, s.joints.data(), count, u0, u1);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Slot& s = slots[slot];
        Random random = engine.random(*this, record.spawnNo);
        if (!placed)
            tint(record, random);
        else if (!record.assignedColor)
            record.color = {0xff, 0xff, 0xff, 0xff};
        const float by = engine.cloud_scale(record);
        record.sizeFix = {by * scale, by * scale};
        if (record.start) begin(record, s, random);
        Vec start;
        if (world) {
            start = {context.mirror ? -initial[0] : initial[0], initial[1], initial[2]};
        } else {
            const Mat& m = record.transform;
            const Vec w = record.world();
            for (int j = 0; j < 3; ++j)
                start[j] = ((initial[0] * m[j] + initial[1] * m[4 + j]) + initial[2] * m[8 + j]) + w[j];
        }
        if (!shaped) {
            s.shape = ORIGIN;
        } else if (record.start) {
            Random placing = salted(shape_salt, engine.seed, engine.state, record.spawnNo);
            s.shape = shape.made(engine, placing, context);
        }
        const Vec p = added(terminal, s.shape);
        const Mat* j = engine.joint(*this);
        s.terminal = point(j ? *j : context.final, j && context.mirror ? -p[0] : p[0], p[1], p[2]);
        if (s.flags & 2)
            fell(engine.constants, context, record, s, start, s.terminal);
        else
            pulled(engine.constants, context, record, s, start, random);
    }
};

struct Lightning : Tinted {
    struct Point {
        Vec dir{}, local{}, position{}, tangent{};
        float fade = ZERO, segment = ZERO, u = ZERO, speed = ZERO, travel = ZERO;
    };
    struct Joint {
        Vec position{}, tangent{};
        float cumulative = ZERO, u = ZERO, scale = ZERO;
        uint32_t color = 0;
    };
    struct Slot {
        uint32_t count = 0, active = 0;
        float speed = ZERO, coef = ZERO, length = ZERO, total = ZERO;
        Vec rotation{}, direction{}, start{}, shape{};
        Mat follow{};
        std::vector<Joint> joints;
        std::vector<Point> points;
    };
    std::array<Pair, 3> section_scales, sub_scales, widths, turns;
    Mat target{};
    bool named = false, jointed = false;
    Range sections, subsections;
    Pair width, speed, coef, ring_radius, ring_start, ring_range, attract_at, attract_angle, attract_rate;
    Vec position;
    int64_t shape, appear, vanish, order;
    uint32_t buffer;
    float edge, edge_rate, repeat, per_degree, half_turn, flip, flip_w, floor, share, scale = ONE;
    bool shaped, circle, halving, attracted, fade_edge, repeated, loose_position, loose_size, auto_scale, front;
    Shape initial;
    uint32_t initial_salt;
    std::vector<Slot> slots;

    Lightning(const Values& values, const Values& extras, size_t total)
        : Tinted(values), shape(values.integer("shape")), appear(values.integer("appear")),
          vanish(values.integer("vanish")),
          order(values.integer("order")), buffer((uint32_t)values.integer("buffer")),
          per_degree(extras.real("per_degree")), half_turn(extras.real("half_turn")), flip(extras.real("flip")),
          flip_w(extras.real("flip_w")), floor(extras.real("floor")), share(extras.real("share")),
          shaped(values.on("shaped")), circle(values.on("circle")), halving(values.on("halving")),
          attracted(values.on("attracted")), fade_edge(values.on("fade_edge")),
          repeated(values.on("repeated")),
          loose_position(values.on("loose_position")), loose_size(values.on("loose_size")),
          auto_scale(values.on("auto_scale")), front(values.on("front")),
          initial(Values{extras.entry("initial")}, extras),
          initial_salt((uint32_t)extras.integer("initial_salt")), slots(total) {
        keep_assigned = extras.on("keep_assigned");
        read(values);
        for (Slot& slot : slots) {
            slot.points.resize(buffer);
            slot.joints.resize(buffer + (fade_edge ? 2 : 0));
        }
    }
    void read(const Values& values) {
        const char* const names[] = {"section_sin", "section_cos", "section_height", "sub_sin", "sub_cos", "sub_height",
                                     "head_width", "middle_width", "tail_width", "turn_x", "turn_y", "turn_z"};
        for (int at = 0; at < 3; ++at) {
            section_scales[at] = values.span(names[at]);
            if (!halving) sub_scales[at] = values.span(names[3 + at]);
            widths[at] = values.span(names[6 + at]);
            turns[at] = values.span(names[9 + at]);
        }
        sections = values.range("sections");
        if (!halving) subsections = values.range("subsections");
        width = values.span("width");
        ring_radius = values.span("ring_radius");
        ring_start = values.span("ring_start");
        ring_range = values.span("ring_range");
        attract_at = values.span("attract_at");
        attract_angle = values.span("attract_angle");
        attract_rate = values.span("attract_rate");
        speed = values.span("speed");
        coef = values.span("coef");
        position = values.vector("position");
        edge = values.real("edge");
        edge_rate = values.real("edge_rate");
        repeat = values.real("repeat");
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        Tinted::update(engine, context, held);
        read(Values{held});
        scale = row_scale(context.final);
        named = engine.named[index];
        jointed = engine.joint(*this) != nullptr;
        if (jointed) target = *engine.joint(*this);
    }
    const Mat& anchor(const Record& record, const Slot& s) const { return jointed ? s.follow : record.transform; }
    Point& placed(Slot& s, uint32_t at) const {
        if (at >= buffer)
            throw Fault{"a lightning of more points than its division buffer makes the game write past it"};
        return s.points[at];
    }
    uint32_t span(Random& random, Slot& s, uint32_t base, const Vec& from, const Vec& to, const Pair& ends,
                  float least) const {
        const Vec e = less(to, from);
        const float reach = reach_of(e), k = reach < least ? ONE : ONE / reach;
        const uint32_t count = divided(random, subsections);
        const Quat q = toward_y({e[0] * k, e[1] * k, e[2] * k}, flip, flip_w);
        if (count >= 2) {
            const float step = ONE / (float)count, seg = reach_of({e[0] * step, e[1] * step, e[2] * step});
            for (uint32_t i = 1; i < count; ++i) {
                const float t = step * (float)i, z = from[2] + e[2] * t;
                const Vec j = jitter(random, seg, q, sub_scales, auto_scale, least);
                Point& p = placed(s, base + i);
                p.position = {from[0] + e[0] * t + j[0], from[1] + e[1] * t + j[1], z + j[2]};
                p.fade = within(random, widths[1]);
            }
        }
        Point& p = placed(s, base + count);
        p.position = to;
        p.fade = within(random, ends);
        return base + count;
    }
    std::array<Vec, 2> line(const Record& record, Slot& s, float least) const {
        const Vec& at = s.start;
        const Vec start = point(loose_position ? normal_rows(anchor(record, s), least) : anchor(record, s), at[0],
                                at[1], at[2]);
        const Vec end = point(record.transform, record.position[0], record.position[1], record.position[2]);
        const Vec d = less(end, start);
        s.length = reach_of(d);
        const float k = s.length < least ? ONE : ONE / s.length;
        s.direction = {d[0] * k, d[1] * k, d[2] * k};
        return {start, end};
    }
    std::pair<Pair, Vec> attract(Random& random, const Quat& q) const {
        const float at = within(random, attract_at);
        const float angle = within(random, attract_angle) * per_degree * half_turn * HALF;
        const float rate = within(random, attract_rate), sine = sine_of(angle);
        return {{at, rate}, rotated(q, rotated({ZERO * sine, sine, ZERO * sine, cosine_of(angle)}, {ZERO, ZERO, ONE}))};
    }
    void build(const Engine& engine, const Record& record, Slot& s, Random& random) const {
        const float least = engine.constants.epsilon;
        const uint32_t count = divided(random, sections);
        const auto [start, end] = line(record, s, least);
        const Vec d = less(end, start);
        Point& head = placed(s, 0);
        head.position = start;
        head.fade = within(random, widths[0]);
        const Quat q = toward_y({-s.direction[0], -s.direction[1], -s.direction[2]}, flip, flip_w);
        uint32_t base = 0;
        Vec from = start;
        if (count >= 2) {
            const float step = ONE / (float)count, seg = reach_of({d[0] * step, d[1] * step, d[2] * step});
            for (uint32_t i = 1; i < count; ++i) {
                const float t = (float)i * step;
                const Vec j = jitter(random, seg, q, section_scales, auto_scale, least);
                const Vec to{start[0] + t * d[0] + j[0], start[1] + t * d[1] + j[1], start[2] + t * d[2] + j[2]};
                base = span(random, s, base, from, to, widths[1], least);
                from = to;
            }
        }
        close(random, s, base, from, start, end, least);
    }
    void close(Random& random, Slot& s, uint32_t base, const Vec& from, const Vec& start, const Vec& end,
               float least) const {
        const uint32_t last = span(random, s, base, from, end, widths[2], least);
        if (!last) throw Fault{"a lightning of one point makes the game read past its points"};
        s.count = last + 1;
        s.active = 0;
        settle(s, start, less(end, start), least);
    }
    void curve(const Engine& engine, const Record& record, Slot& s, Random& random) const {
        const float least = engine.constants.epsilon;
        const uint32_t count = divided(random, sections);
        const auto [start, end] = line(record, s, least);
        const Vec d = less(end, start);
        Point& head = placed(s, 0);
        head.position = start;
        head.fade = within(random, widths[0]);
        const auto [pulls, o] = attract(random, toward_y({-s.direction[0], -s.direction[1], -s.direction[2]}, flip,
                                                         flip_w));
        uint32_t base = 0;
        Vec from = start;
        if (count >= 2) {
            const float step = ONE / (float)count;
            Vec before, after, last = start;
            for (int j = 0; j < 3; ++j) {
                const float pull = start[j] + pulls[0] * d[j] + pulls[1] * o[j] * s.length * HALF;
                before[j] = (start[j] + start[j]) - pull;
                after[j] = (end[j] + end[j]) - pull;
            }
            for (uint32_t i = 1; i < count; ++i) {
                const Vec at = catmull((float)i * step, before, start, end, after), chord = less(at, last);
                const float reach = reach_of(chord), k = reach < least ? ONE : ONE / reach;
                const Quat q = toward_y({chord[0] * k, chord[1] * k, chord[2] * k}, flip, flip_w);
                const Vec to = added(at, jitter(random, reach, q, section_scales, auto_scale, least));
                base = span(random, s, base, from, to, widths[1], least);
                from = to;
                last = at;
            }
        }
        close(random, s, base, from, start, end, least);
    }
    void halve(Random& random, Slot& s, uint32_t index, uint32_t half, const Vec& a, const Vec& b, float least) const {
        const Vec e = less(b, a);
        const float reach = reach_of(e), k = reach < least ? ONE : ONE / reach;
        const Quat q = toward_y({-e[0] * k, -e[1] * k, -e[2] * k}, flip, flip_w);
        Vec pull{};
        if (attracted && buffer >> 1 == index) {
            const auto [pulls, o] = attract(random, q);
            for (int at = 0; at < 3; ++at) pull[at] = e[at] * pulls[0] + reach * (pulls[1] * o[at]);
        }
        const Vec j = jitter(random, reach, q, section_scales, auto_scale, least);
        const Vec mid{pull[0] + (e[0] * HALF + a[0] + j[0]), pull[1] + (e[1] * HALF + a[1] + j[1]),
                      pull[2] + (e[2] * HALF + a[2] + j[2])};
        Point& p = placed(s, index);
        p.position = mid;
        p.fade = within(random, widths[1]);
        if (half < 2) return;
        half >>= 1;
        halve(random, s, index - half, half, a, mid, least);
        halve(random, s, index + half, half, mid, b, least);
    }
    void split(const Engine& engine, const Record& record, Slot& s, Random& random) const {
        const float least = engine.constants.epsilon;
        const auto [start, end] = line(record, s, least);
        const uint32_t levels = ::ranged(random.next(), sections[0], sections[1] - sections[0] + 1);
        const uint32_t count = levels >= 32 ? 1 : (1u << levels) + 1;
        if (count == 1) throw Fault{"a lightning of one point makes the game read past its points"};
        Point& head = placed(s, 0);
        head.position = start;
        head.fade = within(random, widths[0]);
        Point& tail = placed(s, count - 1);
        tail.position = end;
        tail.fade = within(random, widths[2]);
        s.count = count;
        if (count > 2) halve(random, s, count >> 1, count >> 1, start, end, least);
        settle(s, start, less(end, start), least);
    }
    static void settle(Slot& s, const Vec& start, const Vec& d, float least) {
        const float step = ONE / (float)(s.count - 1);
        for (uint32_t i = 0; i < s.count; ++i) {
            Point& p = s.points[i];
            const float t = step * (float)i;
            p.local = less(p.position, {start[0] + t * d[0], start[1] + t * d[1], start[2] + d[2] * t});
            const float reach = reach_of(p.local), kp = reach < least ? ONE : ONE / reach;
            p.dir = {p.local[0] * kp, p.local[1] * kp, kp * p.local[2]};
        }
    }
    uint32_t arc(Random& random, Slot& s, uint32_t base, const Vec& from, const Vec& to, float least) const {
        const Vec e = less(to, from);
        const float reach = reach_of(e), k = reach < least ? ONE : ONE / reach;
        const Vec n{e[0] * k, e[1] * k, e[2] * k};
        const uint32_t count = divided(random, subsections);
        const Quat q = toward_y(n, flip, flip_w);
        if (count >= 2) {
            const float step = ONE / (float)count;
            for (uint32_t i = 1; i < count; ++i) {
                const float t = (float)i * step, z = from[2] + t * e[2];
                const Vec j = jitter(random, reach, q, sub_scales, auto_scale, least);
                Point& p = placed(s, base + i);
                p.local = {from[0] + e[0] * t + j[0], from[1] + e[1] * t + j[1], z + j[2]};
                p.dir = across(p.local, from, n, least);
                p.fade = within(random, widths[1]);
            }
        }
        return base + count;
    }
    void ring(const Engine& engine, const Record& record, Slot& s, Random& random) const {
        const float least = engine.constants.epsilon;
        const uint32_t count = divided(random, sections) + 1;
        const float radius = within(random, ring_radius), range = within(random, ring_range);
        const float step = ONE / ((float)count + -ONE), start = within(random, ring_start);
        const auto spot = [&](uint32_t i) {
            const float a = (range * (float)i * step + start) * per_degree * half_turn;
            return Vec{radius * cosine_of(a), radius * ZERO, radius * sine_of(a)};
        };
        const auto chord = [&](uint32_t i) {
            const Vec d = less(spot(i), spot(i - 1));
            const float reach = reach_of(d), k = reach < least ? ONE : ONE / reach;
            return std::pair<Vec, float>{{d[0] * k, k * d[1], d[2] * k}, reach};
        };
        const auto [n0, reach0] = chord(1);
        const Vec head = added(spot(0), jitter(random, reach0, toward_y(n0, flip, flip_w), section_scales, auto_scale,
                                               least));
        Point& first = placed(s, 0);
        first.local = head;
        first.dir = across(head, spot(0), n0, least);
        first.fade = within(random, widths[0]);
        uint32_t base = 0;
        Vec from = head;
        for (uint32_t i = 1; count - 2 <= 0xfffffffdu && i < std::max<uint32_t>(count, 2); ++i) {
            const auto [n, reach] = chord(i);
            const Vec j = jitter(random, reach, toward_y(n, flip, flip_w), section_scales, auto_scale, least);
            const bool last = i == count - 1;
            const Vec to = last && !circle ? s.points[0].local : added(spot(i), j);
            base = arc(random, s, base, from, to, least);
            Point& p = placed(s, base);
            p.local = to;
            p.dir = last ? s.points[0].dir : across(to, spot(i), n, least);
            p.fade = within(random, last ? widths[2] : widths[1]);
            from = to;
        }
        if (!base) throw Fault{"a lightning of one point makes the game read past its points"};
        s.count = base + 1;
        s.active = 0;
        encircle(record, s, least);
    }
    void encircle(const Record& record, Slot& s, float least) const {
        Mat m = normal_rows(record.transform, least);
        std::fill(m.begin() + 12, m.end(), ZERO);
        const Mat t = turned(rotation_matrix(s.rotation, order), m);
        const Vec at = record.world();
        for (uint32_t i = 0; i < s.count; ++i) {
            const Vec v = point(t, s.points[i].local[0], s.points[i].local[1], s.points[i].local[2]);
            s.points[i].position = {at[0] + scale * v[0], at[1] + scale * v[1], scale * v[2] + at[2]};
        }
    }
    static Vec halfway(const Vec& a, const Vec& b) {
        return {a[0] + (b[0] - a[0]) * HALF, a[1] + (b[1] - a[1]) * HALF, a[2] + (b[2] - a[2]) * HALF};
    }
    void lay(Slot& s, float least) const {
        std::vector<Point>& p = s.points;
        const uint32_t last = s.count - 1;
        const Vec d = less(p[1].position, p[0].position);
        float sum = reach_of(d);
        const float k = sum < least ? ONE : ONE / sum;
        Vec before{d[0] * k, d[1] * k, d[2] * k};
        p[0].tangent = before;
        p[0].segment = p[0].u = ZERO;
        for (uint32_t i = 1; i < last; ++i) {
            const Vec e = less(p[i + 1].position, p[i].position);
            const float reach = reach_of(e), ke = reach < least ? ONE : ONE / reach;
            const Vec next{e[0] * ke, e[1] * ke, e[2] * ke};
            p[i].segment = std::sqrt(apart(p[i].position, p[i - 1].position));
            p[i].u = sum;
            p[i].tangent = halfway(before, next);
            sum = sum + reach;
            before = next;
        }
        p[last].segment = std::sqrt(apart(p[last].position, p[last - 1].position));
        p[last].u = sum;
        p[last].tangent = before;
        s.total = sum;
        const float reach = sum * share;
        float run = ZERO;
        for (uint32_t i = 1; i < s.count; ++i) {
            run = run + p[i].segment;
            if (run >= reach) break;
            p[i].fade = (p[i].fade - p[0].fade) * (run / reach) + p[0].fade;
        }
        run = ZERO;
        for (uint32_t i = s.count - 2; i >= 1; --i) {
            run = run + p[i].segment;
            if (run >= reach) break;
            p[i].fade = (p[i].fade - p[last].fade) * (run / reach) + p[last].fade;
        }
        float stretch = least < sum ? ONE / sum : ZERO;
        if (repeated) stretch = stretch * repeat;
        for (uint32_t i = 0; i < s.count; ++i) p[i].u = stretch * p[i].u;
    }
    void begin(const Engine& engine, Record& record, Slot& s, Random& random, const Context& context) {
        record.sizeScalar = ONE;
        record.size[0] = within(random, width);
        record.size[1] = ONE;
        const float by = engine.cloud_scale(record);
        record.sizeFix = loose_size ? Pair{ONE, ONE} : Pair{scale * by, scale * by};
        record.rotation = ORIGIN;
        for (int axis = 0; axis < 3; ++axis) s.rotation[axis] = within(random, turns[axis]) * per_degree * half_turn;
        s.speed = within(random, speed);
        const float kept = within(random, coef);
        s.coef = kept > ZERO ? kept : ZERO;
        s.count = s.active = 0;
        Random placing = salted(initial_salt, engine.seed, engine.state, record.spawnNo);
        s.shape = shaped ? initial.made(engine, placing, context) : ORIGIN;
        s.start = added(s.shape, position);
        if (shape == 1)
            ring(engine, record, s, random);
        else if (halving)
            split(engine, record, s, random);
        else if (attracted)
            curve(engine, record, s, random);
        else
            build(engine, record, s, random);
        for (uint32_t i = 0; i < s.count; ++i) {
            s.joints[i].color = 0xffffffffu;
            s.joints[i].scale = ONE;
            s.points[i].speed = s.speed;
            s.points[i].travel = ZERO;
        }
        lay(s, engine.constants.epsilon);
    }
    Quat arc_between(const Vec& from, const Vec& to, const Constants& c) const {
        const float dot = to[2] * from[2] + (from[0] * to[0] + from[1] * to[1]);
        if (flip > dot) {
            const Vec u = c.least > std::fabs(from[0]) ? AXIS_X : c.least > std::fabs(from[1]) ? AXIS_Y : Vec{0, 0, 1};
            const Vec a{from[1] * u[2] - u[1] * from[2], from[2] * u[0] - from[0] * u[2],
                        from[0] * u[1] - from[1] * u[0]};
            const float reach = reach_of(a), k = reach < c.epsilon ? ONE : ONE / reach;
            return {a[0] * k, a[1] * k, a[2] * k, flip_w};
        }
        const float s = std::sqrt((dot + ONE) + (dot + ONE)), k = ONE / s;
        return {(from[1] * to[2] - from[2] * to[1]) * k, (from[2] * to[0] - from[0] * to[2]) * k,
                (from[0] * to[1] - from[1] * to[0]) * k, s * HALF};
    }
    void follow(const Constants& c, const Record& record, Slot& s) const {
        const Mat m = loose_position ? normal_rows(anchor(record, s), c.epsilon) : anchor(record, s);
        const Vec start = point(turned(rotation_matrix(s.rotation, order), m), s.start[0], s.start[1], s.start[2]);
        const Vec end = placed_point(record.transform, record, record.position), d = less(end, start);
        const float reach = reach_of(d), stretch = reach / s.length, k = reach < c.epsilon ? ONE : ONE / reach;
        const Vec n{d[0] * k, d[1] * k, d[2] * k};
        const Quat q = arc_between(s.direction, n, c);
        const uint32_t last = s.count - 1;
        const float step = ONE / (float)last;
        for (uint32_t i = 1; i < last; ++i) {
            Point& p = s.points[i];
            const float t = (float)i * step;
            const Vec r = rotated(q, p.local);
            p.position = {start[0] + t * d[0] + r[0] * stretch, start[1] + t * d[1] + r[1] * stretch,
                          start[2] + t * d[2] + r[2] * stretch};
            p.dir = across(p.position, start, n, c.epsilon);
        }
        s.points[0].position = start;
        s.points[last].position = end;
    }
    void measure(Slot& s, float least) const {
        std::vector<Point>& p = s.points;
        const uint32_t last = s.count - 1;
        const Vec d = less(p[1].position, p[0].position);
        float sum = reach_of(d);
        const float k = sum < least ? ONE : ONE / sum;
        Vec before{d[0] * k, d[1] * k, d[2] * k};
        p[0].segment = ZERO;
        p[0].tangent = before;
        for (uint32_t i = 1; i < last; ++i) {
            const Vec next = less(p[i + 1].position, p[i].position);
            p[i].segment = std::sqrt(apart(p[i].position, p[i - 1].position));
            p[i].tangent = halfway(before, next);
            sum = sum + p[i].segment;
            before = next;
        }
        p[last].segment = std::sqrt(apart(p[last].position, p[last - 1].position));
        p[last].tangent = before;
        s.total = sum;
    }
    static Vec moved(const Point& p) {
        return {p.travel * p.dir[0] + p.position[0], p.travel * p.dir[1] + p.position[1],
                p.travel * p.dir[2] + p.position[2]};
    }
    static void take(Joint& j, const Point& p, const Vec& at) {
        j.position = at;
        j.tangent = p.tangent;
        j.scale = p.fade;
        j.u = p.u;
    }
    static void cut(Joint& j, const Point& from, const Point& to, float t) {
        const Vec a = moved(from), b = moved(to);
        take(j, from, {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])});
        for (int lane = 0; lane < 3; ++lane)
            j.tangent[lane] = from.tangent[lane] + t * (to.tangent[lane] - from.tangent[lane]);
        j.scale = (to.fade - from.fade) * t + from.fade;
        j.u = from.u + (to.u - from.u) * t;
    }
    void fill(Slot& s, uint32_t from, uint32_t to, uint32_t shift, float steps) const {
        const float kept = s.coef > ZERO ? power_of(s.coef, steps) : ZERO;
        for (uint32_t i = from; i < to; ++i) {
            Point& p = s.points[i + shift];
            p.travel = p.speed * steps + p.travel;
            p.speed = p.speed * kept;
            take(s.joints[i], p, moved(p));
        }
    }
    void grow(Slot& s, float alpha, float steps, float least) const {
        const std::vector<Point>& p = s.points;
        const float target = alpha * s.total;
        float run = ZERO;
        uint32_t at = s.count - 1;
        bool found = false;
        for (uint32_t i = 1; i < s.count && !found; ++i) {
            const float next = run + p[i].segment;
            found = next + -least >= target;
            if (found) at = i; else run = next;
        }
        if (found) cut(s.joints[at], p[at - 1], p[at], (target - run) / p[at].segment);
        else take(s.joints[at], p[at], p[at].position);
        s.active = at + 1;
        fill(s, 0, at, 0, steps);
    }
    void shrink(Slot& s, float alpha, float steps, float least) const {
        const std::vector<Point>& p = s.points;
        const float target = alpha * s.total;
        float run = ZERO;
        uint32_t at = 0;
        for (uint32_t i = s.count - 1; i >= 1 && !at; --i) {
            const float before = run;
            run = run + p[i].segment;
            if (!(run + -least > target)) continue;
            cut(s.joints[0], p[i], p[i - 1], (target - before) / p[i].segment);
            at = i;
        }
        if (!at) take(s.joints[0], p[0], p[0].position);
        const uint32_t shift = at ? at - 1 : 0;
        s.active = s.count - shift;
        fill(s, 1, s.active, shift, steps);
    }
    bool reveal(const Record& record, Slot& s, float steps, float least) const {
        const int64_t type = record.phase == 8 ? vanish : appear;
        if (record.phase == 2 && (appear == 1 || appear == 2)) s.active = 0;
        if (record.phase == 5 || record.phase == 6 || ((record.phase == 2 || record.phase == 3 || record.phase == 8)
                                                       && type == 0)) {
            s.active = s.count;
            fill(s, 0, s.count, 0, steps);
        }
        if ((record.phase != 3 && record.phase != 8) || (type != 1 && type != 2)) return false;
        const float alpha = (float)record.alpha / WHITE;
        if (!(ONE > alpha)) {
            s.active = s.count;
            fill(s, 0, s.count, 0, steps);
        } else if (record.phase == 3) {
            grow(s, alpha, steps, least);
        } else {
            shrink(s, alpha, steps, least);
        }
        return type == 2;
    }
    void dim(Joint& j, float ratio) const {
        const uint32_t alpha = byte_of((float)(j.color >> 24) * power_of(ratio, edge_rate));
        j.color = (j.color & 0x00ffffffu) | alpha << 24;
    }
    static void mix(Joint& out, const Joint& a, const Joint& b, float t) {
        for (int lane = 0; lane < 3; ++lane) {
            out.position[lane] = a.position[lane] + t * (b.position[lane] - a.position[lane]);
            out.tangent[lane] = a.tangent[lane] + t * (b.tangent[lane] - a.tangent[lane]);
        }
        uint32_t color = 0;
        for (int lane = 0; lane < 4; ++lane) {
            const float low = (float)(uint8_t)(a.color >> 8 * lane), high = (float)(uint8_t)(b.color >> 8 * lane);
            color |= (uint32_t)byte_of(low + t * (high - low)) << 8 * lane;
        }
        out.color = color;
        out.scale = (b.scale - a.scale) * t + a.scale;
        out.u = (b.u - a.u) * t + a.u;
    }
    void soften(Slot& s, float least) const {
        std::vector<Joint>& j = s.joints;
        const uint32_t n = s.active;
        float sum = ZERO;
        for (uint32_t i = 0; i + 1 < n; ++i) {
            j[i].color = 0xffffffffu;
            j[i].cumulative = sum;
            sum = sum + std::sqrt(apart(j[i + 1].position, j[i].position));
        }
        j[n - 1].color = 0xffffffffu;
        j[n - 1].cumulative = sum;
        const float reach = sum * HALF * edge;
        if (least > reach) {
            j[0].color &= 0x00ffffffu;
            j[n - 1].color &= 0x00ffffffu;
            return;
        }
        uint32_t at = n - 1;
        for (uint32_t i = 1; i + 1 < n && at == n - 1; ++i)
            if (j[i].cumulative > reach) at = i;
        for (uint32_t i = n; i > at; --i) j[i] = j[i - 1];
        const float inverse = ONE / reach;
        for (uint32_t i = 0; i < at; ++i) dim(j[i], inverse * j[i].cumulative);
        const float low = j[at - 1].cumulative, high = j[at + 1].cumulative, t = (reach - low) / (high - low);
        mix(j[at], j[at - 1], j[at + 1], t);
        j[at].cumulative = (high - low) * t + low;
        uint32_t from = 0;
        for (uint32_t i = n - 1; i >= 1 && !from; --i)
            if (sum - j[i].cumulative > reach + -least) from = i + 1;
        if (!from) throw Fault{"a lightning edge fade past its middle makes the game run past its joints"};
        for (uint32_t i = n; i >= from; --i) dim(j[i], inverse * (sum - j[i].cumulative));
        for (uint32_t i = n; i >= from; --i) j[i + 1] = j[i];
        const float kept = j[from].cumulative, near = j[from - 1].cumulative;
        mix(j[from], j[from - 1], j[from + 1], ((sum - reach) - near) / (j[from + 1].cumulative - near));
        j[from].cumulative = kept;
        s.active = n + 2;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Slot& s = slots[slot];
        const Constants& c = engine.constants;
        if (named && !engine.parent)
            throw Fault{"a lightning that follows a joint without ParentOptions makes the game read a null particle "
                        "block"};
        if (named)
            s.follow = record.start ? target
                                    : Parent::blended(engine, s.follow, target,
                                                      static_cast<const Parent*>(engine.parent)->inherited(slot));
        Random random = engine.random(*this, record.spawnNo);
        tint(record, random);
        if (!record.start) {
            const float by = engine.cloud_scale(record);
            record.sizeFix = loose_size ? Pair{ONE, ONE} : Pair{scale * by, scale * by};
        } else {
            begin(engine, record, s, random, context);
        }
        if (shape == 1) {
            encircle(record, s, c.epsilon);
        } else {
            if (s.length < floor) return;
            follow(c, record, s);
        }
        measure(s, c.epsilon);
        record.opaque = reveal(record, s, context.delta * c.rate, c.epsilon);
        if (record.opaque) record.alpha = 0xff;
        if (s.active > 1 && fade_edge) soften(s, c.epsilon);
    }
};

Mat bolt_rotation(const Mat& t, float least) {
    Mat out{};
    for (size_t row = 0; row < 3; ++row) {
        const float size = std::sqrt(t[row * 4 + 2] * t[row * 4 + 2] +
                                     (t[row * 4] * t[row * 4] + t[row * 4 + 1] * t[row * 4 + 1]));
        const float k = size < least ? ONE : ONE / size;
        for (size_t lane = 0; lane < 3; ++lane) out[row * 4 + lane] = t[row * 4 + lane] * k;
    }
    return out;
}

float lane_length(const float* q) { return std::sqrt(q[3] * q[3] + (q[2] * q[2] + (q[0] * q[0] + q[1] * q[1]))); }

Vec rows_of(const Mat& m, const Vec& v) {
    return {(v[0] * m[0] + v[1] * m[4]) + v[2] * m[8], (v[0] * m[1] + v[1] * m[5]) + v[2] * m[9],
            (v[0] * m[2] + v[1] * m[6]) + v[2] * m[10]};
}

Vec placed_by(const Mat& m, const Vec& v) {
    const Vec r = rows_of(m, v);
    return {r[0] + m[12], r[1] + m[13], r[2] + m[14]};
}

Mat bolt_turn(const Vec& n, float sine, float cosine) {
    const float x = sine * n[0], y = sine * n[1], z = sine * n[2], w = -cosine;
    const auto twice = [](float v) { return v + v; };
    return {ONE - twice(y * y + z * z), twice(x * y - z * w), twice(x * z + y * w), ZERO,
            twice(x * y + z * w),       ONE - twice(x * x + z * z), twice(y * z - x * w), ZERO,
            twice(x * z + -(y * w)),    twice(y * z + x * w),  ONE - twice(x * x + y * y), ZERO,
            ZERO,                       ZERO,                  ZERO,                  ONE};
}

Vec bolt_side(const Vec& n, float least) {
    const float y0 = n[1] * ZERO;
    if (least > ONE - std::fabs(n[2] * ZERO + (n[0] + y0))) return {ZERO, ONE, ZERO};
    if (least > ONE - std::fabs(n[2] * ZERO + (n[0] * ZERO + n[1]))) return {ZERO, ZERO, ONE};
    if (least > ONE - std::fabs(n[2] + (n[0] * ZERO + y0))) return {ONE, ZERO, ZERO};
    const Vec c{n[2] - y0, n[0] * ZERO + n[2] * -ZERO, y0 + -n[0]};
    const float size = reach_of(c);
    if (least > size) return c;
    const float k = ONE / size;
    return {c[0] * k, c[1] * k, c[2] * k};
}

struct Expensive : Tinted {
    struct Point {
        Vec position{}, local{}, tangent{};
        float segment = ZERO, u = ZERO, scale = ZERO;
        uint32_t color = 0;
    };
    struct Slot {
        bool active = false, hit = false, restart = false, contact = false;
        float scale = ZERO, fade = ZERO, stretch = ZERO, alpha = ZERO;
        uint32_t count = 0;
        Vec start{}, end{}, at{};
        std::vector<Point> points;
    };
    std::array<uint32_t, 3> tones;
    std::array<float, 3> sizes;
    Pair tone_ratios, size_ratios, uniform, length, width, curve, coef, fade, h_noise, v_noise, frequency, divergence;
    Range divisions, sections;
    int64_t kind, orbit_index;
    float repeat, per_degree, half_turn, steepest, smooth, quarter;
    std::array<float, 2> octaves;
    bool loose_rotation, loose_scale, appear, vanish, placed_tones, placed_sizes, repeated, length_uv, base_point,
        coord, front;
    const Orbit* orbit = nullptr;
    std::vector<Slot> slots;

    Expensive(const Values& values, const Values& extras, size_t total)
        : Tinted(values), tones{packed(values.tone("head")), packed(values.tone("place1")),
                                packed(values.tone("place2"))},
          sizes{values.real("size_head"), values.real("size_place1"), values.real("size_place2")},
          tone_ratios{values.real("place1_ratio"), values.real("place2_ratio")},
          size_ratios{values.real("size_place1_ratio"), values.real("size_place2_ratio")},
          uniform(values.span("uniform")), length(values.span("length")), width(values.span("width")),
          curve(values.span("curve")), coef(values.span("coef")), fade(values.span("fade")),
          h_noise(values.span("h_noise")), v_noise(values.span("v_noise")), frequency(values.span("frequency")),
          divergence(values.span("divergence")), divisions(values.range("divisions")),
          sections(values.range("sections")), kind(values.integer("kind")), orbit_index(extras.integer("orbit")),
          repeat(values.real("repeat")), per_degree(extras.real("per_degree")), half_turn(extras.real("half_turn")),
          steepest(extras.real("steepest")), smooth(extras.real("smooth")), quarter(extras.real("quarter")),
          octaves{extras.real("octaves", 0), extras.real("octaves", 1)},
          loose_rotation(values.on("loose_rotation")), loose_scale(values.on("loose_scale")),
          appear(values.on("appear")), vanish(values.on("vanish")), placed_tones(values.integer("placed_tones") != 0),
          placed_sizes(values.integer("placed_sizes") != 0), repeated(values.on("repeated")),
          length_uv(values.on("length_uv")), base_point(values.on("base_point")), coord(values.on("coord")),
          front(values.on("front")), slots(total) {
        const int64_t capacity = (int64_t)(int32_t)((uint32_t)divisions[0] + (uint32_t)divisions[1] + 1);
        for (Slot& slot : slots) slot.points.resize(capacity > 0 ? (size_t)capacity : 0);
    }
    void link(Engine& engine) override {
        if (orbit_index < 0) return;
        orbit = dynamic_cast<const Orbit*>(engine.steps[(size_t)orbit_index].get());
        if (!orbit) {
            PyErr_SetString(PyExc_TypeError, "the bolt's orbit step is not an orbit model");
            throw Raised{};
        }
    }
    Mat world_of(const Record& r, float least) const {
        const Mat m = r.coordinated();
        if (!loose_rotation && !loose_scale) return m;
        const Mat turn = loose_rotation ? IDENTITY : bolt_rotation(r.transform, least);
        Mat out = m;
        for (size_t row = 0; row < 3; ++row) {
            const float scale = loose_scale ? ONE : lane_length(&m[row * 4]);
            for (size_t lane = 0; lane < 4; ++lane) out[row * 4 + lane] = scale * turn[row * 4 + lane];
        }
        return out;
    }
    Mat local_of(const Record& r, float least) const {
        const Mat m = r.coordinated(), turn = loose_rotation ? IDENTITY : bolt_rotation(r.transform, least);
        Mat out{};
        for (size_t row = 0; row < 3; ++row) {
            const float size = lane_length(&r.transform[row * 4]);
            const float scale = loose_scale ? ONE : size < least ? ZERO : ONE / size;
            for (size_t lane = 0; lane < 3; ++lane) out[row * 4 + lane] = scale * turn[lane * 4 + row];
        }
        for (size_t lane = 0; lane < 3; ++lane)
            out[12 + lane] = (-m[12] * out[lane] - m[13] * out[4 + lane]) - m[14] * out[8 + lane];
        out[15] = ONE;
        return out;
    }
    Vec heading(const Record& r, size_t slot, const Context& context, float least) const {
        Vec v = r.useVelocityOffset ? added(r.velocity, r.velocityOffset) : r.velocity;
        if (orbit && !(context.delays & 0x40)) {
            const Orbit::Block& b = orbit->blocks[slot];
            const float speed = std::fabs(b.speed * b.radius), size = reach_of(b.delta);
            const float k = size < least ? ONE : ONE / size;
            for (size_t lane = 0; lane < 3; ++lane) v[lane] = v[lane] + speed * (b.delta[lane] * k);
        }
        const Mat& t = r.transform;
        const float up = ONE / std::sqrt(t[9] * t[9] + (t[1] * t[1] + t[5] * t[5]));
        const Vec column{t[1] * up, t[5] * up, t[9] * up};
        for (size_t lane = 0; lane < 3; ++lane) v[lane] = column[lane] * r.gravityAccume + v[lane];
        const float size = reach_of(v), k = size < least ? ONE : ONE / size;
        const Vec d{v[0] * k, v[1] * k, v[2] * k};
        return r.useVelocityWorldCoordinates ? d : rows_of(world_of(r, least), d);
    }
    void ends(const Record& r, size_t slot, Slot& s, Random& random, const Context& context, float least) const {
        const float reach = within(random, length) * s.scale;
        const Vec d = heading(r, slot, context, least);
        s.end = {s.start[0] + d[0] * reach, s.start[1] + d[1] * reach, reach * d[2] + s.start[2]};
    }
    void cast(const Engine& engine, const Record& r, size_t slot, Slot& s, Random& random, const Context& context) {
        ends(r, slot, s, random, context, engine.constants.epsilon);
        Vec normal;
        s.contact = engine.world.cast(s.start, s.end, ZERO, s.at, normal);
    }
    Vec diverged(Random& random, const Vec& from, const Vec& to, float angle, const Constants& c) const {
        if (c.epsilon > angle) return to;
        const float raw = angle * per_degree * half_turn, clamped = raw < steepest ? raw : steepest;
        const float a = raw < ZERO ? ZERO : clamped, ca = cosine_of(a), sa = sine_of(a);
        const float spin = real(random) * c.turn + ZERO, cs = cosine_of(spin), ss = sine_of(spin);
        const Vec d = less(to, from);
        const float size = reach_of(d), k = ONE / size;
        const Vec n{d[0] * k, d[1] * k, d[2] * k};
        const float half = spin * HALF;
        const Vec u = rows_of(bolt_turn(n, sine_of(half), cosine_of(half)), bolt_side(n, c.epsilon));
        const Vec cross{n[1] * u[2] - u[1] * n[2], n[2] * u[0] - u[2] * n[0], n[0] * u[1] - u[0] * n[1]};
        Vec out;
        for (size_t lane = 0; lane < 3; ++lane)
            out[lane] = from[lane] + size * ((n[lane] * ca + cs * (sa * u[lane])) + ss * (sa * cross[lane]));
        return out;
    }
    std::vector<Vec> shaped(Random& random, const Vec& from, const Vec& to, uint32_t count, uint32_t parts,
                            float width_, const float weights[4], const Vec& dir, float least) const {
        const Vec d = less(to, from);
        const float size = reach_of(d), k = ONE / size;
        const Vec n{k * d[0], d[1] * k, d[2] * k};
        const Vec b{n[1] * dir[2] - dir[1] * n[2], n[2] * dir[0] - dir[2] * n[0], n[0] * dir[1] - dir[0] * n[1]};
        if (!parts && count) throw Fault{"a bolt of no sections makes the game read before its section list"};
        std::vector<Vec> sec((size_t)parts + 1);
        std::vector<uint32_t> at((size_t)parts + 1);
        sec[0] = from;
        if (parts >= 2) {
            const float total = (float)count, step = size / total, ratio = total / (float)parts;
            const Vec stride{n[0] * step, n[1] * step, n[2] * step};
            float w = width_;
            for (uint32_t i = 1; i < parts; ++i) {
                const float t = ratio * (float)i;
                at[i] = (uint32_t)_mm_cvttss_si64(_mm_set_ss(t));
                const float sa = spread(random), sb = spread(random);
                const Vec o{dir[0] * sa + b[0] * sb, dir[1] * sa + b[1] * sb, sa * dir[2] + b[2] * sb};
                const float reach = reach_of(o), ko = reach < least ? ONE : ONE / reach;
                for (size_t lane = 0; lane < 3; ++lane)
                    sec[i][lane] = lane == 2 ? (stride[2] * t + from[2]) + (o[2] * ko) * w
                                             : w * (o[lane] * ko) + (from[lane] + stride[lane] * t);
                w = w * weights[0];
            }
        }
        sec[parts] = to;
        at[parts] = count;
        std::vector<Vec> out((size_t)count + 1);
        for (uint32_t j = 0, k2 = 0; j < count; ++j) {
            if (j == at[k2]) {
                out[j] = sec[k2++];
                continue;
            }
            const float t = (float)(j - at[k2 - 1]) / (float)(at[k2] - at[k2 - 1]);
            const float s = t * t * (smooth - (t + t)), r = ONE - s;
            for (size_t lane = 0; lane < 3; ++lane) out[j][lane] = s * sec[k2][lane] + sec[k2 - 1][lane] * r;
        }
        out[count] = to;
        const auto noise = [&](float f) {
            return quarter * (((sine_of(f) - sine_of(f + f)) + sine_of(octaves[0] * f)) - sine_of(octaves[1] * f));
        };
        for (uint32_t j = 0, k2 = 0; j < count; ++j) {
            if (j == at[k2]) {
                ++k2;
                continue;
            }
            const float t = (float)j / (float)(count + 1);
            const float n1 = noise(t * weights[2]), n2 = noise((ONE - t) * weights[2]);
            for (size_t lane = 0; lane < 3; ++lane)
                out[j][lane] = lane == 2 ? n1 * (weights[1] * dir[2]) + n2 * (b[2] * weights[3]) + out[j][2]
                                         : out[j][lane] + (n1 * (dir[lane] * weights[1]) + n2 * (b[lane] * weights[3]));
        }
        return out;
    }
    static void tangents(Slot& s, float least) {
        const Vec d = less(s.end, s.start);
        const float size = reach_of(d), k = size < least ? ONE : ONE / size;
        for (uint32_t i = 0; i < s.count; ++i) {
            Point& p = s.points[i];
            if (i == 0 || i == s.count - 1) {
                p.tangent = {k * d[0], k * d[1], d[2] * k};
                continue;
            }
            const Vec a = less(s.points[i + 1].position, p.position), b = less(p.position, s.points[i - 1].position);
            const float la = reach_of(a), lb = reach_of(b);
            const float ka = la < least ? ONE : ONE / la, kb = lb < least ? ONE : ONE / lb;
            const Vec t{a[0] * ka + b[0] * kb, b[1] * kb + a[1] * ka, a[2] * ka + b[2] * kb};
            const float lt = reach_of(t), kt = lt < least ? ONE : ONE / lt;
            p.tangent = {t[0] * kt, t[1] * kt, t[2] * kt};
        }
    }
    std::pair<float, float> uv_of(const Slot& s) const {
        if (!repeated) return {ONE, ZERO};
        const float along = reach_of(less(s.end, s.start));
        const float local = reach_of(less(s.points[s.count - 1].local, s.points[0].local));
        const float span = coord ? local : along;
        return {length_uv ? span * repeat : repeat, base_point ? span * -repeat : ZERO};
    }
    void placed(Slot& s) const {
        const uint32_t last = s.count - 1;
        const float rows = (float)last;
        const auto index = [](float v) { return (uint32_t)_mm_cvttss_si64(_mm_set_ss(v)); };
        float run = ZERO;
        for (uint32_t i = 0; i < s.count; ++i) {
            s.points[i].color = placed_tones ? placed_colour((float)index(run * rows), tones,
                                                             index(rows * tone_ratios[0]), index(rows * tone_ratios[1]))
                                             : 0xffffffffu;
            run = run + s.points[i].segment;
        }
        run = ZERO;
        for (uint32_t i = 0; i < s.count; ++i) {
            s.points[i].scale = placed_sizes ? place_scale(index(run * rows), sizes, index(rows * size_ratios[0]),
                                                           index(rows * size_ratios[1]))
                                             : ONE;
            run = run + s.points[i].segment;
        }
        const auto [a, b] = uv_of(s);
        run = ZERO;
        for (uint32_t i = 0; i < s.count; ++i) {
            s.points[i].u = a * run + b;
            run = run + s.points[i].segment;
        }
    }
    void build(Record& r, Slot& s, Random& random, const Constants& c) const {
        const float least = c.epsilon;
        const uint32_t widthed = random.next();
        const float drawn = ((fade[0] + fade[1]) - fade[0]) * real(random) + fade[0], left = ONE - drawn;
        s.fade = left < ZERO ? ZERO : left < ONE ? left : ONE;
        s.alpha = -s.fade;
        const Mat inward = local_of(r, least);
        const float angle = ((divergence[0] + divergence[1]) - divergence[0]) * real(random) + divergence[0];
        const Vec end = placed_by(inward, s.end), to = diverged(random, r.position, end, angle, c);
        const float half = (real(random) * c.turn + ZERO) * HALF;
        const Vec d = less(to, r.position);
        const float size = reach_of(d), k = least > size ? ONE : ONE / size;
        const Vec n{d[0] * k, d[1] * k, d[2] * k};
        const Vec dir = rows_of(bolt_turn(n, sine_of(half), cosine_of(half)), bolt_side(n, least));
        const uint32_t count = ::ranged(random.next(), divisions[0], divisions[1] + 1);
        const auto one_sided = [&](const Pair& p) { return ((p[0] + p[1]) - p[0]) * real(random) + p[0]; };
        const float width_ = one_sided(curve), weight = one_sided(coef), h = one_sided(h_noise);
        const float v = one_sided(v_noise), f = one_sided(frequency);
        const uint32_t drawn_parts = ::ranged(random.next(), sections[0], sections[1] + 1);
        const uint32_t parts = count < drawn_parts ? count : drawn_parts;
        if ((uint64_t)count + 1 > s.points.size())
            throw Fault{"a bolt of more points than its divNum range holds makes the game write past its particle"};
        const float weights[4] = {weight, h, f, v};
        const std::vector<Vec> shape = shaped(random, r.position, to, count, parts, width_, weights, dir, least);
        s.count = count + 1;
        const Mat w = world_of(r, least);
        float run = ZERO, before = ZERO;
        for (uint32_t i = 0; i < s.count; ++i) {
            const float segment = i == s.count - 1 ? ZERO : reach_of(less(shape[i + 1], shape[i]));
            run = before + run;
            Point& p = s.points[i];
            p.local = shape[i];
            p.position = placed_by(w, shape[i]);
            p.segment = segment;
            p.u = run;
            before = segment;
        }
        tangents(s, least);
        for (uint32_t i = 0; i < s.count; ++i) {
            s.points[i].segment = s.points[i].segment / run;
            s.points[i].u = s.points[i].u / run;
        }
        placed(s);
        float most = ONE;
        if (!loose_scale) {
            const auto larger = [](float a, float b) { return a > b ? a : b; };
            most = larger(std::fabs(lane_length(&r.transform[8])),
                          larger(std::fabs(lane_length(&r.transform[4])),
                                 larger(std::fabs(lane_length(&r.transform[0])), ZERO)));
        }
        const float spread_ = (float)widthed * UNIT;
        r.size[1] = ONE;
        r.sizeScalar = r.size[0] = ONE;
        r.sizeFix = {(((spread_ + spread_) + -ONE) * width[1] + width[0]) * s.scale * most, ONE};
        s.stretch = ONE;
        s.active = true;
        s.restart = false;
    }
    void stretch(const Record& r, Slot& s, float least) const {
        const float ratio = r.size[1] * r.sizeScalar * r.sizeFix[1] / s.stretch;
        const Mat w = world_of(r, least);
        if (!s.count) throw Fault{"a bolt that was never made makes the game read before its control points"};
        const Vec first = s.points[0].local, d = less(s.points[s.count - 1].local, first);
        const float size = reach_of(d), k = size < least ? ONE : ONE / size, grown = ratio + -ONE;
        const Vec a{d[0] * k, d[1] * k, d[2] * k};
        for (uint32_t i = 0; i < s.count; ++i) {
            Point& p = s.points[i];
            const Vec q = less(p.local, first);
            const float dot = q[2] * a[2] + (q[0] * a[0] + q[1] * a[1]);
            for (size_t lane = 0; lane < 3; ++lane) p.local[lane] = (q[lane] + dot * a[lane] * grown) + first[lane];
            p.position = placed_by(w, p.local);
        }
        tangents(s, least);
        s.stretch = ratio * s.stretch;
        s.end = s.points[s.count - 1].position;
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        Random random = engine.random(*this, (uint32_t)slot);
        Slot& s = slots[slot];
        const Constants& c = engine.constants;
        if (!record.alive) {
            s.active = s.hit = s.restart = false;
            s.alpha = ZERO;
            return;
        }
        if (!s.restart) {
            if (record.start) {
                s.active = s.hit = false;
                s.start = record.world();
                s.scale = within(random, uniform);
                if (kind == 0 || kind == 2) {
                    s.restart = true;
                    record.reusePosition = kind == 2;
                    return cast(engine, record, slot, s, random, context);
                }
                if (kind == 1) {
                    ends(record, slot, s, random, context, c.epsilon);
                    build(record, s, random, c);
                }
            }
        } else {
            if (context.ending) {
                record.alive = record.start = false;
                return;
            }
            record.reusePosition = false;
            if (s.contact) {
                s.hit = true;
                s.contact = false;
                s.end = s.at;
            } else if (kind != 2) {
                return cast(engine, record, slot, s, random, context);
            }
            build(record, s, random, c);
        }
        tint(record, random);
        const bool rising = appear && (record.phase == 2 || record.phase == 3), fading = vanish && record.phase == 8;
        if (rising || fading) {
            const float t = (float)(record.alpha & 0xff) / WHITE;
            s.alpha = (s.fade + ONE) * (fading && !rising ? ONE - t : t) - s.fade;
        } else {
            s.alpha = ONE;
        }
        stretch(record, s, c.epsilon);
    }
};

struct Plain : Step {
    void particle(Engine&, Record& record, size_t, Context&) override {
        if (!record.start) return;
        record.color = {255, 255, 255, 255};
        record.rotation = ORIGIN;
        record.sizeScalar = ONE;
        record.size = WHOLE;
        record.sizeFix = {ONE, ONE};
    }
};

struct Node : Step {
    std::vector<float> world = std::vector<float>(16, ZERO);
    float alpha = ZERO, written = ZERO;
    void particle(Engine&, Record& record, size_t, Context&) override {
        alpha = (float)record.alpha;
        written = written + ONE;
        if (!record.alive) return;
        const Vec at = record.world();
        std::copy(record.transform.begin(), record.transform.begin() + 12, world.begin());
        std::copy(at.begin(), at.end(), world.begin() + 12);
        world[15] = record.transform[15];
    }
    std::vector<std::pair<const char*, std::vector<float>>> instance() const override {
        return {{"world", world}, {"alpha", {alpha}}, {"written", {written}}};
    }
};

struct Listed : Step {
    struct Table {
        uint32_t rows = 0, columns = 0;
        std::vector<float> values;
        bool present = false;
    };
    std::array<Table, 4> tables;
    bool shuffled, ranged;
    uint32_t start, reach;

    Listed(const Values& values, const Values& extras, const std::array<const char*, 4>& names)
        : shuffled(values.on("shuffled")), ranged(values.on("ranged")), start((uint32_t)values.integer("range", 0)),
          reach((uint32_t)values.integer("range", 1)) {
        for (int at = 0; at < 4; ++at) {
            const Py_ssize_t size = extras.size(names[at]);
            if (!size) continue;
            Table& table = tables[at];
            table.present = true;
            table.rows = (uint32_t)extras.integer(names[at], 0);
            table.columns = (uint32_t)extras.integer(names[at], 1);
            for (Py_ssize_t index = 2; index < size; ++index) table.values.push_back(extras.real(names[at], index));
        }
    }
    uint32_t row(uint32_t draw, const Table& table) const {
        if (!ranged) {
            if (!table.rows) throw Fault{"a CSV table of no rows makes the game divide by zero"};
            return draw % table.rows;
        }
        const uint32_t last = table.rows - 1, low = start < last ? start : last;
        uint32_t high = start + reach;
        if (last <= high) high = last;
        if (!(high - low + 1))
            throw Fault{"a CSV tableRange that ends one row before it starts makes the game divide by zero"};
        const uint32_t at = draw % (high - low + 1) + low;
        return last <= at ? last : at;
    }
    const float* picked(uint32_t draw, int at) const {
        const Table& table = tables[at];
        const uint32_t index = row(draw, table);
        if (table.columns <= (at == 3 ? 3u : 2u)) return nullptr;
        if (!table.rows) throw Fault{"a CSV table of no rows makes the game read outside it"};
        return &table.values[(size_t)table.columns * index];
    }
};

struct Assign : Listed {
    Assign(const Values& values, const Values& extras)
        : Listed(values, extras, {"position", "rotation", "velocity", "color"}) {}
    void particle(Engine& engine, Record& record, size_t slot, Context&) override {
        if (!record.start || record.projected) return;
        Random random = engine.random(*this, (uint32_t)slot);
        const uint32_t draw = shuffled ? random.next() : (uint32_t)slot;
        for (int at = 0; at < 4; ++at) {
            if (!tables[at].present) continue;
            const float* v = picked(draw, at);
            if (!v) continue;
            if (at == 0) {
                record.position = {v[0], v[1], v[2]};
                record.assignedPosition = true;
            } else if (at == 1) {
                record.rotation = {v[0], v[1], v[2]};
                record.assignedRotation = true;
            } else if (at == 2) {
                record.velocity = {v[0], v[1], v[2]};
                record.assignedVelocity = true;
            } else {
                for (int lane = 0; lane < 4; ++lane) {
                    const float scaled = WHITE * v[lane], least = scaled < WHITE ? scaled : WHITE;
                    record.color[lane] = scaled < ZERO ? 0 : (uint8_t)(int32_t)least;
                }
                record.assignedColor = true;
            }
        }
    }
};

struct Destination : Listed {
    struct Block {
        Vec at{}, to{}, turn{}, turn_to{}, size{}, size_to{};
        float scalar = ZERO;
        std::array<float, 4> tint{}, tint_to{};
        float time = ZERO, span = ZERO;
    };
    int64_t curve;
    bool reset_turn, reset_size;
    uint32_t frames, frames_range, delay, delay_range;
    float rate, turn;
    std::vector<Block> blocks;

    Destination(const Values& values, const Values& extras, size_t count)
        : Listed(values, extras, {"position", "rotation", "scale", "color"}), curve(values.integer("curve") & 3),
          reset_turn(values.on("reset_turn")), reset_size(values.on("reset_size")),
          frames((uint32_t)values.integer("frames", 0)), frames_range((uint32_t)values.integer("frames", 1)),
          delay((uint32_t)values.integer("delay", 0)), delay_range((uint32_t)values.integer("delay", 1)),
          rate(extras.real("rate")), turn(extras.real("turn")), blocks(count) {
        if (!(delay_range + 1) || !(frames_range + 1))
            throw Fault{"a DestinationCSV frame range of -1 makes the game divide by zero"};
    }
    void begin(Engine& engine, Record& record, Block& b, size_t slot) {
        Random random = engine.random(*this, (uint32_t)slot);
        const uint32_t draw = shuffled ? random.next() : (uint32_t)slot;
        if (tables[0].present)
            if (const float* v = picked(draw, 0)) {
                b.to = {v[0], v[1], v[2]};
                b.at = ORIGIN;
            }
        if (tables[1].present) {
            if (const float* v = picked(draw, 1)) {
                b.turn_to = {v[0], v[1], v[2]};
                b.turn = ORIGIN;
                record.destinationRotation = true;
            }
        } else if (reset_turn) {
            b.turn_to = ORIGIN;
        }
        if (tables[3].present)
            if (const float* v = picked(draw, 3)) {
                b.tint_to = {v[0], v[1], v[2], v[3]};
                b.tint = {};
            }
        if (tables[2].present) {
            if (const float* v = picked(draw, 2)) {
                b.size_to = {v[0], v[1], v[2]};
                b.size = ORIGIN;
            }
        } else if (reset_size) {
            b.size_to = WHOLE;
        }
        const uint32_t late = random.next() % (delay_range + 1) + delay;
        const uint32_t spread = random.next() % (frames_range + 1);
        b.time = (float)late * -rate;
        b.span = (float)(spread + frames + (uint32_t)(spread + frames == 0)) * rate;
    }
    float eased(float t) const {
        if (curve == 1) return t * t;
        if (curve == 2) return t * (TWO - t);
        if (curve == 3) return t * t * (3.0f - (t + t));
        return t;
    }
    void wrap(Record& record, Block& b, int lane, float t) const {
        const float v = record.rotation[lane];
        if (v > turn) {
            const float k = std::floor(v / turn);
            record.rotation[lane] = v - k * turn;
            if (t > ZERO) b.turn[lane] = k * turn + b.turn[lane];
        } else if (ZERO > v) {
            const float k = std::ceil(v / -turn);
            record.rotation[lane] = k * turn + v;
            if (t > ZERO) b.turn[lane] = k * -turn + b.turn[lane];
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Block& b = blocks[slot];
        if (record.start) return begin(engine, record, b, slot);
        b.time = context.delta + b.time;
        const float raw = b.time / b.span, low = raw < ONE ? raw : ONE, t = raw < ZERO ? ZERO : low, s = eased(t);
        const float k = ONE - s;
        if (tables[0].present) {
            for (int lane = 0; lane < 3; ++lane) {
                const float cur = record.position[lane] + b.at[lane], next = (b.to[lane] - cur) * s + cur;
                b.at[lane] = b.at[lane] + (record.position[lane] - next);
                record.position[lane] = next;
                record.positionOffset[lane] = k * record.positionOffset[lane];
            }
        }
        if (tables[1].present || reset_turn) {
            for (int lane = 0; lane < 3; ++lane) {
                const float cur = record.rotation[lane] + b.turn[lane], next = (b.turn_to[lane] - cur) * s + cur;
                if (t > ZERO) b.turn[lane] = b.turn[lane] + (record.rotation[lane] - next);
                record.rotation[lane] = next;
                record.rotationOffset[lane] = k * record.rotationOffset[lane];
            }
            for (int lane = 0; lane < 3; ++lane) wrap(record, b, lane, t);
        }
        if (tables[3].present) {
            for (int lane = 0; lane < 4; ++lane) {
                const float base = (float)record.color[lane] / WHITE, cur = base + b.tint[lane];
                const float next = (b.tint_to[lane] - cur) * s + cur, kept = (base - next) + b.tint[lane];
                b.tint[lane] = kept < -ONE ? -ONE : kept < ONE ? kept : ONE;
                record.color[lane] = next > ONE ? 255 : (uint8_t)_mm_cvttss_si32(_mm_set_ss(next * WHITE));
            }
        }
        if (tables[2].present || reset_size) {
            const float whole = b.scalar + record.sizeScalar, scalar = (ONE - whole) * s + whole;
            for (int lane = 0; lane < 3; ++lane) {
                const float cur = record.size[lane] + b.size[lane], next = (b.size_to[lane] - cur) * s + cur;
                b.size[lane] = b.size[lane] + (record.size[lane] - next);
                record.size[lane] = next;
            }
            b.scalar = b.scalar + (record.sizeScalar - scalar);
            record.sizeScalar = scalar;
        }
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& b = blocks[slot];
        std::vector<uint32_t> out;
        for (const Vec* lane : {&b.at, &b.to, &b.turn, &b.turn_to, &b.size, &b.size_to})
            for (const float word : *lane) out.push_back(raw(word));
        out.push_back(raw(b.scalar));
        for (const float word : b.tint) out.push_back(raw(word));
        for (const float word : b.tint_to) out.push_back(raw(word));
        out.push_back(raw(b.time));
        out.push_back(raw(b.span));
        return out;
    }
};

struct Timer : Step {
    std::vector<float> times;

    explicit Timer(size_t count) : times(count, ZERO) {}
    void particle(Engine&, Record& record, size_t slot, Context& context) override {
        times[slot] = record.start || !record.alive ? ZERO : context.delta + times[slot];
    }
    std::vector<uint32_t> held(size_t slot) const override { return {raw(times[slot])}; }
};

uint8_t scaled_byte(uint32_t a, uint32_t b, int shift) {
    return (uint8_t)((a >> shift & 0xff) * (b >> shift & 0xff) / 0xff);
}

struct Offsets : Step {
    std::array<Vec, 3> lanes{};
    std::array<Py_ssize_t, 3> sizes{};
    bool clipped;

    Offsets(const Values& values, const Values& extras) : clipped(extras.on("clipped")) {
        const char* const names[] = {"position", "rotation", "scale"};
        for (size_t at = 0; at < 3; ++at) {
            sizes[at] = values.size(names[at]);
            for (Py_ssize_t lane = 0; lane < sizes[at]; ++lane) lanes[at][(size_t)lane] = values.real(names[at], lane);
        }
    }
    void particle(Engine&, Record& record, size_t, Context&) override {
        if (clipped) return;
        record.usePositionOffset = record.useRotationOffset = record.useSizeMultiplier = true;
        Vec* const targets[] = {&record.positionOffset, &record.rotationOffset, &record.sizeMultiplier};
        for (size_t at = 0; at < 3; ++at) std::copy_n(lanes[at].begin(), sizes[at], targets[at]->begin());
    }
};

struct Recolor : Step {
    int64_t color_op, alpha_op;
    uint32_t color;
    bool locked;
    std::vector<uint32_t> starts;

    Recolor(const Values& values, const Values& extras, size_t count)
        : color_op(values.integer("color_op")), alpha_op(values.integer("alpha_op")),
          color(word_of(values.tone("color"))), locked(extras.on("locked")), starts(count, 0) {}
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) color = word_of(Values{held}.tone("color"));
    }
    void paint(Record& record, uint32_t start, uint32_t word) const {
        if (color_op == 0)
            for (int lane = 0; lane < 3; ++lane) record.color[lane] = (uint8_t)(word >> 8 * lane);
        else if (color_op == 1)
            for (int lane = 0; lane < 3; ++lane) record.color[lane] = scaled_byte(word, start, 8 * lane);
        if (alpha_op == 0)
            record.color[3] = (uint8_t)(word >> 24);
        else if (alpha_op == 1)
            record.color[3] = scaled_byte(word, start, 24);
    }
    void particle(Engine&, Record& record, size_t slot, Context&) override {
        if (record.start) starts[slot] = word_of(record.color);
        if (!locked) paint(record, starts[slot], color);
    }
    std::vector<uint32_t> held(size_t slot) const override { return {starts[slot]}; }
};

struct Track {
    struct Key {
        float frame;
        uint32_t mode;
        double value;
        std::array<float, 4> control;
    };
    std::vector<Key> keys;

    Track(const Values& extras, const char* name) {
        for (Py_ssize_t at = 0, size = extras.size(name); at < size; at += 7)
            keys.push_back({extras.real(name, at), (uint32_t)extras.integer(name, at + 1), extras.number(name, at + 2),
                            {extras.real(name, at + 3), extras.real(name, at + 4), extras.real(name, at + 5),
                             extras.real(name, at + 6)}});
    }
    static bool put(float value, uint32_t& out) {
        out = (uint32_t)_mm_cvttss_si64(_mm_set_ss(value + HALF));
        return true;
    }
    static bool put(float value, float& out) {
        out = value;
        return true;
    }
    static bool taken(const Key& key, uint32_t& out) {
        out = (uint32_t)key.value;
        return true;
    }
    static bool taken(const Key& key, float& out) {
        out = (float)key.value;
        return true;
    }
    static float rate(const Key& left, const Key& right, float now) {
        const float span = right.frame - left.frame;
        return span != ZERO ? (now - left.frame) / span : ZERO;
    }
    static bool linear(const Key& left, const Key& right, float now, uint32_t& out) {
        const float t = rate(left, right, now);
        return left.value == right.value ? taken(left, out)
                                         : put((float)left.value * (ONE - t) + t * (float)right.value, out);
    }
    static bool linear(const Key& left, const Key& right, float now, float& out) {
        const float a = (float)left.value, b = (float)right.value, span = right.frame - left.frame;
        if (a == b) return put(a, out);
        const double t = span != ZERO ? (double)(now - left.frame) / span : 0.0;
        return put((float)(a * (1.0 - t) + t * b), out);
    }
    static bool bezier(const Key&, const Key&, float, uint32_t&) { return true; }
    static bool bezier(const Key& left, const Key& right, float now, float& out) {
        const float a = (float)left.value, b = (float)right.value, t = rate(left, right, now);
        const float squared = t * t, cubed = squared * t;
        const float first = cubed * -1.0f + squared * 3.0f + t * -3.0f + ONE;
        const float second = cubed * 3.0f + squared * -6.0f + t * 3.0f + ZERO;
        const float third = cubed * -3.0f + squared * 3.0f + t * ZERO + ZERO;
        const float fourth = cubed * ONE + squared * ZERO + t * ZERO + ZERO;
        return put(fourth * (a + left.control[1]) + (third * (b - left.control[3]) + (first * a + second * b)), out);
    }
    static float solved(float f0, float f1, float now, float out_x, float in_x) {
        const float cubic = (out_x + ((f0 + f0) - (f1 + f1))) - in_x;
        const float square = in_x + ((f0 * -3.0f + f1 * 3.0f) - (out_x + out_x));
        const float offset = f0 - now, start = (now - f0) / (f1 - f0);
        if (cubic != ZERO) {
            const float shape = square / cubic, constant = offset / cubic, lean = out_x / cubic;
            float t = start;
            if (lean + (t * (shape + shape) + t * 3.0f * t) != ZERO)
                for (int count = 0; count < 100; ++count) {
                    const float previous = t;
                    t = (t * (t * shape) + t * (t * (t + t)) - constant) /
                        (t * (shape + shape) + t * (t * 3.0f) + lean);
                    if (1e-5f >= std::fabs(t - previous)) break;
                }
            if (t >= ZERO && ONE >= t) return t;
            const float total = shape + t;
            const float discriminant = total * total + (t * t + (shape * t + lean)) * -4.0f;
            const float first = (discriminant - total) * HALF, second = (-total - discriminant) * HALF;
            if (first >= ZERO && ONE >= first) return first;
            return ZERO <= second && second <= ONE ? second : t;
        }
        if (square == ZERO) return out_x == ZERO ? offset : -offset / out_x;
        const float root = std::sqrt(out_x * out_x + offset * (square * -4.0f));
        const float lower = -out_x - root, upper = root - out_x;
        const float first = out_x > ZERO ? (offset + offset) / lower : upper / (square + square);
        if (first >= ZERO && ONE >= first) return first;
        const float second = out_x > ZERO ? lower / (square + square) : (offset + offset) / upper;
        return ZERO <= second && second <= ONE ? second : start;
    }
    static float curve(const Key& left, const Key& right, float now) {
        const std::array<float, 4>& c = left.control;
        const float t = left.frame >= now   ? ZERO
                        : now >= right.frame ? ONE
                                             : solved(left.frame, right.frame, now, c[0], c[2]);
        const float a = (float)left.value, b = (float)right.value, squared = t * t;
        const float cubic = (((a + a) - (b + b)) + c[1]) - c[3];
        const float square = c[3] + ((a * -3.0f + b * 3.0f) - (c[1] + c[1]));
        return (t * c[1] + (cubic * (t * squared) + squared * square)) + a;
    }
    template <typename Out> static bool passed(const Key& key, float previous, float now, Out& out) {
        return (key.frame == now || previous == ZERO || key.frame > previous) && taken(key, out);
    }
    template <typename Out> static bool ending(const Key& key, float previous, float now, Out& out) {
        if (key.mode == 3 || key.mode == 16) return passed(key, previous, now, out);
        return (key.mode != 11 || key.frame >= previous && now > key.frame) && taken(key, out);
    }
    template <typename Out>
    static bool between(const Key& left, const Key& right, float previous, float now, Out& out) {
        if (left.mode == 3 || left.mode == 16) return passed(left, previous, now, out);
        if (left.mode == 11) return left.frame >= previous && now > left.frame && taken(left, out);
        if (&left == &right || left.mode == 1 || left.mode == 14) return taken(left, out);
        if (left.mode == 2) return linear(left, right, now, out);
        if (left.mode == 7) return bezier(left, right, now, out);
        if (left.mode == 9) return put((now - left.frame) + (float)left.value, out);
        return left.mode != 5 || put(curve(left, right, now), out);
    }
    template <typename Out> bool sample(float previous, float now, Out& out) const {
        if (keys.empty()) return false;
        const Key& head = keys.front();
        const float last = keys.back().frame;
        if (head.frame > previous && head.frame > now) return false;
        if (previous > last && last < now && previous <= now) return false;
        if (head.frame > now) return taken(head, out);
        if (now >= last || keys.size() == 2 && !(last > now)) return ending(keys.back(), previous, now, out);
        int low = 0, high = (int)keys.size() - 1;
        if (keys.size() > 2)
            do {
                const int middle = ((high - low) >> 1) + low;
                const Key& key = keys[(size_t)middle];
                if (key.frame == now) return between(key, key, previous, now, out);
                (key.frame > now ? high : low) = middle;
            } while (low < high - 1);
        return between(keys[(size_t)low], keys[(size_t)high], previous, now, out);
    }
};

struct Scroll : Step {
    static constexpr const char* LANES[6] = {"u_speed", "v_speed", "u_coef", "v_coef", "u_offset", "v_offset"};
    std::array<Pair, 6> lanes;
    int64_t wrap;
    bool skipped;
    float low, high;
    std::vector<std::array<float, 6>> states;

    Scroll(const Values& values, const Values& extras, size_t count)
        : wrap(values.integer("wrap")), skipped(extras.on("skipped")), low(extras.real("bounds", 0)),
          high(extras.real("bounds", 1)), states(count) {
        for (int lane = 0; lane < 6; ++lane) lanes[lane] = values.span(LANES[lane]);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (skipped) return;
        std::array<float, 6>& state = states[slot];
        if (record.start) {
            Random random = engine.random(*this, record.spawnNo);
            for (int lane = 0; lane < 6; ++lane) state[lane] = within(random, lanes[lane]);
            return;
        }
        const float frames = context.delta * engine.constants.rate;
        for (int at = 4; at < 6; ++at) {
            const float moved = state[at - 4] * frames + state[at];
            const float least = moved < high ? moved : high;
            state[at] = wrap == 0 ? std::fmod(moved, high) : wrap == 1 ? moved < low ? low : least : moved;
        }
        for (int at = 0; at < 2; ++at) {
            const float coef = state[2 + at];
            if (coef > ZERO && std::fabs(ONE - coef) > engine.constants.epsilon)
                state[at] = power_of(coef, frames) * state[at];
        }
    }
    std::vector<uint32_t> held(size_t slot) const override {
        std::vector<uint32_t> out;
        for (const float lane : states[slot]) out.push_back(raw(lane));
        return out;
    }
};

struct TextureUnit : Step {
    using Block = std::array<uint32_t, 33>;
    struct Layer {
        std::array<Pair, 15> lanes{};
        Range pattern{}, sequence{};
        Pair speed{};
        int64_t play = 0, order = 0;
        bool scroll = false, rotation = false, scale = false, loaded = false;
        std::vector<uint32_t> counts, firsts;
        std::vector<float> rects;
    };
    static constexpr const char* LANES[15] = {"u_offset", "v_offset", "u_add", "v_add", "u_coef", "v_coef",
                                              "turn_offset", "turn_add", "turn_coef", "u_size", "v_size",
                                              "u_size_add", "v_size_add", "u_size_coef", "v_size_coef"};
    static constexpr size_t SPAWNED[15] = {14, 15, 19, 20, 24, 25, 16, 21, 26, 17, 18, 22, 23, 27, 28};
    std::array<Layer, 3> layers;
    std::array<size_t, 3> units{};
    std::array<bool, 3> enabled{};
    bool blending, legacy, skipped;
    std::array<float, 4> none{};
    std::vector<std::array<Block, 3>> states;

    TextureUnit(const Values& values, const Values& extras, size_t count)
        : blending(values.on("blend")), legacy(extras.on("legacy")), skipped(extras.on("skipped")), states(count) {
        for (Py_ssize_t at = 0; at < 4; ++at) none[(size_t)at] = extras.real("none", at);
        for (size_t at = 0; at < 3; ++at) {
            const std::string n = std::to_string(at);
            const int64_t unit = values.integer(("unit" + n).c_str());
            if (unit > 2) throw Fault{"a TextureUnit blend slot naming a fourth unit makes the game read its stack"};
            units[at] = (size_t)unit;
            enabled[at] = values.on(("enabled" + n).c_str());
            Layer& layer = layers[at];
            layer.play = values.integer(("play" + n).c_str());
            layer.order = values.integer(("order" + n).c_str());
            layer.scroll = values.on(("scroll" + n).c_str());
            layer.rotation = values.on(("rotation" + n).c_str());
            layer.scale = values.on(("scaled" + n).c_str());
            layer.loaded = extras.on(("loaded" + n).c_str());
            uint32_t first = 0;
            for (Py_ssize_t at2 = 0; at2 < extras.size(("counts" + n).c_str()); ++at2) {
                layer.firsts.push_back(first);
                layer.counts.push_back((uint32_t)extras.integer(("counts" + n).c_str(), at2));
                first += layer.counts.back();
            }
            for (Py_ssize_t at2 = 0; at2 < extras.size(("rects" + n).c_str()); ++at2)
                layer.rects.push_back(extras.real(("rects" + n).c_str(), at2));
        }
        read(values);
    }
    void read(const Values& values) {
        for (size_t at = 0; at < 3; ++at) {
            const std::string n = std::to_string(at);
            Layer& layer = layers[at];
            for (size_t lane = 0; lane < 15; ++lane) layer.lanes[lane] = values.span((LANES[lane] + n).c_str());
            layer.pattern = values.range(("pattern" + n).c_str());
            layer.sequence = values.range(("sequence" + n).c_str());
            layer.speed = values.span(("speed" + n).c_str());
        }
    }
    void update(Engine&, Context&, PyObject* held) override {
        if (held == Py_None) return;
        read(Values{held});
        for (size_t at = 0; at < 3; ++at) {
            const Layer& source = layers[units[at]];
            const int64_t last = source.counts.empty() ? 0 : (int64_t)source.counts.size() - 1;
            for (int64_t& side : layers[at].sequence) side = source.loaded ? std::min(std::max<int64_t>(side, 0), last)
                                                                           : std::max<int64_t>(side, 0);
        }
    }
    static float f(const Block& b, size_t at) { return bits(b[at]); }
    static void set(Block& b, size_t at, float value) { b[at] = raw(value); }
    uint32_t patterns(const Layer& layer, uint32_t sequence) const {
        if (layer.counts.empty())
            throw Fault{"a TextureUnit .uvs of no sequences makes the game read outside its sequence table"};
        return layer.counts[std::min<size_t>(sequence, layer.counts.size() - 1)];
    }
    std::array<float, 4> rect(const Layer& layer, uint32_t sequence, uint32_t pattern) const {
        if (layer.counts.empty()) return none;
        const size_t held = std::min<size_t>(sequence, layer.counts.size() - 1);
        const uint32_t size = layer.counts[held];
        if (!size) return none;
        const size_t at = 4 * ((size_t)layer.firsts[held] + std::min(pattern, size - 1));
        return {layer.rects[at], layer.rects[at + 1], layer.rects[at + 2], layer.rects[at + 3]};
    }
    float period(float size, bool wrapped) const {
        if (wrapped) {
            if (size != ZERO || std::isnan(size)) {
                const float whole = std::fabs(size), inverse = ONE / whole;
                return whole < ONE ? inverse + inverse : TWO;
            }
            return TWO;
        }
        const float inverse = ONE / size;
        return size != ZERO ? inverse + inverse : TWO;
    }
    float wrapped(float value, float size) const {
        const float step = period(size, true), turns = std::trunc(value / step);
        if (!(TWO <= std::fabs(turns))) return value;
        const float sign = turns == ZERO ? ZERO : ZERO < turns ? ONE : -ONE;
        return value - (turns - sign) * step;
    }
    void update(const Layer& layer, Block& b, float frames, bool playing) const {
        if (layer.scroll) {
            const float u = f(b, 14) + f(b, 19) * frames, v = f(b, 15) + f(b, 20) * frames;
            if (!legacy) {
                set(b, 14, wrapped(u, f(b, 17)));
                set(b, 15, wrapped(v, f(b, 18)));
            } else {
                set(b, 14, remainder_of(u, period(f(b, 17), false)));
                set(b, 15, remainder_of(v, period(f(b, 18), false)));
            }
            for (size_t at = 0; at < 2; ++at) {
                const float coef = f(b, 24 + at);
                if (ZERO < coef && coef != ONE) set(b, 19 + at, power_of(coef, frames) * f(b, 19 + at));
            }
        }
        if (layer.rotation) {
            set(b, 16, frames * f(b, 21) + f(b, 16));
            const float coef = f(b, 26);
            if (coef != ZERO && coef != ONE) set(b, 21, power_of(coef, frames) * f(b, 21));
        }
        if (layer.scale) {
            set(b, 17, f(b, 17) + f(b, 22) * frames);
            set(b, 18, f(b, 18) + f(b, 23) * frames);
            for (size_t at = 0; at < 2; ++at) {
                const float coef = f(b, 27 + at);
                if (ZERO < coef && coef != ONE) set(b, 22 + at, power_of(coef, frames) * f(b, 22 + at));
            }
        }
        const float lasting = f(b, 31);
        if (!playing || !layer.play || !(ZERO < lasting)) return;
        const float counter = frames * SIXTIETH + f(b, 32);
        set(b, 32, counter);
        if (!(lasting < counter)) return;
        const float quotient = counter / lasting;
        const uint32_t steps = (uint32_t)(uint64_t)quotient;
        set(b, 32, (quotient - (float)steps) * SIXTIETH);
        const uint32_t count = patterns(layer, b[29]), at = b[1];
        if (!(b[0] & 1)) {
            b[1] = at + steps;
            if (at + steps < count) return;
            b[1] = layer.play == 2 || layer.play == 3 ? count - 1 : 0;
            return;
        }
        uint32_t back = at - steps, moved = steps;
        if (at < steps) {
            if (layer.play & 2) {
                back = 0;
            } else {
                if (!count) throw Fault{"a TextureUnit sequence of no patterns makes the game divide by zero"};
                if (count < moved) moved = moved % count;
                back = count - moved;
            }
        }
        b[1] = std::min(back, count - 1);
    }
    uint32_t next(const Layer& layer, const Block& b) const {
        const uint32_t count = patterns(layer, b[29]), at = b[1];
        if (!(b[0] & 1)) return layer.play == 1 ? at < count - 1 ? at + 1 : 0 : at < count - 1 ? at + 1 : at - 1;
        if (layer.play == 1) return (at ? at : count) - 1;
        return at ? at - 1 : 0;
    }
    void apply(const Layer& layer, Block& b, const std::array<float, 4>& r, const std::array<float, 4>& blend) const {
        const float cu = r[2] + (r[2] - r[0]) * -HALF, cv = r[3] + (r[3] - r[1]) * -HALF;
        const float su = f(b, 14), sv = f(b, 15);
        std::array<float, 8> c = legacy ? std::array<float, 8>{(r[0] + su) - cu, (r[3] + sv) - cv, (r[2] + su) - cu,
                                                               (r[3] + sv) - cv, (r[0] + su) - cu, (r[1] + sv) - cv,
                                                               (r[2] + su) - cu, (r[1] + sv) - cv}
                                        : std::array<float, 8>{-ONE, ONE, ONE, ONE, -ONE, -ONE, ONE, -ONE};
        if (layer.rotation) {
            const float angle = f(b, 16) * (ONE / 180.0f) * PI_F, s = sine_of(angle), k = cosine_of(angle);
            for (size_t at = 0; at < 8; at += 2) {
                const float x = c[at], y = c[at + 1];
                c[at] = k * x - s * y;
                c[at + 1] = s * x + k * y;
            }
        }
        for (size_t at = 0; at < 8; at += 2) {
            if (!legacy) {
                c[at] = c[at] + (su + su);
                c[at + 1] = c[at + 1] + (sv + sv);
            }
            if (layer.scale) {
                c[at] = c[at] * f(b, 17);
                c[at + 1] = c[at + 1] * f(b, 18);
            }
            c[at] = legacy ? c[at] + cu : c[at] * HALF + HALF;
            c[at + 1] = legacy ? c[at + 1] + cv : c[at + 1] * HALF + HALF;
        }
        for (size_t at = 0; at < 8; ++at) b[6 + at] = raw(c[at]);
        b[2] = half_of(r[0]) | half_of(r[2]) << 16;
        b[3] = half_of(r[1]) | half_of(r[3]) << 16;
        b[4] = half_of(blend[0]) | half_of(blend[2]) << 16;
        b[5] = half_of(blend[1]) | half_of(blend[3]) << 16;
    }
    void spawn(Engine& engine, Record& record, std::array<Block, 3>& blocks) const {
        Random random = engine.random(*this, record.spawnNo);
        for (size_t at = 0; at < 3; ++at) {
            const Layer& layer = layers[units[at]];
            Block& b = blocks[at];
            if (!enabled[units[at]]) {
                for (const size_t word : {29, 1, 14, 15, 16, 21, 19, 20, 22, 23, 24, 25}) b[word] = 0;
                for (const size_t word : {26, 17, 18, 27, 28}) set(b, word, ONE);
                continue;
            }
            const auto drawn = [&](const Range& range) {
                return ranged(random.next(), range[0], std::max(range[1], range[0]) - range[0] + 1);
            };
            b[1] = drawn(layer.pattern);
            b[29] = drawn(layer.sequence);
            for (size_t lane = 0; lane < 15; ++lane) set(b, SPAWNED[lane], within(random, layer.lanes[lane]));
            if (!layer.play) continue;
            const float width = std::max(ZERO, layer.speed[1] - layer.speed[0]);
            const float speed = width * (float)random.next() * UNIT + layer.speed[0];
            set(b, 31, ZERO < speed ? SIXTIETH / speed : ZERO);
            b[32] = 0;
            if (layer.order == 0) b[0] &= ~1u;
            else if (layer.order == 1) b[0] |= 1u;
            else if (layer.order == 2) b[0] = (b[0] & ~1u) | (random.next() & 1u);
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (skipped) return;
        std::array<Block, 3>& blocks = states[slot];
        const float frames = context.delta * engine.constants.rate;
        const bool start = record.start, playing = !start && record.alive && !record.freezeAnimation;
        if (start) spawn(engine, record, blocks);
        for (size_t at = 0; at < 3; ++at)
            if (enabled[units[at]]) update(layers[units[at]], blocks[at], frames, playing);
        for (size_t at = 0; at < 3; ++at) {
            const Layer& layer = layers[units[at]];
            if (!enabled[units[at]] || !layer.loaded) continue;
            const std::array<float, 4> r = rect(layer, blocks[at][29], blocks[at][1]);
            apply(layer, blocks[at], r, blending && !start ? rect(layer, blocks[at][29], next(layer, blocks[at])) : r);
        }
    }
    std::vector<uint32_t> held(size_t slot) const override {
        std::vector<uint32_t> out;
        for (const Block& b : states[slot]) out.insert(out.end(), b.begin(), b.end());
        return out;
    }
};

struct FluidDispatch {
    using Q = Quat;
    struct Segment { Vec start, end; };
    static constexpr size_t ROW = 34;
    float cell = ZERO;
    std::array<float, 2> moved{};
    std::array<Q, 4> frame{};
    std::array<float, 4> velocity{};
    std::vector<uint32_t> emitters;

    static Segment project(float length, const Vec& a, const Vec& p, const Vec& d, const Q& plane) {
        const float h = length * HALF, n9 = plane[2] * plane[3], az = h * a[2];
        const float z1 = (p[2] - az) - n9, z2 = (p[2] + az) - n9;
        const float nx = plane[0] * plane[3], ny = plane[1] * plane[3];
        const float denom = (d[2] * plane[2] + d[0] * plane[0]) + plane[1] * d[1];
        const float hx = h * a[0], hy = h * a[1];
        const float sx = (p[0] - hx) - nx, sy = (p[1] - hy) - ny, ex = (p[0] + hx) - nx, ey = (p[1] + hy) - ny;
        const float t1 = -((z1 * plane[2] + sx * plane[0]) + sy * plane[1]) / denom;
        const float t2 = -((z2 * plane[2] + ex * plane[0]) + ey * plane[1]) / denom;
        return {{(sx + t1 * d[0]) + nx, (sy + t1 * d[1]) + ny, (z1 + t1 * d[2]) + n9},
                {(ex + t2 * d[0]) + nx, (ey + t2 * d[1]) + ny, (z2 + t2 * d[2]) + n9}};
    }
    static float angle(const Segment& s, const Vec& right, const Vec& n, const Q& plane, float epsilon) {
        float size = std::sqrt(right[2] * right[2] + (right[0] * right[0] + right[1] * right[1]));
        float k = size < epsilon ? ONE : ONE / size;
        const Vec r{right[0] * k, right[1] * k, right[2] * k};
        Vec c{r[1] * n[2] - n[1] * r[2], r[2] * n[0] - n[2] * r[0], n[1] * r[0] - n[0] * r[1]};
        size = std::sqrt(c[2] * c[2] + (c[0] * c[0] + c[1] * c[1]));
        k = size < epsilon ? ONE : ONE / size;
        c = {k * c[0], k * c[1], k * c[2]};
        const float k1 = plane[2] * r[2] + (plane[0] * r[0] + plane[1] * r[1]);
        const float k2 = plane[2] * c[2] + (plane[0] * c[0] + plane[1] * c[1]);
        const Vec u{r[0] - plane[0] * k1, r[1] - plane[1] * k1, r[2] - plane[2] * k1};
        const Vec w{c[0] - plane[0] * k2, c[1] - plane[1] * k2, c[2] - plane[2] * k2};
        const Vec e{s.start[0] - s.end[0], s.start[1] - s.end[1], s.start[2] - s.end[2]};
        const float x = e[2] * u[2] + (e[0] * u[0] + e[1] * u[1]), y = e[2] * w[2] + (e[0] * w[0] + e[1] * w[1]);
        return -arctangent_of(y, x);
    }
    static Segment trailed(const Engine& engine, const float* r, const Vec& camera, const Q& plane,
                           const Segment& now) {
        const Vec q{r[4], r[5], r[6]}, up{r[10], r[11], r[12]};
        const float dx = q[0] - camera[0], dy = q[1] - camera[1], dz = q[2] - camera[2];
        const float size = std::sqrt(dz * dz + (dx * dx + dy * dy));
        const float k = size < engine.constants.epsilon ? ONE : ONE / size, least = engine.constants.least;
        Segment out = project(r[0x10], {r[0xd], r[0xe], r[0xf]}, q, {dx * k, dy * k, dz * k}, plane);
        for (auto [end, held] : {std::pair<Vec*, const Vec*>{&out.start, &now.start}, {&out.end, &now.end}}) {
            const float x = (*end)[0] - (*held)[0], y = (*end)[1] - (*held)[1], z = (*end)[2] - (*held)[2];
            if (least > z * z + (x * x + y * y))
                *end = {(*end)[0] + up[0] * least, (*end)[1] + up[1] * least, (*end)[2] + up[2] * least};
        }
        return out;
    }
};

struct Fluid : Step {
    struct Layer {
        std::array<uint32_t, 2> sequence{}, pattern{};
        Pair speed{};
        std::array<int64_t, 3> modes{};
        bool loaded = false;
        std::vector<uint32_t> counts, firsts;
        std::vector<float> rects;
    };
    struct Block {
        uint32_t state = 0;
        float timer = ZERO, period = ZERO;
        std::array<float, 4> rect{};
    };
    static constexpr const char* NAMES[4] = {"projection", "density", "turbulence", "mask"};
    std::array<Layer, 4> layers;
    std::array<Block, 4> blocks{};
    std::array<float, 4> speeds{}, scrolls{}, none{}, written{ZERO, ONE, ONE, ZERO};
    std::array<std::array<float, 4>, 4> rects{};
    std::array<float, 2> size{}, turn{}, moved{};
    Vec at = ORIGIN, before = ORIGIN, previous = ORIGIN;
    float period, frame, rate, step, gathered = ZERO, scale = ZERO, shown = ZERO;
    float inherit, buoyancy, lift, spread;
    Range grid;
    std::vector<uint32_t> children;
    uint32_t most, steps = 0;
    bool reset = false, gated, running, drawn = false, boundary, continuous;

    Fluid(const Values& values, const Values& extras)
        : period(extras.real("period")), frame(extras.real("frame")), rate(extras.real("rate")),
          step(extras.real("step")), inherit(values.real("inherit")), buoyancy(values.real("buoyancy")),
          lift(extras.real("lift")), spread(extras.real("spread")), grid(values.range("grid")),
          most((uint32_t)extras.integer("most")), gated(extras.on("gated")), running(extras.on("running")),
          boundary(values.on("boundary")), continuous(values.on("continuous")) {
        for (Py_ssize_t at = 0; at < extras.size("children"); ++at)
            children.push_back((uint32_t)extras.integer("children", at));
        for (Py_ssize_t at = 0; at < 4; ++at) {
            none[(size_t)at] = extras.real("none", at);
            speeds[(size_t)at] = values.real(("scroll" + std::to_string(at)).c_str());
        }
        for (size_t at = 0; at < 4; ++at) {
            Layer& layer = layers[at];
            const std::string n = NAMES[at];
            const Range sequence = values.range((n + "_sequence").c_str()),
                        pattern = values.range((n + "_pattern").c_str());
            layer.sequence = {(uint32_t)sequence[0], (uint32_t)sequence[1]};
            layer.pattern = {(uint32_t)pattern[0], (uint32_t)pattern[1]};
            layer.speed = values.span((n + "_speed").c_str());
            layer.modes = {values.integer((n + "_flip_h").c_str()), values.integer((n + "_flip_v").c_str()),
                           values.integer((n + "_order").c_str())};
            layer.loaded = extras.on(("loaded" + std::to_string(at)).c_str());
            uint32_t first = 0;
            for (Py_ssize_t k = 0; k < extras.size(("counts" + std::to_string(at)).c_str()); ++k) {
                layer.firsts.push_back(first);
                layer.counts.push_back((uint32_t)extras.integer(("counts" + std::to_string(at)).c_str(), k));
                first += layer.counts.back();
            }
            for (Py_ssize_t k = 0; k < extras.size(("rects" + std::to_string(at)).c_str()); ++k)
                layer.rects.push_back(extras.real(("rects" + std::to_string(at)).c_str(), k));
        }
    }
    uint32_t patterns(const Layer& layer, uint32_t sequence) const {
        if (layer.counts.empty())
            throw Fault{"a FluidSimulator2D .uvs of no sequences makes the game read before its sequence table"};
        return layer.counts[std::min<size_t>(sequence, layer.counts.size() - 1)];
    }
    void place(const Layer& layer, Block& b) const {
        const uint32_t sequence = b.state >> 1 & 0xff, pattern = b.state >> 9 & 0xff;
        std::array<float, 4> r = none;
        if (!layer.counts.empty()) {
            const size_t held = std::min<size_t>(sequence, layer.counts.size() - 1);
            const uint32_t size = layer.counts[held];
            if (size) {
                const size_t at = 4 * ((size_t)layer.firsts[held] + std::min(pattern, size - 1));
                r = {layer.rects[at], layer.rects[at + 1], layer.rects[at + 2], layer.rects[at + 3]};
            }
        }
        const bool across = b.state >> 17 & 1, down = b.state >> 18 & 1;
        b.rect = {across ? r[2] : r[0], down ? r[3] : r[1], across ? r[0] : r[2], down ? r[1] : r[3]};
    }
    void start(const Layer& layer, Block& b, Random& random) const {
        uint32_t sequence = layer.sequence[0];
        if (layer.sequence[1] - layer.sequence[0])
            sequence = random.next() % (layer.sequence[1] - layer.sequence[0]) + sequence;
        b.state = (b.state & 0xfffffe01u) + (sequence & 0xff) * 2;
        const uint32_t width = layer.pattern[1] - layer.pattern[0];
        const uint32_t pattern = width ? random.next() % width + layer.pattern[0] : layer.pattern[0];
        b.state = (b.state & 0xfffe01ffu) | (pattern & 0xff) << 9;
        const float drawn = (float)random.next();
        b.period = b.timer = period / ((layer.speed[1] - layer.speed[0]) * drawn * UNIT + layer.speed[0]);
        for (uint32_t at = 0; at < 3; ++at) {
            const uint32_t bit = 1u << (17 + at);
            if (layer.modes[at] == 2) b.state = (b.state & ~bit) | (random.next() & 1) << (17 + at);
            else if (layer.modes[at] == 1) b.state |= bit;
            else if (layer.modes[at] == 0) b.state &= ~bit;
        }
        place(layer, b);
    }
    void advance(const Layer& layer, Block& b, float delta) const {
        b.timer = b.timer - delta;
        if (b.timer < ZERO) {
            uint32_t count = (uint32_t)((int32_t)(int64_t)(-b.timer / b.period) + 1), moved = count;
            const uint32_t size = patterns(layer, b.state >> 1 & 0xff), at = b.state >> 9 & 0xff;
            if (!(b.state >> 19 & 1)) {
                const uint32_t next = (count * 0x200 + b.state) & 0x1fe00;
                b.state = (b.state & 0xfffe01ffu) | (next >> 9 < size ? next : 0);
            } else if (at < count) {
                bool more;
                do {
                    more = size <= count;
                    count -= size;
                } while (more && count);
                moved = size + count;
                b.state = (b.state & 0xfffe01ffu) | (count * 0xfffffe00u & 0x1fe00);
            } else {
                b.state = (b.state & 0xfffe01ffu) | ((at - count) & 0xff) << 9;
            }
            b.timer = (float)moved * b.period + b.timer;
        }
        place(layer, b);
    }
    void update(Engine& engine, Context& context, PyObject*) override {
        const float ratio = context.delta / frame;
        scale = ratio < ZERO ? ZERO : std::min(ratio, ONE);
        gathered = frame + gathered;
        const uint32_t taken = (uint32_t)(int64_t)std::floor(gathered * rate);
        gathered = (float)taken * step + gathered;
        steps = std::min(taken, most);
        reset = false;
        if (context.first) drawn = false;
        if (gated && layers[0].loaded && !(blocks[0].state & 1)) {
            blocks[0].state |= 1;
            Random random = engine.random(*this, 0);
            start(layers[0], blocks[0], random);
        }
        const std::array<float, 4>& r = blocks[0].rect;
        written = layers[0].loaded ? std::array<float, 4>{r[0], r[3], r[2], r[1]}
                                   : std::array<float, 4>{ZERO, ONE, ONE, ZERO};
        shown = scrolls[3];
    }
    std::vector<std::pair<const char*, std::vector<float>>> instance() const override {
        return {{"projection", {written.begin(), written.end()}}, {"scroll", {shown}},
                {"projected", {layers[0].loaded ? ONE : ZERO}}, {"size", {size.begin(), size.end()}},
                {"moved", {moved.begin(), moved.end()}},
                {"turn", {turn.begin(), turn.end()}}, {"at", {at.begin(), at.end()}},
                {"before", {before.begin(), before.end()}}, {"density", {rects[1].begin(), rects[1].end()}},
                {"turbulence", {rects[2].begin(), rects[2].end()}}, {"mask", {rects[3].begin(), rects[3].end()}},
                {"patterns", {(float)(blocks[1].state >> 1 & 0xff), (float)(blocks[1].state >> 9 & 0xff),
                              (float)(blocks[2].state >> 1 & 0xff), (float)(blocks[2].state >> 9 & 0xff),
                              (float)(blocks[3].state >> 1 & 0xff), (float)(blocks[3].state >> 9 & 0xff)}}};
    }
    bool draw(const Engine& engine, int64_t kind) {
        if (!running) return false;
        for (const auto& [layer, scroll] : {std::pair<size_t, size_t>{2, 0}, {1, 1}, {3, 2}}) {
            const std::array<float, 4>& r = blocks[layer].rect;
            const float u = ZERO, v = scrolls[scroll];
            if (layers[layer].loaded) rects[layer] = {u + r[0], r[2] + u, r[3] + v, v + r[1]};
        }
        const auto record = std::find_if(engine.records.begin(), engine.records.end(),
                                         [](const Record& held) { return held.alive; });
        if (record == engine.records.end()) return false;
        at = record->world();
        before = drawn ? previous : at;
        drawn = true;
        const float scalar = record->sizeScalar;
        size = {record->size[0] * scalar * record->sizeFix[0], record->size[1] * scalar * record->sizeFix[1]};
        if (record->useSizeMultiplier)
            size = {size[0] * record->sizeMultiplier[0], size[1] * record->sizeMultiplier[1]};
        if (kind == 1) {
            turn[0] = record->rotation[0];
            if (record->useRotationOffset) turn[0] = turn[0] + record->rotationOffset[0];
        } else if (kind == 3 || kind == 5 || kind == 15 || kind == 16) {
            turn = {HALF, ONE};
        } else {
            throw Fault{"a FluidSimulator2D under a ribbon length or polygon draws a frame REasy does not build"};
        }
        return true;
    }
    FluidDispatch dispatch(const Engine& engine, int64_t kind, const uint32_t* rows, size_t count, const Mat& a,
                           const Mat& b) {
        if (kind != 1)
            throw Fault{"a FluidSimulator2D under a polygon or ribbon reads an attribute direction no fill of its kind "
                        "sets"};
        using Q = Quat;
        FluidDispatch out;
        const float across = size[0] / (float)grid[0], down = size[1] / (float)grid[1];
        out.cell = down > across ? down : across;
        const auto [s, c] = turned(turn[0]);
        out.frame = {Q{c, s, ZERO, ZERO}, Q{-s, c, ZERO, ZERO}, Q{ZERO, ZERO, ONE, ZERO}, Q{ZERO, ZERO, ZERO, ONE}};
        const std::array<Q, 4> f = out.frame;
        const float dz = at[2] - before[2], dy = at[1] - before[1], dx = at[0] - before[0];
        const Vec carried = boundary ? ORIGIN : Vec{dx, dy, dz}, left = boundary ? Vec{dx, dy, dz} : ORIGIN;
        const float v = ZERO - left[1] * inherit, cz = ZERO + carried[2] * inherit, cy = ZERO + carried[1] * inherit;
        const float w = ZERO - left[2] * inherit, cx = carried[0] * inherit + ZERO, u = ZERO - left[0] * inherit;
        std::array<Q, 3> axes;
        for (size_t axis = 0; axis < 3; ++axis)
            for (size_t lane = 0; lane < 4; ++lane) {
                const float b0 = lane < 3 ? b[lane] : ZERO, b1 = lane < 3 ? b[4 + lane] : ZERO;
                const float b2 = lane < 3 ? b[8 + lane] : ZERO, w3 = lane < 3 ? ZERO : ONE;
                axes[axis][lane] = ((b0 * f[0][axis] + b1 * f[1][axis]) + b2 * f[2][axis]) + f[3][axis] * w3;
            }
        const Q &x = axes[0], &y = axes[1], &z = axes[2];
        out.moved = moved = {(z[0] * dz + y[0] * dy) + x[0] * dx, (z[1] * dz + y[1] * dy) + x[1] * dx};
        out.velocity = {(x[0] * cx + y[0] * cy) + z[0] * cz, lift * buoyancy + ((x[1] * cx + y[1] * cy) + z[1] * cz),
                        z[0] * w + (x[0] * u + y[0] * v), z[1] * w + (x[1] * u + y[1] * v)};
        out.frame[3] = {f[3][0] + at[0], f[3][1] + at[1], f[3][2] + at[2], f[3][3]};
        emit(engine, out, rows, count, a);
        return out;
    }
    void emit(const Engine& engine, FluidDispatch& out, const uint32_t* rows, size_t count, const Mat& a) const {
        const Vec right{a[0], a[1], a[2]}, camera{a[12], a[13], a[14]};
        Vec n;
        for (size_t lane = 0; lane < 3; ++lane) n[lane] = (NEGATIVE * a[lane] + NEGATIVE * a[4 + lane]) - a[8 + lane];
        const Vec normal{-n[0], -n[1], -n[2]};
        const Quat plane{normal[0], normal[1], normal[2],
                         normal[2] * at[2] + (normal[0] * at[0] + normal[1] * at[1])};
        const float epsilon = engine.constants.epsilon;
        for (size_t row = 0; row < count; ++row) {
            const uint32_t* r = rows + row * FluidDispatch::ROW;
            if (std::find(children.begin(), children.end(), r[0x20]) == children.end()) continue;
            float real[FluidDispatch::ROW];
            for (size_t at = 0; at < FluidDispatch::ROW; ++at) real[at] = bits(r[at]);
            const Vec p{real[1], real[2], real[3]}, axis{real[7], real[8], real[9]};
            const Vec ray{p[0] - camera[0], p[1] - camera[1], p[2] - camera[2]};
            FluidDispatch::Segment now, trail;
            float spin = ZERO;
            if (continuous && (r[0x1c] & 0xff)) {
                now = FluidDispatch::project(real[0x10], axis, p, ray, plane);
                spin = FluidDispatch::angle(now, right, n, plane, epsilon);
                trail = r[0x1c] >> 8 & 0xff ? FluidDispatch::trailed(engine, real, camera, plane, now) : now;
            } else {
                const float h = real[0x10] * HALF;
                now = trail = {{p[0] - h * axis[0], p[1] - h * axis[1], p[2] - h * axis[2]},
                               {p[0] + h * axis[0], p[1] + h * axis[1], p[2] + h * axis[2]}};
                if (layers[3].loaded)
                    spin = FluidDispatch::angle(FluidDispatch::project(real[0x10], axis, p, ray, plane), right, n,
                                                plane, epsilon);
            }
            const uint32_t e[27] = {raw(now.start[0]), raw(now.start[1]), raw(now.start[2]), r[0x12], raw(now.end[0]),
                                    raw(now.end[1]), raw(now.end[2]), r[0x11], r[0x13], r[0x14], r[0x15], r[0x16],
                                    r[0x17], r[0x18], r[0x19], raw(spread), raw(trail.start[0]), raw(trail.start[1]),
                                    raw(trail.start[2]), 0, raw(trail.end[0]), raw(trail.end[1]), raw(trail.end[2]),
                                    raw(spin), r[0x1a], r[0x1b],
                                    (r[0] & 4) | (r[0x1c] >> 24 & 0xff) << 1 | (r[0x1c] >> 16 & 0xff)};
            out.emitters.insert(out.emitters.end(), e, e + 27);
        }
    }
    void particle(Engine& engine, Record& record, size_t, Context& context) override {
        if (!running || !record.alive) return;
        reset = reset || record.start;
        const float delta = context.delta;
        Random random = engine.random(*this, record.spawnNo);
        if (layers[0].loaded) advance(layers[0], blocks[0], delta);
        for (size_t at = 0; at < 4; ++at) {
            float value = speeds[at] * delta + scrolls[at];
            if (ONE <= value) value = value - std::floor(value);
            else if (value < ZERO) value = value + std::ceil(-value);
            scrolls[at] = value;
        }
        for (const size_t at : {2, 1, 3}) {
            if (!layers[at].loaded) continue;
            if (!(blocks[at].state & 1)) {
                blocks[at].state |= 1;
                start(layers[at], blocks[at], random);
            } else {
                advance(layers[at], blocks[at], delta);
            }
        }
        if (drawn) previous = at;
    }
    std::vector<uint32_t> held(size_t) const override {
        std::vector<uint32_t> out{steps, raw(scale), (uint32_t)reset};
        for (const Block& b : blocks) {
            out.insert(out.end(), {b.state, raw(b.timer), raw(b.period)});
            for (const float value : b.rect) out.push_back(raw(value));
        }
        for (const float value : scrolls) out.push_back(raw(value));
        return out;
    }
};

struct FluidSource : Step {
    uint32_t word;
    float radius, length, density, force, scale, inner, densityJitter, forceJitter, fadeRadius, fadeSmooth;
    Vec direction, position = ORIGIN, held = ORIGIN, axis = ORIGIN, heldAxis = ORIGIN;
    uint32_t flags;

    FluidSource(const Values& values, const Values& extras)
        : word(0x10u | (uint32_t)(values.integer("type") == 0) | (uint32_t)(values.integer("type") == 1) << 1 |
               (uint32_t)(values.integer("type") == 2) << 2 | (uint32_t)values.on("world") << 3),
          radius(values.real("radius")), length(values.real("length")), density(values.real("density")),
          force(values.real("force")), scale(values.real("scale")), inner(values.real("inner")),
          densityJitter(values.real("density_jitter")), forceJitter(values.real("force_jitter")),
          fadeRadius(values.real("fade_radius")), fadeSmooth(values.real("fade_smooth")),
          flags((uint32_t)values.on("projected") | (uint32_t)values.on("continuous") << 8 |
                (uint32_t)values.on("overwrite") << 16 | (uint32_t)values.on("fading") << 24) {
        const auto [s, c] = turned(values.real("angle") * extras.real("degree") * extras.real("pi"));
        direction = {(-s + c * ZERO) + ZERO, (c + s * ZERO) + ZERO, ZERO};
    }
    void update(Engine&, Context& context, PyObject*) override {
        const Mat& m = context.final;
        if (context.first) position = {m[12], m[13], m[14]}, axis = {m[0], m[1], m[2]};
        held = position;
        position = {m[12], m[13], m[14]};
        heldAxis = axis;
        axis = {m[0], m[1], m[2]};
    }
    std::array<uint32_t, FluidDispatch::ROW> row(const Engine& engine, const Vec& at, uint32_t index) const {
        const Mat& m = engine.context.final;
        std::array<uint32_t, FluidDispatch::ROW> r{};
        const auto put = [&r](size_t slot, std::initializer_list<float> values) {
            for (const float value : values) r[slot++] = raw(value);
        };
        const float f9 = force * scale;
        put(1, {at[0], at[1], at[2], held[0], held[1], held[2], m[0], m[1], m[2], m[4], m[5], m[6], heldAxis[0],
                heldAxis[1], heldAxis[2], length, word & 5 ? f9 : ZERO, radius});
        Vec v;
        if (!(word & 2)) {
            v = word & 8 ? Vec{ZERO, f9, ZERO} : Vec{f9 * m[4], f9 * m[5], f9 * m[6]};
        } else {
            Vec d = direction;
            if (!(word & 8))
                d = {(d[0] * m[0] + d[1] * m[4]) + d[2] * m[8], (d[0] * m[1] + d[1] * m[5]) + d[2] * m[9],
                     (d[0] * m[2] + d[1] * m[6]) + d[2] * m[10]};
            const float size = std::sqrt(d[2] * d[2] + (d[0] * d[0] + d[1] * d[1]));
            const float k = size < engine.constants.epsilon ? ONE : ONE / size;
            v = {f9 * (d[0] * k), f9 * (d[1] * k), f9 * (d[2] * k)};
        }
        put(0x13, {v[0], v[1], v[2], inner, density, densityJitter, forceJitter, fadeRadius, fadeSmooth});
        r[0] = word & 7;
        r[0x1c] = flags;
        r[0x20] = index;
        return r;
    }
    std::vector<uint32_t> rows(const Engine& engine, uint32_t index) const {
        std::vector<uint32_t> out;
        for (const Record& record : engine.records)
            if (record.alive) {
                const std::array<uint32_t, FluidDispatch::ROW> r = row(engine, record.world(), index);
                out.insert(out.end(), r.begin(), r.end());
            }
        return out;
    }
};

struct Water : Step {
    struct Lane {
        Range appear, keep, vanish;
        int64_t type;
        bool on;
    };
    struct State {
        std::array<std::array<int32_t, 3>, 3> lives{};
        std::array<float, 3> values{};
    };
    static constexpr const char* LANES[3] = {"specular", "sheet", "gtob"};
    static constexpr int32_t ENDLESS = 0x7fffffff;
    std::array<Lane, 3> lanes;
    float scale;
    std::vector<State> states;

    Water(const Values& values, size_t count) : states(count) { read(values); }
    void read(const Values& values) {
        scale = values.real("scale");
        for (int at = 0; at < 3; ++at) {
            const std::string lane = LANES[at];
            lanes[at] = {values.range((lane + "_appear").c_str()), values.range((lane + "_keep").c_str()),
                         values.range((lane + "_vanish").c_str()), values.integer((lane + "_type").c_str()),
                         values.on((lane + "_on").c_str())};
        }
    }
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) read(Values{held});
    }
    static void live(const Lane& lane, std::array<int32_t, 3>& life, Random& random, int64_t frames, bool start,
                     bool living) {
        int32_t rest = life[0], phase = life[2];
        const auto next = [&](const Range& range, int32_t into) {
            rest = (int32_t)ranged(random.next(), range[0], range[1] + 1);
            life[1] = rest;
            phase = into;
        };
        if (start) next(lane.appear, 3);
        if (phase == 3 && rest < 1) {
            if (lane.type == 1) {
                life = {ENDLESS, ENDLESS, 4};
                return;
            }
            next(lane.keep, 5);
        }
        if (phase == 5 && rest < 1) {
            if (lane.type == 2) {
                rest = life[1] = ENDLESS;
                phase = 6;
            } else {
                next({0, 0}, 6);
            }
        }
        if (phase == 6 && !living) rest = 0;
        if (phase == 6 && rest < 1) next({0, 0}, 7);
        if (phase == 7 && rest < 1) next(lane.vanish, 8);
        life[2] = phase == 8 && rest < 1 ? 9 : phase;
        life[0] = life[2] != 9 && rest == ENDLESS ? rest : rest - (int32_t)frames;
    }
    static float value(const std::array<int32_t, 3>& life) {
        const float rate = (float)life[0] / (float)life[1];
        switch (life[2]) {
        case 2:
        case 3: return rate < ZERO ? ONE : rate < ONE ? ONE - rate : ZERO;
        case 4:
        case 5:
        case 6:
        case 7: return ONE;
        case 8: return rate < ZERO ? ZERO : rate < ONE ? rate : ONE;
        default: return ZERO;
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Random random = engine.random(*this, (uint32_t)slot);
        State& state = states[slot];
        for (int at = 0; at < 3; ++at) {
            if (lanes[at].on) live(lanes[at], state.lives[at], random, context.frames, record.start, record.hold > 0);
            const float held = lanes[at].on ? value(state.lives[at]) : ONE;
            state.values[at] = at < 2 ? held : lanes[at].on ? held * scale + ZERO : scale;
        }
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const State& state = states[slot];
        std::vector<uint32_t> out;
        for (const auto& life : state.lives)
            for (const int32_t word : life) out.push_back((uint32_t)word);
        for (const float word : state.values) out.push_back(raw(word));
        return out;
    }
};

struct Rgb : Step {
    struct State {
        std::array<std::array<int32_t, 3>, 2> lives{};
        std::array<float, 5> values{};
    };
    static constexpr const char* LANES[2] = {"green", "red"};
    std::array<Water::Lane, 2> lanes;
    float ratio;
    bool green_range, red_range, only_alpha;
    std::vector<State> states;

    Rgb(const Values& values, size_t count) : states(count) { read(values); }
    void read(const Values& values) {
        ratio = values.real("ratio");
        green_range = values.on("green_range");
        red_range = values.on("red_range");
        only_alpha = values.on("only_alpha");
        for (int at = 0; at < 2; ++at) {
            const std::string lane = LANES[at];
            lanes[at] = {values.range((lane + "_appear").c_str()), values.range((lane + "_keep").c_str()),
                         values.range((lane + "_vanish").c_str()), values.integer((lane + "_type").c_str()),
                         values.on((lane + "_on").c_str())};
        }
    }
    void update(Engine&, Context&, PyObject* held) override {
        if (held != Py_None) read(Values{held});
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        if (!record.alive) return;
        Random random = engine.random(*this, (uint32_t)slot);
        State& state = states[slot];
        const bool living = record.hold > 0;
        if (lanes[0].on) Water::live(lanes[0], state.lives[0], random, context.frames, record.start, living);
        state.values[0] = lanes[0].on ? Water::value(state.lives[0]) : ONE;
        float red = ratio;
        if (lanes[1].on) {
            Water::live(lanes[1], state.lives[1], random, context.frames, record.start, living);
            red = (ratio + -ONE) * Water::value(state.lives[1]) + ONE;
        }
        state.values[2] = red;
        state.values[1] = only_alpha ? ZERO : red;
        if (!record.start) return;
        state.values[4] = green_range ? real(random) : ZERO;
        state.values[3] = red_range ? real(random) : ZERO;
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const State& state = states[slot];
        std::vector<uint32_t> out;
        for (const auto& life : state.lives)
            for (const int32_t word : life) out.push_back((uint32_t)word);
        for (const float word : state.values) out.push_back(raw(word));
        return out;
    }
};

struct Clock {
    int32_t loop = 0;
    float previous = ZERO, now = ZERO;
};

struct Clip {
    int32_t loop;
    float last;
    bool bound;

    Clip(const Values& values, bool bound)
        : loop((int32_t)values.integer("loop")), last(values.real("last")), bound(bound) {}
    void tick(Clock& clock, float ratio, float step) const {
        if (clock.loop == -1 && bound) {
            clock.previous = clock.now;
            clock.now = ratio * last;
            if (last < clock.now) clock.previous = clock.now = ZERO;
            return;
        }
        if (clock.loop == 0 || clock.loop == 1) {
            clock.loop = 0;
            return;
        }
        clock.previous = clock.now;
        clock.now = step + clock.now;
        if (last < clock.now) clock.previous = clock.now = clock.loop != -1 && --clock.loop == 1 ? last : ZERO;
    }
    static std::vector<uint32_t> held(const Clock& clock) {
        return {(uint32_t)clock.loop, raw(clock.previous), raw(clock.now)};
    }
};

struct Tint : Step {
    struct State {
        Clock clock;
        uint32_t base = 0;
    };
    static constexpr const char* LANES[4] = {"red", "green", "blue", "alpha"};
    Clip clip;
    std::vector<Track> tracks;
    int64_t target;
    Recolor* recolor = nullptr;
    std::vector<State> states;

    Tint(const Values& values, const Values& extras, size_t count)
        : clip(values, values.on("bound")), target(extras.integer("needs")), states(count) {
        for (const char* lane : LANES) tracks.emplace_back(extras, lane);
    }
    void link(Engine& engine) override {
        recolor = dynamic_cast<Recolor*>(engine.steps[(size_t)target].get());
        if (!recolor) {
            PyErr_SetString(PyExc_TypeError, "the colour clip's step is not a recolor model");
            throw Raised{};
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        State& state = states[slot];
        if (record.start) state = {{clip.loop, ZERO, ZERO}, recolor->color};
        std::array<uint32_t, 4> lanes{};
        for (int lane = 0; lane < 4; ++lane)
            if (!tracks[lane].sample(state.clock.previous, state.clock.now, lanes[lane]))
                lanes[lane] = state.base >> 8 * lane;
        recolor->paint(record, recolor->starts[slot],
                       (lanes[2] & 0xff) << 16 | (lanes[1] & 0xff) << 8 | (lanes[0] & 0xff) | lanes[3] << 24);
        clip.tick(state.clock, record.ratio, context.delta * engine.constants.rate);
    }
    std::vector<uint32_t> held(size_t slot) const override {
        std::vector<uint32_t> out = Clip::held(states[slot].clock);
        out.push_back(states[slot].base);
        return out;
    }
};

struct Shift : Step {
    struct State {
        Clock clock;
        std::array<float, 9> lanes{};
    };
    static constexpr const char* LANES[9] = {"position_x", "position_y", "position_z", "rotation_x", "rotation_y",
                                             "rotation_z", "scale_x",    "scale_y",    "scale_z"};
    Clip clip;
    std::vector<Track> tracks;
    float degrees, radians;
    std::vector<State> states;

    Shift(const Values& values, const Values& extras, size_t count)
        : clip(values, values.on("bound")), degrees(extras.real("degrees", 0)), radians(extras.real("degrees", 1)),
          states(count) {
        for (const char* lane : LANES) tracks.emplace_back(extras, lane);
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        State& state = states[slot];
        if (record.start) state = {{clip.loop, ZERO, ZERO}, {ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ONE, ONE, ONE}};
        record.usePositionOffset = record.useRotationOffset = record.useSizeMultiplier = true;
        for (int lane = 0; lane < 9; ++lane) {
            const bool turned = lane / 3 == 1;
            float value = turned ? state.lanes[lane] * degrees : state.lanes[lane];
            tracks[lane].sample(state.clock.previous, state.clock.now, value);
            state.lanes[lane] = turned ? value * radians : value;
        }
        for (int at = 0; at < 3; ++at) {
            record.positionOffset[at] = state.lanes[at];
            record.rotationOffset[at] = state.lanes[3 + at];
            record.sizeMultiplier[at] = state.lanes[6 + at];
        }
        clip.tick(state.clock, record.ratio, context.delta * engine.constants.rate);
    }
    std::vector<uint32_t> held(size_t slot) const override {
        std::vector<uint32_t> out = Clip::held(states[slot].clock);
        for (const float lane : states[slot].lanes) out.push_back(raw(lane));
        return out;
    }
};

struct PtVelocity : Step {
    Vec direction{};
    float speed, least;
    Py_ssize_t lanes;
    bool clipped;

    PtVelocity(const Values& values, const Values& extras)
        : speed(values.real("speed") * extras.real("rate")), least(extras.real("least")),
          lanes(values.size("direction")), clipped(extras.on("clipped")) {
        for (Py_ssize_t lane = 0; lane < lanes; ++lane) direction[(size_t)lane] = values.real("direction", lane);
    }
    static Vec aimed(const Vec& d, float speed, float least) {
        const float size = d[2] * d[2] + (d[0] * d[0] + d[1] * d[1]);
        if (least > std::fabs(size)) return ORIGIN;
        const float k = speed / std::sqrt(size);
        return {d[0] * k, d[1] * k, d[2] * k};
    }
    void particle(Engine&, Record& record, size_t, Context&) override {
        if (clipped) return;
        record.useVelocityOffset = true;
        const Vec offset = aimed(direction, speed, least);
        std::copy_n(offset.begin(), lanes, record.velocityOffset.begin());
    }
};

struct VelocityClip : Step {
    struct State {
        Clock clock;
        std::array<float, 4> lanes{};
    };
    static constexpr const char* LANES[4] = {"x", "y", "z", "speed"};
    Clip clip;
    std::vector<Track> tracks;
    int64_t target;
    float rate, least;
    PtVelocity* base = nullptr;
    std::vector<State> states;

    VelocityClip(const Values& values, const Values& extras, size_t count)
        : clip(values, values.on("bound")), target(extras.integer("needs")), rate(extras.real("rate")),
          least(extras.real("least")), states(count) {
        for (const char* lane : LANES) tracks.emplace_back(extras, lane);
    }
    void link(Engine& engine) override {
        base = dynamic_cast<PtVelocity*>(engine.steps[(size_t)target].get());
        if (!base) {
            PyErr_SetString(PyExc_TypeError, "the velocity clip's step is not a particle velocity model");
            throw Raised{};
        }
    }
    void particle(Engine& engine, Record& record, size_t slot, Context& context) override {
        State& s = states[slot];
        if (record.start)
            s = {{clip.loop, ZERO, ZERO}, {base->direction[0], base->direction[1], base->direction[2], base->speed}};
        record.useVelocityOffset = true;
        for (int lane = 0; lane < 4; ++lane) tracks[lane].sample(s.clock.previous, s.clock.now, s.lanes[lane]);
        record.velocityOffset = PtVelocity::aimed({s.lanes[0], s.lanes[1], s.lanes[2]}, s.lanes[3] * rate, least);
        clip.tick(s.clock, record.ratio, context.delta * engine.constants.rate);
    }
    std::vector<uint32_t> held(size_t slot) const override {
        std::vector<uint32_t> out = Clip::held(states[slot].clock);
        for (const float lane : states[slot].lanes) out.push_back(raw(lane));
        return out;
    }
};

struct TransformClip : Step {
    Clip clip;
    std::vector<Track> tracks;
    float degrees, radians;
    int64_t target;
    bool builds;
    Transform* transform = nullptr;
    Clock clock;

    TransformClip(const Values& values, const Values& extras)
        : clip(values, false), degrees(extras.real("degrees", 0)), radians(extras.real("degrees", 1)),
          target(extras.integer("needs")), builds(extras.on("builds")) {
        for (const char* lane : Shift::LANES) tracks.emplace_back(extras, lane);
    }
    void link(Engine& engine) override {
        transform = dynamic_cast<Transform*>(engine.steps[(size_t)target].get());
        if (!transform) {
            PyErr_SetString(PyExc_TypeError, "the transform clip's step is not a transform model");
            throw Raised{};
        }
    }
    void update(Engine& engine, Context& context, PyObject*) override {
        if (context.first) clock = {clip.loop, ZERO, ZERO};
        for (int lane = 0; lane < 9; ++lane) {
            const bool turned = lane / 3 == 1;
            float& value = transform->current[lane / 3][lane % 3];
            float out = ZERO;
            const float held = turned ? value * degrees : value;
            const float sampled = tracks[lane].sample(clock.previous, clock.now, out) ? out : held;
            value = turned ? sampled * radians : sampled;
        }
        clip.tick(clock, ZERO, context.delta * engine.constants.rate);
        if (builds) transform->build(engine, context, true);
    }
    std::vector<uint32_t> held(size_t) const override { return Clip::held(clock); }
};

struct TransformClip2D : Step {
    static constexpr const char* LANES[5] = {"position_x", "position_y", "rotation", "scale_x", "scale_y"};
    Clip clip;
    std::vector<Track> tracks;
    float degrees, radians;
    int64_t target;
    bool builds;
    Transform2D* transform = nullptr;
    Clock clock;

    TransformClip2D(const Values& values, const Values& extras)
        : clip(values, false), degrees(extras.real("degrees", 0)), radians(extras.real("degrees", 1)),
          target(extras.integer("needs")), builds(extras.on("builds")) {
        for (const char* lane : LANES) tracks.emplace_back(extras, lane);
    }
    void link(Engine& engine) override {
        transform = dynamic_cast<Transform2D*>(engine.steps[(size_t)target].get());
        if (!transform) {
            PyErr_SetString(PyExc_TypeError, "the 2D transform clip's step is not a 2D transform model");
            throw Raised{};
        }
    }
    void update(Engine& engine, Context& context, PyObject*) override {
        if (context.first) clock = {clip.loop, ZERO, ZERO};
        for (int lane = 0; lane < 5; ++lane) {
            float& value = transform->work[lane];
            float out = ZERO;
            const float held = lane == 2 ? value * degrees : value;
            const float sampled = tracks[lane].sample(clock.previous, clock.now, out) ? out : held;
            value = lane == 2 ? sampled * radians : sampled;
        }
        clip.tick(clock, ZERO, context.delta * engine.constants.rate);
        if (builds) transform->build(engine, context, true);
    }
    std::vector<uint32_t> held(size_t) const override { return Clip::held(clock); }
};

struct AttractClip : Step {
    static constexpr const char* LANES[7] = {"offset_x", "offset_y", "offset_z", "force",
                                             "reversal", "distance", "resist"};
    Clip clip;
    std::vector<Track> tracks;
    int64_t target;
    Attractor* attractor = nullptr;
    Clock clock;
    std::array<float, 7> kept{};

    AttractClip(const Values& values, const Values& extras) : clip(values, false), target(extras.integer("needs")) {
        for (const char* lane : LANES) tracks.emplace_back(extras, lane);
    }
    void link(Engine& engine) override {
        attractor = dynamic_cast<Attractor*>(engine.steps[(size_t)target].get());
        if (!attractor) {
            PyErr_SetString(PyExc_TypeError, "the attractor clip's step is not an attractor model");
            throw Raised{};
        }
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        const auto code = [held](int lane) { return held == Py_None ? 0 : whole(PyTuple_GET_ITEM(held, lane)); };
        float* const lanes[7] = {&attractor->offset[0], &attractor->offset[1], &attractor->offset[2], &attractor->force,
                                 &attractor->reversal, &attractor->distance, &attractor->resist};
        if (context.first)
            clock = {clip.loop, ZERO, ZERO};
        else
            for (int lane = 0; lane < 7; ++lane)
                if (!code(lane)) *lanes[lane] = kept[(size_t)lane];
        for (int lane = 0; lane < 3 && attractor->type == 0; ++lane)
            if (float out = ZERO; tracks[(size_t)lane].sample(clock.previous, clock.now, out) && code(lane) != 2)
                *lanes[lane] = out;
        for (int lane = 3; lane < 7; ++lane) {
            float out = *lanes[lane];
            tracks[(size_t)lane].sample(clock.previous, clock.now, out);
            if (code(lane) != 2) *lanes[lane] = out > ZERO ? out : ZERO;
        }
        for (int lane = 0; lane < 7; ++lane) kept[(size_t)lane] = *lanes[lane];
        clip.tick(clock, ZERO, context.delta * engine.constants.rate);
    }
    std::vector<uint32_t> held(size_t) const override { return Clip::held(clock); }
};

struct PolygonClip : Step {
    static constexpr const char* TONES[8] = {"red",       "green",       "blue",       "alpha",
                                             "range_red", "range_green", "range_blue", "range_alpha"};
    static constexpr const char* LANES[12] = {"turn_x", "turn_x_range", "turn_y", "turn_y_range",
                                              "turn_z", "turn_z_range", "scalar", "scalar_range",
                                              "x",      "x_range",      "y",      "y_range"};
    Clip clip;
    std::vector<Track> tones, tracks;
    float degrees, radians;
    int64_t target;
    Polygon* polygon = nullptr;
    Clock clock;
    std::array<Tone, 2> kept_tones{};
    std::array<float, 12> kept{};
    bool ran = false;

    PolygonClip(const Values& values, const Values& extras)
        : clip(values, false), degrees(extras.real("degrees", 0)), radians(extras.real("degrees", 1)),
          target(extras.integer("needs")) {
        for (const char* lane : TONES) tones.emplace_back(extras, lane);
        for (const char* lane : LANES) tracks.emplace_back(extras, lane);
    }
    void link(Engine& engine) override {
        polygon = dynamic_cast<Polygon*>(engine.steps[(size_t)target].get());
        if (!polygon) {
            PyErr_SetString(PyExc_TypeError, "the polygon clip's step is not a polygon model");
            throw Raised{};
        }
    }
    void update(Engine& engine, Context& context, PyObject* held) override {
        const auto code = [held](int lane) { return held == Py_None ? 0 : whole(PyTuple_GET_ITEM(held, lane)); };
        Tone* const pairs[2] = {&polygon->color, &polygon->reach};
        float* const lanes[12] = {&polygon->turns[0][0], &polygon->turns[0][1], &polygon->turns[1][0],
                                  &polygon->turns[1][1], &polygon->turns[2][0], &polygon->turns[2][1],
                                  &polygon->scalar[0],   &polygon->scalar[1],   &polygon->x[0],
                                  &polygon->x[1],        &polygon->y[0],        &polygon->y[1]};
        if (context.first) clock = {clip.loop, ZERO, ZERO};
        if (ran) {
            for (int at = 0; at < 2; ++at)
                for (int lane = 0; lane < 4; ++lane)
                    if (!code(at * 2 + (lane == 3))) (*pairs[at])[(size_t)lane] = kept_tones[(size_t)at][(size_t)lane];
            for (int lane = 0; lane < 12; ++lane)
                if (!code(lane + 4)) *lanes[lane] = kept[(size_t)lane];
        }
        ran = true;
        for (int at = 0; at < 2; ++at)
            for (int lane = 0; lane < 4; ++lane)
                if (uint32_t out = 0; code(at * 2 + (lane == 3)) != 2 &&
                                      tones[(size_t)(at * 4 + lane)].sample(clock.previous, clock.now, out))
                    (*pairs[at])[(size_t)lane] = (uint8_t)out;
        for (int lane = 0; lane < 6; ++lane) {
            float out = *lanes[lane] * degrees;
            tracks[(size_t)lane].sample(clock.previous, clock.now, out);
            if (code(lane + 4) != 2) *lanes[lane] = out * radians;
        }
        for (int lane = 6; lane < 12; ++lane)
            if (float out = ZERO; tracks[(size_t)lane].sample(clock.previous, clock.now, out) && code(lane + 4) != 2)
                *lanes[lane] = out;
        for (int at = 0; at < 2; ++at) kept_tones[(size_t)at] = *pairs[at];
        for (int lane = 0; lane < 12; ++lane) kept[(size_t)lane] = *lanes[lane];
        clip.tick(clock, ZERO, context.delta * engine.constants.rate);
    }
    std::vector<uint32_t> held(size_t) const override { return Clip::held(clock); }
};

Tone tone_of(uint32_t word) {
    return {(uint8_t)word, (uint8_t)(word >> 8), (uint8_t)(word >> 16), (uint8_t)(word >> 24)};
}

uint32_t gradient(uint32_t low, uint32_t high, float rate) {
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane) {
        const float a = (float)(low >> 8 * lane & 0xff), value = rate * ((float)(high >> 8 * lane & 0xff) - a) + a;
        const uint32_t byte = WHITE < value ? 0xff : ZERO <= value ? (uint32_t)(int32_t)value & 0xff : 0;
        out |= byte << 8 * lane;
    }
    return out;
}

struct Mixer : Step {
    struct Block {
        uint32_t start = 0, target = 0;
        float rate = ZERO;
    };
    bool fixed;
    int64_t mode;
    float rate;
    std::vector<uint32_t> colors;
    std::vector<Block> blocks;

    Mixer(const Values& values, const Values& extras, size_t count)
        : fixed(values.on("fixed")), mode(values.integer("mode")), rate(values.real("rate")), blocks(count) {
        for (Py_ssize_t at = 0; at < extras.size("colors"); ++at)
            colors.push_back((uint32_t)extras.integer("colors", at));
        if (colors.size() < (mode ? 1u : 2u))
            throw Fault{"a colour mixer without colours to pick from makes the game divide by zero"};
    }
    void particle(Engine& engine, Record& record, size_t slot, Context&) override {
        Block& block = blocks[slot];
        if (record.start) {
            block.start = word_of(record.color);
            block.rate = rate;
            Random random = engine.random(*this, (uint32_t)slot);
            const uint32_t first = random.next();
            if (mode) {
                block.target = colors[first % colors.size()];
            } else {
                const uint32_t at = first % (uint32_t)(colors.size() - 1);
                block.target = gradient(colors[at], colors[at + 1], (float)random.next() * UNIT);
            }
        }
        record.color = tone_of(gradient(block.start, block.target, fixed ? block.rate : rate));
    }
    std::vector<uint32_t> held(size_t slot) const override {
        const Block& block = blocks[slot];
        return {block.start, block.target, raw(block.rate)};
    }
};

struct MixerClip : Step {
    Clip clip;
    Track track;
    int64_t target;
    Mixer* mixer = nullptr;
    float base = ZERO;
    Clock clock;

    MixerClip(const Values& values, const Values& extras)
        : clip(values, false), track(extras, "rate"), target(extras.integer("needs")) {}
    void link(Engine& engine) override {
        mixer = dynamic_cast<Mixer*>(engine.steps[(size_t)target].get());
        if (!mixer) {
            PyErr_SetString(PyExc_TypeError, "the colour mixer clip's step is not a mixer model");
            throw Raised{};
        }
        base = mixer->rate;
    }
    void update(Engine& engine, Context& context, PyObject*) override {
        if (context.first) clock = {clip.loop, ZERO, ZERO};
        float out = base;
        track.sample(clock.previous, clock.now, out);
        mixer->rate = out;
        clip.tick(clock, ZERO, context.delta * engine.constants.rate);
    }
    std::vector<uint32_t> held(size_t) const override { return Clip::held(clock); }
};

struct Painted : Step {
    uint32_t color, reach;
    bool ranged;
    Pair turn, scalar, x, y;
    float fix = ZERO;

    explicit Painted(const Values& values)
        : color(word_of(values.tone("color"))), reach(word_of(values.tone("range"))), ranged(values.on("ranged")),
          turn(values.span("turn")), scalar(values.span("scalar")), x(values.span("x")), y(values.span("y")) {}
    void update(Engine&, Context& context, PyObject* held) override {
        const Values values{held};
        color = word_of(values.tone("color"));
        reach = word_of(values.tone("range"));
        turn = values.span("turn");
        scalar = values.span("scalar");
        x = values.span("x");
        y = values.span("y");
        fix = ZERO;
        for (int at = 0; at < 3; ++at) {
            const float scaled = context.scale[at] * context.held[at];
            fix = scaled > fix ? scaled : fix;
        }
    }
    void particle(Engine& engine, Record& record, size_t, Context&) override {
        if (!record.alive) return;
        Random random = engine.random(*this, record.spawnNo);
        if (!ranged)
            record.color = tone_of(color);
        else if (record.start)
            record.color = tone_of(gradient(color, reach, (float)random.next() * UNIT));
        if (record.start) {
            record.sizeScalar = engine.drawn(random, scalar);
            const float wide = engine.drawn(random, x);
            const float tall = engine.drawn(random, y);
            record.size = {wide, tall, record.size[2]};
            record.rotation[0] = engine.drawn(random, turn);
        }
        record.sizeFix = {fix, fix};
    }
};

struct Formula : Step {
    struct Variable {
        int64_t role;
        float value;
    };
    struct Slot {
        int64_t op = -1;
        std::vector<int64_t> codes;
        std::vector<float> constants;
        std::vector<Variable> variables;
    };
    static constexpr const char* CALLS[] = {
        "pow", "multiply", "divide", "modulo", "add", "subtract", "negate", "sin", "cos", "asin", "acos", "floor",
        "ceil", "log", "log10", "exp", "abs", "saturate", "sin_degrees", "cos_degrees", "asin_degrees",
        "acos_degrees", "lerp", "clamp", "smoothstep", "min", "max", "remap"};
    static constexpr int ARITY[] = {2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 2, 2, 5};
    std::array<Slot, 9> slots;
    std::vector<float> stack;
    float turn, half, pi, scale, unit, epsilon, start = ZERO;
    int64_t stride, entry;
    bool turned;
    PyObject* draw = nullptr;

    explicit Formula(const Values& extras)
        : turn(extras.real("degrees", 0)), half(extras.real("degrees", 1)), pi(extras.real("degrees", 2)),
          scale(extras.real("hash", 0)), unit(extras.real("hash", 1)), epsilon(extras.real("epsilon")),
          stride(extras.integer("hash", 2)), entry(extras.integer("hash", 3)), turned(extras.on("turned")) {
        PyObject* formulas = extras.entry("formulas");
        for (Py_ssize_t at = 0; at < 9; ++at) {
            const Ref held(PySequence_GetItem(formulas, at));
            if (held.object != Py_None) parse(held.object, slots[(size_t)at]);
        }
    }
    static void parse(PyObject* held, Slot& s) {
        const Ref op(PySequence_GetItem(held, 0)), tokens(PySequence_GetItem(held, 1)),
            variables(PySequence_GetItem(held, 2));
        s.op = whole(op.object);
        for (Py_ssize_t at = 0, n = PySequence_Size(tokens.object); at < n; ++at) {
            const Ref token(PySequence_GetItem(tokens.object, at));
            if (PyFloat_Check(token.object)) {
                s.codes.push_back(-1);
                s.constants.push_back((float)checked(PyFloat_AsDouble(token.object)));
            } else if (PyLong_Check(token.object)) {
                s.codes.push_back(-2 - whole(token.object));
            } else {
                const char* name = PyUnicode_AsUTF8(token.object);
                if (!name) throw Raised{};
                const auto found = std::find_if(std::begin(CALLS), std::end(CALLS),
                                                [name](const char* call) { return std::strcmp(call, name) == 0; });
                if (found == std::end(CALLS)) throw Fault{"a formula calls a function the game's formulas lack"};
                s.codes.push_back(found - std::begin(CALLS));
            }
        }
        for (Py_ssize_t at = 0, n = PySequence_Size(variables.object); at < n; ++at) {
            const Ref pair(PySequence_GetItem(variables.object, at));
            const Ref role(PySequence_GetItem(pair.object, 0)), value(PySequence_GetItem(pair.object, 1));
            s.variables.push_back({whole(role.object), (float)checked(PyFloat_AsDouble(value.object))});
        }
    }
    void update(Engine&, Context&, PyObject* held) override {
        draw = PyTuple_GET_ITEM(held, 0);
        start = (float)checked(PyFloat_AsDouble(PyTuple_GET_ITEM(held, 1)));
        Py_ssize_t at = 2;
        for (Slot& s : slots)
            for (Variable& v : s.variables)
                if (v.role == 0) v.value = (float)checked(PyFloat_AsDouble(PyTuple_GET_ITEM(held, at++)));
    }
    float drawn() const {
        const Ref value(PyObject_CallNoArgs(draw));
        const unsigned long long word = PyLong_AsUnsignedLongLong(value.object);
        if (word == (unsigned long long)-1 && PyErr_Occurred()) throw Raised{};
        return (float)(int64_t)word * unit;
    }
    float hashed(const Record& record, size_t slot, int64_t ordinal) const {
        const uint32_t place = (uint32_t)((int64_t)slot * stride + ordinal * entry) & 0xffff;
        const uint32_t seed = (uint32_t)_mm_cvttss_si64(_mm_set_ss(start * scale)) + place + record.spawnNo;
        return (float)(int64_t)xorshift(xorshift(seed)) * unit;
    }
    static float least(float a, float b) { return a < b ? a : b; }
    static float most(float a, float b) { return a > b ? a : b; }
    static float saturated(float x) { return least(ONE, most(ZERO, least(x, ONE))); }
    float called(int64_t code, const float* a) const {
        switch (code) {
            case 0: return power_of(a[0], a[1]);
            case 1: return a[0] * a[1];
            case 2: return std::fabs(a[1]) <= epsilon ? ZERO : a[0] / a[1];
            case 3: return remainder_of(a[0], a[1]);
            case 4: return a[0] + a[1];
            case 5: return a[0] - a[1];
            case 6: return -a[0];
            case 7: return sine_of(a[0]);
            case 8: return cosine_of(a[0]);
            case 9: return arcsine_of(a[0]);
            case 10: return arc_of(a[0]);
            case 11: return std::floor(a[0]);
            case 12: return std::ceil(a[0]);
            case 13: return log_of(a[0]);
            case 14: return log10_of(a[0]);
            case 15: return exp_of(a[0]);
            case 16: return std::fabs(a[0]);
            case 17: return saturated(a[0]);
            case 18: return sine_of(a[0] * half * pi);
            case 19: return cosine_of(a[0] * half * pi);
            case 20: return arcsine_of(a[0]) * turn;
            case 21: return arc_of(a[0]) * turn;
            case 22: return saturated(a[2]) * (a[1] - a[0]) + a[0];
            case 23: return a[0] < a[1] ? a[1] : least(a[0], a[2]);
            case 24: return smoothed(a[0], a[1], a[2]);
            case 25: return least(a[0], a[1]);
            case 26: return most(a[1], a[0]);
            default: return remapped(a[0], a[1], a[2], a[3], a[4]);
        }
    }
    static float smoothed(float low, float high, float x) {
        if (low >= x) return ZERO;
        if (x >= high) return ONE;
        const float rate = saturated((x - low) / (high - low));
        return rate * rate * (3.0f - (rate + rate));
    }
    static float remapped(float x, float a, float b, float c, float d) {
        const bool swapped = a > b;
        const float low = swapped ? b : a, high = swapped ? a : b, first = swapped ? d : c, last = swapped ? c : d;
        if (low >= x) return first;
        if (x >= high) return last;
        return (last - first) * saturated((x - low) / (high - low)) + first;
    }
    float solve(const Slot& s) {
        stack.assign(1, ZERO);
        size_t constant = 0;
        for (const int64_t code : s.codes) {
            if (code == -1) {
                stack.push_back(s.constants[constant++]);
            } else if (code < -1) {
                stack.push_back(s.variables[(size_t)(-2 - code)].value);
            } else {
                const size_t count = (size_t)ARITY[code], cut = stack.size() - count;
                const float out = called(code, &stack[cut]);
                stack.resize(cut);
                stack.push_back(out);
            }
        }
        return stack.back();
    }
    static float combined(int64_t op, float base, float value) {
        switch (op) {
            case 0: return base + value;
            case 1: return base - value;
            case 2: return base * value;
            case 3: return base / value;
            case 4: return value;
            default: return ZERO;
        }
    }
    void particle(Engine&, Record& record, size_t slot, Context&) override {
        int64_t ordinal = 0;
        for (size_t at = 0; at < 9; ++at) {
            Slot& s = slots[at];
            if (s.op < 0) continue;
            for (Variable& v : s.variables) {
                if (v.role == 2) v.value = record.frame;
                if (v.role == 3) v.value = hashed(record, slot, ordinal++);
                if (v.role == 4) v.value = drawn();
                if (v.role == 5) {
                    const float d = drawn();
                    v.value = d + d + -ONE;
                }
            }
            const float value = solve(s);
            float& field = at < 3 ? record.positionOffset[at]
                           : at < 6 ? record.rotationOffset[at - 3] : record.sizeMultiplier[at - 6];
            field = at < 3 || at > 5 || turned ? combined(s.op, field, value)
                                               : combined(s.op, field * turn, value) * half * pi;
        }
    }
};

std::unique_ptr<Step> built(const std::string& model, const Values& values, const Values& extras, size_t count) {
    if (model == "painted") return std::make_unique<Painted>(values);
    if (model == "timer") return std::make_unique<Timer>(count);
    if (model == "offsets") return std::make_unique<Offsets>(values, extras);
    if (model == "assign") return std::make_unique<Assign>(values, extras);
    if (model == "destination") return std::make_unique<Destination>(values, extras, count);
    if (model == "recolor") return std::make_unique<Recolor>(values, extras, count);
    if (model == "tint") return std::make_unique<Tint>(values, extras, count);
    if (model == "shift") return std::make_unique<Shift>(values, extras, count);
    if (model == "scroll") return std::make_unique<Scroll>(values, extras, count);
    if (model == "texture") return std::make_unique<TextureUnit>(values, extras, count);
    if (model == "fluid") return std::make_unique<Fluid>(values, extras);
    if (model == "fluid_source") return std::make_unique<FluidSource>(values, extras);
    if (model == "water") return std::make_unique<Water>(values, count);
    if (model == "rgb") return std::make_unique<Rgb>(values, count);
    if (model == "orbit") return std::make_unique<Orbit>(values, extras, count);
    if (model == "pt_orbit") return std::make_unique<PtOrbit>(values, extras, count);
    if (model == "orbit2d") return std::make_unique<Orbit2D>(values, extras, count);
    if (model == "pt_orbit2d") return std::make_unique<PtOrbit2D>(values, extras, count);
    if (model == "shape2d") return std::make_unique<Shape2D>(values, extras);
    if (model == "velocity2d") return std::make_unique<Velocity2D>(values, extras, count);
    if (model == "mechanics2d") return std::make_unique<Mechanics2D>(extras);
    if (model == "billboard2d") return std::make_unique<Billboard2D>(values, extras);
    if (model == "path") return std::make_unique<Path>(values, extras, count);
    if (model == "local_orbit") return std::make_unique<LocalOrbit>(extras);
    if (model == "transform_clip") return std::make_unique<TransformClip>(values, extras);
    if (model == "transform2d_clip") return std::make_unique<TransformClip2D>(values, extras);
    if (model == "mixer") return std::make_unique<Mixer>(values, extras, count);
    if (model == "mixer_clip") return std::make_unique<MixerClip>(values, extras);
    if (model == "transform") return std::make_unique<Transform>(values, extras);
    if (model == "launch") return std::make_unique<Launch>(values, extras, count);
    if (model == "modifier") return std::make_unique<Modifier>(values, extras);
    if (model == "transform2d") return std::make_unique<Transform2D>(values, extras);
    if (model == "modifier2d") return std::make_unique<Modifier2D>(values, extras);
    if (model == "reform2d") return std::make_unique<Reform2D>(values, extras);
    if (model == "delay") return std::make_unique<Delay>(values, extras);
    if (model == "reform") return std::make_unique<Reform>(values, extras);
    if (model == "noise") return std::make_unique<Noise>(values, extras, count);
    if (model == "wind") return std::make_unique<Wind>(values, count);
    if (model == "parent") return std::make_unique<Parent>(values, extras, count);
    if (model == "spawn") return std::make_unique<Emission>(values, count);
    if (model == "shape") return std::make_unique<Shape>(values, extras);
    if (model == "velocity") return std::make_unique<Velocity>(values, extras, count);
    if (model == "mechanics") return std::make_unique<Mechanics>(extras);
    if (model == "attractor") return std::make_unique<Attractor>(values, extras, count);
    if (model == "vanish") return std::make_unique<Vanish>(values, extras, count);
    if (model == "repeat") return std::make_unique<Repeat>(values, count);
    if (model == "collide") return std::make_unique<Collide>(values, extras, count);
    if (model == "collider") return std::make_unique<Collider>(values, extras, count);
    if (model == "project") return std::make_unique<Project>(values, extras, count);
    if (model == "attract_clip") return std::make_unique<AttractClip>(values, extras);
    if (model == "polygon_clip") return std::make_unique<PolygonClip>(values, extras);
    if (model == "formula") return std::make_unique<Formula>(extras);
    if (model == "pt_velocity") return std::make_unique<PtVelocity>(values, extras);
    if (model == "velocity_clip") return std::make_unique<VelocityClip>(values, extras, count);
    if (model == "scale") return std::make_unique<Scale>(values, extras, count);
    if (model == "rotate") return std::make_unique<Rotate>(values, count);
    if (model == "blink") return std::make_unique<Blink>(values, count);
    if (model == "normal") return std::make_unique<Normal>(values);
    if (model == "billboard") return std::make_unique<Billboard>(values);
    if (model == "trail") return std::make_unique<Trail>(values, extras, count);
    if (model == "ribbon_trail") return std::make_unique<RibbonTrail>(values, count);
    if (model == "trail_material") return std::make_unique<MaterialTrail>(values, extras, count);
    if (model == "nodraw") return std::make_unique<NoDraw>(values);
    if (model == "polygon") return std::make_unique<Polygon>(values, extras, count);
    if (model == "mesh") return std::make_unique<Mesh>(values, extras, count);
    if (model == "plain") return std::make_unique<Plain>();
    if (model == "ribbon_length") return std::make_unique<Ribbon>(values, count);
    if (model == "ribbon_light") return std::make_unique<Lightweight>(values, count);
    if (model == "grouped") return std::make_unique<Grouped>(values, extras);
    if (model == "bare") return std::make_unique<Step>();
    if (model == "node") return std::make_unique<Node>();
    if (model == "ribbon_follow") return std::make_unique<Follow>(values, extras, count);
    if (model == "ribbon_chain") return std::make_unique<Chain>(values, extras, count);
    if (model == "ribbon_fixend") return std::make_unique<FixEnd>(values, extras, count);
    if (model == "jointed") return std::make_unique<Jointed>(values, count);
    if (model == "joint_scale") return std::make_unique<JointScale>(values, count);
    if (model == "flow") return std::make_unique<Flow>(values, extras, count);
    if (model == "fluid_particles") return std::make_unique<FluidParticles>(values, extras);
    if (model == "point_cloud") return std::make_unique<PointCloud>(values, extras);
    if (model == "layout") return std::make_unique<Layout>(values, extras);
    if (model == "ribbon_strain") return std::make_unique<Strain>(values, extras, count);
    if (model == "lightning") return std::make_unique<Lightning>(values, extras, count);
    if (model == "lightning_expensive") return std::make_unique<Expensive>(values, extras, count);
    PyErr_Format(PyExc_ValueError, "motion model %s has no step", model.c_str());
    throw Raised{};
}

std::vector<Step*> listed(const Engine& engine, PyObject* indices) {
    const Ref fast(PySequence_Fast(indices, "expected a list of step indices"));
    std::vector<Step*> out;
    for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(fast.object); ++at) {
        const int64_t index = whole(PySequence_Fast_GET_ITEM(fast.object, at));
        if (index < 0 || (size_t)index >= engine.steps.size()) {
            PyErr_SetString(PyExc_IndexError, "a step index is out of range");
            throw Raised{};
        }
        out.push_back(engine.steps[(size_t)index].get());
    }
    return out;
}

Constants constants_of(const Values& floats, const Values& doubles) {
    Constants out{};
    out.rate = floats.constant("rate");
    out.second = floats.constant("second");
    out.hour = floats.constant("hour");
    out.gravity = floats.constant("gravity");
    out.epsilon = floats.constant("epsilon");
    out.small = floats.constant("small");
    out.least = floats.constant("least");
    out.turn = floats.constant("turn");
    out.whole = floats.constant("whole");
    out.aligned = floats.constant("aligned");
    out.most = floats.constant("most");
    out.large = floats.constant("large");
    out.volume = floats.constant("volume");
    out.amount = floats.constant("amount");
    out.quarter = floats.constant("quarter");
    out.tiniest = floats.constant("tiniest");
    out.straight = checked(PyFloat_AsDouble(doubles.entry("straight")));
    out.tiny = checked(PyFloat_AsDouble(doubles.entry("tiny")));
    return out;
}

struct Motion {
    PyObject_HEAD
    Engine* engine;
    PyObject* error;
};

template <typename Body>
PyObject* guarded(PyObject* error, Body body) {
    try {
        return body();
    } catch (const Raised&) {
        return nullptr;
    } catch (const Fault& fault) {
        PyErr_SetString(error, fault.message);
        return nullptr;
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

std::unique_ptr<Engine> engine_of(PyObject* steps, PyObject* lists, Py_ssize_t type, const Values& floats,
                                  const Values& doubles, Py_ssize_t count, bool flat) {
    auto engine = std::make_unique<Engine>();
    engine->flat = flat;
    engine->constants = constants_of(floats, doubles);
    engine->context.volume = engine->constants.volume;
    engine->context.amount = engine->constants.amount;
    engine->records.resize((size_t)count);
    if (flat)
        for (Record& record : engine->records) record.vanish = 0;
    const Ref fast(PySequence_Fast(steps, "expected a list of steps"));
    for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(fast.object); ++at) {
        PyObject *model, *values, *extras;
        unsigned int salt;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(fast.object, at), "UIOO!", &model, &salt, &values,
                              &PyDict_Type, &extras))
            throw Raised{};
        if (values != Py_None && !PyDict_Check(values)) {
            PyErr_SetString(PyExc_TypeError, "a step's values must be a dict or None");
            throw Raised{};
        }
        const char* name = PyUnicode_AsUTF8(model);
        if (!name) throw Raised{};
        auto step = built(name, Values{values}, Values{extras}, (size_t)count);
        step->salt = salt;
        step->index = engine->steps.size();
        engine->steps.push_back(std::move(step));
    }
    if (type < -1 || type >= (Py_ssize_t)engine->steps.size()) {
        PyErr_SetString(PyExc_IndexError, "the type step index is out of range");
        throw Raised{};
    }
    engine->type = type < 0 ? nullptr : engine->steps[(size_t)type].get();
    for (auto& step : engine->steps) step->link(*engine);
    PyObject *updates, *early, *late, *after, *opening, *priming;
    if (!PyArg_ParseTuple(lists, "OOOOOO", &updates, &early, &late, &after, &opening, &priming)) throw Raised{};
    engine->updates = listed(*engine, updates);
    engine->early = listed(*engine, early);
    engine->late = listed(*engine, late);
    engine->after = listed(*engine, after);
    engine->opening = listed(*engine, opening);
    engine->priming = listed(*engine, priming);
    const auto at = std::find(engine->updates.begin(), engine->updates.end(), engine->parent);
    engine->composed = at == engine->updates.end() ? 0 : (size_t)(at - engine->updates.begin()) + 1;
    return engine;
}

PyObject* motion_new(PyTypeObject* kind, PyObject* args, PyObject*) {
    PyObject *steps, *lists, *floats, *doubles, *error;
    Py_ssize_t type, count;
    int flat;
    if (!PyArg_ParseTuple(args, "O!O!nO!O!nOp", &PyList_Type, &steps, &PyTuple_Type, &lists, &type, &PyDict_Type,
                          &floats, &PyDict_Type, &doubles, &count, &error, &flat))
        return nullptr;
    if (count < 0) {
        PyErr_SetString(PyExc_ValueError, "the particle count is negative");
        return nullptr;
    }
    auto* self = (Motion*)kind->tp_alloc(kind, 0);
    if (!self) return nullptr;
    Py_INCREF(error);
    self->error = error;
    PyObject* made = guarded(error, [&]() -> PyObject* {
        self->engine = engine_of(steps, lists, type, Values{floats}, Values{doubles}, count, flat).release();
        return (PyObject*)self;
    });
    if (!made) Py_DECREF(self);
    return made;
}

void motion_dealloc(Motion* self) {
    delete self->engine;
    Py_XDECREF(self->error);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

bool slot_of(const Motion* self, Py_ssize_t slot) {
    if (slot >= 0 && (size_t)slot < self->engine->records.size()) return true;
    PyErr_SetString(PyExc_IndexError, "particle slot out of range");
    return false;
}

bool owned(PyObject* owner) {
    if (owner == Py_None || (PyTuple_Check(owner) && PyTuple_GET_SIZE(owner) == 16)) return true;
    PyErr_SetString(PyExc_ValueError, "the owner must be None or its world matrix as a 16-float tuple");
    return false;
}

bool joints_ok(PyObject* found, size_t steps) {
    PyObject *key, *value;
    Py_ssize_t at = 0;
    while (PyDict_Next(found, &at, &key, &value)) {
        const bool point = PyTuple_Check(key) && PyTuple_GET_SIZE(key) == 2 && PyLong_Check(PyTuple_GET_ITEM(key, 0))
                           && PyLong_Check(PyTuple_GET_ITEM(key, 1));
        PyObject* step = point ? PyTuple_GET_ITEM(key, 0) : key;
        if (!(point || PyLong_Check(key)) || PyLong_AsSize_t(step) >= steps
            || (point && PyLong_AsSize_t(PyTuple_GET_ITEM(key, 1)) == (size_t)-1)
            || (value != Py_None && !owned(value))) {
            PyErr_Clear();
            PyErr_SetString(PyExc_ValueError,
                            "the joints must map step indices or (step, point) pairs to None or 16-float tuples");
            return false;
        }
    }
    return true;
}

PyObject* motion_compose(Motion* self, PyObject* args) {
    int first, full, ending, spawning;
    long long frames, count;
    float delta;
    PyObject *held, *camera, *owner, *found;
    unsigned int seed, state;
    int mirror;
    if (!PyArg_ParseTuple(args, "pLfppO!LpIIOOO!p", &first, &frames, &delta, &full, &ending, &PyList_Type, &held,
                          &count, &spawning, &seed, &state, &camera, &owner, &PyDict_Type, &found, &mirror)
        || !owned(owner) || !joints_ok(found, self->engine->steps.size()))
        return nullptr;
    if (PyList_GET_SIZE(held) != (Py_ssize_t)self->engine->steps.size()) {
        PyErr_SetString(PyExc_ValueError, "the held values must hold one entry per step");
        return nullptr;
    }
    const auto sixteen = [camera](Py_ssize_t at) {
        PyObject* matrix = PyTuple_GET_ITEM(camera, at);
        return PyTuple_Check(matrix) && PyTuple_GET_SIZE(matrix) == 16;
    };
    if (camera != Py_None && !(PyTuple_Check(camera) && PyTuple_GET_SIZE(camera) == 2 && sixteen(0) && sixteen(1))) {
        PyErr_SetString(PyExc_ValueError, "the camera must be None or its world and view matrices as 16-float tuples");
        return nullptr;
    }
    return guarded(self->error, [&]() -> PyObject* {
        Engine& engine = *self->engine;
        engine.spawned = count;
        engine.spawning = spawning;
        engine.compose(first, frames, delta, full, ending, held, seed, state, camera, owner, found, mirror);
        Py_RETURN_NONE;
    });
}

PyObject* motion_update(Motion* self, PyObject* args) {
    PyObject* held;
    if (!PyArg_ParseTuple(args, "O!", &PyList_Type, &held)) return nullptr;
    if (PyList_GET_SIZE(held) != (Py_ssize_t)self->engine->steps.size()) {
        PyErr_SetString(PyExc_ValueError, "the held values must hold one entry per step");
        return nullptr;
    }
    return guarded(self->error, [&]() -> PyObject* {
        self->engine->update(held);
        return PyLong_FromLongLong(self->engine->spawned);
    });
}

PyObject* motion_speed(Motion* self, PyObject* args) {
    float delta;
    if (!PyArg_ParseTuple(args, "f", &delta)) return nullptr;
    const Engine& engine = *self->engine;
    if (!(delta >= engine.constants.epsilon)) Py_RETURN_NONE;
    if (!engine.parent) return PyFloat_FromDouble(ZERO);
    const Mat &far = engine.context.final, &near = static_cast<const Parent*>(engine.parent)->previous;
    const float dx = far[12] - near[12], dy = far[13] - near[13], dz = far[14] - near[14];
    return PyFloat_FromDouble(std::sqrt(dz * dz + (dx * dx + dy * dy)) / delta);
}

PyObject* motion_begin(Motion* self, PyObject* args) {
    PyObject *owner, *found;
    int mirror;
    if (!PyArg_ParseTuple(args, "OO!p", &owner, &PyDict_Type, &found, &mirror) || !owned(owner)
        || !joints_ok(found, self->engine->steps.size()))
        return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        Engine& engine = *self->engine;
        engine.own(owner, found, mirror);
        if (engine.parent) static_cast<Parent*>(engine.parent)->start(engine, engine.context);
        Py_RETURN_NONE;
    });
}

PyObject* motion_group(Motion* self, PyObject* args) {
    Py_ssize_t size;
    PyObject *states, *sums, *rings;
    if (!PyArg_ParseTuple(args, "nO!O!O!", &size, &PyTuple_Type, &states, &PyTuple_Type, &sums, &PyTuple_Type, &rings))
        return nullptr;
    Grouped* grouped = dynamic_cast<Grouped*>(self->engine->grouped);
    const Py_ssize_t count = (Py_ssize_t)self->engine->records.size();
    if (!grouped || size < 1 || PyTuple_GET_SIZE(states) != count || PyTuple_GET_SIZE(sums) != count ||
        PyTuple_GET_SIZE(rings) != count) {
        PyErr_SetString(PyExc_ValueError, "a group pass needs a ribbon particle type, a group size and one state, "
                                          "sum and ring index per particle");
        return nullptr;
    }
    std::array<std::vector<int64_t>, 3> held;
    for (size_t part = 0; part < 3; ++part) {
        held[part].resize((size_t)count);
        for (size_t at = 0; at < held[part].size(); ++at) {
            held[part][at] = PyLong_AsLongLong(PyTuple_GET_ITEM(part == 0 ? states : part == 1 ? sums : rings,
                                                                (Py_ssize_t)at));
            if (held[part][at] == -1 && PyErr_Occurred()) return nullptr;
        }
    }
    return guarded(self->error, [&]() -> PyObject* {
        grouped->group(*self->engine, (size_t)size, held[0], held[1], held[2]);
        Py_RETURN_NONE;
    });
}

PyObject* motion_run(Motion* self, PyObject* args) {
    Py_ssize_t slot, halt;
    unsigned long long serial;
    int start, first;
    long long frames;
    float delta, ratio;
    short hold;
    long long phase;
    PyObject *ahead, *aged;
    unsigned int alpha, seed, state;
    int held;
    if (!PyArg_ParseTuple(args, "nKppLfOnfhLIIIpO", &slot, &serial, &start, &first, &frames, &delta, &ahead, &halt,
                          &ratio, &hold, &phase, &alpha, &seed, &state, &held, &aged)
        || !slot_of(self, slot))
        return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        Engine& engine = *self->engine;
        engine.seed = seed;
        engine.state = state;
        return PyLong_FromLong(engine.run((size_t)slot, (uint32_t)serial, start, first, frames, delta, ahead, halt,
                                          ratio, hold, phase, alpha, held, aged));
    });
}

PyObject* motion_rest(Motion* self, PyObject* args) {
    Py_ssize_t slot;
    long long frames;
    float delta;
    int pending;
    if (!PyArg_ParseTuple(args, "nLfp", &slot, &frames, &delta, &pending) || !slot_of(self, slot)) return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        self->engine->rest((size_t)slot, frames, delta, pending);
        Py_RETURN_NONE;
    });
}

PyObject* motion_prime(Motion* self, PyObject* args) {
    Py_ssize_t slot;
    unsigned long long serial;
    int first;
    long long frames;
    float delta;
    unsigned int seed, state;
    if (!PyArg_ParseTuple(args, "nKpLfII", &slot, &serial, &first, &frames, &delta, &seed, &state)
        || !slot_of(self, slot))
        return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        Engine& engine = *self->engine;
        engine.seed = seed;
        engine.state = state;
        engine.prime((size_t)slot, (uint32_t)serial, first, frames, delta);
        Py_RETURN_NONE;
    });
}

PyObject* motion_project(Motion* self, PyObject* args) {
    Py_ssize_t slot;
    unsigned int counter, seed, state;
    if (!PyArg_ParseTuple(args, "nIII", &slot, &counter, &seed, &state) || !slot_of(self, slot)) return nullptr;
    Engine& engine = *self->engine;
    Project* project = static_cast<Project*>(engine.projection);
    if (!project) {
        PyErr_SetString(PyExc_ValueError, "a projection read needs a PtProjection step");
        return nullptr;
    }
    engine.seed = seed;
    engine.state = state;
    Record& record = engine.records[(size_t)slot];
    const int found = project->read(engine, record, (size_t)slot, counter);
    if (found < 2) record.projected = found == 1;
    return PyLong_FromLong(found);
}

PyObject* motion_end(Motion* self, PyObject* args) {
    Py_ssize_t slot;
    if (!PyArg_ParseTuple(args, "n", &slot) || !slot_of(self, slot)) return nullptr;
    self->engine->records[(size_t)slot].frame = ZERO;
    Py_RETURN_NONE;
}

template <size_t N>
PyObject* floats_of(const std::array<float, N>& values) {
    PyObject* out = PyTuple_New(N);
    if (!out) return nullptr;
    for (size_t at = 0; at < N; ++at) {
        PyObject* value = PyFloat_FromDouble(values[at]);
        if (!value) {
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(out, at, value);
    }
    return out;
}

PyObject* motion_action(Motion* self, PyObject* args) {
    Py_ssize_t slot;
    int start;
    if (!PyArg_ParseTuple(args, "np", &slot, &start) || !slot_of(self, slot)) return nullptr;
    Launch* launch = static_cast<Launch*>(self->engine->launch);
    if (!launch) {
        PyErr_SetString(PyExc_ValueError, "an action matrix needs a PtLife step");
        return nullptr;
    }
    const size_t at = (size_t)slot;
    const Record& record = self->engine->records[at];
    const bool mirror = self->engine->context.mirror;
    const Engine& engine = *self->engine;
    return floats_of(start ? launch->start(engine, record, at, mirror) : launch->follow(engine, record, at, mirror));
}

PyObject* motion_final(Motion* self, PyObject*) { return floats_of(self->engine->context.final); }

bool put(PyObject* dict, const char* key, PyObject* value) {
    if (!value) return false;
    const int failed = PyDict_SetItemString(dict, key, value);
    Py_DECREF(value);
    return !failed;
}

PyObject* motion_instance(Motion* self, PyObject* args) {
    Py_ssize_t step;
    if (!PyArg_ParseTuple(args, "n", &step)) return nullptr;
    if (step < 0 || (size_t)step >= self->engine->steps.size()) {
        PyErr_SetString(PyExc_IndexError, "step index out of range");
        return nullptr;
    }
    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    for (const auto& [name, values] : self->engine->steps[(size_t)step]->instance()) {
        PyObject* held = PyTuple_New((Py_ssize_t)values.size());
        for (size_t at = 0; held && at < values.size(); ++at) {
            PyObject* value = PyFloat_FromDouble(values[at]);
            if (!value) Py_CLEAR(held);
            else PyTuple_SET_ITEM(held, (Py_ssize_t)at, value);
        }
        if (!put(out, name, held)) {
            Py_DECREF(out);
            return nullptr;
        }
    }
    return out;
}

PyObject* motion_fluid(Motion* self, PyObject* args) {
    Py_ssize_t step;
    long long kind;
    if (!PyArg_ParseTuple(args, "nL", &step, &kind)) return nullptr;
    Fluid* fluid = step < 0 || (size_t)step >= self->engine->steps.size()
                       ? nullptr : dynamic_cast<Fluid*>(self->engine->steps[(size_t)step].get());
    if (!fluid) {
        PyErr_SetString(PyExc_IndexError, "the step is not a FluidSimulator2D step");
        return nullptr;
    }
    return guarded(self->error, [&]() -> PyObject* {
        return PyBool_FromLong(fluid->draw(*self->engine, kind));
    });
}

bool parsed_matrix(PyObject* object, Mat& m);

PyObject* motion_fluid_rows(Motion* self, PyObject* args) {
    Py_ssize_t step;
    unsigned int index;
    if (!PyArg_ParseTuple(args, "nI", &step, &index)) return nullptr;
    FluidSource* source = step < 0 || (size_t)step >= self->engine->steps.size()
                              ? nullptr : dynamic_cast<FluidSource*>(self->engine->steps[(size_t)step].get());
    if (!source) {
        PyErr_SetString(PyExc_IndexError, "the step is not a FluidEmitter2D step");
        return nullptr;
    }
    return guarded(self->error, [&]() -> PyObject* {
        const std::vector<uint32_t> rows = source->rows(*self->engine, index);
        return PyBytes_FromStringAndSize((const char*)rows.data(), (Py_ssize_t)(rows.size() * 4));
    });
}

PyObject* motion_fluid_dispatch(Motion* self, PyObject* args) {
    Py_ssize_t step;
    long long kind;
    Py_buffer buffer;
    PyObject *camera, *looking;
    if (!PyArg_ParseTuple(args, "nLy*O!O!", &step, &kind, &buffer, &PyTuple_Type, &camera, &PyTuple_Type, &looking))
        return nullptr;
    const bool whole = buffer.len % (Py_ssize_t)(FluidDispatch::ROW * 4) == 0;
    std::vector<uint32_t> rows(whole ? (size_t)buffer.len / 4 : 0);
    if (whole) std::memcpy(rows.data(), buffer.buf, rows.size() * 4);
    PyBuffer_Release(&buffer);
    Fluid* fluid = step < 0 || (size_t)step >= self->engine->steps.size()
                       ? nullptr : dynamic_cast<Fluid*>(self->engine->steps[(size_t)step].get());
    Mat a, view;
    if (!fluid || !whole || !parsed_matrix(camera, a) || !parsed_matrix(looking, view)) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_ValueError, "a FluidSimulator2D step and whole FluidEmitter2D rows are needed");
        return nullptr;
    }
    return guarded(self->error, [&]() -> PyObject* {
        const FluidDispatch out =
            fluid->dispatch(*self->engine, kind, rows.data(), rows.size() / FluidDispatch::ROW, a, view);
        return Py_BuildValue("(f(ffffffffffffffff)(ffffffffffff)(ffff)y#)", out.cell, out.frame[0][0],
                             out.frame[0][1], out.frame[0][2], out.frame[0][3], out.frame[1][0], out.frame[1][1],
                             out.frame[1][2], out.frame[1][3], out.frame[2][0], out.frame[2][1], out.frame[2][2],
                             out.frame[2][3], out.frame[3][0], out.frame[3][1], out.frame[3][2], out.frame[3][3],
                             view[0], view[1], view[2], view[3], view[4], view[5], view[6], view[7], view[8], view[9],
                             view[10], view[11], out.velocity[0], out.velocity[1], out.velocity[2], out.velocity[3],
                             out.emitters.empty() ? "" : (const char*)out.emitters.data(),
                             (Py_ssize_t)(out.emitters.size() * 4));
    });
}

PyObject* motion_record(Motion* self, PyObject* args) {
    Py_ssize_t slot;
    if (!PyArg_ParseTuple(args, "n", &slot) || !slot_of(self, slot)) return nullptr;
    const Record& r = self->engine->records[(size_t)slot];
    PyObject* out = PyDict_New();
    if (!out) return nullptr;
    const std::pair<const char*, bool> flags[] = {
        {"start", r.start}, {"freezePosition", r.freezePosition}, {"freezeAnimation", r.freezeAnimation},
        {"usePositionOffset", r.usePositionOffset}, {"useRotationOffset", r.useRotationOffset},
        {"useSizeMultiplier", r.useSizeMultiplier}, {"useVelocityOffset", r.useVelocityOffset},
        {"useVelocityWorldCoordinates", r.useVelocityWorldCoordinates},
        {"useLegacyVelocityWorldCoordinates", r.useLegacyVelocityWorldCoordinates},
        {"assignedPosition", r.assignedPosition}, {"assignedRotation", r.assignedRotation},
        {"assignedVelocity", r.assignedVelocity}, {"assignedColor", r.assignedColor},
        {"destinationRotation", r.destinationRotation}, {"reusePosition", r.reusePosition},
        {"terminateKeepHold", r.terminateKeepHold}};
    const std::pair<const char*, const Vec*> vectors[] = {
        {"prevPosition", &r.prevPosition}, {"prevGlobal", &r.prevGlobal}, {"position", &r.position},
        {"positionOffset", &r.positionOffset},
        {"postTransformPositionOffset", &r.postTransformPositionOffset}, {"velocity", &r.velocity},
        {"velocityOffset", &r.velocityOffset}, {"size", &r.size}, {"sizeMultiplier", &r.sizeMultiplier},
        {"rotation", &r.rotation}, {"rotationOffset", &r.rotationOffset}};
    const std::pair<const char*, float> scalars[] = {
        {"alphaRate", r.alphaRate}, {"ratio", r.ratio}, {"frame", r.frame}, {"velocityCoef", r.velocityCoef},
        {"gravity", r.gravity}, {"gravityAccume", r.gravityAccume}, {"sizeScalar", r.sizeScalar},
        {"flowStrength", r.flowStrength}, {"flowPhase", r.flowPhase}};
    bool ok = put(out, "spawnNo", PyLong_FromUnsignedLong(r.spawnNo))
              && put(out, "rotationOrder", PyLong_FromLongLong(r.rotationOrder))
              && put(out, "vanish", PyLong_FromLong(r.vanish)) && put(out, "look", PyLong_FromLong(r.look))
              && put(out, "facing", Py_BuildValue("(iii)", r.facing[0], r.facing[1], r.facing[2]))
              && put(out, "color", Py_BuildValue("(iiii)", r.color[0], r.color[1], r.color[2], r.color[3]))
              && put(out, "sizeFix", floats_of(r.sizeFix)) && put(out, "transform", floats_of(r.transform));
    for (const auto& [name, value] : flags) ok = ok && put(out, name, PyBool_FromLong(value));
    for (const auto& [name, value] : vectors) ok = ok && put(out, name, floats_of(*value));
    for (const auto& [name, value] : scalars) ok = ok && put(out, name, PyFloat_FromDouble(value));
    if (ok) return out;
    Py_DECREF(out);
    return nullptr;
}

PyObject* motion_released(Motion* self, PyObject* args) {
    Py_ssize_t slot;
    if (!PyArg_ParseTuple(args, "n", &slot) || !slot_of(self, slot)) return nullptr;
    Record& record = self->engine->records[(size_t)slot];
    const bool held = record.terminateKeepHold;
    record.terminateKeepHold = false;
    return PyBool_FromLong(held);
}

PyObject* bolted(const Expensive::Slot& s) {
    const Ref joints(PyList_New(0));
    for (uint32_t at = 0; at < s.count; ++at) {
        const Expensive::Point& j = s.points[at];
        const Ref row(Py_BuildValue("(fff)(fff)(fff)ffkf", j.position[0], j.position[1], j.position[2], j.local[0],
                                    j.local[1], j.local[2], j.tangent[0], j.tangent[1], j.tangent[2], j.segment, j.u,
                                    (unsigned long)j.color, j.scale));
        if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
    }
    return Py_BuildValue("{sksksksfsfsks(fff)s(fff)sfsfsO}", "active", (unsigned long)s.active, "hit",
                         (unsigned long)s.hit, "restart", (unsigned long)s.restart, "scale", s.scale, "fade", s.fade,
                         "count", (unsigned long)s.count, "start", s.start[0], s.start[1], s.start[2], "end", s.end[0],
                         s.end[1], s.end[2], "stretch", s.stretch, "alpha", s.alpha, "joints", joints.object);
}

PyObject* motion_restart(Motion* self, PyObject* args) {
    Py_ssize_t slot;
    int clear = 0;
    if (!PyArg_ParseTuple(args, "n|p", &slot, &clear) || !slot_of(self, slot)) return nullptr;
    Expensive* bolt = dynamic_cast<Expensive*>(self->engine->type);
    if (!bolt) {
        PyErr_SetString(PyExc_ValueError, "a bolt restart read needs a TypeLightningExpensive step");
        return nullptr;
    }
    Expensive::Slot& s = bolt->slots[(size_t)slot];
    if (clear) {
        s.active = s.hit = s.restart = false;
        s.alpha = ZERO;
    }
    return PyBool_FromLong(s.restart);
}

PyObject* followed(const Follow& follow, size_t slot) {
    const Follow::Slot& s = follow.slots[slot];
    const Ref joints(PyList_New(0)), controls(PyList_New(0));
    for (uint32_t at = 0; at < follow.render; ++at) {
        const Ribbon::Joint& j = s.joints[at];
        const Ref row(Py_BuildValue("(fff)(fff)fkf", j.position[0], j.position[1], j.position[2], j.tangent[0],
                                    j.tangent[1], j.tangent[2], j.u, (unsigned long)j.color, j.scale));
        if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
    }
    for (uint32_t at = 0; at < follow.count; ++at) {
        const Ribbon::Joint& j = s.joints[follow.controls + at];
        const Ref row(Py_BuildValue("(fff)(fff)", j.position[0], j.position[1], j.position[2], j.local[0], j.local[1],
                                    j.local[2]));
        if (PyList_Append(controls.object, row.object) < 0) throw Raised{};
    }
    return Py_BuildValue("{sksksksksksfsfsfsOsO}", "attribute", (unsigned long)s.attribute, "active",
                         (unsigned long)s.active, "count", (unsigned long)s.count, "counter", (unsigned long)s.counter,
                         "splines", (unsigned long)s.splines, "reach", s.reach, "inverse", s.inverse, "ghost", s.ghost,
                         "joints", joints.object, "controls", controls.object);
}

PyObject* chained(const Chain::Slot& s) {
    const Ref joints(PyList_New(0));
    for (const Chain::Joint& j : s.joints) {
        const Ref row(Py_BuildValue("(fff)(fff)(fff)(fff)fkff", j.position[0], j.position[1], j.position[2],
                                    j.local[0], j.local[1], j.local[2], j.tangent[0], j.tangent[1], j.tangent[2],
                                    j.velocity[0], j.velocity[1], j.velocity[2], j.u, (unsigned long)j.color, j.scale,
                                    j.blend));
        if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
    }
    return Py_BuildValue("{sksksfs(fff)s(fff)s(fff)sfsfsfsfsfsks(fff)sfsfsOsNsNsN}", "attribute",
                         (unsigned long)s.attribute, "count", (unsigned long)s.count, "basing", s.basing, "offset",
                         s.offset[0], s.offset[1], s.offset[2], "direction", s.direction[0], s.direction[1],
                         s.direction[2], "blend", s.blend[0], s.blend[1], s.blend[2], "accel", s.accel, "frame",
                         s.frame, "vertex", s.vertex, "axis", s.axis, "time", s.time, "seen", (unsigned long)s.seen,
                         "last", s.last[0], s.last[1], s.last[2], "rate", s.rate, "curve", s.curve, "joints",
                         joints.object, "turn", floats_of(s.turn), "raw", floats_of(s.raw), "undo", floats_of(s.undo));
}

PyObject* lit(const Lightning::Slot& s) {
    const Ref joints(PyList_New(0)), points(PyList_New(0));
    for (uint32_t at = 0; at < s.active; ++at) {
        const Lightning::Joint& j = s.joints[at];
        const Ref row(Py_BuildValue("(fff)(fff)ffkf", j.position[0], j.position[1], j.position[2], j.tangent[0],
                                    j.tangent[1], j.tangent[2], j.cumulative, j.u, (unsigned long)j.color, j.scale));
        if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
    }
    for (uint32_t at = 0; at < s.count; ++at) {
        const Lightning::Point& p = s.points[at];
        const Ref row(Py_BuildValue("(fff)(fff)(fff)(fff)fffff", p.dir[0], p.dir[1], p.dir[2], p.local[0], p.local[1],
                                    p.local[2], p.position[0], p.position[1], p.position[2], p.tangent[0], p.tangent[1],
                                    p.tangent[2], p.fade, p.segment, p.u, p.speed, p.travel));
        if (PyList_Append(points.object, row.object) < 0) throw Raised{};
    }
    return Py_BuildValue("{sksksfsfsfsfs(fff)s(fff)s(fff)s(fff)sOsO}", "count", (unsigned long)s.count, "active",
                         (unsigned long)s.active, "speed", s.speed, "coef", s.coef, "length", s.length, "total",
                         s.total, "rotation", s.rotation[0], s.rotation[1], s.rotation[2], "direction",
                         s.direction[0], s.direction[1], s.direction[2], "start", s.start[0], s.start[1], s.start[2],
                         "shape", s.shape[0], s.shape[1], s.shape[2], "joints", joints.object, "points",
                         points.object);
}

PyObject* fixed(const FixEnd::Slot& s) {
    const Ref joints(PyList_New(0)), nears(PyList_New(0)), fars(PyList_New(0));
    for (const Ribbon::Joint& j : s.joints) {
        const Ref row(Py_BuildValue("(fff)(fff)(fff)fkf", j.position[0], j.position[1], j.position[2], j.local[0],
                                    j.local[1], j.local[2], j.tangent[0], j.tangent[1], j.tangent[2], j.u,
                                    (unsigned long)j.color, j.scale));
        if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
    }
    for (size_t at = 0; at < s.near.size(); ++at) {
        const Ref near(Py_BuildValue("((fff))", s.near[at][0], s.near[at][1], s.near[at][2]));
        const Ref far(Py_BuildValue("((fff))", s.far[at][0], s.far[at][1], s.far[at][2]));
        if (PyList_Append(nears.object, near.object) < 0 || PyList_Append(fars.object, far.object) < 0)
            throw Raised{};
    }
    return Py_BuildValue("{sksksksksisfsfs(fff)sOsOsO}", "attribute", (unsigned long)s.attribute, "count",
                         (unsigned long)s.count, "flags", (unsigned long)s.flags, "most", (unsigned long)s.most,
                         "release", (int)s.release, "basing", s.basing, "rate", s.rate, "spawned", s.spawned[0],
                         s.spawned[1], s.spawned[2], "joints", joints.object, "nears", nears.object, "fars",
                         fars.object);
}

PyObject* strained(const Strain::Slot& s) {
    const Ref joints(PyList_New(0));
    for (const Strain::Joint& j : s.joints) {
        const Ref row(Py_BuildValue("(fff)(fff)ffkf", j.position[0], j.position[1], j.position[2], j.tangent[0],
                                    j.tangent[1], j.tangent[2], j.length, j.u, (unsigned long)j.color, j.scale));
        if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
    }
    const Ref rows(PyList_New(0));
    for (const Strain::Line& line : s.lines)
        for (const Strain::Point& point : line)
            for (const Vec* v : {&point.at, &point.speed})
                for (const float value : *v) {
                    const Ref number(PyFloat_FromDouble(value));
                    if (!number.object || PyList_Append(rows.object, number.object) < 0) throw Raised{};
                }
    return Py_BuildValue("{sksks(fff)s(fff)sfsfsksksfsfsfsfsksksOsO}", "count", (unsigned long)s.count, "flags",
                         (unsigned long)s.flags, "shape", s.shape[0], s.shape[1], s.shape[2], "terminal",
                         s.terminal[0], s.terminal[1], s.terminal[2], "turn", s.turn, "reach", s.reach, "held",
                         (unsigned long)s.held, "endure", (unsigned long)s.endure, "ratio", s.ratio, "coef", s.coef,
                         "smooth", s.smooth, "gravity", s.gravity, "first", (unsigned long)s.parts[0], "second",
                         (unsigned long)s.parts[1], "lines", rows.object, "joints", joints.object);
}

PyObject* lightened(const Lightweight::Slot& s) {
    const Ref joints(PyList_New(0));
    for (const Lightweight::Joint& j : s.joints) {
        const Ref row(Py_BuildValue("(fff)(fff)ffkf", j.position[0], j.position[1], j.position[2], j.direction[0],
                                    j.direction[1], j.direction[2], j.length, j.along, (unsigned long)j.color,
                                    j.scale));
        if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
    }
    return Py_BuildValue("{sksksO}", "attribute", (unsigned long)s.attribute, "count", (unsigned long)s.count,
                         "joints", joints.object);
}

PyObject* motion_ribbon(Motion* self, PyObject* args) {
    Py_ssize_t slot;
    if (!PyArg_ParseTuple(args, "n", &slot) || !slot_of(self, slot)) return nullptr;
    if (const Lightweight* light = dynamic_cast<const Lightweight*>(self->engine->type))
        return guarded(self->error, [&]() -> PyObject* { return lightened(light->slots[(size_t)slot]); });
    if (const Follow* follow = dynamic_cast<const Follow*>(self->engine->type))
        return guarded(self->error, [&]() -> PyObject* { return followed(*follow, (size_t)slot); });
    if (const Chain* chain = dynamic_cast<const Chain*>(self->engine->type))
        return guarded(self->error, [&]() -> PyObject* { return chained(chain->slots[(size_t)slot]); });
    if (const Lightning* lightning = dynamic_cast<const Lightning*>(self->engine->type))
        return guarded(self->error, [&]() -> PyObject* { return lit(lightning->slots[(size_t)slot]); });
    if (const Expensive* bolt = dynamic_cast<const Expensive*>(self->engine->type))
        return guarded(self->error, [&]() -> PyObject* { return bolted(bolt->slots[(size_t)slot]); });
    if (const FixEnd* end = dynamic_cast<const FixEnd*>(self->engine->type))
        return guarded(self->error, [&]() -> PyObject* { return fixed(end->slots[(size_t)slot]); });
    if (const Strain* strain = dynamic_cast<const Strain*>(self->engine->type))
        return guarded(self->error, [&]() -> PyObject* { return strained(strain->slots[(size_t)slot]); });
    if (const Trail* trail = dynamic_cast<const Trail*>(self->engine->type))
        return guarded(self->error, [&]() -> PyObject* {
            const Trail::Slot& s = trail->slots[(size_t)slot];
            const Ref joints(PyList_New(0));
            for (const Trail::Entry& e : s.entries) {
                const Ref row(Py_BuildValue("(fff)(fff)", e.position[0], e.position[1], e.position[2],
                                            e.direction[0], e.direction[1], e.direction[2]));
                if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
            }
            return Py_BuildValue("{sfsksksO}", "scalar", s.scalar, "count", (unsigned long)s.count, "counter",
                                 (unsigned long)s.counter, "joints", joints.object);
        });
    if (const RibbonTrail* trail = dynamic_cast<const RibbonTrail*>(self->engine->type))
        return guarded(self->error, [&]() -> PyObject* {
            const RibbonTrail::Slot& s = trail->slots[(size_t)slot];
            const Ref joints(PyList_New(0));
            for (const RibbonTrail::Joint& j : s.joints) {
                const Ref row(Py_BuildValue("(fff)(fff)ffkf", j.position[0], j.position[1], j.position[2],
                                            j.tangent[0], j.tangent[1], j.tangent[2], j.length, j.u,
                                            (unsigned long)j.color, j.scale));
                if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
            }
            return Py_BuildValue("{sfsksksO}", "scalar", s.scalar, "count", (unsigned long)s.count, "counter",
                                 (unsigned long)s.counter, "joints", joints.object);
        });
    const Ribbon* ribbon = dynamic_cast<const Ribbon*>(self->engine->type);
    if (!ribbon) Py_RETURN_NONE;
    return guarded(self->error, [&]() -> PyObject* {
        const Ribbon::Slot& s = ribbon->slots[(size_t)slot];
        const Ref joints(PyList_New(0));
        for (const Ribbon::Joint& j : s.joints) {
            const Ref row(Py_BuildValue("(fff)(fff)(fff)(fff)fkf", j.position[0], j.position[1], j.position[2],
                                        j.local[0], j.local[1], j.local[2], j.tangent[0], j.tangent[1], j.tangent[2],
                                        j.direction[0], j.direction[1], j.direction[2], j.u, (unsigned long)j.color,
                                        j.scale));
            if (PyList_Append(joints.object, row.object) < 0) throw Raised{};
        }
        return Py_BuildValue("{sksksksfs(fff)sksfsfs(fff)s(fff)sfsfsO}", "attribute", (unsigned long)s.attribute,
                             "count", (unsigned long)s.count, "flags", (unsigned long)s.flags, "basing", s.basing,
                             "offset", s.offset[0], s.offset[1], s.offset[2], "oriented", (unsigned long)s.oriented,
                             "inverse", s.inverse, "ghost", s.ghost, "spawned", s.spawned[0], s.spawned[1],
                             s.spawned[2], "direction", s.direction[0], s.direction[1], s.direction[2], "length",
                             s.length, "release", s.release, "joints", joints.object);
    });
}

PyObject* motion_held(Motion* self, PyObject* args) {
    Py_ssize_t slot, step;
    if (!PyArg_ParseTuple(args, "nn", &slot, &step) || !slot_of(self, slot)) return nullptr;
    if (step < 0 || (size_t)step >= self->engine->steps.size()) {
        PyErr_SetString(PyExc_IndexError, "step index out of range");
        return nullptr;
    }
    const std::vector<uint32_t> words = self->engine->steps[(size_t)step]->held((size_t)slot);
    PyObject* out = PyTuple_New((Py_ssize_t)words.size());
    if (!out) return nullptr;
    for (size_t at = 0; at < words.size(); ++at) {
        PyObject* word = PyLong_FromUnsignedLong(words[at]);
        if (!word) {
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(out, (Py_ssize_t)at, word);
    }
    return out;
}

PyObject* packed(const std::vector<float>& values) {
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(values.data()),
                                     (Py_ssize_t)(values.size() * sizeof(float)));
}

PyObject* motion_world(Motion* self, PyObject* args) {
    PyObject* slots;
    if (!PyArg_ParseTuple(args, "O", &slots)) return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        const Ref fast(PySequence_Fast(slots, "expected a list of slots"));
        std::vector<float> out;
        for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(fast.object); ++at) {
            const int64_t slot = whole(PySequence_Fast_GET_ITEM(fast.object, at));
            if (!slot_of(self, (Py_ssize_t)slot)) throw Raised{};
            const Vec world = self->engine->records[(size_t)slot].world();
            out.insert(out.end(), world.begin(), world.end());
        }
        return packed(out);
    });
}

Quat euler_quaternion(const Vec& angles, int64_t order);

PyObject* motion_billboards2d(Motion* self, PyObject* args) {
    PyObject *slots, *lives;
    unsigned int flags;
    if (!PyArg_ParseTuple(args, "OOI", &slots, &lives, &flags)) return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        const Ref fast(PySequence_Fast(slots, "expected a list of slots")),
            alphas(PySequence_Fast(lives, "expected a list of alphas"));
        if (PySequence_Fast_GET_SIZE(alphas.object) != PySequence_Fast_GET_SIZE(fast.object))
            throw Fault{"the alphas do not cover the slots"};
        std::vector<uint32_t> out;
        for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(fast.object); ++at) {
            const int64_t slot = whole(PySequence_Fast_GET_ITEM(fast.object, at));
            if (!slot_of(self, (Py_ssize_t)slot)) throw Raised{};
            const Record& r = self->engine->records[(size_t)slot];
            const Mat m = r.coordinated();
            const float px = r.usePositionOffset ? r.position[0] + r.positionOffset[0] : r.position[0];
            const float py = r.usePositionOffset ? r.position[1] + r.positionOffset[1] : r.position[1];
            float x = r.size[0] * r.sizeScalar * r.sizeFix[0], y = r.size[1] * r.sizeScalar * r.sizeFix[1];
            if (r.useSizeMultiplier) {
                x = x * r.sizeMultiplier[0];
                y = y * r.sizeMultiplier[1];
            }
            if (!(flags & 2)) {
                x = HALF * x;
                y = HALF * y;
            }
            const float life = flags & 1 ? ONE : (float)whole(PySequence_Fast_GET_ITEM(alphas.object, at)) / WHITE;
            const float alpha = life * (float)r.color[3] * r.alphaRate;
            out.insert(out.end(), {(uint32_t)slot, raw(m[12] + (m[0] * px + py * m[4])),
                                   raw(m[13] + (m[1] * px + py * m[5])),
                                   r.color[0] | (uint32_t)r.color[1] << 8 | (uint32_t)r.color[2] << 16 |
                                       (uint32_t)_mm_cvttss_si32(_mm_set_ss(alpha)) << 24,
                                   half_of(x) | half_of(y) << 16});
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.data()), (Py_ssize_t)(out.size() * 4));
    });
}

PyObject* motion_billboards(Motion* self, PyObject* args) {
    PyObject *slots, *lives, *lighting;
    unsigned int flags;
    if (!PyArg_ParseTuple(args, "OOIO", &slots, &lives, &flags, &lighting)) return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        const Ref fast(PySequence_Fast(slots, "expected a list of slots")),
            alphas(PySequence_Fast(lives, "expected a list of alphas"));
        if (PySequence_Fast_GET_SIZE(alphas.object) != PySequence_Fast_GET_SIZE(fast.object))
            throw Fault{"the alphas do not cover the slots"};
        unsigned int level = 0, mark = 0, tone = 0, tail = 0, grid = 0;
        std::array<float, 3> ratios{};
        float pivot_x = ZERO, pivot_y = ZERO;
        std::array<float, 4> offset{};
        const bool lit = lighting != Py_None, oriented = flags & 8;
        if (lit && !PyArg_ParseTuple(lighting, "IIfffIIffIffff", &level, &mark, &ratios[0], &ratios[1], &ratios[2],
                                     &tone, &tail, &pivot_x, &pivot_y, &grid, &offset[0], &offset[1], &offset[2],
                                     &offset[3]))
            throw Raised{};
        const Polygon* shape = oriented ? dynamic_cast<const Polygon*>(self->engine->type) : nullptr;
        if (oriented && !shape) throw Fault{"an oriented draw's emitter has no polygon type"};
        std::vector<uint32_t> out, lights;
        for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(fast.object); ++at) {
            const int64_t slot = whole(PySequence_Fast_GET_ITEM(fast.object, at));
            if (!slot_of(self, (Py_ssize_t)slot)) throw Raised{};
            const Record& r = self->engine->records[(size_t)slot];
            if (!r.color[3] && !(flags & 16)) continue;
            const Vec world = r.world();
            float x = r.size[0] * r.sizeScalar * r.sizeFix[0], y = r.size[1] * r.sizeScalar * r.sizeFix[1];
            if (r.useSizeMultiplier) {
                x = x * r.sizeMultiplier[0];
                y = y * r.sizeMultiplier[1];
            }
            const float life = flags & 1 ? ONE : (float)whole(PySequence_Fast_GET_ITEM(alphas.object, at)) / WHITE;
            const float alpha = life * ((float)r.vanish / WHITE) * (float)r.color[3] * r.alphaRate;
            const float across = flags & 2 ? -(x * HALF) : x * HALF;
            const uint32_t index = (uint32_t)(lights.size() / 20);
            out.insert(out.end(), {(uint32_t)slot, raw(world[0]), raw(world[1]), raw(world[2]),
                                   r.color[0] | (uint32_t)r.color[1] << 8 | (uint32_t)r.color[2] << 16 |
                                       (uint32_t)_mm_cvttss_si32(_mm_set_ss(alpha)) << 24,
                                   half_of(across) | half_of(y * HALF) << 16, lit ? index & 0xffff : 0u});
            if (!lit) continue;
            const Vec moved = r.lit(offset);
            const float turn = (r.useRotationOffset ? r.rotation[0] + r.rotationOffset[0] : r.rotation[0]) *
                               (flags & 4 ? -ONE : ONE);
            const Quat q = !shape ? Quat{} : r.look ? euler_quaternion(r.rotation, r.rotationOrder)
                                                    : shape->placed(*self->engine, r, (size_t)slot, flags & 4);
            const uint32_t side = 1u << level, head = (tone & 0xff) << 16 | (mark & 0xff) << 24 | (shape ? 0x200u : 0);
            const float last = (float)(side - 1), step = ONE / last, ratio = (float)side / last;
            const float pace = level && !grid ? ONE / (float)side : step, scale = level && !grid ? ratio : ONE;
            const bool zeroed = level == 1 && grid;
            for (uint32_t row = 0; row < side; ++row) {
                const float down = ((float)row * pace + (float)row * pace) * scale + -ONE;
                for (uint32_t column = 0; column < side; ++column) {
                    const float along = ((float)column * pace + (float)column * pace) * scale + -ONE;
                    std::array<uint32_t, 20> light{};
                    light[0] = raw(world[0] + moved[0]);
                    light[1] = raw(world[1] + moved[1]);
                    light[2] = raw(world[2] + moved[2]);
                    light[3] = side | head;
                    light[8] = raw(turn);
                    for (int at = 0; at < 3; ++at) light[16 + at] = raw(ratios[at]);
                    light[15] = r.normal;
                    light[19] = tail;
                    if (shape) {
                        light[4] = raw(across);
                        light[5] = raw(y * HALF);
                        light[6] = raw(pivot_x);
                        light[7] = raw(pivot_y);
                        for (int lane = 0; lane < 4; ++lane) light[8 + (size_t)lane] = raw(q[(size_t)lane]);
                        light[14] = row + 0x100 * column;
                    } else if (level) {
                        light[4] = raw(x * HALF);
                        light[5] = raw(y * HALF);
                        light[6] = raw((float)column * (step * x) + pivot_x * x);
                        light[7] = raw((float)row * (step * y) + pivot_y * y);
                        light[12] = raw(zeroed ? ZERO : along);
                        light[13] = raw(zeroed ? ZERO : down);
                        if (!grid) {
                            const float inverse = ONE / ratio;
                            light[12] = raw(inverse * (along + ONE) + -ONE);
                            light[13] = raw(inverse * (down + ONE) + -ONE);
                        }
                    }
                    lights.insert(lights.end(), light.begin(), light.end());
                }
            }
        }
        const Ref instances(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.data()),
                                                      (Py_ssize_t)(out.size() * sizeof(uint32_t)))),
            records(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(lights.data()),
                                              (Py_ssize_t)(lights.size() * sizeof(uint32_t))));
        return PyTuple_Pack(2, instances.object, records.object);
    });
}

struct RibbonPoint {
    Vec position{}, tangent{};
    float u = ZERO, scale = ZERO;
    uint32_t color = 0;
};

struct RibbonDraw {
    uint32_t color = 0, slot = 0, normal = 0, attribute = 0, light = 0;
    float uv_x = ZERO, uv_y = ZERO, size_x = ZERO, size_y = ZERO, basing = ZERO;
    Vec offset{}, moved{};
    std::array<float, 24> custom{};
    bool texunit = false, reset = false;
    Vec centre{};
    std::vector<RibbonPoint> points;
    const Vec* shift = nullptr;
};

struct RibbonVertex {
    uint32_t slot = 0, color = 0, octahedral = 0;
    Vec position{};
    std::array<uint32_t, 2> uv{}, lights{}, widths{}, grid{};
    std::array<uint32_t, 4> second{};
};

uint32_t multiplied(uint32_t a, uint32_t b) {
    return ((a >> 24) * (b >> 24) / 255) << 24 | ((a >> 16 & 0xff) * (b >> 16 & 0xff) / 255 & 0xff) << 16 |
           ((a >> 8 & 0xff) * (b >> 8 & 0xff) / 255 & 0xff) << 8 | ((a & 0xff) * (b & 0xff) / 255 & 0xff);
}

float sign_flipped(float value, bool flip) { return flip ? bits(raw(value) ^ 0x80000000u) : value; }

uint32_t octahedral(const Vec& t) {
    const float n = ONE / ((std::fabs(t[0]) + std::fabs(t[1])) + std::fabs(t[2]));
    float x = n * t[0], y = n * t[1];
    if (t[2] <= ZERO) {
        const float across = sign_flipped(ONE - std::fabs(y), !(x >= ZERO)), down = sign_flipped(ONE - std::fabs(x),
                                                                                                   !(y >= ZERO));
        x = across;
        y = down;
    }
    return half_of(y) << 16 | half_of(x);
}

std::array<uint32_t, 2> lerped(const std::array<float, 24>& c, size_t at, float u) {
    return {half_of((c[at] - c[at + 4]) * u + c[at + 4]), half_of((c[at + 1] - c[at + 5]) * u + c[at + 5])};
}

void paired(RibbonVertex& v0, RibbonVertex& v1, const RibbonDraw& r, const RibbonPoint& point, size_t index,
            uint32_t lo, uint32_t hi) {
    if (!r.texunit) {
        const uint32_t along = half_of(r.uv_y + point.u);
        const bool reversed = r.attribute & 2;
        const uint32_t first = half_of(r.uv_x + (reversed ? ZERO : ONE)), second = half_of(r.uv_x + (reversed ? ONE
                                                                                                          : ZERO));
        if (r.attribute & 4) {
            const uint32_t across = half_of(ONE - (r.uv_y + point.u));
            v0.uv = {across, first};
            v1.uv = {across, second};
        } else {
            v0.uv = {first, along};
            v1.uv = {second, along};
        }
        v0.widths = {hi & 0xffff, (index & 1 ? hi : lo) >> 16};
        v1.widths = {lo & 0xffff, (index & 1 ? hi : lo) >> 16};
        return;
    }
    std::array<std::array<uint32_t, 2>, 3> near{}, far{};
    for (size_t layer = 0; layer < 3; ++layer) {
        near[layer] = lerped(r.custom, 8 * layer, point.u);
        far[layer] = lerped(r.custom, 8 * layer + 2, point.u);
    }
    v0.uv = near[0];
    v1.uv = far[0];
    v0.second = {near[1][0], near[1][1], near[2][0], near[2][1]};
    v1.second = {far[1][0], far[1][1], far[2][0], far[2][1]};
    v0.widths = {hi & 0xffff, hi >> 16};
    v1.widths = {lo & 0xffff, lo >> 16};
}

RibbonVertex centred(const RibbonDraw& r, const RibbonPoint& p0, const RibbonPoint& p1, const Vec& a0, const Vec& a1) {
    const float s0 = std::fabs(p0.scale), s1 = std::fabs(p1.scale), total = s1 + s0;
    const float w = total != ZERO ? s0 / total : HALF, rest = ONE - w;
    RibbonVertex out;
    out.slot = r.slot;
    Vec t{};
    for (size_t k = 0; k < 3; ++k) {
        out.position[k] = a0[k] * rest + a1[k] * w + r.offset[k];
        t[k] = rest * p0.tangent[k] + w * p1.tangent[k];
    }
    const float length = std::sqrt((t[0] * t[0] + t[1] * t[1]) + t[2] * t[2]);
    if (length >= 0x1p-23f) {
        const float inverse = ONE / length;
        for (float& lane : t) lane = inverse * lane;
    }
    out.octahedral = octahedral(t);
    const uint32_t c0 = multiplied(r.color, p0.color), c1 = multiplied(p1.color, r.color);
    const float k = 1.0f / 255.0f;
    for (uint32_t shift = 0; shift < 32; shift += 8) {
        const float value = (float)(c0 >> shift & 0xff) * k * rest + (float)(c1 >> shift & 0xff) * k * w;
        out.color |= ((uint32_t)_mm_cvttss_si32(_mm_set_ss(value <= ONE ? value * WHITE : WHITE)) & 0xff) << shift;
    }
    const float u = rest * p0.u + w * p1.u;
    if (!r.texunit) {
        out.uv = r.attribute & 4 ? std::array<uint32_t, 2>{half_of(ONE - (u + r.uv_y)), half_of(r.uv_x + HALF)}
                                 : std::array<uint32_t, 2>{half_of(r.uv_x + HALF), half_of(u + r.uv_y)};
        return out;
    }
    std::array<std::array<uint32_t, 2>, 3> lanes{};
    for (size_t layer = 0; layer < 3; ++layer) {
        const std::array<float, 24>& c = r.custom;
        const size_t q = 8 * layer;
        lanes[layer] = {half_of((((c[q] - c[q + 4]) * u + c[q + 4]) + ((c[q + 2] - c[q + 6]) * u + c[q + 6])) * HALF),
                        half_of((((c[q + 1] - c[q + 5]) * u + c[q + 5]) + ((c[q + 3] - c[q + 7]) * u + c[q + 7])) *
                                HALF)};
    }
    out.uv = lanes[0];
    out.second = {lanes[1][0], lanes[1][1], lanes[2][0], lanes[2][1]};
    return out;
}

void put_vertex(std::vector<uint32_t>& out, const RibbonVertex& v) {
    out.insert(out.end(), {v.slot, raw(v.position[0]), raw(v.position[1]), raw(v.position[2]), v.color,
                           v.uv[0] | v.uv[1] << 16, v.lights[0] | v.lights[1] << 16, v.widths[0] | v.widths[1] << 16,
                           v.second[0] | v.second[1] << 16, v.second[2] | v.second[3] << 16,
                           v.grid[0] | v.grid[1] << 16, v.octahedral});
}

void write_ribbon(const RibbonDraw& r, bool quad, bool lit, uint32_t first, uint32_t base,
                  const std::array<uint32_t, 20>& head, std::vector<uint32_t>& vertices,
                  std::vector<uint16_t>& indices, std::vector<uint32_t>& records, uint32_t* feed) {
    const size_t n = r.points.size();
    const uint32_t side = 1u << r.light, per = quad ? 5 : 2;
    const uint32_t total = side == 1 ? (uint32_t)n - 1 : ((side - 1) * ((uint32_t)n - 1) + 1) * side;
    const auto fed = [&]() {
        const uint32_t k = (uint32_t)(records.size() / 20) - first;
        if (feed) feed[k] = (side > 1 && r.attribute & 2 ? total - 1 - k : k) + first | (uint32_t)r.reset << 31;
    };
    for (size_t i = 0; i < n; ++i) {
        const bool last = i == n - 1;
        const RibbonPoint &p0 = r.points[i], &p1 = r.points[last ? i : i + 1];
        Vec a0{}, a1{};
        for (size_t k = 0; k < 3; ++k) {
            a0[k] = (r.shift ? r.shift[i][k] : ZERO) + p0.position[k];
            a1[k] = p1.position[k] + (r.shift ? r.shift[last ? i : i + 1][k] : ZERO);
        }
        if (!(quad && last)) {
            if (quad) {
                for (const uint32_t at : {0u, 1u, 4u, 3u, 0xffffu, 0u, 2u, 4u, 3u, 0xffffu})
                    indices.push_back((uint16_t)(at == 0xffffu ? at : base + at));
            } else {
                indices.push_back((uint16_t)base);
                indices.push_back((uint16_t)(base + 1));
            }
            base += per;
            std::array<RibbonVertex, 5> group{};
            for (uint32_t k = 0; k < (quad ? 4u : 2u); ++k) {
                const bool far = k >= 2;
                const Vec& anchor = far ? a1 : a0;
                const RibbonPoint& point = far ? p1 : p0;
                group[k].slot = r.slot;
                for (size_t lane = 0; lane < 3; ++lane) group[k].position[lane] = anchor[lane] + r.offset[lane];
                group[k].color = multiplied(r.color, point.color);
                group[k].octahedral = octahedral(point.tangent);
            }
            for (uint32_t k = 0; k < (quad ? 4u : 2u); k += 2) {
                const RibbonPoint& point = k ? p1 : p0;
                const float scaled = point.scale * r.size_x;
                const uint32_t lo = half_of(-scaled * r.basing) | half_of(-r.size_y) << 16;
                const uint32_t hi = half_of((ONE - r.basing) * point.scale * r.size_x) | half_of(r.size_y) << 16;
                paired(group[k], group[k + 1], r, point, i, lo, hi);
            }
            if (quad) group[4] = centred(r, p0, p1, a0, a1);
            for (uint32_t k = 0; k < per; ++k) {
                if (lit) {
                    const bool single = side == 1;
                    const uint32_t row = single && last ? (uint32_t)i - 1 : single ? (uint32_t)i : 0;
                    group[k].lights[0] = (first + row) & 0xffff;
                    group[k].grid[0] = (single && last ? 2 * ((uint32_t)i - 1)
                                                       : (((1 < k) + (uint32_t)i) * 2 - (3 < k))) & 0xffff;
                }
                put_vertex(vertices, group[k]);
            }
        }
        if (!lit) continue;
        std::array<uint32_t, 20> rec = head;
        rec[3] = (head[3] & 0xffff0000u) | 0x100u | side;
        rec[15] = r.normal;
        if (side == 1) {
            if (last) continue;
            for (size_t k = 0; k < 3; ++k) rec[k] = raw((feed ? r.centre[k] : (a0[k] + a1[k]) * HALF) + r.moved[k]);
            rec[14] = 0x7f000000u | (r.attribute & 1);
            fed();
            records.insert(records.end(), rec.begin(), rec.end());
            continue;
        }
        const float step = ONE / (float)(side - 1);
        for (uint32_t row = 0; row < (last ? 1u : side - 1); ++row) {
            Vec at{}, t{};
            for (size_t k = 0; k < 3; ++k) {
                at[k] = a0[k] + step * (a1[k] - a0[k]) * (float)row + r.moved[k];
                t[k] = (float)row * step * (p1.tangent[k] - p0.tangent[k]) + p0.tangent[k];
            }
            uint32_t packed = r.attribute & 1;
            for (size_t k = 0; k < 3; ++k) {
                const float clamped = std::min(std::max(t[k], -ONE), ONE);
                const int byte = _mm_cvttss_si32(_mm_set_ss((clamped + ONE) * HALF * WHITE));
                packed |= ((uint32_t)byte & 0xff) << (24 - 8 * k);
            }
            for (uint32_t column = 0; column < side; ++column) {
                for (size_t k = 0; k < 3; ++k) rec[k] = raw(at[k] + r.moved[k]);
                rec[4] = raw(r.basing * r.size_x);
                rec[5] = 0;
                rec[6] = raw((float)column * (step * r.size_x));
                rec[7] = 0;
                rec[14] = packed;
                fed();
                records.insert(records.end(), rec.begin(), rec.end());
            }
        }
    }
    if (!quad) indices.push_back(0xffff);
}

struct RibbonSlot {
    uint32_t attribute = 0;
    float basing = ZERO, inverse = ZERO;
    Vec offset{};
    std::vector<RibbonPoint> points;
    const Vec* shift = nullptr;
    bool drawn = false, ends = false, split = false;
    std::vector<RibbonPoint> second;
    Vec centre(const std::vector<RibbonPoint>& of) const {
        const size_t n = of.size(), a = ends ? n - 1 : (n - 1) >> 1, b = ends ? 0 : n >> 1;
        return {(of[a].position[0] + of[b].position[0]) * HALF, (of[a].position[1] + of[b].position[1]) * HALF,
                (of[a].position[2] + of[b].position[2]) * HALF};
    }
};

template <typename J> RibbonPoint ribbon_point(const J& j) { return {j.position, j.tangent, j.u, j.scale, j.color}; }

RibbonPoint ribbon_point(const Lightweight::Joint& j) { return {j.position, j.direction, j.along, j.scale, j.color}; }

template <typename J> std::vector<RibbonPoint> ribbon_points(const std::vector<J>& joints, uint32_t count) {
    if (count > joints.size()) throw Fault{"a ribbon counts more control points than it holds"};
    std::vector<RibbonPoint> out;
    out.reserve(count);
    for (uint32_t at = 0; at < count; ++at) out.push_back(ribbon_point(joints[at]));
    return out;
}

RibbonSlot ribbon_slot_of(const Step* type, size_t slot, float basing);

RibbonSlot ribbon_slot(const Step* type, size_t slot, float basing) {
    if (const Lightning* t = dynamic_cast<const Lightning*>(type)) {
        const Lightning::Slot& s = t->slots[slot];
        RibbonSlot out{(uint32_t)t->front, basing, ZERO, {}, ribbon_points(s.joints, s.active)};
        out.drawn = s.count > 1 && s.active && (t->shape || t->floor <= s.length);
        out.ends = true;
        return out;
    }
    if (const Expensive* t = dynamic_cast<const Expensive*>(type)) {
        const Expensive::Slot& s = t->slots[slot];
        RibbonSlot out{(uint32_t)t->front, basing, ZERO, {}, ribbon_points(s.points, s.count)};
        out.drawn = s.active && s.count;
        out.ends = true;
        return out;
    }
    if (const Strain* t = dynamic_cast<const Strain*>(type)) {
        const Strain::Slot& s = t->slots[slot];
        RibbonSlot out{s.flags & 1, basing, ZERO, {}, ribbon_points(s.joints, s.flags & 2 ? s.parts[0] : s.count)};
        out.drawn = true;
        out.split = s.flags & 2;
        if (out.split) {
            if (s.parts[0] + s.parts[1] > s.joints.size())
                throw Fault{"a cut strain ribbon holds fewer points than its parts"};
            for (uint32_t at = s.parts[0]; at < s.parts[0] + s.parts[1]; ++at)
                out.second.push_back(ribbon_point(s.joints[at]));
        }
        return out;
    }
    RibbonSlot out = ribbon_slot_of(type, slot, basing);
    out.drawn = out.points.size() > 1;
    return out;
}

RibbonSlot ribbon_slot_of(const Step* type, size_t slot, float basing) {
    if (const Ribbon* t = dynamic_cast<const Ribbon*>(type)) {
        const Ribbon::Slot& s = t->slots[slot];
        return {s.attribute, s.basing, s.inverse, s.offset, ribbon_points(s.joints, s.count)};
    }
    if (const Follow* t = dynamic_cast<const Follow*>(type)) {
        const Follow::Slot& s = t->slots[slot];
        if (s.shift && s.active > t->render) throw Fault{"a ribbon has more control points than joint offsets"};
        return {s.attribute, basing, s.inverse, {}, ribbon_points(s.joints, s.active), s.shift};
    }
    if (const Chain* t = dynamic_cast<const Chain*>(type)) {
        const Chain::Slot& s = t->slots[slot];
        return {s.attribute, s.basing, ZERO, s.offset, ribbon_points(s.joints, s.count)};
    }
    if (const FixEnd* t = dynamic_cast<const FixEnd*>(type)) {
        const FixEnd::Slot& s = t->slots[slot];
        if (s.shift && s.count > t->count) throw Fault{"a ribbon has more control points than joint offsets"};
        return {s.attribute, s.basing, ZERO, {}, ribbon_points(s.joints, s.count), s.shift};
    }
    if (const Lightweight* t = dynamic_cast<const Lightweight*>(type)) {
        const Lightweight::Slot& s = t->slots[slot];
        return {s.attribute, basing, ZERO, {}, ribbon_points(s.joints, s.count)};
    }
    if (const RibbonTrail* t = dynamic_cast<const RibbonTrail*>(type)) {
        const RibbonTrail::Slot& s = t->slots[slot];
        return {0, basing, ZERO, {}, ribbon_points(s.joints, s.count)};
    }
    if (const Grouped* t = dynamic_cast<const Grouped*>(type)) {
        if (slot % t->size || slot / t->size >= t->slots.size()) return {};
        const Grouped::Slot& s = t->slots[slot / t->size];
        return {s.attribute, basing, ZERO, {}, ribbon_points(s.joints, s.active)};
    }
    throw Fault{"a ribbon draw's emitter has no ribbon type REasy draws"};
}

template <typename T> const T& step_at(const Engine& engine, Py_ssize_t index, const char* missing) {
    const T* step = index >= 0 && (size_t)index < engine.steps.size()
                        ? dynamic_cast<const T*>(engine.steps[(size_t)index].get())
                        : nullptr;
    if (!step) throw Fault{missing};
    return *step;
}

template <typename T> PyObject* bytes_of(const std::vector<T>& values) {
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(values.data()),
                                     (Py_ssize_t)(values.size() * sizeof(T)));
}

uint32_t bolt_alpha(const Expensive& t, const Record& r, float alpha, float bare) {
    const bool own = (t.appear && (r.phase == 2 || r.phase == 3)) || (t.vanish && r.phase == 8);
    const float chosen = t.appear && r.phase == 2 ? ZERO : own ? bare / WHITE : alpha / WHITE;
    return (uint32_t)_mm_cvttss_si64(_mm_set_ss(chosen * WHITE)) & 0xff;
}

uint32_t ribbon_tone(const Record& r, unsigned int flags, float life, const Expensive* bolt) {
    const float alpha = flags & 64 ? life * (float)r.color[3]
                                   : life * ((float)r.vanish / WHITE) * (float)r.color[3] * r.alphaRate;
    return r.color[0] | (uint32_t)r.color[1] << 8 | (uint32_t)r.color[2] << 16 |
           (flags & 256 ? bolt_alpha(*bolt, r, alpha, (float)r.vanish / WHITE * (float)r.color[3] * r.alphaRate)
                        : (uint32_t)_mm_cvttss_si32(_mm_set_ss(alpha))) << 24;
}

void ribbon_size(RibbonDraw& d, const Record& r, unsigned int flags) {
    float x = r.size[0] * r.sizeScalar * r.sizeFix[0], y = r.size[1] * r.sizeScalar * r.sizeFix[1];
    if (r.useSizeMultiplier) {
        x = x * r.sizeMultiplier[0];
        y = y * r.sizeMultiplier[1];
    }
    d.size_x = flags & 2 ? -x : x;
    d.size_y = flags & 128 ? r.sizeFix[1] : flags & 32 ? ONE : y;
}

PyObject* motion_ribbons(Motion* self, PyObject* args) {
    PyObject *slots, *lives, *turns, *fresh, *lighting;
    unsigned int flags;
    Py_ssize_t scrolled, textured, per;
    float basing;
    if (!PyArg_ParseTuple(args, "OOOOIOnnfn", &slots, &lives, &turns, &fresh, &flags, &lighting, &scrolled,
                          &textured, &basing, &per))
        return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        const Engine& engine = *self->engine;
        const Ref fast(PySequence_Fast(slots, "expected a list of slots")),
            alphas(PySequence_Fast(lives, "expected a list of alphas")),
            rotated(PySequence_Fast(turns, "expected a list of rotate flags")),
            firsts(PySequence_Fast(fresh, "expected a list of first-draw flags"));
        const Py_ssize_t count = PySequence_Fast_GET_SIZE(fast.object);
        if (PySequence_Fast_GET_SIZE(alphas.object) != count || PySequence_Fast_GET_SIZE(rotated.object) != count
            || PySequence_Fast_GET_SIZE(firsts.object) != count)
            throw Fault{"the alphas, rotate or first-draw flags do not cover the slots"};
        unsigned int level = 0, mark = 0, tone = 0, tail = 0;
        std::array<float, 3> ratios{};
        std::array<float, 4> offset{};
        const bool lit = lighting != Py_None;
        if (lit && !PyArg_ParseTuple(lighting, "IIfffIIffff", &level, &mark, &ratios[0], &ratios[1], &ratios[2],
                                     &tone, &tail, &offset[0], &offset[1], &offset[2], &offset[3]))
            throw Raised{};
        std::array<uint32_t, 20> head{};
        head[3] = (tone & 0xff) << 16 | (mark & 0xff) << 24;
        for (size_t at = 0; at < 3; ++at) head[16 + at] = raw(ratios[at]);
        head[19] = tail;
        const Scroll* scroll = flags & 8 ? &step_at<Scroll>(engine, scrolled, "a scrolling ribbon has no UV scroll")
                                         : nullptr;
        const TextureUnit* unit =
            flags & 4 ? &step_at<TextureUnit>(engine, textured, "a texture unit ribbon has no texture unit") : nullptr;
        const Grouped* grouped = dynamic_cast<const Grouped*>(engine.type);
        const Expensive* bolt = dynamic_cast<const Expensive*>(engine.type);
        if (flags & 256 && !bolt) throw Fault{"a bolt alpha ribbon draw has no TypeLightningExpensive"};
        std::vector<uint32_t> vertices, records, drawn, sorts,
            entries(per > 0 ? engine.records.size() * (size_t)per : 0, 0xffffffffu);
        std::vector<uint16_t> indices;
        for (Py_ssize_t at = 0; at < count; ++at) {
            const int64_t slot = whole(PySequence_Fast_GET_ITEM(fast.object, at));
            if (!slot_of(self, (Py_ssize_t)slot)) throw Raised{};
            const Record& r = engine.records[(size_t)slot];
            if (!r.color[3] && !(flags & 64)) continue;
            RibbonSlot s = ribbon_slot(engine.type, (size_t)slot, basing);
            if (!s.drawn) continue;
            const size_t index = grouped ? grouped->index((size_t)slot) : (size_t)slot;
            RibbonDraw d;
            const float life = flags & 1 ? ONE : (float)whole(PySequence_Fast_GET_ITEM(alphas.object, at)) / WHITE;
            d.color = ribbon_tone(r, flags, life, bolt);
            d.slot = (uint32_t)index;
            d.normal = r.normal;
            d.light = level;
            d.attribute = (s.attribute & 3) | (uint32_t)(whole(PySequence_Fast_GET_ITEM(rotated.object, at)) & 1) << 2;
            if (scroll) {
                d.uv_x = scroll->states[(size_t)slot][4];
                d.uv_y = scroll->states[(size_t)slot][5];
            }
            ribbon_size(d, r, flags);
            d.basing = s.basing;
            d.offset = s.offset;
            if (lit) d.moved = r.lit(offset);
            d.texunit = unit != nullptr;
            for (size_t layer = 0; unit && layer < 3; ++layer)
                for (size_t lane = 0; lane < 8; ++lane)
                    d.custom[8 * layer + lane] = bits(unit->states[(size_t)slot][layer][6 + lane]);
            d.shift = s.shift;
            d.reset = PyObject_IsTrue(PySequence_Fast_GET_ITEM(firsts.object, at)) == 1;
            drawn.push_back((uint32_t)slot);
            const uint32_t side = 1u << level;
            const auto counted = [&](size_t n) { return side == 1 ? n - 1 : ((side - 1) * (n - 1) + 1) * side; };
            const size_t from = index * (size_t)per, last = s.split ? counted(s.second.size()) : 0;
            for (int part = 0; part < (s.split ? 2 : 1); ++part) {
                std::vector<RibbonPoint>& points = part ? s.second : s.points;
                if (points.empty()) continue;
                const size_t start = part ? from + (size_t)per - last : from;
                if (lit && per > 0 && (start + counted(points.size()) > entries.size() || part && last > (size_t)per))
                    throw Fault{"a ribbon's temporal lighting entries run past the emitter's"};
                d.centre = s.centre(points);
                if (s.split) d.attribute = d.attribute & ~2u | (uint32_t)part << 1;
                d.points = std::move(points);
                const uint32_t first = (uint32_t)indices.size();
                write_ribbon(d, flags & 16, lit, (uint32_t)(records.size() / 20), (uint32_t)(vertices.size() / 12),
                             head, vertices, indices, records, lit && per > 0 ? entries.data() + start : nullptr);
                const Mat& final = engine.context.final;
                sorts.insert(sorts.end(), {raw(d.centre[0] - final[12]), raw(d.centre[1] - final[13]),
                                           raw(d.centre[2] - final[14]), (d.color >> 8 & 0xff0000u) | first,
                                           ((uint32_t)indices.size() - first) << 16 | (first & 0xffff)});
            }
        }
        const Ref made(bytes_of(vertices)), cut(bytes_of(indices)), lights(bytes_of(records)),
            listed(bytes_of(drawn)), fed(bytes_of(lit ? entries : std::vector<uint32_t>{})), sorted(bytes_of(sorts));
        return PyTuple_Pack(6, made.object, cut.object, lights.object, listed.object, fed.object, sorted.object);
    });
}

uint32_t strip_colour(uint32_t a, uint32_t b) {
    return ((a >> 24) * (b >> 24) * 0x10102u & 0xff000000u) |
           ((a >> 16 & 0xff) * (b >> 16 & 0xff) * 0x8081u >> 7 & 0xff0000u) |
           ((a >> 8 & 0xff) * (b >> 8 & 0xff) * 0x8081u >> 15 & 0xff00u) | ((a & 0xff) * (b & 0xff)) / 0xff;
}

void trail_frame(std::vector<Trail::Point>& p, uint32_t side, uint32_t sections, float least, bool tangents,
                 bool normals) {
    const auto unit = [&](const Vec& a, const Vec& b) {
        const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
        const float len = std::sqrt(dz * dz + (dx * dx + dy * dy)), s = len < least ? ONE : ONE / len;
        return Vec{dx * s, dy * s, dz * s};
    };
    if (tangents && sections > 1) {
        for (uint32_t r = 1; r < sections; ++r) {
            const Vec t = unit(p[(size_t)(r - 1) * side].position, p[(size_t)r * side].position);
            for (uint32_t v = 0; v < side; ++v) p[(size_t)r * side + v].tangent = t;
        }
        for (uint32_t v = 0; v < side; ++v) p[v].tangent = p[side].tangent;
    }
    if (!normals || sections < 2) return;
    for (uint32_t r = 0; r < sections; ++r) {
        const Vec d = unit(p[(size_t)r * side].position, p[(size_t)r * side + 1].position);
        const Vec& t = p[(size_t)r * side].tangent;
        const Vec n{d[1] * t[2] - t[1] * d[2], d[2] * t[0] - t[2] * d[0], d[0] * t[1] - t[0] * d[1]};
        for (uint32_t v = 0; v < side; ++v) p[(size_t)r * side + v].normal = n;
    }
}

PyObject* motion_trails(Motion* self, PyObject* args) {
    PyObject *slots, *lives, *turns, *fresh, *lighting;
    unsigned int flags;
    Py_ssize_t scrolled, per;
    if (!PyArg_ParseTuple(args, "OOOOIOnn", &slots, &lives, &turns, &fresh, &flags, &lighting, &scrolled, &per))
        return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        const Engine& engine = *self->engine;
        const Trail* trail = dynamic_cast<const Trail*>(engine.type);
        if (!trail) throw Fault{"a polygon trail draw of an emitter without a polygon trail"};
        const Ref fast(PySequence_Fast(slots, "expected a list of slots")),
            alphas(PySequence_Fast(lives, "expected a list of alphas")),
            rotated(PySequence_Fast(turns, "expected a list of rotate flags")),
            firsts(PySequence_Fast(fresh, "expected a list of first-draw flags"));
        const Py_ssize_t count = PySequence_Fast_GET_SIZE(fast.object);
        if (PySequence_Fast_GET_SIZE(alphas.object) != count || PySequence_Fast_GET_SIZE(rotated.object) != count
            || PySequence_Fast_GET_SIZE(firsts.object) != count)
            throw Fault{"the alphas, rotate or first-draw flags do not cover the slots"};
        unsigned int level = 0, mark = 0, tone = 0, tail = 0;
        std::array<float, 3> ratios{};
        std::array<float, 4> offset{};
        const bool lit = lighting != Py_None;
        if (lit && !PyArg_ParseTuple(lighting, "IIfffIIffff", &level, &mark, &ratios[0], &ratios[1], &ratios[2],
                                     &tone, &tail, &offset[0], &offset[1], &offset[2], &offset[3]))
            throw Raised{};
        std::array<uint32_t, 20> head{};
        head[3] = (tone & 0xff) << 16 | (mark & 0xff) << 24 | 1u;
        head[11] = raw(ONE);
        for (size_t at = 0; at < 3; ++at) head[16 + at] = raw(ratios[at]);
        head[19] = tail;
        const Scroll* scroll = flags & 8 ? &step_at<Scroll>(engine, scrolled, "a scrolling trail has no UV scroll")
                                         : nullptr;
        std::vector<uint32_t> vertices, records, drawn, sorts,
            entries(per > 0 ? engine.records.size() * (size_t)per : 0, 0xffffffffu);
        std::vector<uint16_t> indices;
        const uint32_t side = trail->side;
        for (Py_ssize_t at = 0; at < count; ++at) {
            const int64_t slot = whole(PySequence_Fast_GET_ITEM(fast.object, at));
            if (!slot_of(self, (Py_ssize_t)slot)) throw Raised{};
            const Record& r = engine.records[(size_t)slot];
            const Trail::Slot& s = trail->slots[(size_t)slot];
            if (!r.color[3] || s.count < 2) continue;
            const uint32_t sections = s.sections, base = (uint32_t)(vertices.size() / 9);
            if (lit && per > 0 && sections > (uint32_t)per)
                throw Fault{"a polygon trail's lighting rows run past its temporal entries"};
            std::vector<Trail::Point> p(s.points.begin(), s.points.begin() + (std::ptrdiff_t)sections * side);
            trail_frame(p, side, sections, trail->least, flags & 2, flags & 4);
            const float life = flags & 1 ? ONE : (float)whole(PySequence_Fast_GET_ITEM(alphas.object, at)) / WHITE;
            const float alpha = life * ((float)r.vanish / WHITE) * (float)r.color[3] * r.alphaRate;
            const uint32_t color = r.color[0] | (uint32_t)r.color[1] << 8 | (uint32_t)r.color[2] << 16 |
                                   (uint32_t)_mm_cvttss_si32(_mm_set_ss(alpha)) << 24;
            const float uv_x = scroll ? scroll->states[(size_t)slot][4] : ZERO,
                        uv_y = scroll ? scroll->states[(size_t)slot][5] : ZERO;
            const bool turned = whole(PySequence_Fast_GET_ITEM(rotated.object, at)) & 1;
            const uint32_t first = (uint32_t)(records.size() / 20);
            drawn.push_back((uint32_t)slot);
            for (uint32_t j = 0; j + 1 < side; ++j) {
                const uint32_t first = (uint32_t)indices.size();
                for (uint32_t i = 0; i < sections; ++i) {
                    indices.push_back((uint16_t)(base + j + i * side));
                    indices.push_back((uint16_t)(base + j + i * side + 1));
                }
                indices.push_back(0xffff);
                sorts.insert(sorts.end(), {raw(p[j].position[0]), raw(p[j].position[1]), raw(p[j].position[2]),
                                           (p[j].color >> 8 & 0xff0000u) | first,
                                           (first & 0xffff) | sections << 17 | 0x10000u});
            }
            for (uint32_t i = 0; i < sections * side; ++i) {
                const Trail::Point& q = p[i];
                uint32_t uv;
                if (!turned)
                    uv = half_of(q.u + uv_x) | half_of(q.v + uv_y) << 16;
                else if (!(flags & 16))
                    uv = half_of(ONE - q.v - uv_y) | half_of(q.u + ZERO + uv_x) << 16;
                else
                    uv = half_of(q.v + ZERO + uv_y) | half_of(ONE - q.u - uv_x) << 16;
                vertices.insert(vertices.end(), {(uint32_t)slot, raw(q.position[0]), raw(q.position[1]),
                                                 raw(q.position[2]), strip_colour(q.color, color), uv,
                                                 lit ? (first + i / side) & 0xffff : 0u, octahedral(q.tangent),
                                                 octahedral(q.normal)});
            }
            if (!lit) continue;
            const Vec world = r.world(), moved = r.lit(offset);
            const bool reset = PyObject_IsTrue(PySequence_Fast_GET_ITEM(firsts.object, at)) == 1;
            for (uint32_t row = 0; row < sections; ++row) {
                const Vec &a = p[(size_t)row * side].position, &b = p[(size_t)row * side + side - 1].position;
                std::array<uint32_t, 20> rec = head;
                for (size_t k = 0; k < 3; ++k) rec[k] = raw((level ? (a[k] + b[k]) * HALF : world[k]) + moved[k]);
                rec[15] = r.normal;
                if (per > 0) entries[(size_t)slot * (size_t)per + row] = (first + row) | (uint32_t)reset << 31;
                records.insert(records.end(), rec.begin(), rec.end());
            }
        }
        const Ref made(bytes_of(vertices)), cut(bytes_of(indices)), lights(bytes_of(records)),
            listed(bytes_of(drawn)), fed(bytes_of(lit ? entries : std::vector<uint32_t>{})), sorted(bytes_of(sorts));
        return PyTuple_Pack(6, made.object, cut.object, lights.object, listed.object, fed.object, sorted.object);
    });
}

struct PartsState {
    std::vector<float> part, speed, coef, time;
    uint32_t salt, skipped, counter;
    int64_t order, play, still, clamp;
    float epsilon, count, wrap;
    bool in_order, ends, fixed, before, pin, keep, counted, typed;
    std::vector<uint32_t> rank, instance, table;
};

struct PartsObject {
    PyObject_HEAD
    PartsState* state;
};

PyTypeObject parts_type = {PyVarObject_HEAD_INIT(nullptr, 0)};

PyObject* parts_new(PyTypeObject* kind, PyObject* args, PyObject*) {
    Py_ssize_t slots;
    unsigned int salt, skipped, counter;
    long long order, play, still, clamp;
    float epsilon, count, wrap;
    int in_order, ends, fixed, before, pin, keep, counted, typed;
    Py_ssize_t groups;
    if (!PyArg_ParseTuple(args, "nIILLLLfffppppppIppn", &slots, &salt, &skipped, &order, &play, &still, &clamp,
                          &epsilon, &count, &wrap, &in_order, &ends, &fixed, &before, &pin, &keep, &counter, &counted,
                          &typed, &groups))
        return nullptr;
    if (slots < 0 || groups < 0) {
        PyErr_SetString(PyExc_ValueError, "the slot or part group count is negative");
        return nullptr;
    }
    PartsObject* self = (PartsObject*)kind->tp_alloc(kind, 0);
    if (!self) return nullptr;
    PyObject* made = guarded(PyExc_ValueError, [&]() -> PyObject* {
        const std::vector<float> zeros((size_t)slots, ZERO);
        self->state = new PartsState{zeros, zeros, zeros, zeros, salt, skipped, counter, order, play, still, clamp,
                                     epsilon, count, wrap, in_order != 0, ends != 0, fixed != 0, before != 0, pin != 0,
                                     keep != 0, counted != 0, typed != 0, std::vector<uint32_t>((size_t)slots),
                                     std::vector<uint32_t>((size_t)slots), std::vector<uint32_t>((size_t)groups)};
        return (PyObject*)self;
    });
    if (!made) Py_DECREF(self);
    return made;
}

void parts_dealloc(PartsObject* self) {
    delete self->state;
    Py_TYPE(self)->tp_free((PyObject*)self);
}

uint32_t part_number(float part) { return (uint32_t)_mm_cvttss_si64(_mm_set_ss(part)); }

void parts_counted(PartsState& s, size_t at) {
    const uint32_t part = s.typed ? 0u : part_number(s.part[at]);
    if (s.counted && part < s.table.size()) s.rank[at] = s.table[part]++;
}

bool parts_slot(const PartsState& s, Py_ssize_t slot) {
    if (slot >= 0 && (size_t)slot < s.part.size()) return true;
    PyErr_SetString(PyExc_IndexError, "particle slot out of range");
    return false;
}

PyObject* parts_begin(PartsObject* self, PyObject* args) {
    PartsState& s = *self->state;
    Py_ssize_t slot;
    unsigned int serial, seed, state, low, high;
    float least, most;
    PyObject* coefs;
    if (!PyArg_ParseTuple(args, "nIIIIIffO", &slot, &serial, &seed, &state, &low, &high, &least, &most, &coefs) ||
        !parts_slot(s, slot))
        return nullptr;
    if (!s.in_order && !s.pin && high == low) {
        PyErr_SetString(PyExc_ValueError, "the two start parts are equal");
        return nullptr;
    }
    Random random = salted(s.salt, seed, state, serial);
    for (uint32_t at = 0; at < s.skipped; ++at) random.next();
    uint32_t part;
    if (s.in_order) {
        part = s.counter;
        s.counter = s.counter + 1;
        if (s.counter >= high) s.counter = low;
    } else if (s.pin) {
        part = random.next();
    } else {
        part = random.next() % (high - low) + low;
    }
    const size_t at = (size_t)slot;
    s.time[at] = ZERO;
    if (!s.ends && s.play == s.still) {
        if (!s.pin) s.part[at] = (float)part;
        if (!s.keep) s.speed[at] = ZERO;
        s.coef[at] = ONE;
        parts_counted(s, at);
        Py_RETURN_NONE;
    }
    float speed = ((float)random.next() * UNIT * (most - least) + least) * 60.0f, coef = ONE, placed = (float)part;
    if (coefs != Py_None) {
        double base, range;
        if (!PyArg_ParseTuple(coefs, "dd", &base, &range)) return nullptr;
        coef = ((float)random.next() * UNIT * TWO - ONE) * (float)range + (float)base;
    }
    if (s.order == 1 || (s.order == 2 && !(random.next() & 1))) {
        speed = speed * -ONE;
        placed = s.epsilon + placed;
    }
    if (!s.pin) s.part[at] = placed;
    if (!s.keep) s.speed[at] = speed;
    s.coef[at] = coef;
    parts_counted(s, at);
    Py_RETURN_NONE;
}

PyObject* parts_step(PartsObject* self, PyObject* args) {
    PartsState& s = *self->state;
    Py_ssize_t slot;
    float delta;
    if (!PyArg_ParseTuple(args, "nf", &slot, &delta) || !parts_slot(s, slot)) return nullptr;
    const size_t at = (size_t)slot;
    const float speed = s.speed[at], coef = s.coef[at];
    s.time[at] = s.time[at] + delta;
    if (speed == ZERO) {
        parts_counted(s, at);
        Py_RETURN_FALSE;
    }
    float change = coef, moved = speed * delta;
    if (s.fixed) {
        const float frames = delta * 60.0f;
        change = power_of(coef, frames);
        const float scale = coef != ONE && frames > ZERO ? (ONE - change) / (ONE - coef) / frames : ONE;
        moved = scale * speed * delta;
    }
    const float part = s.pin ? s.part[at] : moved + s.part[at];
    s.part[at] = part;
    if (!s.keep) s.speed[at] = change * speed;
    const bool backward = s.before ? speed < ZERO : !(s.speed[at] > ZERO);
    if (s.ends) {
        const bool ended = backward ? part < ZERO : s.count <= part;
        if (ended) s.part[at] = backward ? ZERO : s.count - ONE;
        parts_counted(s, at);
        return PyBool_FromLong(ended);
    }
    if (backward && part < ZERO) {
        const float wrapped = s.count - remainder_of(-part, s.count), cap = s.count * s.wrap;
        s.part[at] = s.play == s.clamp ? ZERO : wrapped < cap ? wrapped : cap;
    } else if (!backward && s.count <= part) {
        s.part[at] = s.play == s.clamp ? s.count - ONE : remainder_of(part, s.count);
    }
    parts_counted(s, at);
    Py_RETURN_FALSE;
}

PyObject* parts_get(PartsObject* self, PyObject* args) {
    const PartsState& s = *self->state;
    Py_ssize_t slot;
    if (!PyArg_ParseTuple(args, "n", &slot) || !parts_slot(s, slot)) return nullptr;
    const size_t at = (size_t)slot;
    return Py_BuildValue("(ffff)", s.part[at], s.speed[at], s.coef[at], s.time[at]);
}

PyObject* parts_put(PartsObject* self, PyObject* args) {
    PartsState& s = *self->state;
    Py_ssize_t slot;
    float part, speed;
    if (!PyArg_ParseTuple(args, "nff", &slot, &part, &speed) || !parts_slot(s, slot)) return nullptr;
    s.part[(size_t)slot] = part;
    s.speed[(size_t)slot] = speed;
    Py_RETURN_NONE;
}

PyObject* parts_reset(PartsObject* self, PyObject*) {
    std::fill(self->state->table.begin(), self->state->table.end(), 0u);
    Py_RETURN_NONE;
}

PyObject* parts_scatter(PartsObject* self, PyObject* alive) {
    PartsState& s = *self->state;
    const Ref fast(PySequence_Fast(alive, "expected a list of live slots"));
    if (!fast.object) return nullptr;
    if (!s.counted) Py_RETURN_NONE;
    for (size_t at = 1; at < s.table.size(); ++at) s.table[at] += s.table[at - 1];
    for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(fast.object); ++at) {
        const Py_ssize_t slot = PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(fast.object, at));
        if (!parts_slot(s, slot)) return nullptr;
        const uint32_t part = part_number(s.part[(size_t)slot]);
        if (part >= s.table.size()) continue;
        const uint32_t index = (part ? s.table[part - 1] : 0u) + s.rank[(size_t)slot];
        if (index < s.instance.size()) s.instance[index] = (uint32_t)slot;
    }
    Py_RETURN_NONE;
}

PyObject* parts_offsets(PartsObject* self, PyObject*) {
    const std::vector<uint32_t>& table = self->state->table;
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(table.data()),
                                     (Py_ssize_t)(table.size() * sizeof(uint32_t)));
}

PyObject* parts_instances(PartsObject* self, PyObject*) {
    const std::vector<uint32_t>& instance = self->state->instance;
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(instance.data()),
                                     (Py_ssize_t)(instance.size() * sizeof(uint32_t)));
}

PyMethodDef parts_methods[] = {{"begin", (PyCFunction)parts_begin, METH_VARARGS, nullptr},
                               {"offsets", (PyCFunction)parts_offsets, METH_NOARGS, nullptr},
                               {"instances", (PyCFunction)parts_instances, METH_NOARGS, nullptr},
                               {"reset", (PyCFunction)parts_reset, METH_NOARGS, nullptr},
                               {"scatter", (PyCFunction)parts_scatter, METH_O, nullptr},
                               {"step", (PyCFunction)parts_step, METH_VARARGS, nullptr},
                               {"get", (PyCFunction)parts_get, METH_VARARGS, nullptr},
                               {"put", (PyCFunction)parts_put, METH_VARARGS, nullptr},
                               {nullptr, nullptr, 0, nullptr}};

struct MaterialsState {
    struct Param {
        int32_t index;
        uint32_t type, elements;
        bool saturate;
    };
    struct Expression {
        int32_t row;
        uint32_t op, type, lane;
        bool range;
    };
    struct Clipped {
        int32_t row;
        uint32_t lane;
    };
    std::vector<uint8_t> base;
    std::vector<std::array<uint32_t, 2>> table;
    std::array<int32_t, 4> found;
    std::vector<Param> params;
    std::vector<std::array<float, 8>> entries, rows;
    std::vector<uint8_t> flags;
    std::vector<Expression> expressions;
    std::vector<std::array<float, 4>> results;
    std::vector<uint32_t> expressed, listed;
    std::vector<Clipped> clipped;
    std::vector<Track> tracks;
    std::unique_ptr<Clip> clip;
    std::vector<Clock> clocks;
    uint32_t salt;
    size_t groups;
    float rate = ZERO;
    bool per_slot, particle_random, legacy_clip = false, legacy_range = false, legacy_mode = false;
};

struct MaterialsObject {
    PyObject_HEAD
    MaterialsState* state;
};

PyTypeObject materials_type = {PyVarObject_HEAD_INIT(nullptr, 0)};

PyObject* item_of(const Ref& list, Py_ssize_t at) { return PySequence_Fast_GET_ITEM(list.object, at); }

std::vector<uint32_t> rows_of(PyObject* rows) {
    const Ref listed(PySequence_Fast(rows, "expected a list of parameter rows"));
    std::vector<uint32_t> out;
    for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(listed.object); ++at)
        out.push_back((uint32_t)whole(item_of(listed, at)));
    return out;
}

PyObject* materials_new(PyTypeObject* kind, PyObject* args, PyObject*) {
    const char* base;
    Py_ssize_t size, slots;
    PyObject *table, *found, *params;
    unsigned int salt;
    int per_slot, particle_random;
    if (!PyArg_ParseTuple(args, "y#OOOnIpp", &base, &size, &table, &found, &params, &slots, &salt, &per_slot,
                          &particle_random))
        return nullptr;
    return guarded(PyExc_TypeError, [&]() -> PyObject* {
        auto state = std::make_unique<MaterialsState>();
        const Ref rows(PySequence_Fast(table, "expected the material's offset and element pairs")),
            looked(PySequence_Fast(found, "expected the four looked-up parameter indices")),
            listed(PySequence_Fast(params, "expected the item's parameter rows"));
        state->base.assign(base, base + size);
        for (Py_ssize_t at = 0; at + 1 < PySequence_Fast_GET_SIZE(rows.object); at += 2)
            state->table.push_back({(uint32_t)whole(item_of(rows, at)), (uint32_t)whole(item_of(rows, at + 1))});
        for (Py_ssize_t at = 0; at < 4; ++at) state->found[(size_t)at] = (int32_t)whole(item_of(looked, at));
        std::vector<std::array<float, 8>> held;
        for (Py_ssize_t at = 0; at + 7 < PySequence_Fast_GET_SIZE(listed.object); at += 8) {
            const uint32_t elements = (uint32_t)whole(item_of(listed, at + 2));
            if (elements > 8) throw Fault{"a material parameter row of more than eight elements makes the game clamp "
                                          "past its values"};
            state->params.push_back({(int32_t)whole(item_of(listed, at)), (uint32_t)whole(item_of(listed, at + 1)),
                                     elements, whole(item_of(listed, at + 3)) != 0});
            std::array<float, 8> entry{};
            for (size_t lane = 0; lane < 4; ++lane)
                entry[lane] = entry[lane + 4] =
                    (float)checked(PyFloat_AsDouble(item_of(listed, at + 4 + (Py_ssize_t)lane)));
            held.push_back(entry);
        }
        state->groups = per_slot ? (size_t)slots : 1u;
        state->rows = held;
        for (size_t group = 0; group < state->groups; ++group)
            state->entries.insert(state->entries.end(), held.begin(), held.end());
        state->flags.assign(state->entries.size(), 0);
        state->salt = salt;
        state->per_slot = per_slot != 0;
        state->particle_random = particle_random != 0;
        MaterialsObject* self = (MaterialsObject*)kind->tp_alloc(kind, 0);
        if (!self) return nullptr;
        self->state = state.release();
        return (PyObject*)self;
    });
}

void materials_dealloc(MaterialsObject* self) {
    delete self->state;
    Py_TYPE(self)->tp_free((PyObject*)self);
}

size_t materials_group(const MaterialsState& s, Py_ssize_t slot) {
    if (slot < 0 || (s.per_slot && (size_t)slot >= s.groups)) throw Fault{"a particle slot past the emitter's"};
    return s.per_slot ? (size_t)slot : 0u;
}

void materials_row(MaterialsState& s, size_t first, size_t row, bool spawning, uint32_t seed, uint32_t state,
                   uint32_t extra) {
    const MaterialsState::Param& param = s.params[row];
    std::array<float, 8>& entry = s.entries[first + row];
    if (param.type == 2 && spawning) {
        float value = entry[2];
        if (entry[3] > entry[2]) {
            Random random = salted(s.salt, seed, state, extra);
            value = (entry[3] - entry[2]) * real(random) + entry[2];
        }
        if (param.saturate) value = value < ZERO ? ZERO : value < ONE ? value : ONE;
        entry[1] = entry[5] = value;
    } else if (param.type == 1 && param.saturate) {
        for (uint32_t lane = 0; lane < param.elements; ++lane) {
            const float low = ONE < entry[lane] ? ONE : entry[lane];
            entry[lane] = low > ZERO ? low : ZERO;
        }
    }
}

void materials_rows(MaterialsState& s, size_t group, const std::vector<uint32_t>* rows, bool spawning, uint32_t seed,
                    uint32_t state, uint32_t base) {
    const size_t first = group * s.params.size();
    if (!rows) {
        for (size_t row = 0; row < s.params.size(); ++row)
            materials_row(s, first, row, spawning, seed, state, base + (uint32_t)row);
        return;
    }
    for (const uint32_t row : *rows) {
        if (row >= s.params.size()) throw Fault{"a material update row past the item's parameters"};
        materials_row(s, first, row, spawning, seed, state, row);
    }
}

PyObject* materials_update(MaterialsObject* self, PyObject* args) {
    Py_ssize_t slot;
    int spawning, reset = 0;
    unsigned int seed, state;
    if (!PyArg_ParseTuple(args, "npII|p", &slot, &spawning, &seed, &state, &reset)) return nullptr;
    return guarded(PyExc_IndexError, [&]() -> PyObject* {
        MaterialsState& s = *self->state;
        const size_t group = materials_group(s, slot), first = group * s.params.size();
        if (reset && spawning) {
            std::copy(s.rows.begin(), s.rows.end(), s.entries.begin() + (std::ptrdiff_t)first);
            std::fill_n(s.flags.begin() + (std::ptrdiff_t)first, s.rows.size(), uint8_t{0});
        }
        materials_rows(s, group, nullptr, spawning, seed, state, s.particle_random ? (uint32_t)slot : 0u);
        Py_RETURN_NONE;
    });
}

float materials_op(uint32_t op, float held, float result, bool& written) {
    written = true;
    switch (op) {
    case 0: return held + result;
    case 1: return held - result;
    case 2: return held * result;
    case 3:
        written = std::fabs(result) > 1.1920928955078125e-07f;
        return written ? held / result : held;
    case 4: return result;
    default: written = false; return held;
    }
}

void materials_set(const MaterialsState::Expression& e, std::array<float, 8>& entry, const std::array<float, 4>& r,
                   bool original) {
    if (e.type > 1) return;
    const size_t from = original ? 4u : 0u;
    const uint32_t low = e.type == 0 ? e.lane : e.lane == 0 ? 0u : 3u, high = e.type == 1 && e.lane == 0 ? 3u : low + 1;
    if (high > 4) throw Fault{"a material expression lane past its four values makes the game read past its result"};
    for (uint32_t lane = low; lane < high; ++lane) {
        bool written;
        const float value = materials_op(e.op, entry[from + lane], r[lane], written);
        if (written) entry[lane] = value;
    }
}

void materials_apply(MaterialsState& s, size_t group, bool first, bool clipped) {
    const size_t start = group * s.params.size();
    for (size_t at = 0; at < s.expressions.size(); ++at) {
        const MaterialsState::Expression& e = s.expressions[at];
        if (e.row < 0 || (first && e.range)) continue;
        const size_t row = start + (size_t)e.row;
        const bool current = !e.range && clipped && (s.flags[row] || s.legacy_clip);
        if (!current && e.range && s.legacy_range) continue;
        materials_set(e, s.entries[row], s.results[at], !current);
    }
}

void materials_ranges(MaterialsState& s, size_t group) {
    if (s.legacy_range) return;
    for (size_t at = 0; at < s.expressions.size(); ++at) {
        const MaterialsState::Expression& e = s.expressions[at];
        if (e.row >= 0 && e.range)
            materials_set(e, s.entries[group * s.params.size() + (size_t)e.row], s.results[at], true);
    }
}

PyObject* materials_express_setup(MaterialsObject* self, PyObject* args) {
    PyObject *rows, *listed;
    int legacy_clip, legacy_range;
    if (!PyArg_ParseTuple(args, "OOpp", &rows, &listed, &legacy_clip, &legacy_range)) return nullptr;
    return guarded(PyExc_TypeError, [&]() -> PyObject* {
        MaterialsState& s = *self->state;
        const Ref held(PySequence_Fast(rows, "expected the expressions' rows"));
        for (Py_ssize_t at = 0; at + 4 < PySequence_Fast_GET_SIZE(held.object); at += 5)
            s.expressions.push_back({(int32_t)whole(item_of(held, at)), (uint32_t)whole(item_of(held, at + 1)),
                                     (uint32_t)whole(item_of(held, at + 2)), (uint32_t)whole(item_of(held, at + 3)),
                                     whole(item_of(held, at + 4)) != 0});
        s.results.assign(s.expressions.size(), {});
        s.expressed = rows_of(listed);
        s.legacy_clip = legacy_clip != 0;
        s.legacy_range = legacy_range != 0;
        Py_RETURN_NONE;
    });
}

PyObject* materials_express(MaterialsObject* self, PyObject* args) {
    PyObject* results;
    Py_ssize_t slot;
    int first, clipped, written = -1;
    unsigned int seed, state;
    if (!PyArg_ParseTuple(args, "OnppII|p", &results, &slot, &first, &clipped, &seed, &state, &written))
        return nullptr;
    return guarded(PyExc_ValueError, [&]() -> PyObject* {
        MaterialsState& s = *self->state;
        if (results != Py_None) {
            const Ref held(PySequence_Fast(results, "expected four values per expression"));
            if ((size_t)PySequence_Fast_GET_SIZE(held.object) != 4 * s.results.size())
                throw Fault{"the expression results do not match the item's expressions"};
            for (size_t at = 0; at < 4 * s.results.size(); ++at)
                s.results[at / 4][at % 4] = (float)checked(PyFloat_AsDouble(item_of(held, (Py_ssize_t)at)));
        }
        const bool emitter = slot < 0;
        const size_t group = emitter ? 0u : materials_group(s, slot);
        materials_apply(s, group, first, clipped);
        if (emitter && s.per_slot) Py_RETURN_NONE;
        if (written < 0 ? first : written) {
            materials_rows(s, group, nullptr, true, seed, state, !emitter && s.particle_random ? (uint32_t)slot : 0u);
            materials_ranges(s, group);
        } else {
            materials_rows(s, group, &s.expressed, emitter && s.legacy_range, seed, state, 0u);
        }
        Py_RETURN_NONE;
    });
}

PyObject* materials_clip_setup(MaterialsObject* self, PyObject* args) {
    PyObject *tracks, *rows, *listed, *timing;
    float rate;
    int bound, legacy_mode;
    if (!PyArg_ParseTuple(args, "OOOOfpp", &tracks, &rows, &listed, &timing, &rate, &bound, &legacy_mode))
        return nullptr;
    return guarded(PyExc_TypeError, [&]() -> PyObject* {
        MaterialsState& s = *self->state;
        const Ref held(PySequence_Fast(rows, "expected the clip's rows and lanes"));
        const Values keys{tracks};
        for (Py_ssize_t at = 0; at + 1 < PySequence_Fast_GET_SIZE(held.object); at += 2) {
            const uint32_t lane = (uint32_t)whole(item_of(held, at + 1));
            if (lane >= 8) throw Fault{"a material clip lane past a parameter's values makes the game write past it"};
            s.clipped.push_back({(int32_t)whole(item_of(held, at)), lane});
            s.tracks.emplace_back(keys, std::to_string(s.clipped.size() - 1).c_str());
        }
        s.listed = rows_of(listed);
        s.clip = std::make_unique<Clip>(Values{timing}, bound != 0);
        s.clocks.assign(s.per_slot ? s.groups : 1u, Clock{});
        s.rate = rate;
        s.legacy_mode = legacy_mode != 0;
        Py_RETURN_NONE;
    });
}

void materials_reset(MaterialsState& s, size_t start) {
    for (const uint32_t row : s.listed)
        if (s.legacy_mode && row < s.params.size() && s.params[row].type == 2)
            s.entries[start + row][2] = s.entries[start + row][3] = ZERO;
}

PyObject* materials_clip(MaterialsObject* self, PyObject* args) {
    Py_ssize_t slot;
    int spawning, expressed;
    float ratio, delta;
    unsigned int seed, state;
    if (!PyArg_ParseTuple(args, "npffpII", &slot, &spawning, &ratio, &delta, &expressed, &seed, &state))
        return nullptr;
    return guarded(PyExc_ValueError, [&]() -> PyObject* {
        MaterialsState& s = *self->state;
        if (!s.clip) throw Fault{"the material has no clip"};
        const bool emitter = slot < 0;
        const size_t group = emitter ? 0u : materials_group(s, slot), start = group * s.params.size();
        Clock& clock = s.clocks[emitter ? 0u : group];
        if (spawning) clock = {s.clip->loop, ZERO, ZERO};
        if (spawning && emitter) materials_reset(s, start);
        for (size_t at = 0; at < s.clipped.size(); ++at) {
            const MaterialsState::Clipped& c = s.clipped[at];
            float value;
            if (c.row < 0 || !s.tracks[at].sample(clock.previous, clock.now, value)) continue;
            s.entries[start + (size_t)c.row][c.lane] = value;
            s.flags[start + (size_t)c.row] = 1;
        }
        s.clip->tick(clock, ratio, delta * s.rate);
        if (expressed) Py_RETURN_NONE;
        if (spawning && !emitter) materials_reset(s, start);
        if (spawning)
            materials_rows(s, group, nullptr, true, seed, state, !emitter && s.particle_random ? (uint32_t)slot : 0u);
        else
            materials_rows(s, group, &s.listed, false, seed, state, 0u);
        Py_RETURN_NONE;
    });
}

void materials_write(std::vector<uint8_t>& out, size_t at, const MaterialsState& s, int32_t index, const float* from,
                     uint32_t count) {
    const size_t start = at + s.table[(size_t)index][0], bytes = 4u * count;
    if (s.table[(size_t)index][0] + bytes > s.base.size())
        throw Fault{"a material parameter past the material's values makes the game write past its buffer"};
    std::memcpy(out.data() + start, from, bytes);
}

void materials_colour(std::vector<uint8_t>& out, size_t at, const MaterialsState& s, int32_t index, uint32_t colour) {
    if (index < 0) return;
    const float scale = 0.003921568859368563f;
    const float lanes[4] = {(float)(colour & 0xff) * scale, (float)(colour >> 8 & 0xff) * scale,
                            (float)(colour >> 16 & 0xff) * scale, (float)(colour >> 24) * scale};
    materials_write(out, at, s, index, lanes, std::min(s.table[(size_t)index][1], 4u));
}

void materials_single(std::vector<uint8_t>& out, size_t at, const MaterialsState& s, int32_t index, float value) {
    if (index >= 0) materials_write(out, at, s, index, &value, 1);
}

PyObject* materials_compose(MaterialsObject* self, PyObject* args) {
    PyObject *slots, *colours, *emissive;
    float intensity;
    if (!PyArg_ParseTuple(args, "OOfO", &slots, &colours, &intensity, &emissive)) return nullptr;
    return guarded(PyExc_ValueError, [&]() -> PyObject* {
        const MaterialsState& s = *self->state;
        const Ref listed(PySequence_Fast(slots, "expected a list of slots")),
            tints(PySequence_Fast(colours, "expected a list of colours"));
        unsigned int glow = 0;
        float rate = ZERO;
        const bool lit = emissive != Py_None;
        if (lit && !PyArg_ParseTuple(emissive, "If", &glow, &rate)) throw Raised{};
        const size_t size = s.base.size(), count = (size_t)PySequence_Fast_GET_SIZE(listed.object);
        std::vector<uint8_t> out(size * count);
        for (size_t at = 0; at < count; ++at) {
            const size_t start = at * size, first = materials_group(s, whole(item_of(listed, (Py_ssize_t)at))) *
                                                       s.params.size();
            std::memcpy(out.data() + start, s.base.data(), size);
            materials_colour(out, start, s, s.found[0], (uint32_t)whole(item_of(tints, (Py_ssize_t)at)));
            materials_single(out, start, s, s.found[1], intensity);
            if (lit) {
                materials_colour(out, start, s, s.found[2], glow);
                materials_single(out, start, s, s.found[3], rate);
            }
            for (size_t row = 0; row < s.params.size(); ++row) {
                const MaterialsState::Param& param = s.params[row];
                if (param.index < 0 || (size_t)param.index >= s.table.size()) continue;
                const std::array<float, 8>& entry = s.entries[first + row];
                const float summed[4] = {entry[0] + entry[1], ZERO, ZERO, ZERO};
                const uint32_t elements = s.table[(size_t)param.index][1];
                if (elements > 4) throw Fault{"a material parameter of more than four elements makes the game copy "
                                              "past the item's value"};
                materials_write(out, start, s, param.index, param.type == 2 ? summed : entry.data(), elements);
            }
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.data()), (Py_ssize_t)out.size());
    });
}

PyObject* materials_get(MaterialsObject* self, PyObject* args) {
    Py_ssize_t slot, row;
    if (!PyArg_ParseTuple(args, "nn", &slot, &row)) return nullptr;
    return guarded(PyExc_IndexError, [&]() -> PyObject* {
        const MaterialsState& s = *self->state;
        if (row < 0 || (size_t)row >= s.params.size()) throw Fault{"a material parameter row past the item's"};
        const size_t at = materials_group(s, slot) * s.params.size() + (size_t)row;
        const std::array<float, 8>& e = s.entries[at];
        return Py_BuildValue("(ffffffffi)", e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], (int)s.flags[at]);
    });
}

PyMethodDef materials_methods[] = {{"update", (PyCFunction)materials_update, METH_VARARGS, nullptr},
                                   {"compose", (PyCFunction)materials_compose, METH_VARARGS, nullptr},
                                   {"get", (PyCFunction)materials_get, METH_VARARGS, nullptr},
                                   {"express_setup", (PyCFunction)materials_express_setup, METH_VARARGS, nullptr},
                                   {"express", (PyCFunction)materials_express, METH_VARARGS, nullptr},
                                   {"clip_setup", (PyCFunction)materials_clip_setup, METH_VARARGS, nullptr},
                                   {"clip", (PyCFunction)materials_clip, METH_VARARGS, nullptr},
                                   {nullptr, nullptr, 0, nullptr}};

const uint8_t EULER_TERMS[6][4][2][4] = {
    {{{1, 4, 2, 1}, {0, 5, 3, 0}}, {{0, 4, 3, 0}, {0, 5, 2, 1}},
     {{0, 4, 3, 1}, {1, 5, 2, 0}}, {{0, 4, 2, 0}, {0, 5, 3, 1}}},
    {{{0, 0, 5, 3}, {1, 1, 4, 2}}, {{1, 0, 4, 3}, {0, 1, 5, 2}},
     {{0, 0, 5, 2}, {0, 1, 4, 3}}, {{0, 0, 4, 2}, {0, 1, 5, 3}}},
    {{{0, 3, 0, 5}, {0, 2, 1, 4}}, {{1, 3, 0, 4}, {0, 2, 1, 5}},
     {{1, 2, 0, 5}, {0, 3, 1, 4}}, {{0, 2, 0, 4}, {0, 3, 1, 5}}},
    {{{0, 0, 3, 5}, {0, 1, 2, 4}}, {{1, 0, 3, 4}, {0, 1, 2, 5}},
     {{0, 0, 2, 5}, {0, 1, 3, 4}}, {{1, 0, 2, 4}, {0, 1, 3, 5}}},
    {{{1, 4, 1, 2}, {0, 5, 0, 3}}, {{0, 4, 0, 3}, {0, 5, 1, 2}},
     {{0, 4, 1, 3}, {0, 5, 0, 2}}, {{1, 4, 0, 2}, {0, 5, 1, 3}}},
    {{{0, 2, 4, 1}, {0, 3, 5, 0}}, {{0, 2, 5, 1}, {0, 3, 4, 0}},
     {{1, 2, 5, 0}, {0, 3, 4, 1}}, {{1, 2, 4, 0}, {0, 3, 5, 1}}}};

Quat euler_quaternion(const Vec& angles, int64_t order) {
    if (order < 0 || order > 5) return {ZERO, ZERO, ZERO, ONE};
    std::array<float, 6> v{};
    for (size_t axis = 0; axis < 3; ++axis) {
        v[axis * 2] = sine_of(HALF * angles[axis]);
        v[axis * 2 + 1] = cosine_of(HALF * angles[axis]);
    }
    Quat out{};
    for (size_t lane = 0; lane < 4; ++lane) {
        std::array<float, 2> terms{};
        for (size_t at = 0; at < 2; ++at) {
            const uint8_t* t = EULER_TERMS[(size_t)order][lane][at];
            const float value = (v[t[2]] * v[t[3]]) * v[t[1]];
            terms[at] = t[0] ? -value : value;
        }
        out[lane] = terms[0] + terms[1];
    }
    return out;
}

Row row_of(const Mat& m, int row) { return {m[(size_t)row * 4], m[(size_t)row * 4 + 1], m[(size_t)row * 4 + 2], ZERO}; }

Row scaled_row(const Row& r, float k) { return {r[0] * k, r[1] * k, r[2] * k, r[3]}; }

std::array<Row, 3> mesh_rows(const Record& r, const Quat& start, const Mat& m, float sx, float sy, float sz,
                             uint32_t word, uint32_t options) {
    const bool mirror = options & 2, billboard = (word & 0x6000000) == 0x2000000;
    const std::array<Row, 3> q = quaternion_rows(start);
    std::array<Row, 3> turn = q;
    if (!billboard)
        for (int row = 0; row < 3; ++row)
            for (int lane = 0; lane < 3; ++lane)
                turn[(size_t)row][(size_t)lane] =
                    (q[0][(size_t)lane] * m[(size_t)row * 4] + q[1][(size_t)lane] * m[(size_t)row * 4 + 1]) +
                    (ZERO + q[2][(size_t)lane] * m[(size_t)row * 4 + 2]);
    Row a = row_of(r.transform, 0);
    if (mirror) a = {-a[0], -a[1], -a[2], ZERO};
    const Row b = row_of(r.transform, 1), c = row_of(r.transform, 2);
    const uint32_t ignored = word & 0x60;
    if (ignored == 0x40 || (!ignored && !(word & 2 && options & 32)))
        for (Row& row : turn) {
            const Row was = row;
            for (int lane = 0; lane < 3; ++lane)
                row[lane] = (a[lane] * was[0] + b[lane] * was[1]) + c[lane] * was[2];
        }
    if (ignored == 0x40)
        for (Row& row : turn) {
            const float size = std::sqrt(row[2] * row[2] + (row[0] * row[0] + row[1] * row[1]));
            row = scaled_row(row, size < 0x1p-23f ? ONE : ONE / size);
        }
    if (ignored == 0x20) {
        const Mat placed = r.coordinated();
        for (int row = 0; row < 3; ++row) {
            const float* p = &placed[(size_t)row * 4];
            const float size = std::sqrt(p[3] * p[3] + (p[2] * p[2] + (p[0] * p[0] + p[1] * p[1])));
            turn[(size_t)row] = scaled_row(turn[(size_t)row], size);
        }
    }
    if (!billboard) {
        turn[0] = scaled_row(turn[0], sx);
        turn[1] = scaled_row(turn[1], sy);
        turn[2] = scaled_row(turn[2], sz);
    }
    return turn;
}

uint32_t mesh_tone(const Record& r, float life, uint32_t options, uint32_t tint) {
    const float alpha = life * ((float)r.vanish / WHITE) * (float)r.color[3] * r.alphaRate;
    const uint32_t own = options & 8 ? 0xffffffu
                                     : r.color[0] | (uint32_t)r.color[1] << 8 | (uint32_t)r.color[2] << 16;
    const uint32_t tone =
        own | (options & 16 ? 0xff000000u : (uint32_t)_mm_cvttss_si32(_mm_set_ss(alpha)) << 24);
    return ((tone & 0xff) * (tint & 0xff) * 0x8081u >> 23) |
           ((tone >> 8 & 0xff) * (tint >> 8 & 0xff) * 0x8081u >> 15 & 0xff00u) |
           ((tone >> 16 & 0xff) * (tint >> 16 & 0xff) * 0x8081u >> 7 & 0xff0000u) |
           ((tone >> 24) * (tint >> 24) * 0x10102u & 0xff000000u);
}

std::array<uint32_t, 20> mesh_timed(PartsState* timed, size_t slot, uint32_t word, uint32_t options, const Mat& m,
                                    float sx, float sy, float sz) {
    const float time = timed->time[(size_t)slot], part = timed->part[(size_t)slot];
    std::array<uint32_t, 20> row{raw(time), raw(part), raw(time), raw(part)};
    row[17] = timed->rank[(size_t)slot];
    row[19] = word & 0x400 || options & 64 ? timed->instance[(size_t)slot] : 0u;
    const uint32_t number = timed->typed ? 0u : part_number(part);
    if (word & 0x400 && number < timed->table.size()) {
        const uint32_t index = (number ? timed->table[number - 1] : 0u) + timed->rank[(size_t)slot];
        if (index < timed->instance.size()) timed->instance[index] = (uint32_t)slot;
    }
    const float sizes[3] = {sx, sy, sz};
    for (int line = 0; line < 3 && (!(word & 0x400) || word & 0x2000000); ++line)
        for (int lane = 0; lane < 3; ++lane)
            row[4 + (size_t)line * 4 + (size_t)lane] =
                raw(sizes[line] * m[(size_t)line * 4 + (size_t)lane]);
    return row;
}

PyObject* motion_meshes(Motion* self, PyObject* args) {
    PyObject *slots, *lives, *parts, *lighting;
    unsigned int word, options, tint;
    if (!PyArg_ParseTuple(args, "OOOIIIO", &slots, &lives, &parts, &word, &options, &tint, &lighting)) return nullptr;
    return guarded(self->error, [&]() -> PyObject* {
        const Engine& engine = *self->engine;
        const Mesh* mesh = dynamic_cast<const Mesh*>(engine.type);
        if (!mesh) throw Fault{"a mesh draw needs the mesh model"};
        const Ref fast(PySequence_Fast(slots, "expected a list of slots")),
            alphas(PySequence_Fast(lives, "expected a list of alphas"));
        if (PySequence_Fast_GET_SIZE(alphas.object) != PySequence_Fast_GET_SIZE(fast.object))
            throw Fault{"the alphas do not cover the slots"};
        const bool rowed = parts != Py_None, mirror = options & 2;
        if (rowed && !PyObject_TypeCheck(parts, &parts_type)) throw Fault{"the mesh rows take a fastparticles.Parts"};
        PartsState* timed = rowed ? ((PartsObject*)parts)->state : nullptr;
        if (timed && timed->part.size() < engine.records.size()) throw Fault{"the mesh rows do not cover the slots"};
        unsigned int mark = 0, gray = 0, tail = 0, head = 0;
        std::array<float, 3> ratios{};
        std::array<float, 4> offset{};
        const bool lit = lighting != Py_None;
        if (lit && !PyArg_ParseTuple(lighting, "IfffIIIffff", &mark, &ratios[0], &ratios[1], &ratios[2], &gray, &tail,
                                     &head, &offset[0], &offset[1], &offset[2], &offset[3]))
            throw Raised{};
        std::vector<uint32_t> out, rows, lights;
        std::vector<uint8_t> starts;
        for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(fast.object); ++at) {
            const int64_t slot = whole(PySequence_Fast_GET_ITEM(fast.object, at));
            if (!slot_of(self, (Py_ssize_t)slot)) throw Raised{};
            const Record& r = engine.records[(size_t)slot];
            const auto& state = mesh->states[(size_t)slot];
            if (!r.alive || (word & 2 && !(state.flags & 2))) continue;
            Vec angles = r.rotation;
            if (r.useRotationOffset)
                angles = {angles[0] + r.rotationOffset[0], angles[1] + r.rotationOffset[1],
                          angles[2] + r.rotationOffset[2]};
            angles = composed(engine, angles, (size_t)slot);
            if (mirror) angles = {angles[0], -angles[1], -angles[2]};
            const Mat m = rotation_matrix(angles, r.rotationOrder);
            float sx = r.sizeScalar * r.size[0], sy = r.sizeScalar * r.size[1], sz = r.sizeScalar * r.size[2];
            if (r.useSizeMultiplier) {
                sx = sx * r.sizeMultiplier[0];
                sy = sy * r.sizeMultiplier[1];
                sz = sz * r.sizeMultiplier[2];
            }
            const std::array<Row, 3> turn = mesh_rows(r, state.turn, m, sx, sy, sz, word, options);
            const float life = options & 1 ? ONE : (float)whole(PySequence_Fast_GET_ITEM(alphas.object, at)) / WHITE;
            const uint32_t color = mesh_tone(r, life, options, tint);
            const Vec world = r.world(), at_world = options & 4 || r.phase == 2 ? world : r.prevGlobal;
            std::array<uint32_t, 24> instance{};
            for (int lane = 0; lane < 3; ++lane) {
                instance[(size_t)lane] = raw(world[(size_t)lane]);
                instance[4 + (size_t)lane] = raw(at_world[(size_t)lane]);
                for (int row = 0; row < 3; ++row)
                    instance[8 + (size_t)row * 4 + (size_t)lane] = raw(turn[(size_t)row][(size_t)lane]);
            }
            instance[20] = color;
            instance[21] = options & 64 ? (uint32_t)slot : 0u;
            out.push_back((uint32_t)slot);
            out.insert(out.end(), instance.begin(), instance.end());
            starts.push_back((uint8_t)(state.flags >> 2 & 1));
            if (lit) {
                const Vec moved = r.lit(offset);
                const Quat q = euler_quaternion(angles, r.rotationOrder);
                std::array<uint32_t, 20> light{};
                for (int lane = 0; lane < 3; ++lane)
                    light[(size_t)lane] = raw(world[(size_t)lane] + moved[(size_t)lane]);
                light[3] = 1u | (head & 0xff) << 8 | (gray & 0xff) << 16 | (mark & 0xff) << 24;
                for (int lane = 0; lane < 4; ++lane) light[8 + (size_t)lane] = raw(q[(size_t)lane]);
                light[15] = r.normal;
                for (int at = 0; at < 3; ++at) light[16 + (size_t)at] = raw(ratios[(size_t)at]);
                light[19] = tail;
                lights.insert(lights.end(), light.begin(), light.end());
            }
            if (!rowed) continue;
            const std::array<uint32_t, 20> row = mesh_timed(timed, (size_t)slot, word, options, m, sx, sy, sz);
            rows.insert(rows.end(), row.begin(), row.end());
        }
        for (size_t at = 0; rowed && word & 0x400 && at < starts.size(); ++at)
            rows[at * 20 + 19] = timed->instance[out[at * 25]];
        const Ref instances(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.data()),
                                                      (Py_ssize_t)(out.size() * sizeof(uint32_t)))),
            records(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(rows.data()),
                                              (Py_ssize_t)(rows.size() * sizeof(uint32_t)))),
            started(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(starts.data()), (Py_ssize_t)starts.size())),
            lighted(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(lights.data()),
                                              (Py_ssize_t)(lights.size() * sizeof(uint32_t))));
        return PyTuple_Pack(4, instances.object, records.object, started.object, lighted.object);
    });
}

enum class Writer {
    billboard, uv, shader, rgb, water, timer, alpha, facing, stretch, texture, polygon, ribbon, strain, fluid, flow,
    bolt, billboard2d
};

struct Column {
    Writer writer;
    size_t offset;
    const Step* step;
    std::vector<int64_t> ints;
    std::vector<float> reals;
};

struct Taken {
    uint8_t* base;
    size_t count, cursor, slot;
    uint8_t* take(size_t size) {
        uint8_t* out = base + count * cursor + size * slot;
        cursor += size;
        return out;
    }
    template <typename T> void put(T value) { std::memcpy(take(sizeof(T)), &value, sizeof(T)); }
};

template <typename T> void put_at(uint8_t* at, T value) { std::memcpy(at, &value, sizeof(T)); }

uint64_t quartet(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return (uint64_t)a | (uint64_t)b << 16 | (uint64_t)c << 32 | (uint64_t)d << 48;
}

template <typename T> const T& step_of(const Column& column) {
    const T* step = dynamic_cast<const T*>(column.step);
    if (!step) throw Fault{"a vertex column names a step of another kind"};
    return *step;
}

uint64_t halved(const Vec& mean, const Mat& final) {
    uint64_t out = 0;
    for (size_t k = 0; k < 3; ++k) out |= (uint64_t)half_of(mean[k] - final[12 + k]) << (16 * k);
    return out;
}

void written_uv(const Column& c, size_t slot, const std::array<uint32_t, 11>& uv, Taken& t) {
    const uint32_t word0 = uv[9], word1 = uv[10];
    const int64_t form = c.ints[0];
    const uint32_t f8 = (uint32_t)c.ints[1], flag = (uint32_t)c.ints[2];
    if (form == 0) {
        t.put((word0 >> 25 & 6 | word1 >> 8 & 1) << 16 | (word1 >> 19 & 0xfff));
        return;
    }
    float ox = ZERO, oy = ZERO;
    if (f8 >> 30 & 1) {
        const auto& state = step_of<Scroll>(c).states[slot];
        ox = state[4];
        oy = state[5];
    }
    const bool turned = word1 >> 8 & 1;
    uint32_t a = half_of(ox + ZERO), b = half_of(oy + ZERO), e = half_of(ox + ONE), d = half_of(oy + ONE);
    if (turned && !flag) {
        a = half_of(ZERO - oy), b = half_of(ox + ZERO), e = half_of(ONE - oy), d = half_of(ox + ONE);
    } else if (turned) {
        a = half_of(oy + ZERO), b = half_of(ZERO - ox), e = half_of(oy + ONE), d = half_of(ONE - ox);
    }
    if (!(f8 & 1)) std::swap(b, d);
    t.put((word0 >> 8 & 0xc0000) | (turned ? flag << 17 : 0) | (word1 & 0x100) << 8 |
          (form == 2 ? half_of(bits(uv[8])) : 0));
    t.put(quartet(a, b, e, d));
    t.put(quartet(half_of(bits(uv[0])), half_of(bits(uv[1])), half_of(bits(uv[2])), half_of(bits(uv[3]))));
    if (form == 2)
        t.put(quartet(half_of(bits(uv[4])), half_of(bits(uv[5])), half_of(bits(uv[6])), half_of(bits(uv[7]))));
}

void written_strain(const Engine& engine, const Column& c, size_t slot, Taken& t) {
    const RibbonSlot s = ribbon_slot(c.step, slot, ZERO);
    t.put((s.attribute & 1) * 0x10u + ((uint32_t)c.ints[0] >> 13 & 1) + 0x100u);
    if (s.split) {
        t.put((uint32_t)(2 * s.points.size()));
        for (const std::vector<RibbonPoint>* chain : {&s.points, &s.second})
            t.put(chain->empty() ? uint64_t{0} : halved(s.centre(*chain), engine.context.final));
        return;
    }
    if (s.points.empty()) throw Fault{"a strain ribbon without points makes the game read before its vertices"};
    if (c.ints[1]) {
        t.put(0u);
        t.put(uint64_t{0});
    }
    t.put(halved(s.centre(s.points), engine.context.final));
}

void written_bolt(const Engine& engine, const Column& c, const Record& r, size_t slot, Taken& t) {
    const Expensive& e = step_of<Expensive>(c);
    const Expensive::Slot& s = e.slots[slot];
    const float least = engine.constants.epsilon;
    const bool rising = e.appear && (r.phase == 2 || r.phase == 3), fading = e.vanish && r.phase == 8;
    const auto [scale, offset] = e.uv_of(s);
    Vec mean{};
    for (size_t k = 0; k < 3; ++k) mean[k] = (s.start[k] + s.end[k]) * HALF;
    t.put(((uint32_t)c.ints[0] >> 13 & 1) | (uint32_t)e.front << 4 | (uint32_t)(rising || fading) << 9);
    t.put(halved(mean, engine.context.final));
    t.put(rising ? (s.fade <= least ? -least : -s.fade) : fading ? (least > s.fade ? least : s.fade) : ZERO);
    t.put(s.alpha);
    t.put(std::fabs(scale) < least ? ZERO : ONE / scale);
    t.put(-offset);
}

void written_texture(const Column& c, size_t slot, Taken& t) {
    const TextureUnit& unit = step_of<TextureUnit>(c);
    const auto& blocks = unit.states[slot];
    const size_t layers = c.ints[1] ? 2 : 3;
    const bool natural = c.ints[0] & 1;
    for (size_t at = 0; at < layers; ++at) {
        const TextureUnit::Block& b = blocks[at];
        const auto corner = [&](size_t k) {
            return half_of(bits(b[6 + 2 * k])) | half_of(bits(b[7 + 2 * k])) << 16;
        };
        t.put(natural ? std::array<uint32_t, 4>{corner(0), corner(1), corner(2), corner(3)}
                      : std::array<uint32_t, 4>{corner(2), corner(3), corner(0), corner(1)});
    }
    if (unit.legacy) return;
    for (size_t at = 0; at < layers; ++at) t.put((uint64_t)blocks[at][2] | (uint64_t)blocks[at][3] << 32);
    if (!unit.blending) return;
    uint32_t ratios = 0;
    for (size_t at = 0; at < layers; ++at) {
        const TextureUnit::Block& b = blocks[at];
        t.put((uint64_t)b[4] | (uint64_t)b[5] << 32);
        const float lasting = bits(b[31]), ratio = ZERO < lasting ? bits(b[32]) / lasting : ONE;
        const float scaled = ratio < ONE ? WHITE * ratio : WHITE;
        ratios |= ((uint32_t)(int32_t)(ratio < ZERO ? ZERO : scaled) & 0xff) << (8 * at);
    }
    t.put(ratios);
}

void written(const Engine& engine, const Column& c, const Record& r, size_t slot, const std::array<uint32_t, 11>& uv,
             uint32_t alpha, Taken& t) {
    const uint32_t word0 = uv[9], word1 = uv[10];
    switch (c.writer) {
    case Writer::billboard: {
        const uint32_t f8 = (uint32_t)c.ints[0], fc = (uint32_t)c.ints[1];
        const uint32_t cut = f8 >> 25 & 1 ? (fc >> 8 & 1 ? ~f8 >> 9 & 0x20 : 0) | (word1 >> 5 & 8) | (word0 >> 25 & 6)
                                          : 0;
        const uint32_t turn = raw(r.rotation[0]) ^ (fc >> 8 & 1 ? 0x80000000u : 0);
        t.put((uint64_t)half_of(bits(turn)) << 32 | (cut | (f8 >> 13 & 1)));
        break;
    }
    case Writer::uv: written_uv(c, slot, uv, t); break;
    case Writer::shader: {
        const int64_t lighting = c.ints[0], sampling = c.ints[1], kind = c.ints[3];
        const auto shift = [](int64_t mode, int64_t low, int64_t high) {
            return mode >= low && mode <= high ? mode - low + 1 : 0;
        };
        const uint64_t lit = lighting == 0 || lighting == 5 ? 0
                             : kind == 2 || kind == 12 || kind == 33 ? 1
                                                                      : 1ull << shift(lighting, 2, 4);
        const uint64_t sampled = !sampling ? 0 : kind == 12 || kind == 33 ? 1 : 1ull << shift(sampling, 2, 6);
        t.put((c.ints[2] ? (uint64_t)r.normal : 0) | lit << 32 | sampled << 48);
        break;
    }
    case Writer::rgb: {
        const auto& v = step_of<Rgb>(c).states[slot].values;
        uint8_t* entry = t.take(12);
        for (const auto& [at, lane] : {std::pair{0, 1}, {2, 0}, {4, 2}, {8, 3}, {10, 4}})
            put_at(entry + at, (uint16_t)half_of(v[(size_t)lane]));
        break;
    }
    case Writer::water: {
        const auto& v = step_of<Water>(c).states[slot].values;
        const auto bare = [](float value) { return half_of(value, false) & 0x7fff; };
        put_at(t.take(12), ((bare(v[0]) >> 4 & 0x7fe) + 1) | ((bare(v[1]) << 7 & 0x3ff000) + 0x800) |
                               (((bare(v[2]) & 0xffc0) << 17) + 0x400000));
        break;
    }
    case Writer::timer: t.put(raw(step_of<Timer>(c).times[slot])); break;
    case Writer::billboard2d: {
        const float turn = r.rotation[0] + r.rotation[1];
        t.put((uint64_t)half_of(r.useRotationOffset ? turn + r.rotationOffset[0] : turn) << 32);
        break;
    }
    case Writer::alpha: {
        const float mode = (float)c.ints[0], scale = c.ints[0] == 3 ? 31.875f : 255.5f;
        const float curve = c.ints[0] == 3 ? (float)alpha / WHITE * WHITE : (c.reals[2] / 3.0f) * 127.0f + 127.5f;
        const auto byte = [](float value) { return (uint32_t)_mm_cvttss_si32(_mm_set_ss(value)) & 0xff; };
        t.put(byte(scale * c.reals[0]) | byte(scale * c.reals[1]) << 8 | byte(curve) << 16 |
              (uint32_t)_mm_cvttss_si32(_mm_set_ss(mode)) << 24);
        break;
    }
    case Writer::facing:
        t.put((uint32_t)(uint8_t)r.facing[0] | (uint32_t)(uint8_t)r.facing[1] << 8 |
              (uint32_t)(uint8_t)r.facing[2] << 16 | (uint32_t)r.look << 24);
        break;
    case Writer::stretch: t.put(uint64_t{0}); break;
    case Writer::flow: t.put(half_of(r.flowStrength) | half_of(r.flowPhase) << 16); break;
    case Writer::fluid:
        t.put(word1 >> 8 & 1);
        t.put(quartet(half_of(c.reals[0]), half_of(c.reals[1]), half_of(c.reals[2]), half_of(c.reals[3])));
        t.put(quartet(half_of(c.reals[4]), half_of(c.reals[5]), half_of(c.reals[6]), half_of(c.reals[7])));
        break;
    case Writer::polygon: {
        const uint32_t f8 = (uint32_t)c.ints[0], fc = (uint32_t)c.ints[1];
        const uint32_t cut = f8 >> 25 & 1 ? (fc >> 8 & 1 ? ~f8 >> 9 & 0x20 : 0) | (word1 >> 5 & 8) | (word0 >> 25 & 6) |
                                                (uint32_t)c.ints[2] << 6
                                          : 0;
        const Polygon& shape = step_of<Polygon>(c);
        t.put(cut | (f8 >> 13 & 1));
        t.put(half_of(fc >> 8 & 1 ? -c.reals[0] : c.reals[0]) | half_of(c.reals[1]) << 16);
        t.put(r.look ? euler_quaternion(r.rotation, r.rotationOrder) : shape.placed(engine, r, slot, fc >> 8 & 1));
        t.put(shape.states[slot].scale);
        break;
    }
    case Writer::ribbon: {
        const RibbonSlot s = ribbon_slot(c.step, slot, ZERO);
        if (!s.drawn) throw Fault{"a ribbon's vertex column is written for a ribbon its type does not draw"};
        const uint64_t centre = halved(s.centre(s.points), engine.context.final);
        const uint32_t f8 = (uint32_t)c.ints[0], form = (uint32_t)c.ints[3];
        uint8_t* entry = t.take(form & 1 ? 16 : 12);
        put_at(entry, (c.ints[1] ? (s.attribute & 1) << 4 : 0u) | (f8 >> 13 & 1) | (uint32_t)c.ints[2] << 7);
        put_at(entry + 4, centre);
        if (form & 1) put_at(entry + 12, s.inverse);
        if (form & 2) t.put(r.world());
        break;
    }
    case Writer::strain: written_strain(engine, c, slot, t); break;
    case Writer::bolt: written_bolt(engine, c, r, slot, t); break;
    case Writer::texture: written_texture(c, slot, t); break;
    }
}

PyObject* motion_vertices(Motion* self, PyObject* args) {
    PyObject *slots, *alphas, *columns;
    Py_ssize_t stride;
    Py_buffer uv{};
    int every = 0;
    if (!PyArg_ParseTuple(args, "OOOny*p", &slots, &alphas, &columns, &stride, &uv, &every)) return nullptr;
    PyObject* out = guarded(self->error, [&]() -> PyObject* {
        static const char* NAMES[] = {"billboard", "uv", "shader", "rgb", "water", "timer", "alpha", "facing",
                                      "stretch", "texture", "polygon", "ribbon", "strain", "fluid", "flow",
                                      "bolt", "billboard2d"};
        const Engine& engine = *self->engine;
        const Ref fast(PySequence_Fast(slots, "expected a list of slots")),
            listed(PySequence_Fast(columns, "expected a list of columns")),
            faded(PySequence_Fast(alphas, "expected a list of alphas"));
        const size_t count = engine.records.size(), drawn = (size_t)PySequence_Fast_GET_SIZE(fast.object);
        if ((size_t)PySequence_Fast_GET_SIZE(faded.object) != drawn) throw Fault{"the alphas do not cover the slots"};
        if (uv.len && (size_t)uv.len != drawn * 44) throw Fault{"the UV words do not cover the drawn slots"};
        std::vector<Column> parsed;
        for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(listed.object); ++at) {
            const char* name;
            Py_ssize_t offset, step;
            PyObject *ints, *reals;
            if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(listed.object, at), "snnOO", &name, &offset, &step, &ints,
                                  &reals))
                throw Raised{};
            const auto found = std::find_if(std::begin(NAMES), std::end(NAMES),
                                            [&](const char* known) { return std::strcmp(known, name) == 0; });
            if (found == std::end(NAMES)) throw Fault{"a vertex column names an unknown writer"};
            Column column{(Writer)(found - std::begin(NAMES)), (size_t)offset,
                          step >= 0 && (size_t)step < engine.steps.size() ? engine.steps[(size_t)step].get() : nullptr,
                          {}, {}};
            const Ref whole_list(PySequence_Fast(ints, "expected integers")), real_list(PySequence_Fast(reals,
                                                                                                    "expected reals"));
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(whole_list.object); ++i)
                column.ints.push_back(whole(PySequence_Fast_GET_ITEM(whole_list.object, i)));
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(real_list.object); ++i) {
                const double value = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(real_list.object, i));
                if (value == -1.0 && PyErr_Occurred()) throw Raised{};
                column.reals.push_back((float)value);
            }
            parsed.push_back(std::move(column));
        }
        std::vector<uint8_t> bytes(count * (size_t)stride);
        bool any = false;
        const Grouped* grouped = dynamic_cast<const Grouped*>(engine.type);
        for (size_t at = 0; at < drawn; ++at) {
            const int64_t slot = whole(PySequence_Fast_GET_ITEM(fast.object, at));
            if (!slot_of(self, (Py_ssize_t)slot)) throw Raised{};
            const Record& r = engine.records[(size_t)slot];
            if (!r.color[3] && !every) continue;
            any = true;
            std::array<uint32_t, 11> words{};
            if (uv.len) std::memcpy(words.data(), static_cast<const uint8_t*>(uv.buf) + 44 * at, 44);
            for (const Column& column : parsed) {
                Taken taken{bytes.data(), count, column.offset, grouped ? grouped->index((size_t)slot) : (size_t)slot};
                written(engine, column, r, (size_t)slot, words,
                        (uint32_t)whole(PySequence_Fast_GET_ITEM(faded.object, (Py_ssize_t)at)), taken);
            }
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(bytes.data()),
                                         any ? (Py_ssize_t)bytes.size() : 0);
    });
    PyBuffer_Release(&uv);
    return out;
}

PyObject* motion_locus(Motion* self, PyObject* args) {
    Py_ssize_t index, count;
    unsigned int seed, state;
    if (!PyArg_ParseTuple(args, "nnII", &index, &count, &seed, &state)) return nullptr;
    Engine& engine = *self->engine;
    const Step* step = index >= 0 && (size_t)index < engine.steps.size() ? engine.steps[(size_t)index].get() : nullptr;
    const auto* shape = dynamic_cast<const Shape*>(step);
    const auto* flat = dynamic_cast<const Shape2D*>(step);
    if (!shape && !flat) {
        PyErr_SetString(PyExc_TypeError, "the locus step is not a shape");
        return nullptr;
    }
    if (!(shape ? shape->present : flat->present)) Py_RETURN_NONE;
    const auto traced = [&](auto copy) -> PyObject* {
        copy.seek = 0;
        std::vector<float> out;
        for (Py_ssize_t serial = 0; serial < count; ++serial) {
            Random random = salted(copy.salt, seed, state, (uint32_t)serial);
            const auto at = copy.made(engine, random, engine.context);
            out.insert(out.end(), at.begin(), at.end());
            if (at.size() == 2) out.push_back(ZERO);
        }
        return packed(out);
    };
    return guarded(self->error, [&]() -> PyObject* { return shape ? traced(*shape) : traced(*flat); });
}

struct SolidObject {
    PyObject_HEAD
    std::shared_ptr<const Solid> solid;
};

PyTypeObject solid_type = {PyVarObject_HEAD_INIT(nullptr, 0)};

PyObject* solid_new(PyTypeObject* kind, PyObject* args, PyObject*) {
    Py_buffer view;
    if (!PyArg_ParseTuple(args, "y*", &view)) return nullptr;
    if (view.len % (Py_ssize_t)(3 * sizeof(Vec))) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "a solid takes whole triangles of three float32 corners");
        return nullptr;
    }
    std::vector<Vec> points((size_t)view.len / sizeof(Vec));
    std::memcpy(points.data(), view.buf, (size_t)view.len);
    PyBuffer_Release(&view);
    SolidObject* self = (SolidObject*)kind->tp_alloc(kind, 0);
    if (!self) return nullptr;
    new (&self->solid) std::shared_ptr<const Solid>(std::make_shared<const Solid>(std::move(points)));
    return (PyObject*)self;
}

void solid_dealloc(SolidObject* self) {
    using Held = std::shared_ptr<const Solid>;
    self->solid.~Held();
    Py_TYPE(self)->tp_free((PyObject*)self);
}

PyObject* solid_corners(SolidObject* self, PyObject*) {
    const std::vector<Vec>& corners = self->solid->corners;
    return PyBytes_FromStringAndSize((const char*)corners.data(), (Py_ssize_t)(corners.size() * sizeof(Vec)));
}

PyMethodDef solid_methods[] = {
    {"corners", (PyCFunction)solid_corners, METH_NOARGS, "corners() -> bytes: the triangles' corners, as given"},
    {nullptr, nullptr, 0, nullptr},
};

bool worlded(World& world, PyObject* height, PyObject* solid) {
    if (solid != Py_None && !PyObject_TypeCheck(solid, &solid_type)) {
        PyErr_SetString(PyExc_TypeError, "the world's solid is not a fastparticles.Solid");
        return false;
    }
    world.ground = height != Py_None;
    world.height = world.ground ? (float)PyFloat_AsDouble(height) : ZERO;
    world.solid = solid == Py_None ? nullptr : ((SolidObject*)solid)->solid;
    return !PyErr_Occurred();
}

PyObject* motion_ground(Motion* self, PyObject* args) {
    PyObject *height, *solid = Py_None;
    if (!PyArg_ParseTuple(args, "O|O", &height, &solid) || !worlded(self->engine->world, height, solid))
        return nullptr;
    Py_RETURN_NONE;
}

PyObject* motion_length(Motion* self, PyObject* args) {
    Py_ssize_t index;
    if (!PyArg_ParseTuple(args, "n", &index)) return nullptr;
    const Engine& engine = *self->engine;
    const Path* path = index >= 0 && (size_t)index < engine.steps.size()
                           ? dynamic_cast<const Path*>(engine.steps[(size_t)index].get())
                           : nullptr;
    if (!path) {
        PyErr_SetString(PyExc_TypeError, "the length step is not a path");
        return nullptr;
    }
    return PyFloat_FromDouble(path->length);
}

PyObject* motion_hits(Motion* self, PyObject* args) {
    Py_ssize_t index;
    if (!PyArg_ParseTuple(args, "n", &index)) return nullptr;
    const Engine& engine = *self->engine;
    const Collider* collider = index >= 0 && (size_t)index < engine.steps.size()
                                   ? dynamic_cast<const Collider*>(engine.steps[(size_t)index].get())
                                   : nullptr;
    if (!collider) {
        PyErr_SetString(PyExc_TypeError, "the hits step is not a collider");
        return nullptr;
    }
    PyObject* out = PyTuple_New((Py_ssize_t)collider->hits.size());
    for (size_t at = 0; out && at < collider->hits.size(); ++at) {
        PyObject* matrix = floats_of(collider->hits[at]);
        if (!matrix) Py_CLEAR(out);
        else PyTuple_SET_ITEM(out, (Py_ssize_t)at, matrix);
    }
    return out;
}

PyMethodDef motion_methods[] = {
    {"update", (PyCFunction)motion_update, METH_VARARGS, nullptr},
    {"run", (PyCFunction)motion_run, METH_VARARGS, nullptr},
    {"end", (PyCFunction)motion_end, METH_VARARGS, nullptr},
    {"prime", (PyCFunction)motion_prime, METH_VARARGS, nullptr},
    {"project", (PyCFunction)motion_project, METH_VARARGS, nullptr},
    {"begin", (PyCFunction)motion_begin, METH_VARARGS, nullptr},
    {"action", (PyCFunction)motion_action, METH_VARARGS, nullptr},
    {"compose", (PyCFunction)motion_compose, METH_VARARGS, nullptr},
    {"speed", (PyCFunction)motion_speed, METH_VARARGS, nullptr},
    {"group", (PyCFunction)motion_group, METH_VARARGS, nullptr},
    {"rest", (PyCFunction)motion_rest, METH_VARARGS, nullptr},
    {"final", (PyCFunction)motion_final, METH_NOARGS, nullptr},
    {"record", (PyCFunction)motion_record, METH_VARARGS, nullptr},
    {"released", (PyCFunction)motion_released, METH_VARARGS, nullptr},
    {"restart", (PyCFunction)motion_restart, METH_VARARGS, nullptr},
    {"ribbon", (PyCFunction)motion_ribbon, METH_VARARGS, nullptr},
    {"held", (PyCFunction)motion_held, METH_VARARGS, nullptr},
    {"instance", (PyCFunction)motion_instance, METH_VARARGS, nullptr},
    {"fluid", (PyCFunction)motion_fluid, METH_VARARGS, nullptr},
    {"fluid_rows", (PyCFunction)motion_fluid_rows, METH_VARARGS, nullptr},
    {"fluid_dispatch", (PyCFunction)motion_fluid_dispatch, METH_VARARGS, nullptr},
    {"world", (PyCFunction)motion_world, METH_VARARGS, nullptr},
    {"billboards", (PyCFunction)motion_billboards, METH_VARARGS, nullptr},
    {"billboards2d", (PyCFunction)motion_billboards2d, METH_VARARGS, nullptr},
    {"ribbons", (PyCFunction)motion_ribbons, METH_VARARGS, nullptr},
    {"trails", (PyCFunction)motion_trails, METH_VARARGS, nullptr},
    {"meshes", (PyCFunction)motion_meshes, METH_VARARGS, nullptr},
    {"vertices", (PyCFunction)motion_vertices, METH_VARARGS, nullptr},
    {"locus", (PyCFunction)motion_locus, METH_VARARGS, nullptr},
    {"length", (PyCFunction)motion_length, METH_VARARGS, nullptr},
    {"hits", (PyCFunction)motion_hits, METH_VARARGS, nullptr},
    {"ground", (PyCFunction)motion_ground, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

PyTypeObject motion_type = {PyVarObject_HEAD_INIT(nullptr, 0)};

bool crt_loaded() {
    HMODULE crt = LoadLibraryW(L"ucrtbase.dll");
    if (!crt) return false;
    sine_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "sinf")));
    cosine_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "cosf")));
    log_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "logf")));
    arc_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "acosf")));
    power_of = reinterpret_cast<Binary>(reinterpret_cast<void*>(GetProcAddress(crt, "powf")));
    sinh_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "sinhf")));
    cosh_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "coshf")));
    arcsine_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "asinf")));
    log10_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "log10f")));
    exp_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "expf")));
    remainder_of = reinterpret_cast<Binary>(reinterpret_cast<void*>(GetProcAddress(crt, "fmodf")));
    arctangent_of = reinterpret_cast<Binary>(reinterpret_cast<void*>(GetProcAddress(crt, "atan2f")));
    arctan_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "atanf")));
    exp2_of = reinterpret_cast<Unary>(reinterpret_cast<void*>(GetProcAddress(crt, "exp2f")));
    return sine_of && cosine_of && log_of && arc_of && power_of && sinh_of && cosh_of && arcsine_of && log10_of
           && exp_of && remainder_of && arctangent_of && arctan_of && exp2_of;
}

PyObject* module_direction(PyObject*, PyObject* args) {
    long long axis, order;
    std::array<Pair, 3> angles;
    if (!PyArg_ParseTuple(args, "LL(ff)(ff)(ff)", &axis, &order, &angles[0][0], &angles[0][1], &angles[1][0],
                          &angles[1][1], &angles[2][0], &angles[2][1]))
        return nullptr;
    const auto out = direction_ranges(axis, order, angles);
    return Py_BuildValue("(ff)(ff)(ff)", out[0][0], out[0][1], out[1][0], out[1][1], out[2][0], out[2][1]);
}

PyObject* module_rotation(PyObject*, PyObject* args) {
    long long order;
    Vec angles;
    if (!PyArg_ParseTuple(args, "(fff)L", &angles[0], &angles[1], &angles[2], &order)) return nullptr;
    const Mat m = rotation_matrix(angles, order);
    return Py_BuildValue("(fffffffff)", m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]);
}

bool parsed_matrix(PyObject* object, Mat& m) {
    return PyArg_ParseTuple(object, "ffffffffffffffff", &m[0], &m[1], &m[2], &m[3], &m[4], &m[5], &m[6], &m[7], &m[8],
                            &m[9], &m[10], &m[11], &m[12], &m[13], &m[14], &m[15]);
}

PyObject* module_angles(PyObject*, PyObject* args) {
    PyObject* matrix;
    long long order;
    float quarter;
    Mat m;
    if (!PyArg_ParseTuple(args, "O!Lf", &PyTuple_Type, &matrix, &order, &quarter) || !parsed_matrix(matrix, m))
        return nullptr;
    const Vec a = angles_of(m, order, quarter);
    return Py_BuildValue("(fff)", a[0], a[1], a[2]);
}

PyObject* module_inverse(PyObject*, PyObject* args) {
    PyObject* matrix;
    Mat m;
    if (!PyArg_ParseTuple(args, "O!", &PyTuple_Type, &matrix) || !parsed_matrix(matrix, m)) return nullptr;
    const Mat r = cramer(m);
    return Py_BuildValue("(ffffffffffffffff)", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10],
                         r[11], r[12], r[13], r[14], r[15]);
}

namespace lanes {
using Q = Quat;
Q mul(const Q& a, const Q& b) { return Q{a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]}; }
Q add(const Q& a, const Q& b) { return Q{a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]}; }
Q sub(const Q& a, const Q& b) { return Q{a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]}; }
Q shuf(const Q& a, const Q& b, int imm) { return Q{a[imm & 3], a[imm >> 2 & 3], b[imm >> 4 & 3], b[imm >> 6 & 3]}; }
Q halves(const Q& a) { return Q{a[2], a[3], a[0], a[1]}; }
Q all(float v) { return Q{v, v, v, v}; }
}  // namespace lanes

Mat fluid_inverse(const Quat& p0, const Quat& p1, const Quat& p2, const Quat& p3) {
    using namespace lanes;
    Q x5 = shuf(p0, p1, 0x44), x6 = Q{p0[2], p0[3], p1[2], p1[3]}, x10 = shuf(p2, p3, 0x44);
    Q x11 = Q{p2[2], p2[3], p3[2], p3[3]};
    Q x0 = shuf(x5, x10, 0x88), x1 = shuf(x10, x5, 0xdd), x12 = shuf(x6, x11, 0x88), x3 = shuf(x11, x6, 0xdd);
    Q x2 = mul(x12, x3), x7 = shuf(x2, x2, 0xb1), x8 = mul(x1, x7);
    x2 = halves(x7);
    Q x9 = sub(mul(x1, x2), x8);
    x8 = mul(x12, x1);
    x8 = shuf(x8, x8, 0xb1);
    Q x13 = add(mul(x8, x3), x9);
    x9 = halves(x8);
    x13 = sub(x13, mul(x9, x3));
    x5 = shuf(x5, x10, 0x77);
    x6 = shuf(x11, x6, 0x77);
    x10 = mul(x6, x5);
    x6 = halves(x12);
    x5 = add(x13, mul(x10, x6));
    x12 = halves(x10);
    x5 = sub(x5, mul(x12, x6));
    x11 = mul(x0, x5);
    x11 = add(x11, halves(x11));
    const float det = x11[0] + x11[1];
    Mat inverse = IDENTITY;
    if (det != ZERO) {
        Q x4 = sub(mul(x12, x0), mul(x10, x0));
        x8 = sub(mul(x9, x0), mul(x8, x0));
        x7 = mul(x0, x7);
        x9 = halves(x4);
        x8 = halves(x8);
        x4 = all(ONE / det);
        x10 = mul(x0, x1);
        x10 = shuf(x10, x10, 0xb1);
        x9 = add(mul(x10, x3), x9);
        x8 = sub(mul(x10, x6), x8);
        x10 = halves(x10);
        x9 = sub(mul(x10, x3), x9);
        x8 = sub(x8, mul(x10, x6));
        x10 = mul(x0, x3);
        x10 = shuf(x10, x10, 0xb1);
        x11 = mul(x10, x6);
        x9 = add(mul(x10, x1), x9);
        x10 = halves(x10);
        x12 = mul(x10, x6);
        x9 = sub(x9, mul(x10, x1));
        x6 = mul(x0, x6);
        x6 = shuf(x6, x6, 0xb1);
        x10 = mul(x3, x6);
        x8 = sub(x8, mul(x1, x6));
        x6 = halves(x6);
        x13 = mul(x3, x6);
        x6 = add(x8, mul(x1, x6));
        const Q out0 = mul(x5, x4), out2 = mul(x9, x4), out3 = mul(x6, x4);
        Q out1 = halves(sub(mul(x0, x2), x7));
        out1 = mul(sub(add(x10, add(x12, sub(out1, x11))), x13), x4);
        for (size_t lane = 0; lane < 4; ++lane) {
            inverse[lane] = out0[lane], inverse[4 + lane] = out1[lane];
            inverse[8 + lane] = out2[lane], inverse[12 + lane] = out3[lane];
        }
    }
    return inverse;
}

PyObject* module_fluid_plane(PyObject*, PyObject* args) {
    PyObject *world, *frames;
    float s1, s2;
    int billboard;
    Mat w, f{};
    if (!PyArg_ParseTuple(args, "O!O!ffp", &PyTuple_Type, &world, &PyTuple_Type, &frames, &s1, &s2, &billboard) ||
        !parsed_matrix(world, w) || PyTuple_GET_SIZE(frames) != 12)
        return nullptr;
    for (Py_ssize_t at = 0; at < 12; ++at) f[(size_t)at] = (float)PyFloat_AsDouble(PyTuple_GET_ITEM(frames, at));
    if (PyErr_Occurred()) return nullptr;
    using namespace lanes;
    const Q zero{};
    Q r0{w[0], w[1], w[2], w[3]}, r1{w[4], w[5], w[6], w[7]};
    Q r2{w[8], w[9], w[10], w[11]}, r3{w[12], w[13], w[14], w[15]};
    if (billboard) {
        const Q c0{f[0], f[4], f[8], ZERO}, c1{f[1], f[5], f[9], ZERO}, c2{f[2], f[6], f[10], ZERO};
        const Q t = mul(Q{w[12], w[13], w[14], ONE}, zero), k0{ONE, ZERO, ZERO, ZERO}, k1{ZERO, ONE, ZERO, ZERO};
        const Q k2{ZERO, ZERO, ONE, ZERO};
        const Q a = add(add(mul(all(w[9]), c1), mul(c0, all(w[8]))), mul(all(w[10]), c2));
        const Q b = add(add(mul(c0, all(w[4])), mul(c1, all(w[5]))), mul(c2, all(w[6])));
        const Q c = add(add(mul(c0, all(w[0])), mul(all(w[1]), c1)), mul(c2, all(w[2])));
        r0 = add(add(mul(k0, all(c[0])), mul(k1, all(c[1]))), add(t, mul(all(c[2]), k2)));
        r1 = add(add(mul(all(b[1]), k1), mul(k0, all(b[0]))), add(t, mul(all(b[2]), k2)));
        r2 = add(add(mul(all(a[1]), k1), mul(k0, all(a[0]))), add(t, mul(all(a[2]), k2)));
        r3 = add(Q{w[12], w[13], w[14], ONE}, zero);
    }
    const Q z = add(mul(r3, zero), mul(r2, zero));
    const Q p0 = add(z, add(r0, mul(r1, zero))), p1 = add(z, add(mul(r0, zero), r1));
    const Q p2 = add(add(mul(r3, zero), r2), add(mul(r0, zero), mul(r1, zero)));
    const Q p3 = add(add(r3, mul(r2, zero)), add(mul(r1, all(s2)), mul(r0, all(s1))));
    const Mat inverse = fluid_inverse(p0, p1, p2, p3);
    PyObject* out = PyTuple_New(32);
    const Q rows[4] = {p0, p1, p2, p3};
    for (Py_ssize_t at = 0; out && at < 32; ++at)
        PyTuple_SET_ITEM(out, at,
                         PyFloat_FromDouble(at < 16 ? rows[at / 4][(size_t)(at % 4)] : inverse[(size_t)at - 16]));
    return out;
}

PyObject* module_sample(PyObject*, PyObject* args) {
    PyObject* keys;
    float previous, now, value;
    int lane = 0;
    if (!PyArg_ParseTuple(args, "Offf|p", &keys, &previous, &now, &value, &lane)) return nullptr;
    try {
        const Ref held(Py_BuildValue("{sO}", "keys", keys));
        const Track track(Values{held.object}, "keys");
        uint32_t whole = 0;
        if (lane ? !track.sample(previous, now, whole) : !track.sample(previous, now, value)) Py_RETURN_NONE;
        return lane ? PyLong_FromUnsignedLong(whole) : PyFloat_FromDouble(value);
    } catch (const Raised&) {
        return nullptr;
    }
}

PyObject* module_cast(PyObject*, PyObject* args) {
    World world;
    PyObject *height, *solid = Py_None;
    Vec from, to, at{}, normal{};
    float radius;
    if (!PyArg_ParseTuple(args, "O(fff)(fff)f|O", &height, &from[0], &from[1], &from[2], &to[0], &to[1], &to[2],
                          &radius, &solid) || !worlded(world, height, solid))
        return nullptr;
    if (!world.cast(from, to, radius, at, normal)) Py_RETURN_NONE;
    return Py_BuildValue("(fff)(fff)", at[0], at[1], at[2], normal[0], normal[1], normal[2]);
}

enum ConstantKind : int64_t {
    C_FLOAT, C_ADD, C_UNIT, C_SCALED, C_ZERO, C_SSR, C_NEGATED, C_BYTE, C_COLOR, C_HALVES, C_PACKED, C_MARK, C_OR,
    C_COPY, C_FLAG, C_CLOCK, C_NONZERO, C_COSINE, C_INVERSE, C_RATIO, C_MOST, C_TURNED, C_CYCLE, C_SPIN, C_EXP2,
    C_CORRECTED, C_TINTED, C_TIMES, C_POSITION, C_BITS, C_BLUR, C_STRETCH, C_FLIPPED, C_CLIP
};

const char* const CONSTANT_KINDS[] = {
    "float", "add", "unit", "scaled", "zero", "ssr", "negated", "byte", "color", "halves", "packed", "mark", "or",
    "copy", "flag", "clock", "nonzero", "cosine", "inverse", "ratio", "most", "turned", "cycle", "spin", "exp2",
    "corrected", "tinted", "times", "position", "bits", "blur", "stretch", "flipped", "clip"};

const Vec STRETCH_AXES[] = {{ONE, ZERO, ZERO}, {ZERO, ONE, ZERO}, {ZERO, ONE, ZERO}, {-ONE, ZERO, ZERO},
                            {ZERO, -ONE, ZERO}, {ZERO, ZERO, -ONE}};

struct ConstantState {
    struct Held {
        bool set = false, started = false, flipped = false;
        float speed = ZERO, before = ZERO, now = ZERO;
        int64_t loop = 0;
    };
    std::vector<std::vector<int64_t>> ops;
    std::vector<PyObject*> values, read, slots;
    std::vector<Py_ssize_t> lanes;
    std::vector<int64_t> modes;
    std::vector<Track> tracks;
    std::vector<Held> held;
    bool clocked = false;
    float clock = ZERO;

    void clear() {
        for (PyObject* object : values) Py_DECREF(object);
        for (PyObject* object : read) Py_XDECREF(object);
        for (PyObject* object : slots) Py_DECREF(object);
        ops.clear(), values.clear(), read.clear(), slots.clear(), lanes.clear(), modes.clear(), tracks.clear();
    }
    ~ConstantState() { clear(); }
};

struct ConstantObject {
    PyObject_HEAD
    ConstantState* state;
};

PyTypeObject constant_type = {PyVarObject_HEAD_INIT(nullptr, 0)};

PyObject* constant_operand(const ConstantState& s, int64_t index) {
    if (index >= 0 && (size_t)index < s.values.size()) return s.values[(size_t)index];
    if (index < 0 && (size_t)(-index - 1) < s.read.size()) return s.read[(size_t)(-index - 1)];
    throw Fault{"a draw constant step reads past the program's values"};
}

int64_t constant_whole(PyObject* object) {
    const Ref number(PyNumber_Long(object));
    return whole(number.object);
}

Tone constant_tone(PyObject* object) {
    const Ref parts(PySequence_Fast(object, "expected a colour"));
    if (PySequence_Fast_GET_SIZE(parts.object) != 4) throw Fault{"a draw constant colour of other than four parts"};
    Tone out;
    for (Py_ssize_t at = 0; at < 4; ++at) {
        const int64_t part = whole(PySequence_Fast_GET_ITEM(parts.object, at));
        if (part < 0 || part > 255) throw Fault{"a draw constant colour part past a byte"};
        out[(size_t)at] = (uint8_t)part;
    }
    return out;
}

uint8_t* constant_at(Py_buffer& view, int64_t at, int64_t size) {
    if (at < 0 || size < 0 || at + size > view.len) throw Fault{"a draw constant member past the constant"};
    return (uint8_t*)view.buf + at;
}

uint32_t constant_word(Py_buffer& view, int64_t at) {
    uint32_t out;
    std::memcpy(&out, constant_at(view, at, 4), sizeof out);
    return out;
}

void constant_put(Py_buffer& view, int64_t at, int64_t word) {
    if (word < 0 || word > 0xffffffffLL) throw Fault{"a draw constant word past 32 bits"};
    const uint32_t out = (uint32_t)word;
    std::memcpy(constant_at(view, at, 4), &out, sizeof out);
}

int64_t constant_bare(float value) {
    const uint32_t word = raw(value), exponent = word >> 23 & 0xff, mantissa = word & 0x7fffff;
    if (exponent <= 0x70) return exponent < 0x66 ? 0 : (mantissa | 0x800000) >> (0x71 - exponent) >> 13;
    if (exponent == 0xff) return mantissa >> 13 | 0x7c00;
    return exponent > 0x8e ? 0x7c00 : mantissa >> 13 | (exponent - 0x70) << 10;
}

int64_t constant_bits(int64_t value) {
    if (value < 0 || value > 0xffffffffLL) throw Fault{"a draw constant word past 32 bits"};
    return value;
}

void constant_clock(ConstantState& s, const std::vector<int64_t>& op, size_t at, float delta) {
    ConstantState::Held& h = s.held[(size_t)op[at]];
    const float last = (float)checked(PyFloat_AsDouble(constant_operand(s, op[at + 2]))),
                speed = (float)checked(PyFloat_AsDouble(constant_operand(s, op[at + 3])));
    if (h.loop == 0 || h.loop == 1) {
        h.loop = 0;
        return;
    }
    float later = delta * speed + h.now;
    if (later > last) {
        h.loop -= h.loop != -1;
        later = h.loop == 1 ? last : ZERO;
        h.now = later;
    }
    h.before = h.now, h.now = later;
}

void constant_clip(ConstantState& s, const std::vector<int64_t>& op, float delta) {
    ConstantState::Held& h = s.held[(size_t)op[2]];
    if (!h.set) h = {true, false, false, ZERO, ZERO, ZERO, op[3]};
    for (size_t lane = 6; lane < op.size(); lane += 2) {
        PyObject*& kept = s.read[(size_t)(-op[lane + 1] - 1)];
        float sampled = (float)checked(PyFloat_AsDouble(kept));
        if (op[lane] < 0 || !s.tracks[(size_t)op[lane]].sample(h.before, h.now, sampled)) continue;
        PyObject* value = PyFloat_FromDouble(sampled);
        if (!value) throw Raised{};
        Py_XDECREF(kept);
        kept = value;
    }
    constant_clock(s, op, 2, delta);
}

void constant_tinted(ConstantState& s, const std::vector<int64_t>& op, Py_buffer& view, float delta) {
    const Tone player = constant_tone(constant_operand(s, op[2]));
    const float rate = (float)checked(PyFloat_AsDouble(constant_operand(s, op[3])));
    Tone tint = constant_tone(constant_operand(s, op[5]));
    if (op.size() > 6) {
        ConstantState::Held& h = s.held[(size_t)op[6]];
        if (!h.set) h = {true, false, false, ZERO, ZERO, ZERO, op[7]};
        for (size_t lane = 10; lane < op.size(); ++lane) {
            uint32_t sampled = 0;
            if (op[lane] >= 0 && s.tracks[(size_t)op[lane]].sample(h.before, h.now, sampled))
                tint[lane - 10] = (uint8_t)(sampled & 0xff);
        }
        constant_clock(s, op, 6, delta);
    }
    const int64_t parts[4] = {op[4] ? 255 : player[0], op[4] ? 255 : player[1], op[4] ? 255 : player[2],
                              _mm_cvttss_si32(_mm_set_ss(rate * (float)player[3])) & 0xff};
    int64_t word = 0;
    for (size_t lane = 0; lane < 4; ++lane) word |= tint[lane] * parts[lane] / 255 << 8 * lane;
    constant_put(view, op[1], word);
}

int64_t gray_byte(float level) {
    return (int64_t)std::floor(level < ZERO ? HALF : level < ONE ? level * WHITE + HALF : 255.5f) & 0xff;
}

struct ConstantReal {
    const ConstantState& s;
    const std::vector<int64_t>& op;
    float operator()(size_t index) const {
        return (float)checked(PyFloat_AsDouble(constant_operand(s, op[index])));
    }
};

void constant_words(const ConstantState& s, const std::vector<int64_t>& op, Py_buffer& view) {
    const int64_t at = op[1];
    const ConstantReal real{s, op};
    const auto masked = [&](int64_t mask, int64_t low) { return (int64_t)constant_word(view, at) & ~(mask << low); };
    switch (op[0]) {
    case C_BYTE: return constant_put(view, at, masked(0xff, op[2]) | gray_byte(real(3)) << op[2]);
    case C_COLOR: {
        const Tone tone = constant_tone(constant_operand(s, op[2]));
        return constant_put(view, at, (int64_t)tone[0] | tone[1] << 8 | tone[2] << 16 | (int64_t)tone[3] << 24);
    }
    case C_HALVES: {
        int64_t word = 0;
        for (size_t index = 2; index < op.size(); ++index) word |= (int64_t)half_of(real(index)) << 16 * (index - 2);
        return constant_put(view, at, word);
    }
    case C_PACKED: {
        const int64_t first = constant_bare(real(2)), second = constant_bare(real(3)), third = constant_bare(real(4));
        return constant_put(view, at, ((third & ~0x3f) << 17 & 0xffffffff) | (second << 7 & 0x3ff000) |
                                          (first >> 4 & 0x7fe) | 0x400801);
    }
    case C_MARK: return constant_put(view, at, masked(1, op[2]) | op[3] << op[2]);
    case C_OR: {
        const int64_t value = constant_bits(constant_whole(constant_operand(s, op[3])));
        return constant_put(view, at, masked(1, op[2]) | value << op[2]);
    }
    case C_COPY:
        std::memmove(constant_at(view, at, 4 * op[3]), constant_at(view, op[2], 4 * op[3]), (size_t)(4 * op[3]));
        return;
    case C_FLAG: {
        const int64_t mask = ((int64_t)1 << op[5]) - 1, from = constant_word(view, op[3]) >> op[4] & mask;
        return constant_put(view, at, masked(mask, op[2]) | from << op[2]);
    }
    case C_NONZERO: return constant_put(view, at, masked(1, op[2]) | (int64_t)(real(3) != ZERO) << op[2]);
    case C_CORRECTED: {
        const int64_t mode = constant_whole(constant_operand(s, op[2])) & 3;
        const float scale = real(mode == 3 ? 7 : 6), curve = real(5);
        const float parts[3] = {scale * real(3), scale * real(4),
                                mode == 3 ? curve * real(8) : curve / real(9) * real(10) + real(11)};
        int64_t word = mode << 24;
        for (int64_t lane = 0; lane < 3; ++lane) {
            const double part = parts[lane];
            word |= ((part >= -2147483648.0 && part < 2147483648.0 ? (int64_t)part : 0) & 0xff) << 8 * lane;
        }
        return constant_put(view, at, word);
    }
    case C_TIMES: {
        const Tone parts = constant_tone(constant_operand(s, op[2]));
        const int64_t word = constant_word(view, at);
        int64_t out = 0;
        for (size_t lane = 0; lane < 4; ++lane) out |= (word >> 8 * lane & 0xff) * parts[lane] / 255 << 8 * lane;
        return constant_put(view, at, out);
    }
    case C_BITS: {
        const int64_t from = constant_whole(constant_operand(s, op[5])) >> op[4] & op[3];
        return constant_put(view, at, masked(op[3], op[2]) | from << op[2]);
    }
    case C_FLIPPED: {
        int64_t word = 0;
        for (size_t index = 2; index < op.size(); ++index) word |= (int64_t)half_of(-real(index)) << 16 * (index - 2);
        return constant_put(view, at, word);
    }
    }
}

void constant_placed(const ConstantState& s, const std::vector<int64_t>& op, Py_buffer& view, const Mat* final) {
    const int64_t at = op[1];
    const ConstantReal real{s, op};
    if (!final) throw Fault{"a draw constant step reads the emitter's matrix before its first update"};
    switch (op[0]) {
    case C_TURNED: {
        const float x = real(2), y = real(3), z = real(4), least = real(5);
        const Mat& m = *final;
        const Vec turned{m[8] * z + (m[4] * y + m[0] * x), m[9] * z + (m[5] * y + m[1] * x),
                         m[10] * z + (m[6] * y + m[2] * x)};
        const float length = std::sqrt(turned[2] * turned[2] + (turned[0] * turned[0] + turned[1] * turned[1]));
        const float scale = length < least ? ONE : ONE / length;
        for (int64_t lane = 0; lane < 3; ++lane) constant_put(view, at + 4 * lane, raw(turned[(size_t)lane] * scale));
        return;
    }
    case C_POSITION:
        for (int64_t lane = 0; lane < 3; ++lane) constant_put(view, at + 4 * lane, raw((*final)[(size_t)(12 + lane)]));
        return;
    case C_STRETCH: {
        const Mat& m = *final;
        const float type = real(3), x = real(6), y = real(7), z = real(8), least = real(9);
        Vec axis{ZERO, ZERO, ZERO};
        if (type >= ZERO && type <= 5.0f && (real(4) == ZERO || real(5) != ZERO)) {
            axis = STRETCH_AXES[(size_t)type];
        } else if (type >= ZERO && type <= 5.0f) {
            const float* row = &m[4 * ((size_t)type % 3)];
            const float sign = type > TWO ? -ONE : ONE;
            const float length = std::sqrt(row[3] * row[3] + (row[2] * row[2] + (row[0] * row[0] + row[1] * row[1])));
            const float scale = least > length ? ONE : ONE / length;
            axis = {sign * row[0] * scale, sign * row[1] * scale, sign * row[2] * scale};
        }
        for (size_t lane = 0; lane < 3; ++lane) {
            constant_put(view, at + 4 * (int64_t)lane, raw(axis[lane]));
            constant_put(view, op[2] + 4 * (int64_t)lane,
                         raw((x * m[lane] + y * m[4 + lane]) + z * m[8 + lane] + m[12 + lane]));
        }
        return;
    }
    }
}

void constant_step(ConstantState& s, const std::vector<int64_t>& op, Py_buffer& view, const Mat* final, float delta) {
    const int64_t at = op[1];
    const ConstantReal real{s, op};
    const auto put = [&](float value) { constant_put(view, at, raw(value)); };
    const auto held = [&]() { return bits(constant_word(view, at)); };
    switch (op[0]) {
    case C_FLOAT: return put(real(2));
    case C_ADD: return put(real(2) + held());
    case C_UNIT: return put(real(2) / WHITE);
    case C_SCALED: return put(real(2) * real(3));
    case C_ZERO: return put(ZERO);
    case C_SSR: {
        const float value = real(2);
        return put(ONE > value ? value : INFINITY);
    }
    case C_NEGATED: return put(-real(2));
    case C_CLOCK:
        s.clock = s.clocked ? s.clock + delta : ZERO, s.clocked = true;
        return put(s.clock);
    case C_COSINE: {
        float angle = real(2);
        if (op.size() > 3) {
            const float top = real(4);
            angle = angle + real(3);
            angle = angle < ZERO ? ZERO : angle < top ? angle : top;
        }
        return put(cosine_of(angle));
    }
    case C_INVERSE: {
        const float end = real(2), start = real(3);
        return put(end != start ? ONE / (end - start) : ZERO);
    }
    case C_RATIO: return put(real(2) / real(3) + real(4));
    case C_MOST: {
        const float first = real(2), second = real(3);
        return put(first > second ? first : second);
    }
    case C_CYCLE: {
        const float turn = real(3);
        return put(remainder_of(delta * real(2) * turn + held(), turn));
    }
    case C_SPIN: {
        ConstantState::Held& h = s.held[(size_t)op[2]];
        const float start = real(3), top = real(4), speed = real(5), coef = real(6), flips = real(7);
        float value = held();
        if (!h.set) h = {true, false, false, speed};
        if (std::fabs(value) > top) {
            const bool flipping = flips != ZERO;
            h.started = flipping && h.started, h.flipped = h.flipped != flipping;
            value = flipping && ZERO < value ? top : flipping ? -top : value;
        }
        if (!h.started) value = start, h.started = true, h.speed = speed;
        put(h.speed * delta * (h.flipped ? -ONE : ONE) + value);
        h.speed = coef * h.speed;
        return;
    }
    case C_EXP2: {
        float sum = ZERO;
        for (size_t index = 2; index < op.size(); ++index) sum = sum + real(index);
        return put(exp2_of(sum));
    }
    case C_TINTED: return constant_tinted(s, op, view, delta);
    case C_BLUR: {
        const float u = real(2) / real(4), v = real(3) / real(5), speed = std::sqrt(u * u + v * v) / real(6);
        const float most = speed < ONE ? speed : ONE;
        return put((speed < ZERO ? ZERO : most) * real(7));
    }
    case C_CLIP: return constant_clip(s, op, delta);
    case C_TURNED:
    case C_POSITION:
    case C_STRETCH: return constant_placed(s, op, view, final);
    case C_BYTE:
    case C_COLOR:
    case C_HALVES:
    case C_PACKED:
    case C_MARK:
    case C_OR:
    case C_COPY:
    case C_FLAG:
    case C_NONZERO:
    case C_CORRECTED:
    case C_TIMES:
    case C_BITS:
    case C_FLIPPED: return constant_words(s, op, view);
    }
    throw Fault{"a draw constant step of an unknown kind"};
}

PyObject* constant_new(PyTypeObject* kind, PyObject*, PyObject*) {
    ConstantObject* self = (ConstantObject*)kind->tp_alloc(kind, 0);
    if (!self) return nullptr;
    self->state = new (std::nothrow) ConstantState();
    if (!self->state) {
        Py_DECREF(self);
        return PyErr_NoMemory();
    }
    return (PyObject*)self;
}

void constant_dealloc(ConstantObject* self) {
    delete self->state;
    Py_TYPE(self)->tp_free((PyObject*)self);
}

std::vector<int64_t> constant_op(ConstantState& s, PyObject* step) {
    const Ref fast(PySequence_Fast(step, "expected a draw constant step"));
    const Py_ssize_t size = PySequence_Fast_GET_SIZE(fast.object);
    const char* kind = size >= 2 ? PyUnicode_AsUTF8(item_of(fast, 0)) : nullptr;
    if (size >= 2 && !kind) throw Raised{};
    const auto found = std::find_if(std::begin(CONSTANT_KINDS), std::end(CONSTANT_KINDS),
                                    [&](const char* name) { return kind && std::strcmp(name, kind) == 0; });
    if (found == std::end(CONSTANT_KINDS)) throw Fault{"a draw constant step of an unknown kind"};
    std::vector<int64_t> op{(int64_t)(found - std::begin(CONSTANT_KINDS))};
    for (Py_ssize_t at = 1; at < size; ++at) op.push_back(whole(item_of(fast, at)));
    if (op[0] == C_STRETCH && op.size() != 10) throw Fault{"a draw constant stretch of other than 10 words"};
    if (op[0] == C_CLIP && (op.size() < 6 || op.size() % 2)) throw Fault{"a draw constant clip of unpaired lanes"};
    const bool clipped = op[0] == C_TINTED && op.size() > 6;
    if (clipped && op.size() > 14) throw Fault{"a draw constant tint of more than four lanes"};
    if (op[0] == C_SPIN || op[0] == C_CLIP || clipped) {
        const int64_t index = op[op[0] == C_TINTED ? 6 : 2];
        if (index < 0) throw Fault{"a draw constant state before the first"};
        s.held.resize(std::max(s.held.size(), (size_t)index + 1));
    }
    for (size_t lane = 7; op[0] == C_CLIP && lane < op.size(); lane += 2)
        if (op[lane] >= 0 || (size_t)(-op[lane] - 1) >= s.read.size())
            throw Fault{"a draw constant clip lane outside the program's registers"};
    for (size_t lane = op[0] == C_CLIP ? 6 : 10; (clipped || op[0] == C_CLIP) && lane < op.size();
         lane += op[0] == C_CLIP ? 2 : 1) {
        PyObject* keys = constant_operand(s, op[lane]);
        if (keys == Py_None) {
            op[lane] = -1;
            continue;
        }
        const Ref held(Py_BuildValue("{sO}", "keys", keys));
        s.tracks.emplace_back(Values{held.object}, "keys");
        op[lane] = (int64_t)s.tracks.size() - 1;
    }
    return op;
}

PyObject* constant_load(ConstantObject* self, PyObject* args) {
    PyObject *program, *values, *slots;
    if (!PyArg_ParseTuple(args, "OOO", &program, &values, &slots)) return nullptr;
    return guarded(PyExc_ValueError, [&]() -> PyObject* {
        ConstantState& s = *self->state;
        s.clear();
        const Ref ops(PySequence_Fast(program, "expected the draw constant's steps")),
            kept(PySequence_Fast(values, "expected the draw constant's values")),
            driven(PySequence_Fast(slots, "expected the draw constant's driven values"));
        for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(kept.object); ++at) {
            s.values.push_back(item_of(kept, at));
            Py_INCREF(s.values.back());
        }
        for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(driven.object); ++at) {
            PyObject *held, *key, *first;
            Py_ssize_t lane;
            if (!PyArg_ParseTuple(item_of(driven, at), "OOnO", &held, &key, &lane, &first)) throw Raised{};
            if (held != Py_None && !PyDict_Check(held)) throw Fault{"a draw constant slot outside a held dict"};
            Py_INCREF(held), Py_INCREF(key);
            if (first != Py_None) Py_INCREF(first);
            s.slots.push_back(held), s.slots.push_back(key), s.lanes.push_back(lane);
            s.read.push_back(first == Py_None ? nullptr : first);
            s.modes.push_back(held == Py_None ? 2 : first == Py_None ? 0 : 1);
        }
        for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(ops.object); ++at)
            s.ops.push_back(constant_op(s, item_of(ops, at)));
        Py_RETURN_NONE;
    });
}

PyObject* constant_run(ConstantObject* self, PyObject* args) {
    PyObject *target, *matrix;
    float delta;
    if (!PyArg_ParseTuple(args, "OOf", &target, &matrix, &delta)) return nullptr;
    Py_buffer view;
    if (PyObject_GetBuffer(target, &view, PyBUF_WRITABLE) < 0) return nullptr;
    PyObject* out = guarded(PyExc_ValueError, [&]() -> PyObject* {
        ConstantState& s = *self->state;
        Mat final{};
        if (matrix != Py_None) {
            const Ref rows(PySequence_Fast(matrix, "expected the emitter's matrix"));
            if (PySequence_Fast_GET_SIZE(rows.object) != 16) throw Fault{"an emitter matrix of other than 16 floats"};
            for (Py_ssize_t at = 0; at < 16; ++at)
                final[(size_t)at] = (float)checked(PyFloat_AsDouble(item_of(rows, at)));
        }
        const auto refresh = [&](int64_t mode) {
            for (size_t at = 0; at < s.lanes.size(); ++at) {
                if (s.modes[at] != mode) continue;
                PyObject* listed = PyDict_GetItemWithError(s.slots[2 * at], s.slots[2 * at + 1]);
                if (!listed && !PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, s.slots[2 * at + 1]);
                PyObject* value = listed ? PySequence_GetItem(listed, s.lanes[at]) : nullptr;
                if (!value) throw Raised{};
                PyObject* before = s.read[at];
                s.read[at] = value;
                Py_XDECREF(before);
            }
        };
        refresh(0);
        const Mat* placed = matrix != Py_None ? &final : nullptr;
        for (const std::vector<int64_t>& op : s.ops) constant_step(s, op, view, placed, delta);
        refresh(1);
        Py_RETURN_NONE;
    });
    PyBuffer_Release(&view);
    return out;
}

PyMethodDef constant_methods[] = {{"load", (PyCFunction)constant_load, METH_VARARGS, nullptr},
                                  {"run", (PyCFunction)constant_run, METH_VARARGS, nullptr},
                                  {nullptr, nullptr, 0, nullptr}};

enum RowKind : int64_t {
    R_CONST, R_FLAG, R_FLOAT, R_RGBA, R_F32, R_SIGNED, R_U32, R_NONZERO, R_UNSIGNED, R_HALF2, R_HALFSPAN, R_PAIR, R_SUM,
    R_DIFF, R_BIT, R_WHOLE, R_FIELD, R_LEAST, R_CHOOSE, R_DIVIDED, R_GRAY, R_NOTBIT, R_IS, R_PICK, R_COUNT, R_ENTRY,
    R_ATLEAST, R_TIMES, R_NEGATIVE, R_COSINE, R_HALFCOS, R_ADD, R_ANY, R_BITS, R_FLOATS, R_WORDS
};

const char* const ROW_KINDS[] = {
    "const", "flag", "float", "rgba", "f32", "signed", "u32", "nonzero", "unsigned", "half2", "halfspan", "pair", "sum",
    "diff", "bit", "whole", "field", "least", "choose", "divided", "gray", "notbit", "is", "pick", "count", "entry",
    "atleast", "times", "negative", "cosine", "halfcos", "add", "any", "bits", "floats", "words"};

constexpr int64_t MASK32 = 0xffffffffLL;

struct RowsState {
    struct Lookup {
        PyObject* name = nullptr;
        PyObject* stem = nullptr;
        Py_ssize_t index = 0;
    };
    struct Row {
        int64_t at = 0, kind = 0;
        bool whole = false;
        std::vector<PyObject*> args;
        std::vector<Lookup> names;
        Lookup when;
        PyObject* gate = nullptr;
    };
    std::vector<Row> rows;

    ~RowsState() {
        for (Row& row : rows) {
            for (PyObject* object : row.args) Py_DECREF(object);
            for (Lookup& look : row.names) Py_XDECREF(look.name), Py_XDECREF(look.stem);
            Py_XDECREF(row.when.name), Py_XDECREF(row.when.stem), Py_XDECREF(row.gate);
        }
    }
};

struct RowsObject {
    PyObject_HEAD
    RowsState* state;
};

PyTypeObject rows_type = {PyVarObject_HEAD_INIT(nullptr, 0)};

struct RowValues {
    std::vector<PyObject*> items;
    RowValues() = default;
    RowValues(const RowValues&) = delete;
    RowValues& operator=(const RowValues&) = delete;
    ~RowValues() {
        for (PyObject* item : items) Py_DECREF(item);
    }
    PyObject* operator[](size_t at) const {
        if (at >= items.size()) throw Fault{"a writer row reads more fields than it names"};
        return items[at];
    }
};

RowsState::Lookup rows_named(PyObject* name) {
    RowsState::Lookup look{name};
    Py_INCREF(name);
    std::string text(PyUnicode_AsUTF8(name) ? PyUnicode_AsUTF8(name) : "");
    if (PyErr_Occurred()) throw Raised{};
    while (!text.empty() && text.back() == ']') text.pop_back();
    const size_t open = text.rfind('[');
    if (open == std::string::npos) return look;
    const Ref index(PyUnicode_FromString(text.c_str() + open + 1));
    PyObject* number = PyNumber_Long(index.object);
    if (!number) {
        PyErr_Clear();
        return look;
    }
    look.index = PyLong_AsSsize_t(number);
    Py_DECREF(number);
    if (PyErr_Occurred()) throw Raised{};
    look.stem = PyUnicode_FromStringAndSize(text.data(), (Py_ssize_t)open);
    if (!look.stem) throw Raised{};
    return look;
}

PyObject* rows_lookup(PyObject* fields, const RowsState::Lookup& look) {
    PyObject* found = PyDict_GetItemWithError(fields, look.name);
    if (!found && !PyErr_Occurred() && look.stem) {
        PyObject* held = PyDict_GetItemWithError(fields, look.stem);
        if (held) return PySequence_GetItem(held, look.index);
    }
    if (!found && !PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, look.name);
    if (!found) throw Raised{};
    Py_INCREF(found);
    return found;
}

float rows_single(PyObject* object) { return (float)checked(PyFloat_AsDouble(object)); }

bool rows_true(PyObject* object) {
    const int truth = PyObject_IsTrue(object);
    if (truth < 0) throw Raised{};
    return truth;
}

int64_t rows_shifted(int64_t value, int64_t places) { return value * ((int64_t)1 << places); }

int64_t rows_signed(const RowsState::Row& row, PyObject* fields, const RowValues& v) {
    bool flipped = whole(v[1]) & 1;
    if (flipped && row.gate) {
        const Ref gate(rows_lookup(fields, row.when));
        const int same = PyObject_RichCompareBool(gate.object, row.gate, Py_EQ);
        if (same < 0) throw Raised{};
        flipped = same;
    }
    return raw(rows_single(v[0])) ^ (int64_t)flipped << 31;
}

int64_t rows_chosen(const std::vector<PyObject*>& a, const RowValues& v) {
    const Py_ssize_t size = PySequence_Size(a[1]);
    if (size < 0) throw Raised{};
    const int64_t index = whole(v[0]);
    if (index >= size) return whole(a[2]);
    const Ref item(PySequence_GetItem(a[1], (Py_ssize_t)index));
    return whole(item.object);
}

int64_t rows_entry(const std::vector<PyObject*>& a, const RowValues& v) {
    const int64_t index = whole(a[1]);
    const Py_ssize_t size = PyObject_Length(v[0]);
    if (size < 0) throw Raised{};
    if (index >= size) return 0;
    const Ref item(PySequence_GetItem(v[0], (Py_ssize_t)index));
    return whole(item.object);
}

int64_t rows_word(const RowsState::Row& row, PyObject* fields) {
    const std::vector<PyObject*>& a = row.args;
    if (row.kind == R_CONST || row.kind == R_FLAG) return whole(a[0]);
    if (row.kind == R_FLOAT) return raw(rows_single(a[0]));
    RowValues v;
    for (const RowsState::Lookup& look : row.names) {
        PyObject* value = rows_lookup(fields, look);
        if (!value) throw Raised{};
        v.items.push_back(value);
    }
    switch (row.kind) {
    case R_RGBA: {
        int64_t sum = 0;
        for (size_t at = 0; at < 4; ++at) sum += rows_shifted(whole(v[at]), 8 * (int64_t)at);
        return sum;
    }
    case R_F32: return raw(rows_single(v[0]));
    case R_SIGNED: return rows_signed(row, fields, v);
    case R_U32: return whole(v[0]) & MASK32;
    case R_NONZERO: {
        const int64_t value = whole(v[0]) & MASK32;
        return value ? value : 1;
    }
    case R_UNSIGNED: {
        const float first = (float)(whole(v[0]) & MASK32);
        return raw(v.items.size() > 1 ? first - (float)(whole(v[1]) & MASK32) : first);
    }
    case R_HALF2: return half_of(rows_single(v[0])) | (int64_t)half_of(rows_single(v[1])) << 16;
    case R_HALFSPAN: {
        const float first = rows_single(v[0]);
        return half_of(first) | (int64_t)half_of(rows_single(v[1]) - first) << 16;
    }
    case R_PAIR: return (int64_t)(((uint64_t)whole(v[1]) << 16 | (uint64_t)(whole(v[0]) & 0xffff)) & MASK32);
    case R_SUM: return raw(rows_single(v[0]) + rows_single(v[1]));
    case R_DIFF: return raw(rows_single(v[0]) - rows_single(v[1]));
    case R_BIT: {
        bool all = true;
        for (size_t at = 0; all && at < v.items.size(); ++at) all = whole(v[at]) & 1;
        return rows_shifted(all, whole(a.back()));
    }
    case R_WHOLE: return constant_whole(v[0]) & MASK32;
    case R_FIELD: return rows_shifted(whole(v[0]) & whole(a[a.size() - 1]), whole(a[a.size() - 2]));
    case R_LEAST: return rows_shifted(std::min(whole(v[0]), whole(a[a.size() - 2])), whole(a.back()));
    case R_CHOOSE: return rows_chosen(a, v);
    case R_DIVIDED: {
        if (!rows_true(v[0])) return 0;
        const float product = rows_single(a.back()) * rows_single(v[0]), most = ONE > product ? ONE : product;
        if (!(std::fabs(most) < 9.2e18f)) throw Fault{"a writer row's count is not a whole number"};
        return (int64_t)most;
    }
    case R_GRAY: return rows_shifted(gray_byte(rows_single(v[0])), whole(a.back()));
    case R_NOTBIT: return rows_shifted(~whole(v[0]) & 1, whole(a[1]));
    case R_IS: {
        const int same = PyObject_RichCompareBool(v[0], a[1], Py_EQ);
        if (same < 0) throw Raised{};
        return rows_shifted(same, whole(a[2]));
    }
    case R_PICK: {
        const Ref item(PySequence_GetItem(a[1], (Py_ssize_t)whole(v[0])));
        return raw(rows_single(item.object));
    }
    case R_COUNT: {
        const Py_ssize_t size = PyObject_Length(v[0]);
        if (size < 0) throw Raised{};
        return size;
    }
    case R_ENTRY: return rows_entry(a, v);
    case R_ATLEAST: {
        const float product = rows_single(v[1]) * rows_single(v[0]);
        if (!rows_true(v[0])) return 0;
        const float least = rows_single(a.back());
        return raw(least > product ? least : product);
    }
    case R_TIMES: return raw(rows_single(v[0]) * rows_single(v.items.size() > 1 ? v[1] : a[1]));
    case R_NEGATIVE: return raw(rows_single(v[0])) ^ (int64_t)1 << 31;
    case R_COSINE: return raw(cosine_of(rows_single(v[0]) * rows_single(a[1]) * rows_single(a[2])));
    case R_HALFCOS:
        return half_of(cosine_of(rows_single(v[0]))) | (int64_t)half_of(cosine_of(rows_single(v[1]))) << 16;
    case R_ADD: return (whole(v[0]) + whole(v[1])) & MASK32;
    case R_ANY: {
        bool any = false;
        for (size_t at = 0; !any && at < v.items.size(); ++at) any = rows_true(v[at]);
        return rows_shifted(any, whole(a.back()));
    }
    case R_BITS: return raw(rows_single(v[0])) & whole(a.back());
    }
    throw Fault{"a writer row of a kind that writes a list"};
}

PyObject* rows_new(PyTypeObject* kind, PyObject* args, PyObject*) {
    PyObject *rows, *wholes;
    if (!PyArg_ParseTuple(args, "OO", &rows, &wholes)) return nullptr;
    return guarded(PyExc_ValueError, [&]() -> PyObject* {
        auto state = std::make_unique<RowsState>();
        const Ref listed(PySequence_Fast(rows, "expected the writer's rows")),
            whole_kinds(PySequence_Fast(wholes, "expected the kinds that write whole words"));
        for (Py_ssize_t at = 0; at < PySequence_Fast_GET_SIZE(listed.object); ++at) {
            const Ref items(PySequence_Fast(item_of(listed, at), "expected a writer row"));
            const Py_ssize_t size = PySequence_Fast_GET_SIZE(items.object);
            if (size < 2) throw Fault{"a writer row without its kind"};
            RowsState::Row& row = state->rows.emplace_back();
            row.at = whole(item_of(items, 0));
            PyObject* name = item_of(items, 1);
            const char* text = PyUnicode_AsUTF8(name);
            if (!text) throw Raised{};
            const auto found = std::find_if(std::begin(ROW_KINDS), std::end(ROW_KINDS),
                                            [&](const char* known) { return std::strcmp(known, text) == 0; });
            if (found == std::end(ROW_KINDS)) {
                PyErr_SetObject(PyExc_KeyError, name);
                throw Raised{};
            }
            row.kind = found - std::begin(ROW_KINDS);
            const int listed_whole = PySequence_Contains(whole_kinds.object, name);
            if (listed_whole < 0) throw Raised{};
            row.whole = listed_whole;
            for (Py_ssize_t index = 2; index < size; ++index) {
                row.args.push_back(item_of(items, index));
                Py_INCREF(row.args.back());
            }
            if (row.kind == R_RGBA) {
                for (const char* part : {".r", ".g", ".b", ".a"}) {
                    const Ref named(PyUnicode_FromFormat("%U%s", row.args.at(0), part));
                    row.names.push_back(rows_named(named.object));
                }
            } else if (row.kind == R_FLOATS || row.kind == R_WORDS) {
                row.names.push_back(rows_named(row.args.at(0)));
            } else if (row.kind != R_CONST && row.kind != R_FLAG && row.kind != R_FLOAT) {
                for (PyObject* arg : row.args)
                    if (PyUnicode_Check(arg)) row.names.push_back(rows_named(arg));
            }
            if (row.kind == R_SIGNED && !row.args.empty() && PyList_Check(row.args.back())) {
                PyObject* gate = row.args.back();
                if (PyList_GET_SIZE(gate) != 2)
                    throw Fault{"a signed writer row's gate of other than a name and value"};
                row.when = rows_named(PyList_GET_ITEM(gate, 0));
                row.gate = PyList_GET_ITEM(gate, 1);
                Py_INCREF(row.gate);
            }
        }
        RowsObject* self = (RowsObject*)kind->tp_alloc(kind, 0);
        if (!self) return nullptr;
        self->state = state.release();
        return (PyObject*)self;
    });
}

void rows_dealloc(RowsObject* self) {
    delete self->state;
    Py_TYPE(self)->tp_free((PyObject*)self);
}

void rows_set(PyObject* words, int64_t index, int64_t value) {
    if (index < 0 || index >= PyList_GET_SIZE(words)) throw Fault{"a writer row past its record"};
    PyObject* number = PyLong_FromLongLong(value);
    if (!number) throw Raised{};
    PyList_SetItem(words, (Py_ssize_t)index, number);
}

int64_t rows_get(PyObject* words, int64_t index) {
    if (index < 0 || index >= PyList_GET_SIZE(words)) throw Fault{"a writer row past its record"};
    return whole(PyList_GET_ITEM(words, (Py_ssize_t)index));
}

void rows_listed(const RowsState::Row& row, PyObject* words, PyObject* fields) {
    const Ref held(rows_lookup(fields, row.names[0])), fast(PySequence_Fast(held.object, "expected a list"));
    const Py_ssize_t count = PySequence_Fast_GET_SIZE(fast.object), first = (Py_ssize_t)(row.at / 4);
    while (PyList_GET_SIZE(words) < first + count) {
        const Ref zero(PyLong_FromLong(0));
        if (PyList_Append(words, zero.object) < 0) throw Raised{};
    }
    for (Py_ssize_t at = 0; at < count; ++at) {
        PyObject* item = item_of(fast, at);
        rows_set(words, first + at, row.kind == R_FLOATS ? (int64_t)raw(rows_single(item)) : whole(item));
    }
}

PyObject* rows_apply(RowsObject* self, PyObject* args) {
    PyObject *words, *fields;
    int cleared;
    if (!PyArg_ParseTuple(args, "O!O!p", &PyList_Type, &words, &PyDict_Type, &fields, &cleared)) return nullptr;
    return guarded(PyExc_ValueError, [&]() -> PyObject* {
        const RowsState& s = *self->state;
        for (size_t at = 0; cleared && at < s.rows.size(); ++at) rows_set(words, s.rows[at].at / 4, 0);
        for (const RowsState::Row& row : s.rows) {
            if (row.kind == R_FLOATS || row.kind == R_WORDS) {
                rows_listed(row, words, fields);
                continue;
            }
            const int64_t value = rows_word(row, fields);
            rows_set(words, row.at / 4, row.whole ? value : rows_get(words, row.at / 4) | value);
        }
        Py_RETURN_NONE;
    });
}

PyMethodDef rows_methods[] = {{"apply", (PyCFunction)rows_apply, METH_VARARGS, nullptr},
                              {nullptr, nullptr, 0, nullptr}};

PyMethodDef module_methods[] = {{"direction", module_direction, METH_VARARGS, nullptr},
                                {"cast", module_cast, METH_VARARGS, nullptr},
                                {"sample", module_sample, METH_VARARGS, nullptr},
                                {"rotation", module_rotation, METH_VARARGS, nullptr},
                                {"angles", module_angles, METH_VARARGS, nullptr},
                                {"inverse", module_inverse, METH_VARARGS, nullptr},
                                {"fluid_plane", module_fluid_plane, METH_VARARGS, nullptr},
                                {nullptr, nullptr, 0, nullptr}};

PyModuleDef module_def = {PyModuleDef_HEAD_INIT, "fastparticles", nullptr, -1, module_methods};

}  // namespace

PyMODINIT_FUNC PyInit_fastparticles() {
    if (!crt_loaded()) {
        PyErr_SetString(PyExc_ImportError, "ucrtbase lacks the float functions the particle motion calls");
        return nullptr;
    }
    motion_type.tp_name = "fastparticles.Motion";
    motion_type.tp_basicsize = sizeof(Motion);
    motion_type.tp_flags = Py_TPFLAGS_DEFAULT;
    motion_type.tp_new = motion_new;
    motion_type.tp_dealloc = (destructor)motion_dealloc;
    motion_type.tp_methods = motion_methods;
    solid_type.tp_name = "fastparticles.Solid";
    solid_type.tp_basicsize = sizeof(SolidObject);
    solid_type.tp_flags = Py_TPFLAGS_DEFAULT;
    solid_type.tp_new = solid_new;
    solid_type.tp_dealloc = (destructor)solid_dealloc;
    solid_type.tp_methods = solid_methods;
    parts_type.tp_name = "fastparticles.Parts";
    parts_type.tp_basicsize = sizeof(PartsObject);
    parts_type.tp_flags = Py_TPFLAGS_DEFAULT;
    parts_type.tp_new = parts_new;
    parts_type.tp_dealloc = (destructor)parts_dealloc;
    parts_type.tp_methods = parts_methods;
    materials_type.tp_name = "fastparticles.Materials";
    materials_type.tp_basicsize = sizeof(MaterialsObject);
    materials_type.tp_flags = Py_TPFLAGS_DEFAULT;
    materials_type.tp_new = materials_new;
    materials_type.tp_dealloc = (destructor)materials_dealloc;
    materials_type.tp_methods = materials_methods;
    constant_type.tp_name = "fastparticles.Constant";
    constant_type.tp_basicsize = sizeof(ConstantObject);
    constant_type.tp_flags = Py_TPFLAGS_DEFAULT;
    constant_type.tp_new = constant_new;
    constant_type.tp_dealloc = (destructor)constant_dealloc;
    constant_type.tp_methods = constant_methods;
    rows_type.tp_name = "fastparticles.Rows";
    rows_type.tp_basicsize = sizeof(RowsObject);
    rows_type.tp_flags = Py_TPFLAGS_DEFAULT;
    rows_type.tp_new = rows_new;
    rows_type.tp_dealloc = (destructor)rows_dealloc;
    rows_type.tp_methods = rows_methods;
    if (PyType_Ready(&motion_type) < 0 || PyType_Ready(&solid_type) < 0 || PyType_Ready(&parts_type) < 0 ||
        PyType_Ready(&materials_type) < 0 || PyType_Ready(&constant_type) < 0 ||
        PyType_Ready(&rows_type) < 0)
        return nullptr;
    PyObject* module = PyModule_Create(&module_def);
    if (!module) return nullptr;
    Py_INCREF(&rows_type);
    if (PyModule_AddObject(module, "Rows", (PyObject*)&rows_type) < 0) {
        Py_DECREF(&rows_type);
        Py_DECREF(module);
        return nullptr;
    }
    Py_INCREF(&constant_type);
    if (PyModule_AddObject(module, "Constant", (PyObject*)&constant_type) < 0) {
        Py_DECREF(&constant_type);
        Py_DECREF(module);
        return nullptr;
    }
    Py_INCREF(&materials_type);
    if (PyModule_AddObject(module, "Materials", (PyObject*)&materials_type) < 0) {
        Py_DECREF(&materials_type);
        Py_DECREF(module);
        return nullptr;
    }
    Py_INCREF(&parts_type);
    if (PyModule_AddObject(module, "Parts", (PyObject*)&parts_type) < 0) {
        Py_DECREF(&parts_type);
        Py_DECREF(module);
        return nullptr;
    }
    Py_INCREF(&solid_type);
    if (PyModule_AddObject(module, "Solid", (PyObject*)&solid_type) < 0) {
        Py_DECREF(&solid_type);
        Py_DECREF(module);
        return nullptr;
    }
    Py_INCREF(&motion_type);
    if (PyModule_AddObject(module, "Motion", (PyObject*)&motion_type) < 0) {
        Py_DECREF(&motion_type);
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
