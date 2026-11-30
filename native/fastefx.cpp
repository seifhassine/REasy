#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

enum : int64_t { APPEAR = 1, ENDLESS, KEEP, HOLD, LATE, VANISH, DEAD };
enum { APPEARING, KEEPING, VANISHING, HOLDING };

struct View {
    Py_buffer view{};
    Py_ssize_t count = 0;
    bool held = false;

    View() = default;
    View(const View&) = delete;
    ~View() {
        if (held) PyBuffer_Release(&view);
    }
    template <typename T>
    T* get(PyObject* object, const char* kinds, bool writable) {
        if (PyObject_GetBuffer(object, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0)) < 0)
            return nullptr;
        held = true;
        count = view.len / std::max<Py_ssize_t>(view.itemsize, 1);
        if (view.itemsize != (Py_ssize_t)sizeof(T) || std::strlen(view.format) != 1
            || !std::strchr(kinds, *view.format)) {
            PyErr_Format(PyExc_TypeError, "expected an array of format %s, got %s", kinds, view.format);
            return nullptr;
        }
        return static_cast<T*>(view.buf);
    }
    template <typename T>
    T* member(PyObject* owner, const char* name, const char* kinds) {
        PyObject* value = PyObject_GetAttrString(owner, name);
        T* data = value ? get<T>(value, kinds, true) : nullptr;
        Py_XDECREF(value);
        return data;
    }
    Py_ssize_t size() const { return count; }
};

uint32_t wang(uint32_t value) {
    value = (value ^ 61u) ^ (value >> 16);
    value *= 9u;
    value ^= value >> 4;
    value *= 0x27D4EB2Du;
    return value ^ (value >> 15);
}

uint32_t draw(uint32_t& h, uint32_t& c) { return h = wang(h + c++); }

int64_t near(uint32_t word, const std::array<int64_t, 2>& pair) {
    const float scaled = (float)word * 0x1p-32f * (float)pair[1];
    return (int64_t)(((float)pair[0] + 0.5f) + scaled);
}

int64_t far(uint32_t word, const std::array<int64_t, 2>& pair) {
    const float scaled = (float)word * 0x1p-32f * (float)pair[1];
    return (int64_t)((scaled + (float)pair[0]) + 0.5f);
}

int64_t integer(PyObject* value) {
    const int64_t result = value ? PyLong_AsLongLong(value) : 0;
    Py_XDECREF(value);
    return result;
}

template <typename T, size_t N>
bool rows(PyObject* sequence, std::vector<std::array<T, N>>& out) {
    PyObject* fast = PySequence_Fast(sequence, "expected a sequence of rows");
    if (!fast) return false;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast) && !PyErr_Occurred(); ++i) {
        PyObject* row = PySequence_Fast(PySequence_Fast_GET_ITEM(fast, i), "expected a row");
        if (row && PySequence_Fast_GET_SIZE(row) != (Py_ssize_t)N) PyErr_SetString(PyExc_ValueError, "a row's size");
        std::array<T, N>& values = out.emplace_back();
        for (size_t k = 0; row && k < N && !PyErr_Occurred(); ++k) {
            PyObject* item = PySequence_Fast_GET_ITEM(row, (Py_ssize_t)k);
            if constexpr (std::is_same_v<T, float>) values[k] = (float)PyFloat_AsDouble(item);
            else values[k] = PyLong_AsLongLong(item);
        }
        Py_XDECREF(row);
    }
    Py_DECREF(fast);
    return !PyErr_Occurred();
}

bool within(const int64_t* at, Py_ssize_t count, Py_ssize_t capacity) {
    for (Py_ssize_t k = 0; k < count; ++k)
        if (at[k] < 0 || at[k] >= capacity) {
            PyErr_Format(PyExc_IndexError, "slot %lld outside %zd", (long long)at[k], capacity);
            return false;
        }
    return true;
}

bool sized(bool same) {
    if (!same) PyErr_SetString(PyExc_ValueError, "arrays of different lengths");
    return same;
}

PyObject* empty(Py_ssize_t size, const char* dtype) {
    static PyObject* make = nullptr;
    if (!make) {
        PyObject* numpy = PyImport_ImportModule("numpy");
        make = numpy ? PyObject_GetAttrString(numpy, "empty") : nullptr;
        Py_XDECREF(numpy);
    }
    return make ? PyObject_CallFunction(make, "ns", size, dtype) : nullptr;
}

PyObject* listed(const std::vector<int64_t>& values) {
    PyObject* array = empty((Py_ssize_t)values.size(), "int64");
    View view;
    int64_t* data = array ? view.get<int64_t>(array, "q", true) : nullptr;
    if (!data) Py_CLEAR(array);
    else std::copy(values.begin(), values.end(), data);
    return array;
}

int64_t wrapped(int64_t value) {
    value &= 0xFFFFFFFFLL;
    return value & 0x80000000LL ? value - (1LL << 32) : value;
}

struct Machine {
    View views[3];
    int64_t *stage = nullptr, *length = nullptr, *left = nullptr;
    Py_ssize_t capacity = 0;
    std::vector<std::array<int64_t, 2>> pairs;
    int64_t kind = 0, endless = 0;

    bool read(PyObject* owner) {
        stage = views[0].member<int64_t>(owner, "stage", "q");
        length = stage ? views[1].member<int64_t>(owner, "length", "q") : nullptr;
        left = length ? views[2].member<int64_t>(owner, "left", "q") : nullptr;
        PyObject* record = left ? PyObject_GetAttrString(owner, "record") : nullptr;
        const bool got = record && rows(record, pairs);
        Py_XDECREF(record);
        if (!got || !sized(pairs.size() == 4)) return false;
        capacity = std::min({views[0].size(), views[1].size(), views[2].size()});
        kind = integer(PyObject_GetAttrString(owner, "kind"));
        PyObject* rules = PyObject_GetAttrString(owner, "rules");
        endless = rules ? integer(PyMapping_GetItemString(rules, "endless")) : 0;
        Py_XDECREF(rules);
        return !PyErr_Occurred();
    }
    void enter(int64_t slot, int64_t value, int64_t frames) { stage[slot] = value, length[slot] = left[slot] = frames; }
    int64_t lasting(uint32_t& h, uint32_t& c, int pair) { return near(draw(h, c), pairs[pair]); }
    bool ended(int64_t slot, int64_t value) const { return stage[slot] == value && left[slot] == 0; }
    bool held() const { return kind == 3 || kind == 4; }
    bool open() const { return held() && pairs[HOLDING][0] == 0 && pairs[HOLDING][1] == 0; }
    void mask(int64_t slot) { length[slot] &= 0x3FFF, left[slot] &= 0x3FFF; }
    bool drawn(int64_t slot, uint32_t& h, uint32_t& c, int pair, int64_t value) {
        const int64_t frames = lasting(h, c, pair);
        if (frames >= 1) enter(slot, value, frames);
        return frames >= 1;
    }
    void begin(int64_t slot, uint32_t& h, uint32_t& c) {
        if (drawn(slot, h, c, APPEARING, APPEAR)) return;
        if (kind == 1) return enter(slot, ENDLESS, endless);
        if (drawn(slot, h, c, KEEPING, KEEP)) return;
        if (kind == 2 || open()) return enter(slot, HOLD, endless);
        if (held() && (drawn(slot, h, c, HOLDING, HOLD) || (kind == 4 && drawn(slot, h, c, KEEPING, LATE)))) return;
        const int64_t frames = far(draw(h, c), pairs[VANISHING]);
        enter(slot, frames >= 1 ? VANISH : DEAD, frames);
    }
    void step(int64_t slot, uint32_t& h, uint32_t& c, int64_t frames, bool released) {
        if (ended(slot, APPEAR)) kind == 1 ? enter(slot, ENDLESS, endless) : enter(slot, KEEP, lasting(h, c, KEEPING));
        if (ended(slot, KEEP)) enter(slot, HOLD, kind == 2 || open() ? endless : held() ? lasting(h, c, HOLDING) : 0);
        if (stage[slot] == HOLD && (released || left[slot] == 0))
            kind == 4 ? enter(slot, LATE, lasting(h, c, KEEPING)) : enter(slot, VANISH, lasting(h, c, VANISHING));
        if (ended(slot, LATE)) enter(slot, VANISH, lasting(h, c, VANISHING));
        if (ended(slot, VANISH)) stage[slot] = DEAD;
        if (left[slot] < endless) left[slot] -= std::min(left[slot], frames);
    }
};

PyObject* draws(PyObject*, PyObject* args) {
    PyObject *hs, *cs, *index;
    long long count;
    if (!PyArg_ParseTuple(args, "OOOL", &hs, &cs, &index, &count)) return nullptr;
    View hv, cv, iv;
    uint32_t* h = hv.get<uint32_t>(hs, "IL", true);
    uint32_t* c = h ? cv.get<uint32_t>(cs, "IL", true) : nullptr;
    const int64_t* at = c ? iv.get<int64_t>(index, "q", false) : nullptr;
    const Py_ssize_t n = iv.size();
    if (!at || !sized(hv.size() == cv.size()) || !within(at, n, hv.size())) return nullptr;
    for (Py_ssize_t k = 0; k < n; ++k)
        for (long long i = 0; i < count; ++i) draw(h[at[k]], c[at[k]]);
    Py_RETURN_NONE;
}

PyObject* begin(PyObject*, PyObject* args) {
    PyObject *owner, *index, *hs, *cs;
    if (!PyArg_ParseTuple(args, "OOOO", &owner, &index, &hs, &cs)) return nullptr;
    Machine machine;
    View iv, hv, cv;
    const int64_t* at = iv.get<int64_t>(index, "q", false);
    uint32_t* h = at ? hv.get<uint32_t>(hs, "IL", true) : nullptr;
    uint32_t* c = h ? cv.get<uint32_t>(cs, "IL", true) : nullptr;
    const Py_ssize_t n = iv.size();
    if (!c || !machine.read(owner) || !sized(hv.size() == n && cv.size() == n) || !within(at, n, machine.capacity))
        return nullptr;
    for (Py_ssize_t k = 0; k < n; ++k) {
        machine.begin(at[k], h[k], c[k]);
        machine.mask(at[k]);
    }
    Py_RETURN_NONE;
}

PyObject* step(PyObject*, PyObject* args) {
    PyObject *owner, *index, *hs, *cs, *frames, *released;
    if (!PyArg_ParseTuple(args, "OOOOOO", &owner, &index, &hs, &cs, &frames, &released)) return nullptr;
    Machine machine;
    View iv, hv, cv, fv, rv;
    const int64_t* at = iv.get<int64_t>(index, "q", false);
    uint32_t* h = at ? hv.get<uint32_t>(hs, "IL", true) : nullptr;
    uint32_t* c = h ? cv.get<uint32_t>(cs, "IL", true) : nullptr;
    const int64_t* f = c ? fv.get<int64_t>(frames, "q", false) : nullptr;
    const bool each = !PyBool_Check(released);
    const bool* r = f && each ? rv.get<bool>(released, "?", false) : nullptr;
    const Py_ssize_t n = iv.size();
    if (!f || (each && !r) || !machine.read(owner) || !sized(fv.size() == n && (!each || rv.size() == n))
        || !sized(hv.size() == cv.size()) || !within(at, n, std::min(machine.capacity, hv.size())))
        return nullptr;
    for (Py_ssize_t k = 0; k < n; ++k) {
        machine.step(at[k], h[at[k]], c[at[k]], f[k], each ? r[k] : released == Py_True);
        machine.mask(at[k]);
    }
    Py_RETURN_NONE;
}

struct Late {
    std::vector<std::array<float, 2>> waits;
    std::vector<std::pair<int64_t, std::vector<Py_ssize_t>>> terms;
};

bool read_late(PyObject* late, std::vector<Late>& steps) {
    PyObject* fast = PySequence_Fast(late, "expected a sequence of late steps");
    for (Py_ssize_t i = 0; fast && i < PySequence_Fast_GET_SIZE(fast) && !PyErr_Occurred(); ++i) {
        Late& step = steps.emplace_back();
        PyObject *waits, *terms;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(fast, i), "OO", &waits, &terms) || !rows(waits, step.waits))
            break;
        PyObject* listed = PySequence_Fast(terms, "expected a sequence of terms");
        for (Py_ssize_t t = 0; listed && t < PySequence_Fast_GET_SIZE(listed) && !PyErr_Occurred(); ++t) {
            PyObject *count, *needs;
            if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(listed, t), "OO", &count, &needs)) break;
            auto& [times, at] = step.terms.emplace_back(PyLong_AsLongLong(count), std::vector<Py_ssize_t>{});
            PyObject* waited = PySequence_Fast(needs, "expected a sequence of waits");
            for (Py_ssize_t k = 0; waited && k < PySequence_Fast_GET_SIZE(waited); ++k)
                at.push_back(PyLong_AsSsize_t(PySequence_Fast_GET_ITEM(waited, k)));
            Py_XDECREF(waited);
            if (std::any_of(at.begin(), at.end(), [&](Py_ssize_t wait) {
                    return wait < 0 || wait >= (Py_ssize_t)step.waits.size();
                }))
                PyErr_SetString(PyExc_IndexError, "a term waits on a draw its step does not make");
        }
        Py_XDECREF(listed);
    }
    Py_XDECREF(fast);
    return fast && !PyErr_Occurred();
}

PyObject* lately(PyObject*, PyObject* args) {
    PyObject *hs, *cs, *late;
    if (!PyArg_ParseTuple(args, "OOO", &hs, &cs, &late)) return nullptr;
    View hv, cv;
    std::vector<Late> steps;
    uint32_t* h = hv.get<uint32_t>(hs, "IL", true);
    uint32_t* c = h ? cv.get<uint32_t>(cs, "IL", true) : nullptr;
    if (!c || !sized(hv.size() == cv.size()) || !read_late(late, steps)) return nullptr;
    std::vector<char> nows;
    const Py_ssize_t n = hv.size();
    for (Py_ssize_t k = 0; k < n; ++k)
        for (const Late& step : steps) {
            nows.clear();
            for (const auto& [base, span] : step.waits)
                nows.push_back((base == 0 && span == 0)
                               || std::floor(((float)draw(h[k], c[k]) * 0x1p-31f - 1.0f) * span + base) <= 0);
            int64_t count = 0;
            for (const auto& [times, at] : step.terms)
                count += std::all_of(at.begin(), at.end(), [&](Py_ssize_t wait) { return nows[wait]; }) ? times : 0;
            for (int64_t i = 0; i < count; ++i) draw(h[k], c[k]);
        }
    Py_RETURN_NONE;
}

PyObject* ends(PyObject*, PyObject* args) {
    PyObject *table, *index, *hs, *cs, *record;
    if (!PyArg_ParseTuple(args, "OOOOO", &table, &index, &hs, &cs, &record)) return nullptr;
    View tv, iv, hv, cv;
    std::vector<std::array<float, 2>> pairs;
    float* end = tv.get<float>(table, "f", true);
    const int64_t* at = end ? iv.get<int64_t>(index, "q", false) : nullptr;
    uint32_t* h = at ? hv.get<uint32_t>(hs, "IL", true) : nullptr;
    uint32_t* c = h ? cv.get<uint32_t>(cs, "IL", true) : nullptr;
    if (!c || !rows(record, pairs) || !sized(tv.view.ndim == 2 && (Py_ssize_t)pairs.size() <= tv.view.shape[0])
        || !sized(hv.size() == iv.size() && cv.size() == iv.size()) || !within(at, iv.size(), tv.view.shape[1]))
        return nullptr;
    const Py_ssize_t size = tv.view.shape[1], n = iv.size();
    for (Py_ssize_t k = 0; k < n; ++k) {
        float sum = 0.0f;
        for (size_t stage = 0; stage < pairs.size(); ++stage) {
            const auto& [low, high] = pairs[stage];
            const float value = (float)draw(h[k], c[k]) * 0x1p-32f * (high - low) + low;
            sum = stage ? value + sum : value;
            end[stage * size + at[k]] = sum;
        }
    }
    Py_RETURN_NONE;
}

PyObject* claim(PyObject*, PyObject* args) {
    PyObject *alives, *stucks, *blocks;
    long long head, count, capacity, reach, limit;
    int dead;
    if (!PyArg_ParseTuple(args, "OOOLLLLpL", &alives, &stucks, &blocks, &head, &count, &capacity, &reach, &dead,
                          &limit))
        return nullptr;
    View av, sv, bv;
    const bool* alive = av.get<bool>(alives, "?", false);
    const bool* stuck = alive ? sv.get<bool>(stucks, "?", false) : nullptr;
    const bool* blocked = stuck && blocks != Py_None ? bv.get<bool>(blocks, "?", false) : nullptr;
    if (!stuck || (blocks != Py_None && !blocked)
        || !sized(sv.size() == av.size() && (!blocked || bv.size() == av.size()) && reach <= av.size()))
        return nullptr;
    const long long end = wrapped(head + count), top = std::min(end, capacity), rest = std::min(end - top, capacity);
    std::vector<int64_t> free, order;
    long long taken = 0;
    for (long long slot = 0; slot < reach; ++slot) {
        const bool held = head != 0xFFFFFFFFLL && ((head <= slot && slot < (top & 0xFFFFFFFFLL)) || slot < rest);
        if (!held && !(dead && slot < capacity && !alive[slot] && !stuck[slot] && !(blocked && blocked[slot])))
            continue;
        if (held || taken < limit) free.push_back(slot), order.push_back(taken);
        ++taken;
    }
    PyObject* first = listed(free);
    PyObject* second = first ? listed(order) : nullptr;
    if (!second) Py_CLEAR(first);
    return second ? Py_BuildValue("(NNL)", first, second, taken) : nullptr;
}

PyObject* olds(PyObject*, PyObject* args) {
    PyObject *alives, *news;
    Py_ssize_t reach;
    if (!PyArg_ParseTuple(args, "OOn", &alives, &news, &reach)) return nullptr;
    View av, nv;
    const bool* alive = av.get<bool>(alives, "?", false);
    bool* fresh = alive ? nv.get<bool>(news, "?", true) : nullptr;
    if (!fresh || !sized(nv.size() == av.size())) return nullptr;
    std::vector<int64_t> live, old;
    const Py_ssize_t end = std::min(reach, av.size());
    for (Py_ssize_t slot = 0; slot < end; ++slot)
        if (alive[slot]) {
            live.push_back(slot);
            if (!fresh[slot]) old.push_back(slot);
            fresh[slot] = false;
        }
    PyObject* first = listed(live);
    PyObject* second = first ? listed(old) : nullptr;
    if (!second) Py_CLEAR(first);
    return second ? Py_BuildValue("(NN)", first, second) : nullptr;
}

PyObject* tally(PyObject*, PyObject* args) {
    PyObject *alives, *stages, *dying;
    Py_ssize_t reach;
    long long active;
    int lifeless;
    if (!PyArg_ParseTuple(args, "OOOnLp", &alives, &stages, &dying, &reach, &active, &lifeless)) return nullptr;
    View av, sv, dv;
    bool* alive = av.get<bool>(alives, "?", true);
    const int64_t* stage = alive ? sv.get<int64_t>(stages, "q", false) : nullptr;
    const int64_t* at = stage ? dv.get<int64_t>(dying, "q", false) : nullptr;
    if (!at || !sized(sv.size() == av.size()) || !within(at, dv.size(), av.size())) return nullptr;
    const Py_ssize_t n = dv.size(), end = std::min(reach, av.size());
    for (Py_ssize_t k = 0; k < n; ++k) alive[at[k]] = false;
    long long counts[3]{};
    for (Py_ssize_t slot = 0; slot < end; ++slot)
        if (alive[slot]) {
            active = std::max(active, (long long)slot + 1);
            counts[0] += stage[slot] == APPEAR;
            counts[1] += lifeless || (stage[slot] >= ENDLESS && stage[slot] <= LATE);
            counts[2] += stage[slot] == VANISH;
        }
    return Py_BuildValue("(LLLL)", active, counts[0], counts[1], counts[2]);
}

PyObject* age(PyObject*, PyObject* args) {
    PyObject *alives, *news, *times, *table;
    double delta;
    if (!PyArg_ParseTuple(args, "OOOOd", &alives, &news, &times, &table, &delta)) return nullptr;
    View av, nv, tv, ev, dv;
    const bool* alive = av.get<bool>(alives, "?", false);
    const bool* fresh = alive ? nv.get<bool>(news, "?", false) : nullptr;
    float* time = fresh ? tv.get<float>(times, "f", true) : nullptr;
    const float* end = time ? ev.get<float>(table, "f", false) : nullptr;
    const Py_ssize_t size = av.size();
    if (!end || !sized(nv.size() == size && tv.size() == size && ev.view.ndim == 2 && ev.view.shape[0] == 3
                       && ev.view.shape[1] == size))
        return nullptr;
    PyObject* ended = empty(size, "bool");
    bool* out = ended ? dv.get<bool>(ended, "?", true) : nullptr;
    if (!out) {
        Py_XDECREF(ended);
        return nullptr;
    }
    std::vector<int64_t> moving;
    for (Py_ssize_t slot = 0; slot < size; ++slot) {
        out[slot] = alive[slot] && !fresh[slot];
        if (!out[slot]) continue;
        time[slot] += (float)delta;
        moving.push_back(slot);
        out[slot] = time[slot] > end[2 * size + slot];
    }
    PyObject* first = listed(moving);
    if (!first) Py_CLEAR(ended);
    return first ? Py_BuildValue("(NN)", first, ended) : nullptr;
}

PyObject* aged(PyObject*, PyObject* args) {
    PyObject *alives, *news, *endings, *times, *table;
    if (!PyArg_ParseTuple(args, "OOOOO", &alives, &news, &endings, &times, &table)) return nullptr;
    View av, nv, dv, tv, ev;
    bool* alive = av.get<bool>(alives, "?", true);
    bool* fresh = alive ? nv.get<bool>(news, "?", true) : nullptr;
    const bool* ended = fresh ? dv.get<bool>(endings, "?", false) : nullptr;
    const float* time = ended ? tv.get<float>(times, "f", false) : nullptr;
    const float* end = time ? ev.get<float>(table, "f", false) : nullptr;
    const Py_ssize_t size = av.size();
    if (!end || !sized(nv.size() == size && dv.size() == size && tv.size() == size && ev.view.ndim == 2
                       && ev.view.shape[0] == 3 && ev.view.shape[1] == size))
        return nullptr;
    long long counts[3]{};
    for (Py_ssize_t slot = 0; slot < size; ++slot) {
        alive[slot] = alive[slot] && !ended[slot], fresh[slot] = false;
        if (!alive[slot]) continue;
        const bool appeared = time[slot] > end[slot], kept = time[slot] > end[size + slot];
        counts[0] += !appeared, counts[1] += appeared && !kept, counts[2] += kept;
    }
    return Py_BuildValue("[LLL]", counts[0], counts[1], counts[2]);
}

namespace part {
enum { REMAINING, APPEAR, KEEP, TOTAL, HOLD, LINGER, STATE, EVENT, SHOWN, AGED, ALIVE, RELEASE, FADE, COUNT };
const char* const NAMES[COUNT] = {"remaining", "appear", "keep",  "total", "hold",    "linger", "state",
                                  "event",     "shown",  "aged",  "alive", "release", "fade"};
}  // namespace part

namespace stage {
enum { INITIALIZE, APPEAR, KEEP, HOLDING, VANISH, TERMINATE, COUNT };
const char* const NAMES[COUNT] = {"initialize", "appear", "keep", "holding", "vanish", "terminate"};
}  // namespace stage

struct Raised {};

struct Life {
    PyObject_HEAD
    PyTypeObject* particles;
    Py_ssize_t offsets[part::COUNT];
    long long kind, finish_keep, self_timer, keep_hold, forever, held, states[stage::COUNT], events[stage::COUNT];
    unsigned long long opaque;
    char node, linger_counts, player_release, waiting;
    float timer;
};

struct Particle {
    PyObject* object;
    const Py_ssize_t* offsets;

    PyObject*& slot(int name) const {
        return *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(object) + offsets[name]);
    }
    PyObject* held(int name) const {
        if (slot(name)) return slot(name);
        PyErr_SetString(PyExc_AttributeError, part::NAMES[name]);
        throw Raised();
    }
    long long whole(int name) const {
        const long long read = PyLong_AsLongLong(held(name));
        if (read == -1 && PyErr_Occurred()) throw Raised();
        return read;
    }
    bool truth(int name) const {
        const int read = PyObject_IsTrue(held(name));
        if (read < 0) throw Raised();
        return read > 0;
    }
    void put(int name, PyObject* fresh) const {
        if (!fresh) throw Raised();
        PyObject* before = slot(name);
        slot(name) = fresh;
        Py_XDECREF(before);
    }
    void whole(int name, long long value) const { put(name, PyLong_FromLongLong(value)); }
    void flag(int name, bool value) const { put(name, Py_NewRef(value ? Py_True : Py_False)); }
    void shown(long long first, long long second) const {
        put(part::SHOWN, Py_BuildValue("(LLi)", first, second, 255));
    }
};

long long as_short(long long value) { return (int16_t)(uint16_t)(value & 0xFFFF); }

void entered(Life* life, const Particle& particle, long long state) {
    const long long before = particle.whole(part::STATE);
    if (before == state) return;
    long long event = life->held;
    if (state != life->states[stage::HOLDING] || before != life->states[stage::KEEP]) {
        int found = stage::COUNT - 1;
        while (found >= 0 && life->states[found] != state) --found;
        if (found < 0) {
            PyErr_Format(PyExc_KeyError, "%lld", state);
            throw Raised();
        }
        event = life->events[found];
    }
    particle.whole(part::EVENT, event);
    particle.whole(part::STATE, state);
}

void settled(Life* life, const Particle& particle) {
    if (particle.whole(part::HOLD) >= 1 || particle.whole(part::REMAINING) >= 1) return;
    particle.flag(part::ALIVE, false);
    entered(life, particle, life->states[stage::TERMINATE]);
}

void held_on(Life* life, const Particle& particle, long long total, long long frames, bool finishing) {
    entered(life, particle, life->states[stage::HOLDING]);
    particle.shown(1, 1);
    particle.whole(part::REMAINING, as_short(total - particle.whole(part::KEEP)));
    long long hold = particle.whole(part::HOLD);
    if (hold < 1) {
        particle.whole(part::LINGER, as_short(particle.whole(part::LINGER) - frames));
        return;
    }
    if (finishing || hold != life->forever) {
        hold = finishing ? 0 : as_short(hold - frames);
        particle.whole(part::HOLD, hold);
    }
    if (life->kind == life->finish_keep && hold < 1)
        particle.whole(part::LINGER, as_short(particle.whole(part::KEEP) - particle.whole(part::APPEAR)));
}

void staged(Life* life, const Particle& particle, long long total, long long frames, bool finishing, bool ending) {
    const long long kind = life->kind, finish = life->finish_keep, remaining = particle.whole(part::REMAINING);
    const long long elapsed = (total - remaining) & 0xFFFF;
    const long long appear = particle.whole(part::APPEAR) & 0xFFFF, keep = particle.whole(part::KEEP) & 0xFFFF;
    if (kind > finish) {
        particle.shown(0, 1);
    } else if (elapsed < appear) {
        entered(life, particle, life->states[stage::APPEAR]);
        particle.shown(elapsed, appear);
    } else if (elapsed < keep) {
        entered(life, particle, life->states[stage::KEEP]);
        particle.shown(1, 1);
        if (kind != finish || !ending) return;
        particle.whole(part::REMAINING, as_short(total - keep));
        particle.whole(part::HOLD, 0);
        particle.whole(part::LINGER, as_short(keep - appear));
    } else if (kind != life->self_timer
               && (particle.whole(part::HOLD) > 0 || (kind == finish && particle.whole(part::LINGER) > 0))) {
        held_on(life, particle, total, frames, life->player_release ? ending : finishing);
    } else if (kind == life->keep_hold ? remaining < total : elapsed < total) {
        if (life->node) {
            life->waiting = true;
            return;
        }
        entered(life, particle, life->states[stage::VANISH]);
        particle.shown((total - elapsed) & 0xFFFF, (total - keep) & 0xFFFF);
    }
}

void stepped(Life* life, const Particle& particle, long long frames, PyObject* delta, bool finishing, bool ending) {
    if (particle.truth(part::RELEASE)) {
        particle.whole(part::HOLD, 0);
        particle.flag(part::RELEASE, false);
    }
    if (particle.truth(part::FADE)) {
        particle.whole(part::REMAINING, std::min(particle.whole(part::REMAINING),
                                                 as_short(particle.whole(part::TOTAL) - particle.whole(part::KEEP))));
        particle.whole(part::HOLD, 0);
        particle.whole(part::LINGER, 0);
        particle.flag(part::FADE, false);
    }
    if (life->kind != life->finish_keep || particle.whole(part::LINGER) <= 0 || life->linger_counts)
        particle.whole(part::REMAINING, as_short(particle.whole(part::REMAINING) - frames));
    const long long total = particle.whole(part::TOTAL) & 0xFFFF;
    if (particle.whole(part::REMAINING) >= 1 || particle.whole(part::HOLD) >= 1)
        staged(life, particle, total, frames, finishing, ending);
    else if (life->node)
        life->waiting = true;
    else
        particle.shown(0, 1);
    particle.flag(part::AGED, true);
    if (!life->node) {
        settled(life, particle);
    } else if (life->waiting) {
        const double passed = PyFloat_AsDouble(delta);
        if (passed == -1.0 && PyErr_Occurred()) throw Raised();
        life->timer = life->timer - (float)passed;
        if (0.0f > life->timer) {
            particle.flag(part::ALIVE, false);
            entered(life, particle, life->states[stage::TERMINATE]);
        }
    }
    if (!particle.truth(part::ALIVE)) return;
    const long long state = particle.whole(part::STATE);
    if (state >= 0 && state < 64 && life->opaque >> state & 1) particle.shown(1, 1);
}

Particle particle_of(Life* life, PyObject* object) {
    if (!life->particles || !PyObject_TypeCheck(object, life->particles)) {
        PyErr_SetString(PyExc_TypeError, "a particle of the life's record type is needed");
        throw Raised();
    }
    return Particle{object, life->offsets};
}

long long count_of(PyObject* value) {
    const long long read = PyLong_AsLongLong(value);
    if (read == -1 && PyErr_Occurred()) throw Raised();
    return read;
}

bool truth_of(PyObject* value) {
    const int read = PyObject_IsTrue(value);
    if (read < 0) throw Raised();
    return read > 0;
}

PyObject* life_step(PyObject* self, PyObject* const* args, Py_ssize_t count) {
    if (count < 3 || count > 5) {
        PyErr_SetString(PyExc_TypeError, "step(particle, frames, delta, finishing=False, ending=False)");
        return nullptr;
    }
    try {
        Life* life = (Life*)self;
        stepped(life, particle_of(life, args[0]), count_of(args[1]), args[2], count > 3 && truth_of(args[3]),
                count > 4 && truth_of(args[4]));
    } catch (const Raised&) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* life_enter(PyObject* self, PyObject* const* args, Py_ssize_t count) {
    if (count != 2) {
        PyErr_SetString(PyExc_TypeError, "enter(particle, state)");
        return nullptr;
    }
    try {
        Life* life = (Life*)self;
        entered(life, particle_of(life, args[0]), count_of(args[1]));
    } catch (const Raised&) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* life_settle(PyObject* self, PyObject* particle) {
    try {
        Life* life = (Life*)self;
        settled(life, particle_of(life, particle));
    } catch (const Raised&) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

struct Ref {
    PyObject* object;

    explicit Ref(PyObject* held) : object(held) {
        if (!held) throw Raised();
    }
    Ref(const Ref&) = delete;
    ~Ref() { Py_DECREF(object); }
};

long long number(PyObject* table, const char* name) {
    Ref found(PyMapping_GetItemString(table, name));
    return count_of(found.object);
}

void life_slots(Life* life, PyObject* type) {
    for (int at = 0; at < part::COUNT; ++at) {
        Ref found(PyObject_GetAttrString(type, part::NAMES[at]));
        const PyMemberDef* member = Py_TYPE(found.object) == &PyMemberDescr_Type
                                        ? ((PyMemberDescrObject*)found.object)->d_member
                                        : nullptr;
        if (!member || member->type != Py_T_OBJECT_EX) {
            PyErr_Format(PyExc_TypeError, "%s is not a slot of the particle record", part::NAMES[at]);
            throw Raised();
        }
        life->offsets[at] = member->offset;
    }
}

void life_rules(Life* life, PyObject* rules) {
    Ref kinds(PyMapping_GetItemString(rules, "kinds")), states(PyMapping_GetItemString(rules, "states"));
    Ref events(PyMapping_GetItemString(rules, "events"));
    life->finish_keep = number(kinds.object, "finish_keep");
    life->self_timer = number(kinds.object, "self_timer");
    life->keep_hold = number(kinds.object, "keep_hold");
    life->forever = number(rules, "forever");
    life->held = number(events.object, "held");
    for (int at = 0; at < stage::COUNT; ++at) {
        life->states[at] = number(states.object, stage::NAMES[at]);
        life->events[at] = number(events.object, stage::NAMES[at]);
    }
    life->linger_counts = PyMapping_HasKeyString(rules, "linger_counts") != 0;
    life->player_release = PyMapping_HasKeyString(rules, "player_release") != 0;
}

void life_opaque(Life* life, PyObject* opaque) {
    Ref states(PyObject_GetIter(opaque));
    life->opaque = 0;
    while (PyObject* next = PyIter_Next(states.object)) {
        Ref held(next);
        const long long state = count_of(held.object);
        if (state < 0 || state > 63) {
            PyErr_SetString(PyExc_ValueError, "an opaque life state outside 0-63");
            throw Raised();
        }
        life->opaque |= 1ULL << state;
    }
    if (PyErr_Occurred()) throw Raised();
}

int life_init(PyObject* self, PyObject* args, PyObject*) {
    Life* life = (Life*)self;
    PyObject *type, *rules, *opaque;
    int node;
    if (!PyArg_ParseTuple(args, "O!OLOp", &PyType_Type, &type, &rules, &life->kind, &opaque, &node)) return -1;
    try {
        life_slots(life, type);
        life_rules(life, rules);
        life_opaque(life, opaque);
    } catch (const Raised&) {
        return -1;
    }
    PyTypeObject* before = life->particles;
    life->particles = (PyTypeObject*)Py_NewRef(type);
    Py_XDECREF(before);
    life->node = node != 0, life->waiting = 0, life->timer = 0.0f;
    return 0;
}

void life_free(PyObject* self) {
    PyTypeObject* type = Py_TYPE(self);
    Py_XDECREF(((Life*)self)->particles);
    type->tp_free(self);
    Py_DECREF(type);
}

PyMethodDef life_methods[] = {{"step", (PyCFunction)(void (*)(void))life_step, METH_FASTCALL, nullptr},
                              {"enter", (PyCFunction)(void (*)(void))life_enter, METH_FASTCALL, nullptr},
                              {"settle", life_settle, METH_O, nullptr},
                              {nullptr, nullptr, 0, nullptr}};
PyMemberDef life_members[] = {{"waiting", Py_T_BOOL, offsetof(Life, waiting), 0, nullptr},
                              {"timer", Py_T_FLOAT, offsetof(Life, timer), 0, nullptr},
                              {nullptr, 0, 0, 0, nullptr}};
PyType_Slot life_parts[] = {{Py_tp_init, (void*)life_init},
                            {Py_tp_dealloc, (void*)life_free},
                            {Py_tp_methods, life_methods},
                            {Py_tp_members, life_members},
                            {0, nullptr}};
PyType_Spec life_spec = {"fastefx.Life", sizeof(Life), 0, Py_TPFLAGS_DEFAULT, life_parts};

PyMethodDef methods[] = {{"draws", draws, METH_VARARGS, nullptr},
                         {"begin", begin, METH_VARARGS, nullptr},
                         {"step", step, METH_VARARGS, nullptr},
                         {"lately", lately, METH_VARARGS, nullptr},
                         {"ends", ends, METH_VARARGS, nullptr},
                         {"claim", claim, METH_VARARGS, nullptr},
                         {"olds", olds, METH_VARARGS, nullptr},
                         {"tally", tally, METH_VARARGS, nullptr},
                         {"age", age, METH_VARARGS, nullptr},
                         {"aged", aged, METH_VARARGS, nullptr},
                         {nullptr, nullptr, 0, nullptr}};
PyModuleDef module_def = {PyModuleDef_HEAD_INIT, "fastefx", nullptr, -1, methods};

}  // namespace

PyMODINIT_FUNC PyInit_fastefx() {
    PyObject* module = PyModule_Create(&module_def);
    PyObject* life = module ? PyType_FromSpec(&life_spec) : nullptr;
    if (life && PyModule_AddObject(module, "Life", life) == 0) return module;
    Py_XDECREF(life);
    Py_XDECREF(module);
    return nullptr;
}
