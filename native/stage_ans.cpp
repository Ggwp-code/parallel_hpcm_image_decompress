// Bounds-checked decoder compatible with HPCM's rans64/4-bit bypass format.
// Format reference: LIC-HPCM (MIT), unbounded_rans/rans_interface.cpp;
// rANS arithmetic: Fabian Giesen's ryg_rans (see upstream license notices).
// This separate implementation does not modify the preserved reference coder.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

namespace py = pybind11;
using IntArray = py::array_t<int32_t, py::array::c_style>;
constexpr uint64_t LOWER = uint64_t{1} << 31;

struct CdfTable {
    std::vector<int32_t> cdf, lengths, offsets;
    std::vector<uint16_t> lut;
    size_t rows, stride;
    std::string lookup;

    CdfTable(const IntArray& values, const IntArray& sizes, const IntArray& shifts, std::string mode)
        : lookup(std::move(mode)) {
        if (values.ndim() != 2 || sizes.ndim() != 1 || shifts.ndim() != 1 ||
            values.shape(0) != sizes.size() || sizes.size() != shifts.size() || sizes.size() < 1)
            throw std::invalid_argument("Invalid CDF table shapes");
        if (lookup != "linear" && lookup != "binary" && lookup != "lut")
            throw std::invalid_argument("Unknown CDF lookup mode");
        rows = values.shape(0); stride = values.shape(1);
        if (rows > 4096) throw std::invalid_argument("CDF table is too large");
        cdf.assign(values.data(), values.data() + values.size());
        lengths.assign(sizes.data(), sizes.data() + sizes.size());
        offsets.assign(shifts.data(), shifts.data() + shifts.size());
        for (size_t k = 0; k < rows; ++k) {
            const auto* row = cdf.data() + k * stride;
            const int n = lengths[k];
            if (n < 3 || size_t(n) > stride || n > 65536 || row[0] != 0 || row[n-1] != 65536)
                throw std::invalid_argument("Invalid quantized CDF bounds");
            for (int j = 1; j < n; ++j)
                if (row[j] <= row[j-1]) throw std::invalid_argument("CDF must be strictly increasing");
        }
        if (lookup == "lut") {
            lut.resize(rows * 65536);
            for (size_t k = 0; k < rows; ++k) {
                const auto* row = cdf.data() + k * stride;
                for (int s = 0; s < lengths[k]-1; ++s)
                    std::fill(lut.begin() + k*65536 + row[s], lut.begin() + k*65536 + row[s+1], uint16_t(s));
            }
        }
    }

    uint32_t symbol(int index, uint32_t frequency) const {
        if (lookup == "lut") return lut[size_t(index)*65536 + frequency];
        const auto* row = cdf.data() + size_t(index)*stride;
        if (lookup == "binary")
            return uint32_t(std::upper_bound(row, row + lengths[index], int32_t(frequency)) - row - 1);
        const auto* found = std::find_if(row, row + lengths[index], [frequency](int32_t v) { return uint32_t(v) > frequency; });
        return uint32_t(found - row - 1);
    }

    size_t memory_bytes() const {
        return (cdf.size() + lengths.size() + offsets.size()) * sizeof(int32_t) + lut.size() * sizeof(uint16_t);
    }
};

struct Decoder {
    std::string bytes;
    size_t cursor = 0;
    uint64_t state = 0;
    std::atomic<bool> busy{false};

    explicit Decoder(std::string payload) : bytes(std::move(payload)) {
        if (bytes.size() < 8 || bytes.size() % 4) throw std::invalid_argument("Invalid rANS stream length");
        const uint64_t low = word();
        state = low | (uint64_t(word()) << 32);
        if (state < LOWER || state >= (uint64_t{1} << 63)) throw std::invalid_argument("Invalid rANS initial state");
    }

    uint32_t word() {
        if (cursor + 4 > bytes.size()) throw std::runtime_error("Truncated rANS stream");
        const auto* p = reinterpret_cast<const unsigned char*>(bytes.data() + cursor);
        cursor += 4;
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }

    uint32_t bits4() {
        const uint32_t value = state & 15;
        state >>= 4;
        if (state < LOWER) state = (state << 32) | word();
        return value;
    }

    void decode_into(const int32_t* indexes, size_t n, const CdfTable& table, int32_t* output) {
        for (size_t i = 0; i < n; ++i) {
            const int index = indexes[i];
            if (index < 0 || size_t(index) >= table.rows) throw std::invalid_argument("CDF index out of range");
            const uint32_t cumulative = state & 65535;
            const uint32_t s = table.symbol(index, cumulative);
            const auto* row = table.cdf.data() + size_t(index) * table.stride;
            state = uint64_t(row[s+1] - row[s]) * (state >> 16) + cumulative - uint32_t(row[s]);
            if (state < LOWER) state = (state << 32) | word();
            const int32_t maximum = table.lengths[index] - 2;
            int64_t value = s;
            if (int32_t(s) == maximum) {
                const uint32_t count = bits4();
                if (count > 8) throw std::runtime_error("Invalid rANS bypass length");
                uint32_t raw = 0;
                for (uint32_t j = 0; j < count; ++j) raw |= bits4() << (j * 4);
                value = raw >> 1;
                value = (raw & 1) ? -value - 1 : value + maximum;
            }
            value += table.offsets[index];
            if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max())
                throw std::runtime_error("Decoded rANS symbol overflow");
            output[i] = int32_t(value);
        }
    }

    py::array_t<int32_t> decode(const IntArray& indexes, const CdfTable& table) {
        if (indexes.ndim() != 1) throw std::invalid_argument("Indexes must be a flat int32 vector");
        if (busy.exchange(true)) throw std::runtime_error("A decoder state cannot be used concurrently");
        try {
            py::array_t<int32_t> output(indexes.size());
            const auto* input = indexes.data();
            auto* result = output.mutable_data();
            const size_t n = indexes.size();
            { py::gil_scoped_release release; decode_into(input, n, table, result); }
            busy = false;
            return output;
        } catch (...) { busy = false; throw; }
    }

    bool finished() const {
        if (busy.load()) throw std::runtime_error("Decoder is still running");
        return cursor == bytes.size() && state == LOWER;
    }
};

py::array_t<int32_t> decode_many(const std::vector<std::string>& payloads, const IntArray& indexes,
                                const IntArray& counts, const CdfTable& table, int workers) {
    if (indexes.ndim() != 1 || counts.ndim() != 1 || size_t(counts.size()) != payloads.size() ||
        payloads.empty() || workers < 1 || workers > 64)
        throw std::invalid_argument("Invalid parallel rANS arguments");
    std::vector<size_t> starts(payloads.size() + 1, 0);
    for (size_t i = 0; i < payloads.size(); ++i) {
        if (counts.data()[i] < 1) throw std::invalid_argument("Streams must contain symbols");
        starts[i+1] = starts[i] + size_t(counts.data()[i]);
    }
    if (starts.back() != size_t(indexes.size())) throw std::invalid_argument("Stream counts do not cover indexes");
    py::array_t<int32_t> output(indexes.size());
    auto* result = output.mutable_data();
    const auto* input = indexes.data();
    std::vector<std::exception_ptr> errors(payloads.size());
    {
        py::gil_scoped_release release;
        #pragma omp parallel for num_threads(workers) schedule(static)
        for (int i = 0; i < int(payloads.size()); ++i) {
            try {
                Decoder decoder(payloads[i]);
                decoder.decode_into(input + starts[i], starts[i+1] - starts[i], table, result + starts[i]);
                if (!decoder.finished()) throw std::runtime_error("rANS stream was not fully consumed");
            } catch (...) { errors[i] = std::current_exception(); }
        }
    }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    return output;
}

PYBIND11_MODULE(stage_ans, m) {
    m.doc() = "Exact HPCM rANS controls and independent CPU streams";
    py::class_<CdfTable>(m, "CdfTable")
        .def(py::init<const IntArray&,const IntArray&,const IntArray&,std::string>(),
             py::arg("cdfs").noconvert(), py::arg("lengths").noconvert(), py::arg("offsets").noconvert(), py::arg("lookup"))
        .def_property_readonly("memory_bytes", &CdfTable::memory_bytes);
    py::class_<Decoder>(m, "Decoder")
        .def(py::init<std::string>())
        .def("decode", &Decoder::decode, py::arg("indexes").noconvert(), py::arg("table"))
        .def("finished", &Decoder::finished);
    m.def("decode_many", &decode_many, py::arg("payloads"), py::arg("indexes").noconvert(),
          py::arg("counts").noconvert(), py::arg("table"), py::arg("workers"));
    m.attr("openmp") = true;
}
