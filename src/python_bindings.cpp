// Python bindings (pybind11) for the event-driven engine, used by rl/.
// Mirrors the WebAssembly API in wasm_bindings.cpp: a shot is solved exactly
// and returned as the state at every collision event.
//
// Build: see rl/build.sh (module `elastic_engine`).

#include "table.h"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

class PyTable {
public:
    PyTable(double width, double height, double max_velocity, double mu, double g)
        : table(width, height, max_velocity, 1e-12)
    {
        table.collision_engine.mu = mu;
        table.collision_engine.g = g;
        table.collision_engine.verbose = false;
        table.verbose = false;
        table.keep_history = true;
    }

    void clear_walls() { table.walls.clear(); table.posts.clear(); }
    void add_wall(double x0, double y0, double x1, double y1) { table.add_wall_segment(x0, y0, x1, y1); }
    void add_post(double x, double y, double r) { table.add_post(x, y, r); }

    int add_disk(double x, double y, double radius, double mass) {
        Disk<double> d{static_cast<int>(table.disks.size()), radius, mass, {x, y}, {0.0, 0.0}};
        table.add_disk(d);
        return d.id;
    }

    // positions: (N, 2) array; all velocities are reset to zero.
    void set_positions(py::array_t<double, py::array::c_style | py::array::forcecast> p) {
        auto a = p.unchecked<2>();
        if (a.shape(0) != static_cast<py::ssize_t>(table.disks.size()) || a.shape(1) != 2)
            throw std::invalid_argument("positions must have shape (n_disks, 2)");
        for (size_t i = 0; i < table.disks.size(); ++i) {
            table.disks[i].center = {a(i, 0), a(i, 1)};
            table.disks[i].velocity = {0.0, 0.0};
        }
    }

    py::array_t<double> positions() const {
        py::array_t<double> out({static_cast<py::ssize_t>(table.disks.size()), py::ssize_t{2}});
        auto o = out.mutable_unchecked<2>();
        for (size_t i = 0; i < table.disks.size(); ++i) { o(i, 0) = table.disks[i].center[0]; o(i, 1) = table.disks[i].center[1]; }
        return out;
    }

    // Kick disk `index` (power in [0, 1], angle in degrees) and evolve to rest.
    // Returns an (n_events, 1 + 4N) array: [t, x0, y0, vx0, vy0, x1, ...].
    py::array_t<double> shoot(int index, double power, double angle_degrees) {
        if (index < 0 || index >= static_cast<int>(table.disks.size()))
            throw std::out_of_range("disk index out of range");
        table.history.clear();
        {
            py::gil_scoped_release release;
            table.kick_disk(index, power, angle_degrees);
        }
        const py::ssize_t stride = 1 + 4 * static_cast<py::ssize_t>(table.disks.size());
        const py::ssize_t n = static_cast<py::ssize_t>(table.history.size()) / stride;
        py::array_t<double> out({n, stride});
        std::copy(table.history.begin(), table.history.end(), out.mutable_data());
        return out;
    }

    int n_disks() const { return static_cast<int>(table.disks.size()); }

private:
    Table<double> table;
};

PYBIND11_MODULE(elastic_engine, m) {
    m.doc() = "Exact event-driven 2D collision engine with friction (C++ backend)";
    py::class_<PyTable>(m, "Table")
        .def(py::init<double, double, double, double, double>(),
             py::arg("width"), py::arg("height"), py::arg("max_velocity"),
             py::arg("mu"), py::arg("g") = 9.80665)
        .def("clear_walls", &PyTable::clear_walls)
        .def("add_wall", &PyTable::add_wall)
        .def("add_post", &PyTable::add_post)
        .def("add_disk", &PyTable::add_disk)
        .def("set_positions", &PyTable::set_positions)
        .def("positions", &PyTable::positions)
        .def("shoot", &PyTable::shoot)
        .def_property_readonly("n_disks", &PyTable::n_disks);
}
