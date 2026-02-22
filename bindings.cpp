#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "table.h"
#include "disk.h"

namespace py = pybind11;

PYBIND11_MODULE(billiard_sim, m) {
    m.doc() = "C++ Billiard Physics Simulation";

    // Expose DiskState struct
    py::class_<DiskState>(m, "DiskState")
        .def_readonly("pos", &DiskState::pos)
        .def_readonly("vel", &DiskState::vel);

    // Expose StepState struct
    py::class_<StepState>(m, "StepState")
        .def_readonly("step", &StepState::step)
        .def_readonly("energy", &StepState::energy)
        .def_readonly("disks", &StepState::disks);

    // Expose the Table class!
    py::class_<Table<double>>(m, "Table")
        // 1. Let Python create a Table: table = billiard_sim.Table(10.0, 5.0)
        .def(py::init<double, double>(), py::arg("width") = 10.0, py::arg("height") = 5.0)
        
        // 2. A helper to add disks using simple float/double arguments from Python
        .def("add_disk", [](Table<double>& table, double radius, double x, double y, double vx, double vy, double mass) {
            table.add_disk(Disk<double>(radius, {x, y}, {vx, vy}, mass));
        }, "Add a disk to the table",
        py::arg("radius"), py::arg("x"), py::arg("y"), py::arg("vx"), py::arg("vy"), py::arg("mass"))
        
        // 3. Expose the kick function (which now returns the history!)
        .def("kick_disk", &Table<double>::kick_disk, "Kick a disk and get the simulation history",
        py::arg("disk_index"), py::arg("power"), py::arg("angle_deg"));
}